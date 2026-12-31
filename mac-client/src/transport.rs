//! Unified transport for `mac-client` -> `engine`:
//! - `tcp://host:port` (plain `engine::wire` binary stream, loopback or SSH `-L` tunnel)
//! - `wss://host:port/v1/stream` (TLS 1.3 WebSocket carrying exact `engine::wire::encode_frame`
//!   binary frames, optional `Authorization: Bearer <jwt>`, and optional `spki_sha256` pinning).
//!
//! Both transports expose identical synchronous, full-duplex `TransportWriter` (Send + Sync) and
//! `TransportReader` handles so ScreenCaptureKit frames, 80 ms CoreAudio mic packets, native zoom
//! replies, and incoming `Out::*` events never block each other.

use anyhow::{Context, Result, anyhow, bail, ensure};
use base64::Engine as _;
use engine::wire::{decode_frame, encode_frame, receive, send};
use futures_util::{SinkExt, StreamExt};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{ClientConfig, DigitallySignedStruct, Error as TlsError, RootCertStore, SignatureScheme};
use serde::{Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::io::{BufReader, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;
use tokio_rustls::TlsConnector;
use tokio_tungstenite::client_async;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;

/// Connection options for dialing `engine`.
#[derive(Clone, Debug)]
pub struct ConnectOptions {
    /// Target URL: `tcp://127.0.0.1:7878` or `wss://host:port/v1/stream` (bare `host:port` treated as `tcp://`).
    pub url: String,
    /// Optional Bearer JWT sent on WSS HTTP Upgrade (`Authorization: Bearer <jwt>`).
    pub jwt: Option<String>,
    /// Optional SPKI SHA-256 certificate pin (`sha256/<base64>` or 64-char hex) for self-signed / BYO pods.
    pub spki_sha256: Option<String>,
    /// Connect + TLS/WS handshake timeout.
    pub connect_timeout: Duration,
}

impl ConnectOptions {
    #[cfg(test)]
    pub fn tcp(host: &str, port: u16) -> Self {
        Self {
            url: format!("tcp://{host}:{port}"),
            jwt: None,
            spki_sha256: None,
            connect_timeout: Duration::from_secs(10),
        }
    }
}

/// Thread-safe writer half of an engine connection.
#[derive(Clone)]
pub struct TransportWriter {
    inner: WriterInner,
}

#[derive(Clone)]
enum WriterInner {
    Tcp(Arc<Mutex<TcpStream>>),
    Wss {
        hi_tx: tokio::sync::mpsc::Sender<WssOutbound>,
        lo_tx: tokio::sync::mpsc::Sender<WssOutbound>,
        close_flag: Arc<AtomicBool>,
        close_notify: Arc<tokio::sync::Notify>,
    },
}

enum WssOutbound {
    Binary(Vec<u8>),
    Close,
}

/// Reader half of an engine connection (owned by the reader thread).
pub struct TransportReader {
    inner: ReaderInner,
}

enum ReaderInner {
    Tcp(BufReader<TcpStream>),
    Wss(mpsc::Receiver<Result<Vec<u8>>>),
}

impl TransportWriter {
    /// Sends a normal/bulk message (e.g. `ToEngine::Frame` / `ZoomImage`).
    pub fn send_msg<T: Serialize>(&self, message: &T, payload: &[u8]) -> Result<()> {
        match &self.inner {
            WriterInner::Tcp(stream) => {
                let mut guard = stream.lock().unwrap();
                send(&mut *guard, message, payload)
            }
            WriterInner::Wss { lo_tx, .. } => {
                let frame = encode_frame(message, payload)?;
                lo_tx
                    .blocking_send(WssOutbound::Binary(frame))
                    .map_err(|_| anyhow!("WSS transport closed"))
            }
        }
    }

    /// Sends a latency-sensitive message (e.g. `ToEngine::Sound`, `Typed`, `Heard`, `UserInput`)
    /// on the priority lane so speech/barge-in jumps ahead of queued bulk `ToEngine::Frame` PNGs.
    pub fn send_priority_msg<T: Serialize>(&self, message: &T, payload: &[u8]) -> Result<()> {
        match &self.inner {
            WriterInner::Tcp(stream) => {
                let mut guard = stream.lock().unwrap();
                send(&mut *guard, message, payload)
            }
            WriterInner::Wss { hi_tx, .. } => {
                let frame = encode_frame(message, payload)?;
                hi_tx
                    .blocking_send(WssOutbound::Binary(frame))
                    .map_err(|_| anyhow!("WSS transport closed"))
            }
        }
    }

    pub fn shutdown(&self) {
        match &self.inner {
            WriterInner::Tcp(stream) => {
                if let Ok(guard) = stream.lock() {
                    let _ = guard.shutdown(Shutdown::Both);
                }
            }
            WriterInner::Wss { hi_tx, close_flag, close_notify, .. } => {
                close_flag.store(true, Ordering::Release);
                close_notify.notify_waiters();
                let _ = hi_tx.try_send(WssOutbound::Close);
            }
        }
    }
}

impl TransportReader {
    pub fn recv_msg<T: DeserializeOwned>(&mut self) -> Result<(T, Vec<u8>)> {
        match &mut self.inner {
            ReaderInner::Tcp(reader) => receive::<T>(reader),
            ReaderInner::Wss(rx) => {
                let bytes = rx.recv().map_err(|_| anyhow!("WSS transport disconnected"))??;
                decode_frame::<T>(&bytes)
            }
        }
    }

    /// Receives one message with a bounded read timeout (used during initial `Out::Hello` handshake
    /// so stalled tunnels or unresponsive servers never hang the control loop).
    pub fn recv_msg_timeout<T: DeserializeOwned>(&mut self, timeout: Duration) -> Result<(T, Vec<u8>)> {
        match &mut self.inner {
            ReaderInner::Tcp(reader) => {
                reader.get_ref().set_read_timeout(Some(timeout))?;
                let res = receive::<T>(reader);
                let _ = reader.get_ref().set_read_timeout(None);
                res
            }
            ReaderInner::Wss(rx) => {
                let bytes = rx
                    .recv_timeout(timeout)
                    .map_err(|e| anyhow!("WSS handshake/read timed out or closed: {e}"))??;
                decode_frame::<T>(&bytes)
            }
        }
    }
}

/// Connects to `engine` over `tcp://` or `wss://` and returns full-duplex `(writer, reader)`.
pub fn connect(opts: &ConnectOptions) -> Result<(TransportWriter, TransportReader)> {
    let url = opts.url.trim();
    if url.starts_with("wss://") {
        let mut trimmed = opts.clone();
        trimmed.url = url.to_string();
        connect_wss(&trimmed)
    } else if url.starts_with("ws://") {
        bail!("plaintext ws:// is disabled; use tcp:// for loopback/SSH tunnels or wss:// for TLS");
    } else {
        let addr = url.strip_prefix("tcp://").unwrap_or(url);
        let stream = connect_tcp_with_timeout(addr, opts.connect_timeout)
            .with_context(|| format!("connecting to engine at {addr}"))?;
        stream.set_nodelay(true)?;
        let reader_stream = stream.try_clone()?;
        Ok((
            TransportWriter { inner: WriterInner::Tcp(Arc::new(Mutex::new(stream))) },
            TransportReader { inner: ReaderInner::Tcp(BufReader::new(reader_stream)) },
        ))
    }
}

fn connect_tcp_with_timeout(addr: &str, timeout: Duration) -> Result<TcpStream> {
    use std::net::ToSocketAddrs;
    let addrs: Vec<_> = addr.to_socket_addrs()?.collect();
    if addrs.is_empty() {
        bail!("could not resolve address {addr}");
    }
    let mut last_err = None;
    for sa in addrs {
        match TcpStream::connect_timeout(&sa, timeout) {
            Ok(s) => return Ok(s),
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.unwrap().into())
}

fn parse_wss_host_port(url: &str) -> Result<(String, u16)> {
    let rest = url.trim().strip_prefix("wss://").context("expected wss:// URL")?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    ensure!(!authority.is_empty(), "empty host in wss URL");
    if let Some(stripped) = authority.strip_prefix('[') {
        let (host, after) = stripped.split_once(']').context("unclosed IPv6 literal in wss URL")?;
        let port = match after.strip_prefix(':') {
            Some(p) => p.parse::<u16>().context("invalid port in wss URL")?,
            None => 443,
        };
        Ok((host.to_string(), port))
    } else if let Some((host, p)) = authority.rsplit_once(':') {
        let port = p.parse::<u16>().context("invalid port in wss URL")?;
        Ok((host.to_string(), port))
    } else {
        Ok((authority.to_string(), 443))
    }
}

fn connect_wss(opts: &ConnectOptions) -> Result<(TransportWriter, TransportReader)> {
    let (host, port) = parse_wss_host_port(&opts.url)?;
    let tls_cfg = build_tls_config(opts.spki_sha256.as_deref())?;
    let server_name = ServerName::try_from(host.clone())
        .map_err(|_| anyhow!("invalid TLS server name {host:?}"))?;

    let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();
    // Separate priority lane (`hi_tx`: Sound / barge-in / control / Close) and bulk lane (`lo_tx`:
    // Screen PNG frames) so latency-sensitive audio always jumps ahead of queued PNG frames.
    let (hi_tx, mut hi_rx) = tokio::sync::mpsc::channel::<WssOutbound>(128);
    let (lo_tx, mut lo_rx) = tokio::sync::mpsc::channel::<WssOutbound>(16);
    let close_flag = Arc::new(AtomicBool::new(false));
    let close_notify = Arc::new(tokio::sync::Notify::new());
    let close_flag_io = close_flag.clone();
    let close_notify_io = close_notify.clone();
    let (in_tx, in_rx) = mpsc::channel::<Result<Vec<u8>>>();

    let url = opts.url.clone();
    let jwt = opts.jwt.clone();
    let timeout = opts.connect_timeout;

    std::thread::Builder::new()
        .name("mac-client-wss".into())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread().enable_all().build() {
                Ok(r) => r,
                Err(e) => {
                    let _ = ready_tx.send(Err(e.into()));
                    return;
                }
            };
            rt.block_on(async move {
                let connect_fut = async {
                    let tcp = tokio::net::TcpStream::connect((host.as_str(), port))
                        .await
                        .with_context(|| format!("TCP connect {host}:{port}"))?;
                    tcp.set_nodelay(true)?;
                    let connector = TlsConnector::from(Arc::new(tls_cfg));
                    let tls = connector
                        .connect(server_name, tcp)
                        .await
                        .context("TLS 1.3 handshake failed")?;
                    let mut req = url.as_str().into_client_request().context("invalid WSS URL")?;
                    if let Some(tok) = &jwt {
                        let val = HeaderValue::from_str(&format!("Bearer {tok}"))
                            .context("invalid JWT header characters")?;
                        req.headers_mut().insert("Authorization", val);
                    }
                    let (ws, _resp) = client_async(req, tls)
                        .await
                        .context("WSS upgrade rejected")?;
                    Ok::<_, anyhow::Error>(ws)
                };

                let ws = match tokio::time::timeout(timeout, connect_fut).await {
                    Ok(Ok(ws)) => {
                        let _ = ready_tx.send(Ok(()));
                        ws
                    }
                    Ok(Err(e)) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                    Err(_) => {
                        let _ = ready_tx.send(Err(anyhow!("WSS connect timed out after {} s", timeout.as_secs())));
                        return;
                    }
                };

                let (mut ws_tx, mut ws_rx) = ws.split();
                let mut ping_iv = tokio::time::interval(Duration::from_secs(10));
                ping_iv.tick().await;
                let mut last_pong = tokio::time::Instant::now();

                loop {
                    if close_flag_io.load(Ordering::Acquire) {
                        let _ = tokio::time::timeout(
                            Duration::from_millis(200),
                            ws_tx.send(Message::Close(None)),
                        ).await;
                        break;
                    }
                    // Priority order:
                    // 1. Immediate shutdown notification (`close_notify_io`)
                    // 2. Priority outbound lane (`hi_rx`: audio/barge-in/control)
                    // 3. Inbound frames (`ws_rx`: `Out::StopSound`, replies, pongs — never starved by bulk PNGs)
                    // 4. Keepalive ping timer (`ping_iv`)
                    // 5. Bulk outbound lane (`lo_rx`: screen PNGs / zoom frames)
                    tokio::select! {
                        biased;
                        _ = close_notify_io.notified() => {
                            let _ = tokio::time::timeout(
                                Duration::from_millis(200),
                                ws_tx.send(Message::Close(None)),
                            ).await;
                            break;
                        }
                        cmd = hi_rx.recv() => {
                            match cmd {
                                Some(WssOutbound::Binary(bytes)) => {
                                    let send_res = tokio::select! {
                                        biased;
                                        _ = close_notify_io.notified() => Err(()),
                                        res = tokio::time::timeout(
                                            Duration::from_secs(10),
                                            ws_tx.send(Message::Binary(bytes.into())),
                                        ) => res.map_err(|_| ()).and_then(|r| r.map_err(|_| ())),
                                    };
                                    if send_res.is_err() {
                                        break;
                                    }
                                }
                                Some(WssOutbound::Close) | None => {
                                    let _ = tokio::time::timeout(
                                        Duration::from_millis(200),
                                        ws_tx.send(Message::Close(None)),
                                    ).await;
                                    break;
                                }
                            }
                        }
                        incoming = ws_rx.next() => {
                            match incoming {
                                Some(Ok(Message::Binary(b))) => {
                                    last_pong = tokio::time::Instant::now();
                                    if in_tx.send(Ok(b.to_vec())).is_err() {
                                        break;
                                    }
                                }
                                Some(Ok(Message::Ping(payload))) => {
                                    last_pong = tokio::time::Instant::now();
                                    tokio::select! {
                                        biased;
                                        _ = close_notify_io.notified() => break,
                                        _ = tokio::time::timeout(
                                            Duration::from_secs(2),
                                            ws_tx.send(Message::Pong(payload)),
                                        ) => {}
                                    }
                                }
                                Some(Ok(Message::Pong(_))) => {
                                    last_pong = tokio::time::Instant::now();
                                }
                                Some(Ok(Message::Close(Some(frame)))) => {
                                    let code = u16::from(frame.code);
                                    if code == 4002 {
                                        let _ = in_tx.send(Err(anyhow!("WSS closed 4002: payment_required")));
                                    } else if code >= 4000 {
                                        let _ = in_tx.send(Err(anyhow!("WSS closed {code}: {}", frame.reason)));
                                    }
                                    break;
                                }
                                Some(Ok(Message::Close(None))) | None => break,
                                Some(Ok(Message::Text(_))) => {
                                    last_pong = tokio::time::Instant::now();
                                }
                                Some(Ok(Message::Frame(_))) => {}
                                Some(Err(e)) => {
                                    let _ = in_tx.send(Err(anyhow!("WSS read error: {e}")));
                                    break;
                                }
                            }
                        }
                        _ = ping_iv.tick() => {
                            if last_pong.elapsed() > Duration::from_secs(30) {
                                let _ = in_tx.send(Err(anyhow!("WSS pong keepalive timeout (>30 s)")));
                                break;
                            }
                            let send_res = tokio::select! {
                                biased;
                                _ = close_notify_io.notified() => Err(()),
                                res = tokio::time::timeout(
                                    Duration::from_secs(5),
                                    ws_tx.send(Message::Ping(Vec::new().into())),
                                ) => res.map_err(|_| ()).and_then(|r| r.map_err(|_| ())),
                            };
                            if send_res.is_err() {
                                break;
                            }
                        }
                        cmd = lo_rx.recv() => {
                            match cmd {
                                Some(WssOutbound::Binary(bytes)) => {
                                    let send_res = tokio::select! {
                                        biased;
                                        _ = close_notify_io.notified() => Err(()),
                                        res = tokio::time::timeout(
                                            Duration::from_secs(10),
                                            ws_tx.send(Message::Binary(bytes.into())),
                                        ) => res.map_err(|_| ()).and_then(|r| r.map_err(|_| ())),
                                    };
                                    if send_res.is_err() {
                                        break;
                                    }
                                }
                                Some(WssOutbound::Close) | None => {
                                    let _ = tokio::time::timeout(
                                        Duration::from_millis(200),
                                        ws_tx.send(Message::Close(None)),
                                    ).await;
                                    break;
                                }
                            }
                        }
                    }
                }
            });
        })
        .context("spawning WSS IO thread")?;

    ready_rx
        .recv()
        .map_err(|_| anyhow!("WSS thread exited during connect"))??;

    Ok((
        TransportWriter {
            inner: WriterInner::Wss { hi_tx, lo_tx, close_flag, close_notify },
        },
        TransportReader { inner: ReaderInner::Wss(in_rx) },
    ))
}

fn build_tls_config(spki_sha256: Option<&str>) -> Result<ClientConfig> {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    if let Some(pin) = spki_sha256 {
        let expected = parse_spki_pin(pin)?;
        let verifier = Arc::new(SpkiPinVerifier { expected, provider: provider.clone() });
        let cfg = ClientConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .context("configuring TLS 1.3")?
            .dangerous()
            .with_custom_certificate_verifier(verifier)
            .with_no_client_auth();
        return Ok(cfg);
    }
    let mut roots = RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let cfg = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .context("configuring TLS 1.3")?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(cfg)
}

/// Parses `sha256/<base64>`, `sha256:<hex>`, or raw 64-char hex into a 32-byte SHA-256 digest.
pub fn parse_spki_pin(pin: &str) -> Result<[u8; 32]> {
    let s = pin.trim();
    if let Some(b64) = s.strip_prefix("sha256/") {
        let raw = base64::engine::general_purpose::STANDARD
            .decode(b64.trim())
            .context("decoding base64 spki_sha256 pin")?;
        ensure!(raw.len() == 32, "spki_sha256 base64 decoded to {} bytes (expected 32)", raw.len());
        let mut out = [0u8; 32];
        out.copy_from_slice(&raw);
        return Ok(out);
    }
    let hex_str = s.strip_prefix("sha256:").unwrap_or(s);
    ensure!(
        hex_str.is_ascii() && hex_str.len() == 64,
        "spki_sha256 must be sha256/<base64> or 64 ASCII hex chars"
    );
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex_str[i * 2..i * 2 + 2], 16)
            .context("invalid hex digit in spki_sha256")?;
    }
    Ok(out)
}

/// Extracts the DER-encoded `SubjectPublicKeyInfo` TLV from an X.509 certificate and returns its SHA-256 digest.
pub fn cert_spki_sha256(cert_der: &[u8]) -> Result<[u8; 32]> {
    let spki = extract_x509_spki(cert_der)?;
    let digest = Sha256::digest(spki);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    Ok(out)
}

/// Formats a 32-byte SPKI SHA-256 digest as `sha256/<standard-base64>`.
pub fn format_spki_pin(digest: &[u8; 32]) -> String {
    format!("sha256/{}", base64::engine::general_purpose::STANDARD.encode(digest))
}

type DerTlv<'a> = (u8, &'a [u8], &'a [u8], &'a [u8]);

/// Minimal DER TLV reader: returns `(tag, full_tlv_slice, value_slice, rest)`.
fn der_next(input: &[u8]) -> Result<DerTlv<'_>> {
    ensure!(!input.is_empty(), "truncated DER TLV");
    let tag = input[0];
    ensure!(input.len() >= 2, "truncated DER length");
    let (len, hdr) = if input[1] & 0x80 == 0 {
        (input[1] as usize, 2usize)
    } else {
        let n_octets = (input[1] & 0x7F) as usize;
        ensure!(n_octets > 0 && n_octets <= 4 && input.len() >= 2 + n_octets, "invalid DER length octets");
        let mut len = 0usize;
        for &b in &input[2..2 + n_octets] {
            len = (len << 8) | (b as usize);
        }
        (len, 2 + n_octets)
    };
    ensure!(input.len() >= hdr + len, "DER value exceeds buffer");
    let full = &input[..hdr + len];
    let val = &input[hdr..hdr + len];
    let rest = &input[hdr + len..];
    Ok((tag, full, val, rest))
}

fn extract_x509_spki(cert_der: &[u8]) -> Result<&[u8]> {
    // Certificate ::= SEQUENCE { tbsCertificate, signatureAlgorithm, signatureValue }
    let (tag, _, cert_body, _) = der_next(cert_der)?;
    ensure!(tag == 0x30, "expected Certificate SEQUENCE");
    let (tbs_tag, _, mut cur, _) = der_next(cert_body)?;
    ensure!(tbs_tag == 0x30, "expected TBSCertificate SEQUENCE");

    // Optional [0] EXPLICIT version (tag 0xA0)
    if cur.first() == Some(&0xA0) {
        let (_, _, _, rest) = der_next(cur)?;
        cur = rest;
    }
    // Skip: serialNumber, signature, issuer, validity, subject (5 mandatory fields).
    for _ in 0..5 {
        let (_, _, _, rest) = der_next(cur)?;
        cur = rest;
    }
    // Next element is SubjectPublicKeyInfo ::= SEQUENCE { algorithm, subjectPublicKey }
    let (spki_tag, spki_full, _, _) = der_next(cur)?;
    ensure!(spki_tag == 0x30, "expected SubjectPublicKeyInfo SEQUENCE");
    Ok(spki_full)
}

#[derive(Debug)]
struct SpkiPinVerifier {
    expected: [u8; 32],
    provider: Arc<rustls::crypto::CryptoProvider>,
}

impl ServerCertVerifier for SpkiPinVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> std::result::Result<ServerCertVerified, TlsError> {
        let got = cert_spki_sha256(end_entity.as_ref())
            .map_err(|e| TlsError::General(format!("SPKI parse failed: {e:#}")))?;
        if got != self.expected {
            return Err(TlsError::General(format!(
                "SPKI pin mismatch: expected {}, got {}",
                format_spki_pin(&self.expected),
                format_spki_pin(&got),
            )));
        }
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, TlsError> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, TlsError> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider.signature_verification_algorithms.supported_schemes()
    }
}

/// Also keeps `Read`/`Write` imports clean for future helpers.
#[allow(dead_code)]
fn _assert_traits<W: Write, R: Read>() {}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::stream::Out;
    use engine::wire::ToEngine;
    use std::io::BufReader as StdBufReader;
    use std::net::TcpListener;

    #[test]
    fn tcp_transport_roundtrips_wire_frames() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            send(&mut sock, &Out::Hello, &[]).unwrap();
            let mut r = StdBufReader::new(sock.try_clone().unwrap());
            let (msg, payload) = receive::<ToEngine>(&mut r).unwrap();
            assert!(matches!(msg, ToEngine::Typed(s) if s == "hello tcp"));
            assert_eq!(payload, b"pix");
            send(&mut sock, &Out::Say("world".into()), &[]).unwrap();
        });

        let (writer, mut reader) = connect(&ConnectOptions::tcp("127.0.0.1", port)).unwrap();
        assert_eq!(reader.recv_msg::<Out>().unwrap().0, Out::Hello);
        writer.send_msg(&ToEngine::Typed("hello tcp".into()), b"pix").unwrap();
        assert_eq!(reader.recv_msg::<Out>().unwrap().0, Out::Say("world".into()));
        writer.shutdown();
        srv.join().unwrap();
    }

    #[test]
    fn wss_transport_validates_spki_pin_and_transfers_jwt_and_binary_frames() {
        use rustls::ServerConfig;
        use rustls::pki_types::PrivateKeyDer;
        use tokio_rustls::TlsAcceptor;
        use tokio_tungstenite::accept_hdr_async;
        use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};

        let ck = rcgen::generate_simple_self_signed(vec!["localhost".into(), "127.0.0.1".into()]).unwrap();
        let cert_der = ck.cert.der().to_vec();
        let pin = format_spki_pin(&cert_spki_sha256(&cert_der).unwrap());
        let key_pem = ck.key_pair.serialize_pem();
        let key: PrivateKeyDer<'static> = rustls_pemfile::private_key(&mut StdBufReader::new(key_pem.as_bytes()))
            .unwrap()
            .unwrap();
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let srv_cfg = ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![CertificateDer::from(cert_der)], key)
            .unwrap();
        let acceptor = TlsAcceptor::from(Arc::new(srv_cfg));

        let std_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = std_listener.local_addr().unwrap().port();
        std_listener.set_nonblocking(true).unwrap();

        let srv = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
            rt.block_on(async move {
                let listener = tokio::net::TcpListener::from_std(std_listener).unwrap();
                // Accept 2 connections: first rejected on bad pin during TLS, second succeeds.
                for _ in 0..2 {
                    let (tcp, _) = listener.accept().await.unwrap();
                    let Ok(tls) = acceptor.accept(tcp).await else { continue };
                    let mut saw_auth = None;
                    let ws = accept_hdr_async(tls, |req: &Request, resp: Response| {
                        saw_auth = req.headers().get("authorization").and_then(|v| v.to_str().ok()).map(String::from);
                        Ok(resp)
                    })
                    .await
                    .unwrap();
                    assert_eq!(saw_auth.as_deref(), Some("Bearer test-jwt-123"));
                    let (mut tx, mut rx) = ws.split();
                    tx.send(Message::Binary(encode_frame(&Out::Hello, &[]).unwrap().into())).await.unwrap();
                    if let Some(Ok(Message::Binary(b))) = rx.next().await {
                        let (msg, pix) = decode_frame::<ToEngine>(&b).unwrap();
                        assert!(matches!(msg, ToEngine::Typed(s) if s == "hello wss"));
                        assert_eq!(pix, b"abc");
                        tx.send(Message::Binary(encode_frame(&Out::Say("ok".into()), &[]).unwrap().into())).await.unwrap();
                    }
                    let _ = rx.next().await;
                    break;
                }
            });
        });

        // 1. Wrong SPKI pin must fail TLS handshake.
        let bad_pin = format_spki_pin(&[0xAA; 32]);
        let bad = connect(&ConnectOptions {
            url: format!("wss://127.0.0.1:{port}/v1/stream"),
            jwt: Some("test-jwt-123".into()),
            spki_sha256: Some(bad_pin),
            connect_timeout: Duration::from_secs(3),
        });
        assert!(bad.is_err(), "mismatched SPKI pin must be rejected");

        // 2. Exact SPKI pin succeeds and exchanges binary frames.
        let (writer, mut reader) = connect(&ConnectOptions {
            url: format!("wss://127.0.0.1:{port}/v1/stream"),
            jwt: Some("test-jwt-123".into()),
            spki_sha256: Some(pin),
            connect_timeout: Duration::from_secs(3),
        })
        .unwrap();
        assert_eq!(reader.recv_msg::<Out>().unwrap().0, Out::Hello);
        writer.send_msg(&ToEngine::Typed("hello wss".into()), b"abc").unwrap();
        assert_eq!(reader.recv_msg::<Out>().unwrap().0, Out::Say("ok".into()));
        writer.shutdown();
        srv.join().unwrap();
    }

    #[test]
    fn wss_priority_lane_jumps_ahead_of_queued_bulk_frames() {
        use rustls::ServerConfig;
        use rustls::pki_types::PrivateKeyDer;
        use tokio_rustls::TlsAcceptor;
        use tokio_tungstenite::accept_async;

        let ck = rcgen::generate_simple_self_signed(vec!["localhost".into(), "127.0.0.1".into()]).unwrap();
        let cert_der = ck.cert.der().to_vec();
        let pin = format_spki_pin(&cert_spki_sha256(&cert_der).unwrap());
        let key_pem = ck.key_pair.serialize_pem();
        let key: PrivateKeyDer<'static> = rustls_pemfile::private_key(&mut StdBufReader::new(key_pem.as_bytes()))
            .unwrap()
            .unwrap();
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let srv_cfg = ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![CertificateDer::from(cert_der)], key)
            .unwrap();
        let acceptor = TlsAcceptor::from(Arc::new(srv_cfg));

        let std_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = std_listener.local_addr().unwrap().port();
        std_listener.set_nonblocking(true).unwrap();

        let (order_tx, order_rx) = mpsc::channel::<Vec<&'static str>>();
        let srv = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
            rt.block_on(async move {
                let listener = tokio::net::TcpListener::from_std(std_listener).unwrap();
                let (tcp, _) = listener.accept().await.unwrap();
                let tls = acceptor.accept(tcp).await.unwrap();
                let ws = accept_async(tls).await.unwrap();
                let (mut tx, mut rx) = ws.split();
                tx.send(Message::Binary(encode_frame(&Out::Hello, &[]).unwrap().into())).await.unwrap();
                // Pause briefly so the client fills both bulk & priority queues before reading.
                tokio::time::sleep(Duration::from_millis(60)).await;
                let mut seen = Vec::new();
                while let Some(Ok(Message::Binary(b))) = rx.next().await {
                    let (msg, _) = decode_frame::<ToEngine>(&b).unwrap();
                    match msg {
                        ToEngine::Sound => seen.push("sound"),
                        ToEngine::Typed(_) => seen.push("bulk"),
                        _ => {}
                    }
                    if seen.len() == 9 {
                        break;
                    }
                }
                let _ = order_tx.send(seen);
            });
        });

        let (writer, mut reader) = connect(&ConnectOptions {
            url: format!("wss://127.0.0.1:{port}/v1/stream"),
            jwt: None,
            spki_sha256: Some(pin),
            connect_timeout: Duration::from_secs(3),
        })
        .unwrap();
        assert_eq!(reader.recv_msg::<Out>().unwrap().0, Out::Hello);

        // Enqueue 8 bulk 256 KB messages then 1 priority Sound message.
        let big = vec![0xABu8; 256 * 1024];
        for i in 0..8 {
            writer.send_msg(&ToEngine::Typed(format!("bulk-{i}")), &big).unwrap();
        }
        writer.send_priority_msg(&ToEngine::Sound, &[1u8; 64]).unwrap();

        let seen = order_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(seen.len(), 9);
        let sound_pos = seen.iter().position(|&k| k == "sound").unwrap();
        assert!(sound_pos < 8, "priority Sound must jump ahead of queued bulk frames, got {seen:?}");
        writer.shutdown();
        srv.join().unwrap();
    }
}
