//! Control Plane heartbeat push task (Stage M5 + Cloud Orchestration §3.2/§3.7).
//!
//! Posts the unified [`crate::health::HealthSnapshot`] JSON schema (including `spki_sha256`,
//! `active_session_ids`, and `held_session_ids`) to `--heartbeat-url` over HTTP/1.1 or HTTPS
//! (`tokio-rustls` + `webpki-roots`), with `Authorization: Bearer <ENGINE_HEARTBEAT_TOKEN>`.
//!
//! - Starts **before** model loading (`2 s` interval while booting, `5 s` once `ready == true`)
//!   so the Control Plane's SSE boot progress bar updates live and never hits the `20 s` `LOADING`
//!   stale-heartbeat timeout.
//! - Parses optional JSON instructions returned in the `200 OK` response body:
//!   `{"evict_session_ids": ["..."], "drain": false}` so zero-balance cutoffs (`4002`) and fleet
//!   drains work with **zero** inbound admin port exposed on the pod.

use crate::health::BootProgress;
use anyhow::{Context, Result, bail};
use rustls::pki_types::ServerName;
use rustls::{ClientConfig, RootCertStore};
use serde::Deserialize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc as tokio_mpsc;
use tokio_rustls::TlsConnector;

#[derive(Debug, Clone, Default, Deserialize)]
pub struct HeartbeatCommand {
    #[serde(default)]
    pub evict_session_ids: Vec<String>,
    #[serde(default)]
    pub drain: bool,
}

#[derive(Debug, Clone)]
struct ParsedUrl {
    https: bool,
    host: String,
    port: u16,
    host_header: String,
    path: String,
}

fn parse_url(url: &str) -> Result<ParsedUrl> {
    let (https, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else {
        bail!("heartbeat URL must start with http:// or https://, got {url:?}");
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_string()),
        None => (rest, "/".to_string()),
    };
    let default_port = if https { 443 } else { 80 };
    let (host, port) = if let Some(after) = authority.strip_prefix('[') {
        let (h, tail) = after.split_once(']').context("unclosed IPv6 host in heartbeat URL")?;
        let p = match tail.strip_prefix(':') {
            Some(ps) => ps.parse::<u16>().context("invalid port in heartbeat URL")?,
            None => default_port,
        };
        (h.to_string(), p)
    } else {
        match authority.rsplit_once(':') {
            Some((h, p)) => (h.to_string(), p.parse::<u16>().context("invalid port in heartbeat URL")?),
            None => (authority.to_string(), default_port),
        }
    };
    let host_disp = if host.contains(':') { format!("[{host}]") } else { host.clone() };
    let host_header = if port == default_port { host_disp } else { format!("{host_disp}:{port}") };
    Ok(ParsedUrl { https, host, port, host_header, path })
}

fn default_roots() -> Arc<RootCertStore> {
    let mut roots = RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    Arc::new(roots)
}

fn build_tls_connector(roots: Arc<RootCertStore>) -> Result<TlsConnector> {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let cfg = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .context("configuring rustls heartbeat TLS versions")?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(TlsConnector::from(Arc::new(cfg)))
}

/// Sends a single bounded one-shot heartbeat POST (used to deterministically flush fatal boot
/// errors to the Control Plane before process exit).
pub async fn send_heartbeat_once(
    url: &str,
    progress: &BootProgress,
    bearer_token: Option<&str>,
) -> Result<()> {
    let parsed = parse_url(url)?;
    let tls = if parsed.https {
        Some(build_tls_connector(default_roots())?)
    } else {
        None
    };
    let body = serde_json::to_vec(&progress.snapshot())?;
    let _ = tokio::time::timeout(
        Duration::from_secs(4),
        post_once(&parsed, tls.as_ref(), &body, bearer_token),
    )
    .await
    .context("one-shot heartbeat timed out")??;
    Ok(())
}

/// Spawns a background heartbeat task posting `BootProgress::snapshot()` every `interval`.
pub fn spawn_heartbeat_task(
    url: String,
    progress: Arc<BootProgress>,
    bearer_token: Option<String>,
    interval: Duration,
    stop: Arc<AtomicBool>,
) -> Result<tokio::task::JoinHandle<()>> {
    spawn_heartbeat_task_ex(url, progress, bearer_token, interval, interval, stop, None, None)
}

/// Full-featured heartbeat task supporting dynamic boot/steady intervals (`2 s` / `5 s`),
/// `https://` (`rustls` + `webpki-roots` or custom test roots), and piggybacked eviction/drain commands.
#[allow(clippy::too_many_arguments)]
pub fn spawn_heartbeat_task_ex(
    url: String,
    progress: Arc<BootProgress>,
    bearer_token: Option<String>,
    boot_interval: Duration,
    steady_interval: Duration,
    stop: Arc<AtomicBool>,
    cmd_tx: Option<tokio_mpsc::UnboundedSender<HeartbeatCommand>>,
    custom_roots: Option<Arc<RootCertStore>>,
) -> Result<tokio::task::JoinHandle<()>> {
    let parsed = parse_url(&url)?;
    let tls = if parsed.https {
        Some(build_tls_connector(custom_roots.unwrap_or_else(default_roots))?)
    } else {
        None
    };
    let handle = tokio::spawn(async move {
        loop {
            if stop.load(Ordering::Acquire) {
                break;
            }
            if let Ok(body) = serde_json::to_vec(&progress.snapshot()) {
                match post_once(&parsed, tls.as_ref(), &body, bearer_token.as_deref()).await {
                    Ok(Some(cmd)) => {
                        if (!cmd.evict_session_ids.is_empty() || cmd.drain)
                            && let Some(tx) = &cmd_tx
                        {
                            let _ = tx.send(cmd);
                        }
                    }
                    Ok(None) => {}
                    Err(e) => eprintln!("[heartbeat] POST {} failed: {e:#}", parsed.path),
                }
            }
            let wait = if progress.is_ready() { steady_interval } else { boot_interval };
            let mut slept = Duration::ZERO;
            while slept < wait && !stop.load(Ordering::Acquire) {
                let step = (wait - slept).min(Duration::from_millis(200));
                tokio::time::sleep(step).await;
                slept += step;
            }
        }
    });
    Ok(handle)
}

async fn post_once(
    target: &ParsedUrl,
    tls: Option<&TlsConnector>,
    body: &[u8],
    token: Option<&str>,
) -> Result<Option<HeartbeatCommand>> {
    let mut req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        target.path, target.host_header, body.len()
    );
    if let Some(tok) = token {
        req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
    }
    req.push_str("\r\n");

    let mut payload = Vec::with_capacity(req.len() + body.len());
    payload.extend_from_slice(req.as_bytes());
    payload.extend_from_slice(body);

    let tcp = tokio::time::timeout(
        Duration::from_secs(3),
        TcpStream::connect((target.host.as_str(), target.port)),
    )
    .await
    .context("heartbeat connect timeout")??;

    let raw_resp = if let Some(connector) = tls {
        let server_name = ServerName::try_from(target.host.clone())
            .map_err(|_| anyhow::anyhow!("invalid TLS server name {:?}", target.host))?;
        let mut tls_stream = tokio::time::timeout(Duration::from_secs(3), connector.connect(server_name, tcp))
            .await
            .context("heartbeat TLS handshake timeout")?
            .context("heartbeat TLS handshake failed")?;
        tokio::time::timeout(Duration::from_secs(3), async {
            tls_stream.write_all(&payload).await?;
            tls_stream.flush().await
        })
        .await
        .context("heartbeat TLS write timeout")??;
        read_http_response(&mut tls_stream).await
    } else {
        let mut tcp = tcp;
        tokio::time::timeout(Duration::from_secs(3), async {
            tcp.write_all(&payload).await?;
            tcp.flush().await
        })
        .await
        .context("heartbeat write timeout")??;
        read_http_response(&mut tcp).await
    };

    Ok(parse_heartbeat_command(&raw_resp))
}

async fn read_http_response<S: AsyncReadExt + Unpin>(stream: &mut S) -> Vec<u8> {
    let mut out = Vec::with_capacity(512);
    let mut buf = [0u8; 1024];
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while out.len() < 16 * 1024 {
        let now = tokio::time::Instant::now();
        if now >= deadline {
            break;
        }
        match tokio::time::timeout(deadline - now, stream.read(&mut buf)).await {
            Ok(Ok(0)) | Err(_) => break,
            Ok(Ok(n)) => out.extend_from_slice(&buf[..n]),
            Ok(Err(_)) => break,
        }
    }
    out
}

fn dechunk_http_body(mut raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let crlf = raw.windows(2).position(|w| w == b"\r\n")?;
        let size_line = std::str::from_utf8(&raw[..crlf]).ok()?;
        let size_hex = size_line.split(';').next()?.trim();
        let sz = usize::from_str_radix(size_hex, 16).ok()?;
        raw = &raw[crlf + 2..];
        if sz == 0 {
            break;
        }
        if raw.len() < sz {
            return None;
        }
        out.extend_from_slice(&raw[..sz]);
        raw = &raw[sz..];
        if raw.starts_with(b"\r\n") {
            raw = &raw[2..];
        } else {
            return None;
        }
    }
    Some(out)
}

fn parse_heartbeat_command(raw: &[u8]) -> Option<HeartbeatCommand> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let header = std::str::from_utf8(&raw[..split]).ok()?;
    let status: u16 = header.lines().next()?.split_whitespace().nth(1)?.parse().ok()?;
    if !(200..300).contains(&status) {
        eprintln!("[heartbeat] non-2xx Control Plane response: HTTP {status}");
        return None;
    }
    let is_chunked = header.lines().skip(1).any(|l| {
        l.split_once(':').is_some_and(|(k, v)| {
            k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked")
        })
    });
    let raw_body = &raw[split + 4..];
    let decoded_owned;
    let body_bytes = if is_chunked {
        decoded_owned = dechunk_http_body(raw_body)?;
        decoded_owned.as_slice()
    } else {
        raw_body
    };
    let trimmed = std::str::from_utf8(body_bytes).ok()?.trim();
    if trimmed.is_empty() || !trimmed.starts_with('{') {
        return None;
    }
    serde_json::from_str::<HeartbeatCommand>(trimmed).ok()
}
