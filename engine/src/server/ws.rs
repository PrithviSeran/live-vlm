//! Production TLS 1.3 WebSocket server (`/v1/stream`) carrying exact `engine::wire` binary packets,
//! offline Ed25519 JWT authentication, bounded per-client ingress/egress, off-GPU PNG decode,
//! `30 s` sticky reconnect grace window, and graceful `SIGTERM` drain (Stage M5).

use crate::health::{BootProgress, BootStage};
use crate::server::auth::{JwtClaims, JwtVerifier};
use crate::server::scheduler::{AttachError, AttachOutcome, MultiUserScheduler};
use crate::server::stt_pool::{SttOutput, SttWorker};
use crate::stream::{Event, Out};
use crate::wire::{Arrived, Receiver, ToEngine, decode_frame, encode_frame};
use anyhow::{Context, Result, bail, ensure};
use base64::Engine as _;
use futures_util::{SinkExt, StreamExt};
use rustls::ServerConfig;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::io::BufReader;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc as std_mpsc};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::{Semaphore, mpsc as tokio_mpsc, oneshot};
use tokio_rustls::TlsAcceptor;
use tokio_tungstenite::accept_hdr_async;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::server::{ErrorResponse, Request, Response};
use tokio_tungstenite::tungstenite::http::{Response as HttpResponse, StatusCode};
use tokio_tungstenite::tungstenite::protocol::CloseFrame;
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;

pub struct WssServerConfig {
    pub bind: SocketAddr,
    pub tls_cert: std::path::PathBuf,
    pub tls_key: std::path::PathBuf,
    /// Optional pre-built in-memory TLS config (used by `--tls-ephemeral`; overrides `tls_cert`/`tls_key`).
    pub tls_config: Option<Arc<ServerConfig>>,
    pub verifier: Arc<JwtVerifier>,
    pub progress: Arc<BootProgress>,
    pub drain_timeout: Duration,
}

enum SchedCmd {
    Attach {
        claims: JwtClaims,
        egress_tx: tokio_mpsc::Sender<Out>,
        evict_tx: oneshot::Sender<(u16, String)>,
        voice_mode: Arc<AtomicBool>,
        epoch: Arc<AtomicU64>,
        reply: oneshot::Sender<Result<(AttachOutcome, u64)>>,
    },
    Detach {
        slot_id: usize,
        conn_id: u64,
    },
    Evict {
        sid: String,
        code: u16,
        reason: String,
    },
    Deliver {
        slot_id: usize,
        conn_id: u64,
        event: Event,
        now_s: f64,
        active_app: Option<String>,
    },
    PassiveFrame {
        slot_id: usize,
        conn_id: u64,
        frame: crate::stream::Frame,
        now_s: f64,
    },
    UserInput {
        slot_id: usize,
        conn_id: u64,
        kind: String,
        now_s: f64,
    },
    NativeZoom {
        slot_id: usize,
        conn_id: u64,
        enabled: bool,
    },
    CanvasMode {
        slot_id: usize,
        conn_id: u64,
        enabled: bool,
    },
    Stt(SttOutput),
    Shutdown,
}

struct SchedQueueState {
    queue: VecDeque<(SchedCmd, bool)>,
    closed: bool,
}

/// Async-friendly bounded queue feeding the dedicated OS `gpu-scheduler` thread:
/// - Async Tokio tasks call `send().await` (bounded by `Semaphore`, never stalling Tokio workers).
/// - Blocking decode threads call `blocking_send()`.
/// - High-priority control/STT messages (`SttOutput`, `Detach`, `Shutdown`) call `send_unbounded()`
///   and wake `gpu-scheduler` via `Condvar::notify_one()` in microseconds (0-5 ms polling eliminated).
struct SchedQueueInner {
    state: Mutex<SchedQueueState>,
    cvar: Condvar,
    sem: Semaphore,
}

#[derive(Clone)]
struct SchedTx(Arc<SchedQueueInner>);

struct SchedRx(Arc<SchedQueueInner>);

#[allow(clippy::large_enum_variant)]
enum RecvStatus {
    Msg(SchedCmd),
    Empty,
    Closed,
}

fn sched_channel(cap: usize) -> (SchedTx, SchedRx) {
    let inner = Arc::new(SchedQueueInner {
        state: Mutex::new(SchedQueueState { queue: VecDeque::with_capacity(cap), closed: false }),
        cvar: Condvar::new(),
        sem: Semaphore::new(cap),
    });
    (SchedTx(inner.clone()), SchedRx(inner))
}

impl SchedTx {
    async fn send(&self, cmd: SchedCmd) -> Result<()> {
        let permit = self.0.sem.acquire().await.map_err(|_| anyhow::anyhow!("scheduler stopped"))?;
        let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.closed {
            bail!("scheduler stopped");
        }
        st.queue.push_back((cmd, true));
        permit.forget();
        drop(st);
        self.0.cvar.notify_one();
        Ok(())
    }

    fn blocking_send(&self, cmd: SchedCmd) -> Result<()> {
        tokio::runtime::Handle::current().block_on(self.send(cmd))
    }

    fn send_unbounded(&self, cmd: SchedCmd) -> Result<()> {
        let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.closed {
            bail!("scheduler stopped");
        }
        st.queue.push_back((cmd, false));
        drop(st);
        self.0.cvar.notify_one();
        Ok(())
    }
}

impl SchedRx {
    fn try_recv(&self) -> RecvStatus {
        let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cmd, has_permit)) = st.queue.pop_front() {
            if has_permit {
                self.0.sem.add_permits(1);
            }
            RecvStatus::Msg(cmd)
        } else if st.closed {
            RecvStatus::Closed
        } else {
            RecvStatus::Empty
        }
    }

    fn recv_timeout(&self, timeout: Duration) -> RecvStatus {
        let deadline = Instant::now() + timeout;
        let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some((cmd, has_permit)) = st.queue.pop_front() {
                if has_permit {
                    self.0.sem.add_permits(1);
                }
                return RecvStatus::Msg(cmd);
            }
            if st.closed {
                return RecvStatus::Closed;
            }
            let now = Instant::now();
            if now >= deadline {
                return RecvStatus::Empty;
            }
            let (guard, res) = self
                .0
                .cvar
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            st = guard;
            if res.timed_out() && st.queue.is_empty() {
                return if st.closed { RecvStatus::Closed } else { RecvStatus::Empty };
            }
        }
    }
}

impl Drop for SchedRx {
    fn drop(&mut self) {
        let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        st.closed = true;
        st.queue.clear();
        drop(st);
        self.0.sem.close();
        self.0.cvar.notify_all();
    }
}

struct ActiveConn {
    conn_id: u64,
    egress_tx: tokio_mpsc::Sender<Out>,
    evict_tx: Option<oneshot::Sender<(u16, String)>>,
    voice_mode: Arc<AtomicBool>,
    canvas_mode: bool,
    epoch: Arc<AtomicU64>,
    interject_until_ms: u64,
}

/// Handle to a running TLS 1.3 WSS multi-user server.
pub struct WssServerHandle {
    pub local_addr: SocketAddr,
    draining: Arc<AtomicBool>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    accept_task: tokio::task::JoinHandle<()>,
    sched_thread: Option<std::thread::JoinHandle<()>>,
    sched_tx: SchedTx,
}

impl WssServerHandle {
    /// Immediately evicts an active or held session by Control Plane `sid`, sending a WebSocket
    /// Close frame (e.g., `4002 Payment Required`) and zeroizing its VRAM slot with no sticky hold.
    pub fn evict_session(&self, sid: impl Into<String>, code: u16, reason: impl Into<String>) {
        let _ = self.sched_tx.send_unbounded(SchedCmd::Evict {
            sid: sid.into(),
            code,
            reason: reason.into(),
        });
    }

    /// Initiates graceful drain: flips `BootStage::Draining` (HTTP 503 for new clients), waits up
    /// to `timeout` for both active AND detached sticky-reconnect slots to finish/expire, then
    /// shuts down the GPU scheduler cleanly.
    pub async fn drain_and_shutdown(mut self, timeout: Duration, progress: &BootProgress) {
        self.draining.store(true, Ordering::Release);
        progress.set_stage(BootStage::Draining);
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            let snap = progress.snapshot();
            if snap.capacity.used_slots == 0 && snap.capacity.held_slots == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let _ = self.sched_tx.send_unbounded(SchedCmd::Shutdown);
        let _ = self.accept_task.await;
        if let Some(h) = self.sched_thread.take() {
            let _ = h.join();
        }
    }
}

/// Loads a rustls TLS 1.3/1.2 `ServerConfig` from PEM certificate chain and private key files.
pub fn load_tls_config(cert_path: &Path, key_path: &Path) -> Result<Arc<ServerConfig>> {
    let cert_file = std::fs::File::open(cert_path).with_context(|| format!("opening TLS cert {}", cert_path.display()))?;
    let certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut BufReader::new(cert_file))
        .collect::<std::result::Result<_, _>>()
        .context("parsing TLS certificate PEM")?;
    ensure!(!certs.is_empty(), "no certificates found in {}", cert_path.display());

    let key_file = std::fs::File::open(key_path).with_context(|| format!("opening TLS key {}", key_path.display()))?;
    let key: PrivateKeyDer<'static> = rustls_pemfile::private_key(&mut BufReader::new(key_file))
        .context("parsing TLS private key PEM")?
        .context("no private key found in TLS key PEM")?;

    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let cfg = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .context("configuring TLS protocol versions")?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .context("building rustls ServerConfig")?;
    Ok(Arc::new(cfg))
}

/// Generates an ephemeral in-memory self-signed TLS 1.3 certificate (zero disk writes) and returns
/// `(ServerConfig, spki_sha256)` formatted as `sha256/<standard-base64>` matching `mac-client`'s
/// `SpkiPinVerifier`.
pub fn generate_ephemeral_tls(sans: &[String]) -> Result<(Arc<ServerConfig>, String)> {
    let mut subject_alt_names = vec!["localhost".to_string(), "127.0.0.1".to_string()];
    for s in sans {
        if !s.is_empty() && !subject_alt_names.iter().any(|x| x == s) {
            subject_alt_names.push(s.clone());
        }
    }
    let cert = rcgen::generate_simple_self_signed(subject_alt_names).context("generating ephemeral TLS cert")?;
    let cert_der = cert.cert.der().to_vec();
    let spki_pin = format_cert_spki_pin(&cert_der)?;
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(cert.key_pair.serialize_der()));
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let cfg = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .context("configuring ephemeral TLS protocol versions")?
        .with_no_client_auth()
        .with_single_cert(vec![CertificateDer::from(cert_der)], key_der)
        .context("building ephemeral rustls ServerConfig")?;
    Ok((Arc::new(cfg), spki_pin))
}

/// Computes `sha256/<standard-base64>` over the DER-encoded `SubjectPublicKeyInfo` TLV of an X.509 cert.
pub fn format_cert_spki_pin(cert_der: &[u8]) -> Result<String> {
    let spki = extract_x509_spki(cert_der)?;
    let digest = Sha256::digest(spki);
    Ok(format!("sha256/{}", base64::engine::general_purpose::STANDARD.encode(digest)))
}

type DerTlv<'a> = (u8, &'a [u8], &'a [u8], &'a [u8]);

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
    Ok((tag, &input[..hdr + len], &input[hdr..hdr + len], &input[hdr + len..]))
}

fn extract_x509_spki(cert_der: &[u8]) -> Result<&[u8]> {
    let (tag, _, cert_body, _) = der_next(cert_der)?;
    ensure!(tag == 0x30, "expected Certificate SEQUENCE");
    let (tbs_tag, _, mut cur, _) = der_next(cert_body)?;
    ensure!(tbs_tag == 0x30, "expected TBSCertificate SEQUENCE");
    if cur.first() == Some(&0xA0) {
        let (_, _, _, rest) = der_next(cur)?;
        cur = rest;
    }
    for _ in 0..5 {
        let (_, _, _, rest) = der_next(cur)?;
        cur = rest;
    }
    let (spki_tag, spki_full, _, _) = der_next(cur)?;
    ensure!(spki_tag == 0x30, "expected SubjectPublicKeyInfo SEQUENCE");
    Ok(spki_full)
}

/// Starts the production TLS 1.3 WSS `/v1/stream` listener backed by `scheduler` and optional `stt`.
pub async fn spawn_wss_server(
    cfg: WssServerConfig,
    mut scheduler: MultiUserScheduler,
    stt: Option<Arc<SttWorker>>,
    stt_rx: Option<std_mpsc::Receiver<SttOutput>>,
) -> Result<WssServerHandle> {
    let tls_cfg = match cfg.tls_config {
        Some(c) => c,
        None => load_tls_config(&cfg.tls_cert, &cfg.tls_key)?,
    };
    let acceptor = TlsAcceptor::from(tls_cfg);
    let listener = TcpListener::bind(cfg.bind)
        .await
        .with_context(|| format!("binding WSS server on {}", cfg.bind))?;
    let local_addr = listener.local_addr()?;

    let (sched_tx, sched_rx) = sched_channel(256);
    let max_conns = (scheduler.max_slots() * 4).max(16);
    let conn_sem = Arc::new(tokio::sync::Semaphore::new(max_conns));
    let draining = Arc::new(AtomicBool::new(false));
    let progress = cfg.progress.clone();
    let stt_for_sched = stt.clone();
    let epoch_start = Instant::now();

    // Forward STT outputs directly into the scheduler wakeup channel so `gpu-scheduler` wakes
    // instantaneously on speech/barge-in/pause instead of polling every 5 ms.
    if let Some(rx) = stt_rx {
        let stt_sched_tx = sched_tx.clone();
        std::thread::Builder::new().name("stt-forward".into()).spawn(move || {
            for out in rx {
                if stt_sched_tx.send_unbounded(SchedCmd::Stt(out)).is_err() {
                    break;
                }
            }
        })?;
    }

    // Dedicated GPU scheduler thread owns `MultiUserScheduler` (all GPU work serialized here).
    let sched_thread = std::thread::Builder::new().name("gpu-scheduler".into()).spawn(move || {
        let mut conns: HashMap<usize, ActiveConn> = HashMap::new();
        let mut next_conn_id = 1u64;
        let mut last_sweep = Instant::now();
        let mut running = true;

        while running {
            // 1. Drain control/event/STT commands without blocking when GPU work is ready;
            //    when idle, sleep on Condvar until next command, wake timer, or 250 ms sweep.
            let now_s = epoch_start.elapsed().as_secs_f64();
            let has_work = scheduler.has_any_work(now_s);
            let first = if has_work {
                match sched_rx.try_recv() {
                    RecvStatus::Msg(c) => Some(c),
                    RecvStatus::Empty => None,
                    RecvStatus::Closed => break,
                }
            } else {
                let sweep_rem = Duration::from_millis(250).saturating_sub(last_sweep.elapsed());
                let wake_rem = scheduler
                    .next_wake_s()
                    .map(|w| Duration::from_secs_f64((w - now_s).clamp(0.001, 0.25)));
                let wait = wake_rem.map_or(sweep_rem, |w| w.min(sweep_rem)).max(Duration::from_millis(1));
                match sched_rx.recv_timeout(wait) {
                    RecvStatus::Msg(c) => Some(c),
                    RecvStatus::Empty => None,
                    RecvStatus::Closed => break,
                }
            };

            let mut next_cmd = first;
            while let Some(cmd) = next_cmd {
                let now = Instant::now();
                let now_s = epoch_start.elapsed().as_secs_f64();
                match cmd {
                    SchedCmd::Attach { claims, egress_tx, evict_tx, voice_mode, epoch, reply } => {
                        let res = scheduler.attach(
                            claims.sub,
                            claims.sid,
                            claims.resume,
                            Some(claims.max_idle_s),
                            claims.trace_opt_in,
                            now,
                        );
                        match res {
                            Ok(outcome) => {
                                let slot_id = match outcome {
                                    AttachOutcome::Fresh { slot_id } | AttachOutcome::Resumed { slot_id } => slot_id,
                                };
                                let conn_id = next_conn_id;
                                next_conn_id += 1;
                                if let Some(stt_w) = &stt_for_sched {
                                    match outcome {
                                        AttachOutcome::Fresh { .. } => stt_w.attach_slot(slot_id, conn_id),
                                        AttachOutcome::Resumed { .. } => stt_w.rebind_slot(slot_id, conn_id),
                                    }
                                }
                                let _ = egress_tx.try_send(Out::Hello);
                                conns.insert(
                                    slot_id,
                                    ActiveConn {
                                        conn_id,
                                        egress_tx,
                                        evict_tx: Some(evict_tx),
                                        voice_mode,
                                        canvas_mode: false,
                                        epoch,
                                        interject_until_ms: 0,
                                    },
                                );
                                scheduler.sync_health(&progress);
                                let _ = reply.send(Ok((outcome, conn_id)));
                            }
                            Err(e) => {
                                let _ = reply.send(Err(e));
                            }
                        }
                    }
                    SchedCmd::Detach { slot_id, conn_id } => {
                        if conns.get(&slot_id).is_some_and(|c| c.conn_id == conn_id) {
                            conns.remove(&slot_id);
                            let _ = scheduler.detach(slot_id, now);
                            scheduler.sync_health(&progress);
                        }
                    }
                    SchedCmd::Evict { sid, code, reason } => {
                        if let Some(slot_id) = scheduler.find_slot_by_sid(&sid) {
                            if let Some(mut conn) = conns.remove(&slot_id)
                                && let Some(tx) = conn.evict_tx.take()
                            {
                                // Dedicated oneshot preempts queued data frames even if egress_tx is full.
                                let _ = tx.send((code, reason));
                            }
                            if let Some(stt_w) = &stt_for_sched {
                                stt_w.reset_slot(slot_id);
                            }
                            let _ = scheduler.close_slot(slot_id);
                            scheduler.sync_health(&progress);
                        }
                    }
                    SchedCmd::Deliver { slot_id, conn_id, event, now_s, active_app } => {
                        if conns.get(&slot_id).is_some_and(|c| c.conn_id == conn_id) {
                            if matches!(event, Event::Typed(_) | Event::Heard(_))
                                && let Some(c) = conns.get_mut(&slot_id)
                            {
                                c.interject_until_ms = 0;
                                if c.voice_mode.load(Ordering::Acquire) {
                                    let new_ep = c.epoch.fetch_add(1, Ordering::SeqCst) + 1;
                                    let _ = c.egress_tx.try_send(Out::StopSound { epoch: new_ep });
                                }
                            }
                            let _ = scheduler.deliver(slot_id, event, now, now_s, active_app);
                        }
                    }
                    SchedCmd::PassiveFrame { slot_id, conn_id, frame, now_s } => {
                        if conns.get(&slot_id).is_some_and(|c| c.conn_id == conn_id) {
                            let _ = scheduler.ingest_video_frame(slot_id, frame, now, now_s);
                        }
                    }
                    SchedCmd::UserInput { slot_id, conn_id, kind, now_s } => {
                        if conns.get(&slot_id).is_some_and(|c| c.conn_id == conn_id) {
                            let _ = scheduler.notify_user_input(slot_id, &kind, now, now_s);
                        }
                    }
                    SchedCmd::NativeZoom { slot_id, conn_id, enabled } => {
                        if conns.get(&slot_id).is_some_and(|c| c.conn_id == conn_id) {
                            let _ = scheduler.set_client_native_zoom(slot_id, enabled);
                        }
                    }
                    SchedCmd::CanvasMode { slot_id, conn_id, enabled } => {
                        if let Some(c) = conns.get_mut(&slot_id)
                            && c.conn_id == conn_id
                        {
                            c.canvas_mode = enabled;
                        }
                    }
                    SchedCmd::Stt(out) => {
                        let now_ms = epoch_start.elapsed().as_millis() as u64;
                        match out {
                            SttOutput::VadBargeIn { slot_id, conn_id, .. } => {
                                if let Some(c) = conns.get(&slot_id)
                                    && c.conn_id == conn_id
                                    && now_ms >= c.interject_until_ms
                                    && c.voice_mode.load(Ordering::Acquire)
                                {
                                    let new_ep = c.epoch.fetch_add(1, Ordering::SeqCst) + 1;
                                    let _ = c.egress_tx.try_send(Out::StopSound { epoch: new_ep });
                                }
                            }
                            SttOutput::Word { slot_id, conn_id, word } => {
                                if let Some(c) = conns.get(&slot_id)
                                    && c.conn_id == conn_id
                                {
                                    if now_ms >= c.interject_until_ms && c.voice_mode.load(Ordering::Acquire) {
                                        let new_ep = c.epoch.fetch_add(1, Ordering::SeqCst) + 1;
                                        let _ = c.egress_tx.try_send(Out::StopSound { epoch: new_ep });
                                    }
                                    let _ = c.egress_tx.try_send(Out::Word(word.clone()));
                                    let _ = scheduler.deliver(slot_id, Event::Word(word), now, now_s, None);
                                }
                            }
                            SttOutput::Pause { slot_id, conn_id } => {
                                if let Some(c) = conns.get_mut(&slot_id)
                                    && c.conn_id == conn_id
                                {
                                    c.interject_until_ms = 0;
                                    let _ = c.egress_tx.try_send(Out::Pause);
                                    let _ = scheduler.deliver(slot_id, Event::Pause, now, now_s, None);
                                }
                            }
                        }
                    }
                    SchedCmd::Shutdown => {
                        running = false;
                        break;
                    }
                }
                next_cmd = match sched_rx.try_recv() {
                    RecvStatus::Msg(c) => Some(c),
                    RecvStatus::Empty => None,
                    RecvStatus::Closed => {
                        running = false;
                        None
                    }
                };
            }
            if !running {
                break;
            }

            // 2. Sweep expired detached/idle slots every 250 ms & zeroize VRAM.
            if last_sweep.elapsed() >= Duration::from_millis(250) {
                last_sweep = Instant::now();
                if let Ok(closed) = scheduler.sweep_expired(last_sweep)
                    && !closed.is_empty()
                {
                    for id in closed {
                        conns.remove(&id);
                        if let Some(stt_w) = &stt_for_sched {
                            stt_w.reset_slot(id);
                        }
                    }
                    scheduler.sync_health(&progress);
                }
            }

            // 3. Execute one GPU scheduler tick (P0 -> P1-TinyInteractive -> P1-Decode(B=1..8) -> P1-Interactive -> P2-Passive).
            let now = Instant::now();
            let now_s = epoch_start.elapsed().as_secs_f64();
            match scheduler.tick(now, now_s) {
                Ok((worked, outputs)) => {
                    let mut slow_slots = Vec::new();
                    for (slot_id, outs) in outputs {
                        if let Some(c) = conns.get_mut(&slot_id) {
                            for o in outs {
                                if matches!(o, Out::Interject) {
                                    c.interject_until_ms = epoch_start.elapsed().as_millis() as u64 + 1800;
                                }
                                if c.egress_tx.try_send(o).is_err() {
                                    // Never silently drop protocol frames: detach & drop egress_tx so
                                    // the slow client disconnects cleanly and can sticky-reconnect.
                                    slow_slots.push(slot_id);
                                    break;
                                }
                            }
                        }
                    }
                    for slot_id in slow_slots {
                        conns.remove(&slot_id);
                        let _ = scheduler.detach(slot_id, now);
                        scheduler.sync_health(&progress);
                    }
                    if worked {
                        scheduler.sync_health(&progress);
                    }
                }
                Err(e) => {
                    eprintln!("[gpu-scheduler] tick error: {e:#}");
                }
            }
        }
    })?;

    let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
    let verifier = cfg.verifier.clone();
    let accept_draining = draining.clone();
    let accept_progress = cfg.progress.clone();
    let accept_sched_tx = sched_tx.clone();
    let accept_stt = stt;

    let accept_task = tokio::spawn(async move {
        loop {
            let accepted = tokio::select! {
                _ = &mut shutdown_rx => break,
                res = listener.accept() => res,
            };
            let Ok((tcp, _peer)) = accepted else { continue };
            let Ok(permit) = conn_sem.clone().try_acquire_owned() else {
                drop(tcp);
                continue;
            };
            let _ = tcp.set_nodelay(true);

            let acceptor = acceptor.clone();
            let verifier = verifier.clone();
            let draining = accept_draining.clone();
            let progress = accept_progress.clone();
            let sched_tx = accept_sched_tx.clone();
            let stt = accept_stt.clone();

            tokio::spawn(async move {
                let _permit = permit;
                if let Err(e) = handle_wss_client(tcp, acceptor, verifier, draining, progress, sched_tx, stt, epoch_start).await {
                    eprintln!("[wss] client session closed: {e:#}");
                }
            });
        }
    });

    Ok(WssServerHandle {
        local_addr,
        draining,
        shutdown_tx: Some(shutdown_tx),
        accept_task,
        sched_thread: Some(sched_thread),
        sched_tx,
    })
}

fn reject_http(status: StatusCode, body: &str) -> ErrorResponse {
    HttpResponse::builder()
        .status(status)
        .header("Content-Type", "text/plain")
        .body(Some(body.to_string()))
        .unwrap()
}

/// Peeks at the unverified `resume` flag of a structurally valid 3-segment JWT so transient
/// HTTP 503 capacity rejections happen BEFORE `JwtVerifier::verify()` records (and burns) `jti`.
fn peek_jwt_resume(token: &str) -> Option<bool> {
    let mut parts = token.split('.');
    let (_, payload_b64, _, None) = (parts.next()?, parts.next()?, parts.next()?, parts.next()) else {
        return None;
    };
    let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(payload_b64).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&payload).ok()?;
    Some(v.get("resume").and_then(|r| r.as_bool()).unwrap_or(false))
}

#[allow(clippy::too_many_arguments)]
async fn handle_wss_client(
    tcp: tokio::net::TcpStream,
    acceptor: TlsAcceptor,
    verifier: Arc<JwtVerifier>,
    draining: Arc<AtomicBool>,
    progress: Arc<BootProgress>,
    sched_tx: SchedTx,
    stt: Option<Arc<SttWorker>>,
    epoch_start: Instant,
) -> Result<()> {
    let tls_stream = tokio::time::timeout(Duration::from_secs(10), acceptor.accept(tcp))
        .await
        .context("TLS handshake timeout")?
        .context("TLS handshake failed")?;
    let verified_claims: Arc<std::sync::Mutex<Option<JwtClaims>>> = Arc::new(std::sync::Mutex::new(None));
    let claims_slot = verified_claims.clone();

    let ws = tokio::time::timeout(
        Duration::from_secs(10),
        accept_hdr_async(tls_stream, move |req: &Request, resp: Response| {
            if req.uri().path() != "/v1/stream" {
                return Err(reject_http(StatusCode::NOT_FOUND, "not found"));
            }
            if draining.load(Ordering::Acquire) {
                return Err(reject_http(StatusCode::SERVICE_UNAVAILABLE, "pod draining"));
            }
            let Some(auth_val) = req.headers().get("authorization").and_then(|v| v.to_str().ok()) else {
                return Err(reject_http(StatusCode::UNAUTHORIZED, "missing Authorization header"));
            };
            let Some(token) = auth_val.strip_prefix("Bearer ").or_else(|| auth_val.strip_prefix("bearer ")) else {
                return Err(reject_http(StatusCode::UNAUTHORIZED, "expected Bearer token"));
            };
            let token = token.trim();
            // Fast-path capacity pre-check BEFORE `verifier.verify()` so a transient 503 never
            // permanently burns the client's single-use `jti` replay token.
            let snap = progress.snapshot();
            let slots_full = (snap.capacity.used_slots + snap.capacity.held_slots) >= snap.capacity.max_slots;
            if slots_full && peek_jwt_resume(token) == Some(false) {
                return Err(reject_http(StatusCode::SERVICE_UNAVAILABLE, "all inference slots full"));
            }
            let claims = match verifier.verify(token) {
                Ok(c) => c,
                Err(e) => return Err(reject_http(StatusCode::UNAUTHORIZED, &format!("invalid JWT: {e}"))),
            };
            *claims_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(claims);
            Ok(resp)
        }),
    )
    .await
    .context("WebSocket upgrade timeout")?
    .context("WebSocket upgrade rejected or failed")?;

    let claims = verified_claims
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .context("missing verified JWT claims after handshake")?;

    let (egress_tx, mut egress_rx) = tokio_mpsc::channel::<Out>(128);
    let (evict_tx, mut evict_rx) = oneshot::channel::<(u16, String)>();
    let voice_mode = Arc::new(AtomicBool::new(false));
    let epoch = Arc::new(AtomicU64::new(0));
    let (reply_tx, reply_rx) = oneshot::channel();
    sched_tx
        .send(SchedCmd::Attach {
            claims,
            egress_tx,
            evict_tx,
            voice_mode: voice_mode.clone(),
            epoch,
            reply: reply_tx,
        })
        .await
        .map_err(|_| anyhow::anyhow!("scheduler stopped"))?;

    let (outcome, conn_id) = match reply_rx.await.context("scheduler dropped attach reply")? {
        Ok(o) => o,
        Err(e) => {
            let (mut ws_tx, _) = ws.split();
            let (code, reason) = match e.downcast_ref::<AttachError>() {
                Some(AttachError::CapacityFull) => (
                    tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode::Again,
                    "all slots busy",
                ),
                Some(AttachError::ResumeNotFound) => (
                    tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode::Policy,
                    "resume session not found or expired",
                ),
                None => (
                    tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode::Again,
                    "attach failed",
                ),
            };
            let _ = ws_tx
                .send(Message::Close(Some(CloseFrame {
                    code,
                    reason: reason.into(),
                })))
                .await;
            bail!("{e:#}");
        }
    };
    let slot_id = match outcome {
        AttachOutcome::Fresh { slot_id } | AttachOutcome::Resumed { slot_id } => slot_id,
    };

    let (mut ws_tx, mut ws_rx) = ws.split();
    let (evict_done_tx, mut evict_done_rx) = oneshot::channel::<()>();
    let writer = tokio::spawn(async move {
        loop {
            tokio::select! {
                biased;
                res = &mut evict_rx => {
                    if let Ok((code, reason)) = res {
                        let _ = ws_tx
                            .send(Message::Close(Some(CloseFrame {
                                code: CloseCode::Library(code),
                                reason: reason.into(),
                            })))
                            .await;
                        let _ = ws_tx.flush().await;
                        let _ = evict_done_tx.send(());
                    }
                    break;
                }
                maybe_out = egress_rx.recv() => {
                    let Some(out) = maybe_out else { break };
                    let Ok(bytes) = encode_frame(&out, &[]) else { break };
                    if ws_tx.send(Message::Binary(bytes.into())).await.is_err() {
                        break;
                    }
                }
            }
        }
    });

    // Dedicated CPU decode queue per connection so PNG decompression never blocks the async reader or GPU loop.
    let (raw_tx, mut raw_rx) = tokio_mpsc::channel::<(ToEngine, Vec<u8>, f64)>(32);
    let sched_tx_dec = sched_tx.clone();
    let decoder = tokio::task::spawn_blocking(move || {
        let mut wire_rx = Receiver::default();
        let mut clock_offset = 0.0f64;
        while let Some((msg, payload, recv_at)) = raw_rx.blocking_recv() {
            let Ok(arrived) = wire_rx.decode(msg, payload) else {
                continue;
            };
            match arrived {
                Arrived::Clock(client_at) => {
                    clock_offset = recv_at - client_at;
                }
                Arrived::Event(mut ev) => {
                    adjust_event_clock(&mut ev, clock_offset);
                    let _ = sched_tx_dec.blocking_send(SchedCmd::Deliver {
                        slot_id,
                        conn_id,
                        event: ev,
                        now_s: recv_at,
                        active_app: None,
                    });
                }
                Arrived::FrameWithApp { mut frame, active_app } => {
                    frame.at += clock_offset;
                    let _ = sched_tx_dec.blocking_send(SchedCmd::Deliver {
                        slot_id,
                        conn_id,
                        event: Event::Frame(frame),
                        now_s: recv_at,
                        active_app,
                    });
                }
                Arrived::PerformedWithApp { id, at, active_app, output } => {
                    let ev = match output {
                        Some(out) => Event::PerformedOutput { id, at: at + clock_offset, output: out },
                        None => Event::Performed { id, at: at + clock_offset },
                    };
                    let _ = sched_tx_dec.blocking_send(SchedCmd::Deliver {
                        slot_id,
                        conn_id,
                        event: ev,
                        now_s: recv_at,
                        active_app,
                    });
                }
                Arrived::PassiveFrame(mut frame) => {
                    frame.at += clock_offset;
                    let _ = sched_tx_dec.blocking_send(SchedCmd::PassiveFrame {
                        slot_id,
                        conn_id,
                        frame,
                        now_s: recv_at,
                    });
                }
                Arrived::CanvasEvent { id, event, data, .. } => {
                    let _ = sched_tx_dec.blocking_send(SchedCmd::Deliver {
                        slot_id,
                        conn_id,
                        event: Event::CanvasEvent { id, event, data },
                        now_s: recv_at,
                        active_app: None,
                    });
                }
                Arrived::UserInput { kind, .. } => {
                    let _ = sched_tx_dec.blocking_send(SchedCmd::UserInput {
                        slot_id,
                        conn_id,
                        kind,
                        now_s: recv_at,
                    });
                }
                Arrived::NativeZoom(enabled) => {
                    let _ = sched_tx_dec.blocking_send(SchedCmd::NativeZoom {
                        slot_id,
                        conn_id,
                        enabled,
                    });
                }
                Arrived::CanvasMode(enabled) => {
                    let _ = sched_tx_dec.blocking_send(SchedCmd::CanvasMode {
                        slot_id,
                        conn_id,
                        enabled,
                    });
                }
                Arrived::Sound(_) | Arrived::VoiceMode(_) => {}
            }
        }
    });

    loop {
        let frame_res = tokio::select! {
            _ = &mut evict_done_rx => break,
            next = ws_rx.next() => match next {
                Some(r) => r,
                None => break,
            },
        };
        let msg = match frame_res {
            Ok(m) => m,
            Err(_) => break,
        };
        match msg {
            Message::Binary(bin) => {
                let Ok((to_engine, payload)) = decode_frame::<ToEngine>(&bin) else {
                    break;
                };
                match to_engine {
                    ToEngine::Sound => {
                        if let Some(stt_w) = &stt {
                            let _ = stt_w.push_audio(slot_id, conn_id, crate::hear::from_bytes(&payload));
                        }
                    }
                    ToEngine::VoiceMode { enabled } => {
                        voice_mode.store(enabled, Ordering::Release);
                    }
                    other => {
                        let recv_at = epoch_start.elapsed().as_secs_f64();
                        if raw_tx.send((other, payload, recv_at)).await.is_err() {
                            break;
                        }
                    }
                }
            }
            Message::Close(_) => break,
            Message::Ping(_) | Message::Pong(_) | Message::Text(_) | Message::Frame(_) => {}
        }
    }

    drop(raw_tx);
    let _ = decoder.await;
    let _ = sched_tx.send_unbounded(SchedCmd::Detach { slot_id, conn_id });
    writer.abort();
    Ok(())
}

fn adjust_event_clock(ev: &mut Event, offset: f64) {
    match ev {
        Event::Frame(f) => f.at += offset,
        Event::Performed { at, .. } | Event::PerformedOutput { at, .. } => *at += offset,
        _ => {}
    }
}
