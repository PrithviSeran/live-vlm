//! Lock-free boot-progress tracker and zero-dependency HTTP `/ping` + `/health` server.
//!
//! Designed to bind within `< 50 ms` of process start (before touching CUDA or storage) so RunPod
//! readiness probes, the Cloud Control Plane, and the Mac client UI can observe real-time weight
//! loading progress, throughput, ETA, and live multi-user slot capacity.
//!
//! Unified contract across `Fast BF16 Boot`, `Parallel Multi-User H200`, and `Cloud Orchestration`:
//! - `GET /ping` -> `204 No Content` (empty body + `X-Boot-*` headers) while loading; `200 OK` when
//!   ready; `503 Service Unavailable` when draining or fatal error.
//! - `GET /health` -> `202 Accepted` (or `204` if `?probe=runpod`, `503` if `?strict=1`) with full
//!   JSON progress while loading; `200 OK` when ready; `503` when draining or error.

use anyhow::{Context, Result};
use serde::Serialize;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BootStage {
    Init,
    AllocatingHbm,
    LoadingGpuWeights,
    WaitingStt,
    WarmingGraphs,
    Ready,
    Draining,
    Error,
}

impl BootStage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Init => "init",
            Self::AllocatingHbm => "allocating_hbm",
            Self::LoadingGpuWeights => "loading_gpu_weights",
            Self::WaitingStt => "waiting_stt",
            Self::WarmingGraphs => "warming_graphs",
            Self::Ready => "ready",
            Self::Draining => "draining",
            Self::Error => "error",
        }
    }

    pub fn status_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Draining => "draining",
            Self::Error => "error",
            _ => "loading",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct HealthComponents {
    pub gpu_weights_ready: bool,
    pub stt_ready: bool,
    pub ngram_mmap_ready: bool,
    pub ngram_gpu_ready: bool,
    pub graphs_warmed: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct HealthModelInfo {
    pub format: String,
    pub revision: Option<String>,
    pub adapter_sha256: Option<String>,
    pub dtype: String,
    pub mtp_k: usize,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct HealthCapacity {
    pub used_slots: usize,
    pub held_slots: usize,
    pub max_slots: usize,
    pub active_decoding: usize,
    pub active_prefilling: usize,
    pub p50_step_ms: f64,
    pub p90_step_ms: f64,
    pub p50_ttft_ms: f64,
    pub stt_avg_ms_per_80ms: f64,
    pub vram_used_gib: f64,
    pub vram_total_gib: f64,
    pub ngram_gpu: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct HealthSnapshot {
    pub status: &'static str,
    pub ready: bool,
    pub pod_id: String,
    pub commit: String,
    pub boot_stage: BootStage,
    pub boot_progress_pct: f64,
    pub bytes_loaded: u64,
    pub bytes_total: u64,
    pub throughput_gbps: f64,
    pub eta_s: f64,
    pub elapsed_s: f64,
    pub components: HealthComponents,
    pub model: HealthModelInfo,
    pub capacity: HealthCapacity,
    pub spki_sha256: Option<String>,
    pub active_session_ids: Vec<String>,
    pub held_session_ids: Vec<String>,
    pub draining: bool,
    pub error: Option<String>,
}

#[derive(Debug)]
struct HealthMeta {
    pod_id: String,
    commit: String,
    stage: BootStage,
    load_started_at: Option<Instant>,
    model: HealthModelInfo,
    capacity: HealthCapacity,
    spki_sha256: Option<String>,
    active_session_ids: Vec<String>,
    held_session_ids: Vec<String>,
    error: Option<String>,
}

/// Thread-safe, lock-free-on-hot-path boot and runtime health tracker.
#[derive(Debug)]
pub struct BootProgress {
    started_at: Instant,
    bytes_loaded: AtomicU64,
    bytes_total: AtomicU64,
    gpu_weights_ready: AtomicBool,
    stt_ready: AtomicBool,
    ngram_mmap_ready: AtomicBool,
    ngram_gpu_ready: AtomicBool,
    graphs_warmed: AtomicBool,
    used_slots: AtomicUsize,
    held_slots: AtomicUsize,
    max_slots: AtomicUsize,
    active_decoding: AtomicUsize,
    active_prefilling: AtomicUsize,
    draining: AtomicBool,
    meta: RwLock<HealthMeta>,
}

impl Default for BootProgress {
    fn default() -> Self {
        Self::new(
            std::env::var("RUNPOD_POD_ID").unwrap_or_else(|_| "local".into()),
            option_env!("LIVE_VLM_COMMIT").unwrap_or("dev").to_string(),
            1,
        )
    }
}

impl BootProgress {
    pub fn new(pod_id: String, commit: String, max_slots: usize) -> Self {
        Self {
            started_at: Instant::now(),
            bytes_loaded: AtomicU64::new(0),
            bytes_total: AtomicU64::new(0),
            gpu_weights_ready: AtomicBool::new(false),
            stt_ready: AtomicBool::new(false),
            ngram_mmap_ready: AtomicBool::new(false),
            ngram_gpu_ready: AtomicBool::new(false),
            graphs_warmed: AtomicBool::new(false),
            used_slots: AtomicUsize::new(0),
            held_slots: AtomicUsize::new(0),
            max_slots: AtomicUsize::new(max_slots.max(1)),
            active_decoding: AtomicUsize::new(0),
            active_prefilling: AtomicUsize::new(0),
            draining: AtomicBool::new(false),
            meta: RwLock::new(HealthMeta {
                pod_id,
                commit,
                stage: BootStage::Init,
                load_started_at: None,
                model: HealthModelInfo::default(),
                capacity: HealthCapacity { max_slots: max_slots.max(1), ..Default::default() },
                spki_sha256: None,
                active_session_ids: Vec::new(),
                held_session_ids: Vec::new(),
                error: None,
            }),
        }
    }

    pub fn is_ready(&self) -> bool {
        let m = self.meta.read().unwrap_or_else(|e| e.into_inner());
        m.stage == BootStage::Ready && !self.draining.load(Ordering::Acquire)
    }

    pub fn active_decoding_count(&self) -> usize {
        self.active_decoding.load(Ordering::Acquire)
    }

    pub fn set_spki_sha256(&self, pin: impl Into<String>) {
        let mut m = self.meta.write().unwrap_or_else(|e| e.into_inner());
        m.spki_sha256 = Some(pin.into());
    }

    pub fn set_session_ids(&self, active: Vec<String>, held: Vec<String>) {
        let mut m = self.meta.write().unwrap_or_else(|e| e.into_inner());
        m.active_session_ids = active;
        m.held_session_ids = held;
    }

    pub fn set_stage(&self, stage: BootStage) {
        let mut m = self.meta.write().unwrap_or_else(|e| e.into_inner());
        if stage == BootStage::LoadingGpuWeights && m.load_started_at.is_none() {
            m.load_started_at = Some(Instant::now());
        }
        if stage == BootStage::Draining {
            self.draining.store(true, Ordering::Release);
        }
        m.stage = stage;
    }

    pub fn set_error(&self, msg: impl Into<String>) {
        let mut m = self.meta.write().unwrap_or_else(|e| e.into_inner());
        m.stage = BootStage::Error;
        m.error = Some(msg.into());
    }

    pub fn set_bytes_total(&self, total: u64) {
        self.bytes_total.store(total, Ordering::Release);
    }

    pub fn add_bytes_loaded(&self, delta: u64) {
        self.bytes_loaded.fetch_add(delta, Ordering::Relaxed);
    }

    pub fn set_bytes_loaded(&self, loaded: u64) {
        self.bytes_loaded.store(loaded, Ordering::Release);
    }

    pub fn set_gpu_weights_ready(&self, ready: bool) {
        self.gpu_weights_ready.store(ready, Ordering::Release);
    }

    pub fn set_stt_ready(&self, ready: bool) {
        self.stt_ready.store(ready, Ordering::Release);
    }

    pub fn set_ngram_mmap_ready(&self, ready: bool) {
        self.ngram_mmap_ready.store(ready, Ordering::Release);
    }

    pub fn set_ngram_gpu_ready(&self, ready: bool) {
        self.ngram_gpu_ready.store(ready, Ordering::Release);
    }

    pub fn set_graphs_warmed(&self, ready: bool) {
        self.graphs_warmed.store(ready, Ordering::Release);
    }

    pub fn set_model_info(&self, info: HealthModelInfo) {
        let mut m = self.meta.write().unwrap_or_else(|e| e.into_inner());
        m.model = info;
    }

    pub fn set_max_slots(&self, max_slots: usize) {
        self.max_slots.store(max_slots.max(1), Ordering::Release);
    }

    pub fn set_slot_counts(&self, used: usize, held: usize, decoding: usize, prefilling: usize) {
        self.used_slots.store(used, Ordering::Release);
        self.held_slots.store(held, Ordering::Release);
        self.active_decoding.store(decoding, Ordering::Release);
        self.active_prefilling.store(prefilling, Ordering::Release);
    }

    pub fn inc_used_slots(&self) {
        self.used_slots.fetch_add(1, Ordering::AcqRel);
    }

    pub fn dec_used_slots(&self) {
        let mut cur = self.used_slots.load(Ordering::Acquire);
        while cur > 0 {
            match self.used_slots.compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
    }

    pub fn set_vram(&self, used_gib: f64, total_gib: f64) {
        let mut m = self.meta.write().unwrap_or_else(|e| e.into_inner());
        m.capacity.vram_used_gib = used_gib;
        m.capacity.vram_total_gib = total_gib;
    }

    pub fn set_latency_metrics(&self, p50_step_ms: f64, p90_step_ms: f64, p50_ttft_ms: f64, stt_avg_ms_per_80ms: f64) {
        let mut m = self.meta.write().unwrap_or_else(|e| e.into_inner());
        m.capacity.p50_step_ms = p50_step_ms;
        m.capacity.p90_step_ms = p90_step_ms;
        m.capacity.p50_ttft_ms = p50_ttft_ms;
        m.capacity.stt_avg_ms_per_80ms = stt_avg_ms_per_80ms;
    }

    pub fn snapshot(&self) -> HealthSnapshot {
        let m = self.meta.read().unwrap_or_else(|e| e.into_inner());
        let elapsed_s = self.started_at.elapsed().as_secs_f64();
        let bytes_loaded = self.bytes_loaded.load(Ordering::Acquire);
        let bytes_total = self.bytes_total.load(Ordering::Acquire);
        let stage = m.stage;
        let ready = stage == BootStage::Ready && !self.draining.load(Ordering::Acquire);
        let progress_pct = if ready {
            100.0
        } else if bytes_total > 0 {
            ((bytes_loaded as f64 / bytes_total as f64) * 100.0).clamp(0.0, 99.9)
        } else {
            match stage {
                BootStage::Init => 0.0,
                BootStage::AllocatingHbm => 2.0,
                BootStage::LoadingGpuWeights => 5.0,
                BootStage::WaitingStt => 92.0,
                BootStage::WarmingGraphs => 96.0,
                BootStage::Ready => 100.0,
                BootStage::Draining | BootStage::Error => 0.0,
            }
        };
        let load_elapsed = m.load_started_at.map_or(elapsed_s, |t| t.elapsed().as_secs_f64()).max(1e-3);
        let throughput_gbps = if bytes_loaded > 0 { (bytes_loaded as f64 / 1e9) / load_elapsed } else { 0.0 };
        let eta_s = if ready {
            0.0
        } else if bytes_total > bytes_loaded && throughput_gbps > 1e-4 {
            ((bytes_total - bytes_loaded) as f64 / 1e9) / throughput_gbps
        } else {
            0.0
        };
        let ngram_gpu = self.ngram_gpu_ready.load(Ordering::Acquire);
        let mut cap = m.capacity.clone();
        cap.used_slots = self.used_slots.load(Ordering::Acquire);
        cap.held_slots = self.held_slots.load(Ordering::Acquire);
        cap.max_slots = self.max_slots.load(Ordering::Acquire);
        cap.active_decoding = self.active_decoding.load(Ordering::Acquire);
        cap.active_prefilling = self.active_prefilling.load(Ordering::Acquire);
        cap.ngram_gpu = ngram_gpu;

        HealthSnapshot {
            status: stage.status_str(),
            ready,
            pod_id: m.pod_id.clone(),
            commit: m.commit.clone(),
            boot_stage: stage,
            boot_progress_pct: (progress_pct * 100.0).round() / 100.0,
            bytes_loaded,
            bytes_total,
            throughput_gbps: (throughput_gbps * 100.0).round() / 100.0,
            eta_s: (eta_s * 10.0).round() / 10.0,
            elapsed_s: (elapsed_s * 10.0).round() / 10.0,
            components: HealthComponents {
                gpu_weights_ready: self.gpu_weights_ready.load(Ordering::Acquire),
                stt_ready: self.stt_ready.load(Ordering::Acquire),
                ngram_mmap_ready: self.ngram_mmap_ready.load(Ordering::Acquire),
                ngram_gpu_ready: ngram_gpu,
                graphs_warmed: self.graphs_warmed.load(Ordering::Acquire),
            },
            model: m.model.clone(),
            capacity: cap,
            spki_sha256: m.spki_sha256.clone(),
            active_session_ids: m.active_session_ids.clone(),
            held_session_ids: m.held_session_ids.clone(),
            draining: self.draining.load(Ordering::Acquire),
            error: m.error.clone(),
        }
    }
}

/// Handle to the background `/ping` + `/health` HTTP server. Stops cleanly on drop.
pub struct HealthServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl HealthServer {
    pub fn start(bind: &str, progress: Arc<BootProgress>) -> Result<Self> {
        let listener = TcpListener::bind(bind).with_context(|| format!("binding health server on {bind}"))?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = stop.clone();
        let handle = std::thread::Builder::new()
            .name("engine-health".into())
            .spawn(move || {
                while !stop_flag.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let _ = handle_conn(stream, &progress);
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(10));
                        }
                        Err(_) => std::thread::sleep(Duration::from_millis(20)),
                    }
                }
            })
            .context("spawning health server thread")?;
        Ok(Self { addr, stop, handle: Some(handle) })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }
}

impl Drop for HealthServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn handle_conn(mut stream: TcpStream, progress: &BootProgress) -> Result<()> {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("/");
    if method != "GET" && method != "HEAD" {
        write!(
            stream,
            "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )?;
        return Ok(());
    }
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let snap = progress.snapshot();
    let extra_headers = format!(
        "X-Boot-Stage: {}\r\nX-Boot-Progress-Pct: {:.2}\r\nX-Boot-Eta-Seconds: {:.1}\r\nX-Used-Slots: {}\r\n",
        snap.boot_stage.as_str(),
        snap.boot_progress_pct,
        snap.eta_s,
        snap.capacity.used_slots,
    );

    match path {
        "/ping" => {
            if snap.ready {
                let body = r#"{"status":"ok"}"#;
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra_headers}Connection: close\r\n\r\n{}",
                    body.len(),
                    if method == "HEAD" { "" } else { body }
                )?;
            } else if snap.boot_stage == BootStage::Draining || snap.boot_stage == BootStage::Error {
                write!(
                    stream,
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n{extra_headers}Connection: close\r\n\r\n"
                )?;
            } else {
                // RFC 9110: 204 No Content MUST NOT contain a message body.
                write!(stream, "HTTP/1.1 204 No Content\r\n{extra_headers}Connection: close\r\n\r\n")?;
            }
        }
        "/health" | "/health/status" => {
            let probe_runpod = query.split('&').any(|kv| kv == "probe=runpod");
            let strict = query.split('&').any(|kv| kv == "strict=1");
            if probe_runpod && !snap.ready && snap.boot_stage != BootStage::Draining && snap.boot_stage != BootStage::Error {
                write!(stream, "HTTP/1.1 204 No Content\r\n{extra_headers}Connection: close\r\n\r\n")?;
                return Ok(());
            }
            let status_line = if snap.ready {
                "HTTP/1.1 200 OK"
            } else if snap.boot_stage == BootStage::Draining || snap.boot_stage == BootStage::Error || strict {
                "HTTP/1.1 503 Service Unavailable"
            } else if path == "/health/status" {
                "HTTP/1.1 200 OK"
            } else {
                "HTTP/1.1 202 Accepted"
            };
            let body = serde_json::to_string(&snap)?;
            write!(
                stream,
                "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra_headers}Connection: close\r\n\r\n{}",
                body.len(),
                if method == "HEAD" { "" } else { &body }
            )?;
        }
        "/metrics" => {
            let body = format!(
                "# TYPE engine_ready gauge\nengine_ready {}\n\
                 # TYPE engine_slots_used gauge\nengine_slots_used {}\n\
                 # TYPE engine_slots_held gauge\nengine_slots_held {}\n\
                 # TYPE engine_slots_max gauge\nengine_slots_max {}\n\
                 # TYPE engine_active_decoding gauge\nengine_active_decoding {}\n\
                 # TYPE engine_active_prefilling gauge\nengine_active_prefilling {}\n\
                 # TYPE engine_p50_step_ms gauge\nengine_p50_step_ms {:.3}\n\
                 # TYPE engine_p90_step_ms gauge\nengine_p90_step_ms {:.3}\n\
                 # TYPE engine_vram_used_gib gauge\nengine_vram_used_gib {:.3}\n\
                 # TYPE engine_boot_progress_pct gauge\nengine_boot_progress_pct {:.2}\n",
                usize::from(snap.ready),
                snap.capacity.used_slots,
                snap.capacity.held_slots,
                snap.capacity.max_slots,
                snap.capacity.active_decoding,
                snap.capacity.active_prefilling,
                snap.capacity.p50_step_ms,
                snap.capacity.p90_step_ms,
                snap.capacity.vram_used_gib,
                snap.boot_progress_pct,
            );
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                if method == "HEAD" { "" } else { &body }
            )?;
        }
        _ => {
            write!(stream, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")?;
        }
    }
    let _ = stream.flush();
    Ok(())
}
