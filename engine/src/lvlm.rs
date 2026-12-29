//! `.lvlm` v1 aligned binary checkpoint format, parallel `ChunkSource` abstraction (`PosixPreadSource`
//! and `HttpRangeSource`), offline packer (`pack_checkpoint`), and zero-copy slab loader.
//!
//! See `Fast BF16 Boot and Auto-Start design.md` (Stages B2, B3, B5).

use crate::config::Config;
use crate::health::{BootProgress, BootStage};
use crate::weights::{MappedTensor, Weights};
use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const LVLM_FORMAT: &str = "lvlm";
pub const LVLM_VERSION: u32 = 1;
pub const TENSOR_ALIGN: usize = 4_096;
pub const SLAB_ALIGN: usize = 2 * 1024 * 1024;
/// Default target slab size (~4.54 GiB -> 16 slabs for Qwen4-35B-A3B BF16).
pub const DEFAULT_TARGET_SLAB_BYTES: usize = 4_875_878_400;

fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlabEntry {
    pub slab_id: usize,
    pub file: String,
    pub dtype: String,
    pub byte_len: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NgramManifestEntry {
    pub file: String,
    pub byte_len: u64,
    pub part_rows: usize,
    pub num_parts: usize,
    pub width: usize,
    pub dtype: String,
    pub multipliers: Vec<i64>,
    pub sizes: Vec<i64>,
    pub offsets: Vec<i64>,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorEntry {
    pub slab_id: usize,
    pub offset: u64,
    pub byte_len: u64,
    pub shape: Vec<usize>,
    pub dtype: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LvlmManifest {
    pub format: String,
    pub version: u32,
    pub dtype: String,
    pub alignment_bytes: usize,
    pub slab_alignment_bytes: usize,
    pub source_model_revision: Option<String>,
    pub source_adapter_sha256: Option<String>,
    pub engine_compat_min: String,
    pub gpu_slabs: Vec<SlabEntry>,
    pub ngram_file: Option<NgramManifestEntry>,
    pub tensors: BTreeMap<String, TensorEntry>,
}

pub fn parse_dtype(s: &str) -> Result<DType> {
    match s {
        "bf16" | "BF16" => Ok(DType::BF16),
        "f16" | "F16" => Ok(DType::F16),
        "f32" | "F32" => Ok(DType::F32),
        other => bail!("unsupported .lvlm dtype {other:?}"),
    }
}

pub fn dtype_name(dt: DType) -> Result<&'static str> {
    match dt {
        DType::BF16 => Ok("bf16"),
        DType::F16 => Ok("f16"),
        DType::F32 => Ok("f32"),
        other => bail!("unsupported .lvlm dtype {other:?}"),
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("hashing {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

// ---------------------------------------------------------------- ChunkSource abstraction (B3 + B5)

/// Storage-agnostic byte-range reader backing both local/network-volume POSIX `pread` and
/// parallel HTTP-Range streaming (Cloudflare R2 / S3 / local test HTTP server).
pub trait ChunkSource: Send + Sync {
    fn fetch_manifest(&self) -> Result<Vec<u8>>;
    fn file_len(&self, file: &str) -> Result<u64>;
    fn read_range(&self, file: &str, offset: u64, dst: &mut [u8]) -> Result<()>;
    fn advise_done(&self, _file: &str) {}
}

/// Lock-free POSIX `pread` source sharing one read-only FD per slab file.
pub struct PosixPreadSource {
    dir: PathBuf,
    files: Mutex<HashMap<String, Arc<File>>>,
}

impl PosixPreadSource {
    pub fn new(dir: PathBuf) -> Self {
        Self { dir, files: Mutex::new(HashMap::new()) }
    }

    fn open_file(&self, file: &str) -> Result<Arc<File>> {
        let mut guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(f) = guard.get(file) {
            return Ok(f.clone());
        }
        let path = self.dir.join(file);
        let f = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        #[cfg(target_os = "linux")]
        unsafe {
            use std::os::fd::AsRawFd;
            libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL | libc::POSIX_FADV_WILLNEED);
        }
        let arc = Arc::new(f);
        guard.insert(file.to_string(), arc.clone());
        Ok(arc)
    }
}

impl ChunkSource for PosixPreadSource {
    fn fetch_manifest(&self) -> Result<Vec<u8>> {
        let path = self.dir.join("manifest.lvlm.json");
        std::fs::read(&path).with_context(|| format!("reading {}", path.display()))
    }

    fn file_len(&self, file: &str) -> Result<u64> {
        Ok(self.open_file(file)?.metadata()?.len())
    }

    fn read_range(&self, file: &str, offset: u64, dst: &mut [u8]) -> Result<()> {
        let f = self.open_file(file)?;
        pread_exact(&f, offset, dst).with_context(|| format!("pread {file} @ {offset} ({} B)", dst.len()))
    }

    fn advise_done(&self, file: &str) {
        #[cfg(target_os = "linux")]
        {
            if let Some(f) = self.files.lock().unwrap_or_else(|e| e.into_inner()).get(file) {
                unsafe {
                    use std::os::fd::AsRawFd;
                    libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = file;
    }
}

#[cfg(unix)]
fn pread_exact(file: &File, mut offset: u64, mut dst: &mut [u8]) -> Result<()> {
    use std::os::unix::fs::FileExt;
    while !dst.is_empty() {
        let n = file.read_at(dst, offset)?;
        ensure!(n > 0, "unexpected EOF in pread at offset {offset} with {} bytes remaining", dst.len());
        offset += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}

#[cfg(not(unix))]
fn pread_exact(file: &File, offset: u64, dst: &mut [u8]) -> Result<()> {
    use std::io::Seek;
    let mut f = file.try_clone()?;
    f.seek(std::io::SeekFrom::Start(offset))?;
    f.read_exact(dst)?;
    Ok(())
}

/// Zero-dependency HTTP/1.1 Range-GET `ChunkSource` with exponential backoff retry and
/// `3x`-median speculative hedging (for local HTTP tests, private proxy endpoints, and HTTP CDNs).
/// Note: HTTPS URLs can be routed through a local TLS sidecar or upgraded with `rustls` when
/// `--features server` is enabled.
pub struct HttpRangeSource {
    host: String,
    port: u16,
    base_path: String,
    auth_header: Option<String>,
    max_retries: usize,
    timeout: Duration,
    median_ms_ewma: AtomicU64,
}

impl HttpRangeSource {
    pub fn parse(base_url: &str, auth_header: Option<String>) -> Result<Self> {
        let rest = base_url
            .strip_prefix("http://")
            .ok_or_else(|| anyhow::anyhow!("HttpRangeSource requires http:// URL (got {base_url:?})"))?;
        let (host_port, path) = rest.split_once('/').unwrap_or((rest, ""));
        let (host, port) = match host_port.rsplit_once(':') {
            Some((h, p)) => (h.to_string(), p.parse::<u16>().context("bad port in HTTP URL")?),
            None => (host_port.to_string(), 80),
        };
        let base_path = format!("/{}", path.trim_matches('/'));
        Ok(Self {
            host,
            port,
            base_path: if base_path == "/" { String::new() } else { base_path },
            auth_header,
            max_retries: 4,
            timeout: Duration::from_secs(15),
            median_ms_ewma: AtomicU64::new(0),
        })
    }

    fn url_path(&self, file: &str) -> String {
        format!("{}/{}", self.base_path, file.trim_start_matches('/'))
    }

    fn single_get(&self, path: &str, range: Option<(u64, u64)>, timeout: Duration) -> Result<(u16, Vec<u8>)> {
        let mut stream = TcpStream::connect((self.host.as_str(), self.port))
            .with_context(|| format!("connecting to {}:{}", self.host, self.port))?;
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
        let mut req = format!("GET {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n", self.host, self.port);
        if let Some((start, end_incl)) = range {
            req.push_str(&format!("Range: bytes={start}-{end_incl}\r\n"));
        }
        if let Some(auth) = &self.auth_header {
            req.push_str(&format!("Authorization: {auth}\r\n"));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes())?;
        stream.flush()?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line)?;
        let code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .with_context(|| format!("invalid HTTP status line: {status_line:?}"))?;
        let mut content_len: Option<usize> = None;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line)?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':')
                && k.eq_ignore_ascii_case("content-length")
            {
                content_len = v.trim().parse().ok();
            }
        }
        let mut body = match content_len {
            Some(n) => {
                let mut b = vec![0u8; n];
                reader.read_exact(&mut b)?;
                b
            }
            None => {
                let mut b = Vec::new();
                reader.read_to_end(&mut b)?;
                b
            }
        };
        if let Some(n) = content_len {
            ensure!(body.len() == n, "truncated HTTP body: got {} expected {n}", body.len());
        }
        let _ = &mut body;
        Ok((code, body))
    }

    fn get_with_retry(&self, path: &str, range: Option<(u64, u64)>) -> Result<Vec<u8>> {
        let mut last_err = None;
        for attempt in 0..=self.max_retries {
            let t0 = Instant::now();
            // Hedged attempt: if a previous EWMA exists and we're on attempt 0 with a range request,
            // cap first attempt timeout at 3x EWMA (floor 250 ms) on retries to cut stragglers.
            let ewma = self.median_ms_ewma.load(Ordering::Relaxed);
            let call_timeout = if attempt == 0 && ewma >= 50 {
                Duration::from_millis((ewma * 3).clamp(250, self.timeout.as_millis() as u64))
            } else {
                self.timeout
            };
            match self.single_get(path, range, call_timeout) {
                Ok((200 | 206, body)) => {
                    let ms = t0.elapsed().as_millis() as u64;
                    let prev = self.median_ms_ewma.load(Ordering::Relaxed);
                    let next = if prev == 0 { ms.max(1) } else { (prev * 7 + ms) / 8 };
                    self.median_ms_ewma.store(next.max(1), Ordering::Relaxed);
                    return Ok(body);
                }
                Ok((code, _)) if code == 429 || code >= 500 => {
                    last_err = Some(anyhow::anyhow!("HTTP {code} fetching {path}"));
                }
                Ok((code, _)) => bail!("non-retryable HTTP {code} fetching {path}"),
                Err(e) => {
                    last_err = Some(e);
                }
            }
            if attempt < self.max_retries {
                let backoff_ms = (25u64 << attempt).min(1_000);
                std::thread::sleep(Duration::from_millis(backoff_ms));
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("HTTP fetch failed for {path}")))
    }
    pub fn fetch_file(&self, file: &str) -> Result<Vec<u8>> {
        self.get_with_retry(&self.url_path(file), None)
    }
}

impl ChunkSource for HttpRangeSource {
    fn fetch_manifest(&self) -> Result<Vec<u8>> {
        self.get_with_retry(&self.url_path("manifest.lvlm.json"), None)
    }

    fn file_len(&self, file: &str) -> Result<u64> {
        let path = self.url_path(file);
        let mut stream = TcpStream::connect((self.host.as_str(), self.port))?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;
        write!(stream, "HEAD {path} HTTP/1.1\r\nHost: {}:{}\r\n", self.host, self.port)?;
        if let Some(auth) = &self.auth_header {
            write!(stream, "Authorization: {auth}\r\n")?;
        }
        write!(stream, "Connection: close\r\n\r\n")?;
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let code: u16 = line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .with_context(|| format!("malformed HTTP HEAD status line: {line:?}"))?;
        ensure!(code == 200, "HEAD {path} returned HTTP {code}");
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':')
                && k.eq_ignore_ascii_case("content-length")
            {
                return v.trim().parse::<u64>().context("invalid Content-Length");
            }
        }
        bail!("HEAD {path} missing Content-Length")
    }

    fn read_range(&self, file: &str, offset: u64, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end_incl = offset + dst.len() as u64 - 1;
        let body = self.get_with_retry(&self.url_path(file), Some((offset, end_incl)))?;
        ensure!(
            body.len() == dst.len(),
            "HTTP Range {file}@{offset}..={end_incl}: expected {} B, got {} B",
            dst.len(),
            body.len()
        );
        dst.copy_from_slice(&body);
        Ok(())
    }
}

// ---------------------------------------------------------------- Loaded `.lvlm` Packed Checkpoint

/// Loaded `.lvlm` v1 checkpoint: pre-allocated contiguous GPU/host slabs with O(1) zero-copy tensor views,
/// plus zero-copy mmapped contiguous `ngram.lvlm`.
pub struct PackedCheckpoint {
    pub manifest: LvlmManifest,
    /// One contiguous 1D `Tensor` per GPU slab (BF16 or F32), kept alive by zero-copy `narrow()` views.
    slabs: Vec<Tensor>,
    /// Zero-copy mmapped `ngram.lvlm` (if present in the checkpoint).
    ngram_mapped: Option<MappedTensor>,
}

impl PackedCheckpoint {
    pub fn open_dir(
        dir: &Path,
        device: &Device,
        expected_dtype: DType,
        progress: Option<&Arc<BootProgress>>,
        verify_sha256: bool,
    ) -> Result<Self> {
        let source = Arc::new(PosixPreadSource::new(dir.to_path_buf()));
        let mut ckpt = Self::open_source(source, device, expected_dtype, progress, verify_sha256)?;
        if let Some(ng) = &ckpt.manifest.ngram_file {
            let ng_path = dir.join(&ng.file);
            let dt = parse_dtype(&ng.dtype)?;
            let total_rows = ng.part_rows * ng.num_parts;
            let mapped = MappedTensor::from_file(&ng_path, 0, ng.byte_len as usize, vec![total_rows, ng.width], dt)?;
            if let Some(p) = progress {
                p.set_ngram_mmap_ready(true);
            }
            ckpt.ngram_mapped = Some(mapped);
        }
        Ok(ckpt)
    }

    pub fn open_source(
        source: Arc<dyn ChunkSource>,
        device: &Device,
        expected_dtype: DType,
        progress: Option<&Arc<BootProgress>>,
        verify_sha256: bool,
    ) -> Result<Self> {
        let raw_manifest = source.fetch_manifest()?;
        let manifest: LvlmManifest = serde_json::from_slice(&raw_manifest).context("parsing manifest.lvlm.json")?;
        ensure!(
            manifest.format == LVLM_FORMAT && manifest.version == LVLM_VERSION,
            "unsupported .lvlm manifest: format={} version={}",
            manifest.format,
            manifest.version
        );
        let manifest_dt = parse_dtype(&manifest.dtype)?;
        ensure!(
            manifest_dt == expected_dtype,
            ".lvlm checkpoint dtype {:?} does not match requested {:?}",
            manifest_dt,
            expected_dtype
        );
        let total_bytes: u64 = manifest.gpu_slabs.iter().map(|s| s.byte_len).sum();
        if let Some(p) = progress {
            p.set_bytes_total(total_bytes);
            p.set_stage(BootStage::AllocatingHbm);
        }
        // Validate every slab's physical size before touching CUDA or reading bytes (rejects truncated files cleanly).
        for slab in &manifest.gpu_slabs {
            let actual = source.file_len(&slab.file)?;
            ensure!(
                actual == slab.byte_len,
                "corrupt/truncated .lvlm slab {}: file size {} != manifest {}",
                slab.file,
                actual,
                slab.byte_len
            );
        }
        for (name, t) in &manifest.tensors {
            let slab = manifest
                .gpu_slabs
                .get(t.slab_id)
                .with_context(|| format!("tensor {name} references invalid slab_id {}", t.slab_id))?;
            ensure!(
                t.offset.checked_add(t.byte_len).is_some_and(|end| end <= slab.byte_len),
                "tensor {name} range {}+{} exceeds slab {} length {}",
                t.offset,
                t.byte_len,
                slab.file,
                slab.byte_len
            );
            let dt = parse_dtype(&t.dtype)?;
            ensure!(
                (t.offset as usize).is_multiple_of(dt.size_in_bytes()),
                "tensor {name} offset {} not aligned to {:?}",
                t.offset,
                dt
            );
        }

        if let Some(p) = progress {
            p.set_stage(BootStage::LoadingGpuWeights);
        }

        #[cfg(feature = "cuda")]
        let slabs = if let Device::Cuda(cuda_dev) = device {
            crate::cuda::loader::load_slabs_cuda(cuda_dev, &manifest, &source, progress, verify_sha256)?
        } else {
            load_slabs_host(&manifest, &source, device, progress, verify_sha256)?
        };
        #[cfg(not(feature = "cuda"))]
        let slabs = load_slabs_host(&manifest, &source, device, progress, verify_sha256)?;

        if let Some(p) = progress {
            p.set_gpu_weights_ready(true);
        }
        Ok(Self { manifest, slabs, ngram_mapped: None })
    }

    pub fn has(&self, name: &str) -> bool {
        self.manifest.tensors.contains_key(name)
    }

    /// Zero-copy `narrow().reshape()` view directly into the pre-allocated contiguous slab `Tensor`.
    pub fn get(&self, name: &str) -> Result<Tensor> {
        let entry = self
            .manifest
            .tensors
            .get(name)
            .with_context(|| format!("packed tensor {name:?} missing from manifest.lvlm.json"))?;
        let dt = parse_dtype(&entry.dtype)?;
        let elem_bytes = dt.size_in_bytes();
        let elem_off = (entry.offset as usize) / elem_bytes;
        let elem_len = (entry.byte_len as usize) / elem_bytes;
        let expected_elems: usize = entry.shape.iter().product();
        ensure!(
            elem_len == expected_elems,
            "tensor {name} byte_len {} ({elem_len} elems) != shape {:?} ({expected_elems} elems)",
            entry.byte_len,
            entry.shape
        );
        let slab = &self.slabs[entry.slab_id];
        Ok(slab.narrow(0, elem_off, elem_len)?.reshape(entry.shape.as_slice())?)
    }

    pub fn ngram_mapped(&self) -> Option<(&NgramManifestEntry, &MappedTensor)> {
        Some((self.manifest.ngram_file.as_ref()?, self.ngram_mapped.as_ref()?))
    }
}

/// Multi-threaded parallel `ChunkSource` reader for CPU / Metal (and verification tests).
fn load_slabs_host(
    manifest: &LvlmManifest,
    source: &Arc<dyn ChunkSource>,
    device: &Device,
    progress: Option<&Arc<BootProgress>>,
    verify_sha256: bool,
) -> Result<Vec<Tensor>> {
    let threads = std::env::var("ENGINE_LOADER_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(16)
        .clamp(1, 32);
    let stripe_bytes: usize = 16 * 1024 * 1024;
    let mut out = Vec::with_capacity(manifest.gpu_slabs.len());

    for slab in &manifest.gpu_slabs {
        let dt = parse_dtype(&slab.dtype)?;
        let byte_len = slab.byte_len as usize;
        let mut buf = vec![0u8; byte_len];
        let num_stripes = byte_len.div_ceil(stripe_bytes).max(1);
        let next_stripe = AtomicUsize::new(0);
        let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        let worker_count = threads.min(num_stripes);

        std::thread::scope(|s| {
            let base_ptr = buf.as_mut_ptr() as usize;
            for _ in 0..worker_count {
                let source = source.clone();
                let file = slab.file.as_str();
                let next_stripe = &next_stripe;
                let first_err = &first_err;
                s.spawn(move || {
                    loop {
                        if first_err.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                            break;
                        }
                        let idx = next_stripe.fetch_add(1, Ordering::Relaxed);
                        if idx >= num_stripes {
                            break;
                        }
                        let off = idx * stripe_bytes;
                        let len = (byte_len - off).min(stripe_bytes);
                        // SAFETY: disjoint `[off, off + len)` sub-slices inside `buf` bounded by `byte_len`.
                        let dst = unsafe { std::slice::from_raw_parts_mut((base_ptr + off) as *mut u8, len) };
                        match source.read_range(file, off as u64, dst) {
                            Ok(()) => {
                                if let Some(p) = progress {
                                    p.add_bytes_loaded(len as u64);
                                }
                            }
                            Err(e) => {
                                let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                break;
                            }
                        }
                    }
                });
            }
        });
        if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }
        source.advise_done(&slab.file);
        if verify_sha256 {
            let got = hex_encode(&Sha256::digest(&buf));
            ensure!(got == slab.sha256, "SHA-256 mismatch for {}: got {got}, expected {}", slab.file, slab.sha256);
        }
        let elems = byte_len / dt.size_in_bytes();
        let cpu_t = Tensor::from_raw_buffer(&buf, dt, &[elems], &Device::Cpu)?;
        let dev_t = if device.is_cpu() { cpu_t } else { cpu_t.to_device(device)? };
        out.push(dev_t);
    }
    Ok(out)
}

// ---------------------------------------------------------------- Offline `merge-pack` Writer (Stage B2)

pub struct PackOptions {
    pub target_slab_bytes: usize,
    pub revision: Option<String>,
    pub adapter_sha256: Option<String>,
    /// Use 4 KB slab padding instead of 2 MB for tiny test fixtures so test dirs stay compact.
    pub slab_align: usize,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            target_slab_bytes: DEFAULT_TARGET_SLAB_BYTES,
            revision: None,
            adapter_sha256: None,
            slab_align: SLAB_ALIGN,
        }
    }
}

struct SlabBuilder {
    slab_id: usize,
    file: String,
    dtype: DType,
    writer: std::io::BufWriter<File>,
    hasher: Sha256,
    written: usize,
}

impl SlabBuilder {
    fn create(out_dir: &Path, slab_id: usize, file: String, dtype: DType) -> Result<Self> {
        let f = File::create(out_dir.join(&file))?;
        Ok(Self {
            slab_id,
            file,
            dtype,
            writer: std::io::BufWriter::with_capacity(4 * 1024 * 1024, f),
            hasher: Sha256::new(),
            written: 0,
        })
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.writer.write_all(bytes)?;
        self.hasher.update(bytes);
        self.written += bytes.len();
        Ok(())
    }

    fn pad_to(&mut self, align: usize) -> Result<()> {
        let target = align_up(self.written, align);
        let pad = target - self.written;
        if pad > 0 {
            let zeros = vec![0u8; pad.min(1 << 20)];
            let mut rem = pad;
            while rem > 0 {
                let n = rem.min(zeros.len());
                self.write_bytes(&zeros[..n])?;
                rem -= n;
            }
        }
        Ok(())
    }

    fn push_tensor(&mut self, name: &str, t: &Tensor, tensors: &mut BTreeMap<String, TensorEntry>) -> Result<()> {
        let t = t.to_device(&Device::Cpu)?.contiguous()?;
        ensure!(t.dtype() == self.dtype, "slab dtype {:?} != tensor {name} dtype {:?}", self.dtype, t.dtype());
        self.pad_to(TENSOR_ALIGN)?;
        let offset = self.written as u64;
        let raw = tensor_to_le_bytes(&t)?;
        self.write_bytes(&raw)?;
        tensors.insert(
            name.to_string(),
            TensorEntry {
                slab_id: self.slab_id,
                offset,
                byte_len: raw.len() as u64,
                shape: t.dims().to_vec(),
                dtype: dtype_name(self.dtype)?.to_string(),
            },
        );
        Ok(())
    }

    fn finish(mut self, slab_align: usize) -> Result<SlabEntry> {
        if self.written == 0 {
            self.write_bytes(&vec![0u8; TENSOR_ALIGN])?;
        }
        self.pad_to(slab_align)?;
        self.writer.flush()?;
        Ok(SlabEntry {
            slab_id: self.slab_id,
            file: self.file,
            dtype: dtype_name(self.dtype)?.to_string(),
            byte_len: self.written as u64,
            sha256: hex_encode(&self.hasher.finalize()),
        })
    }
}

fn tensor_to_le_bytes(t: &Tensor) -> Result<Vec<u8>> {
    let t = t.to_device(&Device::Cpu)?.contiguous()?;
    let (storage, layout) = t.storage_and_layout();
    let elems = t.elem_count();
    let start = layout.start_offset();
    match (&*storage, t.dtype()) {
        (candle_core::Storage::Cpu(candle_core::CpuStorage::BF16(v)), DType::BF16) => {
            let slice = &v[start..start + elems];
            let mut out = Vec::with_capacity(elems * 2);
            for &x in slice {
                out.extend_from_slice(&x.to_le_bytes());
            }
            Ok(out)
        }
        (candle_core::Storage::Cpu(candle_core::CpuStorage::F16(v)), DType::F16) => {
            let slice = &v[start..start + elems];
            let mut out = Vec::with_capacity(elems * 2);
            for &x in slice {
                out.extend_from_slice(&x.to_le_bytes());
            }
            Ok(out)
        }
        (candle_core::Storage::Cpu(candle_core::CpuStorage::F32(v)), DType::F32) => {
            let slice = &v[start..start + elems];
            let mut out = Vec::with_capacity(elems * 4);
            for &x in slice {
                out.extend_from_slice(&x.to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("unsupported tensor storage for .lvlm packing: {:?}", other.1),
    }
}

struct PackWriter<'a> {
    out_dir: &'a Path,
    main_dt: DType,
    target_slab_bytes: usize,
    slab_align: usize,
    next_slab_id: usize,
    main_slab: SlabBuilder,
    f32_slab: Option<SlabBuilder>,
    gpu_slabs: Vec<SlabEntry>,
    tensors: BTreeMap<String, TensorEntry>,
}

impl<'a> PackWriter<'a> {
    fn new(out_dir: &'a Path, main_dt: DType, opts: &PackOptions) -> Result<Self> {
        let main_slab = SlabBuilder::create(out_dir, 0, "gpu-000.lvlm".into(), main_dt)?;
        let (f32_slab, next_slab_id) = if main_dt != DType::F32 {
            (Some(SlabBuilder::create(out_dir, 1, "gpu-f32.lvlm".into(), DType::F32)?), 2)
        } else {
            (None, 1)
        };
        Ok(Self {
            out_dir,
            main_dt,
            target_slab_bytes: opts.target_slab_bytes,
            slab_align: opts.slab_align,
            next_slab_id,
            main_slab,
            f32_slab,
            gpu_slabs: Vec::new(),
            tensors: BTreeMap::new(),
        })
    }

    fn push_main(&mut self, name: &str, t: &Tensor) -> Result<()> {
        let est = t.elem_count() * self.main_dt.size_in_bytes();
        if self.main_slab.written > 0 && self.main_slab.written + est + TENSOR_ALIGN > self.target_slab_bytes {
            let id = self.next_slab_id;
            self.next_slab_id += 1;
            let finished = std::mem::replace(
                &mut self.main_slab,
                SlabBuilder::create(self.out_dir, id, format!("gpu-{id:03}.lvlm"), self.main_dt)?,
            );
            self.gpu_slabs.push(finished.finish(self.slab_align)?);
        }
        self.main_slab.push_tensor(name, t, &mut self.tensors)
    }

    fn push_f32(&mut self, name: &str, t: &Tensor) -> Result<()> {
        if let Some(sb) = self.f32_slab.as_mut() {
            sb.push_tensor(name, t, &mut self.tensors)
        } else {
            self.push_main(name, t)
        }
    }

    fn pack_rms(&mut self, w: &Weights, name: &str) -> Result<()> {
        let scale = (w.get(&format!("{name}.weight"))?.to_dtype(DType::F32)? + 1.0)?;
        self.push_f32(&format!("{name}.scale_f32"), &scale)
    }

    fn pack_linear(&mut self, w: &Weights, name: &str, bias: bool) -> Result<()> {
        let wt = w.get(&format!("{name}.weight"))?.t()?.contiguous()?;
        self.push_main(&format!("{name}.weight_t"), &wt)?;
        if bias {
            self.push_main(&format!("{name}.bias"), &w.get(&format!("{name}.bias"))?)?;
        }
        Ok(())
    }

    fn pack_conv(&mut self, w: &Weights, name: &str) -> Result<()> {
        let kc = w.get(&format!("{name}.weight"))?.squeeze(1)?.t()?.contiguous()?;
        self.push_main(&format!("{name}.weight_kc"), &kc)
    }

    fn pack_stream_mix(&mut self, w: &Weights, name: &str, back: bool) -> Result<()> {
        let down = w.get(&format!("{name}.input_mix_weight_down.weight"))?;
        let down_and_back = if back {
            let b = w.get(&format!("{name}.block_inject_weight.weight"))?;
            Tensor::cat(&[&down, &b], 0)?
        } else {
            down
        };
        self.push_main(&format!("{name}.down_and_back"), &down_and_back)?;
        self.push_main(&format!("{name}.input_mix_weight_up.weight"), &w.get(&format!("{name}.input_mix_weight_up.weight"))?)?;
        self.pack_rms(w, &format!("{name}.hc_norm"))
    }

    fn pack_attn(&mut self, w: &Weights, name: &str) -> Result<Tensor> {
        let q = w.get(&format!("{name}.q_proj.weight"))?;
        let k = w.get(&format!("{name}.k_proj.weight"))?;
        let v = w.get(&format!("{name}.v_proj.weight"))?;
        let s = w.get(&format!("{name}.indexer.index_qk_proj.weight"))?;
        let qkv_s = Tensor::cat(&[&q, &k, &v, &s], 0)?;
        self.push_main(&format!("{name}.qkv_search_proj"), &qkv_s)?;
        self.push_main(&format!("{name}.o_proj.weight"), &w.get(&format!("{name}.o_proj.weight"))?)?;
        self.pack_rms(w, &format!("{name}.q_norm"))?;
        self.pack_rms(w, &format!("{name}.k_norm"))?;
        self.pack_rms(w, &format!("{name}.indexer.q_layernorm"))?;
        self.pack_rms(w, &format!("{name}.indexer.k_layernorm"))?;
        Ok(qkv_s)
    }

    fn pack_moe(&mut self, w: &Weights, name: &str) -> Result<()> {
        self.push_main(&format!("{name}.experts.gate_up_proj"), &w.get(&format!("{name}.experts.gate_up_proj"))?)?;
        self.push_main(&format!("{name}.experts.down_proj"), &w.get(&format!("{name}.experts.down_proj"))?)?;
        let router = w.get(&format!("{name}.gate.weight"))?;
        let sg = w.get(&format!("{name}.shared_expert_gate.weight"))?;
        self.push_main(&format!("{name}.router_and_sg_w"), &Tensor::cat(&[&router, &sg], 0)?)?;
        let s_gate = w.get(&format!("{name}.shared_expert.gate_proj.weight"))?;
        let s_up = w.get(&format!("{name}.shared_expert.up_proj.weight"))?;
        self.push_main(&format!("{name}.shared_gate_up"), &Tensor::cat(&[&s_gate, &s_up], 0)?)?;
        self.push_main(
            &format!("{name}.shared_expert.down_proj.weight"),
            &w.get(&format!("{name}.shared_expert.down_proj.weight"))?,
        )
    }

    fn pack_ln(&mut self, w: &Weights, name: &str) -> Result<()> {
        self.push_f32(&format!("{name}.weight_f32"), &w.get(&format!("{name}.weight"))?.to_dtype(DType::F32)?)?;
        self.push_f32(&format!("{name}.bias_f32"), &w.get(&format!("{name}.bias"))?.to_dtype(DType::F32)?)
    }

    fn finish(mut self) -> Result<(Vec<SlabEntry>, BTreeMap<String, TensorEntry>)> {
        self.gpu_slabs.push(self.main_slab.finish(self.slab_align)?);
        if let Some(sb) = self.f32_slab {
            self.gpu_slabs.push(sb.finish(self.slab_align)?);
        }
        self.gpu_slabs.sort_by_key(|s| s.slab_id);
        Ok((self.gpu_slabs, self.tensors))
    }
}

/// Packs a HuggingFace Qwen4 checkpoint (with optional FP32 LoRA adapter already attached to `w`)
/// into an aligned `.lvlm` v1 directory ready for zero-copy slab loading.
pub fn pack_checkpoint(
    src_dir: &Path,
    config: &Config,
    w: &Weights,
    out_dir: &Path,
    opts: &PackOptions,
) -> Result<LvlmManifest> {
    std::fs::create_dir_all(out_dir)?;
    std::fs::copy(src_dir.join("config.json"), out_dir.join("config.json"))
        .context("copying config.json into .lvlm directory")?;
    for tok_file in ["tiktoken.model", "tokenizer.json", "tokenizer_config.json"] {
        let src = src_dir.join(tok_file);
        if src.exists() {
            let _ = std::fs::copy(&src, out_dir.join(tok_file));
        }
    }

    let main_dt = w.dtype;
    let mut pw = PackWriter::new(out_dir, main_dt, opts)?;
    let c = &config.text_config;
    let root = "model.language_model";

    // 1. Language model layers + PLE N-gram table
    let mut ngram_entry: Option<NgramManifestEntry> = None;
    for (i, kind) in c.layer_types.iter().enumerate() {
        let name = format!("{root}.layers.{i}");
        if c.ple_layer_ids.contains(&(i + 1)) {
            let ple = format!("{name}.ple");
            let table = format!("{ple}.ple_embedding");
            let ints = |n: &str| -> Result<Vec<i64>> { Ok(w.raw(&format!("{table}.{n}"), &Device::Cpu)?.to_vec1()?) };
            let multipliers = ints("layer_multipliers")?;
            let sizes = ints("ngram_heads_vocab_sizes")?;
            let offsets = ints("ngram_heads_offsets")?;

            // Concatenate all PLE shards into one contiguous 2 MB-aligned `ngram.lvlm` file.
            let ng_file = "ngram.lvlm".to_string();
            let mut ng_writer = std::io::BufWriter::with_capacity(4 * 1024 * 1024, File::create(out_dir.join(&ng_file))?);
            let mut ng_hasher = Sha256::new();
            let mut part_rows = 0usize;
            let mut width = 0usize;
            let mut ng_dt = main_dt;
            let mut ng_written = 0u64;
            for shard_i in 0..c.split_ngram_parts {
                let key = format!("{table}.ngram_embedding.shard_{shard_i}.weight");
                let mapped = w.mapped(&key)?;
                ensure!(mapped.shape.len() == 2, "expected 2D ngram shard {key}");
                if shard_i == 0 {
                    part_rows = mapped.shape[0];
                    width = mapped.shape[1];
                    ng_dt = mapped.dtype;
                } else {
                    ensure!(mapped.shape == [part_rows, width] && mapped.dtype == ng_dt, "ngram shard {shard_i} shape/dtype mismatch");
                }
                let bytes = mapped.as_bytes();
                ng_writer.write_all(bytes)?;
                ng_hasher.update(bytes);
                ng_written += bytes.len() as u64;
            }
            ng_writer.flush()?;
            ngram_entry = Some(NgramManifestEntry {
                file: ng_file,
                byte_len: ng_written,
                part_rows,
                num_parts: c.split_ngram_parts,
                width,
                dtype: dtype_name(ng_dt)?.to_string(),
                multipliers,
                sizes,
                offsets,
                sha256: hex_encode(&ng_hasher.finalize()),
            });

            pw.pack_linear(w, &format!("{ple}.key_proj"), false)?;
            pw.pack_linear(w, &format!("{ple}.value_proj"), false)?;
            pw.pack_rms(w, &format!("{ple}.norm_key"))?;
            pw.pack_rms(w, &format!("{ple}.norm_query"))?;
            pw.pack_rms(w, &format!("{ple}.norm_conv"))?;
            pw.pack_conv(w, &format!("{ple}.conv1d"))?;
        }

        pw.pack_stream_mix(w, &format!("{name}.attn_hyper_connection"), true)?;
        if kind == "linear_attention" {
            let lin = format!("{name}.linear_attn");
            let qkv = w.get(&format!("{lin}.in_proj_qkv.weight"))?;
            let z = w.get(&format!("{lin}.in_proj_z.weight"))?;
            let a = w.get(&format!("{lin}.in_proj_a.weight"))?;
            let b = w.get(&format!("{lin}.in_proj_b.weight"))?;
            pw.push_main(&format!("{lin}.in_proj_all"), &Tensor::cat(&[&qkv, &z, &a, &b], 0)?)?;
            pw.push_main(&format!("{lin}.out_proj.weight"), &w.get(&format!("{lin}.out_proj.weight"))?)?;
            pw.pack_conv(w, &format!("{lin}.conv1d"))?;
            pw.push_f32(&format!("{lin}.decay_f32"), &w.raw(&format!("{lin}.A_log"), &w.device)?.to_dtype(DType::F32)?.exp()?)?;
            pw.push_f32(&format!("{lin}.dt_bias_f32"), &w.raw(&format!("{lin}.dt_bias"), &w.device)?.to_dtype(DType::F32)?)?;
            pw.push_f32(&format!("{lin}.norm.weight_f32"), &w.raw(&format!("{lin}.norm.weight"), &w.device)?.to_dtype(DType::F32)?)?;
        } else {
            let _ = pw.pack_attn(w, &format!("{name}.self_attn"))?;
        }
        pw.pack_stream_mix(w, &format!("{name}.mlp_hyper_connection"), true)?;
        pw.pack_moe(w, &format!("{name}.mlp"))?;
    }

    // 2. Embed, last_mix, lm_head
    pw.push_main(&format!("{root}.embed_tokens.weight"), &w.get(&format!("{root}.embed_tokens.weight"))?)?;
    pw.pack_stream_mix(w, &format!("{root}.hyper_connection_mixer"), false)?;
    pw.pack_linear(w, "lm_head", false)?;

    // 3. Optional native MTP head
    if w.has("mtp.fc_embedding.weight") {
        pw.pack_rms(w, "mtp.pre_fc_norm_embedding")?;
        pw.pack_rms(w, "mtp.pre_fc_norm_hidden")?;
        pw.push_main("mtp.fc_embedding.weight", &w.get("mtp.fc_embedding.weight")?)?;
        pw.push_main("mtp.fc_hidden.weight", &w.get("mtp.fc_hidden.weight")?)?;
        pw.pack_stream_mix(w, "mtp.layers.0.attn_hyper_connection", true)?;
        let mtp_qkv_s = pw.pack_attn(w, "mtp.layers.0.self_attn")?;
        let q_dim = c.num_attention_heads * 2 * c.head_dim;
        let kv_dim = c.num_key_value_heads * c.head_dim;
        let sk_off = q_dim + 2 * kv_dim + c.indexer_n_heads * c.indexer_head_dim;
        let kv_sk = Tensor::cat(
            &[
                &mtp_qkv_s.narrow(0, q_dim, 2 * kv_dim)?,
                &mtp_qkv_s.narrow(0, sk_off, c.indexer_head_dim)?,
            ],
            0,
        )?
        .contiguous()?;
        pw.push_main("mtp.layers.0.self_attn.kv_sk_proj", &kv_sk)?;
        pw.pack_stream_mix(w, "mtp.layers.0.mlp_hyper_connection", true)?;
        pw.pack_moe(w, "mtp.layers.0.mlp")?;
        pw.pack_stream_mix(w, "mtp.hyper_connection_mixer", false)?;
    }

    // 4. Vision encoder (`model.visual.*`)
    let vroot = "model.visual";
    for i in 0..config.vision_config.depth {
        let n = format!("{vroot}.blocks.{i}");
        pw.pack_ln(w, &format!("{n}.norm1"))?;
        pw.pack_linear(w, &format!("{n}.attn.qkv"), true)?;
        pw.pack_linear(w, &format!("{n}.attn.proj"), true)?;
        pw.pack_ln(w, &format!("{n}.norm2"))?;
        pw.pack_linear(w, &format!("{n}.mlp.linear_fc1"), true)?;
        pw.pack_linear(w, &format!("{n}.mlp.linear_fc2"), true)?;
    }
    let patch_wt = w.get(&format!("{vroot}.patch_embed.proj.weight"))?.flatten_from(1)?.t()?.contiguous()?;
    pw.push_main(&format!("{vroot}.patch_embed.proj.weight_t"), &patch_wt)?;
    pw.push_main(&format!("{vroot}.patch_embed.proj.bias"), &w.get(&format!("{vroot}.patch_embed.proj.bias"))?)?;
    pw.push_main(&format!("{vroot}.pos_embed.weight"), &w.get(&format!("{vroot}.pos_embed.weight"))?)?;
    pw.pack_ln(w, &format!("{vroot}.merger.norm"))?;
    pw.pack_linear(w, &format!("{vroot}.merger.linear_fc1"), true)?;
    pw.pack_linear(w, &format!("{vroot}.merger.linear_fc2"), true)?;

    w.verify_adapter_applied()?;
    let (gpu_slabs, tensors) = pw.finish()?;

    let manifest = LvlmManifest {
        format: LVLM_FORMAT.into(),
        version: LVLM_VERSION,
        dtype: dtype_name(main_dt)?.into(),
        alignment_bytes: TENSOR_ALIGN,
        slab_alignment_bytes: opts.slab_align,
        source_model_revision: opts.revision.clone(),
        source_adapter_sha256: opts.adapter_sha256.clone(),
        engine_compat_min: env!("CARGO_PKG_VERSION").into(),
        gpu_slabs,
        ngram_file: ngram_entry,
        tensors,
    };
    let json = serde_json::to_string_pretty(&manifest)?;
    std::fs::write(out_dir.join("manifest.lvlm.json"), json)?;
    Ok(manifest)
}
