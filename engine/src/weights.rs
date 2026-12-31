//! Reads tensors by name from HuggingFace safetensors shards or pre-packed `.lvlm` v1 aligned slabs
//! without loading the whole checkpoint into host RAM.

use crate::health::{BootProgress, HealthModelInfo};
use crate::lvlm::{ChunkSource, NgramManifestEntry, PackedCheckpoint, RemoteNgram};
use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Tensor, safetensors::MmapedSafetensors};
use memmap2::Mmap;
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Zero-copy read-only byte slice backed by a `memmap2::Mmap` (kept alive via `Arc`).
#[derive(Clone)]
pub struct MappedTensor {
    _mmap: Arc<Mmap>,
    ptr: *const u8,
    len: usize,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

// SAFETY: `_mmap` is an immutable `MAP_PRIVATE | PROT_READ` mapping whose backing slice
// outlives `ptr` for the entire lifetime of `MappedTensor`.
unsafe impl Send for MappedTensor {}
unsafe impl Sync for MappedTensor {}

impl MappedTensor {
    /// Maps a validated `[offset, offset + byte_len)` slice of `path` with `MADV_RANDOM` hint on Unix.
    pub fn from_file(path: &Path, offset: usize, byte_len: usize, shape: Vec<usize>, dtype: DType) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening mmap file {}", path.display()))?;
        let file_len = file.metadata()?.len() as usize;
        let expected_bytes = shape.iter().product::<usize>() * dtype.size_in_bytes();
        ensure!(
            byte_len == expected_bytes,
            "mmap tensor {} byte_len {byte_len} != shape {:?} ({expected_bytes} B)",
            path.display(),
            shape
        );
        ensure!(
            offset.checked_add(byte_len).is_some_and(|end| end <= file_len),
            "truncated file {}: tensor slice {offset}+{byte_len} exceeds file length {file_len}",
            path.display()
        );
        // SAFETY: file is opened read-only and immutable during engine runtime; bounds validated above.
        let mmap = Arc::new(unsafe { Mmap::map(&file).with_context(|| format!("mmap {}", path.display()))? });
        #[cfg(unix)]
        unsafe {
            let ptr = mmap.as_ptr().add(offset) as *mut libc::c_void;
            libc::madvise(ptr, byte_len, libc::MADV_RANDOM);
        }
        let ptr = unsafe { mmap.as_ptr().add(offset) };
        Ok(Self { _mmap: mmap, ptr, len: byte_len, shape, dtype })
    }

    pub fn from_mmap(mmap: Arc<Mmap>, offset: usize, byte_len: usize, shape: Vec<usize>, dtype: DType) -> Result<Self> {
        ensure!(
            offset.checked_add(byte_len).is_some_and(|end| end <= mmap.len()),
            "tensor slice {offset}+{byte_len} exceeds mmap length {}",
            mmap.len()
        );
        #[cfg(unix)]
        unsafe {
            let ptr = mmap.as_ptr().add(offset) as *mut libc::c_void;
            libc::madvise(ptr, byte_len, libc::MADV_RANDOM);
        }
        let ptr = unsafe { mmap.as_ptr().add(offset) };
        Ok(Self { _mmap: mmap, ptr, len: byte_len, shape, dtype })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: validated `offset + len <= mmap.len()` at construction.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Issues `madvise(MADV_WILLNEED)` on a `[offset, offset + len)` sub-range (no-op on non-Unix).
    pub fn advise_willneed(&self, offset: usize, len: usize) {
        #[cfg(unix)]
        {
            let clamped_off = offset.min(self.len);
            let clamped_len = len.min(self.len - clamped_off);
            if clamped_len > 0 {
                unsafe {
                    libc::madvise(self.ptr.add(clamped_off) as *mut libc::c_void, clamped_len, libc::MADV_WILLNEED);
                }
            }
        }
        #[cfg(not(unix))]
        let _ = (offset, len);
    }

    /// Releases host page cache for this mapping after async GPU upload (`MADV_DONTNEED`).
    pub fn advise_dontneed(&self) {
        self.advise_dontneed_range(0, self.len);
    }

    /// Releases host page cache for a `[offset, offset + len)` sub-range (`MADV_DONTNEED`).
    pub fn advise_dontneed_range(&self, offset: usize, len: usize) {
        #[cfg(unix)]
        {
            let clamped_off = offset.min(self.len);
            let clamped_len = len.min(self.len - clamped_off);
            if clamped_len > 0 {
                unsafe {
                    libc::madvise(self.ptr.add(clamped_off) as *mut libc::c_void, clamped_len, libc::MADV_DONTNEED);
                }
            }
        }
        #[cfg(not(unix))]
        let _ = (offset, len);
    }
}

struct SafetensorsIndex {
    mmaps: Vec<Arc<Mmap>>,
    /// Tensor name -> `(shard_idx, data_start_offset_in_file, byte_len, shape, dtype)`.
    entries: HashMap<String, (usize, usize, usize, Vec<usize>, DType)>,
}

impl SafetensorsIndex {
    fn open(paths: &[PathBuf]) -> Result<Self> {
        let mut mmaps = Vec::with_capacity(paths.len());
        let mut entries = HashMap::new();
        for (shard_idx, path) in paths.iter().enumerate() {
            let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
            let file_len = f.metadata()?.len() as usize;
            ensure!(file_len >= 8, "truncated safetensors header in {}", path.display());
            // SAFETY: read-only immutable checkpoint file.
            let mmap = Arc::new(unsafe { Mmap::map(&f).with_context(|| format!("mmap {}", path.display()))? });
            let header_len = u64::from_le_bytes(mmap[..8].try_into().unwrap()) as usize;
            let data_base = 8usize.checked_add(header_len).context("safetensors header overflow")?;
            ensure!(data_base <= file_len, "truncated safetensors header in {}", path.display());
            let st = SafeTensors::deserialize(&mmap[..])
                .with_context(|| format!("parsing safetensors header {}", path.display()))?;
            for (name, view) in st.tensors() {
                let dt = st_dtype(view.dtype())?;
                let bytes = view.data();
                let ptr_off = bytes.as_ptr() as usize - mmap.as_ptr() as usize;
                ensure!(
                    ptr_off.checked_add(bytes.len()).is_some_and(|end| end <= file_len),
                    "tensor {name} out of bounds in {}",
                    path.display()
                );
                entries.insert(name, (shard_idx, ptr_off, bytes.len(), view.shape().to_vec(), dt));
            }
            mmaps.push(mmap);
        }
        Ok(Self { mmaps, entries })
    }

    fn mapped(&self, name: &str) -> Result<MappedTensor> {
        let (shard_idx, off, len, shape, dt) = self
            .entries
            .get(name)
            .with_context(|| format!("tensor {name:?} not found in safetensors index"))?;
        MappedTensor::from_mmap(self.mmaps[*shard_idx].clone(), *off, *len, shape.clone(), *dt)
    }
}

fn st_dtype(dt: safetensors::Dtype) -> Result<DType> {
    match dt {
        safetensors::Dtype::BF16 => Ok(DType::BF16),
        safetensors::Dtype::F16 => Ok(DType::F16),
        safetensors::Dtype::F32 => Ok(DType::F32),
        safetensors::Dtype::F64 => Ok(DType::F64),
        safetensors::Dtype::I64 => Ok(DType::I64),
        safetensors::Dtype::U32 => Ok(DType::U32),
        safetensors::Dtype::U8 => Ok(DType::U8),
        other => bail!("unsupported safetensors dtype {other:?}"),
    }
}

enum WeightsBackend {
    Safetensors {
        files: MmapedSafetensors,
        index: SafetensorsIndex,
    },
    Packed(Box<PackedCheckpoint>),
}

pub struct Weights {
    backend: WeightsBackend,
    adapter: HashMap<String, (Tensor, Tensor)>,
    adapter_hits: AtomicUsize,
    allow_second_adapter: bool,
    pub device: Device,
    pub dtype: DType,
}

/// Where the model runs and in what number format: "cpu", "metal" or "cuda", and "f32", "f16" or "bf16". The real
/// Qwen4 is stored in bf16 and only fits on a GPU that way.
pub fn place(device: &str, dtype: &str) -> Result<(Device, DType)> {
    let device = match device {
        "cpu" => Device::Cpu,
        "metal" => Device::new_metal(0)?,
        // Use an explicit non-blocking CUDA stream so concurrent models (Qwen4 + Kyutai STT) overlap on the GPU
        // without implicit legacy stream 0 synchronization barriers.
        "cuda" => Device::new_cuda_with_stream(0)?,
        other => bail!("unknown device {other}: cpu, metal or cuda"),
    };
    let dtype = match dtype {
        "f32" => DType::F32,
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        other => bail!("unknown number format {other}: f32, f16 or bf16"),
    };
    Ok((device, dtype))
}

impl Weights {
    /// Opens a checkpoint directory, automatically selecting fast `.lvlm` v1 packed slabs if
    /// `manifest.lvlm.json` exists or falling back to standard HF `model*.safetensors`.
    pub fn open(dir: &Path, device: &Device, dtype: DType) -> Result<Self> {
        Self::open_with_progress(dir, device, dtype, None, false)
    }

    pub fn open_with_progress(
        dir: &Path,
        device: &Device,
        dtype: DType,
        progress: Option<&Arc<BootProgress>>,
        verify_sha256: bool,
    ) -> Result<Self> {
        if dir.join("manifest.lvlm.json").is_file() {
            let ckpt = PackedCheckpoint::open_dir(dir, device, dtype, progress, verify_sha256)?;
            if let Some(p) = progress {
                p.set_model_info(HealthModelInfo {
                    format: "lvlm-v1".into(),
                    revision: ckpt.manifest.source_model_revision.clone(),
                    adapter_sha256: ckpt.manifest.source_adapter_sha256.clone(),
                    dtype: format!("{dtype:?}").to_ascii_lowercase(),
                    mtp_k: 0,
                });
            }
            return Ok(Self {
                backend: WeightsBackend::Packed(Box::new(ckpt)),
                adapter: HashMap::new(),
                adapter_hits: AtomicUsize::new(0),
                allow_second_adapter: false,
                device: device.clone(),
                dtype,
            });
        }

        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| Some(e.ok()?.path()))
            .filter(|p| {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                name.starts_with("model") && name.ends_with(".safetensors")
            })
            .collect();
        paths.sort();
        if paths.is_empty() {
            bail!("no manifest.lvlm.json or model*.safetensors files in {}", dir.display());
        }
        let index = SafetensorsIndex::open(&paths)?;
        // Safety: the files are mapped read-only and nothing modifies them while the engine runs.
        let files = unsafe { MmapedSafetensors::multi(&paths)? };
        if let Some(p) = progress {
            p.set_model_info(HealthModelInfo {
                format: "hf-safetensors".into(),
                revision: None,
                adapter_sha256: None,
                dtype: format!("{dtype:?}").to_ascii_lowercase(),
                mtp_k: 0,
            });
        }
        Ok(Self {
            backend: WeightsBackend::Safetensors { files, index },
            adapter: HashMap::new(),
            adapter_hits: AtomicUsize::new(0),
            allow_second_adapter: false,
            device: device.clone(),
            dtype,
        })
    }

    /// Opens a remote `.lvlm` checkpoint via any `ChunkSource` (e.g., `HttpRangeSource` for R2/S3).
    pub fn open_source(
        source: Arc<dyn ChunkSource>,
        device: &Device,
        dtype: DType,
        progress: Option<&Arc<BootProgress>>,
        verify_sha256: bool,
    ) -> Result<Self> {
        let ckpt = PackedCheckpoint::open_source(source, device, dtype, progress, verify_sha256)?;
        if let Some(p) = progress {
            p.set_model_info(HealthModelInfo {
                format: "lvlm-v1".into(),
                revision: ckpt.manifest.source_model_revision.clone(),
                adapter_sha256: ckpt.manifest.source_adapter_sha256.clone(),
                dtype: format!("{dtype:?}").to_ascii_lowercase(),
                mtp_k: 0,
            });
        }
        Ok(Self {
            backend: WeightsBackend::Packed(Box::new(ckpt)),
            adapter: HashMap::new(),
            adapter_hits: AtomicUsize::new(0),
            allow_second_adapter: false,
            device: device.clone(),
            dtype,
        })
    }

    pub fn is_packed(&self) -> bool {
        matches!(self.backend, WeightsBackend::Packed(_))
    }

    /// Returns `(revision, source_adapter_sha256)` from the `.lvlm` manifest when packed.
    pub fn packed_meta(&self) -> (Option<String>, Option<String>) {
        match &self.backend {
            WeightsBackend::Packed(c) => (c.manifest.source_model_revision.clone(), c.manifest.source_adapter_sha256.clone()),
            WeightsBackend::Safetensors { .. } => (None, None),
        }
    }

    pub fn allow_second_adapter(mut self, allow: bool) -> Self {
        self.allow_second_adapter = allow;
        self
    }

    /// Loads a `tune.py` FP32 LoRA adapter (`*.into` / `*.out`) to fold permanently into weights at load time (0 ms runtime cost).
    pub fn with_adapter(mut self, path: &Path) -> Result<Self> {
        if let WeightsBackend::Packed(ckpt) = &self.backend {
            if ckpt.manifest.source_adapter_sha256.is_some() && !self.allow_second_adapter {
                bail!(
                    "refusing to fold adapter {} onto already-merged .lvlm checkpoint (source_adapter_sha256={:?}); pass --allow-second-adapter to override",
                    path.display(),
                    ckpt.manifest.source_adapter_sha256
                );
            }
            bail!(
                "cannot fold runtime adapter {} onto pre-packed .lvlm slabs (re-run merge-pack with --adapter instead)",
                path.display()
            );
        }
        let raw = candle_core::safetensors::load(path, &Device::Cpu)
            .with_context(|| format!("loading LoRA adapter {}", path.display()))?;
        let mut prefixes: Vec<String> = raw
            .keys()
            .filter_map(|k| k.strip_suffix(".into").map(str::to_string))
            .collect();
        prefixes.sort();
        ensure!(!prefixes.is_empty(), "LoRA adapter {} contains no *.into tensors", path.display());
        for pref in prefixes {
            let into = raw.get(&format!("{pref}.into")).context("missing .into")?.clone();
            let out = raw.get(&format!("{pref}.out")).context("missing .out")?.clone();
            let mapped = if pref.contains(".shared_expert.") {
                pref.replace(".shared_expert.", ".mlp.shared_expert.")
            } else {
                pref
            };
            let wkey = format!("model.language_model.{mapped}.weight");
            self.adapter.insert(wkey, (into, out));
        }
        Ok(self)
    }

    /// Verifies that every strip in the loaded LoRA adapter was folded into a base weight during `Model::load`.
    pub fn verify_adapter_applied(&self) -> Result<()> {
        if !self.adapter.is_empty() {
            let hits = self.adapter_hits.load(Ordering::Relaxed);
            ensure!(
                hits == self.adapter.len(),
                "LoRA adapter mismatch: folded {hits} of {} strips into model weights",
                self.adapter.len()
            );
        }
        Ok(())
    }

    /// A weight, converted to the engine's number format (folding any matching LoRA strip in FP32 first).
    pub fn get(&self, name: &str) -> Result<Tensor> {
        match &self.backend {
            WeightsBackend::Packed(ckpt) => ckpt.get(name),
            WeightsBackend::Safetensors { .. } => {
                let base = self.raw(name, &self.device)?;
                if let Some((into, out)) = self.adapter.get(name) {
                    self.adapter_hits.fetch_add(1, Ordering::Relaxed);
                    let delta = out
                        .to_device(&self.device)?
                        .to_dtype(DType::F32)?
                        .matmul(&into.to_device(&self.device)?.to_dtype(DType::F32)?)?;
                    return Ok(base.to_dtype(DType::F32)?.broadcast_add(&delta)?.to_dtype(self.dtype)?);
                }
                Ok(base.to_dtype(self.dtype)?)
            }
        }
    }

    /// Direct zero-copy read-only mmap view of a tensor (used for 41 GB N-gram PLE shards and `merge-pack`).
    pub fn mapped(&self, name: &str) -> Result<MappedTensor> {
        match &self.backend {
            WeightsBackend::Safetensors { index, .. } => index.mapped(name),
            WeightsBackend::Packed(_) => bail!("mapped({name}) is only for safetensors; use packed_ngram() for .lvlm"),
        }
    }

    /// Returns the zero-copy contiguous `ngram.lvlm` table and metadata for local `.lvlm` checkpoints.
    pub fn packed_ngram(&self) -> Option<(&NgramManifestEntry, &MappedTensor)> {
        match &self.backend {
            WeightsBackend::Packed(ckpt) => ckpt.ngram_mapped(),
            WeightsBackend::Safetensors { .. } => None,
        }
    }

    /// Returns the remote `ngram.lvlm` backing and metadata for HTTP/HTTPS `.lvlm` checkpoints.
    pub fn packed_remote_ngram(&self) -> Option<(&NgramManifestEntry, &Arc<RemoteNgram>)> {
        match &self.backend {
            WeightsBackend::Packed(ckpt) => ckpt.ngram_remote(),
            WeightsBackend::Safetensors { .. } => None,
        }
    }

    /// Whether a tensor with `name` exists in the checkpoint.
    pub fn has(&self, name: &str) -> bool {
        match &self.backend {
            WeightsBackend::Packed(ckpt) => ckpt.has(name),
            WeightsBackend::Safetensors { files, .. } => files.get(name).is_ok(),
        }
    }

    /// A tensor exactly as stored.
    pub fn raw(&self, name: &str, device: &Device) -> Result<Tensor> {
        match &self.backend {
            WeightsBackend::Packed(ckpt) => {
                let t = ckpt.get(name)?;
                if t.device().same_device(device) { Ok(t) } else { Ok(t.to_device(device)?) }
            }
            WeightsBackend::Safetensors { files, .. } => files.load(name, device).with_context(|| format!("loading {name}")),
        }
    }
}

/// Installs a minimal `SIGBUS` handler on Unix so truncated/disconnected network-volume mmaps log a
/// structured JSON error and exit with code 135 instead of an unexplained crash.
pub fn install_sigbus_handler() {
    #[cfg(unix)]
    unsafe {
        extern "C" fn on_sigbus(_sig: libc::c_int) {
            const MSG: &[u8] = b"{\"status\":\"error\",\"error\":\"SIGBUS_WEIGHT_IO\"}\n";
            unsafe {
                let _ = libc::write(libc::STDERR_FILENO, MSG.as_ptr() as *const libc::c_void, MSG.len());
                libc::_exit(135);
            }
        }
        libc::signal(libc::SIGBUS, on_sigbus as *const () as libc::sighandler_t);
    }
}
