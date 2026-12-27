//! Reads tensors by name from safetensors files without loading the whole checkpoint into memory.

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Tensor, safetensors::MmapedSafetensors};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct Weights {
    files: MmapedSafetensors,
    adapter: HashMap<String, (Tensor, Tensor)>,
    adapter_hits: AtomicUsize,
    pub device: Device,
    pub dtype: DType,
}

/// Where the model runs and in what number format: "cpu", "metal" or "cuda", and "f32", "f16" or "bf16". The real
/// Qwen4 is stored in bf16 and only fits on a GPU that way.
pub fn place(device: &str, dtype: &str) -> Result<(Device, DType)> {
    let device = match device {
        "cpu" => Device::Cpu,
        "metal" => Device::new_metal(0)?,
        // Use an explicit non-blocking CUDA stream so concurrent models (Qwen4 + TTS) overlap on the GPU
        // and never implicitly serialize behind Kyutai STT's legacy stream 0.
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
    pub fn open(dir: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| Some(e.ok()?.path()))
            .filter(|p| {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                name.starts_with("model") && name.ends_with(".safetensors")
            })
            .collect();
        paths.sort();
        if paths.is_empty() {
            bail!("no model*.safetensors files in {}", dir.display());
        }
        // Safety: the files are mapped read-only and nothing modifies them while the engine runs.
        let files = unsafe { MmapedSafetensors::multi(&paths)? };
        Ok(Self { files, adapter: HashMap::new(), adapter_hits: AtomicUsize::new(0), device: device.clone(), dtype })
    }

    /// Loads a `tune.py` FP32 LoRA adapter (`*.into` / `*.out`) to fold permanently into weights at load time (0 ms runtime cost).
    pub fn with_adapter(mut self, path: &Path) -> Result<Self> {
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

    /// Whether a tensor with `name` exists in the checkpoint.
    pub fn has(&self, name: &str) -> bool {
        self.files.get(name).is_ok()
    }

    /// A tensor exactly as stored.
    pub fn raw(&self, name: &str, device: &Device) -> Result<Tensor> {
        self.files.load(name, device).with_context(|| format!("loading {name}"))
    }
}
