//! Reads tensors by name from safetensors files without loading the whole checkpoint into memory.

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor, safetensors::MmapedSafetensors};
use std::path::{Path, PathBuf};

pub struct Weights {
    files: MmapedSafetensors,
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
        Ok(Self { files, device: device.clone(), dtype })
    }

    /// A weight, converted to the engine's number format.
    pub fn get(&self, name: &str) -> Result<Tensor> {
        Ok(self.raw(name, &self.device)?.to_dtype(self.dtype)?)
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
