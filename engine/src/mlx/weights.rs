//! MLX safetensors weight loader supporting F32/F16/BF16, uniform and mixed-precision affine quantization,
//! and zero-GPU-RAM disk-backed `pread` lookup for Qwen4's 41 GB PLE n-gram table.

use crate::mlx::ffi::{self, Array, DType};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize)]
struct QuantMeta {
    #[serde(default)]
    group_size: Option<i32>,
    #[serde(default)]
    bits: Option<i32>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct PartialConfig {
    #[serde(default)]
    quantization: Option<QuantMeta>,
    #[serde(default)]
    quantization_config: Option<QuantMeta>,
}

/// A linear layer backed by either a dense weight matrix (`[out, in]`) or an MLX affine-quantized
/// packed matrix (`weight: u32 [out, in * bits / 32]`, `scales`, `biases`).
#[derive(Clone)]
pub enum MlxLinear {
    Dense {
        /// `[out, in]` (transposed during matmul, or pre-transposed `[in, out]` for speed).
        weight_t: Array,
        bias: Option<Array>,
    },
    Quantized {
        weight: Array,
        scales: Array,
        biases: Option<Array>,
        bias: Option<Array>,
        group_size: i32,
        bits: i32,
    },
}

impl MlxLinear {
    pub fn dense(weight: Array, bias: Option<Array>) -> Result<Self> {
        let weight_t = weight.transpose()?;
        Ok(Self::Dense { weight_t, bias })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let y = match self {
            Self::Dense { weight_t, .. } => x.matmul(weight_t)?,
            Self::Quantized { weight, scales, biases, group_size, bits, .. } => {
                x.quantized_matmul(weight, scales, biases.as_ref(), true, *group_size, *bits)?
            }
        };
        match self {
            Self::Dense { bias: Some(b), .. } | Self::Quantized { bias: Some(b), .. } => y.add(b),
            _ => Ok(y),
        }
    }
}

/// On-disk safetensors tensor slice metadata for zero-GPU-RAM `pread` lookups.
struct DiskShard {
    file: File,
    data_offset: u64,
    rows: usize,
    cols: usize,
    dtype: DType,
    elem_bytes: usize,
}

/// Zero-GPU-RAM disk-backed n-gram PLE table. Reads only the 16 requested rows per token via `pread`,
/// keeping the 41 GB table completely out of MLX's wired GPU memory pool.
pub struct MmapPleTable {
    shards: Vec<DiskShard>,
    pub part_rows: usize,
    pub width: usize,
}

impl MmapPleTable {
    pub fn lookup(&self, rows: &[usize], tokens: usize, target_dtype: DType) -> Result<Array> {
        ensure!(!self.shards.is_empty(), "PLE table has no shards");
        let per_tok = rows.len() / tokens;
        let width = self.width;
        let elem_bytes = self.shards[0].elem_bytes;
        let stored_dtype = self.shards[0].dtype;
        let row_bytes = width * elem_bytes;

        let read_row = |r: usize, dst: &mut [u8]| -> Result<()> {
            let shard = &self.shards[r / self.part_rows];
            let local = r % self.part_rows;
            let off = shard.data_offset + (local * row_bytes) as u64;
            shard.file.read_exact_at(dst, off).with_context(|| format!("pread PLE row {r}"))
        };

        let raw_bytes = if tokens == 1 {
            let mut buf = vec![0u8; rows.len() * row_bytes];
            for (i, &r) in rows.iter().enumerate() {
                read_row(r, &mut buf[i * row_bytes..(i + 1) * row_bytes])?;
            }
            buf
        } else {
            // Image tokens share one placeholder id: deduplicate disk reads across identical rows.
            let mut seen: HashMap<usize, usize> = HashMap::new();
            let mut unique: Vec<Vec<u8>> = Vec::new();
            let mut map_idx: Vec<usize> = Vec::with_capacity(rows.len());
            for &r in rows {
                let idx = match seen.get(&r) {
                    Some(&idx) => idx,
                    None => {
                        let idx = unique.len();
                        let mut row_buf = vec![0u8; row_bytes];
                        read_row(r, &mut row_buf)?;
                        unique.push(row_buf);
                        seen.insert(r, idx);
                        idx
                    }
                };
                map_idx.push(idx);
            }
            let mut buf = vec![0u8; rows.len() * row_bytes];
            for (i, &idx) in map_idx.iter().enumerate() {
                buf[i * row_bytes..(i + 1) * row_bytes].copy_from_slice(&unique[idx]);
            }
            buf
        };

        let arr = Array::from_raw_bytes(&raw_bytes, &[tokens as i32, (per_tok * width) as i32], stored_dtype)?;
        arr.astype(target_dtype)
    }
}

#[derive(Deserialize)]
struct StTensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

fn parse_st_dtype(s: &str) -> Result<(DType, usize)> {
    match s {
        "F32" => Ok((DType::Float32, 4)),
        "F16" => Ok((DType::Float16, 2)),
        "BF16" => Ok((DType::Bfloat16, 2)),
        "U32" => Ok((DType::Uint32, 4)),
        "I64" => Ok((DType::Int64, 8)),
        other => bail!("unsupported safetensors dtype for PLE shard: {other}"),
    }
}

struct PleShardIndex {
    path: PathBuf,
    data_offset: u64,
    rows: usize,
    cols: usize,
    dtype: DType,
    elem_bytes: usize,
}

fn index_ple_shards(paths: &[PathBuf]) -> Result<HashMap<String, PleShardIndex>> {
    let mut out = HashMap::new();
    for path in paths {
        let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_bytes = vec![0u8; hdr_len];
        f.read_exact(&mut hdr_bytes)?;
        let header: HashMap<String, serde_json::Value> = serde_json::from_slice(&hdr_bytes)?;
        let data_base = 8 + hdr_len as u64;
        for (name, val) in header {
            if !name.contains("ngram_embedding.shard_") {
                continue;
            }
            let info: StTensorInfo = serde_json::from_value(val)?;
            ensure!(info.shape.len() == 2, "PLE shard {name} expected 2D, got {:?}", info.shape);
            let (dtype, elem_bytes) = parse_st_dtype(&info.dtype)?;
            out.insert(
                name,
                PleShardIndex {
                    path: path.clone(),
                    data_offset: data_base + info.data_offsets[0],
                    rows: info.shape[0],
                    cols: info.shape[1],
                    dtype,
                    elem_bytes,
                },
            );
        }
        let _ = f.seek(SeekFrom::Start(0));
    }
    Ok(out)
}

/// Manages all safetensors weights in a checkpoint directory for MLX.
pub struct MlxWeights {
    tensors: HashMap<String, Array>,
    ple_index: HashMap<String, PleShardIndex>,
    pub dtype: DType,
    pub default_group_size: i32,
    pub default_bits: i32,
}

impl MlxWeights {
    pub fn open(dir: &Path, dtype: DType) -> Result<Self> {
        ffi::init_runtime();
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .with_context(|| format!("reading {}", dir.display()))?
            .filter_map(|e| Some(e.ok()?.path()))
            .filter(|p| {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                name.starts_with("model") && name.ends_with(".safetensors")
            })
            .collect();
        paths.sort();
        ensure!(!paths.is_empty(), "no model*.safetensors files in {}", dir.display());

        // Read optional quantization defaults from config.json if present.
        let (mut default_group_size, mut default_bits) = (64i32, 4i32);
        let cfg_path = dir.join("config.json");
        if let Ok(text) = std::fs::read_to_string(&cfg_path)
            && let Ok(partial) = serde_json::from_str::<PartialConfig>(&text)
            && let Some(q) = partial.quantization.or(partial.quantization_config)
        {
            if let Some(g) = q.group_size {
                default_group_size = g;
            }
            if let Some(b) = q.bits {
                default_bits = b;
            }
        }

        let ple_index = index_ple_shards(&paths)?;
        let mut tensors = HashMap::new();
        for p in &paths {
            let map = ffi::load_safetensors(p)?;
            for (k, v) in map {
                // Critical: never materialize the 41 GB PLE n-gram table in MLX GPU memory!
                if k.contains("ngram_embedding.shard_") {
                    continue;
                }
                tensors.insert(k, v);
            }
        }

        Ok(Self { tensors, ple_index, dtype, default_group_size, default_bits })
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn raw(&self, name: &str) -> Result<Array> {
        self.tensors.get(name).cloned().with_context(|| format!("missing tensor {name}"))
    }

    pub fn get(&self, name: &str) -> Result<Array> {
        self.raw(name)?.astype(self.dtype)
    }

    pub fn get_f32(&self, name: &str) -> Result<Array> {
        self.raw(name)?.astype(DType::Float32)
    }

    /// Infers `(group_size, bits)` for a quantized weight tensor given its packed `[..., packed_in]`
    /// and scales `[..., groups]` shapes (supports mixed-precision checkpoints automatically).
    pub fn infer_quant_params(&self, weight: &Array, scales: &Array) -> Result<(i32, i32)> {
        let w_shape = weight.shape();
        let s_shape = scales.shape();
        let packed_cols = *w_shape.last().context("empty quantized weight shape")?;
        let groups = *s_shape.last().context("empty scales shape")?;
        ensure!(groups > 0 && packed_cols > 0, "invalid quantized shapes: w={w_shape:?}, s={s_shape:?}");
        // Try default group_size first; check if bits is an exact integer in {2, 3, 4, 6, 8}.
        for g in [self.default_group_size, 64, 128, 32] {
            let logical_in = groups * g;
            let num = packed_cols * 32;
            if num % logical_in == 0 {
                let bits = num / logical_in;
                if matches!(bits, 2 | 3 | 4 | 6 | 8) {
                    return Ok((g, bits));
                }
            }
        }
        Ok((self.default_group_size, self.default_bits))
    }

    pub fn linear(&self, prefix: &str, with_bias: bool) -> Result<MlxLinear> {
        let bias = if with_bias { Some(self.get(&format!("{prefix}.bias"))?) } else { None };
        let scales_key = format!("{prefix}.scales");
        if self.has(&scales_key) {
            let weight = self.raw(&format!("{prefix}.weight"))?;
            let scales = self.get(&scales_key)?;
            let biases_key = format!("{prefix}.biases");
            let biases = if self.has(&biases_key) { Some(self.get(&biases_key)?) } else { None };
            let (group_size, bits) = self.infer_quant_params(&weight, &scales)?;
            return Ok(MlxLinear::Quantized { weight, scales, biases, bias, group_size, bits });
        }
        let weight = self.get(&format!("{prefix}.weight"))?;
        MlxLinear::dense(weight, bias)
    }

    /// Loads the disk-backed zero-GPU-RAM PLE n-gram shards for `table_prefix`
    /// (e.g. `"model.language_model.layers.1.ple.ple_embedding"`).
    pub fn open_ple_table(&self, table_prefix: &str, parts: usize) -> Result<MmapPleTable> {
        let mut shards = Vec::with_capacity(parts);
        for i in 0..parts {
            let key = format!("{table_prefix}.ngram_embedding.shard_{i}.weight");
            let idx = self.ple_index.get(&key).with_context(|| format!("missing PLE shard {key}"))?;
            let file = File::open(&idx.path).with_context(|| format!("opening PLE shard {}", idx.path.display()))?;
            shards.push(DiskShard {
                file,
                data_offset: idx.data_offset,
                rows: idx.rows,
                cols: idx.cols,
                dtype: idx.dtype,
                elem_bytes: idx.elem_bytes,
            });
        }
        let (part_rows, width) = (shards[0].rows, shards[0].cols);
        ensure!(
            shards.iter().all(|s| s.rows == part_rows && s.cols == width),
            "PLE shards differ in shape"
        );
        Ok(MmapPleTable { shards, part_rows, width })
    }
}
