//! Apple Silicon MLX implementation of Qwen4's 27-layer vision encoder (`MlxVision`).
//!
//! Shares exact pixel normalization, patch ordering, bilinear position interpolation, and 2D FP32 RoPE
//! math with `crate::vision::Vision`, while running bidirectional self-attention via MLX's fused
//! `mlx_fast_scaled_dot_product_attention` kernel (O(N) memory, single dispatch per block).

use crate::config::{Config, VisionConfig};
use crate::mlx::ffi::{Array, DType};
use crate::mlx::weights::{MlxLinear, MlxWeights};
use crate::vision::{Image, Patches};
use anyhow::{Result, ensure};

/// An image encoded on MLX GPU, ready to pass straight into `MlxModel` with zero host roundtrip.
#[derive(Clone)]
pub struct MlxEncoded {
    pub tokens: Array,
    pub rows: usize,
    pub cols: usize,
    /// If only some of the image was encoded: which of its tokens, counted row by row.
    pub only: Option<Vec<usize>>,
}

struct MlxLayerNorm {
    scale: Array, // F32
    shift: Array, // F32
}

impl MlxLayerNorm {
    fn load(w: &MlxWeights, name: &str) -> Result<Self> {
        Ok(Self {
            scale: w.get_f32(&format!("{name}.weight"))?,
            shift: w.get_f32(&format!("{name}.bias"))?,
        })
    }

    /// Runs LayerNorm in F32 (matching `vision.rs:165`) via MLX's fused `fast_layer_norm` kernel.
    fn forward(&self, x: &Array) -> Result<Array> {
        let dt = x.dtype();
        let wide = x.astype(DType::Float32)?;
        let y = wide.fast_layer_norm(Some(&self.scale), Some(&self.shift), 1e-6)?;
        y.astype(dt)
    }
}

struct MlxVitBlock {
    norm1: MlxLayerNorm,
    qkv: MlxLinear,
    proj: MlxLinear,
    norm2: MlxLayerNorm,
    fc1: MlxLinear,
    fc2: MlxLinear,
}

pub struct MlxVision {
    config: VisionConfig,
    embed: MlxLinear,
    places: Array,
    blocks: Vec<MlxVitBlock>,
    norm: MlxLayerNorm,
    fc1: MlxLinear,
    fc2: MlxLinear,
    dtype: DType,
    inv_freq: Vec<f32>,
}

fn rotate_half(x: &Array) -> Result<Array> {
    let last = x.ndim() - 1;
    let half = x.dim(last as i32) / 2;
    let first = x.narrow(last, 0, half)?;
    let second = x.narrow(last, half, half)?;
    Array::concat(&[&second.neg()?, &first], last as i32)
}

impl MlxVision {
    pub fn load(config: &Config, w: &MlxWeights) -> Result<Self> {
        let c = config.vision_config.clone();
        let root = "model.visual";
        let blocks = (0..c.depth)
            .map(|i| {
                let n = format!("{root}.blocks.{i}");
                Ok(MlxVitBlock {
                    norm1: MlxLayerNorm::load(w, &format!("{n}.norm1"))?,
                    qkv: w.linear(&format!("{n}.attn.qkv"), true)?,
                    proj: w.linear(&format!("{n}.attn.proj"), true)?,
                    norm2: MlxLayerNorm::load(w, &format!("{n}.norm2"))?,
                    fc1: w.linear(&format!("{n}.mlp.linear_fc1"), true)?,
                    fc2: w.linear(&format!("{n}.mlp.linear_fc2"), true)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        // Patch embedding is stored as a 5D Conv3D weight `[hidden, C, T, P, P]` (or already 2D if quantized).
        let embed_w = w.get(&format!("{root}.patch_embed.proj.weight"))?;
        let embed_w = if embed_w.ndim() > 2 {
            embed_w.flatten(1, -1)?
        } else {
            embed_w
        };
        let embed_b = w.get(&format!("{root}.patch_embed.proj.bias"))?;
        let embed = MlxLinear::dense(embed_w, Some(embed_b))?;

        let axis = c.hidden_size / c.num_heads / 2;
        Ok(Self {
            embed,
            places: w.get(&format!("{root}.pos_embed.weight"))?,
            blocks,
            norm: MlxLayerNorm::load(w, &format!("{root}.merger.norm"))?,
            fc1: w.linear(&format!("{root}.merger.linear_fc1"), true)?,
            fc2: w.linear(&format!("{root}.merger.linear_fc2"), true)?,
            dtype: w.dtype,
            inv_freq: (0..axis / 2).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / axis as f32)).collect(),
            config: c,
        })
    }

    pub fn unit(&self) -> usize {
        self.config.patch_size * self.config.spatial_merge_size
    }

    fn order(&self, rows: usize, cols: usize, only: Option<&[usize]>) -> Vec<(usize, usize)> {
        let m = self.config.spatial_merge_size;
        let token = |r: usize, c: usize| (0..m * m).map(move |i| (r + i / m, c + i % m));
        match only {
            Some(tokens) => tokens.iter().flat_map(|t| token(t / (cols / m) * m, t % (cols / m) * m)).collect(),
            None => (0..rows).step_by(m).flat_map(|r| (0..cols).step_by(m).flat_map(move |c| token(r, c))).collect(),
        }
    }

    pub fn prepare(&self, img: &Image) -> Result<Patches> {
        self.cut(img, None)
    }

    pub fn prepare_only(&self, img: &Image, tokens: &[usize]) -> Result<Patches> {
        let all = (img.width / self.unit()) * (img.height / self.unit());
        ensure!(tokens.iter().all(|t| *t < all), "a square is outside the image");
        self.cut(img, Some(tokens.to_vec()))
    }

    fn cut(&self, img: &Image, only: Option<Vec<usize>>) -> Result<Patches> {
        let (p, frames) = (self.config.patch_size, self.config.temporal_patch_size);
        ensure!(
            img.width.is_multiple_of(self.unit()) && img.height.is_multiple_of(self.unit()),
            "{} x {} is not a multiple of {}",
            img.width,
            img.height,
            self.unit()
        );
        let (rows, cols) = (img.height / p, img.width / p);
        let scale: [f32; 256] = std::array::from_fn(|v| (v as f32 / 255.0 - 0.5) / 0.5);
        let order = self.order(rows, cols, only.as_deref());
        let mut values = Vec::with_capacity(order.len() * 3 * frames * p * p);
        for (r, c) in order {
            for channel in 0..3 {
                for _ in 0..frames {
                    for y in r * p..(r + 1) * p {
                        let line = (y * img.width + c * p) * 3 + channel;
                        values.extend((0..p).map(|x| scale[img.rgb[line + x * 3] as usize]));
                    }
                }
            }
        }
        Ok(Patches { values, rows, cols, only })
    }

    fn place(&self, rows: usize, cols: usize, order: &[(usize, usize)]) -> Result<Array> {
        let side = (self.config.num_position_embeddings as f64).sqrt() as usize;
        let along = |at: usize, size: usize| -> [(usize, f32); 2] {
            let x = at as f32 * (side - 1) as f32 / (size.max(2) - 1) as f32;
            let low = x.floor();
            [(low as usize, 1.0 - (x - low)), ((low as usize + 1).min(side - 1), x - low)]
        };
        let n = order.len();
        let (mut index, mut weight) = (Vec::with_capacity(4 * n), Vec::with_capacity(4 * n));
        for &(r, c) in order {
            for (y, wy) in along(r, rows) {
                for (x, wx) in along(c, cols) {
                    index.push((y * side + x) as u32);
                    weight.push(wy * wx);
                }
            }
        }
        let hidden = self.config.hidden_size as i32;
        let idx = Array::from_slice_u32(&index, &[(4 * n) as i32])?;
        let near = self.places.take_axis(&idx, 0)?.reshape(&[n as i32, 4, hidden])?;
        let w = Array::from_slice_f32(&weight, &[n as i32, 4, 1])?.astype(self.dtype)?;
        near.mul(&w)?.sum_axis(1, false)
    }

    fn rotation(&self, order: &[(usize, usize)]) -> Result<(Array, Array)> {
        let width = 4 * self.inv_freq.len();
        let (mut cos, mut sin) = (Vec::with_capacity(order.len() * width), Vec::with_capacity(order.len() * width));
        for &(r, c) in order {
            let base = cos.len();
            for p in [r as f32, c as f32] {
                for &f in &self.inv_freq {
                    let (s, c) = (p * f).sin_cos();
                    cos.push(c);
                    sin.push(s);
                }
            }
            cos.extend_from_within(base..);
            sin.extend_from_within(base..);
        }
        let shape = [order.len() as i32, 1, width as i32];
        Ok((Array::from_slice_f32(&cos, &shape)?, Array::from_slice_f32(&sin, &shape)?))
    }

    /// Encodes `Patches` into `[tokens, text_hidden_size]` directly on MLX GPU.
    pub fn encode(&self, p: &Patches) -> Result<Array> {
        let order = self.order(p.rows, p.cols, p.only.as_deref());
        let n = order.len() as i32;
        let (heads, hidden) = (self.config.num_heads as i32, self.config.hidden_size as i32);
        let dim = hidden / heads;
        let in_dim = (p.values.len() / order.len()) as i32;

        let raw = Array::from_slice_f32(&p.values, &[n, in_dim])?.astype(self.dtype)?;
        let mut x = self.embed.forward(&raw)?.add(&self.place(p.rows, p.cols, &order)?)?;
        let (cos, sin) = self.rotation(&order)?;
        let scale = (dim as f32).powf(-0.5);

        for b in &self.blocks {
            let qkv = b.qkv.forward(&b.norm1.forward(&x)?)?.reshape(&[n, 3, heads, dim])?;
            let q = qkv.narrow(1, 0, 1)?.squeeze(1)?;
            let k = qkv.narrow(1, 1, 1)?.squeeze(1)?;
            let v = qkv.narrow(1, 2, 1)?.squeeze(1)?;

            let turn = |t: &Array| -> Result<Array> {
                let tf = t.astype(DType::Float32)?;
                let rot = tf.mul(&cos)?.add(&rotate_half(&tf)?.mul(&sin)?)?.astype(self.dtype)?;
                // [N, H, D] -> [1, H, N, D] for MLX fast_sdpa
                rot.swapaxes(0, 1)?.expand_dims(0)
            };
            let q = turn(&q)?;
            let k = turn(&k)?;
            let v = v.swapaxes(0, 1)?.expand_dims(0)?;

            let attn = Array::fast_sdpa(&q, &k, &v, scale, "", None)?
                .squeeze(0)?
                .swapaxes(0, 1)?
                .reshape(&[n, hidden])?;
            x = x.add(&b.proj.forward(&attn)?)?;

            let y = b.fc1.forward(&b.norm2.forward(&x)?)?.gelu_tanh()?;
            x = x.add(&b.fc2.forward(&y)?)?;
        }

        let m = (self.config.spatial_merge_size * self.config.spatial_merge_size) as i32;
        let merged = self.norm.forward(&x)?.reshape(&[n / m, hidden * m])?;
        self.fc2.forward(&self.fc1.forward(&merged)?.gelu_erf()?)
    }

    pub fn encode_image(&self, img: &Image, only: Option<&[usize]>) -> Result<MlxEncoded> {
        let p = match only {
            Some(squares) => self.prepare_only(img, squares)?,
            None => self.prepare(img)?,
        };
        let tokens = self.encode(&p)?;
        Ok(MlxEncoded { tokens, rows: p.rows / 2, cols: p.cols / 2, only: p.only })
    }
}
