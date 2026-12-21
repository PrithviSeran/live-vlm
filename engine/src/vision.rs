//! Image preparation and the vision encoder: pixels in, one embedding per 32 x 32 pixel square out.

use crate::config::{Config, VisionConfig};
use crate::model::Positions;
use crate::nn::{Linear, rotate_half, softmax_last};
use crate::weights::Weights;
use anyhow::{Result, ensure};
use candle_core::{D, DType, Device, Tensor};

/// An RGB image, 8 bits per channel, rows from the top.
#[derive(Clone, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl Image {
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self> {
        ensure!(rgb.len() == width * height * 3, "image data does not match {width} x {height}");
        Ok(Self { width, height, rgb })
    }
}

/// The closest size the encoder accepts (sides are multiples of `unit`) after shrinking by `scale`.
pub fn fit(width: usize, height: usize, scale: f64, unit: usize) -> (usize, usize) {
    let side = |n: usize| ((n as f64 * scale / unit as f64).round() as usize).max(1) * unit;
    (side(width), side(height))
}

/// An image cut into patches: `[patches, values]`, and its size in patches.
pub struct Patches {
    pub values: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    /// If only some of the image is here: which of its tokens, counted row by row. Each is 2 x 2 patches. They keep the
    /// places they have in the whole image.
    pub only: Option<Vec<usize>>,
}

struct Block {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

struct LayerNorm {
    scale: Tensor,
    shift: Tensor,
}

impl LayerNorm {
    fn load(w: &Weights, name: &str) -> Result<Self> {
        Ok(Self {
            scale: w.get(&format!("{name}.weight"))?.to_dtype(DType::F32)?,
            shift: w.get(&format!("{name}.bias"))?.to_dtype(DType::F32)?,
        })
    }

    /// The averages are taken in 32-bit whatever the model's number format is. A 16-bit number holds three digits,
    /// and adding up a thousand of them in 16-bit loses most of that.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let wide = x.to_dtype(DType::F32)?;
        let wide = wide.broadcast_sub(&wide.mean_keepdim(D::Minus1)?)?;
        let y = crate::nn::rms(&wide, 1e-6)?.broadcast_mul(&self.scale)?.broadcast_add(&self.shift)?;
        Ok(y.to_dtype(x.dtype())?)
    }
}

pub struct Vision {
    config: VisionConfig,
    embed: Linear,
    places: Tensor,
    blocks: Vec<Block>,
    norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    device: Device,
    dtype: DType,
    inv_freq: Vec<f32>,
}

impl Vision {
    pub fn load(config: &Config, w: &Weights) -> Result<Self> {
        let c = config.vision_config.clone();
        let root = "model.visual";
        let lin = |n: String| Linear::load(w, &n, true);
        let blocks = (0..c.depth)
            .map(|i| {
                let n = format!("{root}.blocks.{i}");
                Ok(Block {
                    norm1: LayerNorm::load(w, &format!("{n}.norm1"))?,
                    qkv: lin(format!("{n}.attn.qkv"))?,
                    proj: lin(format!("{n}.attn.proj"))?,
                    norm2: LayerNorm::load(w, &format!("{n}.norm2"))?,
                    fc1: lin(format!("{n}.mlp.linear_fc1"))?,
                    fc2: lin(format!("{n}.mlp.linear_fc2"))?,
                })
            })
            .collect::<Result<_>>()?;
        // The patch embedding is stored as a 3D convolution whose step equals its size: a plain matrix in disguise.
        let kernel = w.get(&format!("{root}.patch_embed.proj.weight"))?.flatten_from(1)?;
        let embed = Linear::new(kernel.t()?.contiguous()?, Some(w.get(&format!("{root}.patch_embed.proj.bias"))?));
        let axis = c.hidden_size / c.num_heads / 2;
        Ok(Self {
            embed,
            places: w.get(&format!("{root}.pos_embed.weight"))?,
            blocks,
            norm: LayerNorm::load(w, &format!("{root}.merger.norm"))?,
            fc1: lin(format!("{root}.merger.linear_fc1"))?,
            fc2: lin(format!("{root}.merger.linear_fc2"))?,
            device: w.device.clone(),
            dtype: w.dtype,
            inv_freq: (0..axis / 2).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / axis as f32)).collect(),
            config: c,
        })
    }

    /// Pixels per token side.
    pub fn unit(&self) -> usize {
        self.config.patch_size * self.config.spatial_merge_size
    }

    /// Row and column of every patch, in the encoder's order: 2 x 2 neighbours stay together. With `only`, the patches
    /// of those tokens and no others.
    fn order(&self, rows: usize, cols: usize, only: Option<&[usize]>) -> Vec<(usize, usize)> {
        let m = self.config.spatial_merge_size;
        let token = |r: usize, c: usize| (0..m * m).map(move |i| (r + i / m, c + i % m));
        match only {
            Some(tokens) => tokens.iter().flat_map(|t| token(t / (cols / m) * m, t % (cols / m) * m)).collect(),
            None => (0..rows).step_by(m).flat_map(|r| (0..cols).step_by(m).flat_map(move |c| token(r, c))).collect(),
        }
    }

    /// Cuts an image into patches. A still image fills both frames of the encoder's two-frame patch.
    pub fn prepare(&self, img: &Image) -> Result<Patches> {
        self.cut(img, None)
    }

    /// The same for some of the image's tokens only, counted row by row. The encoder then sees those squares and
    /// nothing around them, each at the place it has on the whole screen.
    pub fn prepare_only(&self, img: &Image, tokens: &[usize]) -> Result<Patches> {
        let all = (img.width / self.unit()) * (img.height / self.unit());
        ensure!(tokens.iter().all(|t| *t < all), "a square is outside the image");
        self.cut(img, Some(tokens.to_vec()))
    }

    fn cut(&self, img: &Image, only: Option<Vec<usize>>) -> Result<Patches> {
        let (p, frames) = (self.config.patch_size, self.config.temporal_patch_size);
        ensure!(img.width.is_multiple_of(self.unit()) && img.height.is_multiple_of(self.unit()), "{} x {} is not a multiple of {}", img.width, img.height, self.unit());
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

    /// The learned position table is a small square; each patch blends its four nearest entries.
    fn place(&self, rows: usize, cols: usize, order: &[(usize, usize)]) -> Result<Tensor> {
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
        let hidden = self.config.hidden_size;
        let near = self.places.index_select(&Tensor::new(index, &self.device)?, 0)?.reshape((n, 4, hidden))?;
        let weight = Tensor::from_vec(weight, (n, 4, 1), &self.device)?.to_dtype(self.dtype)?;
        Ok(near.broadcast_mul(&weight)?.sum(1)?)
    }

    fn rotation(&self, order: &[(usize, usize)]) -> Result<(Tensor, Tensor)> {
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
        let shape = (order.len(), 1, width);
        Ok((Tensor::from_vec(cos, shape, &self.device)?, Tensor::from_vec(sin, shape, &self.device)?))
    }

    /// Turns one image into tokens, `[rows * cols / 4, text hidden size]`, or as many as `only` lists.
    pub fn encode(&self, p: &Patches) -> Result<Tensor> {
        let order = self.order(p.rows, p.cols, p.only.as_deref());
        let n = order.len();
        let (heads, hidden) = (self.config.num_heads, self.config.hidden_size);
        let dim = hidden / heads;
        let x = Tensor::from_slice(&p.values, (n, p.values.len() / n), &self.device)?.to_dtype(self.dtype)?;
        let mut x = (self.embed.forward(&x)? + self.place(p.rows, p.cols, &order)?)?;
        let (cos, sin) = self.rotation(&order)?;
        for b in &self.blocks {
            let qkv = b.qkv.forward(&b.norm1.forward(&x)?)?.reshape((n, 3, heads, dim))?;
            let part = |i: usize| -> Result<Tensor> { Ok(qkv.narrow(1, i, 1)?.squeeze(1)?.contiguous()?) };
            let turn = |t: Tensor| -> Result<Tensor> {
                let t = t.to_dtype(DType::F32)?;
                let t = (t.broadcast_mul(&cos)? + rotate_half(&t)?.broadcast_mul(&sin)?)?.to_dtype(self.dtype)?;
                Ok(t.transpose(0, 1)?.contiguous()?)
            };
            let (q, k, v) = (turn(part(0)?)?, turn(part(1)?)?, part(2)?.transpose(0, 1)?.contiguous()?);
            // One head at a time: comparing every patch with every other for all heads at once needs gigabytes.
            let scale = (dim as f64).powf(-0.5);
            let ys = (0..heads)
                .map(|h| {
                    let w = (q.get(h)?.matmul(&k.get(h)?.t()?.contiguous()?)? * scale)?;
                    Ok(softmax_last(&w)?.matmul(&v.get(h)?)?)
                })
                .collect::<Result<Vec<_>>>()?;
            x = (x + b.proj.forward(&Tensor::cat(&ys, 1)?)?)?;
            let y = b.fc1.forward(&b.norm2.forward(&x)?)?.gelu()?;
            x = (x + b.fc2.forward(&y)?)?;
        }
        let m = self.config.spatial_merge_size * self.config.spatial_merge_size;
        let x = self.norm.forward(&x)?.reshape((n / m, hidden * m))?;
        self.fc2.forward(&self.fc1.forward(&x)?.gelu_erf()?)
    }
}

/// Positions for an image of `rows` x `cols` tokens starting at `from`, and where the text after it continues.
pub fn image_positions(from: u32, rows: usize, cols: usize) -> (Positions, u32) {
    some_positions(from, rows, cols, &(0..rows * cols).collect::<Vec<_>>())
}

/// The same for some of the image's tokens only, counted row by row. Each keeps the position it has in the whole
/// image, and the text after it continues where it would after the whole image.
pub fn some_positions(from: u32, rows: usize, cols: usize, tokens: &[usize]) -> (Positions, u32) {
    let each = |f: &dyn Fn(u32, u32) -> u32| -> Vec<u32> { tokens.iter().map(|t| from + f((t / cols) as u32, (t % cols) as u32)).collect() };
    ([each(&|_, _| 0), each(&|r, _| r), each(&|_, c| c)], from + rows.max(cols) as u32)
}
