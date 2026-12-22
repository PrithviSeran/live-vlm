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

    /// Extracts a contiguous rectangular sub-image aligned to `unit`-pixel squares.
    pub fn crop(&self, cols: std::ops::Range<usize>, rows: std::ops::Range<usize>, unit: usize) -> Result<Self> {
        ensure!(cols.start < cols.end && rows.start < rows.end, "empty crop region");
        let (x0, x1) = (cols.start * unit, cols.end * unit);
        let (y0, y1) = (rows.start * unit, rows.end * unit);
        ensure!(x1 <= self.width && y1 <= self.height, "crop {x0}..{x1} x {y0}..{y1} out of {}x{}", self.width, self.height);
        let (w, h) = (x1 - x0, y1 - y0);
        let mut rgb = Vec::with_capacity(w * h * 3);
        let src_stride = self.width * 3;
        for y in y0..y1 {
            let row = y * src_stride;
            rgb.extend_from_slice(&self.rgb[row + x0 * 3..row + x1 * 3]);
        }
        Ok(Self { width: w, height: h, rgb })
    }

    /// Area-averages the image down to at most `max_width` pixels wide (preserving aspect ratio) and black-pads
    /// right/bottom to multiples of `unit`. Returns `(padded_image, (active_width, active_height))`.
    /// When `max_width == 0` or `self.width <= max_width`, pixels are kept unchanged (still padded if needed).
    pub fn downscale_max_width(&self, max_width: usize, unit: usize) -> Result<(Self, (usize, usize))> {
        ensure!(unit > 0 && self.width > 0 && self.height > 0, "invalid image {}x{} or unit {unit}", self.width, self.height);
        let (cap_w, cap_h) = if max_width == 0 || self.width <= max_width {
            (self.width, self.height)
        } else {
            let h = ((self.height as f64 * max_width as f64 / self.width as f64).round() as usize).max(1);
            (max_width, h)
        };
        let (pic_w, pic_h) = (cap_w.next_multiple_of(unit), cap_h.next_multiple_of(unit));
        if (cap_w, cap_h) == (self.width, self.height) && (pic_w, pic_h) == (self.width, self.height) {
            return Ok((self.clone(), (cap_w, cap_h)));
        }
        if (cap_w, cap_h) == (self.width, self.height) {
            let mut rgb = vec![0u8; pic_w * pic_h * 3];
            for y in 0..self.height {
                rgb[y * pic_w * 3..y * pic_w * 3 + self.width * 3]
                    .copy_from_slice(&self.rgb[y * self.width * 3..(y + 1) * self.width * 3]);
            }
            return Ok((Self { width: pic_w, height: pic_h, rgb }, (cap_w, cap_h)));
        }
        // Separable exact box/area filter: horizontal pass into f32 buffer, then vertical pass into padded u8 output.
        let spans = |src: usize, dst: usize| -> Vec<(usize, Vec<f32>)> {
            let scale = src as f64 / dst as f64;
            (0..dst)
                .map(|d| {
                    let lo = d as f64 * scale;
                    let hi = (d + 1) as f64 * scale;
                    let start = lo.floor() as usize;
                    let end = (hi.ceil() as usize).min(src);
                    let mut weights = Vec::with_capacity(end - start);
                    let mut sum = 0.0f64;
                    for s in start..end {
                        let w = (hi.min((s + 1) as f64) - lo.max(s as f64)).max(0.0);
                        weights.push(w as f32);
                        sum += w;
                    }
                    let inv = (1.0 / sum.max(1e-12)) as f32;
                    for w in &mut weights {
                        *w *= inv;
                    }
                    (start, weights)
                })
                .collect()
        };
        let x_spans = spans(self.width, cap_w);
        let y_spans = spans(self.height, cap_h);
        let mut horiz = vec![0.0f32; self.height * cap_w * 3];
        for y in 0..self.height {
            let srow = &self.rgb[y * self.width * 3..(y + 1) * self.width * 3];
            let drow = &mut horiz[y * cap_w * 3..(y + 1) * cap_w * 3];
            for (dx, (start, weights)) in x_spans.iter().enumerate() {
                let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                for (k, &w) in weights.iter().enumerate() {
                    let i = (start + k) * 3;
                    r += srow[i] as f32 * w;
                    g += srow[i + 1] as f32 * w;
                    b += srow[i + 2] as f32 * w;
                }
                let o = dx * 3;
                drow[o] = r;
                drow[o + 1] = g;
                drow[o + 2] = b;
            }
        }
        let mut rgb = vec![0u8; pic_w * pic_h * 3];
        for (dy, (start, weights)) in y_spans.iter().enumerate() {
            let drow = &mut rgb[dy * pic_w * 3..dy * pic_w * 3 + cap_w * 3];
            for dx in 0..cap_w {
                let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                let col = dx * 3;
                for (k, &w) in weights.iter().enumerate() {
                    let i = (start + k) * cap_w * 3 + col;
                    r += horiz[i] * w;
                    g += horiz[i + 1] * w;
                    b += horiz[i + 2] * w;
                }
                drow[col] = r.round().clamp(0.0, 255.0) as u8;
                drow[col + 1] = g.round().clamp(0.0, 255.0) as u8;
                drow[col + 2] = b.round().clamp(0.0, 255.0) as u8;
            }
        }
        Ok((Self { width: pic_w, height: pic_h, rgb }, (cap_w, cap_h)))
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
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() && matches!(x.dtype(), DType::F32 | DType::BF16) {
            return crate::cuda::layernorm(x, &self.scale, &self.shift, 1e-6);
        }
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
        let scale = (dim as f64).powf(-0.5);
        for b in &self.blocks {
            #[cfg(feature = "cuda")]
            let attn_out = if self.device.is_cuda() && matches!(self.dtype, DType::F32 | DType::BF16) {
                let qkv = b.qkv.forward(&b.norm1.forward(&x)?)?;
                let (q, k, v) = crate::cuda::vit_qkv_rope_split(&qkv, &cos, &sin, heads, dim)?;
                // Cap attention score buffer to <= 256M elems (512 MB BF16): all 16 heads run in 1 batched GEMM
                // for N <= 4096 (1280 full screen + all crops), and chunk cleanly on larger native frames.
                let max_elems = 256 * 1024 * 1024;
                let chunk = (max_elems / (n * n).max(1)).clamp(1, heads);
                let y = if chunk == heads {
                    let w = q.matmul(&k.transpose(1, 2)?)?;
                    crate::cuda::softmax_scale_inplace(&w, scale)?;
                    w.matmul(&v)?
                } else {
                    let mut parts = Vec::with_capacity(heads.div_ceil(chunk));
                    let mut h0 = 0;
                    while h0 < heads {
                        let len = (heads - h0).min(chunk);
                        let (qh, kh, vh) = (q.narrow(0, h0, len)?, k.narrow(0, h0, len)?, v.narrow(0, h0, len)?);
                        let w = qh.matmul(&kh.transpose(1, 2)?)?;
                        crate::cuda::softmax_scale_inplace(&w, scale)?;
                        parts.push(w.matmul(&vh)?);
                        h0 += len;
                    }
                    Tensor::cat(&parts, 0)?
                };
                crate::cuda::vit_heads_to_tokens(&y)?
            } else {
                let qkv = b.qkv.forward(&b.norm1.forward(&x)?)?.reshape((n, 3, heads, dim))?;
                let part = |i: usize| -> Result<Tensor> { Ok(qkv.narrow(1, i, 1)?.squeeze(1)?.contiguous()?) };
                let turn = |t: Tensor| -> Result<Tensor> {
                    let t = t.to_dtype(DType::F32)?;
                    let t = (t.broadcast_mul(&cos)? + rotate_half(&t)?.broadcast_mul(&sin)?)?.to_dtype(self.dtype)?;
                    Ok(t.transpose(0, 1)?.contiguous()?)
                };
                let (q, k, v) = (turn(part(0)?)?, turn(part(1)?)?, part(2)?.transpose(0, 1)?.contiguous()?);
                // One head at a time: comparing every patch with every other for all heads at once needs gigabytes.
                let ys = (0..heads)
                    .map(|h| {
                        let w = (q.get(h)?.matmul(&k.get(h)?.t()?.contiguous()?)? * scale)?;
                        Ok(softmax_last(&w)?.matmul(&v.get(h)?)?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Tensor::cat(&ys, 1)?
            };
            #[cfg(not(feature = "cuda"))]
            let attn_out = {
                let qkv = b.qkv.forward(&b.norm1.forward(&x)?)?.reshape((n, 3, heads, dim))?;
                let part = |i: usize| -> Result<Tensor> { Ok(qkv.narrow(1, i, 1)?.squeeze(1)?.contiguous()?) };
                let turn = |t: Tensor| -> Result<Tensor> {
                    let t = t.to_dtype(DType::F32)?;
                    let t = (t.broadcast_mul(&cos)? + rotate_half(&t)?.broadcast_mul(&sin)?)?.to_dtype(self.dtype)?;
                    Ok(t.transpose(0, 1)?.contiguous()?)
                };
                let (q, k, v) = (turn(part(0)?)?, turn(part(1)?)?, part(2)?.transpose(0, 1)?.contiguous()?);
                // One head at a time: comparing every patch with every other for all heads at once needs gigabytes.
                let ys = (0..heads)
                    .map(|h| {
                        let w = (q.get(h)?.matmul(&k.get(h)?.t()?.contiguous()?)? * scale)?;
                        Ok(softmax_last(&w)?.matmul(&v.get(h)?)?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Tensor::cat(&ys, 1)?
            };
            x = (x + b.proj.forward(&attn_out)?)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downscale_max_width_area_averages_and_pads_to_unit() {
        // 1920x1088 uniform color -> 1280x725 active, padded to 1280x736.
        let img = Image::new(1920, 1088, vec![120; 1920 * 1088 * 3]).unwrap();
        let (scaled, (cw, ch)) = img.downscale_max_width(1280, 32).unwrap();
        assert_eq!((cw, ch), (1280, 725));
        assert_eq!((scaled.width, scaled.height), (1280, 736));
        // Active pixels match original value; padding rows are black (0).
        assert_eq!(&scaled.rgb[(724 * 1280 + 640) * 3..][..3], &[120, 120, 120]);
        assert_eq!(&scaled.rgb[(725 * 1280 + 640) * 3..][..3], &[0, 0, 0]);

        // Exact 2x area average of a 4x4 checkerboard (0 and 200 -> 100).
        let mut cb = vec![0u8; 64 * 64 * 3];
        for y in 0..64 {
            for x in 0..64 {
                if (x + y) % 2 == 0 {
                    cb[(y * 64 + x) * 3..][..3].fill(200);
                }
            }
        }
        let img = Image::new(64, 64, cb).unwrap();
        let (half, (cw, ch)) = img.downscale_max_width(32, 32).unwrap();
        assert_eq!((cw, ch), (32, 32));
        assert_eq!((half.width, half.height), (32, 32));
        assert!(half.rgb.iter().all(|&v| v == 100), "expected exact box average 100");

        // No-op when max_width is 0 or >= width (and already UNIT-aligned).
        let (same, cap) = img.downscale_max_width(0, 32).unwrap();
        assert_eq!(cap, (64, 64));
        assert!(same == img);
    }
}
