//! Image preparation and the vision encoder: pixels in, one embedding per 32 x 32 pixel square out.

use crate::config::{Config, VisionConfig};
use crate::model::Positions;
use crate::nn::{Linear, rotate_half, softmax_last};
use crate::weights::Weights;
use anyhow::{Result, ensure};
use candle_core::{DType, Device, Tensor};
use std::collections::VecDeque;
use std::sync::Mutex;

/// An RGB image, 8 bits per channel, rows from the top.
#[derive(Clone, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Image").field("width", &self.width).field("height", &self.height).finish()
    }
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

    /// Crops a normalized `0..=1000` bounding box from `self` and resamples it to exact `unit`-aligned dimensions
    /// (with zero black padding), returning `(zoomed_image, exact_rect_1000)`.
    ///
    /// When `self` is an unpadded native-resolution screen backing a bottom/right-padded `shown` frame, use
    /// [`Image::crop_and_scale_box_in_padded`] so `box_1000` and the returned `Rect` remain exact in Region 0's
    /// padded `0..=1000` coordinate space.
    pub fn crop_and_scale_box(
        &self,
        box_1000: [u16; 4],
        target_max_side: usize,
        max_squares: usize,
        unit: usize,
    ) -> Result<(Self, crate::patches::Rect)> {
        self.crop_and_scale_box_in_padded(
            box_1000,
            (self.width, self.height),
            (self.width, self.height),
            target_max_side,
            max_squares,
            unit,
        )
    }

    /// Crops `box_1000` (expressed in Region 0's `padded_size` `0..=1000` coordinate space) from `self` (which spans
    /// the unpadded `active_size` area of Region 0), returning `(zoomed_image, exact_rect_in_padded_1000)`.
    ///
    /// Narrow boxes are padded symmetrically around their center to at least `160` normalized units (clamped to
    /// the active area) so slightly rough aim never clips the target. Downscaling uses an exact area filter;
    /// upscaling uses crisp separable Catmull-Rom cubic interpolation (capped at `3.0x`).
    pub fn crop_and_scale_box_in_padded(
        &self,
        box_1000: [u16; 4],
        active_size: (usize, usize),
        padded_size: (usize, usize),
        target_max_side: usize,
        max_squares: usize,
        unit: usize,
    ) -> Result<(Self, crate::patches::Rect)> {
        ensure!(unit > 0 && self.width > 0 && self.height > 0, "invalid image {}x{} or unit {unit}", self.width, self.height);
        ensure!(
            active_size.0 > 0 && active_size.1 > 0 && padded_size.0 >= active_size.0 && padded_size.1 >= active_size.1,
            "invalid active/padded sizes {:?} / {:?}",
            active_size,
            padded_size
        );
        ensure!(target_max_side >= unit * 2 && max_squares >= 4, "invalid zoom target bounds");
        let [mut x0, mut y0, mut x1, mut y1] = box_1000;
        ensure!(x0 < x1 && y0 < y1 && x1 <= 1000 && y1 <= 1000, "invalid zoom box {:?}", box_1000);

        let active_max_x = ((active_size.0 as f64 / padded_size.0 as f64) * 1000.0).round().clamp(1.0, 1000.0) as i32;
        let active_max_y = ((active_size.1 as f64 / padded_size.1 as f64) * 1000.0).round().clamp(1.0, 1000.0) as i32;

        // Pad tiny boxes symmetrically to >= 160 normalized units (clamped to active area) so targets stay inside crop.
        const MIN_SPAN: i32 = 160;
        let pad_axis = |a: u16, b: u16, limit: i32| -> (u16, u16) {
            let mut lo = (a as i32).min(limit - 1).max(0);
            let mut hi = (b as i32).min(limit).max(lo + 1);
            let min_span = MIN_SPAN.min(limit);
            if hi - lo < min_span {
                let center = (lo + hi) / 2;
                lo = center - min_span / 2;
                hi = lo + min_span;
                if lo < 0 {
                    hi -= lo;
                    lo = 0;
                }
                if hi > limit {
                    lo -= hi - limit;
                    hi = limit;
                }
            }
            (lo.clamp(0, (limit - 1).max(0)) as u16, hi.clamp(1, limit) as u16)
        };
        (x0, x1) = pad_axis(x0, x1, active_max_x);
        (y0, y1) = pad_axis(y0, y1, active_max_y);

        // Convert from padded Region 0 `0..=1000` into `self`'s native pixel grid.
        let scale_x = (padded_size.0 as f64 / active_size.0 as f64) * (self.width as f64 / 1000.0);
        let scale_y = (padded_size.1 as f64 / active_size.1 as f64) * (self.height as f64 / 1000.0);
        let px0 = (x0 as f64 * scale_x).floor().clamp(0.0, (self.width - 1) as f64) as usize;
        let py0 = (y0 as f64 * scale_y).floor().clamp(0.0, (self.height - 1) as f64) as usize;
        let px1 = (x1 as f64 * scale_x).ceil().clamp((px0 + 1) as f64, self.width as f64) as usize;
        let py1 = (y1 as f64 * scale_y).ceil().clamp((py0 + 1) as f64, self.height as f64) as usize;
        let (src_w, src_h) = (px1 - px0, py1 - py0);

        // Project exact pixel bounds back into Region 0's padded `0..=1000` coordinate space (zero drift).
        let inv_x = 1000.0 * (active_size.0 as f64 / padded_size.0 as f64) / self.width as f64;
        let inv_y = 1000.0 * (active_size.1 as f64 / padded_size.1 as f64) / self.height as f64;
        let rx0 = (px0 as f64 * inv_x).round().clamp(0.0, 999.0) as u16;
        let ry0 = (py0 as f64 * inv_y).round().clamp(0.0, 999.0) as u16;
        let rx1 = (px1 as f64 * inv_x).round().clamp((rx0 + 1) as f64, 1000.0) as u16;
        let ry1 = (py1 as f64 * inv_y).round().clamp((ry0 + 1) as f64, 1000.0) as u16;

        let mut scale = (target_max_side as f64 / src_w.max(src_h) as f64).min(3.0);
        let sq_est = (src_w as f64 * scale / unit as f64) * (src_h as f64 * scale / unit as f64);
        if sq_est > max_squares as f64 {
            scale *= (max_squares as f64 / sq_est).sqrt();
        }
        let max_side_aligned = (target_max_side / unit).max(2) * unit;
        let mut dst_w = (((src_w as f64 * scale / unit as f64).round() as usize).max(2) * unit).min(max_side_aligned);
        let mut dst_h = (((src_h as f64 * scale / unit as f64).round() as usize).max(2) * unit).min(max_side_aligned);
        while (dst_w / unit) * (dst_h / unit) > max_squares {
            if dst_w >= dst_h && dst_w > unit * 2 {
                dst_w -= unit;
            } else if dst_h > unit * 2 {
                dst_h -= unit;
            } else {
                break;
            }
        }

        // Extract raw crop into contiguous buffer, then run separable resample (area downscale / Catmull-Rom upscale).
        let mut cropped = Vec::with_capacity(src_w * src_h * 3);
        let stride = self.width * 3;
        for y in py0..py1 {
            let row = y * stride;
            cropped.extend_from_slice(&self.rgb[row + px0 * 3..row + px1 * 3]);
        }

        let make_taps = |src: usize, dst: usize| -> Vec<Vec<(usize, f32)>> {
            if dst <= src {
                let ratio = src as f64 / dst as f64;
                (0..dst)
                    .map(|d| {
                        let lo = d as f64 * ratio;
                        let hi = (d + 1) as f64 * ratio;
                        let start = lo.floor() as usize;
                        let end = (hi.ceil() as usize).min(src);
                        let mut taps = Vec::with_capacity(end - start);
                        let mut sum = 0.0f64;
                        for s in start..end {
                            let w = (hi.min((s + 1) as f64) - lo.max(s as f64)).max(0.0);
                            taps.push((s, w as f32));
                            sum += w;
                        }
                        let inv = (1.0 / sum.max(1e-12)) as f32;
                        for (_, w) in &mut taps {
                            *w *= inv;
                        }
                        taps
                    })
                    .collect()
            } else {
                // Catmull-Rom cubic interpolation (a = -0.5) keeps small UI edges and text sharp.
                let catmull = |t: f64| -> f64 {
                    let x = t.abs();
                    if x < 1.0 {
                        1.5 * x * x * x - 2.5 * x * x + 1.0
                    } else if x < 2.0 {
                        -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0
                    } else {
                        0.0
                    }
                };
                let ratio = src as f64 / dst as f64;
                (0..dst)
                    .map(|d| {
                        let pos = (d as f64 + 0.5) * ratio - 0.5;
                        let base = pos.floor() as isize;
                        let mut taps = Vec::with_capacity(4);
                        let mut sum = 0.0f64;
                        for k in -1..=2 {
                            let s = (base + k).clamp(0, (src - 1) as isize) as usize;
                            let w = catmull(pos - (base + k) as f64);
                            if w.abs() > 1e-6 {
                                taps.push((s, w as f32));
                                sum += w;
                            }
                        }
                        let inv = (1.0 / sum.max(1e-12)) as f32;
                        for (_, w) in &mut taps {
                            *w *= inv;
                        }
                        taps
                    })
                    .collect()
            }
        };

        let x_taps = make_taps(src_w, dst_w);
        let y_taps = make_taps(src_h, dst_h);
        let mut horiz = vec![0.0f32; src_h * dst_w * 3];
        for y in 0..src_h {
            let srow = &cropped[y * src_w * 3..(y + 1) * src_w * 3];
            let drow = &mut horiz[y * dst_w * 3..(y + 1) * dst_w * 3];
            for (dx, taps) in x_taps.iter().enumerate() {
                let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                for &(sx, w) in taps {
                    let i = sx * 3;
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
        let mut rgb = vec![0u8; dst_w * dst_h * 3];
        for (dy, taps) in y_taps.iter().enumerate() {
            let drow = &mut rgb[dy * dst_w * 3..(dy + 1) * dst_w * 3];
            for dx in 0..dst_w {
                let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                let col = dx * 3;
                for &(sy, w) in taps {
                    let i = sy * dst_w * 3 + col;
                    r += horiz[i] * w;
                    g += horiz[i + 1] * w;
                    b += horiz[i + 2] * w;
                }
                drow[col] = r.round().clamp(0.0, 255.0) as u8;
                drow[col + 1] = g.round().clamp(0.0, 255.0) as u8;
                drow[col + 2] = b.round().clamp(0.0, 255.0) as u8;
            }
        }
        Ok((Self { width: dst_w, height: dst_h, rgb }, crate::patches::Rect { box_1000: [rx0, ry0, rx1, ry1], zoomed: true }))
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
        if w.is_packed() {
            return Ok(Self {
                scale: w.get(&format!("{name}.weight_f32"))?,
                shift: w.get(&format!("{name}.bias_f32"))?,
            });
        }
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
        crate::nn::layernorm_candle(x, &self.scale, &self.shift, 1e-6)
    }
}

const GEOM_CACHE_CAP: usize = 8;

#[derive(Clone, PartialEq, Eq)]
struct GeomKey {
    rows: usize,
    cols: usize,
    only: Option<Vec<usize>>,
}

#[derive(Clone)]
struct GeomEntry {
    place: Tensor,
    cos: Tensor,
    sin: Tensor,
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
    geom_cache: Mutex<VecDeque<(GeomKey, GeomEntry)>>,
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
        let embed_w = if w.is_packed() {
            w.get(&format!("{root}.patch_embed.proj.weight_t"))?
        } else {
            w.get(&format!("{root}.patch_embed.proj.weight"))?.flatten_from(1)?.t()?.contiguous()?
        };
        let embed = Linear::new(embed_w, Some(w.get(&format!("{root}.patch_embed.proj.bias"))?));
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
            geom_cache: Mutex::new(VecDeque::with_capacity(GEOM_CACHE_CAP)),
            config: c,
        })
    }

    /// Number of cached `(rows, cols, only)` position/rotation entries (max 8).
    pub fn geom_cache_len(&self) -> usize {
        self.geom_cache.lock().unwrap_or_else(|e| e.into_inner()).len()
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

    fn block_attn(&self, b: &Block, x: &Tensor, cos: &Tensor, sin: &Tensor, scale: f64) -> Result<Tensor> {
        let n = x.dim(0)?;
        let (heads, hidden) = (self.config.num_heads, self.config.hidden_size);
        let dim = hidden / heads;
        let qkv = b.qkv.forward(&b.norm1.forward(x)?)?;
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() && matches!(self.dtype, DType::F32 | DType::BF16) {
            let (q, k, v) = crate::cuda::vit_qkv_rope_split(&qkv, cos, sin, heads, dim)?;
            if self.dtype == DType::BF16 && dim <= 128 && n > 8192 {
                return crate::cuda::vit_flash_attn_bf16(&q, &k, &v, scale);
            }
            let run_chunk = |qh: &Tensor, kh: &Tensor, vh: &Tensor| -> Result<Tensor> {
                let w = qh.matmul(&kh.transpose(1, 2)?)?;
                crate::cuda::softmax_scale_inplace(&w, scale)?;
                Ok(w.matmul(vh)?)
            };
            // Cap attention score buffer to <= 256M elems (512 MB BF16): all 16 heads run in 1 batched GEMM
            // for N <= 4096 (1280 full screen + all crops), and chunk cleanly on larger native frames.
            let chunk = ((256 * 1024 * 1024) / (n * n).max(1)).clamp(1, heads);
            let y = if chunk == heads {
                run_chunk(&q, &k, &v)?
            } else {
                let parts = (0..heads)
                    .step_by(chunk)
                    .map(|h0| {
                        let len = (heads - h0).min(chunk);
                        run_chunk(&q.narrow(0, h0, len)?, &k.narrow(0, h0, len)?, &v.narrow(0, h0, len)?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Tensor::cat(&parts, 0)?
            };
            return crate::cuda::vit_heads_to_tokens(&y);
        }
        let qkv = qkv.reshape((n, 3, heads, dim))?;
        let part = |i: usize| -> Result<Tensor> { Ok(qkv.narrow(1, i, 1)?.squeeze(1)?.contiguous()?) };
        let turn = |t: Tensor| -> Result<Tensor> {
            let t = t.to_dtype(DType::F32)?;
            let t = (t.broadcast_mul(cos)? + rotate_half(&t)?.broadcast_mul(sin)?)?.to_dtype(self.dtype)?;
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
        Ok(Tensor::cat(&ys, 1)?)
    }

    /// Returns cached `(place, cos, sin)` tensors for `(rows, cols, only)` using an 8-entry LRU cache,
    /// avoiding repeated CPU trig and H2D uploads on fixed-resolution `--full-frames`.
    fn cached_geom(&self, rows: usize, cols: usize, only: Option<&[usize]>, order: &[(usize, usize)]) -> Result<(Tensor, Tensor, Tensor)> {
        {
            let mut cache = self.geom_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(idx) = cache
                .iter()
                .position(|(k, _)| k.rows == rows && k.cols == cols && k.only.as_deref() == only)
            {
                let item = cache.remove(idx).expect("valid cache index");
                let out = (item.1.place.clone(), item.1.cos.clone(), item.1.sin.clone());
                cache.push_front(item);
                return Ok(out);
            }
        }
        let place = self.place(rows, cols, order)?;
        let (cos, sin) = self.rotation(order)?;
        let entry = GeomEntry { place: place.clone(), cos: cos.clone(), sin: sin.clone() };
        let key = GeomKey { rows, cols, only: only.map(|s| s.to_vec()) };
        {
            let mut cache = self.geom_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(idx) = cache
                .iter()
                .position(|(k, _)| k.rows == rows && k.cols == cols && k.only.as_deref() == only)
            {
                let existing = cache.remove(idx).expect("valid cache index");
                cache.push_front(existing);
            } else {
                if cache.len() >= GEOM_CACHE_CAP {
                    cache.pop_back();
                }
                cache.push_front((key, entry));
            }
        }
        Ok((place, cos, sin))
    }

    /// Turns one image into tokens, `[rows * cols / 4, text hidden size]`, or as many as `only` lists.
    pub fn encode(&self, p: &Patches) -> Result<Tensor> {
        let order = self.order(p.rows, p.cols, p.only.as_deref());
        let n = order.len();
        let x = Tensor::from_slice(&p.values, (n, p.values.len() / n), &self.device)?.to_dtype(self.dtype)?;
        self.encode_patches_tensor(x, p.rows, p.cols, p.only.as_deref(), &order)
    }

    /// Directly encodes an `Image` (or a subset of its squares `only`). On CUDA, uploads raw `u8` RGB (8x smaller
    /// H2D) and patchifies directly on GPU in the model dtype, matching `prepare` + `encode` bit-for-bit.
    pub fn encode_image(&self, img: &Image, only: Option<&[usize]>) -> Result<Tensor> {
        ensure!(
            img.width.is_multiple_of(self.unit()) && img.height.is_multiple_of(self.unit()),
            "{} x {} is not a multiple of {}",
            img.width,
            img.height,
            self.unit()
        );
        if let Some(tokens) = only {
            let all = (img.width / self.unit()) * (img.height / self.unit());
            ensure!(tokens.iter().all(|t| *t < all), "a square is outside the image");
        }
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() && matches!(self.dtype, DType::F32 | DType::BF16) {
            let (p, frames) = (self.config.patch_size, self.config.temporal_patch_size);
            let (rows, cols) = (img.height / p, img.width / p);
            let order = self.order(rows, cols, only);
            let mut coords = Vec::with_capacity(order.len() * 2);
            for &(r, c) in &order {
                coords.push(r as u32);
                coords.push(c as u32);
            }
            let x = crate::cuda::vit_patchify_u8(&img.rgb, &coords, img.width, p, frames, &self.device, self.dtype)?;
            return self.encode_patches_tensor(x, rows, cols, only, &order);
        }
        let patches = self.cut(img, only.map(|s| s.to_vec()))?;
        self.encode(&patches)
    }

    fn encode_patches_tensor(&self, x: Tensor, rows: usize, cols: usize, only: Option<&[usize]>, order: &[(usize, usize)]) -> Result<Tensor> {
        let n = order.len();
        let (heads, hidden) = (self.config.num_heads, self.config.hidden_size);
        let dim = hidden / heads;
        let (place, cos, sin) = self.cached_geom(rows, cols, only, order)?;
        let mut x = (self.embed.forward(&x)? + place)?;
        let scale = (dim as f64).powf(-0.5);
        for b in &self.blocks {
            let attn_out = self.block_attn(b, &x, &cos, &sin, scale)?;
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

    #[test]
    fn crop_and_scale_box_pads_tiny_boxes_and_magnifies_cleanly() {
        // 1280x736 screen with a bright red square inside [200..250, 200..250] normalized.
        let (w, h) = (1280, 736);
        let mut rgb = vec![30u8; w * h * 3];
        for y in (h * 200 / 1000)..(h * 250 / 1000) {
            for x in (w * 200 / 1000)..(w * 250 / 1000) {
                let i = (y * w + x) * 3;
                rgb[i] = 240;
                rgb[i + 1] = 20;
                rgb[i + 2] = 20;
            }
        }
        let img = Image::new(w, h, rgb).unwrap();

        // Tiny requested box (40x40 normalized) is symmetrically padded to >= 160x160 and magnified cleanly.
        let (zoomed, rect) = img.crop_and_scale_box([205, 205, 245, 245], 640, 256, 32).unwrap();
        assert_eq!(zoomed.width % 32, 0);
        assert_eq!(zoomed.height % 32, 0);
        assert!((zoomed.width / 32) * (zoomed.height / 32) <= 256);
        assert!(zoomed.width >= 384, "expected 2x+ magnification, got {}x{}", zoomed.width, zoomed.height);
        assert!(rect.box_1000[2] - rect.box_1000[0] >= 158);
        assert!(rect.box_1000[3] - rect.box_1000[1] >= 158);
        // Center of zoomed crop maps back to (225, 225) and is bright red.
        let mapped = rect.map((500, 500));
        assert!(mapped.0.abs_diff(225) <= 2 && mapped.1.abs_diff(225) <= 2, "mapped={mapped:?}");
        let ci = ((zoomed.height / 2) * zoomed.width + (zoomed.width / 2)) * 3;
        assert!(zoomed.rgb[ci] > 200 && zoomed.rgb[ci + 1] < 40);

        // Edge-clamped tiny box near top-left corner keeps full 160-unit span without going out of bounds.
        let (corner, crect) = img.crop_and_scale_box([0, 0, 40, 40], 640, 256, 32).unwrap();
        assert_eq!(crect.box_1000[0], 0);
        assert_eq!(crect.box_1000[1], 0);
        assert!(crect.box_1000[2] >= 158 && crect.box_1000[3] >= 158);
        assert_eq!(corner.width % 32, 0);
        assert_eq!(corner.height % 32, 0);
        assert!(crect.zoomed);

        // Unpadded 1920x1088 native image backing a bottom-padded 1280x736 (active 1280x725) Region 0:
        // a bright target at native bottom (y = 1034/1088 -> padded y_1000 = 936) maps back with <= 2px error.
        let mut nat = vec![20u8; 1920 * 1088 * 3];
        for y in 1018..1050 {
            for x in 944..976 {
                let i = (y * 1920 + x) * 3;
                nat[i] = 250;
            }
        }
        let nat_img = Image::new(1920, 1088, nat).unwrap();
        let (z_nat, r_nat) = nat_img.crop_and_scale_box_in_padded([400, 850, 600, 985], (1280, 725), (1280, 736), 1280, 256, 32).unwrap();
        assert!(r_nat.box_1000[3] <= 986, "must stay within active_h/padded_h=985: {:?}", r_nat.box_1000);
        // Find red center inside zoomed crop and verify it projects onto scaled y=689/736 (~936) in padded space.
        let mut red_y_sum = 0usize;
        let mut red_cnt = 0usize;
        for y in 0..z_nat.height {
            for x in 0..z_nat.width {
                if z_nat.rgb[(y * z_nat.width + x) * 3] > 200 {
                    red_y_sum += y;
                    red_cnt += 1;
                }
            }
        }
        assert!(red_cnt > 10, "expected bright red target inside native crop");
        let local_y = ((red_y_sum as f64 / red_cnt as f64) * 1000.0 / z_nat.height as f64).round() as u16;
        let mapped_y = r_nat.map((500, local_y)).1;
        // True padded y_1000 for native y=1034 is 1034/1088 * 725/736 * 1000 = 936.1.
        assert!(mapped_y.abs_diff(936) <= 3, "expected padded y~936, got {mapped_y} (rect={:?}, local_y={local_y})", r_nat.box_1000);
    }
}
