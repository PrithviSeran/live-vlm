//! Encoder-only Streaming Mimi (`mimi-pytorch-e351c8d8@125.safetensors`) on `candle-core 0.11.1`.
//!
//! Loads only the encoder pipeline (`encoder.*`, `encoder_transformer.*`, `downsample.*`,
//! `quantizer.rvq_{first,rest}.{input_proj,vq}`), skipping all 109 unused decoder tensors
//! (`decoder.*`, `decoder_transformer.*`, `upsample.*`, ~160 MB) and returning on-device
//! `[steps, n_q]` `u32` RVQ codes directly to the LM.

use crate::nn::softmax_last;
use crate::stt::{InterleavedRope, RotatingKvCache, layernorm};
use anyhow::{Context, Result, ensure};
use candle_core::conv::CudnnFwdAlgo;
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{D, DType, Device, Tensor};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PadMode {
    Zero,
    Replicate,
}

/// Per-session streaming state for a single `StreamingConv1d` layer.
pub(crate) struct StreamingConv1dState {
    state_prev: Option<Tensor>,
    left_pad_applied: bool,
}

impl StreamingConv1dState {
    pub(crate) fn new() -> Self {
        Self { state_prev: None, left_pad_applied: false }
    }

    pub(crate) fn reset(&mut self) {
        self.state_prev = None;
        self.left_pad_applied = false;
    }
}

/// Causal streaming 1D convolution matching `moshi::conv::StreamableConv1d` (batch = 1).
pub(crate) struct StreamingConv1d {
    weight: Tensor,
    bias: Option<Tensor>,
    kernel_size: usize,
    stride: usize,
    dilation: usize,
    pad_mode: PadMode,
    #[cfg(test)]
    state: StreamingConv1dState,
}

impl StreamingConv1d {
    pub(crate) fn new(
        weight: Tensor,
        bias: Option<Tensor>,
        stride: usize,
        dilation: usize,
        pad_mode: PadMode,
    ) -> Result<Self> {
        let (out_c, _in_c, kernel_size) = weight.dims3()?;
        ensure!(kernel_size >= stride, "kernel_size {kernel_size} < stride {stride}");
        let bias = match bias {
            Some(b) => Some(b.reshape((1, out_c, 1))?),
            None => None,
        };
        Ok(Self {
            weight,
            bias,
            kernel_size,
            stride,
            dilation,
            pad_mode,
            #[cfg(test)]
            state: StreamingConv1dState::new(),
        })
    }

    fn load(
        st: &MmapedSafetensors,
        prefix: &str,
        stride: usize,
        dilation: usize,
        has_bias: bool,
        pad_mode: PadMode,
        device: &Device,
    ) -> Result<Self> {
        let weight_key = format!("{prefix}.weight");
        let weight = if st.get(&weight_key).is_ok() {
            st.load(&weight_key, device)?.to_dtype(DType::F32)?
        } else {
            let wg = st.load(&format!("{prefix}.weight_g"), device)?.to_dtype(DType::F32)?;
            let wv = st.load(&format!("{prefix}.weight_v"), device)?.to_dtype(DType::F32)?;
            let norm_v = wv.sqr()?.sum_keepdim((1, 2))?.sqrt()?;
            wv.broadcast_mul(&wg)?.broadcast_div(&norm_v)?
        };
        let bias = if has_bias {
            Some(st.load(&format!("{prefix}.bias"), device)?.to_dtype(DType::F32)?)
        } else {
            None
        };
        Self::new(weight, bias, stride, dilation, pad_mode)
    }

    fn pad_left(&self, xs: &Tensor, pad_l: usize) -> Result<Tensor> {
        if pad_l == 0 {
            return Ok(xs.clone());
        }
        match self.pad_mode {
            PadMode::Zero => Ok(xs.pad_with_zeros(D::Minus1, pad_l, 0)?),
            PadMode::Replicate => Ok(xs.pad_with_same(D::Minus1, pad_l, 0)?),
        }
    }

    fn apply_conv(&self, xs: &Tensor) -> Result<Tensor> {
        let ys = xs.conv1d_with_algo(
            &self.weight,
            0,
            self.stride,
            self.dilation,
            1,
            Some(CudnnFwdAlgo::ImplicitGemm),
        )?;
        Ok(match &self.bias {
            Some(b) => ys.broadcast_add(b)?,
            None => ys,
        })
    }

    /// Full offline causal forward pass (used in unit tests to verify streaming parity).
    #[cfg(test)]
    pub(crate) fn forward_full(&self, xs: &Tensor) -> Result<Tensor> {
        let eff_k = (self.kernel_size - 1) * self.dilation + 1;
        let pad_total = eff_k - self.stride;
        let len = xs.dim(D::Minus1)?;
        let n_frames = (len + pad_total).saturating_sub(eff_k) as f64 / self.stride as f64 + 1.0;
        let ideal_len = ((n_frames.ceil() as usize - 1) * self.stride + eff_k).saturating_sub(pad_total);
        let extra = ideal_len.saturating_sub(len);
        let padded = match self.pad_mode {
            PadMode::Zero => xs.pad_with_zeros(D::Minus1, pad_total, extra)?,
            PadMode::Replicate => xs.pad_with_same(D::Minus1, pad_total, extra)?,
        };
        self.apply_conv(&padded)
    }

    /// Streaming causal conv step with external per-session state.
    pub(crate) fn step_with_state(&self, xs: &Tensor, state: &mut StreamingConv1dState) -> Result<Option<Tensor>> {
        let eff_k = (self.kernel_size - 1) * self.dilation + 1;
        if eff_k == 1 && self.stride == 1 {
            return Ok(Some(self.apply_conv(xs)?));
        }

        let xs = if state.left_pad_applied {
            xs.clone()
        } else {
            let padded = self.pad_left(xs, eff_k - self.stride)?;
            state.left_pad_applied = true;
            padded
        };
        let xs = match state.state_prev.take() {
            Some(prev) => Tensor::cat(&[&prev, &xs], D::Minus1)?,
            None => xs,
        };
        let seq_len = xs.dim(D::Minus1)?;
        let num_frames = (seq_len + self.stride).saturating_sub(eff_k) / self.stride;
        if num_frames == 0 {
            state.state_prev = Some(xs);
            return Ok(None);
        }
        let offset = num_frames * self.stride;
        let rem = seq_len - offset;
        state.state_prev = if rem > 0 { Some(xs.narrow(D::Minus1, offset, rem)?) } else { None };
        let in_len = (num_frames - 1) * self.stride + eff_k;
        let window = xs.narrow(D::Minus1, 0, in_len)?;
        Ok(Some(self.apply_conv(&window)?))
    }

    /// Streaming causal conv step matching `moshi::conv::StreamableConv1d::step`.
    #[cfg(test)]
    pub(crate) fn step(&mut self, xs: &Tensor) -> Result<Option<Tensor>> {
        let mut st = std::mem::replace(&mut self.state, StreamingConv1dState::new());
        let res = self.step_with_state(xs, &mut st);
        self.state = st;
        res
    }
}

struct SeaNetResnetState {
    conv1: StreamingConv1dState,
    conv2: StreamingConv1dState,
}

impl SeaNetResnetState {
    fn new() -> Self {
        Self { conv1: StreamingConv1dState::new(), conv2: StreamingConv1dState::new() }
    }

    fn reset(&mut self) {
        self.conv1.reset();
        self.conv2.reset();
    }
}

struct SeaNetResnetBlock {
    conv1: StreamingConv1d,
    conv2: StreamingConv1d,
}

impl SeaNetResnetBlock {
    fn load(st: &MmapedSafetensors, prefix: &str, dilation: usize, device: &Device) -> Result<Self> {
        let conv1 = StreamingConv1d::load(
            st,
            &format!("{prefix}.block.1.conv.conv"),
            1,
            dilation,
            true,
            PadMode::Zero,
            device,
        )?;
        let conv2 = StreamingConv1d::load(
            st,
            &format!("{prefix}.block.3.conv.conv"),
            1,
            1,
            true,
            PadMode::Zero,
            device,
        )?;
        Ok(Self { conv1, conv2 })
    }

    fn step_with_state(&self, xs: &Tensor, state: &mut SeaNetResnetState) -> Result<Tensor> {
        let h = xs.elu(1.0)?;
        let h = self.conv1.step_with_state(&h, &mut state.conv1)?.context("stride-1 resnet conv1 produced no frames")?;
        let h = h.elu(1.0)?;
        let h = self.conv2.step_with_state(&h, &mut state.conv2)?.context("stride-1 resnet conv2 produced no frames")?;
        Ok((h + xs)?)
    }
}

struct SeaNetEncoderLayerState {
    residual: SeaNetResnetState,
    downsample: StreamingConv1dState,
}

struct SeaNetEncoderState {
    init_conv: StreamingConv1dState,
    layers: Vec<SeaNetEncoderLayerState>,
    final_conv: StreamingConv1dState,
}

impl SeaNetEncoderState {
    fn new(num_layers: usize) -> Self {
        Self {
            init_conv: StreamingConv1dState::new(),
            layers: (0..num_layers)
                .map(|_| SeaNetEncoderLayerState {
                    residual: SeaNetResnetState::new(),
                    downsample: StreamingConv1dState::new(),
                })
                .collect(),
            final_conv: StreamingConv1dState::new(),
        }
    }

    fn reset(&mut self) {
        self.init_conv.reset();
        for l in &mut self.layers {
            l.residual.reset();
            l.downsample.reset();
        }
        self.final_conv.reset();
    }
}

struct SeaNetEncoderLayer {
    residual: SeaNetResnetBlock,
    downsample: StreamingConv1d,
}

struct SeaNetEncoder {
    init_conv: StreamingConv1d,
    layers: Vec<SeaNetEncoderLayer>,
    final_conv: StreamingConv1d,
}

impl SeaNetEncoder {
    fn load(st: &MmapedSafetensors, device: &Device) -> Result<Self> {
        let ratios = [8usize, 6, 5, 4];
        let mut layer_idx = 0usize;
        let init_conv = StreamingConv1d::load(
            st,
            &format!("encoder.model.{layer_idx}.conv.conv"),
            1,
            1,
            true,
            PadMode::Zero,
            device,
        )?;
        layer_idx += 1;

        let mut layers = Vec::with_capacity(ratios.len());
        for &ratio in ratios.iter().rev() {
            let residual = SeaNetResnetBlock::load(st, &format!("encoder.model.{layer_idx}"), 1, device)?;
            layer_idx += 1;
            let downsample = StreamingConv1d::load(
                st,
                &format!("encoder.model.{}.conv.conv", layer_idx + 1),
                ratio,
                1,
                true,
                PadMode::Zero,
                device,
            )?;
            layer_idx += 2;
            layers.push(SeaNetEncoderLayer { residual, downsample });
        }

        let final_conv = StreamingConv1d::load(
            st,
            &format!("encoder.model.{}.conv.conv", layer_idx + 1),
            1,
            1,
            true,
            PadMode::Zero,
            device,
        )?;
        Ok(Self { init_conv, layers, final_conv })
    }

    fn new_state(&self) -> SeaNetEncoderState {
        SeaNetEncoderState::new(self.layers.len())
    }

    fn step_with_state(&self, pcm: &Tensor, state: &mut SeaNetEncoderState) -> Result<Option<Tensor>> {
        let Some(mut xs) = self.init_conv.step_with_state(pcm, &mut state.init_conv)? else { return Ok(None) };
        for (layer, l_state) in self.layers.iter().zip(&mut state.layers) {
            xs = layer.residual.step_with_state(&xs, &mut l_state.residual)?;
            let Some(next) = layer.downsample.step_with_state(&xs.elu(1.0)?, &mut l_state.downsample)? else { return Ok(None) };
            xs = next;
        }
        self.final_conv.step_with_state(&xs.elu(1.0)?, &mut state.final_conv)
    }
}

struct EncoderTransformerLayer {
    norm1_w: Tensor,
    norm1_b: Tensor,
    norm2_w: Tensor,
    norm2_b: Tensor,
    in_proj: Tensor,
    out_proj: Tensor,
    linear1: Tensor,
    linear2: Tensor,
    layer_scale_1: Tensor,
    layer_scale_2: Tensor,
    num_heads: usize,
    head_dim: usize,
}

impl EncoderTransformerLayer {
    fn load(st: &MmapedSafetensors, idx: usize, num_heads: usize, head_dim: usize, device: &Device) -> Result<Self> {
        let p = format!("encoder_transformer.transformer.layers.{idx}");
        let load = |suffix: &str| -> Result<Tensor> {
            Ok(st.load(&format!("{p}.{suffix}"), device)?.to_dtype(DType::F32)?)
        };
        Ok(Self {
            norm1_w: load("norm1.weight")?,
            norm1_b: load("norm1.bias")?,
            norm2_w: load("norm2.weight")?,
            norm2_b: load("norm2.bias")?,
            in_proj: load("self_attn.in_proj_weight")?,
            out_proj: load("self_attn.out_proj.weight")?,
            linear1: load("linear1.weight")?,
            linear2: load("linear2.weight")?,
            layer_scale_1: load("layer_scale_1.scale")?,
            layer_scale_2: load("layer_scale_2.scale")?,
            num_heads,
            head_dim,
        })
    }

    fn forward_with_kv(
        &self,
        xs: &Tensor,
        rope: &InterleavedRope,
        start_pos: usize,
        mask: Option<&Tensor>,
        kv_cache: &mut RotatingKvCache,
    ) -> Result<Tensor> {
        let (t, d_model) = xs.dims2()?;
        let h = layernorm(xs, &self.norm1_w, &self.norm1_b, 1e-5)?;
        let qkv = h.matmul(&self.in_proj.t()?)?.reshape((t, 3, self.num_heads, self.head_dim))?;
        let q = qkv.narrow(1, 0, 1)?.squeeze(1)?.transpose(0, 1)?.contiguous()?;
        let k = qkv.narrow(1, 1, 1)?.squeeze(1)?.transpose(0, 1)?.contiguous()?;
        let v = qkv.narrow(1, 2, 1)?.squeeze(1)?.transpose(0, 1)?.contiguous()?;

        let q = rope.apply(&q, start_pos)?;
        let k = rope.apply(&k, start_pos)?;
        let (k, v) = kv_cache.append(&k, &v)?;

        let scale = (self.head_dim as f64).powf(-0.5);
        let scores = (q.matmul(&k.transpose(1, 2)?)? * scale)?;
        let scores = match mask {
            Some(m) => scores.broadcast_add(m)?,
            None => scores,
        };
        let ws = softmax_last(&scores)?;
        let attn = ws.matmul(&v)?.transpose(0, 1)?.reshape((t, d_model))?.matmul(&self.out_proj.t()?)?;
        let xs = (xs + attn.broadcast_mul(&self.layer_scale_1)?)?;

        let h2 = layernorm(&xs, &self.norm2_w, &self.norm2_b, 1e-5)?;
        let mlp = h2.matmul(&self.linear1.t()?)?.gelu_erf()?.matmul(&self.linear2.t()?)?;
        Ok((xs + mlp.broadcast_mul(&self.layer_scale_2)?)?)
    }
}

struct EncoderTransformer {
    layers: Vec<EncoderTransformerLayer>,
    rope: InterleavedRope,
    num_heads: usize,
    head_dim: usize,
    context: usize,
}

impl EncoderTransformer {
    fn load(st: &MmapedSafetensors, device: &Device) -> Result<Self> {
        let (num_layers, num_heads, head_dim, context) = (8, 8, 64, 250);
        let rope = InterleavedRope::new(head_dim, 10_000.0, 2048, device)?;
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(EncoderTransformerLayer::load(st, i, num_heads, head_dim, device)?);
        }
        Ok(Self { layers, rope, num_heads, head_dim, context })
    }

    fn new_kv(&self, device: &Device) -> Result<Vec<RotatingKvCache>> {
        (0..self.layers.len())
            .map(|_| RotatingKvCache::new(self.num_heads, self.context, self.head_dim, DType::F32, device))
            .collect()
    }

    /// Runs `xs` (`[1, 512, T]`) through the 8-layer causal encoder transformer, returning `[1, 512, T]`.
    fn step_with_state(&self, xs: &Tensor, kv_caches: &mut [RotatingKvCache]) -> Result<Tensor> {
        let (b, c, t) = xs.dims3()?;
        ensure!(b == 1, "Mimi EncoderTransformer expects batch=1, got {b}");
        let start_pos = kv_caches[0].current_seq_len();
        let mask = if t == 1 {
            None
        } else {
            let ks = kv_caches[0].positions(t);
            let mut m = Vec::with_capacity(t * ks.len());
            for j in 0..t {
                let t_pos = start_pos + j;
                for &k_pos in &ks {
                    m.push(if k_pos <= t_pos && t_pos <= k_pos + self.context {
                        0.0f32
                    } else {
                        f32::NEG_INFINITY
                    });
                }
            }
            Some(Tensor::from_vec(m, (1, t, ks.len()), xs.device())?)
        };

        let mut h = xs.squeeze(0)?.t()?.contiguous()?;
        for (layer, kv) in self.layers.iter().zip(kv_caches.iter_mut()) {
            h = layer.forward_with_kv(&h, &self.rope, start_pos, mask.as_ref(), kv)?;
        }
        Ok(h.t()?.contiguous()?.reshape((1, c, t))?)
    }
}

struct EuclideanCodebook {
    embedding: Tensor, // [2048, 256]
    c2: Tensor,        // [1, 2048] = 0.5 * ||e||^2
}

impl EuclideanCodebook {
    fn load(st: &MmapedSafetensors, prefix: &str, device: &Device) -> Result<Self> {
        let usage = st.load(&format!("{prefix}.cluster_usage"), device)?.to_dtype(DType::F32)?;
        let emb_sum = st.load(&format!("{prefix}.embedding_sum"), device)?.to_dtype(DType::F32)?;
        let usage = usage.maximum(1e-5f32)?.unsqueeze(1)?;
        let embedding = emb_sum.broadcast_div(&usage)?;
        let c2 = (embedding.sqr()?.sum(D::Minus1)? * 0.5)?.unsqueeze(0)?;
        Ok(Self { embedding, c2 })
    }

    /// Encodes `xs` (`[T, 256]`) -> `[T]` `u32` codebook indices on device.
    fn encode(&self, xs: &Tensor) -> Result<Tensor> {
        let dot = xs.matmul(&self.embedding.t()?)?;
        Ok(self.c2.broadcast_sub(&dot)?.argmin(D::Minus1)?)
    }
}

struct SplitRvqEncoder {
    first_proj: Tensor,
    first_cb: EuclideanCodebook,
    rest_proj: Tensor,
    rest_cbs: Vec<EuclideanCodebook>,
}

impl SplitRvqEncoder {
    fn load(st: &MmapedSafetensors, n_q: usize, device: &Device) -> Result<Self> {
        ensure!(n_q >= 1, "n_q must be >= 1");
        let load_proj = |key: &str| -> Result<Tensor> {
            Ok(st.load(key, device)?.to_dtype(DType::F32)?.squeeze(2)?)
        };
        let first_proj = load_proj("quantizer.rvq_first.input_proj.weight")?;
        let first_cb = EuclideanCodebook::load(st, "quantizer.rvq_first.vq.layers.0._codebook", device)?;
        let rest_proj = load_proj("quantizer.rvq_rest.input_proj.weight")?;
        let mut rest_cbs = Vec::with_capacity(n_q - 1);
        for i in 0..(n_q - 1) {
            rest_cbs.push(EuclideanCodebook::load(
                st,
                &format!("quantizer.rvq_rest.vq.layers.{i}._codebook"),
                device,
            )?);
        }
        Ok(Self { first_proj, first_cb, rest_proj, rest_cbs })
    }

    /// Quantizes `[1, 512, T]` into on-device `[T, n_q]` `u32` codes (no CPU round-trip).
    fn encode(&self, xs: &Tensor) -> Result<Tensor> {
        let xs_t = xs.squeeze(0)?.t()?.contiguous()?; // [T, 512]
        let mut all_codes = Vec::with_capacity(1 + self.rest_cbs.len());

        let first_in = xs_t.matmul(&self.first_proj.t()?)?;
        all_codes.push(self.first_cb.encode(&first_in)?);

        if !self.rest_cbs.is_empty() {
            let mut residual = xs_t.matmul(&self.rest_proj.t()?)?;
            let last = self.rest_cbs.len() - 1;
            for (i, cb) in self.rest_cbs.iter().enumerate() {
                let idx = cb.encode(&residual)?;
                if i < last {
                    let quantized = cb.embedding.index_select(&idx, 0)?;
                    residual = (residual - quantized)?;
                }
                all_codes.push(idx);
            }
        }
        Ok(Tensor::stack(&all_codes, 1)?)
    }
}

/// Per-user mutable streaming state for `MimiWeights` (~6 MiB VRAM per slot).
pub struct MimiState {
    encoder: SeaNetEncoderState,
    transformer_kv: Vec<RotatingKvCache>,
    downsample: StreamingConv1dState,
}

impl MimiState {
    pub fn reset(&mut self) {
        self.encoder.reset();
        for kv in &mut self.transformer_kv {
            kv.reset();
        }
        self.downsample.reset();
    }
}

/// Immutable shared Mimi encoder weights (loaded once and shared across `N` concurrent user slots).
pub struct MimiWeights {
    encoder: SeaNetEncoder,
    encoder_transformer: EncoderTransformer,
    downsample: StreamingConv1d,
    quantizer: SplitRvqEncoder,
    device: Device,
}

impl MimiWeights {
    pub fn load(mimi_path: &Path, n_q: usize, device: &Device) -> Result<Self> {
        let st = unsafe { MmapedSafetensors::new(mimi_path)? };
        let encoder = SeaNetEncoder::load(&st, device)?;
        let encoder_transformer = EncoderTransformer::load(&st, device)?;
        let downsample = StreamingConv1d::load(
            &st,
            "downsample.conv.conv.conv",
            2,
            1,
            false,
            PadMode::Replicate,
            device,
        )?;
        let quantizer = SplitRvqEncoder::load(&st, n_q, device)?;
        Ok(Self { encoder, encoder_transformer, downsample, quantizer, device: device.clone() })
    }

    pub fn new_state(&self) -> Result<MimiState> {
        Ok(MimiState {
            encoder: self.encoder.new_state(),
            transformer_kv: self.encoder_transformer.new_kv(&self.device)?,
            downsample: StreamingConv1dState::new(),
        })
    }

    /// Encodes `[1, 1, samples]` F32 PCM into on-device `[steps, n_q]` `u32` codes using per-session `state`.
    pub fn encode_step(&self, pcm: &Tensor, state: &mut MimiState) -> Result<Option<Tensor>> {
        let Some(xs) = self.encoder.step_with_state(pcm, &mut state.encoder)? else { return Ok(None) };
        let xs = self.encoder_transformer.step_with_state(&xs, &mut state.transformer_kv)?;
        let Some(xs) = self.downsample.step_with_state(&xs, &mut state.downsample)? else { return Ok(None) };
        Ok(Some(self.quantizer.encode(&xs)?))
    }
}

/// Complete encoder-only streaming Mimi model (`24 kHz PCM -> 12.5 Hz [steps, n_q] u32` codes).
pub struct MimiEncoder {
    weights: std::sync::Arc<MimiWeights>,
    state: MimiState,
}

impl MimiEncoder {
    pub fn load(mimi_path: &Path, n_q: usize, device: &Device) -> Result<Self> {
        let weights = std::sync::Arc::new(MimiWeights::load(mimi_path, n_q, device)?);
        let state = weights.new_state()?;
        Ok(Self { weights, state })
    }

    pub fn reset_state(&mut self) {
        self.state.reset();
    }

    /// Encodes `[1, 1, samples]` F32 PCM into on-device `[steps, n_q]` `u32` codes (if any frames emitted).
    pub fn encode_step(&mut self, pcm: &Tensor) -> Result<Option<Tensor>> {
        self.weights.encode_step(pcm, &mut self.state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_streaming_conv_parity(
        k: usize,
        stride: usize,
        dilation: usize,
        pad_mode: PadMode,
        chunk_len: usize,
        n_chunks: usize,
        has_bias: bool,
    ) -> Result<()> {
        let dev = Device::Cpu;
        let (in_c, out_c) = (4, 6);
        let total = chunk_len * n_chunks;
        let w_data: Vec<f32> = (0..out_c * in_c * k).map(|i| ((i * 37 % 97) as f32 - 48.0) * 0.02).collect();
        let w = Tensor::from_vec(w_data, (out_c, in_c, k), &dev)?;
        let b = if has_bias {
            Some(Tensor::from_vec((0..out_c).map(|i| i as f32 * 0.1 - 0.25).collect(), out_c, &dev)?)
        } else {
            None
        };
        let x_data: Vec<f32> = (0..in_c * total).map(|i| ((i * 19 % 53) as f32 - 26.0) * 0.05).collect();
        let xs = Tensor::from_vec(x_data, (1, in_c, total), &dev)?;

        let mut conv = StreamingConv1d::new(w, b, stride, dilation, pad_mode)?;
        let full = conv.forward_full(&xs)?;
        let mut pieces = Vec::new();
        for c in 0..n_chunks {
            let slice = xs.narrow(D::Minus1, c * chunk_len, chunk_len)?;
            if let Some(y) = conv.step(&slice)? {
                pieces.push(y);
            }
        }
        let streamed = Tensor::cat(&pieces, D::Minus1)?;
        assert_eq!(full.dims(), streamed.dims());
        let diff = (&full - &streamed)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        assert!(
            diff < 1e-5,
            "streaming conv parity failed (k={k}, s={stride}, d={dilation}, pad={pad_mode:?}, chunk={chunk_len}): max diff {diff}"
        );
        Ok(())
    }

    #[test]
    fn streaming_causal_conv_matches_full_forward() -> Result<()> {
        for pad_mode in [PadMode::Zero, PadMode::Replicate] {
            for has_bias in [false, true] {
                check_streaming_conv_parity(1, 1, 1, pad_mode, 3, 5, has_bias)?;
                check_streaming_conv_parity(3, 1, 1, pad_mode, 4, 5, has_bias)?;
                check_streaming_conv_parity(7, 1, 1, pad_mode, 8, 4, has_bias)?;
                check_streaming_conv_parity(4, 2, 1, pad_mode, 2, 6, has_bias)?;
                check_streaming_conv_parity(8, 4, 1, pad_mode, 4, 5, has_bias)?;
                check_streaming_conv_parity(10, 5, 1, pad_mode, 5, 4, has_bias)?;
                check_streaming_conv_parity(12, 6, 1, pad_mode, 6, 4, has_bias)?;
                check_streaming_conv_parity(16, 8, 1, pad_mode, 8, 4, has_bias)?;
                check_streaming_conv_parity(3, 1, 2, pad_mode, 3, 6, has_bias)?;
            }
        }
        Ok(())
    }
}
