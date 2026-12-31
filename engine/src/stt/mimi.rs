//! Encoder-only Streaming Mimi (`mimi-pytorch-e351c8d8@125.safetensors`) on `candle-core 0.11.1`.
//!
//! Loads only the encoder pipeline (`encoder.*`, `encoder_transformer.*`, `downsample.*`,
//! `quantizer.rvq_{first,rest}.{input_proj,vq}`), skipping all 109 unused decoder tensors
//! (`decoder.*`, `decoder_transformer.*`, `upsample.*`, ~160 MB) and returning on-device
//! `[steps, n_q]` (or `[B, steps, n_q]`) `u32` RVQ codes directly to the LM.
//!
//! Group A CUDA optimizations (gated by `use_fused_cuda(device)`, preserving `ENGINE_OPS=candle`
//! and CPU/Metal paths verbatim):
//! - Pre-allocated static scratch buffers + ping-pong `prev` buffers eliminating `Tensor::cat`.
//! - Fused `conv_batch_cat_and_save_f32` + `mimi_bias_act_f32` (bias + ELU + residual).
//! - Fused Mimi TF (`mimi_qkv_rope_ring_t2_f32`, `mimi_attn_ring_t2_f32` with inline causal mask,
//!   `mimi_ls_add_layernorm_f32`, `mimi_gelu_erf_inplace_f32`, `mimi_gelu_ls_add_f32`) — zero CPU
//!   causal mask allocation / H2D copy, zero `.contiguous()`, supporting `B = 1..8`.
//! - 1-kernel persistent `rvq32_encode_f32` replacing 163 serial Candle ops (`B = 1..8`).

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
    /// Ping-pong buffer for zero-aliasing `prev_out` swap (and zero-alloc steady state on all backends).
    prev_scratch: Option<Tensor>,
    /// Pre-allocated static steady-state `[1, C, in_len]` scratch eliminating `Tensor::cat` allocs.
    in_buf: Option<Tensor>,
    left_pad_applied: bool,
}

impl StreamingConv1dState {
    pub(crate) fn new() -> Self {
        Self {
            state_prev: None,
            prev_scratch: None,
            in_buf: None,
            left_pad_applied: false,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.state_prev = None;
        self.left_pad_applied = false;
    }
}

/// Causal streaming 1D convolution matching `moshi::conv::StreamableConv1d` (supports `B = 1..8`).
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
            Some(b) => Some(b.reshape((1, out_c, 1))?.contiguous()?),
            None => None,
        };
        Ok(Self {
            weight: weight.contiguous()?,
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

    #[cfg(test)]
    fn apply_conv(&self, xs: &Tensor) -> Result<Tensor> {
        self.apply_conv_fused(xs, None, false)
    }

    fn apply_conv_fused(&self, xs: &Tensor, residual: Option<&Tensor>, apply_elu: bool) -> Result<Tensor> {
        let ys = xs.conv1d_with_algo(
            &self.weight,
            0,
            self.stride,
            self.dilation,
            1,
            Some(CudnnFwdAlgo::ImplicitGemm),
        )?;
        #[cfg(feature = "cuda")]
        if crate::stt::use_fused_cuda(ys.device())
            && (self.bias.is_some() || residual.is_some() || apply_elu)
        {
            return crate::stt::cuda::mimi_bias_act_f32(&ys, self.bias.as_ref(), residual, apply_elu);
        }
        let ys = match &self.bias {
            Some(b) => ys.broadcast_add(b)?,
            None => ys,
        };
        let ys = if apply_elu { ys.elu(1.0)? } else { ys };
        Ok(match residual {
            Some(r) => (ys + r)?,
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

    /// Streaming causal conv step with external per-session state (and optional fused post-ops).
    pub(crate) fn step_with_state_fused(
        &self,
        xs: &Tensor,
        state: &mut StreamingConv1dState,
        residual: Option<&Tensor>,
        apply_elu: bool,
    ) -> Result<Option<Tensor>> {
        let eff_k = (self.kernel_size - 1) * self.dilation + 1;
        if eff_k == 1 && self.stride == 1 {
            return Ok(Some(self.apply_conv_fused(xs, residual, apply_elu)?));
        }

        let (b, c, xs_len) = xs.dims3()?;
        let pad_target = eff_k - self.stride;

        // Fast steady-state / chunk-0 static-buffer path (zero `Tensor::cat` allocations!).
        #[cfg(feature = "cuda")]
        if b == 1 && crate::stt::use_fused_cuda(xs.device()) {
            let can_fast = if !state.left_pad_applied {
                state.state_prev.is_none()
            } else {
                state.state_prev.as_ref().is_some_and(|p| p.dim(D::Minus1).ok() == Some(pad_target))
            };
            if can_fast {
                let seq_len = pad_target + xs_len;
                let num_frames = (seq_len + self.stride).saturating_sub(eff_k) / self.stride;
                let offset = num_frames * self.stride;
                let rem = seq_len - offset;
                let in_len = if num_frames > 0 { (num_frames - 1) * self.stride + eff_k } else { 0 };
                if num_frames > 0 && rem == pad_target && in_len == seq_len {
                    let pad_mode_code = if state.left_pad_applied {
                        0u32
                    } else if self.pad_mode == PadMode::Replicate {
                        2u32
                    } else {
                        1u32
                    };
                    if pad_target > 0 {
                        let need_prev_scratch = state
                            .prev_scratch
                            .as_ref()
                            .is_none_or(|p| p.dims3().ok() != Some((1, c, pad_target)));
                        if need_prev_scratch {
                            state.prev_scratch = Some(Tensor::zeros((1, c, pad_target), DType::F32, xs.device())?);
                        }
                    }
                    let need_in = state.in_buf.as_ref().is_none_or(|ib| ib.dims3().ok() != Some((1, c, in_len)));
                    // Keep steady-state `in_buf` sized for normal chunks; allocate transient buffer for large flushes.
                    let transient_in;
                    let in_buf_ref: &Tensor = if !need_in {
                        state.in_buf.as_ref().unwrap()
                    } else if state.in_buf.is_none() {
                        state.in_buf = Some(Tensor::zeros((1, c, in_len), DType::F32, xs.device())?);
                        state.in_buf.as_ref().unwrap()
                    } else {
                        transient_in = Tensor::zeros((1, c, in_len), DType::F32, xs.device())?;
                        &transient_in
                    };

                    if pad_target > 0 {
                        let prev_out = state.prev_scratch.as_ref().unwrap();
                        crate::stt::cuda::conv_batch_cat_and_save_f32(
                            xs,
                            in_buf_ref,
                            &[state.state_prev.as_ref()],
                            &[prev_out],
                            &[pad_mode_code],
                            pad_target,
                            offset,
                            rem,
                        )?;
                        std::mem::swap(&mut state.state_prev, &mut state.prev_scratch);
                        state.left_pad_applied = true;
                        return Ok(Some(self.apply_conv_fused(in_buf_ref, residual, apply_elu)?));
                    } else {
                        state.left_pad_applied = true;
                        return Ok(Some(self.apply_conv_fused(xs, residual, apply_elu)?));
                    }
                }
            }
        }

        // Static-scratch steady-state path for CPU / Metal / ENGINE_OPS=candle (avoids `Tensor::cat` alloc).
        if b == 1
            && state.left_pad_applied
            && pad_target > 0
            && state.state_prev.as_ref().is_some_and(|p| p.dims3().ok() == Some((1, c, pad_target)))
        {
            let seq_len = pad_target + xs_len;
            let num_frames = (seq_len + self.stride).saturating_sub(eff_k) / self.stride;
            let offset = num_frames * self.stride;
            let rem = seq_len - offset;
            let in_len = if num_frames > 0 { (num_frames - 1) * self.stride + eff_k } else { 0 };
            if num_frames > 0 && rem == pad_target && in_len == seq_len {
                let reuse_in = state.in_buf.as_ref().is_some_and(|ib| ib.dims3().ok() == Some((1, c, in_len)));
                if !reuse_in && state.in_buf.is_none() {
                    state.in_buf = Some(Tensor::zeros((1, c, in_len), xs.dtype(), xs.device())?);
                }
                let need_ps = state.prev_scratch.as_ref().is_none_or(|p| p.dims3().ok() != Some((1, c, rem)));
                if need_ps {
                    state.prev_scratch = Some(Tensor::zeros((1, c, rem), xs.dtype(), xs.device())?);
                }
                if state.in_buf.as_ref().is_some_and(|ib| ib.dims3().ok() == Some((1, c, in_len))) {
                    let prev = state.state_prev.as_ref().unwrap();
                    let in_buf = state.in_buf.as_ref().unwrap();
                    let prev_out = state.prev_scratch.as_ref().unwrap();
                    in_buf.slice_set(&prev.contiguous()?, D::Minus1, 0)?;
                    in_buf.slice_set(&xs.contiguous()?, D::Minus1, pad_target)?;
                    prev_out.slice_set(&in_buf.narrow(D::Minus1, offset, rem)?.contiguous()?, D::Minus1, 0)?;
                    let out = self.apply_conv_fused(in_buf, residual, apply_elu)?;
                    std::mem::swap(&mut state.state_prev, &mut state.prev_scratch);
                    return Ok(Some(out));
                }
            }
        }

        // General reference path (handles chunk 0, short chunks with num_frames == 0, and variable-length flushes).
        let xs = if state.left_pad_applied {
            xs.clone()
        } else {
            let padded = self.pad_left(xs, pad_target)?;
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
        state.state_prev = if rem > 0 { Some(xs.narrow(D::Minus1, offset, rem)?.contiguous()?) } else { None };
        let in_len = (num_frames - 1) * self.stride + eff_k;
        let window = xs.narrow(D::Minus1, 0, in_len)?;
        Ok(Some(self.apply_conv_fused(&window, residual, apply_elu)?))
    }

    pub(crate) fn step_with_state(&self, xs: &Tensor, state: &mut StreamingConv1dState) -> Result<Option<Tensor>> {
        self.step_with_state_fused(xs, state, None, false)
    }

    /// Batched streaming conv step across `B` independent user states (`xs`: `[B, C, xs_len]`).
    pub(crate) fn step_batch_with_states_fused(
        &self,
        xs: &Tensor,
        states: &mut [&mut StreamingConv1dState],
        residual: Option<&Tensor>,
        apply_elu: bool,
    ) -> Result<Option<Tensor>> {
        let (b, c, xs_len) = xs.dims3()?;
        ensure!(b == states.len() && b > 0, "StreamingConv1d batch mismatch: {b} vs {}", states.len());
        if b == 1 {
            return self.step_with_state_fused(xs, states[0], residual, apply_elu);
        }
        let eff_k = (self.kernel_size - 1) * self.dilation + 1;
        if eff_k == 1 && self.stride == 1 {
            return Ok(Some(self.apply_conv_fused(xs, residual, apply_elu)?));
        }

        let pad_target = eff_k - self.stride;
        let seq_len = pad_target + xs_len;
        let num_frames = (seq_len + self.stride).saturating_sub(eff_k) / self.stride;
        let offset = num_frames * self.stride;
        let rem = seq_len - offset;
        let in_len = if num_frames > 0 { (num_frames - 1) * self.stride + eff_k } else { 0 };

        let all_uniform_prev = num_frames > 0
            && rem == pad_target
            && in_len == seq_len
            && states.iter().all(|st| {
                if !st.left_pad_applied {
                    st.state_prev.is_none()
                } else if pad_target == 0 {
                    true
                } else {
                    st.state_prev.as_ref().is_some_and(|p| p.dims3().ok() == Some((1, c, pad_target)))
                }
            });

        #[cfg(feature = "cuda")]
        if all_uniform_prev && b <= crate::stt::cuda::STT_MAX_B && crate::stt::use_fused_cuda(xs.device()) {
            if pad_target == 0 {
                for st in states.iter_mut() {
                    st.left_pad_applied = true;
                }
                return Ok(Some(self.apply_conv_fused(xs, residual, apply_elu)?));
            }
            for st in states.iter_mut() {
                let need_ps = st.prev_scratch.as_ref().is_none_or(|p| p.dims3().ok() != Some((1, c, pad_target)));
                if need_ps {
                    st.prev_scratch = Some(Tensor::zeros((1, c, pad_target), DType::F32, xs.device())?);
                }
            }
            let in_buf = Tensor::zeros((b, c, in_len), DType::F32, xs.device())?;
            let pad_modes: Vec<u32> = states
                .iter()
                .map(|st| {
                    if st.left_pad_applied {
                        0u32
                    } else if self.pad_mode == PadMode::Replicate {
                        2u32
                    } else {
                        1u32
                    }
                })
                .collect();
            let prev_ins: Vec<Option<&Tensor>> = states.iter().map(|st| st.state_prev.as_ref()).collect();
            let prev_outs: Vec<&Tensor> = states.iter().map(|st| st.prev_scratch.as_ref().unwrap()).collect();
            crate::stt::cuda::conv_batch_cat_and_save_f32(
                xs,
                &in_buf,
                &prev_ins,
                &prev_outs,
                &pad_modes,
                pad_target,
                offset,
                rem,
            )?;
            for st in states.iter_mut() {
                std::mem::swap(&mut st.state_prev, &mut st.prev_scratch);
                st.left_pad_applied = true;
            }
            return Ok(Some(self.apply_conv_fused(&in_buf, residual, apply_elu)?));
        }

        // Batched Candle fallback (CPU / Metal / ENGINE_OPS=candle): assemble per-lane windows and run 1 batched conv1d.
        if all_uniform_prev {
            let mut windows = Vec::with_capacity(b);
            for (lane, st) in states.iter_mut().enumerate() {
                let x_lane = xs.narrow(0, lane, 1)?;
                let full = if !st.left_pad_applied {
                    st.left_pad_applied = true;
                    self.pad_left(&x_lane, pad_target)?
                } else if let Some(prev) = st.state_prev.take() {
                    Tensor::cat(&[&prev, &x_lane], D::Minus1)?
                } else {
                    x_lane
                };
                st.state_prev = if rem > 0 { Some(full.narrow(D::Minus1, offset, rem)?.contiguous()?) } else { None };
                windows.push(full);
            }
            let batch_in = Tensor::cat(&windows, 0)?;
            return Ok(Some(self.apply_conv_fused(&batch_in, residual, apply_elu)?));
        }

        // Rare non-uniform fallback: step each lane independently and re-stack.
        let mut outs = Vec::with_capacity(b);
        for (lane, st) in states.iter_mut().enumerate() {
            let x_lane = xs.narrow(0, lane, 1)?;
            let r_lane = match residual {
                Some(r) => Some(r.narrow(0, lane, 1)?),
                None => None,
            };
            let Some(y) = self.step_with_state_fused(&x_lane, st, r_lane.as_ref(), apply_elu)? else {
                return Ok(None);
            };
            outs.push(y);
        }
        Ok(Some(Tensor::cat(&outs, 0)?))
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
        let h = self
            .conv1
            .step_with_state_fused(&h, &mut state.conv1, None, true)?
            .context("stride-1 resnet conv1 produced no frames")?;
        self.conv2
            .step_with_state_fused(&h, &mut state.conv2, Some(xs), false)?
            .context("stride-1 resnet conv2 produced no frames")
    }

    fn step_batch_with_states(&self, xs: &Tensor, states: &mut [&mut SeaNetResnetState]) -> Result<Tensor> {
        let h = xs.elu(1.0)?;
        let h = {
            let mut c1: Vec<&mut StreamingConv1dState> = states.iter_mut().map(|s| &mut s.conv1).collect();
            self.conv1
                .step_batch_with_states_fused(&h, &mut c1, None, true)?
                .context("stride-1 resnet conv1 produced no frames")?
        };
        let mut c2: Vec<&mut StreamingConv1dState> = states.iter_mut().map(|s| &mut s.conv2).collect();
        self.conv2
            .step_batch_with_states_fused(&h, &mut c2, Some(xs), false)?
            .context("stride-1 resnet conv2 produced no frames")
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
        let last = self.layers.len().saturating_sub(1);
        for (i, (layer, l_state)) in self.layers.iter().zip(&mut state.layers).enumerate() {
            xs = layer.residual.step_with_state(&xs, &mut l_state.residual)?;
            // On the final downsample, fuse bias + ELU(1.0) directly into final_conv's input!
            let Some(next) = layer.downsample.step_with_state_fused(
                &xs.elu(1.0)?,
                &mut l_state.downsample,
                None,
                i == last,
            )? else {
                return Ok(None);
            };
            xs = next;
        }
        self.final_conv.step_with_state(&xs, &mut state.final_conv)
    }

    fn step_batch_with_states(&self, pcm: &Tensor, states: &mut [&mut SeaNetEncoderState]) -> Result<Option<Tensor>> {
        let mut xs = {
            let mut init_s: Vec<&mut StreamingConv1dState> = states.iter_mut().map(|s| &mut s.init_conv).collect();
            let Some(y) = self.init_conv.step_batch_with_states_fused(pcm, &mut init_s, None, false)? else {
                return Ok(None);
            };
            y
        };
        let last = self.layers.len().saturating_sub(1);
        for (i, layer) in self.layers.iter().enumerate() {
            {
                let mut res_s: Vec<&mut SeaNetResnetState> =
                    states.iter_mut().map(|s| &mut s.layers[i].residual).collect();
                xs = layer.residual.step_batch_with_states(&xs, &mut res_s)?;
            }
            let xs_elu = xs.elu(1.0)?;
            let mut ds_s: Vec<&mut StreamingConv1dState> =
                states.iter_mut().map(|s| &mut s.layers[i].downsample).collect();
            let Some(next) = layer.downsample.step_batch_with_states_fused(&xs_elu, &mut ds_s, None, i == last)? else {
                return Ok(None);
            };
            xs = next;
        }
        let mut fin_s: Vec<&mut StreamingConv1dState> = states.iter_mut().map(|s| &mut s.final_conv).collect();
        self.final_conv.step_batch_with_states_fused(&xs, &mut fin_s, None, false)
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
            Ok(st.load(&format!("{p}.{suffix}"), device)?.to_dtype(DType::F32)?.contiguous()?)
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
    #[cfg(feature = "cuda")]
    inv_freq_1d: Tensor,
    #[cfg(feature = "cuda")]
    use_fused_cuda: bool,
    num_heads: usize,
    head_dim: usize,
    context: usize,
}

impl EncoderTransformer {
    fn load(st: &MmapedSafetensors, device: &Device) -> Result<Self> {
        let (num_layers, num_heads, head_dim, context) = (8, 8, 64, 250);
        let rope = InterleavedRope::new(head_dim, 10_000.0, 2048, device)?;
        #[cfg(feature = "cuda")]
        let inv_freq_1d = rope.inv_freq_1d()?;
        #[cfg(feature = "cuda")]
        let use_fused_cuda = crate::stt::use_fused_cuda(device);
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(EncoderTransformerLayer::load(st, i, num_heads, head_dim, device)?);
        }
        Ok(Self {
            layers,
            rope,
            #[cfg(feature = "cuda")]
            inv_freq_1d,
            #[cfg(feature = "cuda")]
            use_fused_cuda,
            num_heads,
            head_dim,
            context,
        })
    }

    fn new_kv(&self, device: &Device) -> Result<Vec<RotatingKvCache>> {
        (0..self.layers.len())
            .map(|_| RotatingKvCache::new(self.num_heads, self.context, self.head_dim, DType::F32, device))
            .collect()
    }

    /// Runs `xs` (`[B, 512, T]`) through the 8-layer causal encoder transformer for `B` users (`B = 1..8`).
    fn step_batch_with_states(&self, xs: &Tensor, kv_batches: &mut [&mut Vec<RotatingKvCache>]) -> Result<Tensor> {
        let (b, _c, _t) = xs.dims3()?;
        ensure!(b == kv_batches.len() && b > 0, "Mimi EncoderTransformer batch mismatch: {b} vs {}", kv_batches.len());

        #[cfg(feature = "cuda")]
        if self.use_fused_cuda && _t > 0 && _t < self.context && b <= crate::stt::cuda::STT_MAX_B {
            let (c, t) = (_c, _t);
            let mut xs_cur = xs.transpose(1, 2)?.contiguous()?.reshape((b * t, c))?;
            let mut h_normed = layernorm(&xs_cur, &self.layers[0].norm1_w, &self.layers[0].norm1_b, 1e-5)?;
            let scale = (self.head_dim as f32).powf(-0.5);
            let n_layers = self.layers.len();

            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let qkv = h_normed.matmul(&layer.in_proj.t()?)?;
                let start_pos: Vec<usize> = kv_batches.iter().map(|kv| kv[layer_idx].current_seq_len()).collect();
                let start_off: Vec<usize> = kv_batches.iter().map(|kv| kv[layer_idx].offset()).collect();
                let (q, attn) = {
                    let k_bufs: Vec<&Tensor> = kv_batches.iter().map(|kv| kv[layer_idx].buffers().0).collect();
                    let v_bufs: Vec<&Tensor> = kv_batches.iter().map(|kv| kv[layer_idx].buffers().1).collect();
                    let q = crate::stt::cuda::mimi_qkv_rope_ring_t2_f32(
                        &qkv,
                        &self.inv_freq_1d,
                        &k_bufs,
                        &v_bufs,
                        &start_pos,
                        &start_off,
                        t,
                        self.num_heads,
                        self.context,
                        self.head_dim,
                    )?;
                    let attn = crate::stt::cuda::mimi_attn_ring_t2_f32(
                        &q,
                        &k_bufs,
                        &v_bufs,
                        &start_pos,
                        &start_off,
                        t,
                        self.num_heads,
                        self.context,
                        self.head_dim,
                        scale,
                    )?;
                    (q, attn)
                };
                drop(q);
                for kv in kv_batches.iter_mut() {
                    kv[layer_idx].advance(t);
                }

                let attn_proj = attn.matmul(&layer.out_proj.t()?)?;
                let (xs_mid, h2) = crate::stt::cuda::mimi_ls_add_layernorm_f32(
                    &xs_cur,
                    &attn_proj,
                    &layer.layer_scale_1,
                    &layer.norm2_w,
                    &layer.norm2_b,
                    1e-5,
                )?;
                let mlp1 = h2.matmul(&layer.linear1.t()?)?;
                crate::stt::cuda::mimi_gelu_erf_inplace_f32(&mlp1)?;
                let mlp2 = mlp1.matmul(&layer.linear2.t()?)?;

                if layer_idx + 1 < n_layers {
                    let next = &self.layers[layer_idx + 1];
                    let (xs_next, h_next) = crate::stt::cuda::mimi_ls_add_layernorm_f32(
                        &xs_mid,
                        &mlp2,
                        &layer.layer_scale_2,
                        &next.norm1_w,
                        &next.norm1_b,
                        1e-5,
                    )?;
                    xs_cur = xs_next;
                    h_normed = h_next;
                } else {
                    xs_cur = crate::stt::cuda::mimi_gelu_ls_add_f32(&xs_mid, &mlp2, &layer.layer_scale_2, false)?;
                }
            }
            return Ok(xs_cur.reshape((b, t, c))?.transpose(1, 2)?.contiguous()?);
        }

        // Reference Candle path (CPU / Metal / ENGINE_OPS=candle / large offline t >= context).
        if b == 1 {
            return self.step_with_state_candle(xs, kv_batches[0]);
        }
        let mut outs = Vec::with_capacity(b);
        for (lane, kv) in kv_batches.iter_mut().enumerate() {
            let x_lane = xs.narrow(0, lane, 1)?;
            outs.push(self.step_with_state_candle(&x_lane, kv)?);
        }
        Ok(Tensor::cat(&outs, 0)?)
    }

    /// Reference Candle path for `[1, 512, T]` -> `[1, 512, T]`.
    fn step_with_state_candle(&self, xs: &Tensor, kv_caches: &mut [RotatingKvCache]) -> Result<Tensor> {
        let (b, c, t) = xs.dims3()?;
        ensure!(b == 1, "Mimi EncoderTransformer candle path expects batch=1, got {b}");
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
    fn load_raw(st: &MmapedSafetensors, prefix: &str, device: &Device) -> Result<(Tensor, Tensor)> {
        let usage = st.load(&format!("{prefix}.cluster_usage"), device)?.to_dtype(DType::F32)?;
        let emb_sum = st.load(&format!("{prefix}.embedding_sum"), device)?.to_dtype(DType::F32)?;
        let usage = usage.maximum(1e-5f32)?.unsqueeze(1)?;
        let embedding = emb_sum.broadcast_div(&usage)?;
        let c2 = (embedding.sqr()?.sum(D::Minus1)? * 0.5)?;
        Ok((embedding, c2))
    }

    /// Encodes `xs` (`[N, 256]`) -> `[N]` `u32` codebook indices on device.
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
    #[cfg(feature = "cuda")]
    all_embeddings: Tensor, // [n_q, 2048, 256] contiguous (zero-copy shared with first_cb/rest_cbs!)
    #[cfg(feature = "cuda")]
    all_c2: Tensor,         // [n_q, 2048] contiguous
    #[cfg(feature = "cuda")]
    use_fused_cuda: bool,
    n_q: usize,
}

impl SplitRvqEncoder {
    fn load(st: &MmapedSafetensors, n_q: usize, device: &Device) -> Result<Self> {
        ensure!(n_q >= 1, "n_q must be >= 1");
        let load_proj = |key: &str| -> Result<Tensor> {
            Ok(st.load(key, device)?.to_dtype(DType::F32)?.squeeze(2)?.contiguous()?)
        };
        let first_proj = load_proj("quantizer.rvq_first.input_proj.weight")?;
        let rest_proj = load_proj("quantizer.rvq_rest.input_proj.weight")?;

        let mut embs = Vec::with_capacity(n_q);
        let mut c2s = Vec::with_capacity(n_q);
        let (e0, c0) = EuclideanCodebook::load_raw(st, "quantizer.rvq_first.vq.layers.0._codebook", device)?;
        embs.push(e0);
        c2s.push(c0);
        for i in 0..(n_q - 1) {
            let (ei, ci) = EuclideanCodebook::load_raw(
                st,
                &format!("quantizer.rvq_rest.vq.layers.{i}._codebook"),
                device,
            )?;
            embs.push(ei);
            c2s.push(ci);
        }

        // Stack once into contiguous [n_q, cb_size, dim] & [n_q, cb_size], then slice zero-copy views
        // so both fused CUDA rvq32_encode_f32 and Candle fallback share the exact same VRAM!
        let all_embeddings = Tensor::stack(&embs, 0)?.contiguous()?;
        let all_c2 = Tensor::stack(&c2s, 0)?.contiguous()?;
        let first_cb = EuclideanCodebook {
            embedding: all_embeddings.get(0)?,
            c2: all_c2.narrow(0, 0, 1)?,
        };
        let mut rest_cbs = Vec::with_capacity(n_q - 1);
        for i in 0..(n_q - 1) {
            rest_cbs.push(EuclideanCodebook {
                embedding: all_embeddings.get(i + 1)?,
                c2: all_c2.narrow(0, i + 1, 1)?,
            });
        }

        #[cfg(feature = "cuda")]
        let use_fused_cuda = crate::stt::use_fused_cuda(device);

        Ok(Self {
            first_proj,
            first_cb,
            rest_proj,
            rest_cbs,
            #[cfg(feature = "cuda")]
            all_embeddings,
            #[cfg(feature = "cuda")]
            all_c2,
            #[cfg(feature = "cuda")]
            use_fused_cuda,
            n_q,
        })
    }

    /// Quantizes `[B, 512, T]` into on-device `[B, T, n_q]` `u32` codes (no CPU round-trip).
    fn encode_batch(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, c, t) = xs.dims3()?;
        let xs_t = xs.transpose(1, 2)?.contiguous()?.reshape((b * t, c))?; // [B*T, 512]
        let first_in = xs_t.matmul(&self.first_proj.t()?)?;

        #[cfg(feature = "cuda")]
        if self.use_fused_cuda {
            let rest_in = if self.n_q > 1 {
                Some(xs_t.matmul(&self.rest_proj.t()?)?)
            } else {
                None
            };
            let codes = crate::stt::cuda::rvq32_encode_f32(
                &first_in,
                rest_in.as_ref(),
                &self.all_embeddings,
                &self.all_c2,
            )?;
            return Ok(codes.reshape((b, t, self.n_q))?);
        }

        let mut all_codes = Vec::with_capacity(self.n_q);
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
        Ok(Tensor::stack(&all_codes, 1)?.reshape((b, t, self.n_q))?)
    }

    /// Quantizes `[1, 512, T]` into on-device `[T, n_q]` `u32` codes.
    fn encode(&self, xs: &Tensor) -> Result<Tensor> {
        Ok(self.encode_batch(xs)?.squeeze(0)?)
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
        let xs = self.encoder_transformer.step_batch_with_states(&xs, &mut [&mut state.transformer_kv])?;
        let Some(xs) = self.downsample.step_with_state(&xs, &mut state.downsample)? else { return Ok(None) };
        Ok(Some(self.quantizer.encode(&xs)?))
    }

    /// Encodes `B` synchronized `[1, 1, samples]` F32 PCM chunks into on-device `[B, steps, n_q]` `u32` codes.
    pub fn encode_step_batch(&self, pcms: &[&Tensor], states: &mut [&mut MimiState]) -> Result<Option<Tensor>> {
        ensure!(pcms.len() == states.len() && !pcms.is_empty(), "Mimi batch mismatch");
        if pcms.len() == 1 {
            return Ok(self.encode_step(pcms[0], states[0])?.map(|c| c.unsqueeze(0)).transpose()?);
        }
        let pcm_batch = Tensor::cat(pcms, 0)?; // [B, 1, samples]
        let xs = {
            let mut enc_s: Vec<&mut SeaNetEncoderState> = states.iter_mut().map(|s| &mut s.encoder).collect();
            let Some(y) = self.encoder.step_batch_with_states(&pcm_batch, &mut enc_s)? else {
                return Ok(None);
            };
            y
        };
        let xs = {
            let mut kv_s: Vec<&mut Vec<RotatingKvCache>> =
                states.iter_mut().map(|s| &mut s.transformer_kv).collect();
            self.encoder_transformer.step_batch_with_states(&xs, &mut kv_s)?
        };
        let xs = {
            let mut ds_s: Vec<&mut StreamingConv1dState> = states.iter_mut().map(|s| &mut s.downsample).collect();
            let Some(y) = self.downsample.step_batch_with_states_fused(&xs, &mut ds_s, None, false)? else {
                return Ok(None);
            };
            y
        };
        Ok(Some(self.quantizer.encode_batch(&xs)?))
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

    #[test]
    fn streaming_conv_batched_mixed_start_matches_serial() -> Result<()> {
        let dev = Device::Cpu;
        let (in_c, out_c, k, stride) = (4, 6, 8, 4);
        let w_data: Vec<f32> = (0..out_c * in_c * k).map(|i| ((i * 31 % 89) as f32 - 44.0) * 0.02).collect();
        let w = Tensor::from_vec(w_data, (out_c, in_c, k), &dev)?;
        let b = Some(Tensor::from_vec((0..out_c).map(|i| i as f32 * 0.05 - 0.1).collect(), out_c, &dev)?);
        let conv = StreamingConv1d::new(w, b, stride, 1, PadMode::Replicate)?;

        let mut s0_ser = StreamingConv1dState::new();
        let mut s1_ser = StreamingConv1dState::new();
        let mut s0_bat = StreamingConv1dState::new();
        let mut s1_bat = StreamingConv1dState::new();

        // Advance lane 0 by 1 chunk first so lane 0 is steady-state while lane 1 is chunk-0.
        let warm = Tensor::from_vec((0..in_c * 8).map(|i| i as f32 * 0.01).collect(), (1, in_c, 8), &dev)?;
        let _ = conv.step_with_state(&warm, &mut s0_ser)?;
        let _ = conv.step_with_state(&warm, &mut s0_bat)?;

        for step in 0..5 {
            let x0 = Tensor::from_vec(
                (0..in_c * 8).map(|i| ((i + step * 7) % 37) as f32 * 0.03 - 0.5).collect(),
                (1, in_c, 8),
                &dev,
            )?;
            let x1 = Tensor::from_vec(
                (0..in_c * 8).map(|i| ((i + step * 13) % 41) as f32 * 0.02 - 0.4).collect(),
                (1, in_c, 8),
                &dev,
            )?;
            let y0 = conv.step_with_state(&x0, &mut s0_ser)?.unwrap();
            let y1 = conv.step_with_state(&x1, &mut s1_ser)?.unwrap();
            let y_ser = Tensor::cat(&[&y0, &y1], 0)?;

            let x_bat = Tensor::cat(&[&x0, &x1], 0)?;
            let y_bat = conv
                .step_batch_with_states_fused(&x_bat, &mut [&mut s0_bat, &mut s1_bat], None, false)?
                .unwrap();
            let diff = (&y_ser - &y_bat)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
            assert!(diff < 1e-5, "step {step} batched conv parity diff {diff}");
        }
        Ok(())
    }
}
