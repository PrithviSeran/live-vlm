//! 16-layer Kyutai STT LM (`model.safetensors`) on `candle-core 0.11.1`.
//!
//! Optimizations vs `moshi 0.6.4`:
//! - Stacks `emb.{0..31}.weight` once at load time into `[n_q * audio_vocab, d_model]` so all 32
//!   audio embeddings are gathered and summed directly on-device from Mimi's `[32]` `u32` codes.
//! - Pre-allocated `[heads, context, head_dim]` ring-buffer KV caches (updated in-place via
//!   `slice_set` or fused CUDA `stt_qkv_rope_ring` with zero per-step reallocation).
//! - Computes only `extra_heads.2` (skipping unused heads 0, 1, 3) and packs `(text_tok, finished_prob)`
//!   into 1 single 8-byte D2H readback per step.
//! - Uses `crate::cuda::rmsnorm`, `crate::cuda::softmax_scale_inplace`, and `crate::stt::cuda`
//!   fused kernels on CUDA (with automatic Candle fallback for CPU/Metal or `ENGINE_OPS=candle`).

use crate::nn::softmax_last;
use crate::stt::{InterleavedRope, RotatingKvCache, SttConfig, rmsnorm};
use anyhow::{Result, ensure};
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Tensor};
use std::path::Path;

/// Index of Kyutai's 2.0 s pause-prediction head in `extra_heads`.
const FINISHED_HEAD: usize = 2;

struct LmLayerWeights {
    norm1_alpha: Tensor, // [d_model] F32
    norm2_alpha: Tensor, // [d_model] F32
    in_proj: Tensor,     // [3 * d_model, d_model]
    out_proj: Tensor,    // [d_model, d_model]
    gate_up: Tensor,     // [2 * hidden, d_model]
    down: Tensor,        // [d_model, hidden]
}

impl LmLayerWeights {
    fn load(
        st: &MmapedSafetensors,
        idx: usize,
        cfg: &SttConfig,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let p = format!("transformer.layers.{idx}");
        let load_w = |suffix: &str| -> Result<Tensor> {
            Ok(st.load(&format!("{p}.{suffix}"), device)?.to_dtype(dtype)?)
        };
        let norm1_alpha = st
            .load(&format!("{p}.norm1.alpha"), device)?
            .reshape(cfg.dim)?
            .to_dtype(DType::F32)?;
        let norm2_alpha = st
            .load(&format!("{p}.norm2.alpha"), device)?
            .reshape(cfg.dim)?
            .to_dtype(DType::F32)?;
        Ok(Self {
            norm1_alpha,
            norm2_alpha,
            in_proj: load_w("self_attn.in_proj_weight")?,
            out_proj: load_w("self_attn.out_proj.weight")?,
            gate_up: load_w("gating.linear_in.weight")?,
            down: load_w("gating.linear_out.weight")?,
        })
    }
}

/// Per-user mutable KV caches for the 16-layer Kyutai STT LM (~96 MiB BF16 per slot).
pub struct SttLmState {
    kv_caches: Vec<RotatingKvCache>,
}

impl SttLmState {
    pub fn reset(&mut self) {
        for kv in &mut self.kv_caches {
            kv.reset();
        }
    }
}

/// Immutable shared Kyutai STT LM weights (loaded once and shared across `N` concurrent user slots).
pub struct SttLmWeights {
    text_emb: Tensor,         // [text_vocab + 1, d_model]
    audio_emb: Tensor,        // [n_q * (card + 1), d_model]
    codebook_offsets: Tensor, // [n_q] u32
    layers: Vec<LmLayerWeights>,
    out_norm_alpha: Tensor,   // [d_model] F32
    text_linear: Tensor,      // [text_vocab, d_model]
    extra_head_2: Tensor,     // [extra_heads_dim, d_model]
    rope: InterleavedRope,
    #[cfg(feature = "cuda")]
    inv_freq_1d: Tensor,
    #[cfg(feature = "cuda")]
    use_fused_cuda: bool,
    device: Device,
    dtype: DType,
    d_model: usize,
    num_heads: usize,
    head_dim: usize,
    context: usize,
    hidden: usize,
    n_q: usize,
    audio_vocab: usize,
}

impl SttLmWeights {
    pub fn load(model_path: &Path, cfg: &SttConfig, device: &Device) -> Result<Self> {
        ensure!(cfg.num_layers > 0 && cfg.n_q > 0 && cfg.context > 0, "invalid STT config dimensions");
        ensure!(cfg.dim.is_multiple_of(cfg.num_heads), "dim {} not divisible by num_heads {}", cfg.dim, cfg.num_heads);
        let head_dim = cfg.dim / cfg.num_heads;
        let dtype = device.bf16_default_to_f32();

        // Safety: checkpoint is mapped read-only for loading and never mutated.
        let st = unsafe { MmapedSafetensors::new(model_path)? };

        let text_emb = st.load("text_emb.weight", device)?.to_dtype(dtype)?.contiguous()?;
        let audio_vocab = cfg.card + 1;
        let mut audio_tables = Vec::with_capacity(cfg.n_q);
        for q in 0..cfg.n_q {
            audio_tables.push(st.load(&format!("emb.{q}.weight"), device)?.to_dtype(dtype)?);
        }
        let audio_emb = Tensor::cat(&audio_tables, 0)?.contiguous()?;
        let offsets: Vec<u32> = (0..cfg.n_q).map(|q| (q * audio_vocab) as u32).collect();
        let codebook_offsets = Tensor::from_vec(offsets, cfg.n_q, device)?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for idx in 0..cfg.num_layers {
            layers.push(LmLayerWeights::load(&st, idx, cfg, dtype, device)?);
        }

        let out_norm_alpha = st.load("out_norm.alpha", device)?.reshape(cfg.dim)?.to_dtype(DType::F32)?;
        let text_linear = st.load("text_linear.weight", device)?.to_dtype(dtype)?;
        ensure!(
            text_linear.dims2()? == (cfg.text_card, cfg.dim),
            "text_linear.weight shape mismatch: expected ({}, {})",
            cfg.text_card,
            cfg.dim
        );
        let extra_head_2 = st
            .load(&format!("extra_heads.{FINISHED_HEAD}.weight"), device)?
            .to_dtype(dtype)?;
        let hidden = layers[0].down.dim(1)?;

        let rope = InterleavedRope::new(head_dim, cfg.max_period as f32, 2048, device)?;
        #[cfg(feature = "cuda")]
        let inv_freq_1d = rope.inv_freq_1d()?;
        #[cfg(feature = "cuda")]
        let use_fused_cuda = crate::stt::use_fused_cuda(device);

        Ok(Self {
            text_emb,
            audio_emb,
            codebook_offsets,
            layers,
            out_norm_alpha,
            text_linear,
            extra_head_2,
            rope,
            #[cfg(feature = "cuda")]
            inv_freq_1d,
            #[cfg(feature = "cuda")]
            use_fused_cuda,
            device: device.clone(),
            dtype,
            d_model: cfg.dim,
            num_heads: cfg.num_heads,
            head_dim,
            context: cfg.context,
            hidden,
            n_q: cfg.n_q,
            audio_vocab,
        })
    }

    pub fn new_state(&self) -> Result<SttLmState> {
        let kv_caches = (0..self.layers.len())
            .map(|_| RotatingKvCache::new(self.num_heads, self.context, self.head_dim, self.dtype, &self.device))
            .collect::<Result<Vec<_>>>()?;
        Ok(SttLmState { kv_caches })
    }

    fn embed_input(&self, text_tok: u32, audio_codes: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if self.use_fused_cuda {
            return crate::stt::cuda::embed_sum(
                &self.text_emb,
                &self.audio_emb,
                audio_codes,
                text_tok,
                self.n_q,
                self.audio_vocab,
                self.d_model,
            );
        }
        let _ = (self.n_q, self.audio_vocab);
        let flat_idx = (audio_codes + &self.codebook_offsets)?;
        let audio_embs = self.audio_emb.index_select(&flat_idx, 0)?;
        let text_vec = self.text_emb.get(text_tok as usize)?;
        let dtype = text_vec.dtype();
        let sum = if dtype == DType::F32 {
            (text_vec + audio_embs.sum(0)?)?
        } else {
            (text_vec.to_dtype(DType::F32)? + audio_embs.to_dtype(DType::F32)?.sum(0)?)?.to_dtype(dtype)?
        };
        Ok(sum.reshape((1, self.d_model))?)
    }

    fn forward_hidden(&self, text_tok: u32, audio_codes: &Tensor, state: &mut SttLmState) -> Result<Tensor> {
        let mut x = self.embed_input(text_tok, audio_codes)?;
        let pos = state.kv_caches[0].current_seq_len();
        let scale = (self.head_dim as f64).powf(-0.5);

        for (layer, kv_cache) in self.layers.iter().zip(&mut state.kv_caches) {
            let h = rmsnorm(&x, &layer.norm1_alpha, 1e-8)?;
            let qkv = h.matmul(&layer.in_proj.t()?)?; // [1, 3 * d_model]

            let (q, k_active, v_active) = {
                #[cfg(feature = "cuda")]
                if self.use_fused_cuda {
                    let slot = kv_cache.offset();
                    let (k_buf, v_buf) = kv_cache.buffers();
                    let q = crate::stt::cuda::qkv_rope_ring(
                        &qkv,
                        &self.inv_freq_1d,
                        k_buf,
                        v_buf,
                        pos as u32,
                        slot,
                        self.num_heads,
                        kv_cache.context(),
                        self.head_dim,
                    )?;
                    let (ka, va) = kv_cache.advance_one()?;
                    (q, ka, va)
                } else {
                    attention_prep_candle(&self.rope, &qkv, kv_cache, pos, self.d_model, self.num_heads, self.head_dim)?
                }
                #[cfg(not(feature = "cuda"))]
                {
                    attention_prep_candle(&self.rope, &qkv, kv_cache, pos, self.d_model, self.num_heads, self.head_dim)?
                }
            };

            let scores = q.matmul(&k_active.transpose(1, 2)?)?; // [heads, 1, active_len]
            let ws = {
                #[cfg(feature = "cuda")]
                if self.use_fused_cuda {
                    crate::cuda::softmax_scale_inplace(&scores, scale)?;
                    scores
                } else {
                    softmax_last(&(scores * scale)?)?
                }
                #[cfg(not(feature = "cuda"))]
                {
                    softmax_last(&(scores * scale)?)?
                }
            };
            let attn = ws.matmul(&v_active)?.reshape((1, self.d_model))?.matmul(&layer.out_proj.t()?)?;
            x = (x + attn)?;

            let h2 = rmsnorm(&x, &layer.norm2_alpha, 1e-8)?;
            let gu = h2.matmul(&layer.gate_up.t()?)?; // [1, 2 * hidden]
            let gated = {
                #[cfg(feature = "cuda")]
                if self.use_fused_cuda {
                    crate::stt::cuda::silu_mul(&gu, self.hidden)?
                } else {
                    (gu.narrow(1, 0, self.hidden)?.silu()? * gu.narrow(1, self.hidden, self.hidden)?)?
                }
                #[cfg(not(feature = "cuda"))]
                {
                    (gu.narrow(1, 0, self.hidden)?.silu()? * gu.narrow(1, self.hidden, self.hidden)?)?
                }
            };
            let mlp = gated.matmul(&layer.down.t()?)?;
            x = (x + mlp)?;
        }

        rmsnorm(&x, &self.out_norm_alpha, 1e-8)
    }

    /// Runs 1 LM step for a given user's `state` and returns `(next_text_token, finished_prob)`.
    pub fn step_with_state(&self, text_tok: u32, audio_codes: &Tensor, state: &mut SttLmState) -> Result<(u32, f32)> {
        let y = self.forward_hidden(text_tok, audio_codes, state)?;
        let logits = y.matmul(&self.text_linear.t()?)?.squeeze(0)?; // [text_vocab]
        let extra2 = y.matmul(&self.extra_head_2.t()?)?.squeeze(0)?; // [extra_heads_dim]

        #[cfg(feature = "cuda")]
        if self.use_fused_cuda {
            return crate::stt::cuda::pack_step_output(&logits, &extra2);
        }

        let tok_f32 = logits.argmax(0)?.to_dtype(DType::F32)?.reshape(1)?;
        let extra2_f32 = extra2.to_dtype(DType::F32)?;
        let finished = softmax_last(&extra2_f32)?.narrow(0, 0, 1)?;
        let pair = Tensor::cat(&[tok_f32, finished], 0)?.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
        Ok((pair[0] as u32, pair[1]))
    }

    /// Runs 1 LM step and also returns the full F32 text logits vector (for parity verification).
    pub fn step_with_logits(&self, text_tok: u32, audio_codes: &Tensor, state: &mut SttLmState) -> Result<(u32, Vec<f32>, f32)> {
        let y = self.forward_hidden(text_tok, audio_codes, state)?;
        let logits = y.matmul(&self.text_linear.t()?)?.squeeze(0)?;
        let extra2 = y.matmul(&self.extra_head_2.t()?)?.squeeze(0)?.to_dtype(DType::F32)?;
        let tok = logits.argmax(0)?.to_scalar::<u32>()?;
        let logits_vec = logits.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
        let finished = softmax_last(&extra2)?.get(0)?.to_scalar::<f32>()?;
        Ok((tok, logits_vec, finished))
    }
}

pub struct SttLm {
    weights: std::sync::Arc<SttLmWeights>,
    state: SttLmState,
}

impl SttLm {
    pub fn load(model_path: &Path, cfg: &SttConfig, device: &Device) -> Result<Self> {
        let weights = std::sync::Arc::new(SttLmWeights::load(model_path, cfg, device)?);
        let state = weights.new_state()?;
        Ok(Self { weights, state })
    }

    pub fn reset_state(&mut self) {
        self.state.reset();
    }

    pub fn step(&mut self, text_tok: u32, audio_codes: &Tensor) -> Result<(u32, f32)> {
        self.weights.step_with_state(text_tok, audio_codes, &mut self.state)
    }

    pub fn step_with_logits(&mut self, text_tok: u32, audio_codes: &Tensor) -> Result<(u32, Vec<f32>, f32)> {
        self.weights.step_with_logits(text_tok, audio_codes, &mut self.state)
    }
}

fn attention_prep_candle(
    rope: &InterleavedRope,
    qkv: &Tensor,
    kv_cache: &mut RotatingKvCache,
    pos: usize,
    d_model: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    let q = qkv.narrow(1, 0, d_model)?.reshape((num_heads, 1, head_dim))?;
    let k = qkv.narrow(1, d_model, d_model)?.reshape((num_heads, 1, head_dim))?;
    let v = qkv.narrow(1, 2 * d_model, d_model)?.reshape((num_heads, 1, head_dim))?;
    let q = rope.apply(&q, pos)?;
    let k = rope.apply(&k, pos)?;
    let (ka, va) = kv_cache.append(&k, &v)?;
    Ok((q, ka, va))
}
