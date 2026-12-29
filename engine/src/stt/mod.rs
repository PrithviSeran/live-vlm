//! Native Kyutai Streaming STT (`kyutai/stt-1b-en_fr-candle`) on `candle-core 0.11.1`.
//!
//! Replaces `moshi 0.6.4` + `candle-old 0.9.1` + `candle-nn 0.9.1` with:
//! - Encoder-only Mimi (`mimi.rs`): skips all 109 unused decoder tensors (~160 MB) and outputs
//!   on-device `[steps, 32]` `u32` RVQ codes with zero D2H/H2D round-trip.
//! - 16-layer Kyutai STT LM (`lm.rs`): stacked `[32 * 2049, 2048]` audio embeddings, pre-allocated
//!   rotating KV cache `[16, 750, 128]`, single `extra_heads.2` projection, fused CUDA helpers
//!   (`cuda.rs` + `engine/cuda/stt.cu`), and 1 single 8-byte D2H readback per step.

#[cfg(feature = "cuda")]
pub mod cuda;
pub mod lm;
pub mod mimi;

use anyhow::{Context, Result, ensure};
use candle_core::{D, DType, Device, Tensor};
use serde::Deserialize;
use std::path::Path;

/// Subset of `config.json` from `kyutai/stt-1b-en_fr-candle`.
#[derive(Debug, Clone, Deserialize)]
pub struct SttConfig {
    pub mimi_name: String,
    pub tokenizer_name: String,
    pub card: usize,
    pub text_card: usize,
    pub dim: usize,
    pub n_q: usize,
    pub context: usize,
    pub max_period: f64,
    pub num_heads: usize,
    pub num_layers: usize,
    pub causal: bool,
    pub extra_heads_num_heads: usize,
    pub extra_heads_dim: usize,
    pub stt_config: SttDelayConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SttDelayConfig {
    pub audio_delay_seconds: f64,
}

/// Output from processing one or more 80 ms audio chunks through Mimi + STT LM.
#[derive(Debug, Clone)]
pub struct StepOutput {
    /// Completed word token sequences emitted during this step (delimited by token 0 / 3).
    pub words: Vec<Vec<u32>>,
    /// VAD "speaker finished" probability (`softmax(extra_heads[2])[0]`) from the final frame.
    pub finished_prob: f32,
}

/// Detailed per-frame trace for numerical parity verification against reference checkpoints.
#[derive(Debug, Clone)]
pub struct DebugStep {
    pub audio_codes: Vec<u32>,
    pub text_token: u32,
    pub text_logits: Vec<f32>,
    pub finished_prob: f32,
}

/// Shared immutable Kyutai STT weights (`MimiWeights` + `SttLmWeights`, ~2.0 GB VRAM loaded once
/// and shared across `N` independent per-user [`AsrSessionState`] instances on one dedicated CUDA stream).
pub struct SttWeights {
    pub mimi: std::sync::Arc<mimi::MimiWeights>,
    pub lm: std::sync::Arc<lm::SttLmWeights>,
    pub cfg: SttConfig,
    pub device: Device,
    asr_delay_in_tokens: usize,
    audio_pad_token: u32,
    text_start_token: u32,
    n_q: usize,
}

/// Per-user mutable streaming Kyutai ASR state (~102 MiB VRAM per slot: Mimi conv/KV + 16-layer LM KV).
pub struct AsrSessionState {
    mimi_state: mimi::MimiState,
    lm_state: lm::SttLmState,
    prev_audio_codes: Tensor,
    step_idx: usize,
    text_token: u32,
    word_tokens: Vec<u32>,
}

impl SttWeights {
    /// Loads shared Mimi (encoder-only) and 16-layer STT LM weights once from `folder`.
    pub fn load(folder: &Path, device: &Device) -> Result<std::sync::Arc<Self>> {
        let cfg_path = folder.join("config.json");
        let cfg: SttConfig = serde_json::from_str(
            &std::fs::read_to_string(&cfg_path).with_context(|| format!("reading {}", cfg_path.display()))?,
        )?;
        ensure!(cfg.causal, "only causal STT models are supported");
        ensure!(cfg.extra_heads_num_heads > 2, "expected at least 3 extra heads for VAD finished head");

        let lm_path = folder.join("model.safetensors");
        ensure!(lm_path.exists(), "{} is missing", lm_path.display());
        let mimi_path = folder.join(&cfg.mimi_name);
        ensure!(mimi_path.exists(), "{} is missing", mimi_path.display());

        let lm = std::sync::Arc::new(lm::SttLmWeights::load(&lm_path, &cfg, device)?);
        let mimi = std::sync::Arc::new(mimi::MimiWeights::load(&mimi_path, cfg.n_q, device)?);
        let audio_pad_token = cfg.card as u32;
        let text_start_token = cfg.text_card as u32;
        let asr_delay_in_tokens = (cfg.stt_config.audio_delay_seconds * 12.5) as usize;

        Ok(std::sync::Arc::new(Self {
            mimi,
            lm,
            device: device.clone(),
            asr_delay_in_tokens,
            audio_pad_token,
            text_start_token,
            n_q: cfg.n_q,
            cfg,
        }))
    }

    /// Allocates a fresh isolated per-slot [`AsrSessionState`] sharing these weights.
    pub fn new_session(&self) -> Result<AsrSessionState> {
        Ok(AsrSessionState {
            mimi_state: self.mimi.new_state()?,
            lm_state: self.lm.new_state()?,
            prev_audio_codes: Tensor::full(self.audio_pad_token, (self.n_q,), &self.device)?,
            step_idx: 0,
            text_token: 0,
            word_tokens: Vec::new(),
        })
    }

    /// Resets a slot's Mimi streaming buffers, LM KV caches, and word state cleanly.
    pub fn reset_session(&self, state: &mut AsrSessionState) -> Result<()> {
        state.mimi_state.reset();
        state.lm_state.reset();
        state.prev_audio_codes = Tensor::full(self.audio_pad_token, (self.n_q,), &self.device)?;
        state.step_idx = 0;
        state.text_token = 0;
        state.word_tokens.clear();
        Ok(())
    }

    /// Runs `pcm` (`[1, 1, n_chunks * 1920]` F32) for one isolated user `state`.
    pub fn step_pcm(&self, state: &mut AsrSessionState, pcm: &Tensor) -> Result<StepOutput> {
        let Some(codes) = self.mimi.encode_step(pcm, &mut state.mimi_state)? else {
            return Ok(StepOutput { words: Vec::new(), finished_prob: 1.0 });
        };
        let steps = codes.dim(0)?;
        let mut words = Vec::new();
        let mut finished_prob = 1.0f32;
        for s in 0..steps {
            let step_codes = codes.get(s)?;
            let in_text = if state.step_idx == 0 { self.text_start_token } else { state.text_token };
            let (next_tok, prob) = self.lm.step_with_state(in_text, &state.prev_audio_codes, &mut state.lm_state)?;
            state.prev_audio_codes = step_codes;
            finished_prob = prob;
            self.advance_word_state(state, next_tok, &mut words);
        }
        Ok(StepOutput { words, finished_prob })
    }

    pub fn step_pcm_debug(&self, state: &mut AsrSessionState, pcm: &Tensor) -> Result<Vec<DebugStep>> {
        let Some(codes) = self.mimi.encode_step(pcm, &mut state.mimi_state)? else {
            return Ok(Vec::new());
        };
        let steps = codes.dim(0)?;
        let mut out = Vec::with_capacity(steps);
        let mut dummy_words = Vec::new();
        for s in 0..steps {
            let step_codes = codes.get(s)?;
            let in_text = if state.step_idx == 0 { self.text_start_token } else { state.text_token };
            let (next_tok, logits, finished_prob) =
                self.lm.step_with_logits(in_text, &state.prev_audio_codes, &mut state.lm_state)?;
            let codes_vec = step_codes.to_device(&Device::Cpu)?.to_vec1::<u32>()?;
            state.prev_audio_codes = step_codes;
            self.advance_word_state(state, next_tok, &mut dummy_words);
            out.push(DebugStep {
                audio_codes: codes_vec,
                text_token: next_tok,
                text_logits: logits,
                finished_prob,
            });
        }
        Ok(out)
    }

    fn advance_word_state(&self, state: &mut AsrSessionState, text_token: u32, words: &mut Vec<Vec<u32>>) {
        state.text_token = text_token;
        state.step_idx += 1;
        if state.step_idx >= self.asr_delay_in_tokens {
            if text_token == 3 || text_token == 0 {
                if !state.word_tokens.is_empty() {
                    words.push(std::mem::take(&mut state.word_tokens));
                }
            } else {
                state.word_tokens.push(text_token);
            }
        }
    }
}

/// End-to-end streaming Kyutai ASR state (single-user wrapper over shared [`SttWeights`] + [`AsrSessionState`]).
pub struct AsrState {
    weights: std::sync::Arc<SttWeights>,
    state: AsrSessionState,
}

impl AsrState {
    /// Loads Mimi (encoder-only) and the 16-layer STT LM from a `kyutai/stt-1b-en_fr-candle` folder.
    pub fn load(folder: &Path, device: &Device) -> Result<(Self, SttConfig)> {
        let weights = SttWeights::load(folder, device)?;
        let cfg = weights.cfg.clone();
        let state = weights.new_session()?;
        Ok((Self { weights, state }, cfg))
    }

    /// Creates a new isolated `AsrState` sharing already-loaded `weights` (~102 MiB VRAM).
    pub fn from_shared(weights: std::sync::Arc<SttWeights>) -> Result<Self> {
        let state = weights.new_session()?;
        Ok(Self { weights, state })
    }

    pub fn shared_weights(&self) -> std::sync::Arc<SttWeights> {
        self.weights.clone()
    }

    /// Resets Mimi streaming buffers, LM KV caches, and ASR word assembly state.
    pub fn reset(&mut self) -> Result<()> {
        self.weights.reset_session(&mut self.state)
    }

    /// Runs `pcm` (`[1, 1, n_chunks * 1920]` F32) through encoder-only Mimi and the 16-layer LM.
    pub fn step_pcm(&mut self, pcm: &Tensor) -> Result<StepOutput> {
        self.weights.step_pcm(&mut self.state, pcm)
    }

    /// Runs `pcm` and returns full per-frame RVQ codes + text logits + finished prob for parity checks.
    pub fn step_pcm_debug(&mut self, pcm: &Tensor) -> Result<Vec<DebugStep>> {
        self.weights.step_pcm_debug(&mut self.state, pcm)
    }
}

// ---------------------------------------------------------------- Shared Primitives

/// Whether fused CUDA STT kernels may run on `device` (disabled when `ENGINE_OPS=candle`).
#[cfg(feature = "cuda")]
pub(crate) fn use_fused_cuda(device: &Device) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    device.is_cuda() && *ENABLED.get_or_init(|| std::env::var("ENGINE_OPS").as_deref() != Ok("candle"))
}

/// RMSNorm over the last dimension (`eps` typically `1e-8`). Uses fused CUDA kernel when on CUDA.
pub(crate) fn rmsnorm(x: &Tensor, alpha_f32: &Tensor, eps: f64) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if use_fused_cuda(x.device()) && matches!(x.dtype(), DType::F32 | DType::BF16) {
        return crate::cuda::rmsnorm(x, alpha_f32, 1, eps);
    }
    crate::nn::rmsnorm_candle(x, alpha_f32, 1, eps)
}

/// LayerNorm over the last dimension (`eps = 1e-5`). Uses fused CUDA kernel when on CUDA.
pub(crate) fn layernorm(x: &Tensor, weight_f32: &Tensor, bias_f32: &Tensor, eps: f64) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if use_fused_cuda(x.device()) && matches!(x.dtype(), DType::F32 | DType::BF16) {
        return crate::cuda::layernorm(x, weight_f32, bias_f32, eps);
    }
    crate::nn::layernorm_candle(x, weight_f32, bias_f32, eps)
}

/// Precomputed/dynamic interleaved RoPE (`rope_i`: pairs `(2i, 2i+1)`).
pub(crate) struct InterleavedRope {
    inv_freq: Tensor,
    cos_table: Tensor,
    sin_table: Tensor,
    table_len: usize,
    half_dim: usize,
}

impl InterleavedRope {
    pub(crate) fn new(head_dim: usize, theta: f32, precompute_len: usize, device: &Device) -> Result<Self> {
        ensure!(head_dim.is_multiple_of(2), "RoPE head_dim must be even, got {head_dim}");
        let half_dim = head_dim / 2;
        let inv_freq_vec: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1.0f32 / theta.powf(i as f32 / head_dim as f32))
            .collect();
        let inv_freq = Tensor::from_vec(inv_freq_vec.clone(), (1, half_dim), device)?;
        let (cos_table, sin_table) = Self::build_tables(&inv_freq_vec, precompute_len, device)?;
        Ok(Self { inv_freq, cos_table, sin_table, table_len: precompute_len, half_dim })
    }

    fn build_tables(inv_freq: &[f32], len: usize, device: &Device) -> Result<(Tensor, Tensor)> {
        let half = inv_freq.len();
        let mut cos = Vec::with_capacity(len * half);
        let mut sin = Vec::with_capacity(len * half);
        for pos in 0..len {
            let p = pos as f32;
            for &f in inv_freq {
                let (s, c) = (p * f).sin_cos();
                cos.push(c);
                sin.push(s);
            }
        }
        Ok((
            Tensor::from_vec(cos, (len, half), device)?,
            Tensor::from_vec(sin, (len, half), device)?,
        ))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn inv_freq_1d(&self) -> Result<Tensor> {
        Ok(self.inv_freq.reshape(self.half_dim)?)
    }

    /// Returns `(cos, sin)` of shape `[t, head_dim / 2]` in F32 for positions `start_pos .. start_pos + t`.
    pub(crate) fn cos_sin(&self, start_pos: usize, t: usize) -> Result<(Tensor, Tensor)> {
        if start_pos + t <= self.table_len {
            Ok((self.cos_table.narrow(0, start_pos, t)?, self.sin_table.narrow(0, start_pos, t)?))
        } else {
            let pos = Tensor::arange(start_pos as u32, (start_pos + t) as u32, self.inv_freq.device())?
                .to_dtype(DType::F32)?
                .reshape((t, 1))?;
            let freqs = pos.matmul(&self.inv_freq)?;
            Ok((freqs.cos()?, freqs.sin()?))
        }
    }

    /// Applies interleaved RoPE to `x` of shape `[heads, t, head_dim]` in FP32, casting back to `x.dtype()`.
    pub(crate) fn apply(&self, x: &Tensor, start_pos: usize) -> Result<Tensor> {
        let (heads, t, head_dim) = x.dims3()?;
        let (cos, sin) = self.cos_sin(start_pos, t)?;
        apply_rope_i(x, &cos, &sin, heads, t, head_dim, self.half_dim)
    }
}

/// Applies interleaved rotary embedding (`y0 = x0*cos - x1*sin`, `y1 = x0*sin + x1*cos`) in FP32.
/// `x` has shape `[heads, t, head_dim]`, `cos`/`sin` have shape `[t, head_dim / 2]` (F32).
pub(crate) fn apply_rope_i(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    heads: usize,
    t: usize,
    head_dim: usize,
    half_dim: usize,
) -> Result<Tensor> {
    let dtype = x.dtype();
    let x_f32 = if dtype == DType::F32 { x.clone() } else { x.to_dtype(DType::F32)? };
    let pairs = x_f32.reshape((heads, t, half_dim, 2))?;
    let x0 = pairs.narrow(D::Minus1, 0, 1)?;
    let x1 = pairs.narrow(D::Minus1, 1, 1)?;
    let cos = cos.reshape((1, t, half_dim, 1))?;
    let sin = sin.reshape((1, t, half_dim, 1))?;
    let y0 = (x0.broadcast_mul(&cos)? - x1.broadcast_mul(&sin)?)?;
    let y1 = (x0.broadcast_mul(&sin)? + x1.broadcast_mul(&cos)?)?;
    let out = Tensor::cat(&[y0, y1], D::Minus1)?.reshape((heads, t, head_dim))?;
    Ok(if dtype == DType::F32 { out } else { out.to_dtype(dtype)? })
}

/// Pre-allocated rotating KV cache of shape `[heads, context, head_dim]` (batch = 1).
///
/// Updates in-place via `slice_set` with zero per-step reallocation or concatenation, and matches
/// `candle_nn::kv_cache::RotatingKvCache` semantics including wrap-around and multi-token appends.
pub struct RotatingKvCache {
    k: Tensor,
    v: Tensor,
    context: usize,
    offset: usize,
    seq_len: usize,
}

impl RotatingKvCache {
    pub fn new(heads: usize, context: usize, head_dim: usize, dtype: DType, device: &Device) -> Result<Self> {
        ensure!(context > 0, "RotatingKvCache context must be > 0");
        let k = Tensor::zeros((heads, context, head_dim), dtype, device)?;
        let v = Tensor::zeros((heads, context, head_dim), dtype, device)?;
        Ok(Self { k, v, context, offset: 0, seq_len: 0 })
    }

    pub fn current_seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub fn reset(&mut self) {
        self.offset = 0;
        self.seq_len = 0;
    }

    /// Raw underlying `[heads, context, head_dim]` K/V ring buffers (for fused CUDA update).
    #[cfg(feature = "cuda")]
    pub(crate) fn buffers(&self) -> (&Tensor, &Tensor) {
        (&self.k, &self.v)
    }

    /// Advances write pointer by 1 after an in-place fused CUDA write into slot `self.offset` and
    /// returns the active `[heads, active_len, head_dim]` K/V views.
    #[cfg(feature = "cuda")]
    pub(crate) fn advance_one(&mut self) -> Result<(Tensor, Tensor)> {
        self.offset = (self.offset + 1) % self.context;
        self.seq_len += 1;
        self.active_views()
    }

    fn active_views(&self) -> Result<(Tensor, Tensor)> {
        if self.seq_len >= self.context {
            Ok((self.k.clone(), self.v.clone()))
        } else {
            Ok((self.k.narrow(1, 0, self.seq_len)?, self.v.narrow(1, 0, self.seq_len)?))
        }
    }

    /// Absolute stream positions of all cache slots *after* appending `t` new tokens.
    pub fn positions(&self, t: usize) -> Vec<usize> {
        if t < self.context {
            let upd_offset = (self.offset + t) % self.context;
            let cache_out_len = (self.seq_len + t).min(self.context);
            (0..cache_out_len)
                .map(|i| {
                    let pos_cache = self.seq_len + t + i - upd_offset;
                    if i < upd_offset { pos_cache } else { pos_cache - self.context }
                })
                .collect()
        } else {
            (self.seq_len..(self.seq_len + t)).collect()
        }
    }

    /// Appends `k` and `v` of shape `[heads, t, head_dim]` and returns `(k_active, v_active)`.
    pub fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        let t = k.dim(1)?;
        self.seq_len += t;
        if t >= self.context {
            let kc = k.narrow(1, t - self.context, self.context)?.contiguous()?;
            let vc = v.narrow(1, t - self.context, self.context)?.contiguous()?;
            self.k.slice_set(&kc, 1, 0)?;
            self.v.slice_set(&vc, 1, 0)?;
            self.offset = 0;
            return Ok((k.clone(), v.clone()));
        }
        let rem = self.context - self.offset;
        if t <= rem {
            self.k.slice_set(&k.contiguous()?, 1, self.offset)?;
            self.v.slice_set(&v.contiguous()?, 1, self.offset)?;
            self.offset = (self.offset + t) % self.context;
        } else {
            if rem > 0 {
                self.k.slice_set(&k.narrow(1, 0, rem)?.contiguous()?, 1, self.offset)?;
                self.v.slice_set(&v.narrow(1, 0, rem)?.contiguous()?, 1, self.offset)?;
            }
            let tail = t - rem;
            self.k.slice_set(&k.narrow(1, rem, tail)?.contiguous()?, 1, 0)?;
            self.v.slice_set(&v.narrow(1, rem, tail)?.contiguous()?, 1, 0)?;
            self.offset = tail;
        }
        self.active_views()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotating_kv_cache_wraps_past_750_steps_and_resets() -> Result<()> {
        let dev = Device::Cpu;
        let ctx = 750usize;
        let mut cache = RotatingKvCache::new(2, ctx, 4, DType::F32, &dev)?;

        // Feed 820 single-step tokens (> 750 wrap-around!).
        for step in 0..820usize {
            let val = step as f32;
            let k = Tensor::full(val, (2, 1, 4), &dev)?;
            let v = Tensor::full(-val, (2, 1, 4), &dev)?;
            let positions = cache.positions(1);
            let (ka, va) = cache.append(&k, &v)?;
            let expected_len = (step + 1).min(ctx);
            assert_eq!(ka.dims(), &[2, expected_len, 4]);
            assert_eq!(va.dims(), &[2, expected_len, 4]);
            assert_eq!(positions.len(), expected_len);

            if step == 0 || step == 749 || step == 750 || step == 819 {
                let k_vals: Vec<f32> = ka.get(0)?.narrow(1, 0, 1)?.squeeze(1)?.to_vec1()?;
                for (slot, (&got, &abs_pos)) in k_vals.iter().zip(positions.iter()).enumerate() {
                    assert_eq!(
                        got, abs_pos as f32,
                        "step {step} slot {slot}: expected abs pos {abs_pos}, got {got}"
                    );
                }
            }
        }

        // Verify reset clears seq_len/offset cleanly and returns fresh 1-element slice.
        cache.reset();
        assert_eq!(cache.current_seq_len(), 0);
        assert_eq!(cache.offset(), 0);
        let k0 = Tensor::full(99.0f32, (2, 1, 4), &dev)?;
        let (ka, _) = cache.append(&k0, &k0)?;
        assert_eq!(ka.dims(), &[2, 1, 4]);
        let got: Vec<f32> = ka.get(0)?.get(0)?.to_vec1()?;
        assert_eq!(got, vec![99.0; 4]);
        Ok(())
    }

    #[test]
    fn rotating_kv_cache_multi_step_wrap_matches_positions() -> Result<()> {
        let dev = Device::Cpu;
        let ctx = 6usize;
        let mut cache = RotatingKvCache::new(1, ctx, 2, DType::F32, &dev)?;
        // Append chunks of size 2, 3, 4 across wrap boundary.
        let mut pos = 0usize;
        for t in [2usize, 3, 4, 2, 1] {
            let vals: Vec<f32> = (pos..pos + t).flat_map(|p| [p as f32, p as f32]).collect();
            let k = Tensor::from_vec(vals, (1, t, 2), &dev)?;
            let positions = cache.positions(t);
            let (ka, _) = cache.append(&k, &k)?;
            let got: Vec<f32> = ka.get(0)?.narrow(1, 0, 1)?.squeeze(1)?.to_vec1()?;
            assert_eq!(got.len(), positions.len());
            for (g, p) in got.iter().zip(positions.iter()) {
                assert_eq!(*g, *p as f32);
            }
            pos += t;
        }
        Ok(())
    }

    #[test]
    fn rotating_kv_cache_exact_context_append_matches_positions() -> Result<()> {
        let dev = Device::Cpu;
        let ctx = 6usize;
        let mut cache = RotatingKvCache::new(1, ctx, 2, DType::F32, &dev)?;
        // Advance write pointer so offset != 0 before appending t == ctx tokens.
        let init_vals: Vec<f32> = (0..2).flat_map(|p| [p as f32, p as f32]).collect();
        let init_k = Tensor::from_vec(init_vals, (1, 2, 2), &dev)?;
        cache.append(&init_k, &init_k)?;
        assert_eq!(cache.offset(), 2);

        let batch_vals: Vec<f32> = (2..2 + ctx).flat_map(|p| [p as f32, p as f32]).collect();
        let batch_k = Tensor::from_vec(batch_vals, (1, ctx, 2), &dev)?;
        let positions = cache.positions(ctx);
        let (ka, _) = cache.append(&batch_k, &batch_k)?;
        let got: Vec<f32> = ka.get(0)?.narrow(1, 0, 1)?.squeeze(1)?.to_vec1()?;
        assert_eq!(positions, vec![2, 3, 4, 5, 6, 7]);
        assert_eq!(got, vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        assert_eq!(cache.offset(), 0);
        Ok(())
    }

    #[test]
    fn interleaved_rope_matches_scalar_formula() -> Result<()> {
        let dev = Device::Cpu;
        let rope = InterleavedRope::new(6, 10_000.0, 16, &dev)?;
        let x_vec = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, 0.5, 2.5, -3.0, 0.25, 1.75];
        let x = Tensor::from_vec(x_vec.clone(), (1, 2, 6), &dev)?;
        let y = rope.apply(&x, 7)?.to_vec3::<f32>()?;
        for t in 0..2 {
            let pos = (7 + t) as f32;
            for i in 0..3 {
                let freq = 1.0f32 / 10_000.0f32.powf((2 * i) as f32 / 6.0);
                let (s, c) = (pos * freq).sin_cos();
                let x0 = x_vec[t * 6 + 2 * i];
                let x1 = x_vec[t * 6 + 2 * i + 1];
                let e0 = x0 * c - x1 * s;
                let e1 = x0 * s + x1 * c;
                assert!((y[0][t][2 * i] - e0).abs() < 1e-6);
                assert!((y[0][t][2 * i + 1] - e1).abs() < 1e-6);
            }
        }
        Ok(())
    }
}
