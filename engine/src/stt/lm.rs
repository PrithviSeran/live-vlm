//! 16-layer Kyutai STT LM (`model.safetensors`) on `candle-core 0.11.1`.
//!
//! Group A CUDA optimizations (gated by `use_fused_cuda(device)`, preserving `ENGINE_OPS=candle`
//! and CPU/Metal paths verbatim):
//! - Stacked `[n_q * audio_vocab, d_model]` audio embeddings.
//! - Contiguous 16-layer rotating KV cache slab (`[num_layers, heads, context, head_dim]`) per user.
//! - Bucketed `SttLmCudaGraph` (`B ∈ {1, 2, 4, 8}`) combining `qwen4_gemv_bf16` (all 66 `[N, K]`
//!   projections), `qwen4_rmsnorm_bf16`, fused `stt_lm_qkv_rope_ring_graph_bf16`, fused
//!   `stt_lm_attn_ring_bf16` (no dynamic `.narrow()`), `stt_silu_mul_batch_bf16`, on-device
//!   `dev_text_tok` chaining for 4-chunk silence flushes, and 1 single pinned D2H readback.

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
            Ok(st.load(&format!("{p}.{suffix}"), device)?.to_dtype(dtype)?.contiguous()?)
        };
        let norm1_alpha = st
            .load(&format!("{p}.norm1.alpha"), device)?
            .reshape(cfg.dim)?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let norm2_alpha = st
            .load(&format!("{p}.norm2.alpha"), device)?
            .reshape(cfg.dim)?
            .to_dtype(DType::F32)?
            .contiguous()?;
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
    #[cfg(feature = "cuda")]
    cuda_kv: Option<crate::stt::cuda::CudaSttLmKv>,
}

impl SttLmState {
    pub fn reset(&mut self) {
        for kv in &mut self.kv_caches {
            kv.reset();
        }
        #[cfg(feature = "cuda")]
        if let Some(ckv) = &mut self.cuda_kv {
            ckv.reset();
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
    /// Lazily captured `SttLmCudaGraph` buckets for `B ∈ {1, 2, 4, 8}`.
    #[cfg(feature = "cuda")]
    graphs: std::sync::Mutex<[Option<crate::stt::cuda::SttLmCudaGraph>; 4]>,
    device: Device,
    dtype: DType,
    d_model: usize,
    num_heads: usize,
    head_dim: usize,
    context: usize,
    hidden: usize,
    n_q: usize,
    audio_vocab: usize,
    text_vocab: usize,
    extra_dim: usize,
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

        let out_norm_alpha = st.load("out_norm.alpha", device)?.reshape(cfg.dim)?.to_dtype(DType::F32)?.contiguous()?;
        let text_linear = st.load("text_linear.weight", device)?.to_dtype(dtype)?.contiguous()?;
        ensure!(
            text_linear.dims2()? == (cfg.text_card, cfg.dim),
            "text_linear.weight shape mismatch: expected ({}, {})",
            cfg.text_card,
            cfg.dim
        );
        let extra_head_2 = st
            .load(&format!("extra_heads.{FINISHED_HEAD}.weight"), device)?
            .to_dtype(dtype)?
            .contiguous()?;
        let extra_dim = extra_head_2.dim(0)?;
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
            #[cfg(feature = "cuda")]
            graphs: std::sync::Mutex::new([None, None, None, None]),
            device: device.clone(),
            dtype,
            d_model: cfg.dim,
            num_heads: cfg.num_heads,
            head_dim,
            context: cfg.context,
            hidden,
            n_q: cfg.n_q,
            audio_vocab,
            text_vocab: cfg.text_card,
            extra_dim,
        })
    }

    pub fn new_state(&self) -> Result<SttLmState> {
        #[cfg(feature = "cuda")]
        if self.use_fused_cuda
            && let Device::Cuda(dev) = &self.device
        {
            let cuda_kv = crate::stt::cuda::CudaSttLmKv::new(
                self.layers.len(),
                self.num_heads,
                self.context,
                self.head_dim,
                self.dtype,
                dev,
            )?;
            return Ok(SttLmState { kv_caches: Vec::new(), cuda_kv: Some(cuda_kv) });
        }
        let kv_caches = (0..self.layers.len())
            .map(|_| RotatingKvCache::new(self.num_heads, self.context, self.head_dim, self.dtype, &self.device))
            .collect::<Result<Vec<_>>>()?;
        Ok(SttLmState {
            kv_caches,
            #[cfg(feature = "cuda")]
            cuda_kv: None,
        })
    }

    #[cfg(feature = "cuda")]
    fn graph_bucket(active_b: usize) -> Result<(usize, usize)> {
        match active_b {
            1 => Ok((0, 1)),
            2 => Ok((1, 2)),
            3 | 4 => Ok((2, 4)),
            5..=8 => Ok((3, 8)),
            other => anyhow::bail!("SttLmCudaGraph bucket out of range 1..=8: {other}"),
        }
    }

    #[cfg(feature = "cuda")]
    fn graph_spec(&self) -> crate::stt::cuda::SttLmGraphSpec<'_> {
        let layers = self
            .layers
            .iter()
            .map(|l| crate::stt::cuda::SttLmLayerSpec {
                norm1_alpha: &l.norm1_alpha,
                norm2_alpha: &l.norm2_alpha,
                in_proj: &l.in_proj,
                out_proj: &l.out_proj,
                gate_up: &l.gate_up,
                down: &l.down,
            })
            .collect();
        crate::stt::cuda::SttLmGraphSpec {
            dtype: self.dtype,
            d_model: self.d_model,
            num_heads: self.num_heads,
            head_dim: self.head_dim,
            context: self.context,
            hidden: self.hidden,
            n_q: self.n_q,
            audio_vocab: self.audio_vocab,
            text_vocab: self.text_vocab,
            extra_dim: self.extra_dim,
            text_emb: &self.text_emb,
            audio_emb: &self.audio_emb,
            inv_freq_1d: &self.inv_freq_1d,
            out_norm_alpha: &self.out_norm_alpha,
            text_linear: &self.text_linear,
            extra_head_2: &self.extra_head_2,
            layers,
        }
    }

    #[cfg(feature = "cuda")]
    fn with_graph<R>(
        &self,
        active_b: usize,
        f: impl FnOnce(&mut crate::stt::cuda::SttLmCudaGraph) -> Result<R>,
    ) -> Result<R> {
        let (slot_idx, bucket_b) = Self::graph_bucket(active_b)?;
        let Device::Cuda(dev) = &self.device else {
            anyhow::bail!("with_graph called on non-CUDA device");
        };
        let mut guard = self.graphs.lock().unwrap_or_else(|e| e.into_inner());
        if guard[slot_idx].is_none() {
            let spec = self.graph_spec();
            guard[slot_idx] = Some(crate::stt::cuda::SttLmCudaGraph::build(&spec, dev, bucket_b)?);
        }
        f(guard[slot_idx].as_mut().unwrap())
    }

    fn embed_input_candle(&self, text_tok: u32, audio_codes: &Tensor) -> Result<Tensor> {
        let _ = (self.n_q, self.audio_vocab, self.text_vocab, self.extra_dim);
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

    fn forward_hidden_candle(&self, text_tok: u32, audio_codes: &Tensor, state: &mut SttLmState) -> Result<Tensor> {
        let mut x = self.embed_input_candle(text_tok, audio_codes)?;
        let pos = state.kv_caches[0].current_seq_len();
        let scale = (self.head_dim as f64).powf(-0.5);

        for (layer, kv_cache) in self.layers.iter().zip(&mut state.kv_caches) {
            let h = rmsnorm(&x, &layer.norm1_alpha, 1e-8)?;
            let qkv = h.matmul(&layer.in_proj.t()?)?; // [1, 3 * d_model]
            let (q, k_active, v_active) =
                attention_prep_candle(&self.rope, &qkv, kv_cache, pos, self.d_model, self.num_heads, self.head_dim)?;

            let scores = q.matmul(&k_active.transpose(1, 2)?)?; // [heads, 1, active_len]
            let ws = softmax_last(&(scores * scale)?)?;
            let attn = ws.matmul(&v_active)?.reshape((1, self.d_model))?.matmul(&layer.out_proj.t()?)?;
            x = (x + attn)?;

            let h2 = rmsnorm(&x, &layer.norm2_alpha, 1e-8)?;
            let gu = h2.matmul(&layer.gate_up.t()?)?; // [1, 2 * hidden]
            let gated = (gu.narrow(1, 0, self.hidden)?.silu()? * gu.narrow(1, self.hidden, self.hidden)?)?;
            let mlp = gated.matmul(&layer.down.t()?)?;
            x = (x + mlp)?;
        }

        rmsnorm(&x, &self.out_norm_alpha, 1e-8)
    }

    /// Runs 1 LM step for a given user's `state` and returns `(next_text_token, finished_prob)`.
    pub fn step_with_state(&self, text_tok: u32, audio_codes: &Tensor, state: &mut SttLmState) -> Result<(u32, f32)> {
        #[cfg(feature = "cuda")]
        if self.use_fused_cuda {
            let kv = state.cuda_kv.as_mut().expect("cuda_kv initialized when use_fused_cuda");
            let mut lanes = [crate::stt::cuda::SttLmLaneInput { text_tok, audio_codes, kv }];
            return Ok(self.with_graph(1, |g| g.step_batch(&mut lanes))?[0]);
        }

        let y = self.forward_hidden_candle(text_tok, audio_codes, state)?;
        let logits = y.matmul(&self.text_linear.t()?)?.squeeze(0)?; // [text_vocab]
        let extra2 = y.matmul(&self.extra_head_2.t()?)?.squeeze(0)?; // [extra_heads_dim]

        let tok_f32 = logits.argmax(0)?.to_dtype(DType::F32)?.reshape(1)?;
        let extra2_f32 = extra2.to_dtype(DType::F32)?;
        let finished = softmax_last(&extra2_f32)?.narrow(0, 0, 1)?;
        let pair = Tensor::cat(&[tok_f32, finished], 0)?.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
        Ok((pair[0] as u32, pair[1]))
    }

    /// Chains `steps` sequential `B = 1` LM steps for one user (single-chunk OR 4-chunk silence flush).
    /// On CUDA fused mode, replays the `B = 1` `SttLmCudaGraph` back-to-back on-device using
    /// `dev_text_tok` with 1 single pinned D2H readback.
    pub fn step_chain(
        &self,
        init_text_tok: u32,
        prev_codes: &Tensor,
        step_codes: &Tensor,
        state: &mut SttLmState,
    ) -> Result<Vec<(u32, f32)>> {
        let steps = step_codes.dim(0)?;
        if steps == 0 {
            return Ok(Vec::new());
        }
        #[cfg(feature = "cuda")]
        if self.use_fused_cuda {
            let kv = state.cuda_kv.as_mut().expect("cuda_kv initialized when use_fused_cuda");
            return self.with_graph(1, |g| g.step_chain_b1(init_text_tok, prev_codes, step_codes, kv));
        }

        let mut out = Vec::with_capacity(steps);
        let mut cur_tok = init_text_tok;
        let mut cur_codes = prev_codes.clone();
        for s in 0..steps {
            let (next_tok, prob) = self.step_with_state(cur_tok, &cur_codes, state)?;
            out.push((next_tok, prob));
            cur_tok = next_tok;
            if s + 1 < steps {
                cur_codes = step_codes.get(s)?;
            }
        }
        Ok(out)
    }

    /// Runs 1 batched LM step across `B` independent user slots (`B ∈ {1, 2, 4, 8}` buckets on CUDA).
    pub fn step_batch(
        &self,
        text_toks: &[u32],
        audio_codes: &[&Tensor],
        states: &mut [&mut SttLmState],
    ) -> Result<Vec<(u32, f32)>> {
        let n = states.len();
        ensure!(text_toks.len() == n && audio_codes.len() == n, "SttLmWeights::step_batch len mismatch");
        if n == 0 {
            return Ok(Vec::new());
        }
        if n == 1 {
            return Ok(vec![self.step_with_state(text_toks[0], audio_codes[0], states[0])?]);
        }

        #[cfg(feature = "cuda")]
        if self.use_fused_cuda {
            let mut all_out = Vec::with_capacity(n);
            let mut state_rem = states;
            let mut tok_rem = text_toks;
            let mut code_rem = audio_codes;
            while !state_rem.is_empty() {
                let take = state_rem.len().min(crate::stt::cuda::STT_MAX_B);
                let (s_head, s_tail) = state_rem.split_at_mut(take);
                let (t_head, t_tail) = tok_rem.split_at(take);
                let (c_head, c_tail) = code_rem.split_at(take);
                let mut lanes: Vec<crate::stt::cuda::SttLmLaneInput<'_>> = s_head
                    .iter_mut()
                    .enumerate()
                    .map(|(i, st)| crate::stt::cuda::SttLmLaneInput {
                        text_tok: t_head[i],
                        audio_codes: c_head[i],
                        kv: st.cuda_kv.as_mut().expect("cuda_kv initialized when use_fused_cuda"),
                    })
                    .collect();
                let res = self.with_graph(take, |g| g.step_batch(&mut lanes))?;
                all_out.extend(res);
                state_rem = s_tail;
                tok_rem = t_tail;
                code_rem = c_tail;
            }
            return Ok(all_out);
        }

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(self.step_with_state(text_toks[i], audio_codes[i], states[i])?);
        }
        Ok(out)
    }

    /// Runs 1 LM step and also returns the full F32 text logits vector (for parity verification).
    pub fn step_with_logits(&self, text_tok: u32, audio_codes: &Tensor, state: &mut SttLmState) -> Result<(u32, Vec<f32>, f32)> {
        #[cfg(feature = "cuda")]
        if self.use_fused_cuda {
            let kv = state.cuda_kv.as_mut().expect("cuda_kv initialized when use_fused_cuda");
            return self.with_graph(1, |g| g.step_with_logits_b1(text_tok, audio_codes, kv));
        }

        let y = self.forward_hidden_candle(text_tok, audio_codes, state)?;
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
