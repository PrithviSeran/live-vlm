//! Qwen4's text model, and the state a session carries from one piece of input to the next.

use crate::config::{Config, TextConfig};
use crate::nn::*;
use crate::ops::{DeltaInput, Experts, Ops};
use crate::weights::Weights;
use anyhow::{Result, ensure};
use candle_core::{D, DType, Device, IndexOp, Tensor};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Outputs of individual layers, recorded only by the matching tests.
pub type Trace = BTreeMap<String, Tensor>;

/// Positions for time, height and width, one entry per token. Plain text uses the same number for all three.
pub type Positions = [Vec<u32>; 3];

// ---------------------------------------------------------------- state

/// A list of rows that grows at the end and can be cut back. Storage is shared with snapshots: cutting back and
/// writing again reuses rows, so going back to a snapshot invalidates every later one (the session enforces this).
#[derive(Clone)]
struct Rows {
    data: Tensor,
    len: usize,
}

impl Rows {
    fn new(width: usize, dtype: DType, dev: &Device) -> Result<Self> {
        Ok(Self { data: Tensor::zeros((256, width), dtype, dev)?, len: 0 })
    }

    fn push(&mut self, x: &Tensor) -> Result<()> {
        let (add, width) = x.dims2()?;
        if add == 0 {
            return Ok(());
        }
        let room = self.data.dim(0)?;
        if self.len + add > room {
            let cap = (self.len + add).next_power_of_two().max(room * 2);
            let bigger = Tensor::zeros((cap, width), self.data.dtype(), self.data.device())?;
            if self.len > 0 {
                bigger.slice_set(&self.all()?, 0, 0)?;
            }
            self.data = bigger;
        }
        self.data.slice_set(&x.contiguous()?, 0, self.len)?;
        self.len += add;
        Ok(())
    }

    fn all(&self) -> Result<Tensor> {
        Ok(self.data.narrow(0, 0, self.len)?)
    }
}

#[derive(Clone)]
enum LayerState {
    Recurrent {
        /// `[heads, key_dim, value_dim]`
        memory: Tensor,
        /// The last few inputs of the layer's convolution.
        conv: Tensor,
    },
    Attention {
        keys: Rows,
        values: Rows,
        /// One search key per complete group of tokens.
        index: Rows,
        /// Raw search keys and rotations of the unfinished group (up to 3 tokens).
        tail: Tensor,
    },
}

/// Everything the model remembers. Cloning is cheap: it shares storage, see [`Rows`].
pub struct State {
    layers: Vec<LayerState>,
    ngram_conv: Option<Tensor>,
    #[cfg(feature = "cuda")]
    pub(crate) cuda: Option<crate::cuda::state::CudaState>,
    /// The last two token ids, for the n-gram table.
    pub(crate) last: [u32; 2],
    /// Tokens read so far.
    pub tokens: usize,
}

impl Clone for State {
    fn clone(&self) -> Self {
        Self {
            layers: self.layers.clone(),
            ngram_conv: self.ngram_conv.clone(),
            #[cfg(feature = "cuda")]
            cuda: self.cuda.as_ref().map(|c| c.try_clone().expect("CudaState::try_clone failed")),
            last: self.last,
            tokens: self.tokens,
        }
    }
}

impl State {
    /// Copies every remembered value out, to compare two states exactly in tests.
    pub fn values(&self) -> Result<Vec<Tensor>> {
        #[cfg(feature = "cuda")]
        if let Some(cs) = &self.cuda {
            let mut out = cs.values()?;
            out.push(Tensor::new(&[self.last[0], self.last[1], self.tokens as u32], &Device::Cpu)?);
            return Ok(out);
        }
        let mut out = vec![];
        for l in &self.layers {
            match l {
                LayerState::Recurrent { memory, conv } => out.extend([memory.copy()?, conv.copy()?]),
                LayerState::Attention { keys, values, index, tail } => {
                    out.extend([keys.all()?.copy()?, values.all()?.copy()?, index.all()?.copy()?, tail.copy()?])
                }
            }
        }
        out.extend(self.ngram_conv.as_ref().map(|t| t.copy()).transpose()?);
        out.push(Tensor::new(&[self.last[0], self.last[1], self.tokens as u32], &Device::Cpu)?);
        Ok(out)
    }

    /// Bytes held by the parts that are copied, rather than cut back, on rollback.
    pub fn fixed_bytes(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let Some(cs) = &self.cuda {
            return cs.fixed_bytes();
        }
        let size = |t: &Tensor| t.elem_count() * t.dtype().size_in_bytes();
        self.layers
            .iter()
            .map(|l| match l {
                LayerState::Recurrent { memory, conv } => size(memory) + size(conv),
                LayerState::Attention { tail, .. } => size(tail),
            })
            .sum::<usize>()
            + self.ngram_conv.as_ref().map_or(0, size)
    }
}

// ---------------------------------------------------------------- layers

/// Mixes the four residual streams into one input, and decides how strongly the layer's output goes back into each.
struct StreamMix {
    norm: RmsNorm,
    /// Native `[lowrank + (streams if has_back else 0), wide]` weight (`down` stacked with optional `back`).
    down_and_back: Tensor,
    /// Native `[wide, lowrank]` weight.
    up: Tensor,
    lowrank: usize,
    has_back: bool,
    streams: usize,
}

impl StreamMix {
    fn load(w: &Weights, name: &str, c: &TextConfig, back: bool) -> Result<Self> {
        let down = w.get(&format!("{name}.input_mix_weight_down.weight"))?;
        let lowrank = down.dim(0)?;
        let down_and_back = if back {
            let b = w.get(&format!("{name}.block_inject_weight.weight"))?;
            Tensor::cat(&[&down, &b], 0)?
        } else {
            down
        };
        let up = w.get(&format!("{name}.input_mix_weight_up.weight"))?;
        Ok(Self {
            norm: RmsNorm::load(w, &format!("{name}.hc_norm"), c.hc_count, c.rms_norm_eps)?,
            down_and_back,
            up,
            lowrank,
            has_back: back,
            streams: c.hc_count,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let (t, wide) = x.dims2()?;
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() && matches!(x.dtype(), DType::F32 | DType::BF16) {
            if t == 1 {
                return crate::cuda::stream_mix_decode(
                    x,
                    self.norm.scale(),
                    &self.down_and_back,
                    &self.up,
                    self.streams,
                    self.lowrank,
                    self.has_back,
                    self.norm.eps(),
                );
            }
            let normed = crate::cuda::rmsnorm(x, self.norm.scale(), self.streams, self.norm.eps())?;
            let db = normed.matmul(&self.down_and_back.t()?)?;
            let (low, back) = crate::cuda::stream_mix_split_act(&db, self.lowrank, self.streams, self.has_back)?;
            let up_out = low.matmul(&self.up.t()?)?;
            let mixed = crate::cuda::stream_mix_sigmoid_mean(&up_out, &normed, self.streams)?;
            return Ok((mixed, back));
        }
        let n = self.streams as f64;
        let normed = self.norm.forward(x)?;
        let db = normed.matmul(&self.down_and_back.t()?)?;
        let low = (db.narrow(1, 0, self.lowrank)? / n)?.silu()?;
        let weight = sigmoid(&low.matmul(&self.up.t()?)?)?;
        let mixed = (weight * &normed)?.reshape((t, self.streams, wide / self.streams))?.mean(1)?;
        let back = if self.has_back {
            Some((sigmoid(&(db.narrow(1, self.lowrank, self.streams)? / n)?)? * 2.0)?)
        } else {
            None
        };
        Ok((mixed, back))
    }
}

/// Adds a layer's output back into every stream.
fn add_back(streams: &Tensor, out: &Tensor, back: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if streams.device().is_cuda() && matches!(streams.dtype(), DType::F32 | DType::BF16) {
        return crate::cuda::add_back(streams, out, back);
    }
    let spread = out.unsqueeze(1)?.broadcast_mul(&back.unsqueeze(2)?)?.flatten_from(1)?;
    Ok((streams + spread)?)
}

struct Recurrent {
    /// Packed native `[qkv_dim + z_dim + 2 * heads, hidden]` weight (`in_proj_{qkv,z,a,b}` stacked for 1 GEMM).
    in_proj_all: Tensor,
    out: Linear,
    conv: Tensor,
    decay: Tensor,
    dt_bias: Tensor,
    norm: Tensor,
    eps: f64,
    key_heads: usize,
    heads: usize,
    kd: usize,
    vd: usize,
}

impl Recurrent {
    fn load(w: &Weights, name: &str, c: &TextConfig) -> Result<Self> {
        let lin = |n: &str| Linear::load(w, &format!("{name}.{n}"), false);
        let f32_of = |n: &str| -> Result<Tensor> { Ok(w.raw(&format!("{name}.{n}"), &w.device)?.to_dtype(DType::F32)?) };
        let qkv_w = w.get(&format!("{name}.in_proj_qkv.weight"))?;
        let z_w = w.get(&format!("{name}.in_proj_z.weight"))?;
        let a_w = w.get(&format!("{name}.in_proj_a.weight"))?;
        let b_w = w.get(&format!("{name}.in_proj_b.weight"))?;
        let in_proj_all = Tensor::cat(&[&qkv_w, &z_w, &a_w, &b_w], 0)?;
        Ok(Self {
            in_proj_all,
            out: lin("out_proj")?,
            conv: conv_weight(w, &format!("{name}.conv1d"))?,
            decay: f32_of("A_log")?.exp()?,
            dt_bias: f32_of("dt_bias")?,
            norm: f32_of("norm.weight")?,
            eps: c.rms_norm_eps,
            key_heads: c.linear_num_key_heads,
            heads: c.linear_num_value_heads,
            kd: c.linear_key_head_dim,
            vd: c.linear_value_head_dim,
        })
    }

    fn channels(&self) -> usize {
        2 * self.key_heads * self.kd + self.heads * self.vd
    }

    fn forward(&self, x: &Tensor, memory: &mut Tensor, conv: &mut Tensor, ops: &dyn Ops) -> Result<Tensor> {
        let t = x.dim(0)?;
        let qkv_dim = self.channels();
        let z_dim = self.heads * self.vd;
        let proj = x.matmul(&self.in_proj_all.t()?)?;

        #[cfg(feature = "cuda")]
        if ops.use_fused_gdn()
            && self.kd <= 128
            && x.device().is_cuda()
            && matches!(x.dtype(), DType::F32 | DType::BF16)
        {
            if t == 1 {
                let (gated, new_mem, new_conv) = crate::cuda::gdn_decode_step(
                    &proj,
                    conv,
                    &self.conv,
                    memory,
                    &self.decay,
                    &self.dt_bias,
                    &self.norm,
                    self.key_heads,
                    self.heads,
                    self.kd,
                    self.vd,
                    self.eps,
                )?;
                *memory = new_mem;
                *conv = new_conv;
                return self.out.forward(&gated);
            }
            let (q, k, v, decay, beta, new_conv) = crate::cuda::gdn_prefill_prep(
                &proj,
                conv,
                &self.conv,
                &self.decay,
                &self.dt_bias,
                self.key_heads,
                self.heads,
                self.kd,
                self.vd,
            )?;
            *conv = new_conv;
            let input = DeltaInput { query: q, key: k, value: v, decay, beta };
            let (y, new_mem) = ops.delta_rule(&input, memory)?;
            *memory = new_mem;
            let gated = crate::cuda::gdn_gated_rmsnorm(&y, &proj, &self.norm, qkv_dim, self.eps)?;
            return self.out.forward(&gated);
        }

        let qkv = proj.narrow(1, 0, qkv_dim)?;
        let z = proj.narrow(1, qkv_dim, z_dim)?;
        let a = proj.narrow(1, qkv_dim + z_dim, self.heads)?;
        let b = proj.narrow(1, qkv_dim + z_dim + self.heads, self.heads)?;
        let (mixed, past) = causal_conv(&qkv, conv, &self.conv, 1)?;
        *conv = past;
        let mixed = mixed.silu()?.to_dtype(DType::F32)?;
        let keys = self.key_heads * self.kd;
        let share = self.heads / self.key_heads;
        // `[tokens, channels]` to `[heads, tokens, dim]`, repeating each key head for the value heads it serves.
        let split = |from: usize| -> Result<Tensor> {
            let h = mixed.narrow(1, from, keys)?.reshape((t, self.key_heads, 1, self.kd))?;
            let h = h.broadcast_as((t, self.key_heads, share, self.kd))?.reshape((t, self.heads, self.kd))?;
            l2norm(&h.transpose(0, 1)?.contiguous()?)
        };
        let value = mixed.narrow(1, 2 * keys, self.heads * self.vd)?.reshape((t, self.heads, self.vd))?;
        let rate = softplus(&a.to_dtype(DType::F32)?.broadcast_add(&self.dt_bias)?)?;
        let input = DeltaInput {
            query: (split(0)? * (self.kd as f64).powf(-0.5))?,
            key: split(keys)?,
            value: value.transpose(0, 1)?.contiguous()?,
            decay: rate.broadcast_mul(&self.decay)?.neg()?.t()?.contiguous()?,
            beta: sigmoid(&b)?.to_dtype(DType::F32)?.t()?.contiguous()?,
        };
        let (y, new) = ops.delta_rule(&input, memory)?;
        *memory = new;
        let y = rms(&y.transpose(0, 1)?.contiguous()?, self.eps)?.broadcast_mul(&self.norm)?;
        let gate = sigmoid(&z.to_dtype(DType::F32)?.reshape((t, self.heads, self.vd))?)?;
        self.out.forward(&(y * gate)?.flatten_from(1)?.to_dtype(x.dtype())?)
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_cuda(&self, x: &Tensor, cs: &mut crate::cuda::state::CudaState, rec_idx: usize) -> Result<Tensor> {
        let t = x.dim(0)?;
        let proj = x.matmul(&self.in_proj_all.t()?)?;
        let gated = if t == 1 {
            crate::cuda::gdn_decode_step_state(
                &proj, &self.conv, &self.decay, &self.dt_bias, &self.norm,
                cs, rec_idx, self.key_heads, self.heads, self.kd, self.vd, self.eps,
            )?
        } else {
            crate::cuda::gdn_prefill_state(
                &proj, &self.conv, &self.decay, &self.dt_bias, &self.norm,
                cs, rec_idx, self.key_heads, self.heads, self.kd, self.vd, self.eps,
            )?
        };
        self.out.forward(&gated)
    }
}

struct Attention {
    /// Packed native `[q_dim + 2*kv_dim + search_dim_total, hidden]` weight (`q_proj`, `k_proj`, `v_proj`, `index_qk_proj`).
    qkv_search_proj: Tensor,
    out: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    search_q_norm: RmsNorm,
    search_k_norm: RmsNorm,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    search_heads: usize,
    search_dim: usize,
    limit: usize,
    group: usize,
}

impl Attention {
    fn load(w: &Weights, name: &str, c: &TextConfig) -> Result<Self> {
        let lin = |n: &str| Linear::load(w, &format!("{name}.{n}"), false);
        let norm = |n: &str| RmsNorm::load(w, &format!("{name}.{n}"), 1, c.rms_norm_eps);
        let q_w = w.get(&format!("{name}.q_proj.weight"))?;
        let k_w = w.get(&format!("{name}.k_proj.weight"))?;
        let v_w = w.get(&format!("{name}.v_proj.weight"))?;
        let s_w = w.get(&format!("{name}.indexer.index_qk_proj.weight"))?;
        let qkv_search_proj = Tensor::cat(&[&q_w, &k_w, &v_w, &s_w], 0)?;
        Ok(Self {
            qkv_search_proj,
            out: lin("o_proj")?,
            q_norm: norm("q_norm")?,
            k_norm: norm("k_norm")?,
            search_q_norm: norm("indexer.q_layernorm")?,
            search_k_norm: norm("indexer.k_layernorm")?,
            heads: c.num_attention_heads,
            kv_heads: c.num_key_value_heads,
            dim: c.head_dim,
            search_heads: c.indexer_n_heads,
            search_dim: c.indexer_head_dim,
            limit: c.indexer_budget,
            group: c.indexer_compress_ratio,
        })
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_cuda(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cs: &mut crate::cuda::state::CudaState,
        attn_idx: usize,
    ) -> Result<Tensor> {
        let proj = x.matmul(&self.qkv_search_proj.t()?)?;
        let y = crate::cuda::attn_forward_state(
            &proj,
            cos,
            sin,
            self.q_norm.scale(),
            self.k_norm.scale(),
            self.search_q_norm.scale(),
            self.search_k_norm.scale(),
            cs,
            attn_idx,
            self.heads,
            self.kv_heads,
            self.dim,
            self.search_heads,
            self.search_dim,
            self.limit,
            self.group,
            self.q_norm.eps(),
        )?;
        self.out.forward(&y)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self, x: &Tensor, cos: &Tensor, sin: &Tensor, keys: &mut Rows, values: &mut Rows, index: &mut Rows,
        tail: &mut Tensor, ops: &dyn Ops,
    ) -> Result<Tensor> {
        let t = x.dim(0)?;
        let q_dim = self.heads * 2 * self.dim;
        let kv_dim = self.kv_heads * self.dim;
        let search_dim_total = (self.search_heads + 1) * self.search_dim;
        let proj = x.matmul(&self.qkv_search_proj.t()?)?;
        let q_gate = proj.narrow(1, 0, q_dim)?.reshape((t, self.heads, 2 * self.dim))?;
        let q = rotate(&self.q_norm.forward(&q_gate.narrow(2, 0, self.dim)?.contiguous()?)?, cos, sin)?;
        let gate = q_gate.narrow(2, self.dim, self.dim)?.flatten_from(1)?;
        let k_raw = proj.narrow(1, q_dim, kv_dim)?;
        let v_raw = proj.narrow(1, q_dim + kv_dim, kv_dim)?;
        let k = self.k_norm.forward(&k_raw.reshape((t, self.kv_heads, self.dim))?)?;
        keys.push(&rotate(&k, cos, sin)?.flatten_from(1)?)?;
        values.push(&v_raw)?;

        // Search: every complete group of tokens gets one key, the average of its members.
        let search = proj.narrow(1, q_dim + 2 * kv_dim, search_dim_total)?;
        let wide = self.search_heads * self.search_dim;
        let sq = search.narrow(1, 0, wide)?.reshape((t, self.search_heads, self.search_dim))?;
        let sq = rotate(&self.search_q_norm.forward(&sq)?, cos, sin)?.to_dtype(DType::F32)?;
        let new = Tensor::cat(&[&search.narrow(1, wide, self.search_dim)?, cos, sin], 1)?;
        let waiting = Tensor::cat(&[&*tail, &new], 0)?;
        let (have, width) = waiting.dims2()?;
        let groups = have / self.group;
        if groups > 0 {
            let g = waiting.narrow(0, 0, groups * self.group)?.reshape((groups, self.group, width))?;
            let mean = g.narrow(2, 0, self.search_dim)?.to_dtype(DType::F32)?.mean(1)?.to_dtype(x.dtype())?;
            let first = g.narrow(1, 0, 1)?.squeeze(1)?;
            let r = cos.dim(1)?;
            let key = self.search_k_norm.forward(&mean)?.unsqueeze(1)?;
            let key = rotate(&key, &first.narrow(1, self.search_dim, r)?, &first.narrow(1, self.search_dim + r, r)?)?;
            index.push(&key.squeeze(1)?.to_dtype(DType::F32)?)?;
        }
        *tail = waiting.narrow(0, groups * self.group, have - groups * self.group)?.copy()?;

        let scores = if index.len == 0 {
            Tensor::zeros((t, 0), DType::F32, x.device())?
        } else {
            let keys = index.all()?.t()?.contiguous()?;
            let s = sq.reshape((t * self.search_heads, self.search_dim))?.matmul(&keys)?.relu()?;
            (s.reshape((t, self.search_heads, index.len))?.sum(1)? / (self.search_dim as f64).sqrt())?
        };
        let kv = |r: &Rows| -> Result<Tensor> { Ok(r.all()?.reshape((r.len, self.kv_heads, self.dim))?) };
        let y = ops.sparse_attention(
            &q.transpose(0, 1)?.contiguous()?, &kv(keys)?, &kv(values)?, &scores, self.limit, self.group,
        )?;
        let y = (y.transpose(0, 1)?.contiguous()?.flatten_from(1)? * sigmoid(&gate)?)?;
        self.out.forward(&y)
    }
}

struct Moe {
    /// Stacked `[E + 1, hidden]` weight (`[0..E]` = router, `[E]` = `shared_expert_gate`), transposed to `[hidden, E + 1]` for 1 GEMM.
    router_and_sg: Linear,
    experts: Experts,
    top_k: usize,
    /// Stacked `[2 * shared_inner, hidden]` (`[0..shared_inner]` = gate, `[shared_inner..]` = up) in native layout.
    shared_gate_up: Tensor,
    /// `[hidden, shared_inner]` in native layout.
    shared_down: Tensor,
    num_experts: usize,
    #[cfg(feature = "cuda")]
    shared_matches_moe: bool,
}

impl Moe {
    fn load(w: &Weights, name: &str, c: &TextConfig) -> Result<Self> {
        // Keep native safetensors `[E, out, in]` layout for coalesced CUDA GEMV and faster cold load.
        let stack = |n: &str| -> Result<Tensor> { w.get(&format!("{name}.experts.{n}")) };
        let experts = Experts { gate_up: stack("gate_up_proj")?, down: stack("down_proj")? };
        ensure!(experts.gate_up.dim(0)? == c.num_experts, "{name}: wrong number of experts");

        let router_w = w.get(&format!("{name}.gate.weight"))?;
        let sg_w = w.get(&format!("{name}.shared_expert_gate.weight"))?;
        let router_and_sg = Linear::new(Tensor::cat(&[&router_w, &sg_w], 0)?.t()?.contiguous()?, None);

        let s_gate = w.get(&format!("{name}.shared_expert.gate_proj.weight"))?;
        let s_up = w.get(&format!("{name}.shared_expert.up_proj.weight"))?;
        let shared_gate_up = Tensor::cat(&[&s_gate, &s_up], 0)?;
        let shared_down = w.get(&format!("{name}.shared_expert.down_proj.weight"))?;
        #[cfg(feature = "cuda")]
        let shared_matches_moe = shared_down.dim(1)? == experts.down.dim(2)?;

        Ok(Self {
            router_and_sg,
            experts,
            top_k: c.num_experts_per_tok,
            shared_gate_up,
            shared_down,
            num_experts: c.num_experts,
            #[cfg(feature = "cuda")]
            shared_matches_moe,
        })
    }

    fn forward(&self, x: &Tensor, ops: &dyn Ops) -> Result<Tensor> {
        let logits_and_sg = self.router_and_sg.forward(x)?;
        #[cfg(feature = "cuda")]
        if ops.use_fused_moe()
            && self.shared_matches_moe
            && x.dim(0)? == 1
            && x.device().is_cuda()
            && matches!(x.dtype(), DType::F32 | DType::BF16)
        {
            return crate::cuda::moe_decode_fused(
                x,
                &logits_and_sg,
                &self.experts.gate_up,
                &self.experts.down,
                &self.shared_gate_up,
                &self.shared_down,
                self.top_k,
            );
        }
        let probs = softmax_last(&logits_and_sg.narrow(1, 0, self.num_experts)?.to_dtype(DType::F32)?)?;
        let y = ops.experts(x, &probs, &self.experts, self.top_k)?;
        let gu = x.matmul(&self.shared_gate_up.t()?)?;
        let parts = gu.chunk(2, D::Minus1)?;
        let shared = (parts[0].silu()? * &parts[1])?.matmul(&self.shared_down.t()?)?;
        let sg = sigmoid(&logits_and_sg.narrow(1, self.num_experts, 1)?)?;
        Ok((y + shared.broadcast_mul(&sg)?)?)
    }
}

/// The n-gram table: looks up each token together with the one or two before it. The table is 41 GB in the real
/// model, so it stays in ordinary memory (or on disk) and only the looked-up rows go to the GPU.
struct Ngram {
    parts: Vec<Tensor>,
    part_rows: usize,
    width: usize,
    multipliers: Vec<i64>,
    sizes: Vec<i64>,
    offsets: Vec<i64>,
    per_ngram: usize,
    eos: u32,
    key: Linear,
    value: Linear,
    key_norm: RmsNorm,
    query_norm: RmsNorm,
    conv_norm: RmsNorm,
    conv: Tensor,
    streams: usize,
    dilation: usize,
}

impl Ngram {
    fn load(w: &Weights, name: &str, c: &TextConfig) -> Result<Self> {
        let cpu = Device::Cpu;
        let table = format!("{name}.ple_embedding");
        let ints = |n: &str| -> Result<Vec<i64>> { Ok(w.raw(&format!("{table}.{n}"), &cpu)?.to_vec1()?) };
        let parts: Vec<Tensor> =
            (0..c.split_ngram_parts).map(|i| w.raw(&format!("{table}.ngram_embedding.shard_{i}.weight"), &cpu)).collect::<Result<_>>()?;
        let (part_rows, width) = parts[0].dims2()?;
        ensure!(parts.iter().all(|p| p.dims() == [part_rows, width]), "n-gram table parts differ in size");
        let norm = |n: &str| RmsNorm::load(w, &format!("{name}.{n}"), c.hc_count, c.rms_norm_eps);
        Ok(Self {
            parts,
            part_rows,
            width,
            multipliers: ints("layer_multipliers")?,
            sizes: ints("ngram_heads_vocab_sizes")?,
            offsets: ints("ngram_heads_offsets")?,
            per_ngram: c.heads_per_ngram,
            eos: c.eos_token_id,
            key: Linear::load(w, &format!("{name}.key_proj"), false)?,
            value: Linear::load(w, &format!("{name}.value_proj"), false)?,
            key_norm: norm("norm_key")?,
            query_norm: norm("norm_query")?,
            conv_norm: norm("norm_conv")?,
            conv: conv_weight(w, &format!("{name}.conv1d"))?,
            streams: c.hc_count,
            dilation: c.ngram_size,
        })
    }

    /// Table rows for each token. N-grams do not reach back past an end-of-turn token.
    fn rows(&self, ids: &[u32], last: [u32; 2]) -> Vec<usize> {
        let all: Vec<u32> = last.iter().chain(ids).copied().collect();
        let mut out = Vec::with_capacity(ids.len() * self.sizes.len());
        for at in 2..all.len() {
            let one = all[at - 1];
            let two = if one == self.eos { self.eos } else { all[at - 2] };
            let mut mix = all[at] as i64 * self.multipliers[0];
            for (n, back) in [one, two].into_iter().enumerate() {
                mix ^= back as i64 * self.multipliers[n + 1];
                for h in n * self.per_ngram..(n + 1) * self.per_ngram {
                    out.push((mix.rem_euclid(self.sizes[h]) + self.offsets[h]) as usize);
                }
            }
        }
        out
    }

    fn lookup(&self, rows: &[usize], tokens: usize, like: &Tensor) -> Result<Tensor> {
        // Single-token decode has disjoint per-head offsets, so skip dedup HashMap allocation.
        let picked = if tokens == 1 {
            let found: Vec<Tensor> = rows.iter().map(|r| Ok(self.parts[r / self.part_rows].i(r % self.part_rows)?)).collect::<Result<_>>()?;
            Tensor::stack(&found, 0)?
        } else {
            // Image tokens share one id, so a frame asks for the same few rows hundreds of times.
            let mut seen = std::collections::HashMap::new();
            let mut order = vec![];
            let at: Vec<u32> = rows.iter().map(|&r| *seen.entry(r).or_insert_with(|| { order.push(r); order.len() as u32 - 1 })).collect();
            let found: Vec<Tensor> = order.iter().map(|r| Ok(self.parts[r / self.part_rows].i(r % self.part_rows)?)).collect::<Result<_>>()?;
            Tensor::stack(&found, 0)?.index_select(&Tensor::new(at, &Device::Cpu)?, 0)?
        };
        Ok(picked.reshape((tokens, self.width * self.sizes.len()))?.to_device(like.device())?.to_dtype(like.dtype())?)
    }

    fn forward(&self, x: &Tensor, ids: &[u32], last: [u32; 2], past: &mut Tensor) -> Result<Tensor> {
        let (t, wide) = x.dims2()?;
        let hidden = wide / self.streams;
        let e = self.lookup(&self.rows(ids, last), t, x)?;
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() && matches!(x.dtype(), DType::F32 | DType::BF16) {
            let k_raw = self.key.forward(&e)?;
            let val = self.value.forward(&e)?;
            let (out, new_past) = crate::cuda::ngram_fused(
                x,
                &k_raw,
                &val,
                self.key_norm.scale(),
                self.query_norm.scale(),
                self.conv_norm.scale(),
                past,
                &self.conv,
                self.streams,
                self.dilation,
                self.key_norm.eps(),
            )?;
            *past = new_past;
            return Ok(out);
        }
        let shape = (t, self.streams, hidden);
        let key = self.key_norm.forward(&self.key.forward(&e)?)?.reshape(shape)?;
        let query = self.query_norm.forward(x)?.reshape(shape)?;
        let match_ = ((key * query)?.sum_keepdim(D::Minus1)? / (hidden as f64).sqrt())?;
        let strength = (match_.abs()?.maximum(1e-6)?.sqrt()? * match_.sign()?)?;
        let value = self.value.forward(&e)?.unsqueeze(1)?.broadcast_as(shape)?;
        let gated = value.broadcast_mul(&sigmoid(&strength)?)?.flatten_from(1)?;
        let (near, new) = causal_conv(&self.conv_norm.forward(&gated)?, past, &self.conv, self.dilation)?;
        *past = new;
        Ok((gated + near.silu()?)?)
    }

    #[cfg(feature = "cuda")]
    fn gather_1tok_bytes(&self, id: u32, last: [u32; 2], target_dtype: DType, dst: &mut Vec<u8>) -> Result<()> {
        self.gather_batch_bytes(&[id], last, target_dtype, dst)
    }

    #[cfg(feature = "cuda")]
    fn gather_batch_bytes(&self, ids: &[u32], last: [u32; 2], target_dtype: DType, dst: &mut Vec<u8>) -> Result<()> {
        let rows = self.rows(ids, last);
        let row_bytes = self.width * target_dtype.size_in_bytes();
        dst.clear();
        dst.reserve(rows.len() * row_bytes);
        for r in rows {
            let part = &self.parts[r / self.part_rows];
            let local_r = r % self.part_rows;
            if part.dtype() == target_dtype && part.is_contiguous() {
                let (storage, layout) = part.storage_and_layout();
                let elem_off = layout.start_offset() + local_r * self.width;
                if let candle_core::Storage::Cpu(cpu) = &*storage {
                    match (cpu, target_dtype) {
                        (candle_core::CpuStorage::F32(v), DType::F32) => {
                            let sl = &v[elem_off..elem_off + self.width];
                            let bytes = unsafe { std::slice::from_raw_parts(sl.as_ptr() as *const u8, row_bytes) };
                            dst.extend_from_slice(bytes);
                            continue;
                        }
                        (candle_core::CpuStorage::BF16(v), DType::BF16) => {
                            let sl = &v[elem_off..elem_off + self.width];
                            let bytes = unsafe { std::slice::from_raw_parts(sl.as_ptr() as *const u8, row_bytes) };
                            dst.extend_from_slice(bytes);
                            continue;
                        }
                        _ => {}
                    }
                }
            }
            let row_t = part.i(local_r)?.to_dtype(target_dtype)?.contiguous()?;
            let (storage, layout) = row_t.storage_and_layout();
            let elem_off = layout.start_offset();
            if let candle_core::Storage::Cpu(cpu) = &*storage {
                match (cpu, target_dtype) {
                    (candle_core::CpuStorage::F32(v), DType::F32) => {
                        let sl = &v[elem_off..elem_off + self.width];
                        let bytes = unsafe { std::slice::from_raw_parts(sl.as_ptr() as *const u8, row_bytes) };
                        dst.extend_from_slice(bytes);
                    }
                    (candle_core::CpuStorage::BF16(v), DType::BF16) => {
                        let sl = &v[elem_off..elem_off + self.width];
                        let bytes = unsafe { std::slice::from_raw_parts(sl.as_ptr() as *const u8, row_bytes) };
                        dst.extend_from_slice(bytes);
                    }
                    _ => anyhow::bail!("unsupported ngram target dtype {target_dtype:?}"),
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_cuda(&self, x: &Tensor, ids: &[u32], last: [u32; 2], cs: &mut crate::cuda::state::CudaState) -> Result<Tensor> {
        let t = ids.len();
        let e = self.lookup(&self.rows(ids, last), t, x)?;
        let k_raw = self.key.forward(&e)?;
        let val = self.value.forward(&e)?;
        crate::cuda::ngram_fused_state(
            x,
            &k_raw,
            &val,
            self.key_norm.scale(),
            self.query_norm.scale(),
            self.conv_norm.scale(),
            &self.conv,
            cs,
            self.streams,
            self.dilation,
            self.key_norm.eps(),
        )
    }
}

enum Mixer {
    Recurrent(Recurrent),
    Attention(Attention),
}

struct Layer {
    ngram: Option<Ngram>,
    mix_in: StreamMix,
    mixer: Mixer,
    moe_in: StreamMix,
    moe: Moe,
}

/// Native Qwen4 Multi-Token Prediction (MTP) 1-layer draft head (`mtp.*` in shards 31..33).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct MtpHead {
    pre_fc_norm_embedding: RmsNorm,
    pre_fc_norm_hidden: RmsNorm,
    fc_embedding: Linear,
    fc_hidden: Linear,
    mix_in: StreamMix,
    attn: Attention,
    moe_in: StreamMix,
    moe: Moe,
    last_mix: StreamMix,
    hc_count: usize,
    hidden: usize,
    eps: f64,
}

impl MtpHead {
    fn load(w: &Weights, c: &TextConfig) -> Result<Option<Self>> {
        if !w.has("mtp.fc_embedding.weight") {
            return Ok(None);
        }
        Ok(Some(Self {
            pre_fc_norm_embedding: RmsNorm::load(w, "mtp.pre_fc_norm_embedding", 1, c.rms_norm_eps)?,
            pre_fc_norm_hidden: RmsNorm::load(w, "mtp.pre_fc_norm_hidden", 1, c.rms_norm_eps)?,
            fc_embedding: Linear::load(w, "mtp.fc_embedding", false)?,
            fc_hidden: Linear::load(w, "mtp.fc_hidden", false)?,
            mix_in: StreamMix::load(w, "mtp.layers.0.attn_hyper_connection", c, true)?,
            attn: Attention::load(w, "mtp.layers.0.self_attn", c)?,
            moe_in: StreamMix::load(w, "mtp.layers.0.mlp_hyper_connection", c, true)?,
            moe: Moe::load(w, "mtp.layers.0.mlp", c)?,
            last_mix: StreamMix::load(w, "mtp.hyper_connection_mixer", c, false)?,
            hc_count: c.hc_count,
            hidden: c.hidden_size,
            eps: c.rms_norm_eps,
        }))
    }

    #[cfg(feature = "cuda")]
    fn fuse_input(&self, x: &Tensor, h_hc: &Tensor) -> Result<Tensor> {
        let t = x.dim(0)?;
        let e = self.fc_embedding.forward(&self.pre_fc_norm_embedding.forward(x)?)?;
        let h_norm = self.pre_fc_norm_hidden.forward(h_hc)?;
        let h_proj = self
            .fc_hidden
            .forward(&h_norm.reshape((t * self.hc_count, self.hidden))?)?
            .reshape((t, self.hc_count, self.hidden))?;
        Ok(h_proj.broadcast_add(&e.unsqueeze(1)?)?.reshape((t, self.hc_count * self.hidden))?)
    }

    /// Populates MTP's dedicated 1-layer KV/index slab + `mtp_tail` on CUDA for `T >= 1` tokens.
    /// Returns `(mtp_hc_out [T, hc*hidden], mtp_last [T, hidden])` when `with_last` is true.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_cuda(
        &self,
        x: &Tensor,
        h_hc: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cs: &mut crate::cuda::state::CudaState,
        ops: &dyn Ops,
        with_last: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let t = x.dim(0)?;
        let mut h = self.fuse_input(x, h_hc)?;
        let (input, back) = self.mix_in.forward(&h)?;
        let proj = input.matmul(&self.attn.qkv_search_proj.t()?)?;
        let y = crate::cuda::attn_forward_mtp_state(
            &proj,
            cos,
            sin,
            self.attn.q_norm.scale(),
            self.attn.k_norm.scale(),
            self.attn.search_q_norm.scale(),
            self.attn.search_k_norm.scale(),
            cs,
            self.attn.heads,
            self.attn.kv_heads,
            self.attn.dim,
            self.attn.search_heads,
            self.attn.search_dim,
            self.attn.limit,
            self.attn.group,
            self.attn.q_norm.eps(),
        )?;
        let y = self.attn.out.forward(&y)?;
        h = add_back(&h, &y, &back.expect("mtp layer feeds back"))?;
        let (input, back) = self.moe_in.forward(&h)?;
        let y = self.moe.forward(&input, ops)?;
        h = add_back(&h, &y, &back.expect("mtp layer feeds back"))?;
        cs.mtp_kv_len += t;
        let last = if with_last { Some(self.last_mix.forward(&h)?.0) } else { None };
        Ok((h, last))
    }
}

// ---------------------------------------------------------------- model

pub struct Model {
    pub config: TextConfig,
    embed: Tensor,
    layers: Vec<Layer>,
    last_mix: StreamMix,
    head: Linear,
    mtp: Option<MtpHead>,
    ops: Arc<dyn Ops>,
    device: Device,
    dtype: DType,
    inv_freq: Vec<(usize, f32)>,
}

impl Model {
    pub fn load(config: &Config, w: &Weights, ops: Arc<dyn Ops>) -> Result<Self> {
        let c = &config.text_config;
        let root = "model.language_model";
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for (i, kind) in c.layer_types.iter().enumerate() {
            let name = format!("{root}.layers.{i}");
            layers.push(Layer {
                ngram: if c.ple_layer_ids.contains(&(i + 1)) { Some(Ngram::load(w, &format!("{name}.ple"), c)?) } else { None },
                mix_in: StreamMix::load(w, &format!("{name}.attn_hyper_connection"), c, true)?,
                mixer: match kind.as_str() {
                    "linear_attention" => Mixer::Recurrent(Recurrent::load(w, &format!("{name}.linear_attn"), c)?),
                    _ => Mixer::Attention(Attention::load(w, &format!("{name}.self_attn"), c)?),
                },
                moe_in: StreamMix::load(w, &format!("{name}.mlp_hyper_connection"), c, true)?,
                moe: Moe::load(w, &format!("{name}.mlp"), c)?,
            });
        }
        ensure!(layers.iter().filter(|l| l.ngram.is_some()).count() <= 1, "only one n-gram layer is implemented");
        let rotary = (c.head_dim as f64 * c.rope_parameters.partial_rotary_factor) as usize;
        let (base, section) = (c.rope_parameters.rope_theta as f32, c.rope_parameters.mrope_section);
        let inv_freq = (0..rotary / 2)
            .map(|i| {
                let axis = if i % 3 != 0 && i < section[i % 3] * 3 { i % 3 } else { 0 };
                (axis, 1.0 / base.powf((2 * i) as f32 / rotary as f32))
            })
            .collect();
        let mtp = MtpHead::load(w, c)?;
        Ok(Self {
            embed: w.get(&format!("{root}.embed_tokens.weight"))?,
            layers,
            last_mix: StreamMix::load(w, &format!("{root}.hyper_connection_mixer"), c, false)?,
            head: Linear::load(w, "lm_head", false)?,
            mtp,
            ops,
            device: w.device.clone(),
            dtype: w.dtype,
            inv_freq,
            config: c.clone(),
        })
    }

    /// Whether this checkpoint includes the native Qwen4 MTP draft head.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Configured MTP speculative draft depth `K` (`ENGINE_MTP_K`, default 3 when MTP weights are present, 0 disables).
    pub fn mtp_k(&self) -> usize {
        if self.mtp.is_none() {
            return 0;
        }
        match std::env::var("ENGINE_MTP_K") {
            Ok(v) => v.trim().parse::<usize>().unwrap_or(3).min(7),
            Err(_) => 3,
        }
    }

    /// The state before anything has been read.
    pub fn start(&self) -> Result<State> {
        let default_cap = if self.config.vocab_size > 10_000 { 32_768 } else { 4_096 };
        self.start_with_cap(default_cap)
    }

    /// The state before anything has been read, with an explicit static KV slab capacity on CUDA.
    pub fn start_with_cap(&self, cap: usize) -> Result<State> {
        let c = &self.config;
        #[cfg(feature = "cuda")]
        if let Device::Cuda(cuda_dev) = &self.device
            && self.ops.use_fused_attn()
            && self.ops.use_fused_gdn()
            && matches!(self.dtype, DType::F32 | DType::BF16)
            && c.linear_key_head_dim <= 128
            && c.head_dim <= 256
            && c.indexer_head_dim <= 256
        {
            use crate::cuda::state::{CudaState, CudaStateLayout, LayerKind};
            let (mut r_i, mut a_i) = (0usize, 0usize);
            let mut layer_kinds = Vec::with_capacity(self.layers.len());
            for l in &self.layers {
                match &l.mixer {
                    Mixer::Recurrent(_) => {
                        layer_kinds.push(LayerKind::Recurrent(r_i));
                        r_i += 1;
                    }
                    Mixer::Attention(_) => {
                        layer_kinds.push(LayerKind::Attention(a_i));
                        a_i += 1;
                    }
                }
            }
            let rec_qkv_dim = 2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim;
            let ngram_shape = self
                .layers
                .iter()
                .any(|l| l.ngram.is_some())
                .then_some(((c.ple_conv_kernel_size - 1) * c.ngram_size, c.hc_count * c.hidden_size));
            let layout = Arc::new(CudaStateLayout::new(
                layer_kinds,
                self.dtype,
                cap,
                c.hidden_size,
                c.hc_count,
                c.linear_num_value_heads,
                c.linear_key_head_dim,
                c.linear_value_head_dim,
                rec_qkv_dim,
                c.linear_conv_kernel_dim - 1,
                c.num_key_value_heads,
                c.head_dim,
                c.indexer_head_dim,
                2 * self.inv_freq.len(),
                c.indexer_compress_ratio,
                ngram_shape,
                self.mtp.is_some(),
            )?);
            let cs = CudaState::new(cuda_dev, layout)?;
            return Ok(State {
                layers: vec![],
                ngram_conv: None,
                cuda: Some(cs),
                last: [c.eos_token_id; 2],
                tokens: 0,
            });
        }
        let _ = cap;
        let zeros = |a: usize, b: usize| Tensor::zeros((a, b), self.dtype, &self.device);
        let mut layers = vec![];
        for l in &self.layers {
            layers.push(match &l.mixer {
                Mixer::Recurrent(r) => LayerState::Recurrent {
                    memory: Tensor::zeros((r.heads, r.kd, r.vd), DType::F32, &self.device)?,
                    conv: zeros(c.linear_conv_kernel_dim - 1, r.channels())?,
                },
                Mixer::Attention(a) => LayerState::Attention {
                    keys: Rows::new(a.kv_heads * a.dim, self.dtype, &self.device)?,
                    values: Rows::new(a.kv_heads * a.dim, self.dtype, &self.device)?,
                    index: Rows::new(a.search_dim, DType::F32, &self.device)?,
                    tail: zeros(0, a.search_dim + 4 * self.inv_freq.len())?,
                },
            });
        }
        let ngram = self.layers.iter().any(|l| l.ngram.is_some());
        let history = (c.ple_conv_kernel_size - 1) * c.ngram_size;
        Ok(State {
            layers,
            ngram_conv: if ngram { Some(zeros(history, c.hc_count * c.hidden_size)?) } else { None },
            #[cfg(feature = "cuda")]
            cuda: None,
            last: [c.eos_token_id; 2],
            tokens: 0,
        })
    }

    pub fn embed(&self, ids: &[u32]) -> Result<Tensor> {
        Ok(self.embed.index_select(&Tensor::new(ids, &self.device)?, 0)?)
    }

    /// Time, height and width take turns along the rotary dimensions.
    fn rotation(&self, pos: &Positions) -> Result<(Tensor, Tensor)> {
        let (half, t) = (self.inv_freq.len(), pos[0].len());
        let (mut cos, mut sin) = (Vec::with_capacity(t * half * 2), Vec::with_capacity(t * half * 2));
        for ((&pt, &ph), &pw) in pos[0].iter().zip(&pos[1]).zip(&pos[2]) {
            let p = [pt as f32, ph as f32, pw as f32];
            let base = cos.len();
            for &(axis, freq) in &self.inv_freq {
                let (s, c) = (p[axis] * freq).sin_cos();
                cos.push(c);
                sin.push(s);
            }
            cos.extend_from_within(base..);
            sin.extend_from_within(base..);
        }
        let make = |v: Vec<f32>| -> Result<Tensor> { Ok(Tensor::from_vec(v, (t, 2 * half), &self.device)?.to_dtype(self.dtype)?) };
        Ok((make(cos)?, make(sin)?))
    }

    /// Reads more input into `state` and returns the final hidden values, `[tokens, hidden]`. `x` is the input
    /// embeddings; `ids` are the matching token ids (the placeholder id for image tokens).
    pub fn read(&self, x: &Tensor, ids: &[u32], pos: &Positions, state: &mut State, trace: Option<&mut Trace>) -> Result<Tensor> {
        self.run(x, ids, pos, state, trace, None, None, false)
    }

    /// Like `read`, additionally keeping the native MTP 1-layer KV cache and `pending_h` in sync when MTP is active.
    pub(crate) fn read_for_session(&self, x: &Tensor, ids: &[u32], pos: &Positions, state: &mut State, trace: Option<&mut Trace>) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        let sync_mtp = self.mtp.is_some() && self.mtp_k() > 0;
        #[cfg(not(feature = "cuda"))]
        let sync_mtp = false;
        self.run(x, ids, pos, state, trace, None, None, sync_mtp)
    }

    /// `read`, with every layer after the first given `given["layers.N"]` in place of what the layer before it made.
    /// Given the official code's own values there, each layer is tried by itself, and a difference in one layer does
    /// not travel into the next.
    pub fn read_alone(&self, x: &Tensor, ids: &[u32], pos: &Positions, state: &mut State, given: &Trace, trace: &mut Trace) -> Result<Tensor> {
        self.run(x, ids, pos, state, Some(trace), Some(given), None, false)
    }

    /// `read`, adding to `spent` the seconds each kind of part took. A GPU is handed work and carries on; only reading
    /// a value back waits for it. So one value is read back after every part, which costs a little each time.
    pub fn read_timed(&self, x: &Tensor, ids: &[u32], pos: &Positions, state: &mut State, spent: &mut BTreeMap<&'static str, f64>) -> Result<Tensor> {
        self.run(x, ids, pos, state, None, None, Some(spent), false)
    }

    #[cfg(feature = "cuda")]
    pub fn can_use_cuda_graph(&self) -> bool {
        if std::env::var("ENGINE_NO_GRAPH").as_deref() == Ok("1") {
            return false;
        }
        if !self.device.is_cuda()
            || !self.ops.use_fused_attn()
            || !self.ops.use_fused_gdn()
            || !self.ops.use_fused_moe()
            || !matches!(self.dtype, DType::F32 | DType::BF16)
            || self.head.has_bias()
        {
            return false;
        }
        self.layers.iter().all(|l| {
            let ngram_ok = l.ngram.as_ref().is_none_or(|n| !n.key.has_bias() && !n.value.has_bias());
            let mixer_ok = match &l.mixer {
                Mixer::Recurrent(r) => !r.out.has_bias() && r.kd <= 128,
                Mixer::Attention(a) => {
                    !a.out.has_bias()
                        && a.dim <= 256
                        && a.search_dim <= 256
                        && a.group > 0
                        && a.limit >= a.group
                        && a.limit.is_multiple_of(a.group)
                        && a.kv_heads > 0
                        && a.heads.is_multiple_of(a.kv_heads)
                        && a.heads / a.kv_heads <= 32
                }
            };
            let moe_ok = !l.moe.router_and_sg.has_bias() && l.moe.shared_matches_moe;
            ngram_ok && mixer_ok && moe_ok
        })
    }

    #[cfg(feature = "cuda")]
    pub fn can_use_cuda_mtp(&self) -> bool {
        let k = self.mtp_k();
        if k == 0 || !self.can_use_cuda_graph() {
            return false;
        }
        let Some(mtp) = &self.mtp else { return false; };
        let v_tokens = k + 1;
        let ngram_keep = (self.config.ple_conv_kernel_size.saturating_sub(1)) * self.config.ngram_size;
        let a = &mtp.attn;
        let max_inner = self
            .layers
            .iter()
            .filter_map(|l| l.moe.experts.down.dim(2).ok())
            .chain(mtp.moe.experts.down.dim(2).ok())
            .fold(0usize, usize::max);
        let max_topk = self
            .layers
            .iter()
            .map(|l| l.moe.top_k)
            .fold(mtp.moe.top_k, usize::max);
        !mtp.fc_embedding.has_bias()
            && !mtp.fc_hidden.has_bias()
            && !a.out.has_bias()
            && a.dim <= 256
            && a.search_dim <= 256
            && a.group > 0
            && a.limit >= a.group
            && a.limit.is_multiple_of(a.group)
            && a.kv_heads > 0
            && a.heads.is_multiple_of(a.kv_heads)
            && a.heads / a.kv_heads <= 32
            && !mtp.moe.router_and_sg.has_bias()
            && mtp.moe.shared_matches_moe
            && max_topk <= 32
            && self.config.linear_conv_kernel_dim.saturating_sub(1) <= 8
            && ngram_keep <= 16
            && v_tokens * self.config.hidden_size.max(max_inner) * self.dtype.size_in_bytes() <= 48 * 1024
    }

    #[cfg(feature = "cuda")]
    fn build_decode_plan_spec(&self) -> Result<crate::cuda::graph::DecodePlanSpec> {
        use crate::cuda::graph::*;
        let sm = |s: &StreamMix| StreamMixSpec {
            norm_scale: s.norm.scale().clone(),
            down_and_back: s.down_and_back.clone(),
            up: s.up.clone(),
            lowrank: s.lowrank,
            has_back: s.has_back,
            streams: s.streams,
            eps: s.norm.eps(),
        };
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let ngram = l.ngram.as_ref().map(|n| NgramSpec {
                key_w: n.key.weight().clone(),
                val_w: n.value.weight().clone(),
                key_scale: n.key_norm.scale().clone(),
                query_scale: n.query_norm.scale().clone(),
                conv_scale: n.conv_norm.scale().clone(),
                conv_w: n.conv.clone(),
                ngram_in: n.width * n.sizes.len(),
                streams: n.streams,
                dilation: n.dilation,
                eps: n.key_norm.eps(),
            });
            let mixer = match &l.mixer {
                Mixer::Recurrent(r) => MixerSpec::Recurrent(RecurrentSpec {
                    in_proj_all: r.in_proj_all.clone(),
                    out_w: r.out.weight().clone(),
                    conv_w: r.conv.clone(),
                    decay: r.decay.clone(),
                    dt_bias: r.dt_bias.clone(),
                    norm: r.norm.clone(),
                    key_heads: r.key_heads,
                    heads: r.heads,
                    kd: r.kd,
                    vd: r.vd,
                    eps: r.eps,
                }),
                Mixer::Attention(a) => MixerSpec::Attention(AttentionSpec {
                    qkv_search_proj: a.qkv_search_proj.clone(),
                    out_w: a.out.weight().clone(),
                    q_scale: a.q_norm.scale().clone(),
                    k_scale: a.k_norm.scale().clone(),
                    sq_scale: a.search_q_norm.scale().clone(),
                    sk_scale: a.search_k_norm.scale().clone(),
                    heads: a.heads,
                    kv_heads: a.kv_heads,
                    dim: a.dim,
                    search_heads: a.search_heads,
                    search_dim: a.search_dim,
                    limit: a.limit,
                    group: a.group,
                    eps: a.q_norm.eps(),
                }),
            };
            let moe = MoeSpec {
                router_and_sg_w: l.moe.router_and_sg.weight().clone(),
                gate_up: l.moe.experts.gate_up.clone(),
                down: l.moe.experts.down.clone(),
                shared_gate_up: l.moe.shared_gate_up.clone(),
                shared_down: l.moe.shared_down.clone(),
                num_experts: l.moe.num_experts,
                top_k: l.moe.top_k,
                inner: l.moe.experts.down.dim(2)?,
            };
            layers.push(LayerSpec {
                ngram,
                mix_in: sm(&l.mix_in),
                mixer,
                moe_in: sm(&l.moe_in),
                moe,
            });
        }
        Ok(DecodePlanSpec {
            dtype: self.dtype,
            hidden: self.config.hidden_size,
            hc_count: self.config.hc_count,
            vocab_size: self.config.vocab_size,
            rotary: 2 * self.inv_freq.len(),
            inv_freq: self.inv_freq.clone(),
            embed: self.embed.clone(),
            layers,
            last_mix: sm(&self.last_mix),
            lm_head_w: self.head.weight().clone(),
        })
    }

    #[cfg(feature = "cuda")]
    fn build_mtp_plan_spec(&self) -> Result<crate::cuda::mtp::MtpPlanSpec> {
        use crate::cuda::graph::{AttentionSpec, MoeSpec, StreamMixSpec};
        use crate::cuda::mtp::MtpPlanSpec;
        let mtp = self.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("Model has no MTP head"))?;
        let sm = |s: &StreamMix| StreamMixSpec {
            norm_scale: s.norm.scale().clone(),
            down_and_back: s.down_and_back.clone(),
            up: s.up.clone(),
            lowrank: s.lowrank,
            has_back: s.has_back,
            streams: s.streams,
            eps: s.norm.eps(),
        };
        let a = &mtp.attn;
        Ok(MtpPlanSpec {
            pre_fc_norm_emb_scale: mtp.pre_fc_norm_embedding.scale().clone(),
            pre_fc_norm_hid_scale: mtp.pre_fc_norm_hidden.scale().clone(),
            fc_embedding_w: mtp.fc_embedding.weight().clone(),
            fc_hidden_w: mtp.fc_hidden.weight().clone(),
            mix_in: sm(&mtp.mix_in),
            attn: AttentionSpec {
                qkv_search_proj: a.qkv_search_proj.clone(),
                out_w: a.out.weight().clone(),
                q_scale: a.q_norm.scale().clone(),
                k_scale: a.k_norm.scale().clone(),
                sq_scale: a.search_q_norm.scale().clone(),
                sk_scale: a.search_k_norm.scale().clone(),
                heads: a.heads,
                kv_heads: a.kv_heads,
                dim: a.dim,
                search_heads: a.search_heads,
                search_dim: a.search_dim,
                limit: a.limit,
                group: a.group,
                eps: a.q_norm.eps(),
            },
            moe_in: sm(&mtp.moe_in),
            moe: MoeSpec {
                router_and_sg_w: mtp.moe.router_and_sg.weight().clone(),
                gate_up: mtp.moe.experts.gate_up.clone(),
                down: mtp.moe.experts.down.clone(),
                shared_gate_up: mtp.moe.shared_gate_up.clone(),
                shared_down: mtp.moe.shared_down.clone(),
                num_experts: mtp.moe.num_experts,
                top_k: mtp.moe.top_k,
                inner: mtp.moe.experts.down.dim(2)?,
            },
            last_mix: sm(&mtp.last_mix),
            eps: mtp.eps,
        })
    }

    #[cfg(feature = "cuda")]
    fn ensure_decode_plan(&self, cs: &mut crate::cuda::state::CudaState) -> Result<()> {
        if cs.decode_plan.as_ref().is_some_and(|p| p.matches_state(cs)) {
            return Ok(());
        }
        let spec = self.build_decode_plan_spec()?;
        let plan = crate::cuda::graph::CudaDecodePlan::build(&spec, cs)?;
        cs.decode_plan = Some(Box::new(plan));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn ensure_mtp_plan(&self, cs: &mut crate::cuda::state::CudaState, k_draft: usize) -> Result<()> {
        if cs.mtp_plan.as_ref().is_some_and(|p| p.matches_state(cs, k_draft)) {
            return Ok(());
        }
        let spec = self.build_decode_plan_spec()?;
        let mtp_spec = self.build_mtp_plan_spec()?;
        let plan = crate::cuda::mtp::CudaMtpPlan::build(&spec, &mtp_spec, cs, k_draft)?;
        cs.mtp_plan = Some(Box::new(plan));
        Ok(())
    }

    /// Runs one full native MTP `K`-draft + `V = K + 1` single-pass verify + zero-weight-read rollback + MTP catch-up cycle.
    #[cfg(feature = "cuda")]
    pub(crate) fn spec_decode_step(
        &self,
        cur_tok: u32,
        pos0: u32,
        state: &mut State,
        force_accept: Option<usize>,
    ) -> Result<crate::cuda::mtp::SpecBatchResult> {
        let k_draft = self.mtp_k();
        let cs = state.cuda.as_mut().ok_or_else(|| anyhow::anyhow!("spec_decode_step requires CudaState"))?;
        self.ensure_mtp_plan(cs, k_draft)?;
        let ngram_opt = self.layers.iter().find_map(|l| l.ngram.as_ref());
        let dtype = self.dtype;
        let last2 = state.last;
        let mut plan = cs.mtp_plan.take().expect("mtp_plan built");
        let res = plan.spec_step(
            cs,
            cur_tok,
            pos0,
            last2,
            |ids, l2, dst| {
                if let Some(n) = ngram_opt {
                    n.gather_batch_bytes(ids, l2, dtype, dst)?;
                }
                Ok(())
            },
            force_accept,
        );
        cs.mtp_plan = Some(plan);
        res
    }

    /// Rewinds `state.cuda` back to `base_kv_len + prefix_steps` inside the active speculative window.
    #[cfg(feature = "cuda")]
    pub(crate) fn rewind_mtp_prefix(&self, state: &mut State, base_kv_len: usize, prefix_steps: usize) -> Result<()> {
        let cs = state.cuda.as_mut().ok_or_else(|| anyhow::anyhow!("rewind_mtp_prefix requires CudaState"))?;
        let mut plan = cs.mtp_plan.take().ok_or_else(|| anyhow::anyhow!("missing mtp_plan for rewind"))?;
        let res = plan.rewind_active_to_prefix(cs, base_kv_len, prefix_steps);
        cs.mtp_plan = Some(plan);
        res
    }

    /// Incrementally materializes deferred snapshots from the active speculative window into `pool`.
    #[cfg(feature = "cuda")]
    pub(crate) fn materialize_mtp_snapshots(
        &self,
        state: &mut State,
        pool: &mut crate::cuda::state::CudaSnapshotPool,
        base_kv_len: usize,
        pending: &[(usize, usize)],
    ) -> Result<()> {
        let cs = state.cuda.as_mut().ok_or_else(|| anyhow::anyhow!("materialize_mtp_snapshots requires CudaState"))?;
        let plan = cs.mtp_plan.as_mut().ok_or_else(|| anyhow::anyhow!("missing mtp_plan for materialize"))?;
        plan.materialize_deferred_snapshots(pool, base_kv_len, pending)
    }

    /// Eager reference 1-step MTP forward (for `tests/cuda_p2.rs` parity checks against `draft_exec`).
    #[cfg(feature = "cuda")]
    pub fn mtp_reference_step(&self, tok_id: u32, pos: u32, h_hc: &Tensor, state: &mut State) -> Result<(Tensor, Tensor)> {
        let mtp = self.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("Model has no MTP head"))?;
        let cs = state.cuda.as_mut().ok_or_else(|| anyhow::anyhow!("mtp_reference_step requires CudaState"))?;
        let x = self.embed(&[tok_id])?;
        let (cos, sin) = self.rotation(&text_positions(pos, 1))?;
        let (hc_out, last) = mtp.forward_cuda(&x, h_hc, &cos, &sin, cs, self.ops.as_ref(), true)?;
        let logits = self.logits(&last.expect("with_last"))?;
        Ok((hc_out, logits))
    }

    /// Zero-allocation single-graph decode + greedy argmax for `Session::write(Pick::Best)`.
    /// Reads `token_id` at text `pos`, updates `state` + `active_buf.last_hidden`, and returns the next greedy token.
    #[cfg(feature = "cuda")]
    pub(crate) fn decode_step_and_pick(&self, token_id: u32, pos: u32, state: &mut State) -> Result<u32> {
        let cs = state.cuda.as_mut().ok_or_else(|| anyhow::anyhow!("decode_step_and_pick requires CudaState"))?;
        cs.check_capacity(1)?;
        let mut ngram_buf = Vec::new();
        let ngram_bytes = if let Some(n) = self.layers.iter().find_map(|l| l.ngram.as_ref()) {
            n.gather_1tok_bytes(token_id, state.last, self.dtype, &mut ngram_buf)?;
            Some(ngram_buf.as_slice())
        } else {
            None
        };
        self.ensure_decode_plan(cs)?;
        let past_len = cs.kv_len;
        let next_tok = cs
            .decode_plan
            .as_mut()
            .expect("decode_plan built")
            .launch_step_and_pick(token_id, [pos, pos, pos], past_len, ngram_bytes)?;
        cs.kv_len += 1;
        state.last = [state.last[1], token_id];
        state.tokens += 1;
        Ok(next_tok)
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        x: &Tensor,
        ids: &[u32],
        pos: &Positions,
        state: &mut State,
        mut trace: Option<&mut Trace>,
        given: Option<&Trace>,
        mut spent: Option<&mut BTreeMap<&'static str, f64>>,
        sync_mtp: bool,
    ) -> Result<Tensor> {
        let t = ids.len();
        ensure!(t > 0 && x.dim(0)? == t && pos.iter().all(|p| p.len() == t), "ids, positions and embeddings must line up");
        #[cfg(not(feature = "cuda"))]
        let _ = sync_mtp;
        #[cfg(feature = "cuda")]
        if t == 1 && !sync_mtp && trace.is_none() && given.is_none() && spent.is_none() && self.can_use_cuda_graph()
            && let Some(cs) = state.cuda.as_mut()
        {
            cs.check_capacity(1)?;
            let mut ngram_buf = Vec::new();
            let ngram_bytes = if let Some(n) = self.layers.iter().find_map(|l| l.ngram.as_ref()) {
                n.gather_1tok_bytes(ids[0], state.last, self.dtype, &mut ngram_buf)?;
                Some(ngram_buf.as_slice())
            } else {
                None
            };
            self.ensure_decode_plan(cs)?;
            let past_len = cs.kv_len;
            cs.decode_plan
                .as_mut()
                .expect("decode_plan built")
                .launch_step(x, [pos[0][0], pos[1][0], pos[2][0]], past_len, ngram_bytes)?;
            cs.kv_len += 1;
            state.last = [state.last[1], ids[0]];
            state.tokens += 1;
            return cs.get_last_hidden();
        }
        let (timed, mut since) = (spent.is_some(), std::time::Instant::now());
        let mut note = |name: &'static str, layer: Option<usize>, v: &Tensor| -> Result<()> {
            if let Some(tr) = trace.as_deref_mut() {
                tr.insert(layer.map_or(name.to_string(), |i| format!("layers.{i}.{name}")), v.clone());
            }
            if let Some(sp) = spent.as_deref_mut() {
                v.flatten_all()?.narrow(0, 0, 1)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                *sp.entry(name).or_default() += since.elapsed().as_secs_f64();
                since = std::time::Instant::now();
            }
            Ok(())
        };
        let ops = self.ops.as_ref();
        #[cfg(feature = "cuda")]
        if let Some(cs) = state.cuda.as_mut() {
            cs.check_capacity(t)?;
            let (cos, sin) = self.rotation(pos)?;
            let mut h = x.repeat((1, self.config.hc_count))?;
            if timed {
                note("start", None, &h)?;
            }
            let (mut rec_idx, mut attn_idx) = (0usize, 0usize);
            for (i, layer) in self.layers.iter().enumerate() {
                if let Some(before) = given.filter(|_| i > 0).and_then(|g| g.get(&format!("layers.{}", i - 1))) {
                    h = before.to_device(&self.device)?.to_dtype(self.dtype)?.reshape(h.dims())?;
                }
                if let Some(n) = &layer.ngram {
                    let y = n.forward_cuda(&h, ids, state.last, cs)?;
                    note("ple", Some(i), &y)?;
                    h = (h + y)?;
                }
                let (input, back) = layer.mix_in.forward(&h)?;
                note("attn_mix", Some(i), &input)?;
                let (y, kind) = match &layer.mixer {
                    Mixer::Recurrent(r) => {
                        let y = r.forward_cuda(&input, cs, rec_idx)?;
                        rec_idx += 1;
                        (y, "recurrent")
                    }
                    Mixer::Attention(a) => {
                        let y = a.forward_cuda(&input, &cos, &sin, cs, attn_idx)?;
                        attn_idx += 1;
                        (y, "attention")
                    }
                };
                note(if timed { kind } else { "mixer" }, Some(i), &y)?;
                h = add_back(&h, &y, &back.expect("layers feed back"))?;
                if timed {
                    note("add_back", Some(i), &h)?;
                }
                let (input, back) = layer.moe_in.forward(&h)?;
                if timed {
                    note("moe_in", Some(i), &input)?;
                }
                let y = layer.moe.forward(&input, ops)?;
                note("mlp", Some(i), &y)?;
                h = add_back(&h, &y, &back.expect("layers feed back"))?;
                note(if timed { "add_back" } else { "layer" }, Some(i), &h)?;
            }
            cs.kv_len += t;
            if sync_mtp && cs.layout.has_mtp && given.is_none() && cs.mtp_kv_len + t == cs.kv_len
                && let Some(mtp) = &self.mtp
            {
                let prev_h = cs.get_pending_h()?;
                let mtp_h = if t == 1 {
                    prev_h
                } else {
                    Tensor::cat(&[&prev_h, &h.narrow(0, 0, t - 1)?], 0)?
                };
                mtp.forward_cuda(x, &mtp_h, &cos, &sin, cs, ops, false)?;
                cs.set_pending_h(&h.narrow(0, t - 1, 1)?)?;
            } else if cs.layout.has_mtp {
                cs.set_pending_h(&h.narrow(0, t - 1, 1)?)?;
            }
            state.last = if t >= 2 { [ids[t - 2], ids[t - 1]] } else { [state.last[1], ids[0]] };
            state.tokens += t;
            let out = self.last_mix.forward(&h)?.0;
            note("final", None, &out)?;
            return Ok(out);
        }
        let (cos, sin) = self.rotation(pos)?;
        let mut h = x.repeat((1, self.config.hc_count))?;
        if timed {
            note("start", None, &h)?;
        }
        for (i, (layer, mem)) in self.layers.iter().zip(&mut state.layers).enumerate() {
            if let Some(before) = given.filter(|_| i > 0).and_then(|g| g.get(&format!("layers.{}", i - 1))) {
                h = before.to_device(&self.device)?.to_dtype(self.dtype)?.reshape(h.dims())?;
            }
            if let (Some(n), Some(past)) = (&layer.ngram, &mut state.ngram_conv) {
                let y = n.forward(&h, ids, state.last, past)?;
                note("ple", Some(i), &y)?;
                h = (h + y)?;
            }
            let (input, back) = layer.mix_in.forward(&h)?;
            note("attn_mix", Some(i), &input)?;
            let (y, kind) = match (&layer.mixer, mem) {
                (Mixer::Recurrent(r), LayerState::Recurrent { memory, conv }) => (r.forward(&input, memory, conv, ops)?, "recurrent"),
                (Mixer::Attention(a), LayerState::Attention { keys, values, index, tail }) => {
                    (a.forward(&input, &cos, &sin, keys, values, index, tail, ops)?, "attention")
                }
                _ => unreachable!("state built for a different model"),
            };
            // Under its one name for comparing with the official code, and by its kind for the time it took.
            note(if timed { kind } else { "mixer" }, Some(i), &y)?;
            h = add_back(&h, &y, &back.expect("layers feed back"))?;
            if timed {
                note("add_back", Some(i), &h)?;
            }
            let (input, back) = layer.moe_in.forward(&h)?;
            if timed {
                note("moe_in", Some(i), &input)?;
            }
            let y = layer.moe.forward(&input, ops)?;
            note("mlp", Some(i), &y)?;
            h = add_back(&h, &y, &back.expect("layers feed back"))?;
            note(if timed { "add_back" } else { "layer" }, Some(i), &h)?;
        }
        state.last = if t >= 2 { [ids[t - 2], ids[t - 1]] } else { [state.last[1], ids[0]] };
        state.tokens += t;
        let out = self.last_mix.forward(&h)?.0;
        note("final", None, &out)?;
        Ok(out)
    }

    /// How many layers there are of each kind: with a recurrent mixer, with attention, and with an n-gram embedding.
    pub fn kinds(&self) -> [usize; 3] {
        [
            self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Recurrent(_))).count(),
            self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Attention(_))).count(),
            self.layers.iter().filter(|l| l.ngram.is_some()).count(),
        ]
    }

    /// Scores for the next token, `[tokens, vocab]`.
    pub fn logits(&self, hidden: &Tensor) -> Result<Tensor> {
        self.head.forward(hidden)
    }
}

/// Positions for plain text starting at `from`.
pub fn text_positions(from: u32, n: usize) -> Positions {
    let p: Vec<u32> = (from..from + n as u32).collect();
    [p.clone(), p.clone(), p]
}
