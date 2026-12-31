//! Qwen4's text model, and the state a session carries from one piece of input to the next.

use crate::config::{Config, TextConfig};
use crate::nn::*;
use crate::ops::{DeltaInput, Experts, Ops};
use crate::weights::{MappedTensor, Weights};
use anyhow::{Result, ensure};
use candle_core::{D, DType, Device, IndexOp, Tensor};
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

static MTP_K_ENV: OnceLock<usize> = OnceLock::new();
#[cfg(feature = "cuda")]
static NO_GRAPH_ENV: OnceLock<bool> = OnceLock::new();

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
    /// Deep-copies all non-CUDA tensors (including `Rows::data`) so cloned template states never
    /// share mutable KV storage across concurrent sessions on CPU/Metal.
    pub(crate) fn deep_clone_non_cuda(&self) -> Result<Self> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            match l {
                LayerState::Recurrent { memory, conv } => layers.push(LayerState::Recurrent {
                    memory: memory.copy()?,
                    conv: conv.copy()?,
                }),
                LayerState::Attention { keys, values, index, tail } => layers.push(LayerState::Attention {
                    keys: Rows { data: keys.data.copy()?, len: keys.len },
                    values: Rows { data: values.data.copy()?, len: values.len },
                    index: Rows { data: index.data.copy()?, len: index.len },
                    tail: tail.copy()?,
                }),
            }
        }
        Ok(Self {
            layers,
            ngram_conv: self.ngram_conv.as_ref().map(|t| t.copy()).transpose()?,
            #[cfg(feature = "cuda")]
            cuda: None,
            last: self.last,
            tokens: self.tokens,
        })
    }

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
        let (down_and_back, lowrank) = if w.is_packed() {
            let db = w.get(&format!("{name}.down_and_back"))?;
            let lr = if back { db.dim(0)? - c.hc_count } else { db.dim(0)? };
            (db, lr)
        } else {
            let down = w.get(&format!("{name}.input_mix_weight_down.weight"))?;
            let lowrank = down.dim(0)?;
            let down_and_back = if back {
                let b = w.get(&format!("{name}.block_inject_weight.weight"))?;
                Tensor::cat(&[&down, &b], 0)?
            } else {
                down
            };
            (down_and_back, lowrank)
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

    #[cfg(feature = "cuda")]
    fn to_spec(&self) -> crate::cuda::graph::StreamMixSpec {
        crate::cuda::graph::StreamMixSpec {
            norm_scale: self.norm.scale().clone(),
            down_and_back: self.down_and_back.clone(),
            up: self.up.clone(),
            lowrank: self.lowrank,
            has_back: self.has_back,
            streams: self.streams,
            eps: self.norm.eps(),
        }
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
    /// Native `[hidden, heads * vd]` output projection weight.
    out_w: Tensor,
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
        let (in_proj_all, decay, dt_bias, norm) = if w.is_packed() {
            (
                w.get(&format!("{name}.in_proj_all"))?,
                w.get(&format!("{name}.decay_f32"))?,
                w.get(&format!("{name}.dt_bias_f32"))?,
                w.get(&format!("{name}.norm.weight_f32"))?,
            )
        } else {
            let f32_of = |n: &str| -> Result<Tensor> { Ok(w.raw(&format!("{name}.{n}"), &w.device)?.to_dtype(DType::F32)?) };
            let qkv_w = w.get(&format!("{name}.in_proj_qkv.weight"))?;
            let z_w = w.get(&format!("{name}.in_proj_z.weight"))?;
            let a_w = w.get(&format!("{name}.in_proj_a.weight"))?;
            let b_w = w.get(&format!("{name}.in_proj_b.weight"))?;
            (
                Tensor::cat(&[&qkv_w, &z_w, &a_w, &b_w], 0)?,
                f32_of("A_log")?.exp()?,
                f32_of("dt_bias")?,
                f32_of("norm.weight")?,
            )
        };
        Ok(Self {
            in_proj_all,
            out_w: w.get(&format!("{name}.out_proj.weight"))?,
            conv: conv_weight(w, &format!("{name}.conv1d"))?,
            decay,
            dt_bias,
            norm,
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
        Ok((y * gate)?.flatten_from(1)?.to_dtype(x.dtype())?.matmul(&self.out_w.t()?)?)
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
        Ok(gated.matmul(&self.out_w.t()?)?)
    }
}

struct Attention {
    /// Packed native `[q_dim + 2*kv_dim + search_dim_total, hidden]` weight (`q_proj`, `k_proj`, `v_proj`, `index_qk_proj`).
    qkv_search_proj: Tensor,
    /// Native `[hidden, heads * dim]` output projection weight.
    out_w: Tensor,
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
        let norm = |n: &str| RmsNorm::load(w, &format!("{name}.{n}"), 1, c.rms_norm_eps);
        let qkv_search_proj = if w.is_packed() {
            w.get(&format!("{name}.qkv_search_proj"))?
        } else {
            let q_w = w.get(&format!("{name}.q_proj.weight"))?;
            let k_w = w.get(&format!("{name}.k_proj.weight"))?;
            let v_w = w.get(&format!("{name}.v_proj.weight"))?;
            let s_w = w.get(&format!("{name}.indexer.index_qk_proj.weight"))?;
            Tensor::cat(&[&q_w, &k_w, &v_w, &s_w], 0)?
        };
        Ok(Self {
            qkv_search_proj,
            out_w: w.get(&format!("{name}.o_proj.weight"))?,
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
    fn supports_cuda_graph(&self) -> bool {
        self.dim <= 256
            && self.search_dim <= 256
            && self.group > 0
            && self.limit >= self.group
            && self.limit.is_multiple_of(self.group)
            && self.kv_heads > 0
            && self.heads.is_multiple_of(self.kv_heads)
            && self.heads / self.kv_heads <= 32
    }

    #[cfg(feature = "cuda")]
    fn to_spec(&self) -> crate::cuda::graph::AttentionSpec {
        crate::cuda::graph::AttentionSpec {
            qkv_search_proj: self.qkv_search_proj.clone(),
            out_w: self.out_w.clone(),
            q_scale: self.q_norm.scale().clone(),
            k_scale: self.k_norm.scale().clone(),
            sq_scale: self.search_q_norm.scale().clone(),
            sk_scale: self.search_k_norm.scale().clone(),
            heads: self.heads,
            kv_heads: self.kv_heads,
            dim: self.dim,
            search_heads: self.search_heads,
            search_dim: self.search_dim,
            limit: self.limit,
            group: self.group,
            eps: self.q_norm.eps(),
        }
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
        Ok(y.matmul(&self.out_w.t()?)?)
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
        Ok(y.matmul(&self.out_w.t()?)?)
    }
}

struct Moe {
    /// Stacked native `[E + 1, hidden]` weight (`[0..E]` = router, `[E]` = `shared_expert_gate`).
    router_and_sg_w: Tensor,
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

        let (router_and_sg_w, shared_gate_up) = if w.is_packed() {
            (w.get(&format!("{name}.router_and_sg_w"))?, w.get(&format!("{name}.shared_gate_up"))?)
        } else {
            let router_w = w.get(&format!("{name}.gate.weight"))?;
            let sg_w = w.get(&format!("{name}.shared_expert_gate.weight"))?;
            let s_gate = w.get(&format!("{name}.shared_expert.gate_proj.weight"))?;
            let s_up = w.get(&format!("{name}.shared_expert.up_proj.weight"))?;
            (Tensor::cat(&[&router_w, &sg_w], 0)?, Tensor::cat(&[&s_gate, &s_up], 0)?)
        };
        let shared_down = w.get(&format!("{name}.shared_expert.down_proj.weight"))?;
        #[cfg(feature = "cuda")]
        let shared_matches_moe = shared_down.dim(1)? == experts.down.dim(2)?;

        Ok(Self {
            router_and_sg_w,
            experts,
            top_k: c.num_experts_per_tok,
            shared_gate_up,
            shared_down,
            num_experts: c.num_experts,
            #[cfg(feature = "cuda")]
            shared_matches_moe,
        })
    }

    #[cfg(feature = "cuda")]
    fn supports_cuda_graph(&self) -> bool {
        self.shared_matches_moe
    }

    #[cfg(feature = "cuda")]
    fn to_spec(&self) -> Result<crate::cuda::graph::MoeSpec> {
        Ok(crate::cuda::graph::MoeSpec {
            router_and_sg_w: self.router_and_sg_w.clone(),
            gate_up: self.experts.gate_up.clone(),
            down: self.experts.down.clone(),
            shared_gate_up: self.shared_gate_up.clone(),
            shared_down: self.shared_down.clone(),
            num_experts: self.num_experts,
            top_k: self.top_k,
            inner: self.experts.down.dim(2)?,
        })
    }

    fn forward(&self, x: &Tensor, ops: &dyn Ops) -> Result<Tensor> {
        let logits_and_sg = x.matmul(&self.router_and_sg_w.t()?)?;
        #[cfg(feature = "cuda")]
        if ops.use_fused_cuda()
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

/// Zero-copy read-only mmap backing (HF safetensors 128 shards or single contiguous `ngram.lvlm`),
/// remote HTTP/HTTPS Range-backed cache (Path 2), or owned CPU fallback for unit tests / Mode 2B.
enum NgramBacking {
    Mapped(Vec<MappedTensor>),
    Remote(Arc<crate::lvlm::RemoteNgram>),
    #[allow(dead_code)]
    Owned(Vec<Tensor>),
}

impl NgramBacking {
    fn dtype(&self) -> DType {
        match self {
            Self::Mapped(v) => v[0].dtype,
            Self::Remote(r) => r.dtype(),
            Self::Owned(v) => v[0].dtype(),
        }
    }

    /// Appends the raw bytes of row `local_r` in shard `shard_idx` converted to `target_dtype`.
    fn extend_row_bytes(&self, shard_idx: usize, local_r: usize, width: usize, target_dtype: DType, dst: &mut Vec<u8>) -> Result<()> {
        match self {
            Self::Mapped(parts) => {
                let part = &parts[shard_idx];
                let src_dt = part.dtype;
                let src_row_bytes = width * src_dt.size_in_bytes();
                let off = local_r * src_row_bytes;
                let raw = &part.as_bytes()[off..off + src_row_bytes];
                if src_dt == target_dtype {
                    dst.extend_from_slice(raw);
                    return Ok(());
                }
                convert_row_bytes(raw, src_dt, target_dtype, dst)
            }
            Self::Remote(remote) => {
                let src_dt = remote.dtype();
                let src_row_bytes = remote.row_bytes();
                let mut tmp = vec![0u8; src_row_bytes];
                remote.read_row_raw(local_r, &mut tmp)?;
                if src_dt == target_dtype {
                    dst.extend_from_slice(&tmp);
                    return Ok(());
                }
                convert_row_bytes(&tmp, src_dt, target_dtype, dst)
            }
            Self::Owned(parts) => {
                let part = &parts[shard_idx];
                if part.dtype() == target_dtype && part.is_contiguous() {
                    let (storage, layout) = part.storage_and_layout();
                    let elem_off = layout.start_offset() + local_r * width;
                    let row_bytes = width * target_dtype.size_in_bytes();
                    if let candle_core::Storage::Cpu(cpu) = &*storage {
                        match (cpu, target_dtype) {
                            (candle_core::CpuStorage::F32(v), DType::F32) => {
                                let b = unsafe { std::slice::from_raw_parts(v[elem_off..elem_off + width].as_ptr() as *const u8, row_bytes) };
                                dst.extend_from_slice(b);
                                return Ok(());
                            }
                            (candle_core::CpuStorage::BF16(v), DType::BF16) => {
                                let b = unsafe { std::slice::from_raw_parts(v[elem_off..elem_off + width].as_ptr() as *const u8, row_bytes) };
                                dst.extend_from_slice(b);
                                return Ok(());
                            }
                            (candle_core::CpuStorage::F16(v), DType::F16) => {
                                let b = unsafe { std::slice::from_raw_parts(v[elem_off..elem_off + width].as_ptr() as *const u8, row_bytes) };
                                dst.extend_from_slice(b);
                                return Ok(());
                            }
                            _ => {}
                        }
                    }
                }
                let row_t = part.i(local_r)?.to_dtype(target_dtype)?.contiguous()?;
                let (storage, layout) = row_t.storage_and_layout();
                let elem_off = layout.start_offset();
                let row_bytes = width * target_dtype.size_in_bytes();
                if let candle_core::Storage::Cpu(cpu) = &*storage {
                    match (cpu, target_dtype) {
                        (candle_core::CpuStorage::F32(v), DType::F32) => {
                            let b = unsafe { std::slice::from_raw_parts(v[elem_off..elem_off + width].as_ptr() as *const u8, row_bytes) };
                            dst.extend_from_slice(b);
                            return Ok(());
                        }
                        (candle_core::CpuStorage::BF16(v), DType::BF16) => {
                            let b = unsafe { std::slice::from_raw_parts(v[elem_off..elem_off + width].as_ptr() as *const u8, row_bytes) };
                            dst.extend_from_slice(b);
                            return Ok(());
                        }
                        (candle_core::CpuStorage::F16(v), DType::F16) => {
                            let b = unsafe { std::slice::from_raw_parts(v[elem_off..elem_off + width].as_ptr() as *const u8, row_bytes) };
                            dst.extend_from_slice(b);
                            return Ok(());
                        }
                        _ => {}
                    }
                }
                anyhow::bail!("unsupported ngram target dtype {target_dtype:?}")
            }
        }
    }

    fn mapped_shards(&self) -> Option<&[MappedTensor]> {
        match self {
            Self::Mapped(v) => Some(v),
            Self::Remote(_) | Self::Owned(_) => None,
        }
    }

    fn remote(&self) -> Option<&Arc<crate::lvlm::RemoteNgram>> {
        match self {
            Self::Remote(r) => Some(r),
            Self::Mapped(_) | Self::Owned(_) => None,
        }
    }
}

fn convert_row_bytes(raw: &[u8], src: DType, dst_dt: DType, dst: &mut Vec<u8>) -> Result<()> {
    match (src, dst_dt) {
        (DType::BF16, DType::F32) => {
            for &c in raw.as_chunks::<2>().0 {
                let v = half::bf16::from_le_bytes(c).to_f32();
                dst.extend_from_slice(&v.to_le_bytes());
            }
            Ok(())
        }
        (DType::F32, DType::BF16) => {
            for &c in raw.as_chunks::<4>().0 {
                let v = half::bf16::from_f32(f32::from_le_bytes(c));
                dst.extend_from_slice(&v.to_le_bytes());
            }
            Ok(())
        }
        (DType::F16, DType::F32) => {
            for &c in raw.as_chunks::<2>().0 {
                let v = half::f16::from_le_bytes(c).to_f32();
                dst.extend_from_slice(&v.to_le_bytes());
            }
            Ok(())
        }
        (DType::F32, DType::F16) => {
            for &c in raw.as_chunks::<4>().0 {
                let v = half::f16::from_f32(f32::from_le_bytes(c));
                dst.extend_from_slice(&v.to_le_bytes());
            }
            Ok(())
        }
        (DType::BF16, DType::F16) => {
            for &c in raw.as_chunks::<2>().0 {
                let v = half::f16::from_f32(half::bf16::from_le_bytes(c).to_f32());
                dst.extend_from_slice(&v.to_le_bytes());
            }
            Ok(())
        }
        (DType::F16, DType::BF16) => {
            for &c in raw.as_chunks::<2>().0 {
                let v = half::bf16::from_f32(half::f16::from_le_bytes(c).to_f32());
                dst.extend_from_slice(&v.to_le_bytes());
            }
            Ok(())
        }
        _ => anyhow::bail!("unsupported ngram conversion {src:?} -> {dst_dt:?}"),
    }
}

/// The n-gram table: looks up each token together with the one or two before it. The table is 41 GB in the real
/// model, so it stays zero-copy mmapped in host memory by default; with `--ngram-gpu` (Stage P2.7F + Stage B1),
/// shards are uploaded to CUDA VRAM (synchronously or asynchronously in the background) for zero-sync GPU gather
/// inside the fused `draft+ngram+verify` graph.
struct Ngram {
    backing: NgramBacking,
    #[cfg(feature = "cuda")]
    gpu_parts: Arc<OnceLock<Vec<Tensor>>>,
    #[cfg(feature = "cuda")]
    gpu_gather: OnceLock<crate::cuda::state::NgramGpuGatherCache>,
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
        let (backing, part_rows, width, multipliers, sizes, offsets) = if let Some((meta, mapped)) = w.packed_ngram() {
            let total_rows = meta.part_rows * meta.num_parts;
            ensure!(
                mapped.shape == [total_rows, meta.width],
                "packed ngram shape {:?} != [{total_rows}, {}]",
                mapped.shape,
                meta.width
            );
            (
                NgramBacking::Mapped(vec![mapped.clone()]),
                total_rows,
                meta.width,
                meta.multipliers.clone(),
                meta.sizes.clone(),
                meta.offsets.clone(),
            )
        } else if let Some((meta, remote)) = w.packed_remote_ngram() {
            let total_rows = meta.part_rows * meta.num_parts;
            (
                NgramBacking::Remote(remote.clone()),
                total_rows,
                meta.width,
                meta.multipliers.clone(),
                meta.sizes.clone(),
                meta.offsets.clone(),
            )
        } else {
            let cpu = Device::Cpu;
            let table = format!("{name}.ple_embedding");
            let ints = |n: &str| -> Result<Vec<i64>> { Ok(w.raw(&format!("{table}.{n}"), &cpu)?.to_vec1()?) };
            let parts: Vec<MappedTensor> = (0..c.split_ngram_parts)
                .map(|i| w.mapped(&format!("{table}.ngram_embedding.shard_{i}.weight")))
                .collect::<Result<_>>()?;
            ensure!(!parts.is_empty() && parts[0].shape.len() == 2, "invalid n-gram shard shape");
            let (part_rows, width) = (parts[0].shape[0], parts[0].shape[1]);
            ensure!(
                parts.iter().all(|p| p.shape == [part_rows, width]),
                "n-gram table parts differ in size"
            );
            (
                NgramBacking::Mapped(parts),
                part_rows,
                width,
                ints("layer_multipliers")?,
                ints("ngram_heads_vocab_sizes")?,
                ints("ngram_heads_offsets")?,
            )
        };
        let norm = |n: &str| RmsNorm::load(w, &format!("{name}.{n}"), c.hc_count, c.rms_norm_eps);
        Ok(Self {
            backing,
            #[cfg(feature = "cuda")]
            gpu_parts: Arc::new(OnceLock::new()),
            #[cfg(feature = "cuda")]
            gpu_gather: OnceLock::new(),
            part_rows,
            width,
            multipliers,
            sizes,
            offsets,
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

    /// Pre-faults N-gram rows for an explicit token sequence into the OS page cache (or remote
    /// Range cache) so cold mmap/MooseFS/R2 reads never stall the first user turn.
    fn prefault_rows_for_ids(&self, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        let rows = self.rows(ids, [self.eos, self.eos]);
        if let Some(remote) = self.backing.remote() {
            if let Err(e) = remote.prefetch_rows(&rows) {
                eprintln!("[ngram-remote] hot-row prefetch warning: {e:#}");
            }
            return;
        }
        let Some(shards) = self.backing.mapped_shards() else { return };
        let row_bytes = self.width * self.backing.dtype().size_in_bytes();
        let mut sink = 0u8;
        for r in rows {
            let shard = &shards[r / self.part_rows];
            let off = (r % self.part_rows) * row_bytes;
            let bytes = shard.as_bytes();
            if off < bytes.len() {
                sink ^= bytes[off];
            }
        }
        std::hint::black_box(sink);
    }

    /// Pre-faults N-gram rows for common low token IDs (ASCII, XML tags, `[silent]`) to eliminate first-turn cold jitter.
    fn prefault_hot_rows(&self, max_token_id: u32) {
        let ids: Vec<u32> = (0..max_token_id).collect();
        self.prefault_rows_for_ids(&ids);
    }

    /// Spawns a background low-priority `madvise(MADV_WILLNEED)` prefetcher walking the zero-copy mmap
    /// in 64 MB chunks while checking Linux `MemAvailable` so it never triggers OOM or swap thrashing.
    fn spawn_host_prefetch(&self) {
        let Some(shards) = self.backing.mapped_shards() else { return };
        let shards: Vec<MappedTensor> = shards.to_vec();
        let rate_mbps = std::env::var("ENGINE_NGRAM_PREFETCH_MBPS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(800);
        let _ = std::thread::Builder::new().name("ngram-prefetch".into()).spawn(move || {
            const CHUNK: usize = 64 * 1024 * 1024;
            for shard in shards {
                let total = shard.as_bytes().len();
                let mut off = 0usize;
                while off < total {
                    if host_mem_available_gib().is_some_and(|avail| avail < 16.0) {
                        std::thread::sleep(std::time::Duration::from_secs(2));
                        continue;
                    }
                    let len = (total - off).min(CHUNK);
                    shard.advise_willneed(off, len);
                    off += len;
                    if rate_mbps > 0 {
                        let wait_ms = ((len as u64 / (1024 * 1024)) * 1000) / rate_mbps.max(1);
                        if wait_ms > 0 {
                            std::thread::sleep(std::time::Duration::from_millis(wait_ms));
                        }
                    }
                }
            }
        });
    }

    #[cfg(feature = "cuda")]
    fn check_ngram_gpu_headroom(
        cuda_dev: &candle_core::CudaDevice,
        table_bytes: usize,
        reserved_extra_bytes: usize,
    ) -> Result<bool> {
        let (free_bytes, _) = crate::cuda::mem_get_info(cuda_dev)?;
        const HEADROOM_BYTES: usize = 5 * 1024 * 1024 * 1024;
        let need_bytes = table_bytes.saturating_add(HEADROOM_BYTES).saturating_add(reserved_extra_bytes);
        if table_bytes > 1024 * 1024 * 1024 && free_bytes < need_bytes {
            eprintln!(
                "[ngram-gpu] insufficient free VRAM ({:.1} GiB free, need {:.1} GiB = {:.1} GiB table + {:.1} GiB reserved + 5.0 GiB headroom); keeping host/remote Ngram",
                free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                need_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                table_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                reserved_extra_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            return Ok(false);
        }
        Ok(true)
    }

    #[cfg(feature = "cuda")]
    fn upload_mapped_gpu_inner(
        shards: &[MappedTensor],
        part_rows: usize,
        width: usize,
        device: &Device,
        dtype: DType,
        reserved_extra_bytes: usize,
        progress: Option<&Arc<crate::health::BootProgress>>,
    ) -> Result<Option<Vec<Tensor>>> {
        let cuda_dev = device.as_cuda_device()?;
        let table_bytes = shards.len() * part_rows * width * dtype.size_in_bytes();
        if !Self::check_ngram_gpu_headroom(cuda_dev, table_bytes, reserved_extra_bytes)? {
            return Ok(None);
        }
        let mut uploaded = Vec::with_capacity(shards.len());
        for s in shards {
            uploaded.push(crate::cuda::loader::upload_mapped_ngram_shard_cuda(cuda_dev, s, dtype, progress)?);
        }
        Ok(Some(uploaded))
    }

    #[cfg(feature = "cuda")]
    fn upload_remote_gpu_inner(
        remote: &crate::lvlm::RemoteNgram,
        device: &Device,
        dtype: DType,
        reserved_extra_bytes: usize,
        progress: Option<&Arc<crate::health::BootProgress>>,
    ) -> Result<Option<Vec<Tensor>>> {
        let cuda_dev = device.as_cuda_device()?;
        let table_bytes = remote.total_rows() * remote.meta().width * dtype.size_in_bytes();
        if !Self::check_ngram_gpu_headroom(cuda_dev, table_bytes, reserved_extra_bytes)? {
            return Ok(None);
        }
        let t = crate::cuda::loader::upload_remote_ngram_cuda(cuda_dev, remote, dtype, progress)?;
        Ok(Some(vec![t]))
    }

    #[cfg(feature = "cuda")]
    fn upload_gpu(
        &self,
        device: &Device,
        dtype: DType,
        reserved_extra_bytes: usize,
        progress: Option<&Arc<crate::health::BootProgress>>,
    ) -> Result<bool> {
        let uploaded = if let Some(shards) = self.backing.mapped_shards() {
            Self::upload_mapped_gpu_inner(shards, self.part_rows, self.width, device, dtype, reserved_extra_bytes, progress)?
        } else if let Some(remote) = self.backing.remote() {
            Self::upload_remote_gpu_inner(remote, device, dtype, reserved_extra_bytes, progress)?
        } else {
            None
        };
        if let Some(u) = uploaded {
            let _ = self.gpu_parts.set(u);
            // Release host page cache only AFTER `gpu_parts` is published so in-flight CPU reads never stall.
            if let Some(shards) = self.backing.mapped_shards() {
                for s in shards {
                    s.advise_dontneed();
                }
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Spawns non-blocking background upload of the 41 GB N-gram table into H200 HBM in 64 MiB
    /// pinned chunks so `/health 200` is never delayed; CUDA graphs hot-upgrade on next idle turn.
    #[cfg(feature = "cuda")]
    fn spawn_upload_gpu_async(
        &self,
        device: Device,
        dtype: DType,
        reserved_extra_bytes: usize,
        progress: Option<Arc<crate::health::BootProgress>>,
    ) {
        let slot = self.gpu_parts.clone();
        if let Some(shards) = self.backing.mapped_shards() {
            let shards: Vec<MappedTensor> = shards.to_vec();
            let part_rows = self.part_rows;
            let width = self.width;
            let _ = std::thread::Builder::new().name("ngram-gpu-upload".into()).spawn(move || {
                match Self::upload_mapped_gpu_inner(&shards, part_rows, width, &device, dtype, reserved_extra_bytes, progress.as_ref()) {
                    Ok(Some(uploaded)) => {
                        let _ = slot.set(uploaded);
                        for s in &shards {
                            s.advise_dontneed();
                        }
                        if let Some(p) = progress {
                            p.set_ngram_gpu_ready(true);
                        }
                        eprintln!("[ngram-gpu] background HBM upload complete (chunked 64 MiB); CUDA graphs will hot-upgrade");
                    }
                    Ok(None) => {}
                    Err(e) => eprintln!("[ngram-gpu] background upload failed (keeping mmap fallback): {e:#}"),
                }
            });
        } else if let Some(remote) = self.backing.remote() {
            let remote = remote.clone();
            let _ = std::thread::Builder::new().name("ngram-remote-gpu-upload".into()).spawn(move || {
                match Self::upload_remote_gpu_inner(&remote, &device, dtype, reserved_extra_bytes, progress.as_ref()) {
                    Ok(Some(uploaded)) => {
                        let _ = slot.set(uploaded);
                        if let Some(p) = progress {
                            p.set_ngram_gpu_ready(true);
                        }
                        eprintln!("[ngram-gpu] remote HBM stream complete (0 disk); CUDA graphs will hot-upgrade");
                    }
                    Ok(None) => {}
                    Err(e) => eprintln!("[ngram-gpu] remote upload failed (keeping Range cache fallback): {e:#}"),
                }
            });
        }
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
        let target_dt = like.dtype();
        if let Some(remote) = self.backing.remote() {
            remote.prefetch_rows(rows)?;
        }
        let row_bytes = self.width * target_dt.size_in_bytes();
        // Gather deduplicated rows directly from zero-copy mmap / remote cache into ONE flat buffer -> 1 Tensor!
        let picked = if tokens == 1 {
            let mut buf = Vec::with_capacity(rows.len() * row_bytes);
            for &r in rows {
                self.backing.extend_row_bytes(r / self.part_rows, r % self.part_rows, self.width, target_dt, &mut buf)?;
            }
            Tensor::from_raw_buffer(&buf, target_dt, &[tokens, self.width * self.sizes.len()], &Device::Cpu)?
                .to_device(like.device())?
        } else {
            let mut seen = std::collections::HashMap::new();
            let mut order = Vec::new();
            let at: Vec<u32> = rows
                .iter()
                .map(|&r| {
                    *seen.entry(r).or_insert_with(|| {
                        order.push(r);
                        order.len() as u32 - 1
                    })
                })
                .collect();
            let mut unique_buf = Vec::with_capacity(order.len() * row_bytes);
            for r in order {
                self.backing
                    .extend_row_bytes(r / self.part_rows, r % self.part_rows, self.width, target_dt, &mut unique_buf)?;
            }
            let unique_t = Tensor::from_raw_buffer(&unique_buf, target_dt, &[seen.len(), self.width], &Device::Cpu)?;
            unique_t
                .index_select(&Tensor::new(at, &Device::Cpu)?, 0)?
                .reshape((tokens, self.width * self.sizes.len()))?
                .to_device(like.device())?
        };
        Ok(picked)
    }

    /// Gathers N-gram rows for `(ids, last)` directly from resident GPU shards via cached
    /// `NgramGpuGatherCache` (`qwen4_ngram_gather_gpu`, handling `1..=128` shards without
    /// per-call metadata H2D copies); returns `Ok(None)` when falling back to CPU mmap / remote cache.
    #[cfg(feature = "cuda")]
    fn lookup_gpu(&self, ids: &[u32], last: [u32; 2], like: &Tensor) -> Result<Option<Tensor>> {
        if !like.device().is_cuda() || !matches!(like.dtype(), DType::F32 | DType::BF16) {
            return Ok(None);
        }
        let Some(parts) = self.gpu_parts.get() else {
            return Ok(None);
        };
        if parts.first().is_none_or(|p| p.dtype() != like.dtype()) {
            return Ok(None);
        }
        let cache = if let Some(c) = self.gpu_gather.get() {
            c
        } else {
            let built = crate::cuda::state::NgramGpuGatherCache::new(
                parts,
                &self.multipliers,
                &self.sizes,
                &self.offsets,
                self.per_ngram,
                self.width,
                self.part_rows,
                self.eos,
            )?;
            let _ = self.gpu_gather.set(built);
            self.gpu_gather.get().expect("gpu_gather initialized")
        };
        Ok(Some(cache.gather(ids, last, like.dtype())?))
    }

    fn forward(&self, x: &Tensor, ids: &[u32], last: [u32; 2], past: &mut Tensor) -> Result<Tensor> {
        let (t, wide) = x.dims2()?;
        let hidden = wide / self.streams;
        #[cfg(feature = "cuda")]
        let e = match self.lookup_gpu(ids, last, x)? {
            Some(gpu_e) => gpu_e,
            None => self.lookup(&self.rows(ids, last), t, x)?,
        };
        #[cfg(not(feature = "cuda"))]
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
        if let Some(remote) = self.backing.remote() {
            remote.prefetch_rows(&rows)?;
        }
        dst.clear();
        dst.reserve(rows.len() * self.width * target_dtype.size_in_bytes());
        for r in rows {
            self.backing
                .extend_row_bytes(r / self.part_rows, r % self.part_rows, self.width, target_dtype, dst)?;
        }
        Ok(())
    }

    #[cfg(test)]
    #[allow(dead_code)]
    fn num_parts(&self) -> usize {
        match &self.backing {
            NgramBacking::Mapped(v) => v.len(),
            NgramBacking::Remote(_) => 1,
            NgramBacking::Owned(v) => v.len(),
        }
    }

    fn forward_state(&self, h: &Tensor, ids: &[u32], state: &mut State) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if let Some(cs) = state.cuda.as_mut() {
            return self.forward_cuda(h, ids, state.last, cs);
        }
        self.forward(h, ids, state.last, state.ngram_conv.as_mut().expect("ngram_conv"))
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_cuda(&self, x: &Tensor, ids: &[u32], last: [u32; 2], cs: &mut crate::cuda::state::CudaState) -> Result<Tensor> {
        let t = ids.len();
        let e = match self.lookup_gpu(ids, last, x)? {
            Some(gpu_e) => gpu_e,
            None => self.lookup(&self.rows(ids, last), t, x)?,
        };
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

impl Mixer {
    #[allow(clippy::too_many_arguments)]
    fn forward_state(
        &self,
        input: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        state: &mut State,
        layer_idx: usize,
        rec_idx: &mut usize,
        attn_idx: &mut usize,
        ops: &dyn Ops,
    ) -> Result<(Tensor, &'static str)> {
        #[cfg(feature = "cuda")]
        if let Some(cs) = state.cuda.as_mut() {
            return match self {
                Mixer::Recurrent(r) => {
                    let y = r.forward_cuda(input, cs, *rec_idx)?;
                    *rec_idx += 1;
                    Ok((y, "recurrent"))
                }
                Mixer::Attention(a) => {
                    let y = a.forward_cuda(input, cos, sin, cs, *attn_idx)?;
                    *attn_idx += 1;
                    Ok((y, "attention"))
                }
            };
        }
        let _ = (rec_idx, attn_idx);
        match (self, &mut state.layers[layer_idx]) {
            (Mixer::Recurrent(r), LayerState::Recurrent { memory, conv }) => Ok((r.forward(input, memory, conv, ops)?, "recurrent")),
            (Mixer::Attention(a), LayerState::Attention { keys, values, index, tail }) => {
                Ok((a.forward(input, cos, sin, keys, values, index, tail, ops)?, "attention"))
            }
            _ => unreachable!("state built for a different model"),
        }
    }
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
    /// Native `[hidden, hidden]` projection weights.
    fc_embedding_w: Tensor,
    fc_hidden_w: Tensor,
    mix_in: StreamMix,
    attn: Attention,
    /// Packed `[2 * kv_dim + search_dim, hidden]` slice (`[K, V, SK]`) of `attn.qkv_search_proj`
    /// for KV/index/tail-only MTP prefill and catch-up (skips Q and SQ projections).
    kv_sk_proj: Tensor,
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
        let attn = Attention::load(w, "mtp.layers.0.self_attn", c)?;
        let kv_sk_proj = if w.is_packed() {
            w.get("mtp.layers.0.self_attn.kv_sk_proj")?
        } else {
            let q_dim = attn.heads * 2 * attn.dim;
            let kv_dim = attn.kv_heads * attn.dim;
            let sk_off = q_dim + 2 * kv_dim + attn.search_heads * attn.search_dim;
            Tensor::cat(
                &[
                    &attn.qkv_search_proj.narrow(0, q_dim, 2 * kv_dim)?,
                    &attn.qkv_search_proj.narrow(0, sk_off, attn.search_dim)?,
                ],
                0,
            )?
            .contiguous()?
        };
        Ok(Some(Self {
            pre_fc_norm_embedding: RmsNorm::load(w, "mtp.pre_fc_norm_embedding", 1, c.rms_norm_eps)?,
            pre_fc_norm_hidden: RmsNorm::load(w, "mtp.pre_fc_norm_hidden", 1, c.rms_norm_eps)?,
            fc_embedding_w: w.get("mtp.fc_embedding.weight")?,
            fc_hidden_w: w.get("mtp.fc_hidden.weight")?,
            mix_in: StreamMix::load(w, "mtp.layers.0.attn_hyper_connection", c, true)?,
            attn,
            kv_sk_proj,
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
        let e = self.pre_fc_norm_embedding.forward(x)?.matmul(&self.fc_embedding_w.t()?)?;
        let h_norm = self.pre_fc_norm_hidden.forward(h_hc)?;
        let h_proj = h_norm
            .reshape((t * self.hc_count, self.hidden))?
            .matmul(&self.fc_hidden_w.t()?)?
            .reshape((t, self.hc_count, self.hidden))?;
        Ok(h_proj.broadcast_add(&e.unsqueeze(1)?)?.reshape((t, self.hc_count * self.hidden))?)
    }

    /// Populates MTP's dedicated 1-layer KV/index slab + `mtp_tail` on CUDA for `T >= 1` tokens.
    /// KV/index/tail-only: skips Q, SQ, sparse attention, output projection, and MoE (none of their
    /// outputs are consumed on prefill or catch-up).
    #[cfg(feature = "cuda")]
    fn forward_cuda(
        &self,
        x: &Tensor,
        h_hc: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cs: &mut crate::cuda::state::CudaState,
    ) -> Result<()> {
        let t = x.dim(0)?;
        let h = self.fuse_input(x, h_hc)?;
        let (input, _back) = self.mix_in.forward(&h)?;
        let proj = input.matmul(&self.kv_sk_proj.t()?)?;
        crate::cuda::attn_prep_kv_only_mtp_state(
            &proj,
            cos,
            sin,
            self.attn.k_norm.scale(),
            self.attn.search_k_norm.scale(),
            cs,
            self.attn.kv_heads,
            self.attn.dim,
            self.attn.search_dim,
            self.attn.group,
            self.attn.k_norm.eps(),
        )?;
        cs.mtp_kv_len += t;
        Ok(())
    }
}

// ---------------------------------------------------------------- model

/// Optional runtime loading flags (defaults match `Model::load`).
#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    /// Keep the 41 GB PLE Ngram embedding table in CUDA VRAM (H200 141 GB) to enable zero-sync single-graph
    /// `draft + ngram + verify` MTP cycles and zero-H2D `T = 1` decode (Stage P2.7F).
    pub ngram_gpu: bool,
    /// When `ngram_gpu` is true, upload the 41 GB table asynchronously after boot (default true in server mode)
    /// so `/health 200 OK` is never delayed; CUDA graphs hot-upgrade automatically when upload completes.
    pub ngram_gpu_async: bool,
    /// Extra VRAM bytes to reserve for multi-user KV/STT slots before allowing `--ngram-gpu` upload.
    pub reserved_slot_vram_bytes: usize,
    /// Spawn background low-priority `madvise(MADV_WILLNEED)` host prefetcher after load (when not using GPU Ngram).
    pub ngram_prefetch: bool,
    /// Path 2 Mode 2B: synchronously download remote `ngram.lvlm` into H200 HBM (or CPU on non-CUDA)
    /// before reporting ready, eliminating Turn-1 remote Range misses.
    pub ngram_remote_sync: bool,
    /// Optional boot progress reporter for async `--ngram-gpu` completion updates.
    pub progress: Option<Arc<crate::health::BootProgress>>,
}

impl LoadOptions {
    pub fn from_env() -> Self {
        Self {
            ngram_gpu: std::env::var("QWEN4_NGRAM_GPU").as_deref() == Ok("1"),
            ngram_gpu_async: std::env::var("QWEN4_NGRAM_GPU_ASYNC").as_deref() == Ok("1"),
            reserved_slot_vram_bytes: 0,
            ngram_prefetch: std::env::var("QWEN4_NGRAM_PREFETCH").as_deref() == Ok("1"),
            ngram_remote_sync: std::env::var("ENGINE_NGRAM_REMOTE_SYNC").as_deref() == Ok("1"),
            progress: None,
        }
    }
}

fn host_mem_available_gib() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb as f64 / (1024.0 * 1024.0));
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    None
}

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
    #[cfg(feature = "cuda")]
    cuda_graph_supported: bool,
    #[cfg(feature = "cuda")]
    cuda_mtp_supported: bool,
    #[cfg(feature = "cuda")]
    cuda_mtp_max_row: usize,
}

impl Model {
    pub fn load(config: &Config, w: &Weights, ops: Arc<dyn Ops>) -> Result<Self> {
        Self::load_with_options(config, w, ops, LoadOptions::from_env())
    }

    pub fn load_with_options(config: &Config, w: &Weights, ops: Arc<dyn Ops>, opts: LoadOptions) -> Result<Self> {
        let c = &config.text_config;
        let root = "model.language_model";
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for (i, kind) in c.layer_types.iter().enumerate() {
            let name = format!("{root}.layers.{i}");
            layers.push(Layer {
                ngram: if c.ple_layer_ids.contains(&(i + 1)) {
                    Some(Ngram::load(w, &format!("{name}.ple"), c)?)
                } else {
                    None
                },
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
        let head = Linear::load(w, "lm_head", false)?;
        #[cfg(feature = "cuda")]
        let cuda_graph_supported = w.device.is_cuda()
            && ops.use_fused_cuda()
            && matches!(w.dtype, DType::F32 | DType::BF16)
            && !head.has_bias()
            && layers.iter().all(|l| {
                let ngram_ok = l.ngram.as_ref().is_none_or(|n| !n.key.has_bias() && !n.value.has_bias());
                let mixer_ok = match &l.mixer {
                    Mixer::Recurrent(r) => r.kd <= 128,
                    Mixer::Attention(a) => a.supports_cuda_graph(),
                };
                ngram_ok && mixer_ok && l.moe.supports_cuda_graph()
            });
        #[cfg(feature = "cuda")]
        let (cuda_mtp_supported, cuda_mtp_max_row) = match &mtp {
            Some(m) => {
                let max_inner = layers
                    .iter()
                    .filter_map(|l| l.moe.experts.down.dim(2).ok())
                    .chain(m.moe.experts.down.dim(2).ok())
                    .fold(0usize, usize::max);
                let max_topk = layers.iter().map(|l| l.moe.top_k).fold(m.moe.top_k, usize::max);
                let ngram_keep = c.ple_conv_kernel_size.saturating_sub(1) * c.ngram_size;
                let ok = m.attn.supports_cuda_graph()
                    && m.moe.supports_cuda_graph()
                    && max_topk <= 32
                    && c.linear_conv_kernel_dim.saturating_sub(1) <= 8
                    && ngram_keep <= 16;
                (ok, c.hidden_size.max(max_inner))
            }
            None => (false, 0),
        };
        let embed = w.get(&format!("{root}.embed_tokens.weight"))?;
        let last_mix = StreamMix::load(w, &format!("{root}.hyper_connection_mixer"), c, false)?;
        // Path 2 Mode 2B: if `--ngram-remote-sync` is enabled on a remote checkpoint, materialize
        // `ngram.lvlm` synchronously before reporting ready (direct-to-HBM on CUDA, CPU Tensor otherwise).
        if opts.ngram_remote_sync {
            for layer in &mut layers {
                if let Some(ngram) = &mut layer.ngram
                    && let Some(remote) = ngram.backing.remote().cloned()
                {
                    #[cfg(feature = "cuda")]
                    if w.device.is_cuda() {
                        if ngram.upload_gpu(&w.device, w.dtype, opts.reserved_slot_vram_bytes, opts.progress.as_ref())? {
                            if let Some(p) = &opts.progress {
                                p.set_ngram_gpu_ready(true);
                            }
                            continue;
                        }
                    }
                    let cpu_t = remote.download_all_to_cpu()?;
                    ngram.backing = NgramBacking::Owned(vec![cpu_t]);
                    if let Some(p) = &opts.progress {
                        p.set_ngram_mmap_ready(true);
                    }
                }
            }
        }
        // Pre-fault hot low token IDs only for local mmap shards (never for remote HTTP/R2 N-gram,
        // where synthetic `0..4096` bigrams scatter into ~60k random WAN Range GETs — remote Mode 2A
        // instead prefetches only real system-prompt rows during `--prewarm`).
        if opts.ngram_prefetch || (opts.ngram_gpu && opts.ngram_gpu_async) {
            let hot_cap = c.vocab_size.min(4_096) as u32;
            for layer in &layers {
                if let Some(ngram) = &layer.ngram
                    && ngram.backing.mapped_shards().is_some()
                {
                    #[cfg(feature = "cuda")]
                    if ngram.gpu_parts.get().is_some() {
                        continue;
                    }
                    ngram.prefault_hot_rows(hot_cap);
                }
            }
        }
        #[cfg(feature = "cuda")]
        if opts.ngram_gpu && w.device.is_cuda() {
            for layer in &layers {
                if let Some(ngram) = &layer.ngram
                    && ngram.gpu_parts.get().is_none()
                {
                    if opts.ngram_gpu_async {
                        ngram.spawn_upload_gpu_async(
                            w.device.clone(),
                            w.dtype,
                            opts.reserved_slot_vram_bytes,
                            opts.progress.clone(),
                        );
                    } else if ngram.upload_gpu(&w.device, w.dtype, opts.reserved_slot_vram_bytes, opts.progress.as_ref())?
                        && let Some(p) = &opts.progress
                    {
                        p.set_ngram_gpu_ready(true);
                    }
                }
            }
        } else if opts.ngram_prefetch {
            for layer in &layers {
                if let Some(ngram) = &layer.ngram {
                    ngram.spawn_host_prefetch();
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        if opts.ngram_prefetch {
            for layer in &layers {
                if let Some(ngram) = &layer.ngram {
                    ngram.spawn_host_prefetch();
                }
            }
        }
        Ok(Self {
            embed,
            layers,
            last_mix,
            head,
            mtp,
            ops,
            device: w.device.clone(),
            dtype: w.dtype,
            inv_freq,
            #[cfg(feature = "cuda")]
            cuda_graph_supported,
            #[cfg(feature = "cuda")]
            cuda_mtp_supported,
            #[cfg(feature = "cuda")]
            cuda_mtp_max_row,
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
        *MTP_K_ENV.get_or_init(|| match std::env::var("ENGINE_MTP_K") {
            Ok(v) => v.trim().parse::<usize>().unwrap_or(3).min(7),
            Err(_) => 3,
        })
    }

    /// Pre-faults the exact mmap'd N-gram rows referenced by `ids` (e.g. the session system prompt) into the OS
    /// page cache during `--prewarm` so Turn 1 never stalls on cold network-volume page faults.
    pub fn prefault_ngram_ids(&self, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        for layer in &self.layers {
            if let Some(ngram) = &layer.ngram {
                ngram.prefault_rows_for_ids(ids);
            }
        }
    }

    /// The state before anything has been read.
    pub fn start(&self) -> Result<State> {
        // 106,496 tokens cleanly exceeds `Settings::with_live().compact_hard_tokens` (96,000) with >10K headroom
        // (~2.4 GB BF16 across Qwen4-35B-A3B's 10 attention layers on H200; 30 recurrent layers are O(1)).
        let default_cap = if self.config.vocab_size > 10_000 { 106_496 } else { 4_096 };
        self.start_with_cap(default_cap)
    }

    /// The state before anything has been read, with an explicit static KV slab capacity on CUDA.
    pub fn start_with_cap(&self, cap: usize) -> Result<State> {
        let c = &self.config;
        #[cfg(feature = "cuda")]
        if let Device::Cuda(cuda_dev) = &self.device
            && self.ops.use_fused_cuda()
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
        self.cuda_graph_supported && !*NO_GRAPH_ENV.get_or_init(|| std::env::var("ENGINE_NO_GRAPH").as_deref() == Ok("1"))
    }

    #[cfg(feature = "cuda")]
    pub fn can_use_cuda_mtp(&self) -> bool {
        let k = self.mtp_k();
        k > 0
            && self.can_use_cuda_graph()
            && self.cuda_mtp_supported
            && (k + 1) * self.cuda_mtp_max_row * self.dtype.size_in_bytes() <= 48 * 1024
    }

    #[cfg(feature = "cuda")]
    fn build_decode_plan_spec(&self) -> Result<crate::cuda::graph::DecodePlanSpec> {
        use crate::cuda::graph::*;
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
                gpu_table: n.gpu_parts.get().map(|parts| NgramGpuSpec {
                    gpu_parts: parts.clone(),
                    part_rows: n.part_rows,
                    width: n.width,
                    per_ngram: n.per_ngram,
                    eos: n.eos,
                    multipliers: n.multipliers.clone(),
                    sizes: n.sizes.clone(),
                    offsets: n.offsets.clone(),
                }),
            });
            let mixer = match &l.mixer {
                Mixer::Recurrent(r) => MixerSpec::Recurrent(RecurrentSpec {
                    in_proj_all: r.in_proj_all.clone(),
                    out_w: r.out_w.clone(),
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
                Mixer::Attention(a) => MixerSpec::Attention(a.to_spec()),
            };
            layers.push(LayerSpec {
                ngram,
                mix_in: l.mix_in.to_spec(),
                mixer,
                moe_in: l.moe_in.to_spec(),
                moe: l.moe.to_spec()?,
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
            last_mix: self.last_mix.to_spec(),
            lm_head_w: self.head.weight().clone(),
        })
    }

    #[cfg(feature = "cuda")]
    fn build_mtp_plan_spec(&self) -> Result<crate::cuda::mtp::MtpPlanSpec> {
        let mtp = self.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("Model has no MTP head"))?;
        Ok(crate::cuda::mtp::MtpPlanSpec {
            pre_fc_norm_emb_scale: mtp.pre_fc_norm_embedding.scale().clone(),
            pre_fc_norm_hid_scale: mtp.pre_fc_norm_hidden.scale().clone(),
            fc_embedding_w: mtp.fc_embedding_w.clone(),
            fc_hidden_w: mtp.fc_hidden_w.clone(),
            mix_in: mtp.mix_in.to_spec(),
            attn: mtp.attn.to_spec(),
            kv_sk_proj: mtp.kv_sk_proj.clone(),
            moe_in: mtp.moe_in.to_spec(),
            moe: mtp.moe.to_spec()?,
            last_mix: mtp.last_mix.to_spec(),
            eps: mtp.eps,
        })
    }

    #[cfg(feature = "cuda")]
    pub fn ngram_gpu_ready(&self) -> bool {
        self.layers.iter().any(|l| l.ngram.as_ref().is_some_and(|n| n.gpu_parts.get().is_some()))
    }

    #[cfg(feature = "cuda")]
    fn ensure_decode_plan(&self, cs: &mut crate::cuda::state::CudaState) -> Result<()> {
        let want_ngram_gpu = self.ngram_gpu_ready();
        if cs
            .decode_plan
            .as_ref()
            .is_some_and(|p| p.matches_state(cs) && p.has_ngram_gpu() == want_ngram_gpu)
        {
            return Ok(());
        }
        let spec = self.build_decode_plan_spec()?;
        let plan = crate::cuda::graph::CudaDecodePlan::build(&spec, cs)?;
        cs.decode_plan = Some(Box::new(plan));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn ensure_mtp_plan(&self, cs: &mut crate::cuda::state::CudaState, k_draft: usize) -> Result<()> {
        let want_ngram_gpu = self.ngram_gpu_ready();
        if cs
            .mtp_plan
            .as_ref()
            .is_some_and(|p| p.matches_state(cs, k_draft) && p.has_ngram_gpu() == want_ngram_gpu)
        {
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

    #[cfg(feature = "cuda")]
    fn run_decode_graph_step<R>(
        &self,
        token_id: u32,
        state: &mut State,
        launch: impl FnOnce(&mut crate::cuda::graph::CudaDecodePlan, usize, [u32; 2], Option<&[u8]>) -> Result<R>,
    ) -> Result<R> {
        let cs = state.cuda.as_mut().ok_or_else(|| anyhow::anyhow!("CUDA graph decode requires CudaState"))?;
        cs.check_capacity(1)?;
        self.ensure_decode_plan(cs)?;
        let past_len = cs.kv_len;
        let last2 = state.last;
        let has_cpu_ngram = if !cs.decode_plan.as_ref().is_some_and(|p| p.has_ngram_gpu())
            && let Some(n) = self.layers.iter().find_map(|l| l.ngram.as_ref())
        {
            n.gather_1tok_bytes(token_id, last2, self.dtype, &mut cs.ngram_buf)?;
            true
        } else {
            false
        };
        let ngram_bytes = has_cpu_ngram.then_some(cs.ngram_buf.as_slice());
        let plan = cs.decode_plan.as_mut().expect("decode_plan built");
        let res = launch(plan, past_len, last2, ngram_bytes)?;
        cs.kv_len += 1;
        state.last = [state.last[1], token_id];
        state.tokens += 1;
        Ok(res)
    }

    #[cfg(feature = "cuda")]
    pub fn build_batch_decode_plan(
        &self,
        layout: &crate::cuda::state::CudaStateLayout,
        batch_b: usize,
    ) -> Result<crate::cuda::batch::CudaBatchDecodePlan> {
        let Device::Cuda(dev) = &self.device else {
            anyhow::bail!("build_batch_decode_plan requires CUDA device");
        };
        let spec = self.build_decode_plan_spec()?;
        crate::cuda::batch::CudaBatchDecodePlan::build(&spec, layout, dev, batch_b)
    }

    #[cfg(feature = "cuda")]
    pub fn build_batch_shared_resources(
        &self,
        layout: &crate::cuda::state::CudaStateLayout,
        max_b: usize,
    ) -> Result<Arc<crate::cuda::batch::BatchSharedResources>> {
        let Device::Cuda(dev) = &self.device else {
            anyhow::bail!("build_batch_shared_resources requires CUDA device");
        };
        let spec = self.build_decode_plan_spec()?;
        crate::cuda::batch::BatchSharedResources::new(&spec, layout, dev, max_b)
    }

    #[cfg(feature = "cuda")]
    pub fn build_batch_decode_plan_shared(
        &self,
        layout: &crate::cuda::state::CudaStateLayout,
        batch_b: usize,
        shared: Arc<crate::cuda::batch::BatchSharedResources>,
    ) -> Result<crate::cuda::batch::CudaBatchDecodePlan> {
        let Device::Cuda(dev) = &self.device else {
            anyhow::bail!("build_batch_decode_plan_shared requires CUDA device");
        };
        let spec = self.build_decode_plan_spec()?;
        crate::cuda::batch::CudaBatchDecodePlan::build_shared(&spec, layout, dev, batch_b, shared)
    }

    /// Runs a single batched KV-only `MtpHead::forward_cuda` pass over any buffered `mtp_catchup_ring`
    /// entries recorded while this slot was decoding in `B >= 2` batch mode, restoring `mtp_kv_len == kv_len`
    /// in ~0.06–0.15 ms so solo `B = 1` MTP K=3 resumes seamlessly.
    #[cfg(feature = "cuda")]
    pub(crate) fn flush_mtp_catchup_ring(&self, state: &mut State) -> Result<()> {
        let Some(cs) = state.cuda.as_mut() else {
            return Ok(());
        };
        if cs.mtp_catchup_meta.is_empty() {
            return Ok(());
        }
        let n = cs.mtp_catchup_meta.len();
        let Some(mtp) = self.mtp.as_ref() else {
            cs.mtp_catchup_meta.clear();
            return Ok(());
        };
        // Only resync if the ring covers the exact contiguous gap `[mtp_kv_len .. kv_len)`.
        if cs.mtp_kv_len + n != cs.kv_len {
            cs.mtp_catchup_meta.clear();
            return Ok(());
        }
        let mut ids = Vec::with_capacity(n);
        let mut pos = Positions::default();
        for &(tok, p) in &cs.mtp_catchup_meta {
            ids.push(tok);
            pos[0].push(p[0]);
            pos[1].push(p[1]);
            pos[2].push(p[2]);
        }
        let x = self.embed(&ids)?;
        let (cos, sin) = self.rotation(&pos)?;
        let ring_h = cs.take_catchup_ring_tensor(n)?;
        mtp.forward_cuda(&x, &ring_h, &cos, &sin, cs)?;
        cs.mtp_catchup_meta.clear();
        Ok(())
    }

    /// Gathers Layer-1 Ngram row bytes from host backing unconditionally (caller gates on `!plan.has_ngram_gpu()`
    /// to avoid any TOCTOU race with background async `--ngram-gpu` upload completing mid-step).
    #[cfg(feature = "cuda")]
    pub(crate) fn gather_cpu_ngram_for_host_plan(&self, token_id: u32, last2: [u32; 2], dst: &mut Vec<u8>) -> Result<bool> {
        if let Some(n) = self.layers.iter().find_map(|l| l.ngram.as_ref()) {
            n.gather_1tok_bytes(token_id, last2, self.dtype, dst)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Zero-allocation single-graph decode + greedy argmax for `Session::write(Pick::Best)`.
    /// Reads `token_id` at text `pos`, updates `state` + `active_buf.last_hidden`, and returns the next greedy token.
    #[cfg(feature = "cuda")]
    pub(crate) fn decode_step_and_pick(&self, token_id: u32, pos: u32, state: &mut State) -> Result<u32> {
        self.run_decode_graph_step(token_id, state, |plan, past_len, last2, ng| {
            plan.launch_step_and_pick(token_id, [pos, pos, pos], past_len, last2, ng)
        })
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
        if t == 1 && trace.is_none() && given.is_none() && spent.is_none() && self.can_use_cuda_graph() && state.cuda.is_some() {
            let pos_arr = [pos[0][0], pos[1][0], pos[2][0]];
            if !sync_mtp {
                self.run_decode_graph_step(ids[0], state, |plan, past_len, last2, ng| {
                    plan.launch_step(x, ids[0], pos_arr, past_len, last2, ng)
                })?;
                return state.cuda.as_ref().unwrap().get_last_hidden();
            }
            let need_mtp_sync = self.mtp.is_some()
                && state.cuda.as_ref().is_some_and(|cs| cs.layout.has_mtp && cs.mtp_kv_len == cs.kv_len);
            // Capture pre-step `pending_h` (zeros if `kv_len == 0`) before `launch_step` overwrites it.
            let prev_h = if need_mtp_sync {
                Some(state.cuda.as_ref().unwrap().get_pending_h()?)
            } else {
                None
            };
            self.run_decode_graph_step(ids[0], state, |plan, past_len, last2, ng| {
                plan.launch_step(x, ids[0], pos_arr, past_len, last2, ng)
            })?;
            if let (Some(prev_h), Some(mtp)) = (prev_h, self.mtp.as_ref()) {
                let (cos, sin) = self.rotation(pos)?;
                let cs = state.cuda.as_mut().unwrap();
                mtp.forward_cuda(x, &prev_h, &cos, &sin, cs)?;
            }
            return state.cuda.as_ref().unwrap().get_last_hidden();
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
        }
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
                let y = n.forward_state(&h, ids, state)?;
                note("ple", Some(i), &y)?;
                h = (h + y)?;
            }
            let (input, back) = layer.mix_in.forward(&h)?;
            note("attn_mix", Some(i), &input)?;
            let (y, kind) = layer.mixer.forward_state(&input, &cos, &sin, state, i, &mut rec_idx, &mut attn_idx, ops)?;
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
        #[cfg(feature = "cuda")]
        if let Some(cs) = state.cuda.as_mut() {
            cs.kv_len += t;
            if cs.layout.has_mtp {
                if sync_mtp && given.is_none() && cs.mtp_kv_len + t == cs.kv_len
                    && let Some(mtp) = &self.mtp
                {
                    let prev_h = cs.get_pending_h()?;
                    let mtp_h = if t == 1 { prev_h } else { Tensor::cat(&[&prev_h, &h.narrow(0, 0, t - 1)?], 0)? };
                    mtp.forward_cuda(x, &mtp_h, &cos, &sin, cs)?;
                }
                cs.set_pending_h(&h.narrow(0, t - 1, 1)?)?;
            }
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
