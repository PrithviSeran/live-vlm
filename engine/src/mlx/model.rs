//! Apple Silicon MLX implementation of Qwen4-35B-A3B (`MlxModel`) and CoW-safe `MlxState`.
//!
//! Covers all Qwen4 hybrid components:
//! - 4-stream hyper-connection `MlxStreamMix` + `add_back`
//! - 30 Gated DeltaNet (`MlxRecurrent`) layers with FP32 recurrent state
//! - 10 Sparse Attention (`MlxAttention`) layers with static 32k CoW-safe KV/index slabs + GPU top-k
//! - 40 MoE (`MlxMoe`) layers using `mlx_gather_qmm` (quantized) / `mlx_gather_mm` (dense)
//! - Layer-1 PLE n-gram (`MlxNgram`) backed by zero-GPU-RAM disk `pread` lookups

use crate::config::{Config, TextConfig};
use crate::mlx::ffi::{self, Array, DType};
use crate::mlx::weights::{MlxLinear, MlxWeights, MmapPleTable};
use crate::model::Positions;
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, VecDeque};

/// Layer-by-layer trace outputs (recorded only during parity verification).
pub type MlxTrace = BTreeMap<String, Array>;

// ---------------------------------------------------------------- building blocks

struct MlxRmsNorm {
    scale: Array, // F32, stored weight + 1.0
    groups: i32,
    eps: f32,
}

impl MlxRmsNorm {
    fn load(w: &MlxWeights, name: &str, groups: usize, eps: f64) -> Result<Self> {
        let one = Array::from_f32(1.0);
        let scale = w.get_f32(&format!("{name}.weight"))?.add(&one)?;
        Ok(Self { scale, groups: groups as i32, eps: eps as f32 })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let dt = x.dtype();
        let wide = x.astype(DType::Float32)?;
        let y = if self.groups == 1 {
            wide.fast_rms_norm(Some(&self.scale), self.eps)?
        } else {
            let shape = wide.shape();
            let last = *shape.last().context("empty shape")?;
            let size = last / self.groups;
            let mut grouped = shape[..shape.len() - 1].to_vec();
            grouped.push(self.groups);
            grouped.push(size);
            wide.reshape(&grouped)?
                .fast_rms_norm(None, self.eps)?
                .reshape(&shape)?
                .mul(&self.scale)?
        };
        y.astype(dt)
    }
}

fn l2norm_f32(x: &Array) -> Result<Array> {
    let eps = Array::from_f32(1e-6);
    let inv = x.square()?.sum_axis(-1, true)?.add(&eps)?.rsqrt()?;
    x.mul(&inv)
}

fn rotate_half(x: &Array) -> Result<Array> {
    let last = x.ndim() - 1;
    let half = x.dim(last as i32) / 2;
    let first = x.narrow(last, 0, half)?;
    let second = x.narrow(last, half, half)?;
    Array::concat(&[&second.neg()?, &first], last as i32)
}

/// Rotates the first `cos.dim(1)` dimensions of `x` (`[tokens, heads, dim]`).
fn rotate_partial(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    let dim = x.dim(2);
    let rotary = cos.dim(1);
    let cos = cos.expand_dims(1)?;
    let sin = sin.expand_dims(1)?;
    let head = x.narrow(2, 0, rotary)?;
    let rot = head.mul(&cos)?.add(&rotate_half(&head)?.mul(&sin)?)?;
    if rotary == dim {
        Ok(rot)
    } else {
        let tail = x.narrow(2, rotary, dim - rotary)?;
        Array::concat(&[&rot, &tail], 2)
    }
}

/// Causal depthwise 1D convolution over `[tokens, channels]`, matching `nn.rs:causal_conv`.
/// `past` has shape `[(kernel - 1) * dilation, channels]`, `weight` has shape `[kernel, channels]`.
fn causal_conv(x: &Array, past: &Array, weight: &Array, dilation: i32) -> Result<(Array, Array)> {
    let tokens = x.dim(0);
    let kernel = weight.dim(0);
    let keep = past.dim(0);
    let joined = Array::concat(&[past, x], 0)?;
    let out = if tokens == 1 && dilation == 1 {
        joined.mul(weight)?.sum_axis(0, true)?
    } else {
        let mut acc = joined.narrow(0, 0, tokens)?.mul(&weight.narrow(0, 0, 1)?)?;
        for j in 1..kernel {
            let slice = joined.narrow(0, j * dilation, tokens)?;
            let wj = weight.narrow(0, j, 1)?;
            acc = acc.add(&slice.mul(&wj)?)?;
        }
        acc
    };
    let next_past = joined.narrow(0, joined.dim(0) - keep, keep)?.deep_copy()?;
    Ok((out, next_past))
}

fn load_conv_weight(w: &MlxWeights, name: &str) -> Result<Array> {
    // `[channels, 1, kernel]` -> `[kernel, channels]`
    w.get(&format!("{name}.weight"))?.squeeze(1)?.transpose()
}

// ---------------------------------------------------------------- StreamMix

struct MlxStreamMix {
    norm: MlxRmsNorm,
    down: MlxLinear,
    back: Option<MlxLinear>,
    up: MlxLinear,
    streams: i32,
}

impl MlxStreamMix {
    fn load(w: &MlxWeights, name: &str, c: &TextConfig, has_back: bool) -> Result<Self> {
        Ok(Self {
            norm: MlxRmsNorm::load(w, &format!("{name}.hc_norm"), c.hc_count, c.rms_norm_eps)?,
            down: w.linear(&format!("{name}.input_mix_weight_down"), false)?,
            back: if has_back { Some(w.linear(&format!("{name}.block_inject_weight"), false)?) } else { None },
            up: w.linear(&format!("{name}.input_mix_weight_up"), false)?,
            streams: c.hc_count as i32,
        })
    }

    fn forward(&self, x: &Array) -> Result<(Array, Option<Array>)> {
        let t = x.dim(0);
        let wide = x.dim(1);
        let dt = x.dtype();
        let inv_n = Array::from_f32(1.0 / self.streams as f32).astype(dt)?;
        let normed = self.norm.forward(x)?;
        let low = self.down.forward(&normed)?.mul(&inv_n)?.silu()?;
        // Keep sigmoid in FP32 to avoid 16-bit underflow on small gates (see nn.rs:141-152).
        let weight = self.up.forward(&low)?.astype(DType::Float32)?.sigmoid()?.astype(dt)?;
        let mixed = weight
            .mul(&normed)?
            .reshape(&[t, self.streams, wide / self.streams])?
            .mean_axis(1, false)?;
        let back = match &self.back {
            Some(b) => {
                let two = Array::from_f32(2.0);
                let g = b.forward(&normed)?.mul(&inv_n)?.astype(DType::Float32)?.sigmoid()?.mul(&two)?.astype(dt)?;
                Some(g)
            }
            None => None,
        };
        Ok((mixed, back))
    }
}

fn add_back(streams: &Array, out: &Array, back: &Array) -> Result<Array> {
    let spread = out.expand_dims(1)?.mul(&back.expand_dims(2)?)?.flatten(1, -1)?;
    streams.add(&spread)
}

// ---------------------------------------------------------------- Gated DeltaNet

struct MlxRecurrent {
    in_qkv: MlxLinear,
    in_z: MlxLinear,
    in_a: MlxLinear,
    in_b: MlxLinear,
    out: MlxLinear,
    conv: Array,
    decay: Array,   // F32 exp(A_log)
    dt_bias: Array, // F32
    norm: Array,    // F32
    eps: f32,
    key_heads: i32,
    heads: i32,
    kd: i32,
    vd: i32,
}

impl MlxRecurrent {
    fn load(w: &MlxWeights, name: &str, c: &TextConfig) -> Result<Self> {
        Ok(Self {
            in_qkv: w.linear(&format!("{name}.in_proj_qkv"), false)?,
            in_z: w.linear(&format!("{name}.in_proj_z"), false)?,
            in_a: w.linear(&format!("{name}.in_proj_a"), false)?,
            in_b: w.linear(&format!("{name}.in_proj_b"), false)?,
            out: w.linear(&format!("{name}.out_proj"), false)?,
            conv: load_conv_weight(w, &format!("{name}.conv1d"))?,
            decay: w.get_f32(&format!("{name}.A_log"))?.exp()?,
            dt_bias: w.get_f32(&format!("{name}.dt_bias"))?,
            norm: w.get_f32(&format!("{name}.norm.weight"))?,
            eps: c.rms_norm_eps as f32,
            key_heads: c.linear_num_key_heads as i32,
            heads: c.linear_num_value_heads as i32,
            kd: c.linear_key_head_dim as i32,
            vd: c.linear_value_head_dim as i32,
        })
    }

    fn channels(&self) -> i32 {
        2 * self.key_heads * self.kd + self.heads * self.vd
    }

    fn forward(&self, x: &Array, memory: &mut Array, conv_past: &mut Array) -> Result<Array> {
        let t = x.dim(0);
        let dt = x.dtype();
        let qkv = self.in_qkv.forward(x)?;
        let z = self.in_z.forward(x)?;
        let a = self.in_a.forward(x)?;
        let b = self.in_b.forward(x)?;

        let (conv_out, next_past) = causal_conv(&qkv, conv_past, &self.conv, 1)?;
        *conv_past = next_past;

        let mixed = conv_out.silu()?.astype(DType::Float32)?;
        let keys_w = self.key_heads * self.kd;
        let share = self.heads / self.key_heads;

        let split_qk = |from: i32| -> Result<Array> {
            let h = mixed
                .narrow(1, from, keys_w)?
                .reshape(&[t, self.key_heads, 1, self.kd])?
                .broadcast_to(&[t, self.key_heads, share, self.kd])?
                .reshape(&[t, self.heads, self.kd])?
                .swapaxes(0, 1)?;
            l2norm_f32(&h)
        };

        let q_scale = Array::from_f32((self.kd as f32).powf(-0.5));
        let query = split_qk(0)?.mul(&q_scale)?;
        let key = split_qk(keys_w)?;
        let value = mixed
            .narrow(1, 2 * keys_w, self.heads * self.vd)?
            .reshape(&[t, self.heads, self.vd])?
            .swapaxes(0, 1)?;

        let rate = a.astype(DType::Float32)?.add(&self.dt_bias)?.softplus()?;
        let decay = rate.mul(&self.decay)?.neg()?.transpose()?; // [heads, t]
        let beta = b.astype(DType::Float32)?.sigmoid()?.transpose()?; // [heads, t]

        let (y, next_mem) = delta_rule_f32(&query, &key, &value, &decay, &beta, memory)?;
        *memory = next_mem;

        let y = y.swapaxes(0, 1)?.fast_rms_norm(Some(&self.norm), self.eps)?;
        let gate = z.astype(DType::Float32)?.reshape(&[t, self.heads, self.vd])?.sigmoid()?;
        let gated = y.mul(&gate)?.flatten(1, -1)?.astype(dt)?;
        self.out.forward(&gated)
    }
}

/// Exact inverse of a batch of unit lower-triangular matrices via block doubling (matching `ops.rs:124-137`).
fn unit_lower_inverse(lower: &Array, n: usize) -> Result<Array> {
    let shape = lower.shape();
    let mut inv = Array::eye(n as i32, DType::Float32)?.broadcast_to(&shape)?;
    let mut s = 1usize;
    while s < n {
        let mask: Vec<f32> = (0..n * n)
            .map(|at| {
                let (i, j) = (at / n, at % n);
                (i / (2 * s) == j / (2 * s) && !(i / s).is_multiple_of(2) && (j / s).is_multiple_of(2)) as u8 as f32
            })
            .collect();
        let m = Array::from_slice_f32(&mask, &[n as i32, n as i32])?;
        let corner = lower.mul(&m)?;
        let delta = inv.matmul(&corner)?.matmul(&inv)?;
        inv = inv.sub(&delta)?;
        s *= 2;
    }
    Ok(inv)
}

/// Exact F32 Gated DeltaNet recurrence: direct 4-op step at `t == 1`, chunk-64 WY prefill at `t > 1`.
fn delta_rule_f32(
    query: &Array,
    key: &Array,
    value: &Array,
    decay: &Array,
    beta: &Array,
    state: &Array,
) -> Result<(Array, Array)> {
    let heads = key.dim(0);
    let tokens = key.dim(1) as usize;
    let kd = key.dim(2);
    let vd = value.dim(2);

    if tokens == 1 {
        let kept = state.mul(&decay.exp()?.expand_dims(2)?)?;
        let written = value.sub(&key.matmul(&kept)?)?.mul(&beta.expand_dims(2)?)?;
        let next = kept.add(&key.reshape(&[heads, kd, 1])?.matmul(&written)?)?;
        return Ok((query.matmul(&next)?, next));
    }

    let n = tokens.next_power_of_two().min(64);
    let blocks = tokens.div_ceil(n);
    let pad = (blocks * n - tokens) as i32;
    let zero = Array::from_f32(0.0);

    let block3 = |t: &Array, d: i32| -> Result<Array> {
        let p = if pad > 0 { t.pad_axis(1, 0, pad, &zero)? } else { t.clone() };
        p.reshape(&[heads, blocks as i32, n as i32, d])
    };
    let block2 = |t: &Array| -> Result<Array> {
        let p = if pad > 0 { t.pad_axis(1, 0, pad, &zero)? } else { t.clone() };
        p.reshape(&[heads, blocks as i32, n as i32])
    };

    let q = block3(query, kd)?;
    let k = block3(key, kd)?;
    let v = block3(value, vd)?;
    let dec = block2(decay)?;
    let bet = block2(beta)?;

    let total = dec.cumsum_axis(2)?;
    let end = total.narrow(2, (n - 1) as i32, 1)?;
    let tri = |strict: bool| -> Result<Array> {
        let m: Vec<f32> = (0..n * n)
            .map(|at| if strict { at / n > at % n } else { at / n >= at % n } as u8 as f32)
            .collect();
        Array::from_slice_f32(&m, &[n as i32, n as i32])
    };
    let between = total.expand_dims(3)?.sub(&total.expand_dims(2)?)?.minimum(&zero)?.exp()?;

    let kt = k.swapaxes(2, 3)?;
    let k_beta = k.mul(&bet.expand_dims(3)?)?;
    let v_beta = v.mul(&bet.expand_dims(3)?)?;
    let lower = k_beta.matmul(&kt)?.mul(&between)?.mul(&tri(true)?)?;
    let within = q.matmul(&kt)?.mul(&between)?.mul(&tri(false)?)?;
    let inv = unit_lower_inverse(&lower, n)?;
    let new_v = inv.matmul(&v_beta)?;
    let survive = total.exp()?.expand_dims(3)?;
    let reads = inv.matmul(&k_beta.mul(&survive)?)?;
    let q_decayed = q.mul(&survive)?;
    let k_decayed = k.mul(&end.sub(&total)?.exp()?.expand_dims(3)?)?;
    let block_decay = end.exp()?; // [heads, blocks, 1]

    let mut cur = state.clone();
    let mut outs = Vec::with_capacity(blocks);
    for b in 0..blocks as i32 {
        let at = |t: &Array| -> Result<Array> {
            if blocks == 1 {
                t.squeeze(1)
            } else {
                t.narrow(1, b, 1)?.squeeze(1)
            }
        };
        let written = at(&new_v)?.sub(&at(&reads)?.matmul(&cur)?)?;
        let out_b = at(&q_decayed)?.matmul(&cur)?.add(&at(&within)?.matmul(&written)?)?;
        outs.push(out_b);
        let kept = cur.mul(&at(&block_decay)?.expand_dims(2)?)?;
        cur = kept.add(&at(&k_decayed)?.swapaxes(1, 2)?.matmul(&written)?)?;
    }
    let refs: Vec<&Array> = outs.iter().collect();
    let cat = Array::concat(&refs, 1)?.narrow(1, 0, tokens as i32)?;
    Ok((cat, cur))
}

// ---------------------------------------------------------------- Sparse Attention

struct MlxAttention {
    q_proj: MlxLinear,
    k_proj: MlxLinear,
    v_proj: MlxLinear,
    search_proj: MlxLinear,
    out: MlxLinear,
    q_norm: MlxRmsNorm,
    k_norm: MlxRmsNorm,
    search_q_norm: MlxRmsNorm,
    search_k_norm: MlxRmsNorm,
    heads: i32,
    kv_heads: i32,
    dim: i32,
    search_heads: i32,
    search_dim: i32,
    limit: usize,
    group: usize,
}

impl MlxAttention {
    fn load(w: &MlxWeights, name: &str, c: &TextConfig) -> Result<Self> {
        let norm = |n: &str| MlxRmsNorm::load(w, &format!("{name}.{n}"), 1, c.rms_norm_eps);
        Ok(Self {
            q_proj: w.linear(&format!("{name}.q_proj"), false)?,
            k_proj: w.linear(&format!("{name}.k_proj"), false)?,
            v_proj: w.linear(&format!("{name}.v_proj"), false)?,
            search_proj: w.linear(&format!("{name}.indexer.index_qk_proj"), false)?,
            out: w.linear(&format!("{name}.o_proj"), false)?,
            q_norm: norm("q_norm")?,
            k_norm: norm("k_norm")?,
            search_q_norm: norm("indexer.q_layernorm")?,
            search_k_norm: norm("indexer.k_layernorm")?,
            heads: c.num_attention_heads as i32,
            kv_heads: c.num_key_value_heads as i32,
            dim: c.head_dim as i32,
            search_heads: c.indexer_n_heads as i32,
            search_dim: c.indexer_head_dim as i32,
            limit: c.indexer_budget,
            group: c.indexer_compress_ratio,
        })
    }

    fn forward(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        slab: &mut MlxAttnSlab,
        tail: &mut Array,
        kv_len: usize,
    ) -> Result<Array> {
        let t = x.dim(0);
        let dt = x.dtype();
        let past = kv_len;
        let total = past + t as usize;
        ensure!(total <= slab.cap, "KV slab capacity {} exceeded (need {total})", slab.cap);

        let q_gate = self.q_proj.forward(x)?.reshape(&[t, self.heads, 2 * self.dim])?;
        let q_raw = q_gate.narrow(2, 0, self.dim)?;
        let gate = q_gate.narrow(2, self.dim, self.dim)?.flatten(1, -1)?;
        let q = rotate_partial(&self.q_norm.forward(&q_raw)?, cos, sin)?;

        let k_raw = self.k_proj.forward(x)?.reshape(&[t, self.kv_heads, self.dim])?;
        let v_raw = self.v_proj.forward(x)?.reshape(&[t, self.kv_heads, self.dim])?;
        let k_rot = rotate_partial(&self.k_norm.forward(&k_raw)?, cos, sin)?;

        // CoW-safe in-place append into exclusive live slabs (refcount == 1).
        let k_slab = std::mem::replace(&mut slab.keys, Array::from_f32(0.0));
        slab.keys = k_slab.slice_update(&k_rot, &[past as i32, 0, 0], &[total as i32, self.kv_heads, self.dim])?;
        let v_slab = std::mem::replace(&mut slab.values, Array::from_f32(0.0));
        slab.values = v_slab.slice_update(&v_raw, &[past as i32, 0, 0], &[total as i32, self.kv_heads, self.dim])?;

        // Indexer group keys (1 key per `group` complete tokens).
        let search = self.search_proj.forward(x)?;
        let wide = self.search_heads * self.search_dim;
        let sq = search.narrow(1, 0, wide)?.reshape(&[t, self.search_heads, self.search_dim])?;
        let sq = rotate_partial(&self.search_q_norm.forward(&sq)?, cos, sin)?.astype(DType::Float32)?;

        let sk_new = Array::concat(&[&search.narrow(1, wide, self.search_dim)?, cos, sin], 1)?;
        let waiting = if tail.dim(0) == 0 {
            sk_new
        } else {
            Array::concat(&[tail, &sk_new], 0)?
        };
        let have = waiting.dim(0) as usize;
        let width = waiting.dim(1);
        let new_groups = have / self.group;
        let complete_before = past / self.group;
        let complete_after = total / self.group;
        debug_assert_eq!(complete_before + new_groups, complete_after);

        if new_groups > 0 {
            let g = waiting
                .narrow(0, 0, (new_groups * self.group) as i32)?
                .reshape(&[new_groups as i32, self.group as i32, width])?;
            let mean = g
                .narrow(2, 0, self.search_dim)?
                .astype(DType::Float32)?
                .mean_axis(1, false)?
                .astype(dt)?;
            let first = g.narrow(1, 0, 1)?.squeeze(1)?;
            let r = cos.dim(1);
            let k_idx = self.search_k_norm.forward(&mean)?.expand_dims(1)?;
            let k_idx = rotate_partial(
                &k_idx,
                &first.narrow(1, self.search_dim, r)?,
                &first.narrow(1, self.search_dim + r, r)?,
            )?
            .squeeze(1)?
            .astype(DType::Float32)?;
            let idx_slab = std::mem::replace(&mut slab.index, Array::from_f32(0.0));
            slab.index = idx_slab.slice_update(
                &k_idx,
                &[complete_before as i32, 0],
                &[complete_after as i32, self.search_dim],
            )?;
        }
        let rem = have - new_groups * self.group;
        *tail = if rem == 0 {
            Array::zeros(&[0, width], dt)?
        } else {
            waiting.narrow(0, (new_groups * self.group) as i32, rem as i32)?.deep_copy()?
        };

        // Sparse attention via MLX fast_sdpa.
        let scale = (self.dim as f32).powf(-0.5);
        let budget_groups = self.limit / self.group;
        let y = if complete_after <= budget_groups {
            // Everything fits inside the sparse budget: attend directly over `[0..total]`.
            let q_sdpa = q.swapaxes(0, 1)?.expand_dims(0)?; // [1, H, T, D]
            let k_sdpa = slab.keys.narrow(0, 0, total as i32)?.swapaxes(0, 1)?.expand_dims(0)?;
            let v_sdpa = slab.values.narrow(0, 0, total as i32)?.swapaxes(0, 1)?.expand_dims(0)?;
            if t == 1 {
                Array::fast_sdpa(&q_sdpa, &k_sdpa, &v_sdpa, scale, "", None)?
            } else if past == 0 {
                Array::fast_sdpa(&q_sdpa, &k_sdpa, &v_sdpa, scale, "causal", None)?
            } else {
                let mut mask = vec![f32::NEG_INFINITY; t as usize * total];
                for ti in 0..t as usize {
                    mask[ti * total..ti * total + past + ti + 1].fill(0.0);
                }
                let m = Array::from_slice_f32(&mask, &[1, 1, t, total as i32])?.astype(dt)?;
                Array::fast_sdpa(&q_sdpa, &k_sdpa, &v_sdpa, scale, "array", Some(&m))?
            }
        } else {
            let idx_keys = slab.index.narrow(0, 0, complete_after as i32)?.transpose()?;
            let inv_sqrt = Array::from_f32((self.search_dim as f32).powf(-0.5));
            let s = sq
                .reshape(&[t * self.search_heads, self.search_dim])?
                .matmul(&idx_keys)?
                .relu()?;
            let scores = s.reshape(&[t, self.search_heads, complete_after as i32])?.sum_axis(1, false)?.mul(&inv_sqrt)?;

            if t == 1 {
                // Single-token decode: GPU top-k group gather + fast_sdpa (zero CPU sync!).
                let neg_scores = scores.squeeze(0)?.neg()?;
                // argsort on Metal is stable; sort ascending on -scores -> highest first, lowest index on ties.
                let order = neg_scores.argsort_axis(0)?;
                let top_g = order.narrow(0, 0, budget_groups as i32)?;
                let g_arr = Array::from_i32(self.group as i32).astype(DType::Uint32)?;
                let offsets = Array::arange(0.0, self.group as f64, 1.0, DType::Uint32)?.expand_dims(0)?;
                let picked_groups = top_g.astype(DType::Uint32)?.expand_dims(1)?.mul(&g_arr)?.add(&offsets)?.flatten(0, -1)?;
                let tail_start = (complete_after * self.group) as i32;
                let picked = if tail_start < total as i32 {
                    let tail_idx = Array::arange(tail_start as f64, total as f64, 1.0, DType::Uint32)?;
                    Array::concat(&[&picked_groups, &tail_idx], 0)?
                } else {
                    picked_groups
                };
                let k_sel = slab.keys.take_axis(&picked, 0)?.swapaxes(0, 1)?.expand_dims(0)?;
                let v_sel = slab.values.take_axis(&picked, 0)?.swapaxes(0, 1)?.expand_dims(0)?;
                let q_sdpa = q.swapaxes(0, 1)?.expand_dims(0)?;
                Array::fast_sdpa(&q_sdpa, &k_sel, &v_sel, scale, "", None)?
            } else {
                // Prefill with exact deterministic causal group selection (matching `ops.rs:select`).
                let score_vec = scores.to_vec_f32()?;
                let mut mask = vec![f32::NEG_INFINITY; t as usize * total];
                for ti in 0..t as usize {
                    let seen = past + ti + 1;
                    let comp = seen / self.group;
                    let srow = &score_vec[ti * complete_after..ti * complete_after + comp];
                    let mrow = &mut mask[ti * total..(ti + 1) * total];
                    for g in top_deterministic(srow, budget_groups) {
                        mrow[g * self.group..(g + 1) * self.group].fill(0.0);
                    }
                    mrow[comp * self.group..seen].fill(0.0);
                }
                let q_sdpa = q.swapaxes(0, 1)?.expand_dims(0)?;
                let k_sdpa = slab.keys.narrow(0, 0, total as i32)?.swapaxes(0, 1)?.expand_dims(0)?;
                let v_sdpa = slab.values.narrow(0, 0, total as i32)?.swapaxes(0, 1)?.expand_dims(0)?;
                // Chunk query blocks if needed to keep mask buffer compact on long prefills.
                let chunk = 64usize;
                if (t as usize) <= chunk {
                    let m = Array::from_slice_f32(&mask, &[1, 1, t, total as i32])?.astype(dt)?;
                    Array::fast_sdpa(&q_sdpa, &k_sdpa, &v_sdpa, scale, "array", Some(&m))?
                } else {
                    let mut parts = Vec::with_capacity((t as usize).div_ceil(chunk));
                    let mut q0 = 0usize;
                    while q0 < t as usize {
                        let len = (t as usize - q0).min(chunk);
                        let q_sub = q_sdpa.narrow(2, q0 as i32, len as i32)?;
                        let m_sub = Array::from_slice_f32(&mask[q0 * total..(q0 + len) * total], &[1, 1, len as i32, total as i32])?
                            .astype(dt)?;
                        parts.push(Array::fast_sdpa(&q_sub, &k_sdpa, &v_sdpa, scale, "array", Some(&m_sub))?);
                        q0 += len;
                    }
                    let refs: Vec<&Array> = parts.iter().collect();
                    Array::concat(&refs, 2)?
                }
            }
        };

        // `[1, H, T, D]` -> `[T, H * D]` * sigmoid(gate) -> `o_proj`
        let y = y.squeeze(0)?.swapaxes(0, 1)?.flatten(1, -1)?;
        let g = gate.astype(DType::Float32)?.sigmoid()?.astype(dt)?;
        self.out.forward(&y.mul(&g)?)
    }
}

/// Deterministic top-k indices matching `ops.rs:top` (descending value, `-0.0 == 0.0`, lowest index first).
fn top_deterministic(row: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..row.len()).collect();
    let by = |a: &usize, b: &usize| (row[*b] + 0.0).total_cmp(&(row[*a] + 0.0)).then(a.cmp(b));
    if k < order.len() {
        order.select_nth_unstable_by(k, by);
        order.truncate(k);
    }
    order.sort_unstable_by(by);
    order
}

// ---------------------------------------------------------------- MoE (256 experts + shared)

enum MlxExperts {
    /// Unquantized stacked weights: `gate_up_t: [E, hidden, 2*inner]`, `down_t: [E, inner, hidden]`.
    DenseStacked { gate_up_t: Array, down_t: Array },
    /// Unquantized split weights (mlx-lm layout): `[E, hidden, inner]` each.
    DenseSplit { gate_t: Array, up_t: Array, down_t: Array },
    /// Affine quantized stacked weights (`[E, out, packed_in]` for `gather_qmm(..., transpose=true)`).
    QuantStacked {
        gu_w: Array,
        gu_s: Array,
        gu_b: Option<Array>,
        d_w: Array,
        d_s: Array,
        d_b: Option<Array>,
        group_size: i32,
        bits: i32,
    },
    /// Affine quantized split weights (`gate_proj`, `up_proj`, `down_proj`).
    QuantSplit {
        g_w: Array,
        g_s: Array,
        g_b: Option<Array>,
        u_w: Array,
        u_s: Array,
        u_b: Option<Array>,
        d_w: Array,
        d_s: Array,
        d_b: Option<Array>,
        group_size: i32,
        bits: i32,
    },
}

impl MlxExperts {
    fn load(w: &MlxWeights, name: &str, c: &TextConfig) -> Result<Self> {
        let p = format!("{name}.experts");
        let has_stacked = w.has(&format!("{p}.gate_up_proj")) || w.has(&format!("{p}.gate_up_proj.weight"));
        if has_stacked {
            let gu_key = if w.has(&format!("{p}.gate_up_proj")) {
                format!("{p}.gate_up_proj")
            } else {
                format!("{p}.gate_up_proj.weight")
            };
            let d_key = if w.has(&format!("{p}.down_proj")) {
                format!("{p}.down_proj")
            } else {
                format!("{p}.down_proj.weight")
            };
            let gu_scales_key = format!("{p}.gate_up_proj.scales");
            if w.has(&gu_scales_key) {
                let gu_w = w.raw(&gu_key)?;
                let gu_s = w.get(&gu_scales_key)?;
                let gu_b = w.has(&format!("{p}.gate_up_proj.biases")).then(|| w.get(&format!("{p}.gate_up_proj.biases"))).transpose()?;
                let d_w = w.raw(&d_key)?;
                let d_s = w.get(&format!("{p}.down_proj.scales"))?;
                let d_b = w.has(&format!("{p}.down_proj.biases")).then(|| w.get(&format!("{p}.down_proj.biases"))).transpose()?;
                let (group_size, bits) = w.infer_quant_params(&gu_w, &gu_s)?;
                ensure!(gu_w.dim(0) as usize == c.num_experts, "{name}: wrong expert count");
                return Ok(Self::QuantStacked { gu_w, gu_s, gu_b, d_w, d_s, d_b, group_size, bits });
            }
            let gu = w.get(&gu_key)?;
            let d = w.get(&d_key)?;
            ensure!(gu.dim(0) as usize == c.num_experts, "{name}: wrong expert count");
            return Ok(Self::DenseStacked { gate_up_t: gu.swapaxes(1, 2)?, down_t: d.swapaxes(1, 2)? });
        }

        // Split `gate_proj` / `up_proj` / `down_proj` layout (common in mlx-community conversions).
        let g_scales_key = format!("{p}.gate_proj.scales");
        if w.has(&g_scales_key) {
            let g_w = w.raw(&format!("{p}.gate_proj.weight"))?;
            let g_s = w.get(&g_scales_key)?;
            let g_b = w.has(&format!("{p}.gate_proj.biases")).then(|| w.get(&format!("{p}.gate_proj.biases"))).transpose()?;
            let u_w = w.raw(&format!("{p}.up_proj.weight"))?;
            let u_s = w.get(&format!("{p}.up_proj.scales"))?;
            let u_b = w.has(&format!("{p}.up_proj.biases")).then(|| w.get(&format!("{p}.up_proj.biases"))).transpose()?;
            let d_w = w.raw(&format!("{p}.down_proj.weight"))?;
            let d_s = w.get(&format!("{p}.down_proj.scales"))?;
            let d_b = w.has(&format!("{p}.down_proj.biases")).then(|| w.get(&format!("{p}.down_proj.biases"))).transpose()?;
            let (group_size, bits) = w.infer_quant_params(&g_w, &g_s)?;
            ensure!(g_w.dim(0) as usize == c.num_experts, "{name}: wrong expert count");
            return Ok(Self::QuantSplit { g_w, g_s, g_b, u_w, u_s, u_b, d_w, d_s, d_b, group_size, bits });
        }

        let g = w.get(&format!("{p}.gate_proj.weight"))?;
        let u = w.get(&format!("{p}.up_proj.weight"))?;
        let d = w.get(&format!("{p}.down_proj.weight"))?;
        ensure!(g.dim(0) as usize == c.num_experts, "{name}: wrong expert count");
        Ok(Self::DenseSplit { gate_t: g.swapaxes(1, 2)?, up_t: u.swapaxes(1, 2)?, down_t: d.swapaxes(1, 2)? })
    }

    /// Runs `x` (`[T, hidden]`) through selected experts `rhs_indices` (`[T, top_k]` u32) and
    /// combines outputs with normalized FP32 weights `weights` (`[T, top_k]`).
    fn forward(&self, x: &Array, rhs_indices: &Array, weights: &Array) -> Result<Array> {
        let t = x.dim(0);
        let top_k = rhs_indices.dim(1);
        let hidden = x.dim(1);
        let dt = x.dtype();
        let sorted = false; // Sorted grouped GEMM optimization can be enabled in Stage M5 for large T.
        // Shape `[T, 1, 1, hidden]` broadcasts against `rhs_indices: [T, top_k]` in MLX gather_{mm,qmm}.
        let x_in = x.reshape(&[t, 1, 1, hidden])?;

        let expert_out = match self {
            Self::DenseStacked { gate_up_t, down_t } => {
                let gu = x_in.gather_mm(gate_up_t, None, Some(rhs_indices), sorted)?; // [T, top_k, 1, 2*inner]
                let half = gu.dim(3) / 2;
                let gate = gu.narrow(3, 0, half)?;
                let up = gu.narrow(3, half, half)?;
                let act = gate.silu()?.mul(&up)?; // [T, top_k, 1, inner]
                act.gather_mm(down_t, None, Some(rhs_indices), sorted)?
            }
            Self::DenseSplit { gate_t, up_t, down_t } => {
                let gate = x_in.gather_mm(gate_t, None, Some(rhs_indices), sorted)?;
                let up = x_in.gather_mm(up_t, None, Some(rhs_indices), sorted)?;
                let act = gate.silu()?.mul(&up)?;
                act.gather_mm(down_t, None, Some(rhs_indices), sorted)?
            }
            Self::QuantStacked { gu_w, gu_s, gu_b, d_w, d_s, d_b, group_size, bits } => {
                let gu = x_in.gather_qmm(gu_w, gu_s, gu_b.as_ref(), None, Some(rhs_indices), true, *group_size, *bits, sorted)?;
                let half = gu.dim(3) / 2;
                let gate = gu.narrow(3, 0, half)?;
                let up = gu.narrow(3, half, half)?;
                let act = gate.silu()?.mul(&up)?;
                act.gather_qmm(d_w, d_s, d_b.as_ref(), None, Some(rhs_indices), true, *group_size, *bits, sorted)?
            }
            Self::QuantSplit { g_w, g_s, g_b, u_w, u_s, u_b, d_w, d_s, d_b, group_size, bits } => {
                let gate = x_in.gather_qmm(g_w, g_s, g_b.as_ref(), None, Some(rhs_indices), true, *group_size, *bits, sorted)?;
                let up = x_in.gather_qmm(u_w, u_s, u_b.as_ref(), None, Some(rhs_indices), true, *group_size, *bits, sorted)?;
                let act = gate.silu()?.mul(&up)?;
                act.gather_qmm(d_w, d_s, d_b.as_ref(), None, Some(rhs_indices), true, *group_size, *bits, sorted)?
            }
        };

        // `[T, top_k, 1, hidden]` -> `[T, top_k, hidden]` weighted sum in FP32 (exact reduction).
        let out_f32 = expert_out.reshape(&[t, top_k, hidden])?.astype(DType::Float32)?;
        let w_f32 = weights.astype(DType::Float32)?.expand_dims(2)?;
        out_f32.mul(&w_f32)?.sum_axis(1, false)?.astype(dt)
    }
}

struct MlxMoe {
    router: MlxLinear,
    shared_gate_proj: MlxLinear,
    experts: MlxExperts,
    shared_gate: MlxLinear,
    shared_up: MlxLinear,
    shared_down: MlxLinear,
    top_k: i32,
}

impl MlxMoe {
    fn load(w: &MlxWeights, name: &str, c: &TextConfig) -> Result<Self> {
        Ok(Self {
            router: w.linear(&format!("{name}.gate"), false)?,
            shared_gate_proj: w.linear(&format!("{name}.shared_expert_gate"), false)?,
            experts: MlxExperts::load(w, name, c)?,
            shared_gate: w.linear(&format!("{name}.shared_expert.gate_proj"), false)?,
            shared_up: w.linear(&format!("{name}.shared_expert.up_proj"), false)?,
            shared_down: w.linear(&format!("{name}.shared_expert.down_proj"), false)?,
            top_k: c.num_experts_per_tok as i32,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let dt = x.dtype();
        let logits = self.router.forward(x)?.astype(DType::Float32)?;
        let probs = logits.softmax_axis(-1, true)?;
        // Deterministic top-k on GPU: argsort(-probs) puts highest first, lowest index first on ties.
        let order = probs.neg()?.argsort_axis(-1)?;
        let top_idx = order.narrow(1, 0, self.top_k)?.astype(DType::Uint32)?;
        let top_p = probs.take_along_axis(&top_idx, 1)?;
        let norm_w = top_p.div(&top_p.sum_axis(1, true)?)?;

        let routed = self.experts.forward(x, &top_idx, &norm_w)?;

        let shared_act = self.shared_gate.forward(x)?.silu()?.mul(&self.shared_up.forward(x)?)?;
        let shared = self.shared_down.forward(&shared_act)?;
        let sg = self.shared_gate_proj.forward(x)?.astype(DType::Float32)?.sigmoid()?.astype(dt)?;
        routed.add(&shared.mul(&sg)?)
    }
}

// ---------------------------------------------------------------- PLE N-gram (Layer 1)

struct MlxNgram {
    table: MmapPleTable,
    multipliers: Vec<i64>,
    sizes: Vec<i64>,
    offsets: Vec<i64>,
    per_ngram: usize,
    eos: u32,
    key: MlxLinear,
    value: MlxLinear,
    key_norm: MlxRmsNorm,
    query_norm: MlxRmsNorm,
    conv_norm: MlxRmsNorm,
    conv: Array,
    streams: i32,
    dilation: i32,
}

impl MlxNgram {
    fn load(w: &MlxWeights, name: &str, c: &TextConfig) -> Result<Self> {
        let table_prefix = format!("{name}.ple_embedding");
        let table = w.open_ple_table(&table_prefix, c.split_ngram_parts)?;
        let ints = |n: &str| -> Result<Vec<i64>> { w.raw(&format!("{table_prefix}.{n}"))?.to_vec_i64() };
        let norm = |n: &str| MlxRmsNorm::load(w, &format!("{name}.{n}"), c.hc_count, c.rms_norm_eps);
        Ok(Self {
            table,
            multipliers: ints("layer_multipliers")?,
            sizes: ints("ngram_heads_vocab_sizes")?,
            offsets: ints("ngram_heads_offsets")?,
            per_ngram: c.heads_per_ngram,
            eos: c.eos_token_id,
            key: w.linear(&format!("{name}.key_proj"), false)?,
            value: w.linear(&format!("{name}.value_proj"), false)?,
            key_norm: norm("norm_key")?,
            query_norm: norm("norm_query")?,
            conv_norm: norm("norm_conv")?,
            conv: load_conv_weight(w, &format!("{name}.conv1d"))?,
            streams: c.hc_count as i32,
            dilation: c.ngram_size as i32,
        })
    }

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

    fn forward(&self, x: &Array, ids: &[u32], last: [u32; 2], past: &mut Array) -> Result<Array> {
        let t = x.dim(0);
        let wide = x.dim(1);
        let hidden = wide / self.streams;
        let dt = x.dtype();
        let e = self.table.lookup(&self.rows(ids, last), ids.len(), dt)?;

        let shape = [t, self.streams, hidden];
        let key = self.key_norm.forward(&self.key.forward(&e)?)?.reshape(&shape)?;
        let query = self.query_norm.forward(x)?.reshape(&shape)?;
        let inv_sqrt = Array::from_f32((hidden as f32).powf(-0.5));
        let match_ = key.mul(&query)?.astype(DType::Float32)?.sum_axis(-1, true)?.mul(&inv_sqrt)?;
        let eps = Array::from_f32(1e-6);
        let strength = match_.abs()?.maximum(&eps)?.sqrt()?.mul(&match_.sign()?)?;
        let gate = strength.sigmoid()?.astype(dt)?;

        let value = self.value.forward(&e)?.expand_dims(1)?.broadcast_to(&shape)?;
        let gated = value.mul(&gate)?.flatten(1, -1)?;
        let (near, next_past) = causal_conv(&self.conv_norm.forward(&gated)?, past, &self.conv, self.dilation)?;
        *past = next_past;
        gated.add(&near.silu()?)
    }
}

// ---------------------------------------------------------------- State & CoW-Safe Snapshots

/// Exclusive live static KV + index slabs for one attention layer.
/// Never cloned into snapshots (`refcount == 1` guarantees zero-copy in-place `slice_update`).
pub struct MlxAttnSlab {
    pub keys: Array,   // [cap, kv_heads, dim]
    pub values: Array, // [cap, kv_heads, dim]
    pub index: Array,  // [cap / group, search_dim] F32
    pub cap: usize,
}

/// Snapshot of only the fixed-size mutable state (~65 MB for Qwen4-35B-A3B).
/// Never holds references to KV/index slabs!
#[derive(Clone)]
pub struct MlxStateSnapshot {
    memories: Vec<Array>,
    convs: Vec<Array>,
    tails: Vec<Array>,
    ngram_conv: Option<Array>,
    pub kv_len: usize,
    pub last: [u32; 2],
    pub tokens: usize,
}

/// Saved prefix of the live KV/index slabs right after the system prompt (`set_base` / `restart`).
#[derive(Clone)]
pub struct MlxBaseState {
    pub(crate) snap: MlxStateSnapshot,
    base_keys: Vec<Array>,   // [base_kv_len, kv_heads, dim]
    base_values: Vec<Array>, // [base_kv_len, kv_heads, dim]
    base_index: Vec<Array>,  // [base_complete, search_dim]
}

/// Live recurrent + static-slab attention state for an open incremental session.
pub struct MlxState {
    memories: Vec<Array>,
    convs: Vec<Array>,
    attn_slabs: Vec<MlxAttnSlab>,
    tails: Vec<Array>,
    ngram_conv: Option<Array>,
    pub kv_len: usize,
    pub last: [u32; 2],
    pub tokens: usize,
    group: usize,
}

impl MlxState {
    /// Captures a lightweight snapshot (`~65 MB`, zero KV slab refs).
    pub fn snapshot(&self) -> Result<MlxStateSnapshot> {
        let clone_vec = |v: &[Array]| -> Result<Vec<Array>> { v.iter().map(|a| a.deep_copy()).collect() };
        Ok(MlxStateSnapshot {
            memories: clone_vec(&self.memories)?,
            convs: clone_vec(&self.convs)?,
            tails: clone_vec(&self.tails)?,
            ngram_conv: self.ngram_conv.as_ref().map(|a| a.deep_copy()).transpose()?,
            kv_len: self.kv_len,
            last: self.last,
            tokens: self.tokens,
        })
    }

    /// Restores recurrent/conv/tail state and truncates live KV slabs logically via `kv_len`.
    pub fn restore(&mut self, snap: &MlxStateSnapshot) -> Result<()> {
        let clone_vec = |v: &[Array]| -> Result<Vec<Array>> { v.iter().map(|a| a.deep_copy()).collect() };
        self.memories = clone_vec(&snap.memories)?;
        self.convs = clone_vec(&snap.convs)?;
        self.tails = clone_vec(&snap.tails)?;
        self.ngram_conv = snap.ngram_conv.as_ref().map(|a| a.deep_copy()).transpose()?;
        self.kv_len = snap.kv_len;
        self.last = snap.last;
        self.tokens = snap.tokens;
        Ok(())
    }

    /// Saves the system-prompt prefix (`[0..kv_len]`) for later `restart()` compaction.
    pub fn save_base(&self) -> Result<MlxBaseState> {
        let snap = self.snapshot()?;
        let len = self.kv_len as i32;
        let comp = (self.kv_len / self.group) as i32;
        let mut base_keys = Vec::with_capacity(self.attn_slabs.len());
        let mut base_values = Vec::with_capacity(self.attn_slabs.len());
        let mut base_index = Vec::with_capacity(self.attn_slabs.len());
        for s in &self.attn_slabs {
            base_keys.push(s.keys.narrow(0, 0, len)?.deep_copy()?);
            base_values.push(s.values.narrow(0, 0, len)?.deep_copy()?);
            base_index.push(s.index.narrow(0, 0, comp)?.deep_copy()?);
        }
        Ok(MlxBaseState { snap, base_keys, base_values, base_index })
    }

    /// Restores the saved system-prompt base into the exclusive live slabs.
    pub fn restore_base(&mut self, base: &MlxBaseState) -> Result<()> {
        self.restore(&base.snap)?;
        let len = base.snap.kv_len as i32;
        let comp = (base.snap.kv_len / self.group) as i32;
        for (i, s) in self.attn_slabs.iter_mut().enumerate() {
            if len > 0 {
                let kv_h = s.keys.dim(1);
                let dim = s.keys.dim(2);
                let k = std::mem::replace(&mut s.keys, Array::from_f32(0.0));
                s.keys = k.slice_update(&base.base_keys[i], &[0, 0, 0], &[len, kv_h, dim])?;
                let v = std::mem::replace(&mut s.values, Array::from_f32(0.0));
                s.values = v.slice_update(&base.base_values[i], &[0, 0, 0], &[len, kv_h, dim])?;
            }
            if comp > 0 {
                let sd = s.index.dim(1);
                let idx = std::mem::replace(&mut s.index, Array::from_f32(0.0));
                s.index = idx.slice_update(&base.base_index[i], &[0, 0], &[comp, sd])?;
            }
        }
        Ok(())
    }

    /// Evaluates all live state arrays in a single MLX batch (avoids lazy graph growth across decode steps).
    pub fn eval_all(&self) -> Result<()> {
        let mut refs: Vec<&Array> = Vec::with_capacity(self.memories.len() * 2 + self.attn_slabs.len() * 4 + 1);
        for a in &self.memories {
            refs.push(a);
        }
        for a in &self.convs {
            refs.push(a);
        }
        for s in &self.attn_slabs {
            refs.push(&s.keys);
            refs.push(&s.values);
            refs.push(&s.index);
        }
        for a in &self.tails {
            refs.push(a);
        }
        if let Some(nc) = &self.ngram_conv {
            refs.push(nc);
        }
        ffi::eval_all(&refs)
    }

    /// Triggers asynchronous evaluation of all live state arrays + `extra` (overlaps GPU & host).
    pub fn async_eval_with(&self, extra: &[&Array]) -> Result<()> {
        let mut refs: Vec<&Array> = Vec::with_capacity(self.memories.len() * 2 + self.attn_slabs.len() * 4 + 1 + extra.len());
        for a in &self.memories {
            refs.push(a);
        }
        for a in &self.convs {
            refs.push(a);
        }
        for s in &self.attn_slabs {
            refs.push(&s.keys);
            refs.push(&s.values);
            refs.push(&s.index);
        }
        for a in &self.tails {
            refs.push(a);
        }
        if let Some(nc) = &self.ngram_conv {
            refs.push(nc);
        }
        refs.extend_from_slice(extra);
        ffi::async_eval_all(&refs)
    }

    /// Flattens every remembered state tensor for exact bit/numerical comparison in tests.
    pub fn values_f32(&self) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::new();
        for a in &self.memories {
            out.push(a.to_vec_f32()?);
        }
        for a in &self.convs {
            out.push(a.to_vec_f32()?);
        }
        let len = self.kv_len as i32;
        let comp = (self.kv_len / self.group) as i32;
        for (s, t) in self.attn_slabs.iter().zip(&self.tails) {
            out.push(s.keys.narrow(0, 0, len)?.to_vec_f32()?);
            out.push(s.values.narrow(0, 0, len)?.to_vec_f32()?);
            out.push(s.index.narrow(0, 0, comp)?.to_vec_f32()?);
            out.push(t.to_vec_f32()?);
        }
        if let Some(nc) = &self.ngram_conv {
            out.push(nc.to_vec_f32()?);
        }
        out.push(vec![self.last[0] as f32, self.last[1] as f32, self.tokens as f32]);
        Ok(out)
    }
}

// ---------------------------------------------------------------- Model

enum MlxMixer {
    Recurrent(MlxRecurrent),
    Attention(MlxAttention),
}

struct MlxLayer {
    ngram: Option<MlxNgram>,
    mix_in: MlxStreamMix,
    mixer: MlxMixer,
    moe_in: MlxStreamMix,
    moe: MlxMoe,
}

pub struct MlxModel {
    pub config: TextConfig,
    embed: Array,
    layers: Vec<MlxLayer>,
    last_mix: MlxStreamMix,
    head: MlxLinear,
    pub dtype: DType,
    inv_freq: Vec<(usize, f32)>,
}

impl MlxModel {
    pub fn load(config: &Config, w: &MlxWeights) -> Result<Self> {
        let c = &config.text_config;
        let root = "model.language_model";
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for (i, kind) in c.layer_types.iter().enumerate() {
            let name = format!("{root}.layers.{i}");
            layers.push(MlxLayer {
                ngram: if c.ple_layer_ids.contains(&(i + 1)) {
                    Some(MlxNgram::load(w, &format!("{name}.ple"), c)?)
                } else {
                    None
                },
                mix_in: MlxStreamMix::load(w, &format!("{name}.attn_hyper_connection"), c, true)?,
                mixer: match kind.as_str() {
                    "linear_attention" => MlxMixer::Recurrent(MlxRecurrent::load(w, &format!("{name}.linear_attn"), c)?),
                    _ => MlxMixer::Attention(MlxAttention::load(w, &format!("{name}.self_attn"), c)?),
                },
                moe_in: MlxStreamMix::load(w, &format!("{name}.mlp_hyper_connection"), c, true)?,
                moe: MlxMoe::load(w, &format!("{name}.mlp"), c)?,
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

        // Support either dense or quantized embed_tokens (dequantize rows on lookup if quantized, or standard take).
        let embed_key = format!("{root}.embed_tokens.weight");
        let embed = if w.has(&format!("{root}.embed_tokens.scales")) {
            // Rare: quantized embed_tokens; load raw and dequantize once or handle via weights.
            bail!("quantized embed_tokens is not yet implemented; keep embed_tokens unquantized or add dequantize");
        } else {
            w.get(&embed_key)?
        };

        Ok(Self {
            embed,
            layers,
            last_mix: MlxStreamMix::load(w, &format!("{root}.hyper_connection_mixer"), c, false)?,
            head: w.linear("lm_head", false)?,
            dtype: w.dtype,
            inv_freq,
            config: c.clone(),
        })
    }

    pub fn start(&self) -> Result<MlxState> {
        let cap = if self.config.vocab_size > 10_000 { 32_768 } else { 4_096 };
        self.start_with_cap(cap)
    }

    pub fn start_with_cap(&self, cap: usize) -> Result<MlxState> {
        let c = &self.config;
        let mut memories = Vec::new();
        let mut convs = Vec::new();
        let mut attn_slabs = Vec::new();
        let mut tails = Vec::new();
        let rot_dim = (2 * self.inv_freq.len()) as i32;

        for l in &self.layers {
            match &l.mixer {
                MlxMixer::Recurrent(r) => {
                    memories.push(Array::zeros(&[r.heads, r.kd, r.vd], DType::Float32)?);
                    convs.push(Array::zeros(&[(c.linear_conv_kernel_dim - 1) as i32, r.channels()], self.dtype)?);
                }
                MlxMixer::Attention(a) => {
                    let keys = Array::zeros(&[cap as i32, a.kv_heads, a.dim], self.dtype)?;
                    let values = Array::zeros(&[cap as i32, a.kv_heads, a.dim], self.dtype)?;
                    let index = Array::zeros(&[(cap / a.group) as i32, a.search_dim], DType::Float32)?;
                    attn_slabs.push(MlxAttnSlab { keys, values, index, cap });
                    tails.push(Array::zeros(&[0, a.search_dim + 2 * rot_dim], self.dtype)?);
                }
            }
        }
        let has_ngram = self.layers.iter().any(|l| l.ngram.is_some());
        let history = ((c.ple_conv_kernel_size - 1) * c.ngram_size) as i32;
        let ngram_conv = if has_ngram {
            Some(Array::zeros(&[history, (c.hc_count * c.hidden_size) as i32], self.dtype)?)
        } else {
            None
        };
        let state = MlxState {
            memories,
            convs,
            attn_slabs,
            tails,
            ngram_conv,
            kv_len: 0,
            last: [c.eos_token_id; 2],
            tokens: 0,
            group: c.indexer_compress_ratio,
        };
        // Materialize initial slabs once so CoW refcount == 1 holds from the very first slice_update.
        state.eval_all()?;
        Ok(state)
    }

    pub fn embed(&self, ids: &[u32]) -> Result<Array> {
        let idx = Array::from_slice_u32(ids, &[ids.len() as i32])?;
        self.embed.take_axis(&idx, 0)
    }

    fn rotation(&self, pos: &Positions) -> Result<(Array, Array)> {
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
        let shape = [t as i32, (2 * half) as i32];
        Ok((
            Array::from_slice_f32(&cos, &shape)?.astype(self.dtype)?,
            Array::from_slice_f32(&sin, &shape)?.astype(self.dtype)?,
        ))
    }

    pub fn read(
        &self,
        x: &Array,
        ids: &[u32],
        pos: &Positions,
        state: &mut MlxState,
        trace: Option<&mut MlxTrace>,
    ) -> Result<Array> {
        self.run(x, ids, pos, state, trace, None)
    }

    pub fn read_timed(
        &self,
        x: &Array,
        ids: &[u32],
        pos: &Positions,
        state: &mut MlxState,
        spent: &mut BTreeMap<&'static str, f64>,
    ) -> Result<Array> {
        self.run(x, ids, pos, state, None, Some(spent))
    }

    fn run(
        &self,
        x: &Array,
        ids: &[u32],
        pos: &Positions,
        state: &mut MlxState,
        mut trace: Option<&mut MlxTrace>,
        mut spent: Option<&mut BTreeMap<&'static str, f64>>,
    ) -> Result<Array> {
        let t = ids.len();
        ensure!(t > 0 && x.dim(0) as usize == t && pos.iter().all(|p| p.len() == t), "ids, positions and embeddings must line up");
        let (timed, mut since) = (spent.is_some(), std::time::Instant::now());
        let mut note = |name: &'static str, layer: Option<usize>, v: &Array| -> Result<()> {
            if let Some(tr) = trace.as_deref_mut() {
                tr.insert(layer.map_or(name.to_string(), |i| format!("layers.{i}.{name}")), v.clone());
            }
            if let Some(sp) = spent.as_deref_mut() {
                v.eval()?;
                ffi::synchronize()?;
                *sp.entry(name).or_default() += since.elapsed().as_secs_f64();
                since = std::time::Instant::now();
            }
            Ok(())
        };

        let (cos, sin) = self.rotation(pos)?;
        let mut h = x.tile(&[1, self.config.hc_count as i32])?;
        if timed {
            note("start", None, &h)?;
        }

        let (mut rec_i, mut attn_i) = (0usize, 0usize);
        for (i, layer) in self.layers.iter().enumerate() {
            if let (Some(n), Some(past)) = (&layer.ngram, &mut state.ngram_conv) {
                let y = n.forward(&h, ids, state.last, past)?;
                note("ple", Some(i), &y)?;
                h = h.add(&y)?;
            }
            let (input, back) = layer.mix_in.forward(&h)?;
            note("attn_mix", Some(i), &input)?;

            let (y, kind) = match &layer.mixer {
                MlxMixer::Recurrent(r) => {
                    let y = r.forward(&input, &mut state.memories[rec_i], &mut state.convs[rec_i])?;
                    rec_i += 1;
                    (y, "recurrent")
                }
                MlxMixer::Attention(a) => {
                    let y = a.forward(&input, &cos, &sin, &mut state.attn_slabs[attn_i], &mut state.tails[attn_i], state.kv_len)?;
                    attn_i += 1;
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
            let y = layer.moe.forward(&input)?;
            note("mlp", Some(i), &y)?;
            h = add_back(&h, &y, &back.expect("layers feed back"))?;
            note(if timed { "add_back" } else { "layer" }, Some(i), &h)?;
        }

        state.kv_len += t;
        state.last = if t >= 2 { [ids[t - 2], ids[t - 1]] } else { [state.last[1], ids[0]] };
        state.tokens += t;

        let out = self.last_mix.forward(&h)?.0;
        note("final", None, &out)?;
        Ok(out)
    }

    pub fn logits(&self, hidden: &Array) -> Result<Array> {
        self.head.forward(hidden)
    }

    pub fn kinds(&self) -> [usize; 3] {
        [
            self.layers.iter().filter(|l| matches!(l.mixer, MlxMixer::Recurrent(_))).count(),
            self.layers.iter().filter(|l| matches!(l.mixer, MlxMixer::Attention(_))).count(),
            self.layers.iter().filter(|l| l.ngram.is_some()).count(),
        ]
    }
}

// ---------------------------------------------------------------- Session / Ring Buffer Helper

/// Ring-buffered snapshot pool helper (used by `MlxMind` in Stage M3).
pub struct MlxSnapshotRing<Meta> {
    snaps: VecDeque<(u64, MlxStateSnapshot, Meta)>,
    next_id: u64,
    keep: usize,
}

impl<Meta: Clone> MlxSnapshotRing<Meta> {
    pub fn new(keep: usize) -> Self {
        Self { snaps: VecDeque::with_capacity(keep), next_id: 0, keep }
    }

    pub fn push(&mut self, state: &MlxState, meta: Meta) -> Result<u64> {
        let id = self.next_id;
        self.next_id += 1;
        let snap = state.snapshot()?;
        self.snaps.push_back((id, snap, meta));
        if self.snaps.len() > self.keep {
            self.snaps.pop_front();
        }
        Ok(id)
    }

    /// Restores snapshot `id`, invalidating all later snapshots.
    /// Returns `Err` (never panics) if `id` was evicted from the ring buffer.
    pub fn restore(&mut self, id: u64, state: &mut MlxState) -> Result<Meta> {
        let at = self
            .snaps
            .iter()
            .position(|(i, _, _)| *i == id)
            .context("this snapshot is gone")?;
        self.snaps.truncate(at + 1);
        let (_, snap, meta) = &self.snaps[at];
        state.restore(snap)?;
        Ok(meta.clone())
    }

    pub fn clear(&mut self) {
        self.snaps.clear();
    }
}
