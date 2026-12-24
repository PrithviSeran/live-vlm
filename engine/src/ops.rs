//! The heavy operations, behind one interface. This is the seam between the phases: Phase 1 runs them on Candle,
//! Phase 2 adds another implementation with our own GPU code and leaves everything else alone.

use crate::nn::softmax_last;
use anyhow::Result;
use candle_core::{D, DType, Device, Tensor};
use std::sync::Arc;

/// Inputs to the recurrent layer. Heads are already expanded to the number of value heads.
pub struct DeltaInput {
    /// `[heads, tokens, key_dim]`, normalised; queries also scaled.
    pub query: Tensor,
    pub key: Tensor,
    /// `[heads, tokens, value_dim]`
    pub value: Tensor,
    /// `[heads, tokens]`: log of how much of the state survives each token (never positive).
    pub decay: Tensor,
    /// `[heads, tokens]`: how strongly each token writes.
    pub beta: Tensor,
}

/// The experts' stacked weights, kept in native safetensors `[experts, out, in]` orientation for coalesced CUDA GEMV.
pub struct Experts {
    /// `[experts, 2 * inner, hidden]`
    pub gate_up: Tensor,
    /// `[experts, hidden, inner]`
    pub down: Tensor,
}

pub trait Ops: Send + Sync {
    /// Runs the recurrent layer over any number of tokens. `state` is `[heads, key_dim, value_dim]`.
    fn delta_rule(&self, x: &DeltaInput, state: &Tensor) -> Result<(Tensor, Tensor)>;

    /// Attention over the `limit` best-scoring past tokens of each new token, plus its unfinished group.
    /// `q` is `[heads, tokens, dim]`, `k` and `v` are `[past + tokens, kv_heads, dim]`, and `scores` is
    /// `[tokens, complete groups]`.
    fn sparse_attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, scores: &Tensor, limit: usize, group: usize) -> Result<Tensor>;

    /// Sends each token of `x` (`[tokens, hidden]`) to its `top_k` experts. `probs` is `[tokens, experts]`.
    fn experts(&self, x: &Tensor, probs: &Tensor, experts: &Experts, top_k: usize) -> Result<Tensor>;

    /// Whether `Moe::forward` may fuse router softmax + routed + shared experts into a single CUDA decode path.
    fn use_fused_moe(&self) -> bool {
        false
    }

    /// Whether `Recurrent::forward` may use fused CUDA Gated DeltaNet kernels (conv1d + delta rule + gated RMSNorm).
    fn use_fused_gdn(&self) -> bool {
        false
    }

    /// Whether `Model` / `Attention` may use `CudaState` static KV slabs + fused CUDA Sparse Attention kernels.
    fn use_fused_attn(&self) -> bool {
        false
    }
}

/// Phase 1: plain Candle. Correct and portable, not fast.
pub struct CandleOps;

/// Phase 2: custom CUDA kernels for heavy ops (falling back to `CandleOps` for stages not yet ported).
#[cfg(feature = "cuda")]
pub struct CudaOps;

#[cfg(feature = "cuda")]
impl Ops for CudaOps {
    fn delta_rule(&self, x: &DeltaInput, state: &Tensor) -> Result<(Tensor, Tensor)> {
        if state.device().is_cuda()
            && state.dtype() == DType::F32
            && x.key.dim(2)? <= 128
        {
            return crate::cuda::gdn_delta_rule(&x.query, &x.key, &x.value, &x.decay, &x.beta, state);
        }
        CandleOps.delta_rule(x, state)
    }

    fn sparse_attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, scores: &Tensor, limit: usize, group: usize) -> Result<Tensor> {
        let kv_heads = k.dim(1)?;
        if q.device().is_cuda()
            && matches!(q.dtype(), DType::F32 | DType::BF16)
            && scores.dtype() == DType::F32
            && q.dim(2)? <= 256
            && kv_heads > 0
            && group > 0
            && limit.is_multiple_of(group)
            && q.dim(0)?.is_multiple_of(kv_heads)
            && (q.dim(0)? / kv_heads) * 32 <= 1024
        {
            return crate::cuda::sparse_attention_ops(q, k, v, scores, limit, group);
        }
        CandleOps.sparse_attention(q, k, v, scores, limit, group)
    }

    fn experts(&self, x: &Tensor, probs: &Tensor, experts: &Experts, top_k: usize) -> Result<Tensor> {
        if x.device().is_cuda() && matches!(x.dtype(), DType::F32 | DType::BF16) {
            return crate::cuda::moe_experts(x, probs, &experts.gate_up, &experts.down, top_k);
        }
        CandleOps.experts(x, probs, experts, top_k)
    }

    fn use_fused_moe(&self) -> bool {
        true
    }

    fn use_fused_gdn(&self) -> bool {
        true
    }

    fn use_fused_attn(&self) -> bool {
        true
    }
}

/// Returns `CudaOps` on CUDA (unless `ENGINE_OPS=candle` is set for A/B debugging), otherwise `CandleOps`.
pub fn default_ops(device: &Device) -> Arc<dyn Ops> {
    #[cfg(feature = "cuda")]
    if device.is_cuda() && std::env::var("ENGINE_OPS").as_deref() != Ok("candle") {
        return Arc::new(CudaOps);
    }
    let _ = device;
    Arc::new(CandleOps)
}

/// The inverse of a batch of unit lower-triangular matrices, given their strictly lower part. Inverts the diagonal
/// blocks of size 1, 2, 4 and so on, joining two at a time: Candle has no triangular solver.
fn unit_lower_inverse(lower: &Tensor, n: usize) -> Result<Tensor> {
    let dev = lower.device();
    let mut inv = Tensor::eye(n, DType::F32, dev)?.broadcast_as(lower.shape())?.contiguous()?;
    let mut s = 1;
    while s < n {
        let mask: Vec<f32> = (0..n * n)
            .map(|at| {
                let (i, j) = (at / n, at % n);
                (i / (2 * s) == j / (2 * s) && (i / s) % 2 == 1 && (j / s) % 2 == 0) as u8 as f32
            })
            .collect();
        let corner = lower.broadcast_mul(&Tensor::from_vec(mask, (n, n), dev)?)?;
        inv = (&inv - inv.matmul(&corner)?.matmul(&inv)?)?;
        s *= 2;
    }
    Ok(inv)
}

impl Ops for CandleOps {
    fn delta_rule(&self, x: &DeltaInput, state: &Tensor) -> Result<(Tensor, Tensor)> {
        let dev = state.device();
        let (heads, tokens, kd) = x.key.dims3()?;
        // Single-token decode: direct recurrence avoids chunk padding, masks, and triangular inversion.
        if tokens == 1 {
            let kept = state.broadcast_mul(&x.decay.exp()?.unsqueeze(2)?)?;
            let written = (&x.value - x.key.matmul(&kept)?)?.broadcast_mul(&x.beta.unsqueeze(2)?)?;
            let next = (kept + x.key.reshape((heads, kd, 1))?.matmul(&written)?)?;
            return Ok((x.query.matmul(&next)?, next));
        }
        let vd = x.value.dim(2)?;
        // Tokens are handled in blocks, so a frame needs a few large operations instead of one set per token.
        let n = tokens.next_power_of_two().min(64);
        let blocks = tokens.div_ceil(n);
        let pad = blocks * n - tokens;
        let block3 = |t: &Tensor, d: usize| -> Result<Tensor> {
            Ok(t.pad_with_zeros(1, 0, pad)?.reshape((heads, blocks, n, d))?)
        };
        let block2 = |t: &Tensor| -> Result<Tensor> { Ok(t.pad_with_zeros(1, 0, pad)?.reshape((heads, blocks, n))?) };
        let (q, k, v) = (block3(&x.query, kd)?, block3(&x.key, kd)?, block3(&x.value, vd)?);
        let (decay, beta) = (block2(&x.decay)?, block2(&x.beta)?);

        let total = decay.cumsum(2)?; // log of the decay from the start of the block to each token
        let end = total.narrow(2, n - 1, 1)?;
        let tri = |strict: bool| -> Result<Tensor> {
            let m: Vec<f32> = (0..n * n).map(|at| if strict { at / n > at % n } else { at / n >= at % n } as u8 as f32).collect();
            Ok(Tensor::from_vec(m, (n, n), dev)?)
        };
        let between = total.unsqueeze(3)?.broadcast_sub(&total.unsqueeze(2)?)?.minimum(0f32)?.exp()?;

        let kt = k.transpose(2, 3)?.contiguous()?;
        let k_beta = k.broadcast_mul(&beta.unsqueeze(3)?)?;
        let v_beta = v.broadcast_mul(&beta.unsqueeze(3)?)?;
        let lower = (k_beta.matmul(&kt)? * &between)?.broadcast_mul(&tri(true)?)?;
        let within = (q.matmul(&kt)? * &between)?.broadcast_mul(&tri(false)?)?;
        let inv = unit_lower_inverse(&lower, n)?;
        let new_v = inv.matmul(&v_beta)?;
        let survive = total.exp()?.unsqueeze(3)?;
        let reads = inv.matmul(&k_beta.broadcast_mul(&survive)?)?;
        let q_decayed = q.broadcast_mul(&survive)?;
        let k_decayed = k.broadcast_mul(&end.broadcast_sub(&total)?.exp()?.unsqueeze(3)?)?;
        let block_decay = end.exp()?; // [heads, blocks, 1]

        let mut state = state.clone();
        let mut outs = Vec::with_capacity(blocks);
        for b in 0..blocks {
            let at = |t: &Tensor| -> Result<Tensor> {
                Ok(if blocks == 1 { t.squeeze(1)? } else { t.narrow(1, b, 1)?.squeeze(1)?.contiguous()? })
            };
            let written = (at(&new_v)? - at(&reads)?.matmul(&state)?)?;
            outs.push((at(&q_decayed)?.matmul(&state)? + at(&within)?.matmul(&written)?)?);
            let kept = state.broadcast_mul(&at(&block_decay)?.unsqueeze(2)?)?;
            state = (kept + at(&k_decayed)?.transpose(1, 2)?.contiguous()?.matmul(&written)?)?;
        }
        Ok((Tensor::cat(&outs, 1)?.narrow(1, 0, tokens)?, state))
    }

    fn sparse_attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, scores: &Tensor, limit: usize, group: usize) -> Result<Tensor> {
        let (heads, tokens, dim) = q.dims3()?;
        let (total, kv_heads, _) = k.dims3()?;
        let (share, scale) = (heads / kv_heads, (dim as f64).powf(-0.5));
        let complete = total / group;
        // Single-token decode: gather only selected tokens from contiguous [total, kv_heads, dim] and fold GQA into q.
        if tokens == 1 {
            let q = q.reshape((kv_heads, share, dim))?;
            let (k_use, v_use) = if complete <= limit / group {
                (k.clone(), v.clone())
            } else {
                let row: Vec<f32> = scores.squeeze(0)?.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.to_vec1()?;
                let mut groups = top(&row[..complete], limit / group);
                groups.sort_unstable();
                let mut picked = Vec::with_capacity(groups.len() * group + total - complete * group);
                for g in groups {
                    picked.extend((g * group) as u32..((g + 1) * group) as u32);
                }
                picked.extend((complete * group) as u32..total as u32);
                let n = picked.len();
                let idx = Tensor::from_vec(picked, n, q.device())?;
                (k.index_select(&idx, 0)?, v.index_select(&idx, 0)?)
            };
            let kt = k_use.permute((1, 2, 0))?.contiguous()?;
            let v_hf = v_use.transpose(0, 1)?.contiguous()?;
            let w = (q.matmul(&kt)? * scale)?;
            return Ok(softmax_last(&w)?.matmul(&v_hf)?.reshape((heads, 1, dim))?);
        }
        let mask = if complete <= limit / group {
            let past = total - tokens;
            let mut m = vec![f32::NEG_INFINITY; tokens * total];
            for t in 0..tokens {
                m[t * total..t * total + past + t + 1].fill(0.0);
            }
            m
        } else {
            select(scores, tokens, total, limit, group)?
        };
        let mask = Tensor::from_vec(mask, (1, 1, tokens, total), q.device())?.to_dtype(q.dtype())?;
        let q = q.reshape((kv_heads, share, tokens, dim))?;
        let kt = k.permute((1, 2, 0))?.contiguous()?.unsqueeze(1)?;
        let v_hf = v.transpose(0, 1)?.contiguous()?.unsqueeze(1)?;
        let w = (q.broadcast_matmul(&kt)? * scale)?.broadcast_add(&mask)?;
        Ok(softmax_last(&w)?.broadcast_matmul(&v_hf)?.reshape((heads, tokens, dim))?)
    }

    fn experts(&self, x: &Tensor, probs: &Tensor, experts: &Experts, top_k: usize) -> Result<Tensor> {
        let dev = x.device();
        // Single-token decode: gather the top-k expert tables once and run two batched matmuls.
        if x.dim(0)? == 1 {
            let row: Vec<f32> = probs.squeeze(0)?.to_device(&Device::Cpu)?.to_vec1()?;
            let best = top(&row, top_k);
            let sum: f32 = best.iter().map(|&e| row[e]).sum();
            let k = best.len();
            let idx = Tensor::from_vec(best.iter().map(|&e| e as u32).collect(), k, dev)?;
            let weights = Tensor::from_vec(best.iter().map(|&e| row[e] / sum).collect(), (k, 1), dev)?.to_dtype(x.dtype())?;
            let y = x.unsqueeze(0)?.repeat((k, 1, 1))?.matmul(&experts.gate_up.index_select(&idx, 0)?.transpose(1, 2)?)?;
            let parts = y.chunk(2, D::Minus1)?;
            let y = (parts[0].silu()? * &parts[1])?.matmul(&experts.down.index_select(&idx, 0)?.transpose(1, 2)?)?.squeeze(1)?;
            return Ok(y.broadcast_mul(&weights)?.sum_keepdim(0)?);
        }
        let rows: Vec<Vec<f32>> = probs.to_device(&Device::Cpu)?.to_vec2()?;
        let count = experts.gate_up.dim(0)?;
        let mut jobs: Vec<(Vec<u32>, Vec<f32>)> = vec![Default::default(); count];
        for (t, row) in rows.iter().enumerate() {
            let best = top(row, top_k);
            let sum: f32 = best.iter().map(|&e| row[e]).sum();
            for e in best {
                jobs[e].0.push(t as u32);
                jobs[e].1.push(row[e] / sum);
            }
        }
        let mut out = x.zeros_like()?;
        for (e, (tokens, weights)) in jobs.into_iter().enumerate().filter(|(_, j)| !j.0.is_empty()) {
            let n = tokens.len();
            let tokens = Tensor::from_vec(tokens, n, dev)?;
            let weights = Tensor::from_vec(weights, (n, 1), dev)?.to_dtype(x.dtype())?;
            let y = x.index_select(&tokens, 0)?.matmul(&experts.gate_up.get(e)?.t()?)?;
            let parts = y.chunk(2, D::Minus1)?;
            let y = (parts[0].silu()? * &parts[1])?.matmul(&experts.down.get(e)?.t()?)?;
            out = out.index_add(&tokens, &y.broadcast_mul(&weights)?, 0)?;
        }
        Ok(out)
    }
}

/// The positions of the `k` largest values. Equal values keep the earliest first, always: leaving that open made the
/// official code give different answers for the same text read in pieces.
fn top(row: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..row.len()).collect();
    // Adding zero turns -0.0 into 0.0, so the two count as equal.
    let by = |a: &usize, b: &usize| (row[*b] + 0.0).total_cmp(&(row[*a] + 0.0)).then(a.cmp(b));
    if k < order.len() {
        order.select_nth_unstable_by(k, by);
        order.truncate(k);
    }
    order.sort_unstable_by(by);
    order
}

/// Builds the attention mask: 0 where a new token may look, minus infinity elsewhere.
fn select(scores: &Tensor, tokens: usize, total: usize, limit: usize, group: usize) -> Result<Vec<f32>> {
    let rows: Vec<Vec<f32>> = scores.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.to_vec2()?;
    let past = total - tokens;
    let mut mask = vec![f32::NEG_INFINITY; tokens * total];
    for t in 0..tokens {
        let seen = past + t + 1; // including the token itself
        let complete = seen / group;
        let row = &mut mask[t * total..(t + 1) * total];
        for g in top(&rows[t][..complete], limit / group) {
            row[g * group..(g + 1) * group].fill(0.0);
        }
        row[complete * group..seen].fill(0.0);
    }
    Ok(mask)
}
