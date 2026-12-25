//! Qwen3-TTS Talker: 28-layer causal GQA transformer with qk-norm, 1D/MRoPE, SwiGLU,
//! `text_projection`, `codec_embedding`, and `codec_head`.

use crate::nn::{Linear, rms, rotate_half, softmax_last};
use crate::tts::config::TalkerConfig;
use crate::weights::Weights;
use anyhow::Result;
use candle_core::{DType, Device, IndexOp, Tensor};

/// Standard T5/Qwen3 RMSNorm: `weight * x * rsqrt(mean(x^2) + eps)` (no `+ 1.0` offset).
pub struct TtsRmsNorm {
    weight: Tensor,
    eps: f64,
}

impl TtsRmsNorm {
    pub fn load(w: &Weights, name: &str, eps: f64) -> Result<Self> {
        let weight = w.get(&format!("{name}.weight"))?.to_dtype(DType::F32)?;
        Ok(Self { weight, eps })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        let wide = x.to_dtype(DType::F32)?;
        let y = rms(&wide, self.eps)?.broadcast_mul(&self.weight)?;
        Ok(y.to_dtype(dtype)?)
    }
}

/// Precomputed F32 cosine/sine tables for 1D RoPE (exact for Qwen3-TTS Talker since all 3 MRoPE
/// position axes equal `0, 1, 2, ...`, as well as Code Predictor and Decoder `pre_transformer`).
pub struct RopeCache {
    cos: Tensor,
    sin: Tensor,
    head_dim: usize,
    theta: f64,
    device: Device,
}

impl RopeCache {
    pub fn new(head_dim: usize, theta: f64, initial_len: usize, device: &Device) -> Result<Self> {
        let (cos, sin) = build_rope_tables(head_dim, theta, initial_len.max(64), device)?;
        Ok(Self { cos, sin, head_dim, theta, device: device.clone() })
    }

    /// Returns `(cos, sin)` of shape `[1, 1, seq, head_dim]` cast to `dtype`.
    pub fn slice(&mut self, offset: usize, seq: usize, dtype: DType) -> Result<(Tensor, Tensor)> {
        let need = offset + seq;
        if need > self.cos.dim(0)? {
            let grown = (need * 2).max(256);
            let (cos, sin) = build_rope_tables(self.head_dim, self.theta, grown, &self.device)?;
            self.cos = cos;
            self.sin = sin;
        }
        let cos = self.cos.narrow(0, offset, seq)?.to_dtype(dtype)?.unsqueeze(0)?.unsqueeze(0)?;
        let sin = self.sin.narrow(0, offset, seq)?.to_dtype(dtype)?.unsqueeze(0)?.unsqueeze(0)?;
        Ok((cos, sin))
    }
}

fn build_rope_tables(head_dim: usize, theta: f64, max_len: usize, device: &Device) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half).map(|i| 1.0 / (theta.powf((2 * i) as f64 / head_dim as f64) as f32)).collect();
    let mut cos_v = Vec::with_capacity(max_len * head_dim);
    let mut sin_v = Vec::with_capacity(max_len * head_dim);
    for pos in 0..max_len {
        let p = pos as f32;
        for &f in &inv_freq {
            cos_v.push((p * f).cos());
        }
        for &f in &inv_freq {
            cos_v.push((p * f).cos());
        }
        for &f in &inv_freq {
            sin_v.push((p * f).sin());
        }
        for &f in &inv_freq {
            sin_v.push((p * f).sin());
        }
    }
    let cos = Tensor::from_vec(cos_v, (max_len, head_dim), device)?;
    let sin = Tensor::from_vec(sin_v, (max_len, head_dim), device)?;
    Ok((cos, sin))
}

pub fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    Ok((x.broadcast_mul(cos)? + rotate_half(x)?.broadcast_mul(sin)?)?)
}

pub fn repeat_kv(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (b, kv_heads, seq, head_dim) = x.dims4()?;
    Ok(x.unsqueeze(2)?
        .expand((b, kv_heads, n_rep, seq, head_dim))?
        .reshape((b, kv_heads * n_rep, seq, head_dim))?)
}

/// Per-layer KV cache (`[1, kv_heads, len, head_dim]`).
#[derive(Clone)]
pub struct LayerKv {
    pub k: Option<Tensor>,
    pub v: Option<Tensor>,
}

impl LayerKv {
    pub fn empty() -> Self {
        Self { k: None, v: None }
    }

    pub fn len(&self) -> usize {
        self.k.as_ref().map_or(0, |k| k.dim(2).unwrap_or(0))
    }

    pub fn append(&mut self, k: Tensor, v: Tensor, sliding_window: Option<usize>) -> Result<(Tensor, Tensor)> {
        let (k, v) = match (self.k.take(), self.v.take()) {
            (Some(pk), Some(pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
            _ => (k, v),
        };
        let (k, v) = if let Some(w) = sliding_window {
            let len = k.dim(2)?;
            if len > w {
                (k.narrow(2, len - w, w)?.contiguous()?, v.narrow(2, len - w, w)?.contiguous()?)
            } else {
                (k, v)
            }
        } else {
            (k, v)
        };
        self.k = Some(k.clone());
        self.v = Some(v.clone());
        Ok((k, v))
    }
}

#[derive(Clone)]
pub struct KvCache {
    pub layers: Vec<LayerKv>,
    pub pos: usize,
}

impl KvCache {
    pub fn new(num_layers: usize) -> Self {
        Self { layers: vec![LayerKv::empty(); num_layers], pos: 0 }
    }

    pub fn clear(&mut self) {
        for l in &mut self.layers {
            l.k = None;
            l.v = None;
        }
        self.pos = 0;
    }
}

/// Causal attention mask (`[1, 1, q_len, kv_len]`), supporting optional sliding window.
pub fn causal_mask(
    q_len: usize,
    kv_len: usize,
    sliding_window: Option<usize>,
    dtype: DType,
    device: &Device,
) -> Result<Option<Tensor>> {
    if q_len == 1 && sliding_window.is_none() {
        return Ok(None);
    }
    let start = kv_len - q_len;
    let mut data = vec![0.0f32; q_len * kv_len];
    let mut any_masked = false;
    for qi in 0..q_len {
        let q_pos = start + qi;
        for ki in 0..kv_len {
            let future = ki > q_pos;
            let too_old = sliding_window.is_some_and(|w| q_pos >= w && ki <= q_pos - w);
            if future || too_old {
                data[qi * kv_len + ki] = f32::NEG_INFINITY;
                any_masked = true;
            }
        }
    }
    if !any_masked {
        return Ok(None);
    }
    Ok(Some(Tensor::from_vec(data, (1, 1, q_len, kv_len), device)?.to_dtype(dtype)?))
}

/// Shared Qwen3 decoder layer used by both the Talker (28 layers) and Code Predictor (5 layers).
pub struct Qwen3Layer {
    input_norm: TtsRmsNorm,
    post_norm: TtsRmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: TtsRmsNorm,
    k_norm: TtsRmsNorm,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl Qwen3Layer {
    pub fn load(
        w: &Weights,
        prefix: &str,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        eps: f64,
        attn_bias: bool,
    ) -> Result<Self> {
        Ok(Self {
            input_norm: TtsRmsNorm::load(w, &format!("{prefix}.input_layernorm"), eps)?,
            post_norm: TtsRmsNorm::load(w, &format!("{prefix}.post_attention_layernorm"), eps)?,
            q_proj: Linear::load(w, &format!("{prefix}.self_attn.q_proj"), attn_bias)?,
            k_proj: Linear::load(w, &format!("{prefix}.self_attn.k_proj"), attn_bias)?,
            v_proj: Linear::load(w, &format!("{prefix}.self_attn.v_proj"), attn_bias)?,
            o_proj: Linear::load(w, &format!("{prefix}.self_attn.o_proj"), attn_bias)?,
            q_norm: TtsRmsNorm::load(w, &format!("{prefix}.self_attn.q_norm"), eps)?,
            k_norm: TtsRmsNorm::load(w, &format!("{prefix}.self_attn.k_norm"), eps)?,
            gate_proj: Linear::load(w, &format!("{prefix}.mlp.gate_proj"), false)?,
            up_proj: Linear::load(w, &format!("{prefix}.mlp.up_proj"), false)?,
            down_proj: Linear::load(w, &format!("{prefix}.mlp.down_proj"), false)?,
            num_heads,
            num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        })
    }

    /// `x` is `[seq, hidden]`. Returns `[seq, hidden]`.
    pub fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        kv: &mut LayerKv,
    ) -> Result<Tensor> {
        let seq = x.dim(0)?;
        let h = self.input_norm.forward(x)?;
        let q = self
            .q_norm
            .forward(&self.q_proj.forward(&h)?.reshape((1, seq, self.num_heads, self.head_dim))?)?
            .transpose(1, 2)?;
        let k = self
            .k_norm
            .forward(&self.k_proj.forward(&h)?.reshape((1, seq, self.num_kv_heads, self.head_dim))?)?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(&h)?
            .reshape((1, seq, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        let q = apply_rope(&q, cos, sin)?;
        let k = apply_rope(&k, cos, sin)?;
        let (k, v) = kv.append(k, v, None)?;
        let n_rep = self.num_heads / self.num_kv_heads;
        let k = repeat_kv(&k, n_rep)?;
        let v = repeat_kv(&v, n_rep)?;

        let mut scores = (q.contiguous()?.matmul(&k.transpose(2, 3)?.contiguous()?)? * self.scale)?;
        if let Some(m) = mask {
            scores = scores.broadcast_add(m)?;
        }
        let probs = softmax_last(&scores)?;
        let attn = probs
            .matmul(&v.contiguous()?)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((seq, self.num_heads * self.head_dim))?;
        let x = (x + self.o_proj.forward(&attn)?)?;

        let h = self.post_norm.forward(&x)?;
        let mlp = self.down_proj.forward(&(self.gate_proj.forward(&h)?.silu()? * self.up_proj.forward(&h)?)?)?;
        Ok((x + mlp)?)
    }
}

pub struct Talker {
    pub cfg: TalkerConfig,
    text_embedding: Tensor,
    codec_embedding: Tensor,
    text_fc1: Linear,
    text_fc2: Linear,
    layers: Vec<Qwen3Layer>,
    norm: TtsRmsNorm,
    codec_head: Linear,
    rope: RopeCache,
    device: Device,
    dtype: DType,
}

impl Talker {
    pub fn load(cfg: &TalkerConfig, w: &Weights) -> Result<Self> {
        let text_embedding = w.get("talker.model.text_embedding.weight")?;
        let codec_embedding = w.get("talker.model.codec_embedding.weight")?;
        let text_fc1 = Linear::load(w, "talker.text_projection.linear_fc1", true)?;
        let text_fc2 = Linear::load(w, "talker.text_projection.linear_fc2", true)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Qwen3Layer::load(
                w,
                &format!("talker.model.layers.{i}"),
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
                cfg.attention_bias,
            )?);
        }
        let norm = TtsRmsNorm::load(w, "talker.model.norm", cfg.rms_norm_eps)?;
        let codec_head = Linear::load(w, "talker.codec_head", false)?;
        let rope = RopeCache::new(cfg.head_dim, cfg.rope_theta, 512, &w.device)?;
        Ok(Self {
            cfg: cfg.clone(),
            text_embedding,
            codec_embedding,
            text_fc1,
            text_fc2,
            layers,
            norm,
            codec_head,
            rope,
            device: w.device.clone(),
            dtype: w.dtype,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Maps text token IDs through `text_embedding` → `text_projection` (`linear_fc1 → SiLU → linear_fc2`).
    /// Returns `[ids.len(), hidden_size]`.
    pub fn project_text(&self, ids: &[u32]) -> Result<Tensor> {
        let idx = Tensor::from_slice(ids, ids.len(), &self.device)?;
        let emb = self.text_embedding.index_select(&idx, 0)?;
        let h = self.text_fc1.forward(&emb)?.silu()?;
        self.text_fc2.forward(&h)
    }

    /// Looks up Talker codec embeddings (`[ids.len(), hidden_size]`).
    pub fn embed_codec(&self, ids: &[u32]) -> Result<Tensor> {
        let idx = Tensor::from_slice(ids, ids.len(), &self.device)?;
        Ok(self.codec_embedding.index_select(&idx, 0)?)
    }

    /// Runs `inputs_embeds` (`[seq, hidden_size]`) through all 28 Talker layers with KV cache.
    /// Returns `(last_hidden [1, hidden_size], last_logits [vocab_size])`.
    pub fn forward(&mut self, inputs_embeds: &Tensor, kv: &mut KvCache) -> Result<(Tensor, Tensor)> {
        let seq = inputs_embeds.dim(0)?;
        let offset = kv.pos;
        let (cos, sin) = self.rope.slice(offset, seq, self.dtype)?;
        let mask = causal_mask(seq, offset + seq, None, self.dtype, &self.device)?;
        let mut h = inputs_embeds.clone();
        for (layer, lkv) in self.layers.iter().zip(&mut kv.layers) {
            h = layer.forward(&h, &cos, &sin, mask.as_ref(), lkv)?;
        }
        kv.pos += seq;
        let h = self.norm.forward(&h)?;
        let last_hidden = h.i(seq - 1..seq)?;
        let logits = self.codec_head.forward(&last_hidden)?.squeeze(0)?;
        Ok((last_hidden, logits))
    }
}
