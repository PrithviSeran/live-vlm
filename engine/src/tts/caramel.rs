//! Pure-Rust Caramel-2 (`naklecha/caramel-2`, Apache-2.0) streaming text-to-speech engine on
//! `candle-core = 0.11.1` (CPU / Metal / CUDA).
//!
//! Architecture (1:1 faithful to official `naklecha/caramel-2/caramel.py`):
//!   - `base_lm`: 14-layer causal GQA Transformer (hidden=2048, 16Q/2KV, head_dim=128, LongRoPE)
//!   - `residual_lm`: 4-layer causal GQA Transformer (hidden=2048, 16Q/2KV, no RoPE)
//!   - `feat_encoder`: 12-layer non-causal Transformer over `[special_token, patch_size=4]`
//!   - `estimator` (Flow Matching DiT): 12-layer non-causal Transformer over 11 tokens (`[mu(2), t(1), cond(4), x(4)]`)
//!     run with rescaled CFG for 6 Euler steps (`steps=7, zero=1`) in streaming mode
//!   - `fsq_layer`: `out_proj(round(tanh(in_proj(x)) * scale) / scale)`
//!   - `vocoder`: 48 kHz strictly causal BigVGAN-style vocoder (`rates = [8, 6, 5, 2, 2, 2]` = 1,920 samples/latent,
//!     4 latents/patch = 7,680 samples @ 48 kHz = 160 ms/patch), downsampled 2:1 to 24 kHz (`3,840` samples/patch)
//!     with zero external dependencies.

use crate::nn::{Linear, rms, rotate_half, softmax_last};
use crate::speak::Voice;
use crate::tts::sanitize_for_tts;
use crate::tts::talker::{KvCache, LayerKv, causal_mask, repeat_kv};
use crate::weights::Weights;
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, IndexOp, Tensor, safetensors::MmapedSafetensors};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

const BOS_ID: u32 = 1;
const AUDIO_START_ID: u32 = 101;
const PAUSE_200_ID: u32 = 73442;
const PAUSE_500_ID: u32 = 73443;
const PAUSE_900_ID: u32 = 73444;

// ---------------------------------------------------------------- Config

#[derive(Debug, Clone, Deserialize)]
pub struct CaramelConfig {
    pub model: String,
    pub sample_rate: usize,
    pub patch_size: usize,
    pub feat_dim: usize,
    pub max_length: usize,
    pub fsq_dim: usize,
    pub fsq_scale: usize,
    pub backbone: BackboneConfig,
    pub encoder: LocalTransformerConfig,
    pub flow: LocalTransformerConfig,
    pub vocoder_rates: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BackboneConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_eps: f64,
    pub rope_theta: f64,
    pub max_pos: usize,
    pub rope_orig_max_pos: usize,
    pub rope_short_factor: Vec<f64>,
    pub rope_long_factor: Vec<f64>,
    pub residual_layers: usize,
    #[serde(default)]
    pub residual_no_rope: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LocalTransformerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl CaramelConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    pub fn is_caramel_dir(dir: &Path) -> bool {
        let cfg = dir.join("config.json");
        let Ok(text) = std::fs::read_to_string(cfg) else { return false };
        text.contains("\"caramel-2\"") || dir.join("voices.safetensors").exists()
    }
}

// ---------------------------------------------------------------- Tokenizer

pub struct CaramelTokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
}

#[derive(Deserialize)]
struct HfTokFile {
    model: HfTokModel,
}

#[derive(Deserialize)]
struct HfTokModel {
    vocab: HashMap<String, u32>,
    merges: Vec<MergeEntry>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MergeEntry {
    Str(String),
    Pair(String, String),
}

impl CaramelTokenizer {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let parsed: HfTokFile = serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        let mut merges = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, entry) in parsed.model.merges.into_iter().enumerate() {
            match entry {
                MergeEntry::Str(s) => {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
                MergeEntry::Pair(a, b) => {
                    merges.insert((a, b), rank);
                }
            }
        }
        Ok(Self { vocab: parsed.model.vocab, merges })
    }

    /// Encodes text with `<p:200>`, `<p:500>`, `<p:900>` pause tags, matching `CaramelTokenizer.encode`.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            return vec![];
        }
        let mut ids = vec![BOS_ID];
        let mut rest = collapsed.as_str();
        while !rest.is_empty() {
            let next_tag = [("<p:200>", PAUSE_200_ID), ("<p:500>", PAUSE_500_ID), ("<p:900>", PAUSE_900_ID)]
                .iter()
                .filter_map(|&(tag, id)| rest.find(tag).map(|pos| (pos, tag.len(), id)))
                .min_by_key(|&(pos, _, _)| pos);
            match next_tag {
                Some((pos, len, tag_id)) => {
                    let before = rest[..pos].trim();
                    if !before.is_empty() {
                        self.encode_plain(before, &mut ids);
                    }
                    ids.push(tag_id);
                    rest = &rest[pos + len..];
                }
                None => {
                    let trimmed = rest.trim();
                    if !trimmed.is_empty() {
                        self.encode_plain(trimmed, &mut ids);
                    }
                    break;
                }
            }
        }
        ids
    }

    fn encode_plain(&self, chunk: &str, out: &mut Vec<u32>) {
        // Normalizer: prepend '▁' and replace ' ' with '▁'.
        let normalized = format!("\u{2581}{}", chunk.replace(' ', "\u{2581}"));
        let mut word: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();
        if word.len() > 1 {
            loop {
                let mut best_rank = usize::MAX;
                let mut best_pair: Option<(String, String)> = None;
                for pair in word.windows(2) {
                    if let Some(&rank) = self.merges.get(&(pair[0].clone(), pair[1].clone())) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_pair = Some((pair[0].clone(), pair[1].clone()));
                        }
                    }
                }
                let Some((first, second)) = best_pair else { break };
                let mut merged = Vec::with_capacity(word.len());
                let mut i = 0;
                while i < word.len() {
                    if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                        let mut combined = String::with_capacity(first.len() + second.len());
                        combined.push_str(&first);
                        combined.push_str(&second);
                        merged.push(combined);
                        i += 2;
                    } else {
                        merged.push(word[i].clone());
                        i += 1;
                    }
                }
                word = merged;
                if word.len() <= 1 {
                    break;
                }
            }
        }
        for piece in word {
            if let Some(&id) = self.vocab.get(&piece) {
                out.push(id);
            } else {
                // Byte fallback `<0xXX>` or `<unk>` (0).
                for b in piece.as_bytes() {
                    let key = format!("<0x{b:02X}>");
                    out.push(self.vocab.get(&key).copied().unwrap_or(0));
                }
            }
        }
    }
}

// ---------------------------------------------------------------- LongRoPE & Transformer blocks

struct LongRope {
    cos: Tensor, // [max_len, head_dim] F32
    sin: Tensor, // [max_len, head_dim] F32
}

impl LongRope {
    fn new(
        head_dim: usize,
        theta: f64,
        max_pos: usize,
        orig_max_pos: usize,
        short_factor: &[f64],
        long_factor: &[f64],
        cache_len: usize,
        device: &Device,
    ) -> Result<Self> {
        let half = head_dim / 2;
        let scale = max_pos as f64 / orig_max_pos as f64;
        let factor = if scale > 1.0 {
            (1.0 + scale.ln() / (orig_max_pos as f64).ln()).sqrt()
        } else {
            1.0
        };
        let ext = if max_pos > orig_max_pos { long_factor } else { short_factor };
        let inv_freq: Vec<f64> = (0..half)
            .map(|i| 1.0 / theta.powf((2 * i) as f64 / head_dim as f64))
            .collect();
        let mut cos_v = Vec::with_capacity(cache_len * head_dim);
        let mut sin_v = Vec::with_capacity(cache_len * head_dim);
        for pos in 0..cache_len {
            let p = pos as f64;
            for i in 0..half {
                let ang = p * (1.0 / ext[i]) * inv_freq[i];
                cos_v.push((ang.cos() * factor) as f32);
            }
            for i in 0..half {
                let ang = p * (1.0 / ext[i]) * inv_freq[i];
                cos_v.push((ang.cos() * factor) as f32);
            }
            for i in 0..half {
                let ang = p * (1.0 / ext[i]) * inv_freq[i];
                sin_v.push((ang.sin() * factor) as f32);
            }
            for i in 0..half {
                let ang = p * (1.0 / ext[i]) * inv_freq[i];
                sin_v.push((ang.sin() * factor) as f32);
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cos_v, (cache_len, head_dim), device)?,
            sin: Tensor::from_vec(sin_v, (cache_len, head_dim), device)?,
        })
    }

    /// Returns `(cos, sin)` of shape `[1, 1, seq, head_dim]` in F32.
    fn slice(&self, offset: usize, seq: usize) -> Result<(Tensor, Tensor)> {
        let cos = self.cos.narrow(0, offset, seq)?.unsqueeze(0)?.unsqueeze(0)?;
        let sin = self.sin.narrow(0, offset, seq)?.unsqueeze(0)?.unsqueeze(0)?;
        Ok((cos, sin))
    }
}

fn apply_rope_f32(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let dt = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let y = (xf.broadcast_mul(cos)? + rotate_half(&xf)?.broadcast_mul(sin)?)?;
    Ok(y.to_dtype(dt)?)
}

struct RmsNormPlain {
    weight: Tensor,
    eps: f64,
}

impl RmsNormPlain {
    fn load(w: &Weights, name: &str, eps: f64) -> Result<Self> {
        Ok(Self { weight: w.get(&format!("{name}.weight"))?.to_dtype(DType::F32)?, eps })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let wide = x.to_dtype(DType::F32)?;
        Ok(rms(&wide, self.eps)?.broadcast_mul(&self.weight)?.to_dtype(dt)?)
    }
}

struct CaramelBlock {
    input_norm: RmsNormPlain,
    post_norm: RmsNormPlain,
    qkv_proj: Linear,
    o_proj: Linear,
    gate_up_proj: Linear,
    down_proj: Linear,
    q_dim: usize,
    kv_dim: usize,
    inter: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl CaramelBlock {
    fn load(w: &Weights, prefix: &str, heads: usize, kv_heads: usize, head_dim: usize, eps: f64) -> Result<Self> {
        let q_w = w.get(&format!("{prefix}.self_attn.q_proj.weight"))?;
        let k_w = w.get(&format!("{prefix}.self_attn.k_proj.weight"))?;
        let v_w = w.get(&format!("{prefix}.self_attn.v_proj.weight"))?;
        let q_dim = q_w.dim(0)?;
        let kv_dim = k_w.dim(0)?;
        let qkv_w = Tensor::cat(&[&q_w, &k_w, &v_w], 0)?.t()?.contiguous()?;

        let gate_w = w.get(&format!("{prefix}.mlp.gate_proj.weight"))?;
        let up_w = w.get(&format!("{prefix}.mlp.up_proj.weight"))?;
        let inter = gate_w.dim(0)?;
        let gate_up_w = Tensor::cat(&[&gate_w, &up_w], 0)?.t()?.contiguous()?;

        Ok(Self {
            input_norm: RmsNormPlain::load(w, &format!("{prefix}.input_layernorm"), eps)?,
            post_norm: RmsNormPlain::load(w, &format!("{prefix}.post_attention_layernorm"), eps)?,
            qkv_proj: Linear::new(qkv_w, None),
            o_proj: Linear::load(w, &format!("{prefix}.self_attn.o_proj"), false)?,
            gate_up_proj: Linear::new(gate_up_w, None),
            down_proj: Linear::load(w, &format!("{prefix}.mlp.down_proj"), false)?,
            q_dim,
            kv_dim,
            inter,
            heads,
            kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        })
    }

    /// `x`: `[b, seq, hidden]`. When `kv` is `Some`, `b` must be `1` (causal decode/prefill).
    fn forward(
        &self,
        x: &Tensor,
        rope: Option<&(Tensor, Tensor)>,
        mask: Option<&Tensor>,
        kv: Option<&mut LayerKv>,
    ) -> Result<Tensor> {
        let (b, seq, hidden) = x.dims3()?;
        let flat = self.input_norm.forward(x)?.reshape((b * seq, hidden))?;
        let qkv = self.qkv_proj.forward(&flat)?;
        let q = qkv.narrow(1, 0, self.q_dim)?.reshape((b, seq, self.heads, self.head_dim))?.transpose(1, 2)?;
        let k = qkv.narrow(1, self.q_dim, self.kv_dim)?.reshape((b, seq, self.kv_heads, self.head_dim))?.transpose(1, 2)?;
        let v = qkv.narrow(1, self.q_dim + self.kv_dim, self.kv_dim)?.reshape((b, seq, self.kv_heads, self.head_dim))?.transpose(1, 2)?;

        let (q, k) = match rope {
            Some((cos, sin)) => (apply_rope_f32(&q, cos, sin)?, apply_rope_f32(&k, cos, sin)?),
            None => (q, k),
        };
        let (k, v) = match kv {
            Some(cache) => cache.append(k, v, None)?,
            None => (k, v),
        };
        let n_rep = self.heads / self.kv_heads;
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
            .reshape((b * seq, self.heads * self.head_dim))?;
        let x = (x + self.o_proj.forward(&attn)?.reshape((b, seq, hidden))?)?;

        let h = self.post_norm.forward(&x)?.reshape((b * seq, hidden))?;
        let gu = self.gate_up_proj.forward(&h)?;
        let g = gu.narrow(1, 0, self.inter)?;
        let u = gu.narrow(1, self.inter, self.inter)?;
        let mlp = self.down_proj.forward(&(g.silu()? * u)?)?.reshape((b, seq, hidden))?;
        Ok((x + mlp)?)
    }
}

struct TransformerStack {
    layers: Vec<CaramelBlock>,
    norm: RmsNormPlain,
}

impl TransformerStack {
    fn load(
        w: &Weights,
        prefix: &str,
        num_layers: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        eps: f64,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(CaramelBlock::load(w, &format!("{prefix}.layers.{i}"), heads, kv_heads, head_dim, eps)?);
        }
        let norm = RmsNormPlain::load(w, &format!("{prefix}.norm"), eps)?;
        Ok(Self { layers, norm })
    }

    fn forward_causal(&self, x: &Tensor, rope: Option<&LongRope>, kv: &mut KvCache) -> Result<Tensor> {
        let seq = x.dim(1)?;
        let offset = kv.pos;
        let rope_pair = match rope {
            Some(r) => Some(r.slice(offset, seq)?),
            None => None,
        };
        let mask = causal_mask(seq, offset + seq, None, x.dtype(), x.device())?;
        let mut h = x.clone();
        for (layer, lkv) in self.layers.iter().zip(&mut kv.layers) {
            h = layer.forward(&h, rope_pair.as_ref(), mask.as_ref(), Some(lkv))?;
        }
        kv.pos += seq;
        self.norm.forward(&h)
    }

    fn forward_bidirectional(&self, x: &Tensor, rope: &LongRope) -> Result<Tensor> {
        let seq = x.dim(1)?;
        let rope_pair = rope.slice(0, seq)?;
        let mut h = x.clone();
        for layer in &self.layers {
            h = layer.forward(&h, Some(&rope_pair), None, None)?;
        }
        self.norm.forward(&h)
    }
}

// ---------------------------------------------------------------- PatchEncoder, FSQ, FlowEstimator

struct FsqLayer {
    in_proj: Linear,
    out_proj: Linear,
    scale: f64,
}

impl FsqLayer {
    fn load(w: &Weights, scale: usize) -> Result<Self> {
        Ok(Self {
            in_proj: Linear::load(w, "fsq_layer.in_proj", true)?,
            out_proj: Linear::load(w, "fsq_layer.out_proj", true)?,
            scale: scale as f64,
        })
    }

    /// `x`: `[b, t, hidden]`.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, d) = x.dims3()?;
        let dt = x.dtype();
        let h = self.in_proj.forward(&x.reshape((b * t, d))?)?.to_dtype(DType::F32)?.tanh()?;
        let q = ((h * self.scale)?.round()? / self.scale)?.to_dtype(dt)?;
        Ok(self.out_proj.forward(&q)?.reshape((b, t, d))?)
    }
}

struct PatchEncoder {
    special_token: Tensor, // [1, 1, h]
    in_proj: Linear,
    encoder: TransformerStack,
}

impl PatchEncoder {
    fn load(w: &Weights, cfg: &LocalTransformerConfig, kv_heads: usize, eps: f64) -> Result<Self> {
        let special_token = w.get("feat_encoder.special_token")?.squeeze(0)?; // [1, 1, h]
        let in_proj = Linear::load(w, "feat_encoder.in_proj", true)?;
        let encoder = TransformerStack::load(
            w,
            "feat_encoder.encoder",
            cfg.num_layers,
            cfg.num_heads,
            kv_heads,
            cfg.head_dim,
            eps,
        )?;
        Ok(Self { special_token, in_proj, encoder })
    }

    /// `patch`: `[1, patch_size, feat_dim]` → returns `[1, 1, enc_hidden]`.
    fn forward(&self, patch: &Tensor, local_rope: &LongRope) -> Result<Tensor> {
        let p = patch.dim(1)?;
        let feat_dim = patch.dim(2)?;
        let h = self.in_proj.forward(&patch.reshape((p, feat_dim))?)?.unsqueeze(0)?; // [1, p, enc_h]
        let seq = Tensor::cat(&[&self.special_token, &h], 1)?; // [1, p+1, enc_h]
        let out = self.encoder.forward_bidirectional(&seq, local_rope)?;
        Ok(out.narrow(1, 0, 1)?)
    }
}

struct TimeMlp {
    linear_1: Linear,
    linear_2: Linear,
}

impl TimeMlp {
    fn load(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            linear_1: Linear::load(w, &format!("{prefix}.linear_1"), true)?,
            linear_2: Linear::load(w, &format!("{prefix}.linear_2"), true)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.linear_2.forward(&self.linear_1.forward(x)?.silu()?)
    }
}

struct FlowEstimator {
    hidden: usize,
    in_proj: Linear,
    cond_proj: Linear,
    out_proj: Linear,
    time_mlp: TimeMlp,
    delta_time_mlp: TimeMlp,
    decoder: TransformerStack,
}

impl FlowEstimator {
    fn load(w: &Weights, cfg: &LocalTransformerConfig, kv_heads: usize, eps: f64) -> Result<Self> {
        let p = "feat_decoder.estimator";
        Ok(Self {
            hidden: cfg.hidden_size,
            in_proj: Linear::load(w, &format!("{p}.in_proj"), true)?,
            cond_proj: Linear::load(w, &format!("{p}.cond_proj"), true)?,
            out_proj: Linear::load(w, &format!("{p}.out_proj"), true)?,
            time_mlp: TimeMlp::load(w, &format!("{p}.time_mlp"))?,
            delta_time_mlp: TimeMlp::load(w, &format!("{p}.delta_time_mlp"))?,
            decoder: TransformerStack::load(
                w,
                &format!("{p}.decoder"),
                cfg.num_layers,
                cfg.num_heads,
                kv_heads,
                cfg.head_dim,
                eps,
            )?,
        })
    }

    fn sin_emb(&self, val: f32, dtype: DType, device: &Device) -> Result<Tensor> {
        let half = self.hidden / 2;
        let log_10k = 10000.0f32.ln();
        let mut v = Vec::with_capacity(self.hidden);
        let mut angles = Vec::with_capacity(half);
        for i in 0..half {
            let freq = (-(i as f32) * log_10k / (half - 1) as f32).exp();
            angles.push(1000.0 * val * freq);
        }
        for &a in &angles {
            v.push(a.sin());
        }
        for &a in &angles {
            v.push(a.cos());
        }
        Ok(Tensor::from_vec(v, (1, self.hidden), device)?.to_dtype(dtype)?)
    }

    fn build_time_table(&self, t_span: &[f32], dtype: DType, device: &Device) -> Result<Vec<Tensor>> {
        let dt0 = self.delta_time_mlp.forward(&self.sin_emb(0.0, dtype, device)?)?;
        let mut table = Vec::with_capacity(t_span.len() - 1);
        for &t in &t_span[..t_span.len() - 1] {
            let emb = (self.time_mlp.forward(&self.sin_emb(t, dtype, device)?)? + &dt0)?; // [1, h]
            // Broadcast for CFG batch=2: `[2, 1, h]`
            let emb2 = Tensor::cat(&[&emb, &emb], 0)?.unsqueeze(1)?;
            table.push(emb2);
        }
        Ok(table)
    }

    /// `x`: `[1, P, feat_dim]`, `both_mu`: `[2, 2, h]`, `t_emb`: `[2, 1, h]`, `both_cond`: `[2, P, h]`.
    /// Returns velocity `[2, P, feat_dim]`.
    fn velocity(
        &self,
        x: &Tensor,
        both_mu: &Tensor,
        t_emb: &Tensor,
        both_cond: &Tensor,
        local_rope: &LongRope,
    ) -> Result<Tensor> {
        let p = x.dim(1)?;
        let fd = x.dim(2)?;
        let xp = self.in_proj.forward(&x.reshape((p, fd))?)?.unsqueeze(0)?; // [1, P, h]
        let both_x = Tensor::cat(&[&xp, &xp], 0)?; // [2, P, h]
        let seq = Tensor::cat(&[both_mu, t_emb, both_cond, &both_x], 1)?; // [2, 2+1+P+P, h]
        let hidden = self.decoder.forward_bidirectional(&seq, local_rope)?;
        let start = both_mu.dim(1)? + 1 + both_cond.dim(1)?;
        let tail = hidden.narrow(1, start, p)?.contiguous()?; // [2, P, h]
        let out = self.out_proj.forward(&tail.reshape((2 * p, self.hidden))?)?.reshape((2, p, fd))?;
        Ok(out)
    }
}

/// Guidance schedule matching `caramel.py::_guidance_schedule("cosine125_180")`.
fn guidance_schedule(n_steps: usize) -> (Vec<f32>, Vec<f32>, usize) {
    let mut t = Vec::with_capacity(n_steps + 1);
    for i in 0..=n_steps {
        let lin = 1.0 - (i as f32) / (n_steps as f32);
        t.push(lin + ((std::f32::consts::FRAC_PI_2 * lin).cos() - 1.0 + lin));
    }
    let zero = (((n_steps + 1) as f32 * 0.04) as usize).max(1);
    let mut w = vec![0.0f32; zero];
    let rem = n_steps - zero;
    let (lo, hi) = (1.25f32, 1.80f32);
    for i in 0..rem {
        let u = if rem <= 1 { 0.0 } else { i as f32 / (rem - 1) as f32 };
        let u = (1.0 - (std::f32::consts::PI * u).cos()) * 0.5;
        w.push(lo + (hi - lo) * u);
    }
    (t, w, zero)
}

// ---------------------------------------------------------------- 48 kHz Causal Vocoder

fn snake_raw(x: &Tensor, a: &Tensor) -> Result<Tensor> {
    let s = x.broadcast_mul(a)?.sin()?.sqr()?;
    let inv = (a + 1e-9)?.recip()?;
    Ok((x + s.broadcast_mul(&inv)?)?)
}

struct VocCausalConv {
    weight: Tensor,      // [out_c, in_c/groups, k]
    weight_pw: Option<Tensor>, // [out_c, in_c] when k == 1 && groups == 1 (fast cuBLAS GEMM)
    bias: Tensor,        // [1, out_c, 1]
    left_pad: usize,
    dilation: usize,
    groups: usize,
}

impl VocCausalConv {
    /// Loads MLX-layout `[out_c, k, in_c/g]` and transposes to Candle `[out_c, in_c/g, k]`.
    fn load(st: &MmapedSafetensors, w_name: &str, b_name: &str, dilation: usize, groups: usize, dev: &Device) -> Result<Self> {
        let w = st.load(w_name, dev)?.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?;
        let out_c = w.dim(0)?;
        let in_c = w.dim(1)?;
        let k = w.dim(2)?;
        let weight_pw = if dev.is_cuda() && k == 1 && groups == 1 {
            Some(w.reshape((out_c, in_c))?.contiguous()?)
        } else {
            None
        };
        let b = st.load(b_name, dev)?.to_dtype(DType::F32)?.reshape((1, out_c, 1))?;
        Ok(Self { weight: w, weight_pw, bias: b, left_pad: (k - 1) * dilation, dilation, groups })
    }

    fn apply(&self, padded: &Tensor, out_t: usize) -> Result<Tensor> {
        if let Some(w_pw) = &self.weight_pw {
            // Fast pointwise 1x1 conv via single GEMM: [out_c, in_c] @ [in_c, out_t] -> [1, out_c, out_t].
            let x2 = padded.squeeze(0)?.contiguous()?;
            return Ok(w_pw.matmul(&x2)?.unsqueeze(0)?.broadcast_add(&self.bias)?);
        }
        if self.groups > 1 && self.groups == self.weight.dim(0)? && self.weight.dim(1)? == 1 {
            let k = self.weight.dim(2)?;
            let mut acc: Option<Tensor> = None;
            for j in 0..k {
                let slice = padded.narrow(2, j * self.dilation, out_t)?;
                let wj = self.weight.narrow(2, j, 1)?.transpose(0, 1)?; // [1, c, 1]
                let prod = slice.broadcast_mul(&wj)?;
                acc = Some(match acc {
                    Some(prev) => (prev + prod)?,
                    None => prod,
                });
            }
            return Ok(acc.unwrap().broadcast_add(&self.bias)?);
        }
        Ok(padded.conv1d(&self.weight, 0, 1, self.dilation, self.groups)?.broadcast_add(&self.bias)?)
    }

    fn forward_stream(&self, x: &Tensor, state: &mut Option<Tensor>) -> Result<Tensor> {
        let (b, c, t) = x.dims3()?;
        if self.left_pad == 0 {
            return self.apply(x, t);
        }
        let buf = match state.take() {
            Some(prev) => prev,
            None => Tensor::zeros((b, c, self.left_pad), DType::F32, x.device())?,
        };
        let full = Tensor::cat(&[&buf, x], 2)?;
        let total = self.left_pad + t;
        *state = Some(full.narrow(2, total - self.left_pad, self.left_pad)?.contiguous()?);
        self.apply(&full, t)
    }
}

struct VocTransConv {
    weight: Tensor,            // [in_c, out_c, k]
    weight_gemm: Option<Tensor>, // [out_c * 2 * stride, in_c] when k == 2 * stride (fast GEMM overlap-add)
    out_c: usize,
    bias: Tensor,              // [1, out_c, 1]
    stride: usize,
    trim: usize,
}

impl VocTransConv {
    /// Loads MLX-layout `[out_c, k, in_c]` and transposes to Candle `[in_c, out_c, k]`.
    fn load(st: &MmapedSafetensors, w_name: &str, b_name: &str, stride: usize, dev: &Device) -> Result<Self> {
        let w_mlx = st.load(w_name, dev)?.to_dtype(DType::F32)?; // [out_c, k, in_c]
        let (out_c, k, in_c) = w_mlx.dims3()?;
        let pad = stride.div_ceil(2);
        let trim = pad * 2 - (stride % 2);
        let weight_gemm = if dev.is_cuda() && k == 2 * stride && trim == stride {
            // On CUDA, avoid Candle's slow col2im1d via single cuBLAS GEMM + half-stride overlap-add.
            // On CPU+Accelerate, native `conv_transpose1d` is 4x faster than a strided transpose copy.
            Some(w_mlx.reshape((out_c * k, in_c))?.contiguous()?)
        } else {
            None
        };
        let w = w_mlx.permute((2, 0, 1))?.contiguous()?; // [in_c, out_c, k]
        let b = st.load(b_name, dev)?.to_dtype(DType::F32)?.reshape((1, out_c, 1))?;
        Ok(Self { weight: w, weight_gemm, out_c, bias: b, stride, trim })
    }

    fn forward_stream(&self, x: &Tensor, overlap: &mut Option<Tensor>) -> Result<Tensor> {
        if let Some(wg) = &self.weight_gemm {
            // Exact `conv_transpose1d` via single GEMM + half-stride overlap-add (avoids Candle's slow col2im1d).
            let t = x.dim(2)?;
            let out_len = t * self.stride;
            let x2 = x.squeeze(0)?.contiguous()?; // [in_c, t]
            let y = wg
                .matmul(&x2)? // [out_c * 2 * stride, t]
                .reshape((self.out_c, 2, self.stride, t))?
                .transpose(2, 3)? // [out_c, 2, t, stride]
                .contiguous()?
                .reshape((1, self.out_c, 2, out_len))?;
            let first = y.i((.., .., 0, ..))?;  // [1, out_c, t * stride]
            let second = y.i((.., .., 1, ..))?; // [1, out_c, t * stride]
            let prev = match overlap.take() {
                Some(p) => p,
                None => Tensor::zeros((1, self.out_c, self.stride), DType::F32, x.device())?,
            };
            let shifted = if out_len > self.stride {
                Tensor::cat(&[&prev, &second.narrow(2, 0, out_len - self.stride)?], 2)?
            } else {
                prev
            };
            *overlap = Some(second.narrow(2, out_len - self.stride, self.stride)?.contiguous()?);
            return Ok((first + shifted)?.broadcast_add(&self.bias)?);
        }
        let y = x.conv_transpose1d(&self.weight, 0, 0, self.stride, 1, 1)?;
        if self.trim == 0 {
            return Ok(y.broadcast_add(&self.bias)?);
        }
        let total = y.dim(2)?;
        ensure!(total >= self.trim * 2, "vocoder chunk {total} < 2 * trim ({})", self.trim * 2);
        let out_len = total - self.trim;
        let head = y.narrow(2, 0, self.trim)?;
        let head = match overlap.take() {
            Some(prev) => (head + prev)?,
            None => head,
        };
        let body = if out_len > self.trim {
            Tensor::cat(&[&head, &y.narrow(2, self.trim, out_len - self.trim)?], 2)?
        } else {
            head
        };
        *overlap = Some(y.narrow(2, out_len, self.trim)?.contiguous()?);
        Ok(body.broadcast_add(&self.bias)?)
    }
}

struct VocResUnit {
    a0: Tensor,
    conv1: VocCausalConv,
    a2: Tensor,
    conv2: VocCausalConv,
}

struct VocBlock {
    sr_scale: Tensor,
    sr_bias: Tensor,
    up_a: Tensor,
    up: VocTransConv,
    rus: [VocResUnit; 3],
}

#[derive(Default)]
struct VocBlockState {
    up_overlap: Option<Tensor>,
    ru_states: [Option<Tensor>; 3],
}

struct VocoderState {
    in0: Option<Tensor>,
    blocks: Vec<VocBlockState>,
    out: Option<Tensor>,
    /// 4-sample tail from previous 48 kHz chunk for glitch-free 5-tap FIR 48→24 kHz downsampling.
    ds_tail: [f32; 4],
    /// 1-pole 72 Hz high-pass filter state (`y[n] = a*(y[n-1] + x[n] - x[n-1])`).
    hp_x: f32,
    hp_y: f32,
}

struct CaramelVocoder {
    in0: VocCausalConv,
    in1: VocCausalConv,
    blocks: Vec<VocBlock>,
    out_a: Tensor,
    out_conv: VocCausalConv,
    device: Device,
}

fn load_channel_param(st: &MmapedSafetensors, name: &str, dev: &Device) -> Result<Tensor> {
    let t = st.load(name, dev)?.to_dtype(DType::F32)?;
    let c = t.elem_count();
    Ok(t.reshape((1, c, 1))?)
}

impl CaramelVocoder {
    fn load(path: &Path, rates: &[usize], device: &Device) -> Result<Self> {
        let st = unsafe { MmapedSafetensors::new(path)? };
        let in0_c = st.load("in0.w", device)?.dim(0)?;
        let in0 = VocCausalConv::load(&st, "in0.w", "in0.b", 1, in0_c, device)?;
        let in1 = VocCausalConv::load(&st, "in1.w", "in1.b", 1, 1, device)?;
        let mut blocks = Vec::with_capacity(rates.len());
        for (bi, &stride) in rates.iter().enumerate() {
            let bp = format!("b{bi}");
            let sr_scale = load_channel_param(&st, &format!("{bp}.sr_scale"), device)?;
            let sr_bias = load_channel_param(&st, &format!("{bp}.sr_bias"), device)?;
            let up_a = load_channel_param(&st, &format!("{bp}.up_a"), device)?;
            let up = VocTransConv::load(&st, &format!("{bp}.up_w"), &format!("{bp}.up_b"), stride, device)?;
            let mut rus = Vec::with_capacity(3);
            for (ri, dil) in [1usize, 3, 9].into_iter().enumerate() {
                let rp = format!("{bp}.r{ri}");
                let g = st.load(&format!("{rp}.w1"), device)?.dim(0)?;
                rus.push(VocResUnit {
                    a0: load_channel_param(&st, &format!("{rp}.a0"), device)?,
                    conv1: VocCausalConv::load(&st, &format!("{rp}.w1"), &format!("{rp}.b1"), dil, g, device)?,
                    a2: load_channel_param(&st, &format!("{rp}.a2"), device)?,
                    conv2: VocCausalConv::load(&st, &format!("{rp}.w3"), &format!("{rp}.b3"), 1, 1, device)?,
                });
            }
            blocks.push(VocBlock { sr_scale, sr_bias, up_a, up, rus: rus.try_into().ok().unwrap() });
        }
        let out_a = load_channel_param(&st, "out.a", device)?;
        let out_conv = VocCausalConv::load(&st, "out.w", "out.b", 1, 1, device)?;
        Ok(Self { in0, in1, blocks, out_a, out_conv, device: device.clone() })
    }

    fn new_state(&self) -> VocoderState {
        VocoderState {
            in0: None,
            blocks: (0..self.blocks.len()).map(|_| VocBlockState::default()).collect(),
            out: None,
            ds_tail: [0.0; 4],
            hp_x: 0.0,
            hp_y: 0.0,
        }
    }

    /// Decodes `latents` (`[1, T, feat_dim]`) into 48 kHz mono samples, then cleanly downsamples 2:1 to 24 kHz
    /// with a gentle 72 Hz high-pass and soft gain/limiting to match `engine::speak::RATE` (24 kHz).
    fn decode_to_24k(&self, latents: &Tensor, state: &mut VocoderState) -> Result<Vec<f32>> {
        let mut x = latents.to_device(&self.device)?.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?; // [1, 64, T]
        x = self.in0.forward_stream(&x, &mut state.in0)?;
        x = self.in1.forward_stream(&x, &mut None)?;
        for (block, bstate) in self.blocks.iter().zip(&mut state.blocks) {
            let sr = x.broadcast_mul(&block.sr_scale)?.broadcast_add(&block.sr_bias)?;
            x = snake_raw(&sr, &block.up_a)?;
            x = block.up.forward_stream(&x, &mut bstate.up_overlap)?;
            for (ru, rstate) in block.rus.iter().zip(&mut bstate.ru_states) {
                let y = snake_raw(&x, &ru.a0)?;
                let y = ru.conv1.forward_stream(&y, rstate)?;
                let y = snake_raw(&y, &ru.a2)?;
                let y = ru.conv2.forward_stream(&y, &mut None)?;
                x = (x + y)?;
            }
        }
        x = snake_raw(&x, &self.out_a)?;
        x = self.out_conv.forward_stream(&x, &mut state.out)?.tanh()?;
        let wav48 = x.i((0, 0))?.to_vec1::<f32>()?;
        Ok(downsample_48k_to_24k(&wav48, state))
    }
}

/// Anti-aliased 5-tap symmetric FIR `[1, 4, 6, 4, 1]/16` 2:1 decimation + 72 Hz 1-pole high-pass + soft ceiling.
fn downsample_48k_to_24k(wav48: &[f32], state: &mut VocoderState) -> Vec<f32> {
    if wav48.is_empty() {
        return vec![];
    }
    let mut padded = Vec::with_capacity(wav48.len() + 4);
    padded.extend_from_slice(&state.ds_tail);
    padded.extend_from_slice(wav48);
    let n = wav48.len();
    if n >= 4 {
        state.ds_tail.copy_from_slice(&wav48[n - 4..]);
    }
    // 72 Hz high-pass coefficient at 24 kHz: alpha = 1 / (1 + 2*pi*fc/sr) ≈ 0.9815
    const HP_ALPHA: f32 = 0.9815;
    let out_len = n / 2;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let j = i * 2 + 2; // centered at original sample 2*i
        let s = 0.0625 * padded[j - 2]
            + 0.25 * padded[j - 1]
            + 0.375 * padded[j]
            + 0.25 * padded[j + 1]
            + 0.0625 * padded[j + 2];
        let y = HP_ALPHA * (state.hp_y + s - state.hp_x);
        state.hp_x = s;
        state.hp_y = y;
        // Gentle conversational gain + transparent soft-clip ceiling at ±0.92 (no harsh digital clipping).
        out.push(((y * 1.8) / 0.92).tanh() * 0.92);
    }
    out
}

// ---------------------------------------------------------------- Top-Level Caramel2: Voice

struct VoicePreset {
    bk: Vec<Tensor>, // num_base_layers × [1, kv_heads, ref_len, head_dim]
    bv: Vec<Tensor>,
    rk: Vec<Tensor>, // num_res_layers × [1, kv_heads, ref_len, head_dim]
    rv: Vec<Tensor>,
    ref_len: usize,
}

fn style_prompt(tone: Option<&str>) -> Option<&'static str> {
    match tone.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("normal") => None,
        Some("thinking") => Some("thoughtful and warm, speaking clearly with little pauses"),
        Some("happy") => Some("warm, smiling, cheerful tone"),
        Some("excited") => Some("joyful, warm and animated, speaking clearly at an easy pace"),
        Some("serious") => Some("serious, lower pitched, slow and restrained"),
        Some("shout") => Some("shouting loudly, projecting the voice over a long distance"),
        _ => None,
    }
}

#[derive(Debug, Clone, Default)]
pub struct CaramelStats {
    pub patches: usize,
    pub prefill_s: f64,
    pub flow_s: f64,
    pub ar_s: f64,
    pub voc_s: f64,
}

pub struct Caramel2 {
    pub cfg: CaramelConfig,
    pub stats: CaramelStats,
    tokenizer: CaramelTokenizer,
    embed_tokens: Tensor,
    base_lm: TransformerStack,
    residual_lm: TransformerStack,
    feat_encoder: PatchEncoder,
    estimator: FlowEstimator,
    fsq_layer: FsqLayer,
    enc_to_lm_proj: Linear,
    lm_to_dit_proj: Linear,
    res_to_dit_proj: Linear,
    fusion_concat_proj: Linear,
    stop_proj: Linear,
    stop_head: Linear,
    lm_rope: LongRope,
    local_rope: LongRope,
    vocoder: CaramelVocoder,
    voices: HashMap<String, VoicePreset>,
    dts: Vec<f32>,
    ws: Vec<f32>,
    t_embs: Vec<Tensor>,
    zero_steps: usize,
    flow_steps: usize,
    device: Device,
    dtype: DType,
    base_seed: u64,
    rng: u64,
    // Active utterance buffer for `Voice` trait
    speaker: String,
    tone: Option<String>,
    text_buf: String,
    min_words: usize,
}

impl Caramel2 {
    pub fn load(dir: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let cfg = CaramelConfig::load(dir)?;
        let tokenizer = CaramelTokenizer::load(dir)?;
        let w = Weights::open(dir, device, dtype).with_context(|| format!("opening Caramel-2 weights in {}", dir.display()))?;
        let b = &cfg.backbone;

        let embed_tokens = w.get("base_lm.embed_tokens.weight")?;
        let base_lm = TransformerStack::load(
            &w,
            "base_lm",
            b.num_layers,
            b.num_heads,
            b.num_kv_heads,
            b.head_dim,
            b.rms_eps,
        )?;
        let residual_lm = TransformerStack::load(
            &w,
            "residual_lm",
            b.residual_layers,
            b.num_heads,
            b.num_kv_heads,
            b.head_dim,
            b.rms_eps,
        )?;
        let feat_encoder = PatchEncoder::load(&w, &cfg.encoder, b.num_kv_heads, b.rms_eps)?;
        let estimator = FlowEstimator::load(&w, &cfg.flow, b.num_kv_heads, b.rms_eps)?;
        let fsq_layer = FsqLayer::load(&w, cfg.fsq_scale)?;
        let enc_to_lm_proj = Linear::load(&w, "enc_to_lm_proj", true)?;
        let lm_to_dit_proj = Linear::load(&w, "lm_to_dit_proj", true)?;
        let res_to_dit_proj = Linear::load(&w, "res_to_dit_proj", true)?;
        let fusion_concat_proj = Linear::load(&w, "fusion_concat_proj", true)?;
        let stop_proj = Linear::load(&w, "stop_proj", true)?;
        let stop_head = Linear::load(&w, "stop_head", false)?;

        let lm_rope = LongRope::new(
            b.head_dim,
            b.rope_theta,
            b.max_pos,
            b.rope_orig_max_pos,
            &b.rope_short_factor,
            &b.rope_long_factor,
            cfg.max_length.min(2048),
            device,
        )?;
        let local_rope = LongRope::new(
            cfg.flow.head_dim,
            b.rope_theta,
            b.max_pos,
            b.rope_orig_max_pos,
            &b.rope_short_factor,
            &b.rope_long_factor,
            64,
            device,
        )?;

        // Load voices.safetensors (pre-computed KV prompts for caramel-2-female & caramel-2-male)
        let voices_path = dir.join("voices.safetensors");
        let vst = unsafe { MmapedSafetensors::new(&voices_path)? };
        let mut voices = HashMap::new();
        for name in ["caramel-2-female", "caramel-2-male"] {
            let bk_key = format!("{name}.bk");
            if vst.get(&bk_key).is_err() {
                continue;
            }
            let bk_all = vst.load(&bk_key, device)?.to_dtype(dtype)?;
            let bv_all = vst.load(&format!("{name}.bv"), device)?.to_dtype(dtype)?;
            let rk_all = vst.load(&format!("{name}.rk"), device)?.to_dtype(dtype)?;
            let rv_all = vst.load(&format!("{name}.rv"), device)?.to_dtype(dtype)?;
            let ref_len = bk_all.dim(3)?;
            let mut bk = Vec::with_capacity(b.num_layers);
            let mut bv = Vec::with_capacity(b.num_layers);
            for i in 0..b.num_layers {
                bk.push(bk_all.i(i)?.contiguous()?);
                bv.push(bv_all.i(i)?.contiguous()?);
            }
            let mut rk = Vec::with_capacity(b.residual_layers);
            let mut rv = Vec::with_capacity(b.residual_layers);
            for i in 0..b.residual_layers {
                rk.push(rk_all.i(i)?.contiguous()?);
                rv.push(rv_all.i(i)?.contiguous()?);
            }
            voices.insert(name.to_string(), VoicePreset { bk, bv, rk, rv, ref_len });
        }
        ensure!(!voices.is_empty(), "no voices found in {}", voices_path.display());

        // On Metal, keep vocoder on CPU+Accelerate (avoids Candle Metal's slow conv_transpose1d).
        let voc_dev = if device.is_metal() { Device::Cpu } else { device.clone() };
        let vocoder = CaramelVocoder::load(&dir.join("vocoder.safetensors"), &cfg.vocoder_rates, &voc_dev)?;

        // Streaming default: 8 flow steps (`zero=1` -> 7 Euler evaluations; balanced vocal clarity + GPU headroom).
        let flow_steps = 8;
        let (t_span, ws, zero_steps) = guidance_schedule(flow_steps);
        let dts: Vec<f32> = t_span.windows(2).map(|w| w[0] - w[1]).collect();
        let t_embs = estimator.build_time_table(&t_span, dtype, device)?;

        Ok(Self {
            cfg,
            stats: CaramelStats::default(),
            tokenizer,
            embed_tokens,
            base_lm,
            residual_lm,
            feat_encoder,
            estimator,
            fsq_layer,
            enc_to_lm_proj,
            lm_to_dit_proj,
            res_to_dit_proj,
            fusion_concat_proj,
            stop_proj,
            stop_head,
            lm_rope,
            local_rope,
            vocoder,
            voices,
            dts,
            ws,
            t_embs,
            zero_steps,
            flow_steps,
            device: device.clone(),
            dtype,
            base_seed: 697,
            rng: 697,
            speaker: "caramel-2-female".to_string(),
            tone: None,
            text_buf: String::new(),
            min_words: 3,
        })
    }

    pub fn with_min_words(mut self, min_words: usize) -> Self {
        self.min_words = min_words;
        self
    }

    pub fn with_steps(mut self, steps: usize) -> Result<Self> {
        ensure!(steps >= 2, "Caramel-2 flow steps must be >= 2");
        let (t_span, ws, zero_steps) = guidance_schedule(steps);
        self.dts = t_span.windows(2).map(|w| w[0] - w[1]).collect();
        self.ws = ws;
        self.t_embs = self.estimator.build_time_table(&t_span, self.dtype, &self.device)?;
        self.zero_steps = zero_steps;
        self.flow_steps = steps;
        Ok(self)
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.base_seed = seed;
        self.rng = seed;
        self
    }

    fn resolve_voice(&self, speaker: &str) -> Result<&VoicePreset> {
        let lower = speaker.trim().to_ascii_lowercase();
        let key = match lower.as_str() {
            "female" | "caramel-2-female" | "serena" | "vivian" | "" => "caramel-2-female",
            "male" | "caramel-2-male" | "aiden" | "ryan" => "caramel-2-male",
            other => other,
        };
        self.voices
            .get(key)
            .or_else(|| self.voices.values().next())
            .with_context(|| format!("unknown Caramel-2 voice {speaker:?}"))
    }

    /// Generates Box-Muller Gaussian noise `[1, patch_size, feat_dim]` deterministically.
    fn sample_noise(&mut self) -> Result<Tensor> {
        let n = self.cfg.patch_size * self.cfg.feat_dim;
        let mut vals = Vec::with_capacity(n);
        let next_u = |rng: &mut u64| -> f64 {
            *rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (((z ^ (z >> 31)) >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0)
        };
        while vals.len() < n {
            let u1 = next_u(&mut self.rng);
            let u2 = next_u(&mut self.rng);
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = std::f64::consts::TAU * u2;
            vals.push((r * theta.cos()) as f32);
            if vals.len() < n {
                vals.push((r * theta.sin()) as f32);
            }
        }
        Ok(Tensor::from_vec(vals, (1, self.cfg.patch_size, self.cfg.feat_dim), &self.device)?.to_dtype(self.dtype)?)
    }

    /// Synthesizes one utterance/clause, streaming 160 ms (3,840-sample @ 24 kHz) chunks via `on_chunk`.
    pub fn synthesize_stream(
        &mut self,
        text: &str,
        speaker: &str,
        tone: Option<&str>,
        cancelled: &dyn Fn() -> bool,
        on_chunk: &mut dyn FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()> {
        let cleaned = sanitize_for_tts(text);
        let trimmed = cleaned.trim();
        if trimmed.is_empty() || !trimmed.chars().any(|c| c.is_alphanumeric()) || cancelled() {
            return Ok(());
        }
        // Reset RNG to curated base seed per utterance (matching `caramel.py`) so long sessions
        // never drift into degenerate whisper/gibberish noise seeds.
        self.rng = self.base_seed;
        let prompt_text = match style_prompt(tone) {
            Some(style) => format!("({style}){trimmed}"),
            None => trimmed.to_string(),
        };
        let mut text_ids = self.tokenizer.encode(&prompt_text);
        if text_ids.is_empty() {
            return Ok(());
        }
        text_ids.push(AUDIO_START_ID);

        let (mut base_kv, mut res_kv) = {
            let vp = self.resolve_voice(speaker)?;
            let mut bk = KvCache::new(vp.bk.len());
            for (l, (k, v)) in bk.layers.iter_mut().zip(vp.bk.iter().zip(&vp.bv)) {
                l.k = Some(k.clone());
                l.v = Some(v.clone());
            }
            bk.pos = vp.ref_len;
            let mut rk = KvCache::new(vp.rk.len());
            for (l, (k, v)) in rk.layers.iter_mut().zip(vp.rk.iter().zip(&vp.rv)) {
                l.k = Some(k.clone());
                l.v = Some(v.clone());
            }
            rk.pos = vp.ref_len;
            (bk, rk)
        };

        // Prefix prefill through base_lm + residual_lm
        let t_pre = std::time::Instant::now();
        let idx = Tensor::from_slice(&text_ids, text_ids.len(), &self.device)?;
        let text_emb = self.embed_tokens.index_select(&idx, 0)?.unsqueeze(0)?; // [1, L, 2048]
        let enc_out = self.base_lm.forward_causal(&text_emb, Some(&self.lm_rope), &mut base_kv)?;
        let seq_len = text_ids.len();
        let mut lm_h = enc_out.narrow(1, seq_len - 1, 1)?.squeeze(1)?; // [1, 2048]

        let zeros_like = Tensor::zeros_like(&enc_out)?;
        let res_in_cat = Tensor::cat(&[&enc_out, &zeros_like], 2)?; // [1, L, 4096]
        let res_in = self
            .fusion_concat_proj
            .forward(&res_in_cat.reshape((seq_len, self.cfg.backbone.hidden_size * 2))?)?
            .reshape((1, seq_len, self.cfg.backbone.hidden_size))?;
        let use_res_rope = !self.cfg.backbone.residual_no_rope;
        let res_out = self.residual_lm.forward_causal(
            &res_in,
            if use_res_rope { Some(&self.lm_rope) } else { None },
            &mut res_kv,
        )?;
        let mut res_h = res_out.narrow(1, seq_len - 1, 1)?.squeeze(1)?; // [1, 2048]
        self.stats.prefill_s += t_pre.elapsed().as_secs_f64();

        let mut prefix_cond = Tensor::zeros((1, self.cfg.patch_size, self.cfg.feat_dim), self.dtype, &self.device)?;
        let mut voc_state = self.vocoder.new_state();
        let cap = (6 * (text_ids.len().saturating_sub(1)) + 10).min(200);

        for i in 0..cap {
            if cancelled() {
                break;
            }
            // 1. Flow-matching DiT (Euler steps with rescaled CFG)
            let t_flow = std::time::Instant::now();
            let mu_lm = self.lm_to_dit_proj.forward(&lm_h)?; // [1, 1024]
            let mu_res = self.res_to_dit_proj.forward(&res_h)?; // [1, 1024]
            let mu = Tensor::cat(&[&mu_lm, &mu_res], 1)?.reshape((1, 2, self.cfg.flow.hidden_size))?;
            let both_mu = Tensor::cat(&[&mu, &Tensor::zeros_like(&mu)?], 0)?; // [2, 2, 1024]

            let cp = self
                .estimator
                .cond_proj
                .forward(&prefix_cond.reshape((self.cfg.patch_size, self.cfg.feat_dim))?)?
                .unsqueeze(0)?; // [1, P, 1024]
            let both_cond = Tensor::cat(&[&cp, &cp], 0)?; // [2, P, 1024]

            let run_flow = |this: &mut Self| -> Result<Tensor> {
                let mut x = this.sample_noise()?; // [1, P, 64]
                for j in this.zero_steps..this.flow_steps {
                    let vel = this.estimator.velocity(&x, &both_mu, &this.t_embs[j], &both_cond, &this.local_rope)?;
                    let pos_v = vel.narrow(0, 0, 1)?.to_dtype(DType::F32)?;
                    let neg_v = vel.narrow(0, 1, 1)?.to_dtype(DType::F32)?;
                    // Compute rescaled CFG entirely on-device (avoids 2 GPU->CPU syncs per Euler step).
                    let num = (&pos_v * &neg_v)?.sum_all()?;
                    let den = ((&neg_v * &neg_v)?.sum_all()? + 1e-8)?;
                    let st = (num / den)?.reshape((1, 1, 1))?;
                    let base = neg_v.broadcast_mul(&st)?;
                    let guided = (&base + ((&pos_v - &base)? * (this.ws[j] as f64))?)?;
                    let xf = x.to_dtype(DType::F32)?;
                    x = (xf - (guided * (this.dts[j] as f64))?)?.to_dtype(this.dtype)?;
                }
                Ok(x)
            };

            let mut pred = run_flow(self)?;
            self.stats.flow_s += t_flow.elapsed().as_secs_f64();

            // 2. Decode patch immediately -> 160 ms @ 24 kHz and emit via callback!
            // Patch-0 quality gate: if the first patch rolls near-silent/whispery or non-finite audio,
            // retry once with a fresh alternate seed before emitting.
            let t_voc = std::time::Instant::now();
            let mut pcm24 = self.vocoder.decode_to_24k(&pred, &mut voc_state)?;
            if i == 0 {
                let rms = (pcm24.iter().map(|&s| s * s).sum::<f32>() / pcm24.len().max(1) as f32).sqrt();
                let bad = !rms.is_finite() || pcm24.iter().any(|s| !s.is_finite()) || rms < 0.008;
                if bad && !cancelled() {
                    let t_retry = std::time::Instant::now();
                    self.rng = self.base_seed ^ 0x5A5A_1337;
                    voc_state = self.vocoder.new_state();
                    let alt_pred = run_flow(self)?;
                    let alt_pcm = self.vocoder.decode_to_24k(&alt_pred, &mut voc_state)?;
                    let alt_rms = (alt_pcm.iter().map(|&s| s * s).sum::<f32>() / alt_pcm.len().max(1) as f32).sqrt();
                    if alt_rms.is_finite() && alt_pcm.iter().all(|s| s.is_finite()) && alt_rms >= rms {
                        pred = alt_pred;
                        pcm24 = alt_pcm;
                    }
                    self.stats.flow_s += t_retry.elapsed().as_secs_f64();
                }
            }
            self.stats.voc_s += t_voc.elapsed().as_secs_f64();
            self.stats.patches += 1;
            if !cancelled() {
                on_chunk(pcm24)?;
            } else {
                break;
            }

            // 3. Stop head + AR step (feat_encoder -> base_lm -> fsq -> residual_lm)
            let t_ar = std::time::Instant::now();
            let stop_logits = self.stop_head.forward(&self.stop_proj.forward(&lm_h)?.silu()?)?.squeeze(0)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
            let stop_flag = stop_logits.get(1).copied().unwrap_or(0.0) > stop_logits.first().copied().unwrap_or(0.0);
            if i > 2 && stop_flag {
                self.stats.ar_s += t_ar.elapsed().as_secs_f64();
                break;
            }

            let enc_feat = self.feat_encoder.forward(&pred, &self.local_rope)?; // [1, 1, 1024]
            let emb = self.enc_to_lm_proj.forward(&enc_feat.squeeze(0)?)?.unsqueeze(0)?; // [1, 1, 2048]
            let nlm = self.base_lm.forward_causal(&emb, Some(&self.lm_rope), &mut base_kv)?;
            let nlm_q = self.fsq_layer.forward(&nlm)?;
            let rin_cat = Tensor::cat(&[&nlm_q, &emb], 2)?; // [1, 1, 4096]
            let rin = self
                .fusion_concat_proj
                .forward(&rin_cat.reshape((1, self.cfg.backbone.hidden_size * 2))?)?
                .unsqueeze(0)?; // [1, 1, 2048]
            let nres = self.residual_lm.forward_causal(
                &rin,
                if use_res_rope { Some(&self.lm_rope) } else { None },
                &mut res_kv,
            )?;
            lm_h = nlm_q.squeeze(1)?;
            res_h = nres.squeeze(1)?;
            prefix_cond = pred;
            self.stats.ar_s += t_ar.elapsed().as_secs_f64();
        }
        Ok(())
    }

    pub fn warmup(&mut self, speaker: &str, tone: Option<&str>) -> Result<()> {
        let saved_stats = self.stats.clone();
        let saved_rng = self.rng;
        let count = std::cell::Cell::new(0usize);
        let _ = self.synthesize_stream("ok", speaker, tone, &|| count.get() >= 1, &mut |_| {
            count.set(count.get() + 1);
            Ok(())
        });
        self.stats = saved_stats;
        self.rng = saved_rng;
        Ok(())
    }

    /// Sentence-level boundary split: only splits at full sentence punctuation (`.!?`) once at least
    /// `min_words` words are buffered (so short interjections like `"Hey!"` stay connected to the next sentence
    /// for natural prosody), or at newlines.
    fn take_sentence(&mut self, force_all: bool) -> Option<String> {
        if self.text_buf.trim().is_empty() {
            if force_all {
                self.text_buf.clear();
            }
            return None;
        }
        if force_all {
            return Some(std::mem::take(&mut self.text_buf));
        }
        let words = self.text_buf.split_whitespace().count();
        let split_at = self.text_buf.char_indices().find_map(|(idx, ch)| {
            let is_newline = ch == '\n';
            let is_sentence = matches!(ch, '.' | '!' | '?') && words >= self.min_words;
            (is_newline || is_sentence).then_some(idx + ch.len_utf8())
        })?;
        Some(self.text_buf.drain(..split_at).collect())
    }
}

impl Voice for Caramel2 {
    fn begin(&mut self, speaker: &str, instruct: Option<&str>) -> Result<()> {
        self.speaker = speaker.to_string();
        self.tone = instruct.map(|s| s.to_string());
        self.text_buf.clear();
        Ok(())
    }

    fn push_text(
        &mut self,
        text: &str,
        cancelled: &dyn Fn() -> bool,
        on_chunk: &mut dyn FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()> {
        if cancelled() {
            self.reset()?;
            return Ok(());
        }
        self.text_buf.push_str(text);
        while let Some(sentence) = self.take_sentence(false) {
            let spk = self.speaker.clone();
            let tone = self.tone.clone();
            self.synthesize_stream(&sentence, &spk, tone.as_deref(), cancelled, on_chunk)?;
            if cancelled() {
                self.reset()?;
                return Ok(());
            }
        }
        Ok(())
    }

    fn finish(
        &mut self,
        cancelled: &dyn Fn() -> bool,
        on_chunk: &mut dyn FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()> {
        if cancelled() {
            self.reset()?;
            return Ok(());
        }
        if let Some(rest) = self.take_sentence(true) {
            let spk = self.speaker.clone();
            let tone = self.tone.clone();
            self.synthesize_stream(&rest, &spk, tone.as_deref(), cancelled, on_chunk)?;
        }
        self.reset()?;
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.text_buf.clear();
        Ok(())
    }
}
