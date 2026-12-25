//! Qwen3-TTS 12Hz causal waveform decoder (`Qwen3TTSTokenizerV2Decoder`).
//!
//! Architecture:
//!   SplitRVQ (`rvq_first` + `rvq_rest`)
//!   → `pre_conv` (CausalConv1d k=3)
//!   → `pre_transformer` (8-layer sliding-window causal transformer, W=72, LayerScale)
//!   → `upsample` (CausalTransConv1d + ConvNeXtBlock × `upsampling_ratios`)
//!   → `decoder` (CausalConv1d k=7 → 4× [SnakeBeta, CausalTransConv1d, 3× DilatedResUnit] → SnakeBeta → CausalConv1d k=7 → clamp)
//!
//! Every stage is strictly causal: `decode_frame` streams 1 frame (80 ms = 1,920 samples @ 24 kHz)
//! with bit-exact parity (`< 1e-4` L2) against `decode_batch`.

use crate::nn::{Linear, softmax_last};
use crate::tts::config::DecoderConfig;
use crate::tts::talker::{KvCache, LayerKv, RopeCache, TtsRmsNorm, apply_rope, causal_mask, repeat_kv};
use crate::weights::Weights;
use anyhow::{Result, ensure};
use candle_core::{D, DType, Device, IndexOp, Tensor};

// ---------------------------------------------------------------- causal conv & activations

struct CausalConv1d {
    weight: Tensor, // [out_c, in_c/groups, k]
    bias: Tensor,   // [1, out_c, 1]
    left_pad: usize,
    dilation: usize,
    groups: usize,
}

impl CausalConv1d {
    fn load(w: &Weights, prefix: &str, dilation: usize, groups: usize) -> Result<Self> {
        let weight = w.get(&format!("{prefix}.conv.weight"))?;
        let k = weight.dim(2)?;
        let out_c = weight.dim(0)?;
        let bias = w.get(&format!("{prefix}.conv.bias"))?.reshape((1, out_c, 1))?;
        Ok(Self { weight, bias, left_pad: (k - 1) * dilation, dilation, groups })
    }

    fn apply(&self, padded: &Tensor, out_t: usize) -> Result<Tensor> {
        // Candle's `conv1d` with `groups > 1` loops in Rust per group (1,024 kernel launches for ConvNeXt dwconv!).
        // For depthwise conv (`groups == out_c`), unrolling over `k` taps (`k = 7`) uses 7 vectorized ops instead.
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

    fn forward_batch(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, t) = x.dims3()?;
        let padded = if self.left_pad > 0 {
            let z = Tensor::zeros((b, c, self.left_pad), x.dtype(), x.device())?;
            Tensor::cat(&[&z, x], 2)?
        } else {
            x.clone()
        };
        self.apply(&padded, t)
    }

    fn forward_stream(&self, x: &Tensor, state: &mut Option<Tensor>) -> Result<Tensor> {
        let (b, c, t) = x.dims3()?;
        if self.left_pad == 0 {
            return self.apply(x, t);
        }
        let buf = match state.take() {
            Some(prev) => prev,
            None => Tensor::zeros((b, c, self.left_pad), x.dtype(), x.device())?,
        };
        let full = Tensor::cat(&[&buf, x], 2)?;
        let total = self.left_pad + t;
        *state = Some(full.narrow(2, total - self.left_pad, self.left_pad)?.contiguous()?);
        self.apply(&full, t)
    }
}

struct CausalTransConv1d {
    weight: Tensor, // [in_c, out_c, k]
    bias: Tensor,   // [1, out_c, 1]
    stride: usize,
    right_pad: usize,
}

impl CausalTransConv1d {
    fn load(w: &Weights, prefix: &str, stride: usize) -> Result<Self> {
        let weight = w.get(&format!("{prefix}.conv.weight"))?;
        let k = weight.dim(2)?;
        let out_c = weight.dim(1)?;
        let bias = w.get(&format!("{prefix}.conv.bias"))?.reshape((1, out_c, 1))?;
        ensure!(k >= stride, "CausalTransConv1d kernel {k} < stride {stride}");
        Ok(Self { weight, bias, stride, right_pad: k - stride })
    }

    fn forward_batch(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.conv_transpose1d(&self.weight, 0, 0, self.stride, 1, 1)?;
        let len = y.dim(2)?;
        let y = if self.right_pad > 0 { y.narrow(2, 0, len - self.right_pad)?.contiguous()? } else { y };
        Ok(y.broadcast_add(&self.bias)?)
    }

    fn forward_stream(&self, x: &Tensor, overlap: &mut Option<Tensor>) -> Result<Tensor> {
        let t = x.dim(2)?;
        let out_len = t * self.stride;
        let y = x.conv_transpose1d(&self.weight, 0, 0, self.stride, 1, 1)?;
        if self.right_pad == 0 {
            return Ok(y.broadcast_add(&self.bias)?);
        }
        ensure!(out_len >= self.right_pad, "chunk length {out_len} < right_pad {}", self.right_pad);
        let head = y.narrow(2, 0, self.right_pad)?;
        let head = match overlap.take() {
            Some(prev) => (head + prev)?,
            None => head,
        };
        let body = if out_len > self.right_pad {
            Tensor::cat(&[&head, &y.narrow(2, self.right_pad, out_len - self.right_pad)?], 2)?
        } else {
            head
        };
        *overlap = Some(y.narrow(2, out_len, self.right_pad)?.contiguous()?);
        Ok(body.broadcast_add(&self.bias)?)
    }
}

struct SnakeBeta {
    exp_alpha: Tensor,    // [1, c, 1]
    inv_exp_beta: Tensor, // [1, c, 1]
}

impl SnakeBeta {
    fn load(w: &Weights, prefix: &str) -> Result<Self> {
        let alpha = w.get(&format!("{prefix}.alpha"))?;
        let beta = w.get(&format!("{prefix}.beta"))?;
        let c = alpha.dim(0)?;
        let exp_alpha = alpha.exp()?.reshape((1, c, 1))?;
        let inv_exp_beta = (beta.exp()? + 1e-9)?.recip()?.reshape((1, c, 1))?;
        Ok(Self { exp_alpha, inv_exp_beta })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.broadcast_mul(&self.exp_alpha)?.sin()?.sqr()?;
        Ok((x + s.broadcast_mul(&self.inv_exp_beta)?)?)
    }
}

struct LayerNorm1d {
    weight: Tensor,
    bias: Tensor,
    eps: f64,
}

impl LayerNorm1d {
    fn load(w: &Weights, prefix: &str, eps: f64) -> Result<Self> {
        Ok(Self {
            weight: w.get(&format!("{prefix}.weight"))?,
            bias: w.get(&format!("{prefix}.bias"))?,
            eps,
        })
    }

    /// Normalises the last dimension of `[b, t, c]`.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mean = x.mean_keepdim(D::Minus1)?;
        let centered = x.broadcast_sub(&mean)?;
        let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
        let inv = (var + self.eps)?.sqrt()?.recip()?;
        Ok(centered.broadcast_mul(&inv)?.broadcast_mul(&self.weight)?.broadcast_add(&self.bias)?)
    }
}

struct ConvNeXtBlock {
    dwconv: CausalConv1d,
    norm: LayerNorm1d,
    pwconv1: Linear,
    pwconv2: Linear,
    gamma: Tensor, // [1, 1, dim]
}

impl ConvNeXtBlock {
    fn load(w: &Weights, prefix: &str, dim: usize) -> Result<Self> {
        Ok(Self {
            dwconv: CausalConv1d::load(w, &format!("{prefix}.dwconv"), 1, dim)?,
            norm: LayerNorm1d::load(w, &format!("{prefix}.norm"), 1e-6)?,
            pwconv1: Linear::load(w, &format!("{prefix}.pwconv1"), true)?,
            pwconv2: Linear::load(w, &format!("{prefix}.pwconv2"), true)?,
            gamma: w.get(&format!("{prefix}.gamma"))?.reshape((1, 1, dim))?,
        })
    }

    fn forward_body(&self, x: &Tensor, h: Tensor) -> Result<Tensor> {
        let (b, c, t) = h.dims3()?;
        let h = h.transpose(1, 2)?; // [b, t, c]
        let h = self.norm.forward(&h)?.reshape((b * t, c))?;
        let h = self.pwconv1.forward(&h)?.gelu_erf()?;
        let h = self.pwconv2.forward(&h)?.reshape((b, t, c))?;
        let h = h.broadcast_mul(&self.gamma)?.transpose(1, 2)?;
        Ok((x + h)?)
    }

    fn forward_batch(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.dwconv.forward_batch(x)?;
        self.forward_body(x, h)
    }

    fn forward_stream(&self, x: &Tensor, dw_state: &mut Option<Tensor>) -> Result<Tensor> {
        let h = self.dwconv.forward_stream(x, dw_state)?;
        self.forward_body(x, h)
    }
}

struct ResidualUnit {
    act1: SnakeBeta,
    conv1: CausalConv1d,
    act2: SnakeBeta,
    conv2: CausalConv1d,
}

impl ResidualUnit {
    fn load(w: &Weights, prefix: &str, dilation: usize) -> Result<Self> {
        Ok(Self {
            act1: SnakeBeta::load(w, &format!("{prefix}.act1"))?,
            conv1: CausalConv1d::load(w, &format!("{prefix}.conv1"), dilation, 1)?,
            act2: SnakeBeta::load(w, &format!("{prefix}.act2"))?,
            conv2: CausalConv1d::load(w, &format!("{prefix}.conv2"), 1, 1)?,
        })
    }

    fn forward_batch(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.act1.forward(x)?;
        let h = self.conv1.forward_batch(&h)?;
        let h = self.act2.forward(&h)?;
        let h = self.conv2.forward_batch(&h)?;
        Ok((x + h)?)
    }

    fn forward_stream(&self, x: &Tensor, conv1_state: &mut Option<Tensor>) -> Result<Tensor> {
        let h = self.act1.forward(x)?;
        let h = self.conv1.forward_stream(&h, conv1_state)?;
        let h = self.act2.forward(&h)?;
        // conv2 has k=1 (left_pad=0), so it needs no state.
        let h = self.conv2.forward_batch(&h)?;
        Ok((x + h)?)
    }
}

struct DecoderBlock {
    act: SnakeBeta,
    up: CausalTransConv1d,
    res: [ResidualUnit; 3],
}

impl DecoderBlock {
    fn load(w: &Weights, prefix: &str, rate: usize) -> Result<Self> {
        Ok(Self {
            act: SnakeBeta::load(w, &format!("{prefix}.0"))?,
            up: CausalTransConv1d::load(w, &format!("{prefix}.1"), rate)?,
            res: [
                ResidualUnit::load(w, &format!("{prefix}.2"), 1)?,
                ResidualUnit::load(w, &format!("{prefix}.3"), 3)?,
                ResidualUnit::load(w, &format!("{prefix}.4"), 9)?,
            ],
        })
    }

    fn forward_batch(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.act.forward(x)?;
        h = self.up.forward_batch(&h)?;
        for r in &self.res {
            h = r.forward_batch(&h)?;
        }
        Ok(h)
    }

    fn forward_stream(&self, x: &Tensor, state: &mut BlockState) -> Result<Tensor> {
        let mut h = self.act.forward(x)?;
        h = self.up.forward_stream(&h, &mut state.up_overlap)?;
        for (r, s) in self.res.iter().zip(&mut state.res_states) {
            h = r.forward_stream(&h, s)?;
        }
        Ok(h)
    }
}

// ---------------------------------------------------------------- Split RVQ

struct RvqGroup {
    codebooks: Vec<Tensor>, // each [codebook_size, dim]
    output_proj: Tensor,    // [dim, output_dim] (transposed from [out, in, 1])
}

impl RvqGroup {
    fn load(w: &Weights, prefix: &str, n_q: usize) -> Result<Self> {
        let mut codebooks = Vec::with_capacity(n_q);
        for q in 0..n_q {
            let usage = w.get(&format!("{prefix}.vq.layers.{q}._codebook.cluster_usage"))?;
            let sum = w.get(&format!("{prefix}.vq.layers.{q}._codebook.embedding_sum"))?;
            let clamped = usage.clamp(1e-5f32, f32::MAX)?.unsqueeze(1)?;
            codebooks.push(sum.broadcast_div(&clamped)?);
        }
        // Conv1d(in, out, k=1, bias=False) weight is [out, in, 1] -> matmul as [in, out].
        let output_proj = w.get(&format!("{prefix}.output_proj.weight"))?.squeeze(2)?.t()?.contiguous()?;
        Ok(Self { codebooks, output_proj })
    }

    /// `codes` has shape `[n_q][t]`. Returns `[1, output_dim, t]`.
    fn decode(&self, codes: &[Vec<u32>], device: &Device) -> Result<Tensor> {
        let t = codes[0].len();
        let mut sum: Option<Tensor> = None;
        for (q, cb) in self.codebooks.iter().enumerate() {
            let idx = Tensor::from_slice(&codes[q], t, device)?;
            let emb = cb.index_select(&idx, 0)?; // [t, dim]
            sum = Some(match sum {
                Some(acc) => (acc + emb)?,
                None => emb,
            });
        }
        let projected = sum.unwrap().matmul(&self.output_proj)?; // [t, output_dim]
        Ok(projected.t()?.unsqueeze(0)?.contiguous()?) // [1, output_dim, t]
    }
}

// ---------------------------------------------------------------- Pre-Transformer (sliding window)

struct PreTransformerLayer {
    input_norm: TtsRmsNorm,
    post_norm: TtsRmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    attn_scale: Tensor,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    mlp_scale: Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f64,
    sliding_window: usize,
}

impl PreTransformerLayer {
    fn load(w: &Weights, prefix: &str, cfg: &DecoderConfig) -> Result<Self> {
        Ok(Self {
            input_norm: TtsRmsNorm::load(w, &format!("{prefix}.input_layernorm"), cfg.rms_norm_eps)?,
            post_norm: TtsRmsNorm::load(w, &format!("{prefix}.post_attention_layernorm"), cfg.rms_norm_eps)?,
            q_proj: Linear::load(w, &format!("{prefix}.self_attn.q_proj"), false)?,
            k_proj: Linear::load(w, &format!("{prefix}.self_attn.k_proj"), false)?,
            v_proj: Linear::load(w, &format!("{prefix}.self_attn.v_proj"), false)?,
            o_proj: Linear::load(w, &format!("{prefix}.self_attn.o_proj"), false)?,
            attn_scale: w.get(&format!("{prefix}.self_attn_layer_scale.scale"))?,
            gate_proj: Linear::load(w, &format!("{prefix}.mlp.gate_proj"), false)?,
            up_proj: Linear::load(w, &format!("{prefix}.mlp.up_proj"), false)?,
            down_proj: Linear::load(w, &format!("{prefix}.mlp.down_proj"), false)?,
            mlp_scale: w.get(&format!("{prefix}.mlp_layer_scale.scale"))?,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            scale: 1.0 / (cfg.head_dim as f64).sqrt(),
            sliding_window: cfg.sliding_window,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        kv: &mut LayerKv,
    ) -> Result<Tensor> {
        let seq = x.dim(0)?;
        let h = self.input_norm.forward(x)?;
        let q = self.q_proj.forward(&h)?.reshape((1, seq, self.num_heads, self.head_dim))?.transpose(1, 2)?;
        let k = self.k_proj.forward(&h)?.reshape((1, seq, self.num_kv_heads, self.head_dim))?.transpose(1, 2)?;
        let v = self.v_proj.forward(&h)?.reshape((1, seq, self.num_kv_heads, self.head_dim))?.transpose(1, 2)?;

        let q = apply_rope(&q, cos, sin)?;
        let k = apply_rope(&k, cos, sin)?;
        // When `seq == 1` (streaming), trimming to `sliding_window` before attention is exact (no mask needed).
        // When `seq > 1` (batch), attend over the full concatenated K/V with the sliding-window mask, then trim cache.
        let (k_attn, v_attn) = if seq == 1 {
            kv.append(k, v, Some(self.sliding_window))?
        } else {
            let (k_full, v_full) = kv.append(k, v, None)?;
            let len = k_full.dim(2)?;
            if len > self.sliding_window {
                kv.k = Some(k_full.narrow(2, len - self.sliding_window, self.sliding_window)?.contiguous()?);
                kv.v = Some(v_full.narrow(2, len - self.sliding_window, self.sliding_window)?.contiguous()?);
            }
            (k_full, v_full)
        };
        let n_rep = self.num_heads / self.num_kv_heads;
        let k = repeat_kv(&k_attn, n_rep)?;
        let v = repeat_kv(&v_attn, n_rep)?;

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
        let attn = self.o_proj.forward(&attn)?.broadcast_mul(&self.attn_scale)?;
        let x = (x + attn)?;

        let h = self.post_norm.forward(&x)?;
        let mlp = self
            .down_proj
            .forward(&(self.gate_proj.forward(&h)?.silu()? * self.up_proj.forward(&h)?)?)?
            .broadcast_mul(&self.mlp_scale)?;
        Ok((x + mlp)?)
    }
}

struct PreTransformer {
    input_proj: Linear,
    layers: Vec<PreTransformerLayer>,
    norm: TtsRmsNorm,
    output_proj: Linear,
    rope: RopeCache,
    sliding_window: usize,
    device: Device,
    dtype: DType,
}

impl PreTransformer {
    fn load(w: &Weights, cfg: &DecoderConfig) -> Result<Self> {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(PreTransformerLayer::load(w, &format!("decoder.pre_transformer.layers.{i}"), cfg)?);
        }
        Ok(Self {
            input_proj: Linear::load(w, "decoder.pre_transformer.input_proj", true)?,
            layers,
            norm: TtsRmsNorm::load(w, "decoder.pre_transformer.norm", cfg.rms_norm_eps)?,
            output_proj: Linear::load(w, "decoder.pre_transformer.output_proj", true)?,
            rope: RopeCache::new(cfg.head_dim, cfg.rope_theta, 256, &w.device)?,
            sliding_window: cfg.sliding_window,
            device: w.device.clone(),
            dtype: w.dtype,
        })
    }

    /// `x` is `[t, latent_dim]`. Returns `[t, latent_dim]`.
    fn forward(&mut self, x: &Tensor, kv: &mut KvCache) -> Result<Tensor> {
        let seq = x.dim(0)?;
        let offset = kv.pos;
        let (cos, sin) = self.rope.slice(offset, seq, self.dtype)?;
        let mask = if seq == 1 {
            None
        } else {
            let full_kv = kv.layers[0].len() + seq;
            causal_mask(seq, full_kv, Some(self.sliding_window), self.dtype, &self.device)?
        };
        let mut h = self.input_proj.forward(x)?;
        for (layer, lkv) in self.layers.iter().zip(&mut kv.layers) {
            h = layer.forward(&h, &cos, &sin, mask.as_ref(), lkv)?;
        }
        kv.pos += seq;
        let h = self.norm.forward(&h)?;
        self.output_proj.forward(&h)
    }
}

// ---------------------------------------------------------------- Streaming state & top-level Decoder12Hz

#[derive(Clone, Default)]
struct BlockState {
    up_overlap: Option<Tensor>,
    res_states: [Option<Tensor>; 3],
}

#[derive(Clone)]
pub struct DecoderState {
    pre_conv: Option<Tensor>,
    pre_transformer: KvCache,
    upsample_dw: Vec<Option<Tensor>>,
    dec_in_conv: Option<Tensor>,
    dec_blocks: Vec<BlockState>,
    dec_out_conv: Option<Tensor>,
}

pub struct Decoder12Hz {
    pub cfg: DecoderConfig,
    pub total_upsample: usize,
    rvq_first: RvqGroup,
    rvq_rest: RvqGroup,
    pre_conv: CausalConv1d,
    pre_transformer: PreTransformer,
    upsample: Vec<(CausalTransConv1d, ConvNeXtBlock)>,
    dec_in_conv: CausalConv1d,
    dec_blocks: Vec<DecoderBlock>,
    dec_out_act: SnakeBeta,
    dec_out_conv: CausalConv1d,
    device: Device,
}

impl Decoder12Hz {
    /// Loads `speech_tokenizer/model.safetensors` in F32 (keeps SnakeBeta & causal filters exact).
    pub fn load(cfg: &DecoderConfig, w: &Weights) -> Result<Self> {
        let rvq_first = RvqGroup::load(w, "decoder.quantizer.rvq_first", cfg.num_semantic_quantizers)?;
        let rvq_rest = RvqGroup::load(
            w,
            "decoder.quantizer.rvq_rest",
            cfg.num_quantizers - cfg.num_semantic_quantizers,
        )?;
        let pre_conv = CausalConv1d::load(w, "decoder.pre_conv", 1, 1)?;
        let pre_transformer = PreTransformer::load(w, cfg)?;

        let mut upsample = Vec::with_capacity(cfg.upsampling_ratios.len());
        for (idx, &factor) in cfg.upsampling_ratios.iter().enumerate() {
            let up = CausalTransConv1d::load(w, &format!("decoder.upsample.{idx}.0"), factor)?;
            let cnx = ConvNeXtBlock::load(w, &format!("decoder.upsample.{idx}.1"), cfg.latent_dim)?;
            upsample.push((up, cnx));
        }

        let dec_in_conv = CausalConv1d::load(w, "decoder.decoder.0", 1, 1)?;
        let mut dec_blocks = Vec::with_capacity(cfg.upsample_rates.len());
        for (i, &rate) in cfg.upsample_rates.iter().enumerate() {
            dec_blocks.push(DecoderBlock::load(w, &format!("decoder.decoder.{}.block", i + 1), rate)?);
        }
        let act_idx = 1 + cfg.upsample_rates.len();
        let dec_out_act = SnakeBeta::load(w, &format!("decoder.decoder.{act_idx}"))?;
        let dec_out_conv = CausalConv1d::load(w, &format!("decoder.decoder.{}", act_idx + 1), 1, 1)?;

        Ok(Self {
            total_upsample: cfg.total_upsample(),
            cfg: cfg.clone(),
            rvq_first,
            rvq_rest,
            pre_conv,
            pre_transformer,
            upsample,
            dec_in_conv,
            dec_blocks,
            dec_out_act,
            dec_out_conv,
            device: w.device.clone(),
        })
    }

    pub fn new_state(&self) -> DecoderState {
        DecoderState {
            pre_conv: None,
            pre_transformer: KvCache::new(self.cfg.num_hidden_layers),
            upsample_dw: vec![None; self.upsample.len()],
            dec_in_conv: None,
            dec_blocks: vec![BlockState::default(); self.dec_blocks.len()],
            dec_out_conv: None,
        }
    }

    fn dequantize(&self, frames: &[Vec<u32>]) -> Result<Tensor> {
        let t = frames.len();
        let n_sem = self.cfg.num_semantic_quantizers;
        let n_q = self.cfg.num_quantizers;
        let mut first_codes = vec![Vec::with_capacity(t); n_sem];
        let mut rest_codes = vec![Vec::with_capacity(t); n_q - n_sem];
        for frame in frames {
            ensure!(frame.len() == n_q, "expected {n_q} codes per frame, got {}", frame.len());
            for q in 0..n_sem {
                first_codes[q].push(frame[q]);
            }
            for q in n_sem..n_q {
                rest_codes[q - n_sem].push(frame[q]);
            }
        }
        let q_first = self.rvq_first.decode(&first_codes, &self.device)?;
        if n_q > n_sem {
            let q_rest = self.rvq_rest.decode(&rest_codes, &self.device)?;
            Ok((q_first + q_rest)?)
        } else {
            Ok(q_first)
        }
    }

    /// Decodes a single 12.5 Hz frame (`len == num_quantizers`) using persistent causal state.
    /// Returns `total_upsample` mono samples (`1,920` = 80 ms @ 24 kHz on real weights) clamped to `[-1, 1]`.
    pub fn decode_frame(&mut self, frame: &[u32], state: &mut DecoderState) -> Result<Vec<f32>> {
        let hidden = self.dequantize(&[frame.to_vec()])?; // [1, codebook_dim, 1]
        let hidden = self.pre_conv.forward_stream(&hidden, &mut state.pre_conv)?; // [1, latent_dim, 1]
        let hidden = hidden.squeeze(0)?.t()?.contiguous()?; // [1, latent_dim]
        let hidden = self.pre_transformer.forward(&hidden, &mut state.pre_transformer)?; // [1, latent_dim]
        let mut h = hidden.t()?.unsqueeze(0)?.contiguous()?; // [1, latent_dim, 1]

        for ((up, cnx), dw_state) in self.upsample.iter().zip(&mut state.upsample_dw) {
            // Upsample stages have kernel == stride (right_pad == 0), so no overlap buffer is needed.
            h = up.forward_batch(&h)?;
            h = cnx.forward_stream(&h, dw_state)?;
        }

        h = self.dec_in_conv.forward_stream(&h, &mut state.dec_in_conv)?;
        for (block, bstate) in self.dec_blocks.iter().zip(&mut state.dec_blocks) {
            h = block.forward_stream(&h, bstate)?;
        }
        h = self.dec_out_act.forward(&h)?;
        h = self.dec_out_conv.forward_stream(&h, &mut state.dec_out_conv)?;
        let wav = h.clamp(-1.0f32, 1.0f32)?.i((0, 0))?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        Ok(wav)
    }

    /// Reference batch decode for all frames at once (used by parity tests and offline synthesis).
    pub fn decode_batch(&mut self, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(vec![]);
        }
        let hidden = self.dequantize(frames)?; // [1, codebook_dim, T]
        let hidden = self.pre_conv.forward_batch(&hidden)?;
        let hidden = hidden.squeeze(0)?.t()?.contiguous()?; // [T, latent_dim]
        let mut kv = KvCache::new(self.cfg.num_hidden_layers);
        let hidden = self.pre_transformer.forward(&hidden, &mut kv)?;
        let mut h = hidden.t()?.unsqueeze(0)?.contiguous()?; // [1, latent_dim, T]

        for (up, cnx) in &self.upsample {
            h = up.forward_batch(&h)?;
            h = cnx.forward_batch(&h)?;
        }

        h = self.dec_in_conv.forward_batch(&h)?;
        for block in &self.dec_blocks {
            h = block.forward_batch(&h)?;
        }
        h = self.dec_out_act.forward(&h)?;
        h = self.dec_out_conv.forward_batch(&h)?;
        let wav = h.clamp(-1.0f32, 1.0f32)?.i((0, 0))?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        Ok(wav)
    }
}
