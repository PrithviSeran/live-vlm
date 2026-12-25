//! Qwen3-TTS 5-layer MTP Code Predictor: predicts residual acoustic codebooks `1..num_code_groups-1`
//! for each 12.5 Hz audio frame from `(past_hidden, codec_embed(c_0))`.

use crate::nn::Linear;
use crate::tts::config::CodePredictorConfig;
use crate::tts::talker::{KvCache, Qwen3Layer, RopeCache, TtsRmsNorm, causal_mask};
use crate::weights::Weights;
use anyhow::Result;
use candle_core::{DType, Device, IndexOp, Tensor};

pub struct CodePredictor {
    pub cfg: CodePredictorConfig,
    small_to_mtp: Option<Linear>,
    codec_embeddings: Vec<Tensor>,
    layers: Vec<Qwen3Layer>,
    norm: TtsRmsNorm,
    lm_heads: Vec<Linear>,
    rope: RopeCache,
    device: Device,
    dtype: DType,
}

impl CodePredictor {
    pub fn load(cfg: &CodePredictorConfig, talker_hidden: usize, w: &Weights) -> Result<Self> {
        let small_to_mtp = if cfg.hidden_size != talker_hidden
            || w.has("talker.code_predictor.small_to_mtp_projection.weight")
        {
            Some(Linear::load(w, "talker.code_predictor.small_to_mtp_projection", true)?)
        } else {
            None
        };

        let n_sub = cfg.num_code_groups - 1;
        let mut codec_embeddings = Vec::with_capacity(n_sub);
        let mut lm_heads = Vec::with_capacity(n_sub);
        for q in 0..n_sub {
            codec_embeddings.push(w.get(&format!("talker.code_predictor.model.codec_embedding.{q}.weight"))?);
            lm_heads.push(Linear::load(w, &format!("talker.code_predictor.lm_head.{q}"), false)?);
        }

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Qwen3Layer::load(
                w,
                &format!("talker.code_predictor.model.layers.{i}"),
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
                cfg.attention_bias,
            )?);
        }
        let norm = TtsRmsNorm::load(w, "talker.code_predictor.model.norm", cfg.rms_norm_eps)?;
        let rope = RopeCache::new(cfg.head_dim, cfg.rope_theta, cfg.num_code_groups + 4, &w.device)?;

        Ok(Self {
            cfg: cfg.clone(),
            small_to_mtp,
            codec_embeddings,
            layers,
            norm,
            lm_heads,
            rope,
            device: w.device.clone(),
            dtype: w.dtype,
        })
    }

    fn project(&self, x: &Tensor) -> Result<Tensor> {
        match &self.small_to_mtp {
            Some(proj) => proj.forward(x),
            None => Ok(x.clone()),
        }
    }

    fn forward_steps(&mut self, embeds: &Tensor, kv: &mut KvCache) -> Result<Tensor> {
        let seq = embeds.dim(0)?;
        let offset = kv.pos;
        let (cos, sin) = self.rope.slice(offset, seq, self.dtype)?;
        let mask = causal_mask(seq, offset + seq, None, self.dtype, &self.device)?;
        let mut h = self.project(embeds)?;
        for (layer, lkv) in self.layers.iter().zip(&mut kv.layers) {
            h = layer.forward(&h, &cos, &sin, mask.as_ref(), lkv)?;
        }
        kv.pos += seq;
        let h = self.norm.forward(&h)?;
        Ok(h.i(seq - 1..seq)?)
    }

    /// Generates `[c_0, c_1, ..., c_{Q-1}]` and returns `(codes, summed_codec_embed [1, talker_hidden])`.
    /// `sample_fn` chooses a token ID from logits (`[cp_vocab]`).
    pub fn predict_frame(
        &mut self,
        past_hidden: &Tensor,
        c0: u32,
        c0_embed: &Tensor,
        mut sample_fn: impl FnMut(&Tensor) -> Result<u32>,
    ) -> Result<(Vec<u32>, Tensor)> {
        let n_sub = self.cfg.num_code_groups - 1;
        let mut codes = Vec::with_capacity(self.cfg.num_code_groups);
        codes.push(c0);

        let mut kv = KvCache::new(self.layers.len());
        let mut summed = c0_embed.clone();

        // Step 0 (prefill): `[past_hidden, c0_embed]` -> `lm_head[0]` -> `c_1`
        let prefill = Tensor::cat(&[past_hidden, c0_embed], 0)?;
        let h0 = self.forward_steps(&prefill, &mut kv)?;
        let logits0 = self.lm_heads[0].forward(&h0)?.squeeze(0)?;
        let mut prev_code = sample_fn(&logits0)?;
        codes.push(prev_code);

        // Steps 1..n_sub-1: embed `c_q` with `codec_embeddings[q-1]`, forward 1 token -> `lm_head[q]` -> `c_{q+1}`
        for q in 1..n_sub {
            let idx = Tensor::from_slice(&[prev_code], 1, &self.device)?;
            let emb = self.codec_embeddings[q - 1].index_select(&idx, 0)?;
            summed = (summed + &emb)?;
            let h = self.forward_steps(&emb, &mut kv)?;
            let logits = self.lm_heads[q].forward(&h)?.squeeze(0)?;
            prev_code = sample_fn(&logits)?;
            codes.push(prev_code);
        }

        // Add final codebook embedding (`c_{Q-1}` via `codec_embeddings[n_sub - 1]`)
        let idx = Tensor::from_slice(&[prev_code], 1, &self.device)?;
        let last_emb = self.codec_embeddings[n_sub - 1].index_select(&idx, 0)?;
        summed = (summed + last_emb)?;

        Ok((codes, summed))
    }
}
