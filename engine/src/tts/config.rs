//! Configuration structs matching official Hugging Face `Qwen/Qwen3-TTS-12Hz-*` checkpoints
//! (`config.json` and `speech_tokenizer/config.json`).

use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct TtsConfig {
    #[serde(default = "default_assistant_id")]
    pub assistant_token_id: u32,
    #[serde(default = "default_im_start_id")]
    pub im_start_token_id: u32,
    #[serde(default = "default_im_end_id")]
    pub im_end_token_id: u32,
    #[serde(default = "default_tts_pad_id")]
    pub tts_pad_token_id: u32,
    #[serde(default = "default_tts_bos_id")]
    pub tts_bos_token_id: u32,
    #[serde(default = "default_tts_eos_id")]
    pub tts_eos_token_id: u32,
    #[serde(default)]
    pub tts_model_size: String,
    #[serde(default)]
    pub tts_model_type: String,
    pub talker_config: TalkerConfig,
}

fn default_assistant_id() -> u32 { 77091 }
fn default_im_start_id() -> u32 { 151644 }
fn default_im_end_id() -> u32 { 151645 }
fn default_tts_pad_id() -> u32 { 151671 }
fn default_tts_bos_id() -> u32 { 151672 }
fn default_tts_eos_id() -> u32 { 151673 }

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum DialectFlag {
    Bool(bool),
    Name(String),
}

impl DialectFlag {
    pub fn as_dialect(&self) -> Option<&str> {
        match self {
            DialectFlag::Name(s) if !s.is_empty() => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TalkerConfig {
    pub code_predictor_config: CodePredictorConfig,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_num_code_groups")]
    pub num_code_groups: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub attention_bias: bool,
    pub text_hidden_size: usize,
    pub text_vocab_size: usize,
    pub vocab_size: usize,
    pub codec_pad_id: u32,
    pub codec_bos_id: u32,
    pub codec_eos_token_id: u32,
    pub codec_think_id: u32,
    pub codec_nothink_id: u32,
    pub codec_think_bos_id: u32,
    pub codec_think_eos_id: u32,
    #[serde(default)]
    pub codec_language_id: HashMap<String, u32>,
    #[serde(default)]
    pub spk_id: HashMap<String, u32>,
    #[serde(default)]
    pub spk_is_dialect: HashMap<String, DialectFlag>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CodePredictorConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_num_code_groups")]
    pub num_code_groups: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub attention_bias: bool,
    pub vocab_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpeechTokenizerConfig {
    #[serde(default = "default_sample_rate")]
    pub output_sample_rate: usize,
    #[serde(default = "default_upsample_rate")]
    pub decode_upsample_rate: usize,
    pub decoder_config: DecoderConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecoderConfig {
    pub latent_dim: usize,
    pub codebook_dim: usize,
    pub codebook_size: usize,
    pub decoder_dim: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_hidden_layers: usize,
    pub num_quantizers: usize,
    #[serde(default = "default_num_semantic")]
    pub num_semantic_quantizers: usize,
    #[serde(default = "default_dec_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_dec_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_sliding_window")]
    pub sliding_window: usize,
    pub upsample_rates: Vec<usize>,
    pub upsampling_ratios: Vec<usize>,
}

fn default_head_dim() -> usize { 128 }
fn default_num_code_groups() -> usize { 16 }
fn default_rms_eps() -> f64 { 1e-6 }
fn default_rope_theta() -> f64 { 1_000_000.0 }
fn default_sample_rate() -> usize { 24_000 }
fn default_upsample_rate() -> usize { 1_920 }
fn default_num_semantic() -> usize { 1 }
fn default_dec_rms_eps() -> f64 { 1e-5 }
fn default_dec_rope_theta() -> f64 { 10_000.0 }
fn default_sliding_window() -> usize { 72 }

impl TtsConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }
}

impl SpeechTokenizerConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("speech_tokenizer").join("config.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }
}

impl DecoderConfig {
    pub fn total_upsample(&self) -> usize {
        self.upsample_rates.iter().chain(&self.upsampling_ratios).product()
    }
}
