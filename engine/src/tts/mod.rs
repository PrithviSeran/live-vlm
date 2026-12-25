//! Qwen3-TTS-12Hz streaming text-to-speech engine (`Talker` + 5-layer `CodePredictor` + 12Hz `Decoder12Hz`).
//!
//! Supports both `Qwen3-TTS-12Hz-0.6B-CustomVoice` and `Qwen3-TTS-12Hz-1.7B-CustomVoice` from a
//! single codebase (auto-detected from `config.json`) on `candle-core = 0.11.1` (CPU / Metal / CUDA).

pub mod caramel;
pub mod config;
pub mod decoder;
pub mod predictor;
pub mod talker;
pub mod tokenizer;

use crate::speak::Voice;
use crate::tts::config::{SpeechTokenizerConfig, TtsConfig};
use crate::tts::decoder::{Decoder12Hz, DecoderState};
use crate::tts::predictor::CodePredictor;
use crate::tts::talker::{KvCache, Talker};
use crate::tts::tokenizer::TtsTokenizer;
use crate::weights::Weights;
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use std::collections::{HashSet, VecDeque};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Sampling {
    pub do_sample: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub subtalker_do_sample: bool,
    pub subtalker_temperature: f32,
    pub subtalker_top_k: usize,
    pub subtalker_top_p: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            do_sample: true,
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
            subtalker_do_sample: true,
            subtalker_temperature: 0.9,
            subtalker_top_k: 50,
            subtalker_top_p: 1.0,
            seed: 42,
        }
    }
}

impl Sampling {
    pub fn greedy() -> Self {
        Self { do_sample: false, subtalker_do_sample: false, repetition_penalty: 1.0, ..Self::default() }
    }
}

/// Cached static prefix state (`instruct + role + codec_header + speaker`) so each utterance
/// starts with a fast KV clone instead of re-prefilling the prefix.
struct PrefixCache {
    key: (String, String, Option<String>),
    kv: KvCache,
}

struct Utterance {
    speaker: String,
    language: String,
    instruct: Option<String>,
    /// Raw text accumulated before splitting at word boundaries.
    text_buf: String,
    /// Pending tokenized text IDs ready to feed into the Talker's dual-track stream.
    pending_text: VecDeque<u32>,
    /// Whether the Talker prefix + first text token has been prefilled.
    started: bool,
    /// Whether `tts_eos_token_id` has already been fed into the text track.
    eos_text_sent: bool,
    /// Total text tokens ingested (used for runaway-frame cap).
    total_text_tokens: usize,
    /// Frames emitted so far.
    frames: usize,
    /// Next primary semantic token `c_0` to decode on the next frame step.
    next_c0: Option<u32>,
    /// Talker last hidden state (`[1, hidden]`) corresponding to `next_c0`.
    past_hidden: Option<Tensor>,
    /// Talker KV cache for this utterance.
    kv: KvCache,
    /// Causal 12Hz waveform decoder state for this utterance.
    dec_state: DecoderState,
    /// Previously emitted `c_0` tokens (for repetition penalty).
    seen_c0: HashSet<u32>,
    /// Whether `codec_eos_token_id` or max_frames has ended generation.
    done: bool,
}

pub struct Qwen3Tts {
    pub cfg: TtsConfig,
    pub tok_cfg: SpeechTokenizerConfig,
    pub tokenizer: TtsTokenizer,
    pub talker: Talker,
    pub predictor: CodePredictor,
    pub decoder: Decoder12Hz,
    pub sampling: Sampling,
    pub language: String,
    /// Minimum words buffered before opening the Talker stream (trades ~15–20 ms for clean prosody).
    pub min_words: usize,
    /// Hard upper bound on frames per utterance (`0` = dynamic `max(30, text_tokens * 8)`).
    pub max_frames_override: Option<usize>,
    /// Official `CustomVoice` default (`true`): prefills buffered clause text + `tts_eos` paired with
    /// `codec_pad`, followed by `tts_pad + codec_bos`, then streams 80 ms audio frames. Set `false` for
    /// strict token-per-frame dual-track streaming.
    pub non_streaming_text: bool,
    tts_bos_embed: Tensor,
    tts_eos_embed: Tensor,
    tts_pad_embed: Tensor,
    prefix_cache: Option<PrefixCache>,
    utterance: Option<Utterance>,
    rng: u64,
    /// Cumulative per-stage synthesis timings (seconds) and frame count for profiling.
    pub stats: SynthStats,
}

#[derive(Debug, Clone, Default)]
pub struct SynthStats {
    pub frames: usize,
    pub prefill_s: f64,
    pub talker_s: f64,
    pub predictor_s: f64,
    pub decoder_s: f64,
}

impl Qwen3Tts {
    pub fn load(dir: &Path, device: &Device, dtype: DType) -> Result<Self> {
        if dtype == DType::F16 {
            eprintln!("warning: Qwen3-TTS-12Hz is trained in bf16; f16 can overflow into noise (use bf16 or f32)");
        }
        let cfg = TtsConfig::load(dir)?;
        let tok_cfg = SpeechTokenizerConfig::load(dir)?;
        let tokenizer = TtsTokenizer::load(dir)?;

        let weights = Weights::open(dir, device, dtype).with_context(|| format!("opening TTS weights in {}", dir.display()))?;
        let talker = Talker::load(&cfg.talker_config, &weights)?;
        let predictor = CodePredictor::load(&cfg.talker_config.code_predictor_config, cfg.talker_config.hidden_size, &weights)?;

        // Load the 12Hz causal waveform decoder in F32 for exact SnakeBeta & conv precision.
        // On Apple Metal, Candle's naive Metal conv1d/conv_transpose1d is ~17x slower than CPU+Accelerate
        // (~790 ms vs ~47 ms per 80 ms frame), so keep the small decoder on CPU while Talker+Predictor use Metal.
        let dec_device = if device.is_metal() { Device::Cpu } else { device.clone() };
        let dec_weights = Weights::open(&dir.join("speech_tokenizer"), &dec_device, DType::F32)
            .with_context(|| format!("opening speech_tokenizer weights in {}", dir.display()))?;
        let decoder = Decoder12Hz::load(&tok_cfg.decoder_config, &dec_weights)?;

        let specials = talker.project_text(&[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id])?;
        let tts_bos_embed = specials.narrow(0, 0, 1)?;
        let tts_eos_embed = specials.narrow(0, 1, 1)?;
        let tts_pad_embed = specials.narrow(0, 2, 1)?;

        let sampling = Sampling::default();
        let rng = sampling.seed;
        Ok(Self {
            cfg,
            tok_cfg,
            tokenizer,
            talker,
            predictor,
            decoder,
            sampling,
            language: "english".to_string(),
            min_words: 3,
            max_frames_override: None,
            non_streaming_text: true,
            tts_bos_embed,
            tts_eos_embed,
            tts_pad_embed,
            prefix_cache: None,
            utterance: None,
            rng,
            stats: SynthStats::default(),
        })
    }

    pub fn with_sampling(mut self, sampling: Sampling) -> Self {
        self.rng = sampling.seed;
        self.sampling = sampling;
        self
    }

    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = language.into();
        self
    }

    pub fn with_min_words(mut self, min_words: usize) -> Self {
        self.min_words = min_words;
        self
    }

    pub fn with_non_streaming_text(mut self, non_streaming: bool) -> Self {
        self.non_streaming_text = non_streaming;
        self
    }

    pub fn sample_rate(&self) -> usize {
        self.tok_cfg.output_sample_rate
    }

    pub fn samples_per_frame(&self) -> usize {
        self.decoder.total_upsample
    }

    /// Pre-warms GPU kernels and populates the static `(speaker, language, instruct)` prefix KV cache.
    pub fn warmup(&mut self, speaker: &str, instruct: Option<&str>) -> Result<()> {
        let saved_cap = self.max_frames_override;
        let saved_stats = self.stats.clone();
        self.max_frames_override = Some(1);
        let _ = self.synthesize("ok", speaker, instruct);
        self.max_frames_override = saved_cap;
        self.stats = saved_stats;
        Ok(())
    }

    /// Offline synthesis helper returning `(codec_frames, waveform_f32)`.
    pub fn synthesize(
        &mut self,
        text: &str,
        speaker: &str,
        instruct: Option<&str>,
    ) -> Result<(Vec<Vec<u32>>, Vec<f32>)> {
        let saved_min = self.min_words;
        self.min_words = 0;
        let res = (|| -> Result<(Vec<Vec<u32>>, Vec<f32>)> {
            self.begin(speaker, instruct)?;
            let mut frames_codes = Vec::new();
            let mut wav = Vec::new();
            let cleaned = sanitize_for_tts(text);
            let ids = self.tokenizer.encode_text(&cleaned);
            if ids.is_empty() {
                self.reset()?;
                return Ok((frames_codes, wav));
            }
            let u = self.utterance.as_mut().unwrap();
            u.pending_text.extend(ids.iter().copied());
            u.total_text_tokens += ids.len();
            self.ensure_started()?;
            while let Some((codes, pcm)) = self.step_frame(true)? {
                frames_codes.push(codes);
                wav.extend_from_slice(&pcm);
            }
            self.reset()?;
            Ok((frames_codes, wav))
        })();
        self.min_words = saved_min;
        res
    }

    fn resolve_language_id(&self, language: &str, speaker: &str) -> Result<Option<u32>> {
        let lang_l = language.to_ascii_lowercase();
        let spk_l = speaker.to_ascii_lowercase();
        let mut lang_id = if lang_l == "auto" || lang_l.is_empty() {
            None
        } else {
            Some(
                *self
                    .cfg
                    .talker_config
                    .codec_language_id
                    .get(&lang_l)
                    .with_context(|| format!("unsupported language {language:?}"))?,
            )
        };
        if (lang_l == "chinese" || lang_l == "auto") && !spk_l.is_empty() {
            if let Some(dialect) = self.cfg.talker_config.spk_is_dialect.get(&spk_l).and_then(|d| d.as_dialect()) {
                if let Some(&id) = self.cfg.talker_config.codec_language_id.get(dialect) {
                    lang_id = Some(id);
                }
            }
        }
        Ok(lang_id)
    }

    fn resolve_speaker_id(&self, speaker: &str) -> Result<Option<u32>> {
        if speaker.is_empty() {
            return Ok(None);
        }
        let spk_l = speaker.to_ascii_lowercase();
        let id = *self
            .cfg
            .talker_config
            .spk_id
            .get(&spk_l)
            .with_context(|| format!("unknown CustomVoice speaker {speaker:?}"))?;
        Ok(Some(id))
    }

    /// Builds or fetches the cached KV state for `[instruct?, role(3), codec_header + speaker + tts_bos]`.
    fn get_or_build_prefix_kv(
        &mut self,
        speaker: &str,
        language: &str,
        instruct: Option<&str>,
    ) -> Result<KvCache> {
        let key = (speaker.to_string(), language.to_string(), instruct.map(|s| s.to_string()));
        if let Some(cache) = &self.prefix_cache {
            if cache.key == key {
                return Ok(cache.kv.clone());
            }
        }

        let mut parts: Vec<Tensor> = Vec::new();
        if let Some(inst) = instruct.filter(|s| !s.trim().is_empty()) {
            let inst_ids = self.tokenizer.encode_instruct(inst, self.cfg.im_start_token_id, self.cfg.im_end_token_id);
            parts.push(self.talker.project_text(&inst_ids)?);
        }

        // Role prefix: `<|im_start|>assistant\n`
        let role = self.tokenizer.role_prefix(self.cfg.im_start_token_id, self.cfg.assistant_token_id);
        parts.push(self.talker.project_text(&role)?);

        // Codec header + optional speaker + codec_pad (everything before `codec_bos_id`)
        let tc = &self.cfg.talker_config;
        let lang_id = self.resolve_language_id(language, speaker)?;
        let mut codec_prefix = match lang_id {
            Some(lid) => vec![tc.codec_think_id, tc.codec_think_bos_id, lid, tc.codec_think_eos_id],
            None => vec![tc.codec_nothink_id, tc.codec_think_bos_id, tc.codec_think_eos_id],
        };
        if let Some(spk_id) = self.resolve_speaker_id(speaker)? {
            codec_prefix.push(spk_id);
        }
        codec_prefix.push(tc.codec_pad_id);

        // Pair `codec_prefix` with `[tts_pad * (len - 1), tts_bos]` (matches modeling_qwen3_tts.py L2202-2206)
        let n_pad = codec_prefix.len() - 1;
        let pad_block = self.tts_pad_embed.repeat((n_pad, 1))?;
        let text_header = Tensor::cat(&[&pad_block, &self.tts_bos_embed], 0)?;
        let codec_header = self.talker.embed_codec(&codec_prefix)?;
        parts.push((text_header + codec_header)?);

        let refs: Vec<&Tensor> = parts.iter().collect();
        let prefix_embeds = Tensor::cat(&refs, 0)?;

        let mut kv = KvCache::new(self.cfg.talker_config.num_hidden_layers);
        let _ = self.talker.forward(&prefix_embeds, &mut kv)?;
        self.prefix_cache = Some(PrefixCache { key, kv: kv.clone() });
        Ok(kv)
    }

    fn ensure_started(&mut self) -> Result<bool> {
        let need_start = match &self.utterance {
            Some(u) if !u.started && !u.pending_text.is_empty() => true,
            _ => false,
        };
        if !need_start {
            return Ok(self.utterance.as_ref().is_some_and(|u| u.started));
        }

        let (speaker, language, instruct, all_toks) = {
            let u = self.utterance.as_mut().unwrap();
            let toks: Vec<u32> = if self.non_streaming_text {
                u.eos_text_sent = true;
                u.pending_text.drain(..).collect()
            } else {
                vec![u.pending_text.pop_front().unwrap()]
            };
            (u.speaker.clone(), u.language.clone(), u.instruct.clone(), toks)
        };

        let t_pre = std::time::Instant::now();
        let mut kv = self.get_or_build_prefix_kv(&speaker, &language, instruct.as_deref())?;
        let prefill_embed = if self.non_streaming_text {
            // Official `CustomVoice` non_streaming_mode=True (modeling_qwen3_tts.py L2224-2238):
            // `[text_toks, tts_eos] + codec_pad*(N+1)` followed by `tts_pad + codec_bos`.
            let text_embs = self.talker.project_text(&all_toks)?;
            let text_with_eos = Tensor::cat(&[&text_embs, &self.tts_eos_embed], 0)?;
            let n_pad = all_toks.len() + 1;
            let codec_pads = self.talker.embed_codec(&vec![self.cfg.talker_config.codec_pad_id; n_pad])?;
            let text_part = (text_with_eos + codec_pads)?;
            let bos_codec = self.talker.embed_codec(&[self.cfg.talker_config.codec_bos_id])?;
            let bos_part = (&self.tts_pad_embed + &bos_codec)?;
            Tensor::cat(&[&text_part, &bos_part], 0)?
        } else {
            // Dual-track streaming: first text token + `codec_bos_id`.
            let first_text = self.talker.project_text(&all_toks)?;
            let bos_codec = self.talker.embed_codec(&[self.cfg.talker_config.codec_bos_id])?;
            (first_text + bos_codec)?
        };
        let (past_hidden, logits) = self.talker.forward(&prefill_embed, &mut kv)?;

        let c0 = self.sample_talker(&logits, 0, &HashSet::new())?;
        self.stats.prefill_s += t_pre.elapsed().as_secs_f64();
        let u = self.utterance.as_mut().unwrap();
        u.kv = kv;
        u.past_hidden = Some(past_hidden);
        u.next_c0 = Some(c0);
        u.started = true;
        Ok(true)
    }

    /// Runs one 12.5 Hz frame: predicts `c_1..c_{Q-1}`, decodes 1,920 PCM samples, and steps the Talker.
    fn step_frame(&mut self, finishing: bool) -> Result<Option<(Vec<u32>, Vec<f32>)>> {
        let Some(u) = self.utterance.as_ref() else { return Ok(None) };
        if !u.started || u.done {
            return Ok(None);
        }
        let max_frames = self
            .max_frames_override
            .unwrap_or_else(|| (u.total_text_tokens * 8).max(30).min(2048));
        if u.frames >= max_frames {
            self.utterance.as_mut().unwrap().done = true;
            return Ok(None);
        }

        let c0 = match u.next_c0 {
            Some(c) if c == self.cfg.talker_config.codec_eos_token_id => {
                self.utterance.as_mut().unwrap().done = true;
                return Ok(None);
            }
            Some(c) => c,
            None => return Ok(None),
        };
        let past_hidden = u.past_hidden.clone().unwrap();

        // 1. Predict residual codebooks c_1..c_{Q-1} via 5-layer MTP Code Predictor.
        let t_pred = std::time::Instant::now();
        let c0_embed = self.talker.embed_codec(&[c0])?;
        let sampling = self.sampling.clone();
        let mut rng = self.rng;
        let (codes, summed_codec) = self.predictor.predict_frame(&past_hidden, c0, &c0_embed, |logits| {
            sample_token(
                logits,
                sampling.subtalker_do_sample,
                sampling.subtalker_temperature,
                sampling.subtalker_top_k,
                sampling.subtalker_top_p,
                1.0,
                None,
                None,
                &mut rng,
            )
        })?;
        self.rng = rng;
        self.stats.predictor_s += t_pred.elapsed().as_secs_f64();

        // 2. Decode `[c_0..c_{Q-1}]` through stateful causal 12Hz ConvNet -> 80 ms PCM.
        let t_dec = std::time::Instant::now();
        let pcm = {
            let u = self.utterance.as_mut().unwrap();
            self.decoder.decode_frame(&codes, &mut u.dec_state)?
        };
        self.stats.decoder_s += t_dec.elapsed().as_secs_f64();

        // 3. Fuse `summed_codec + next_text_embed` and advance Talker for next frame.
        let t_talk = std::time::Instant::now();
        let next_text_embed = {
            let u = self.utterance.as_mut().unwrap();
            u.seen_c0.insert(c0);
            u.frames += 1;
            if let Some(tok) = u.pending_text.pop_front() {
                self.talker.project_text(&[tok])?
            } else if finishing && !u.eos_text_sent {
                u.eos_text_sent = true;
                self.tts_eos_embed.clone()
            } else {
                self.tts_pad_embed.clone()
            }
        };
        let next_in = (summed_codec + next_text_embed)?;
        let (new_hidden, logits) = {
            let u = self.utterance.as_mut().unwrap();
            self.talker.forward(&next_in, &mut u.kv)?
        };
        let (frame_idx, seen) = {
            let u = self.utterance.as_ref().unwrap();
            (u.frames, u.seen_c0.clone())
        };
        let next_c0 = self.sample_talker(&logits, frame_idx, &seen)?;
        self.stats.talker_s += t_talk.elapsed().as_secs_f64();
        self.stats.frames += 1;
        let u = self.utterance.as_mut().unwrap();
        u.past_hidden = Some(new_hidden);
        u.next_c0 = Some(next_c0);
        if next_c0 == self.cfg.talker_config.codec_eos_token_id {
            u.done = true;
        }
        Ok(Some((codes, pcm)))
    }

    fn sample_talker(&mut self, logits: &Tensor, step: usize, seen: &HashSet<u32>) -> Result<u32> {
        let vocab = self.cfg.talker_config.vocab_size;
        let eos = self.cfg.talker_config.codec_eos_token_id;
        // Official Qwen3-TTS suppresses all control IDs in `[vocab - 1024 .. vocab)` except EOS
        // (and also suppresses EOS for the first `min_new_tokens = 2` steps).
        let suppress_from = vocab.saturating_sub(1024).max(self.cfg.talker_config.code_predictor_config.vocab_size);
        let allow_eos = step >= 2;
        let mut rng = self.rng;
        let id = sample_token(
            logits,
            self.sampling.do_sample,
            self.sampling.temperature,
            self.sampling.top_k,
            self.sampling.top_p,
            self.sampling.repetition_penalty,
            Some(seen),
            Some((suppress_from, eos, allow_eos)),
            &mut rng,
        )?;
        self.rng = rng;
        Ok(id)
    }

    /// Runs one complete `non_streaming_text` clause (prefills `[ids, tts_eos]` + `codec_bos` and
    /// streams each 80 ms PCM frame immediately via `on_chunk` until codec EOS or cancellation).
    fn synthesize_clause(
        &mut self,
        ids: Vec<u32>,
        cancelled: &dyn Fn() -> bool,
        on_chunk: &mut dyn FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()> {
        if ids.is_empty() || cancelled() {
            return Ok(());
        }
        let (speaker, language, instruct) = {
            let u = self.utterance.as_ref().unwrap();
            (u.speaker.clone(), u.language.clone(), u.instruct.clone())
        };
        let t_pre = std::time::Instant::now();
        let mut kv = self.get_or_build_prefix_kv(&speaker, &language, instruct.as_deref())?;
        let text_embs = self.talker.project_text(&ids)?;
        let text_with_eos = Tensor::cat(&[&text_embs, &self.tts_eos_embed], 0)?;
        let n_pad = ids.len() + 1;
        let codec_pads = self.talker.embed_codec(&vec![self.cfg.talker_config.codec_pad_id; n_pad])?;
        let text_part = (text_with_eos + codec_pads)?;
        let bos_codec = self.talker.embed_codec(&[self.cfg.talker_config.codec_bos_id])?;
        let bos_part = (&self.tts_pad_embed + &bos_codec)?;
        let prefill_embed = Tensor::cat(&[&text_part, &bos_part], 0)?;
        let (past_hidden, logits) = self.talker.forward(&prefill_embed, &mut kv)?;
        let c0 = self.sample_talker(&logits, 0, &HashSet::new())?;
        self.stats.prefill_s += t_pre.elapsed().as_secs_f64();

        {
            let u = self.utterance.as_mut().unwrap();
            u.kv = kv;
            u.past_hidden = Some(past_hidden);
            u.next_c0 = Some(c0);
            u.started = true;
            u.eos_text_sent = true;
            u.total_text_tokens = ids.len();
            u.frames = 0;
            u.seen_c0.clear();
            u.done = false;
            u.dec_state = self.decoder.new_state();
        }

        while !cancelled() {
            match self.step_frame(true)? {
                Some((_, pcm)) => on_chunk(pcm)?,
                None => break,
            }
        }
        if let Some(u) = self.utterance.as_mut() {
            u.started = false;
            u.done = false;
        }
        Ok(())
    }

    /// Extracts a completed clause ending at sentence punctuation (`.!?`) or comma/semicolon once `min_words` reached.
    fn take_ready_clause(&mut self, force_all: bool) -> Option<String> {
        let u = self.utterance.as_mut()?;
        if u.text_buf.trim().is_empty() {
            if force_all {
                u.text_buf.clear();
            }
            return None;
        }
        if force_all {
            let s = std::mem::take(&mut u.text_buf);
            return Some(s);
        }
        let words = u.text_buf.split_whitespace().count();
        let split_at = u
            .text_buf
            .char_indices()
            .find_map(|(idx, ch)| {
                let is_sentence_end = matches!(ch, '.' | '!' | '?' | '\n');
                let is_clause_end = matches!(ch, ',' | ';' | ':') && words >= self.min_words;
                (is_sentence_end || is_clause_end).then_some(idx + ch.len_utf8())
            })?;
        Some(u.text_buf.drain(..split_at).collect())
    }
    fn flush_text_buf(&mut self, force_all: bool) {
        let Some(u) = self.utterance.as_mut() else { return };
        if u.text_buf.is_empty() {
            return;
        }
        let split_at = if force_all {
            u.text_buf.len()
        } else {
            // Split BEFORE the last whitespace so leading spaces stay attached to the following word
            // (matching Qwen byte-level BPE where spaces prefix words rather than emitting standalone space tokens).
            u.text_buf
                .char_indices()
                .rev()
                .find_map(|(idx, ch)| (ch.is_whitespace() && idx > 0).then_some(idx))
                .unwrap_or(0)
        };
        if split_at == 0 {
            return;
        }
        let ready: String = u.text_buf.drain(..split_at).collect();
        let cleaned = sanitize_for_tts(&ready);
        if !cleaned.is_empty() {
            let ids = self.tokenizer.encode_text(&cleaned);
            u.total_text_tokens += ids.len();
            u.pending_text.extend(ids);
        }
    }
}

impl Voice for Qwen3Tts {
    fn begin(&mut self, speaker: &str, instruct: Option<&str>) -> Result<()> {
        let dec_state = self.decoder.new_state();
        self.utterance = Some(Utterance {
            speaker: speaker.to_string(),
            language: self.language.clone(),
            instruct: instruct.map(|s| s.to_string()),
            text_buf: String::new(),
            pending_text: VecDeque::new(),
            started: false,
            eos_text_sent: false,
            total_text_tokens: 0,
            frames: 0,
            next_c0: None,
            past_hidden: None,
            kv: KvCache::new(self.cfg.talker_config.num_hidden_layers),
            dec_state,
            seen_c0: HashSet::new(),
            done: false,
        });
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
        let Some(u) = self.utterance.as_mut() else {
            bail!("Voice::push_text called before Voice::begin");
        };
        u.text_buf.push_str(text);

        if self.non_streaming_text {
            while let Some(clause) = self.take_ready_clause(false) {
                let cleaned = sanitize_for_tts(&clause);
                let ids = self.tokenizer.encode_text(cleaned.trim());
                self.synthesize_clause(ids, cancelled, on_chunk)?;
                if cancelled() {
                    self.reset()?;
                    return Ok(());
                }
            }
            return Ok(());
        }

        if u.done {
            return Ok(());
        }
        self.flush_text_buf(false);

        // Wait for `min_words` (or punctuation) before starting the first audio frame.
        let ready_to_start = {
            let u = self.utterance.as_ref().unwrap();
            if u.started {
                true
            } else {
                let words = u.total_text_tokens;
                let has_punct = text.chars().any(|c| matches!(c, '.' | '!' | '?' | ',' | ':' | ';'));
                !u.pending_text.is_empty() && (words >= self.min_words || has_punct)
            }
        };
        if !ready_to_start {
            return Ok(());
        }
        self.ensure_started()?;

        // While text is still streaming, emit frames as long as we have buffered text tokens.
        while !cancelled() {
            let pending = self.utterance.as_ref().map_or(0, |u| u.pending_text.len());
            if pending == 0 {
                break;
            }
            match self.step_frame(false)? {
                Some((_, pcm)) => on_chunk(pcm)?,
                None => break,
            }
        }
        if cancelled() {
            self.reset()?;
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
        if self.utterance.is_none() {
            return Ok(());
        }
        if self.non_streaming_text {
            if let Some(clause) = self.take_ready_clause(true) {
                let cleaned = sanitize_for_tts(&clause);
                let ids = self.tokenizer.encode_text(cleaned.trim());
                self.synthesize_clause(ids, cancelled, on_chunk)?;
            }
            self.reset()?;
            return Ok(());
        }
        self.flush_text_buf(true);
        if !self.ensure_started()? {
            self.reset()?;
            return Ok(());
        }
        while !cancelled() {
            match self.step_frame(true)? {
                Some((_, pcm)) => on_chunk(pcm)?,
                None => break,
            }
        }
        self.reset()?;
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.utterance = None;
        Ok(())
    }
}

/// Strips residual markdown and normalizes punctuation (em-dashes, curly quotes, ellipsis) so
/// assistant replies sound natural and avoid stochastic TTS prosody glitches.
pub fn sanitize_for_tts(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '`' | '*' => continue,
            '#' if out.is_empty() || out.ends_with('\n') => {
                while chars.peek() == Some(&'#') {
                    chars.next();
                }
                if chars.peek() == Some(&' ') {
                    chars.next();
                }
            }
            '—' | '–' => {
                while out.ends_with(' ') {
                    out.pop();
                }
                if !out.is_empty() && !out.ends_with([',', '.', '!', '?']) {
                    out.push(',');
                }
                if !out.ends_with(' ') && !out.is_empty() {
                    out.push(' ');
                }
                while chars.peek() == Some(&' ') {
                    chars.next();
                }
            }
            '’' | '‘' => out.push('\''),
            '“' | '”' => out.push('"'),
            '…' => out.push_str("..."),
            '\n' | ' ' => {
                if !out.ends_with(' ') && !out.is_empty() {
                    out.push(' ');
                }
            }
            _ => out.push(c),
        }
    }
    out.trim_end().to_string()
}

/// Sampling matching official Qwen3-TTS (`do_sample`, `temperature`, `top_k`, `top_p`, `repetition_penalty`,
/// control token suppression). Uses deterministic SplitMix64 PRNG.
#[allow(clippy::too_many_arguments)]
fn sample_token(
    logits: &Tensor,
    do_sample: bool,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
    seen: Option<&HashSet<u32>>,
    suppress: Option<(usize, u32, bool)>,
    rng: &mut u64,
) -> Result<u32> {
    let mut v = logits.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    if let Some((from, eos, allow_eos)) = suppress {
        for (i, val) in v.iter_mut().enumerate().skip(from) {
            if !(allow_eos && i as u32 == eos) {
                *val = f32::NEG_INFINITY;
            }
        }
        if !allow_eos && (eos as usize) < v.len() {
            v[eos as usize] = f32::NEG_INFINITY;
        }
    }
    if repetition_penalty > 1.0 {
        if let Some(seen) = seen {
            for &id in seen {
                if let Some(val) = v.get_mut(id as usize) {
                    if *val > 0.0 {
                        *val /= repetition_penalty;
                    } else {
                        *val *= repetition_penalty;
                    }
                }
            }
        }
    }
    if !do_sample || temperature <= 0.0 {
        let best = v
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i as u32);
        return Ok(best);
    }

    let inv_t = 1.0 / temperature;
    let mut pairs: Vec<(u32, f32)> = v
        .into_iter()
        .enumerate()
        .filter(|(_, x)| x.is_finite())
        .map(|(i, x)| (i as u32, x * inv_t))
        .collect();
    if pairs.is_empty() {
        return Ok(0);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    if top_k > 0 && pairs.len() > top_k {
        pairs.truncate(top_k);
    }
    let max_l = pairs[0].1;
    let mut sum = 0.0f32;
    for (_, l) in &mut pairs {
        *l = (*l - max_l).exp();
        sum += *l;
    }
    for (_, p) in &mut pairs {
        *p /= sum;
    }
    if top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = pairs.len();
        for (idx, (_, p)) in pairs.iter().enumerate() {
            cum += *p;
            if cum >= top_p {
                keep = idx + 1;
                break;
            }
        }
        pairs.truncate(keep.max(1));
        let norm: f32 = pairs.iter().map(|(_, p)| *p).sum();
        for (_, p) in &mut pairs {
            *p /= norm;
        }
    }

    // SplitMix64 uniform [0, 1)
    *rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *rng;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let u = ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));

    let mut acc = 0.0f64;
    for &(id, p) in &pairs {
        acc += p as f64;
        if u <= acc {
            return Ok(id);
        }
    }
    Ok(pairs.last().map_or(0, |&(id, _)| id))
}
