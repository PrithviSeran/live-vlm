//! Speech, turned into words while it is being spoken.
//!
//! Sound comes in as it is captured, 80 ms at a time, and goes through Kyutai's streaming speech-to-text model, which
//! runs here, next to Qwen. Each word comes out about half a second after it was said, and goes to the scheduler at
//! once as `Event::Word`: the model reads words as they are spoken, among the squares, in one stream. The same model
//! says when the speaker has fallen silent, which is `Event::Pause`, and that is when Qwen is asked what it makes of it.
//!
//! The speech model notices the silence straight away, but its words run half a second behind the sound, so the last
//! words of a sentence are still on their way when the silence is noticed. Waiting for them would cost that half
//! second every time. Instead the model is given half a second of silence at once, as fast as it can take it, which
//! brings the last words out now. This is its makers' own way of ending a turn quickly.
//!
//! The model and the code that runs it are Kyutai's (`moshi`, and the weights `kyutai/stt-1b-en_fr-candle`, CC-BY 4.0).
//! It is built on an older Candle than the rest of the engine, so nothing of Candle crosses this file's edge: plain
//! numbers go in, and words come out.

use crate::stream::Event;
use anyhow::{Context, Result, bail, ensure};
use candle_old::{Device, Tensor};
use moshi::asr::{AsrMsg, State};
use serde::Deserialize;
use std::path::Path;

/// Samples a second, one channel, as the speech model takes them.
pub const RATE: usize = 24_000;
/// The speech model takes 80 ms at a time.
pub const CHUNK: usize = 1920;
/// Default consecutive 80 ms frames with `talking && finished` before emitting `Event::Pause` (3 frames = 240 ms).
pub const DEFAULT_PAUSE_FRAMES: usize = 3;
/// Of the model's guesses that nobody will speak for a while, the one its makers use for "they have finished".
const FINISHED: usize = 2;
/// Its memory runs out after about twenty minutes of sound. After ten, it starts afresh at the next pause.
const FRESH_AFTER: usize = 7500;
/// Reset after 20 s (250 × 80 ms) of continuous VAD-confirmed silence so the 60 s sliding context (`context = 750`)
/// never saturates on long quiet stretches.
const RESET_AFTER_QUIET: usize = 250;
/// Hard backstop: reset after 2 minutes of silence even if VAD stayed uncertain.
const RESET_AFTER_IDLE_STEPS: usize = 1500;

#[derive(Deserialize)]
struct Config {
    mimi_name: String,
    tokenizer_name: String,
    card: usize,
    text_card: usize,
    dim: usize,
    n_q: usize,
    context: usize,
    max_period: f64,
    num_heads: usize,
    num_layers: usize,
    causal: bool,
    extra_heads_num_heads: usize,
    extra_heads_dim: usize,
    stt_config: Delay,
}

#[derive(Deserialize)]
struct Delay {
    audio_delay_seconds: f64,
}

pub struct Ears {
    state: State,
    pieces: Vec<String>,
    device: Device,
    /// Sound that does not fill 80 ms yet.
    rest: Vec<f32>,
    /// Whether anything has been said since the last pause.
    talking: bool,
    steps: usize,
    /// Consecutive 80 ms steps with no active speech and VAD reporting silence.
    quiet_steps: usize,
    /// Consecutive 80 ms steps with `talking && finished` (debounces brief mid-sentence pauses
    /// before emitting `Event::Pause`).
    pause_steps: usize,
    /// Threshold of consecutive `talking && finished` 80 ms frames before emitting `Event::Pause`
    /// (default: [`DEFAULT_PAUSE_FRAMES`] = 3 frames = 240 ms).
    pause_frames: usize,
    /// Consecutive 80 ms steps with zero-delay VAD reporting active speech (`prs[FINISHED] < 0.30`)
    /// and audible mic energy, used to trigger ~160 ms barge-in ahead of `Event::Word`.
    speech_onset_steps: usize,
    /// Armed to fire one instant speech-onset barge-in per user utterance; re-arms on pause/silence.
    speech_barge_armed: bool,
    /// How far behind the sound the words are, in seconds: the model's own look ahead.
    pub delay: f64,
    /// The same in pieces of sound, with one more for the word's end to show.
    behind: usize,
}

impl Ears {
    /// Loads the speech model from a folder holding the files of `kyutai/stt-1b-en_fr-candle`.
    pub fn load(folder: &Path, device: &str) -> Result<Self> {
        let device = match device {
            "cpu" => Device::Cpu,
            "metal" => Device::new_metal(0)?,
            "cuda" => Device::new_cuda_with_stream(0)?,
            other => bail!("unknown device {other}"),
        };
        let file = folder.join("config.json");
        let c: Config = serde_json::from_str(&std::fs::read_to_string(&file).with_context(|| format!("reading {}", file.display()))?)?;
        let transformer = moshi::transformer::Config {
            d_model: c.dim,
            num_heads: c.num_heads,
            num_layers: c.num_layers,
            dim_feedforward: c.dim * 4,
            causal: c.causal,
            norm_first: true,
            bias_ff: false,
            bias_attn: false,
            layer_scale: None,
            context: c.context,
            max_period: c.max_period as usize,
            use_conv_block: false,
            use_conv_bias: true,
            cross_attention: None,
            gating: Some(candle_nn::Activation::Silu),
            norm: moshi::NormType::RmsNorm,
            positional_embedding: moshi::transformer::PositionalEmbedding::Rope,
            conv_layout: false,
            conv_kernel_size: 3,
            kv_repeat: 1,
            max_seq_len: 4096 * 4,
            shared_cross_attn: false,
        };
        let config = moshi::lm::Config {
            transformer,
            depformer: None,
            audio_vocab_size: c.card + 1,
            text_in_vocab_size: c.text_card + 1,
            text_out_vocab_size: c.text_card,
            audio_codebooks: c.n_q,
            conditioners: Default::default(),
            extra_heads: Some(moshi::lm::ExtraHeadsConfig { num_heads: c.extra_heads_num_heads, dim: c.extra_heads_dim }),
        };
        let weights = folder.join("model.safetensors");
        ensure!(weights.exists(), "{} is missing", weights.display());
        // Safe as long as nobody changes the file while it is open.
        let vb = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[&weights], device.bf16_default_to_f32(), &device)? };
        let lm = moshi::lm::LmModel::new(&config, moshi::nn::MaybeQuantizedVarBuilder::Real(vb))?;
        let sound = folder.join(&c.mimi_name);
        let sound = moshi::mimi::load(sound.to_str().context("a path that is not text")?, Some(c.n_q), &device)?;
        let delay = c.stt_config.audio_delay_seconds;
        let state = State::new(1, (delay * 12.5) as usize, 0.0, sound, lm)?;
        let pieces = pieces(&std::fs::read(folder.join(&c.tokenizer_name))?)?;
        ensure!(pieces.len() == c.text_card, "{} word pieces, and the model writes {}", pieces.len(), c.text_card);
        let mut ears = Self {
            state,
            pieces,
            device,
            rest: vec![],
            talking: false,
            steps: 0,
            quiet_steps: 0,
            pause_steps: 0,
            pause_frames: DEFAULT_PAUSE_FRAMES,
            speech_onset_steps: 0,
            speech_barge_armed: true,
            delay,
            behind: (delay * 12.5) as usize + 1,
        };
        // The first piece of sound is slow on a graphics card, which gets itself ready on it. Better now than later.
        ears.step(&[0.0; CHUNK])?;
        ears.fresh()?;
        Ok(ears)
    }

    /// Sets how many consecutive 80 ms VAD-finished frames trigger `Event::Pause` (clamped to `>= 1`).
    pub fn set_pause_frames(&mut self, frames: usize) {
        self.pause_frames = frames.max(1);
    }

    /// Returns the configured consecutive 80 ms VAD-finished frame threshold for `Event::Pause`.
    pub fn pause_frames(&self) -> usize {
        self.pause_frames
    }

    /// Forgets everything heard so far. For a new conversation.
    pub fn fresh(&mut self) -> Result<()> {
        self.state.reset()?;
        self.rest.clear();
        (self.talking, self.steps, self.quiet_steps, self.pause_steps, self.speech_onset_steps, self.speech_barge_armed) =
            (false, 0, 0, 0, 0, true);
        Ok(())
    }

    /// Takes in sound as it was captured, from -1 to 1, at `RATE`. Returns the words that have now been made out, and
    /// a pause once the speaker has finished.
    pub fn hear(&mut self, sound: &[f32]) -> Result<Vec<Event>> {
        self.hear_with_vad(sound).map(|(events, _)| events)
    }

    /// Like [`hear`], and also returns `Some(rms)` on the rising edge of sustained human speech onset
    /// (~240 ms, ahead of the ~500 ms `audio_delay_seconds` word latency) so live TTS playback can cut
    /// promptly on barge-in without false-triggering on brief speaker echo transients or clicks.
    pub fn hear_with_vad(&mut self, sound: &[f32]) -> Result<(Vec<Event>, Option<f32>)> {
        self.rest.extend(sound);
        let (mut out, mut at, mut speech_onset_rms) = (vec![], 0, None);
        while at + CHUNK <= self.rest.len() {
            let slice = &self.rest[at..at + CHUNK];
            let chunk_peak = slice.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
            let chunk_rms = (slice.iter().map(|&s| s * s).sum::<f32>() / slice.len() as f32).sqrt();
            let chunk = Tensor::from_slice(slice, (1, 1, CHUNK), &self.device)?;
            at += CHUNK;
            let (words, finished_prob) = self.step_tensor(chunk, 1)?;
            let finished = finished_prob > 0.5;
            if finished_prob < 0.15 && chunk_rms > 0.060 {
                self.speech_onset_steps += 1;
                if self.speech_onset_steps >= 3 && self.speech_barge_armed {
                    speech_onset_rms = Some(chunk_rms);
                    self.speech_barge_armed = false;
                }
            } else {
                self.speech_onset_steps = 0;
            }
            self.talking |= !words.is_empty();
            out.extend(words.into_iter().map(Event::Word));
            if finished && self.talking {
                self.pause_steps += 1;
                if self.pause_steps >= self.pause_frames {
                    // `pause_steps` chunks of real silence have already flowed through Kyutai's
                    // `audio_delay_seconds` lookahead; batch the remaining silence flush into a
                    // single `step_pcm` call to avoid `flush_chunks` redundant encoder launches.
                    let flush_chunks = self.behind.saturating_sub(self.pause_steps).max(1);
                    let silence = Tensor::zeros((1, 1, flush_chunks * CHUNK), candle_old::DType::F32, &self.device)?;
                    out.extend(self.step_tensor(silence, flush_chunks)?.0.into_iter().map(Event::Word));
                    self.talking = false;
                    self.quiet_steps = 0;
                    self.pause_steps = 0;
                    self.speech_onset_steps = 0;
                    self.speech_barge_armed = true;
                    out.push(Event::Pause);
                    if self.steps > FRESH_AFTER {
                        let tail = self.rest.split_off(at);
                        self.fresh()?;
                        self.rest = tail;
                        at = 0;
                        continue;
                    }
                }
            } else if !self.talking {
                self.pause_steps = 0;
                if finished {
                    self.quiet_steps += 1;
                    if self.quiet_steps >= 4 {
                        self.speech_barge_armed = true;
                    }
                } else {
                    self.quiet_steps = 0;
                }
                // Guard the 2-minute hard backstop with VAD-finished or near-silent audio so it never fires during
                // the ~0.5 s audio_delay_seconds lookahead right after a user starts speaking.
                let safe_hard_reset = self.steps >= RESET_AFTER_IDLE_STEPS && (finished || chunk_peak < 0.01);
                if (self.quiet_steps >= RESET_AFTER_QUIET && self.steps > RESET_AFTER_QUIET) || safe_hard_reset {
                    let tail = self.rest.split_off(at);
                    self.fresh()?;
                    self.rest = tail;
                    at = 0;
                    continue;
                }
            } else {
                self.quiet_steps = 0;
                self.pause_steps = 0;
            }
        }
        self.rest.drain(..at);
        Ok((out, speech_onset_rms))
    }

    /// One piece of sound through the model: the words that came out, and the VAD "speaker finished" probability.
    fn step(&mut self, chunk: &[f32]) -> Result<(Vec<String>, f32)> {
        self.step_tensor(Tensor::from_slice(chunk, (1, 1, CHUNK), &self.device)?, 1)
    }

    fn step_tensor(&mut self, chunk: Tensor, n_chunks: usize) -> Result<(Vec<String>, f32)> {
        self.steps += n_chunks;
        let (mut words, mut finished_prob) = (vec![], 1.0f32);
        for message in self.state.step_pcm(chunk, None, &().into(), |_, _, _| ())? {
            match message {
                AsrMsg::Word { tokens, .. } => {
                    let word: String = tokens.iter().map(|&t| self.pieces[t as usize].as_str()).collect();
                    let word = word.replace('\u{2581}', " ");
                    if !word.trim().is_empty() {
                        words.push(word.trim().to_string());
                    }
                }
                AsrMsg::Step { prs, .. } => finished_prob = prs[FINISHED][0],
                AsrMsg::EndWord { .. } => {}
            }
        }
        Ok((words, finished_prob))
    }
}

/// The word pieces of a SentencePiece model, in order. The file is a list of entries, each a piece of text with a score
/// and a kind. Only the text is needed to turn the model's numbers back into words.
fn pieces(file: &[u8]) -> Result<Vec<String>> {
    fn number(b: &[u8], at: &mut usize) -> Result<u64> {
        let mut n = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = *b.get(*at).context("the word list ends in the middle of a number")?;
            *at += 1;
            n |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return Ok(n);
            }
        }
        bail!("a number in the word list is too long")
    }
    /// Calls `f` with each field's number and its bytes, if it has any.
    fn fields(b: &[u8], mut f: impl FnMut(u64, Option<&[u8]>) -> Result<()>) -> Result<()> {
        let mut at = 0;
        while at < b.len() {
            let key = number(b, &mut at)?;
            let len = match key & 7 {
                0 => {
                    number(b, &mut at)?;
                    f(key >> 3, None)?;
                    continue;
                }
                1 => 8,
                2 => number(b, &mut at)? as usize,
                5 => 4,
                other => bail!("the word list has a field of kind {other}"),
            };
            let bytes = b.get(at..at + len).context("the word list is cut short")?;
            at += len;
            f(key >> 3, if key & 7 == 2 { Some(bytes) } else { None })?;
        }
        Ok(())
    }
    let mut pieces = vec![];
    fields(file, |field, bytes| {
        if let (1, Some(entry)) = (field, bytes) {
            let mut text = String::new();
            fields(entry, |field, bytes| {
                if let (1, Some(t)) = (field, bytes) {
                    text = String::from_utf8(t.to_vec())?;
                }
                Ok(())
            })?;
            pieces.push(text);
        }
        Ok(())
    })?;
    Ok(pieces)
}

/// Sound as it travels from the client: 16-bit samples, low byte first.
pub fn from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.0).collect()
}

pub fn to_bytes(sound: &[f32]) -> Vec<u8> {
    sound.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()).collect()
}

/// Reads a sound file: WAV, one channel, 16-bit, at `RATE`. `say -o x.wav --data-format=LEI16@24000 "words"` makes one.
pub fn wav(file: &[u8]) -> Result<Vec<f32>> {
    ensure!(file.len() > 12 && &file[..4] == b"RIFF" && &file[8..12] == b"WAVE", "not a WAV file");
    let (mut at, mut format, mut sound) = (12, None, None);
    while at + 8 <= file.len() {
        let len = u32::from_le_bytes(file[at + 4..at + 8].try_into()?) as usize;
        let body = &file[at + 8..(at + 8 + len).min(file.len())];
        match &file[at..at + 4] {
            b"fmt " => format = Some(body),
            b"data" => sound = Some(body),
            _ => {}
        }
        at += 8 + len + len % 2;
    }
    let (format, sound) = (format.context("the WAV file does not say what is in it")?, sound.context("the WAV file has no sound")?);
    ensure!(format.len() >= 16, "the WAV file's description is cut short");
    let two = |at: usize| u16::from_le_bytes([format[at], format[at + 1]]);
    let rate = u32::from_le_bytes(format[4..8].try_into()?) as usize;
    ensure!((two(0), two(2), rate, two(14)) == (1, 1, RATE, 16), "the sound has to be one channel of 16-bit samples at {RATE} a second");
    Ok(from_bytes(sound))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_list_is_read() {
        // Two entries: "<unk>" with a score and a kind, and "▁hi" with a score.
        let mut file = vec![];
        for (text, extra) in [("<unk>", &[0x15, 0, 0, 0, 0, 0x18, 2][..]), ("\u{2581}hi", &[0x15, 0, 0, 0x80, 0xbf][..])] {
            let mut entry = vec![0x0a, text.len() as u8];
            entry.extend(text.as_bytes());
            entry.extend(extra);
            file.extend([0x0a, entry.len() as u8]);
            file.extend(entry);
        }
        // Something else the file holds, which is skipped.
        file.extend([0x12, 3, 1, 2, 3]);
        assert_eq!(pieces(&file).unwrap(), ["<unk>", "\u{2581}hi"]);
        assert!(pieces(&file[..file.len() - 2]).is_err());
    }

    #[test]
    fn sound_survives_the_trip() {
        let sound: Vec<f32> = (0..CHUNK).map(|i| (i as f32 / 40.0).sin() * 0.8).collect();
        let back = from_bytes(&to_bytes(&sound));
        assert!(sound.iter().zip(&back).all(|(a, b)| (a - b).abs() < 1.0 / 16000.0));
        let mut file = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0".to_vec();
        file.extend((RATE as u32).to_le_bytes());
        file.extend((RATE as u32 * 2).to_le_bytes());
        file.extend([2, 0, 16, 0]);
        file.extend(b"LIST\x03\0\0\0abc\0data");
        let bytes = to_bytes(&sound);
        file.extend((bytes.len() as u32).to_le_bytes());
        file.extend(&bytes);
        assert_eq!(wav(&file).unwrap(), back);
        file[22] = 2;
        assert!(wav(&file).is_err(), "two channels are not taken");
    }
}
