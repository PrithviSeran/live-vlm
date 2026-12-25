//! Streaming text-to-speech (`Voice` trait + dedicated background worker with epoch barge-in).
//!
//! Mirrors `hear.rs`: the speech model lives on its own thread so Qwen4 never blocks waiting for
//! audio synthesis, and user barge-in cancels in-flight audio via a shared `AtomicU64` epoch before
//! the next 80 ms frame even starts.

use crate::hear::to_bytes;
use crate::stream::Out;
use crate::tts::caramel::{Caramel2, CaramelConfig};
use crate::tts::{Qwen3Tts, Sampling};
use crate::weights::place;
use crate::wire::send;
use anyhow::{Context, Result};
use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

/// Samples per second, one channel — matches `hear::RATE` (24 kHz).
pub const RATE: usize = 24_000;
/// Samples per 12.5 Hz codec frame (80 ms) — matches `hear::CHUNK`.
pub const CHUNK: usize = 1_920;

/// Backend-agnostic streaming TTS seam (implemented by `Qwen3Tts` on Candle; ready for `MlxVoice`).
pub trait Voice: Send {
    /// Starts a new assistant utterance.
    fn begin(&mut self, speaker: &str, instruct: Option<&str>) -> Result<()>;

    /// Feeds newly streamed text from Qwen4 and invokes `on_chunk` as soon as each 80 ms PCM frame is ready.
    fn push_text(
        &mut self,
        text: &str,
        cancelled: &dyn Fn() -> bool,
        on_chunk: &mut dyn FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()>;

    /// Flushes remaining buffered text and streams audio frames via `on_chunk` until codec EOS.
    fn finish(
        &mut self,
        cancelled: &dyn Fn() -> bool,
        on_chunk: &mut dyn FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()>;

    /// Immediately aborts synthesis and resets streaming state on barge-in.
    fn reset(&mut self) -> Result<()>;
}

/// Configuration for the engine's `Voice` worker thread.
#[derive(Debug, Clone)]
pub struct VoiceConfig {
    pub speaker: String,
    pub language: String,
    pub instruct: Option<String>,
    pub min_words: usize,
    pub greedy: bool,
    pub steps: Option<usize>,
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            speaker: String::new(),
            language: "english".to_string(),
            instruct: None,
            min_words: 3,
            greedy: false,
            steps: None,
        }
    }
}

/// Commands delivered from the engine loop (or `listen()` on barge-in) to the `Voice` thread.
pub enum VoiceCmd {
    /// Bind a newly connected client, its shared epoch counter, and estimated playback end time (ms since `start`).
    Client {
        back: Arc<Mutex<TcpStream>>,
        epoch: Arc<AtomicU64>,
        speaking_until_ms: Arc<AtomicU64>,
        start: Instant,
    },
    /// Streamed spoken text piece (`Out::Say`) tagged with the active utterance epoch.
    Text { epoch: u64, text: String },
    /// Assistant finished its spoken turn (`Out::End`).
    Flush { epoch: u64 },
    /// User interrupted; drop any work for epochs `< new_epoch`.
    Cancel { new_epoch: u64 },
}

/// Handle returned by [`spawn_voice`] for the engine binary.
#[derive(Clone)]
pub struct VoiceHandle {
    pub tx: mpsc::Sender<VoiceCmd>,
}

/// Loads a TTS model (`Caramel-2` or `Qwen3-TTS-12Hz`, auto-detected from `folder`) on a dedicated
/// worker thread and returns a handle for sending commands.
pub fn spawn_voice(
    folder: &Path,
    device: &str,
    dtype: &str,
    mut cfg: VoiceConfig,
) -> Result<VoiceHandle> {
    let (tx, rx) = mpsc::channel::<VoiceCmd>();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();
    let folder = folder.to_path_buf();
    let device = device.to_string();
    let dtype = dtype.to_string();

    std::thread::spawn(move || {
        let load_start = Instant::now();
        let is_caramel = CaramelConfig::is_caramel_dir(&folder);
        if cfg.speaker.is_empty() {
            cfg.speaker = if is_caramel { "caramel-2-female" } else { "aiden" }.to_string();
        }
        let voice = (|| -> Result<(&'static str, Box<dyn Voice>)> {
            let (dev, dt) = place(&device, &dtype)?;
            if is_caramel {
                let mut tts = Caramel2::load(&folder, &dev, dt)?.with_min_words(cfg.min_words);
                if let Some(steps) = cfg.steps {
                    tts = tts.with_steps(steps)?;
                }
                let _ = tts.warmup(&cfg.speaker, cfg.instruct.as_deref());
                Ok(("Caramel-2", Box::new(tts)))
            } else {
                let mut tts = Qwen3Tts::load(&folder, &dev, dt)?
                    .with_language(cfg.language.clone())
                    .with_min_words(cfg.min_words);
                if cfg.greedy {
                    tts = tts.with_sampling(Sampling::greedy());
                }
                // Warm up GPU kernels + static speaker prefix cache at startup (avoids 1s+ first-turn JIT spike).
                let _ = tts.warmup(&cfg.speaker, cfg.instruct.as_deref());
                Ok(("Qwen3-TTS-12Hz", Box::new(tts)))
            }
        })();
        let mut voice = match voice {
            Ok((kind, v)) => {
                println!(
                    "voice ({kind}) from {} loaded in {:.1} s ({dtype} on {device}, speaker={})",
                    folder.display(),
                    load_start.elapsed().as_secs_f64(),
                    cfg.speaker
                );
                let _ = ready_tx.send(Ok(()));
                v
            }
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };

        run_worker(voice.as_mut(), &cfg, rx);
    });

    ready_rx.recv().context("the voice thread stopped while loading")??;
    Ok(VoiceHandle { tx })
}

/// Runs the `Voice` worker loop (factored out so unit tests can drive it with a mock `Voice`).
pub fn run_worker(voice: &mut dyn Voice, cfg: &VoiceConfig, rx: mpsc::Receiver<VoiceCmd>) {
    let mut client: Option<(Arc<Mutex<TcpStream>>, Arc<AtomicU64>, Arc<AtomicU64>, Instant)> = None;
    let mut current_epoch: Option<u64> = None;
    let mut utt_start: Option<Instant> = None;
    let mut first_sent = false;
    let mut synth_s = 0.0f64;
    let mut samples_sent = 0usize;
    let mut cur_turn_text = String::new();
    let mut last_spoken_text = String::new();
    let mut skip_turn = false;

    let emit_chunk = |pcm: Vec<f32>,
                          epoch: u64,
                          back: &Arc<Mutex<TcpStream>>,
                          shared_epoch: &Arc<AtomicU64>,
                          speaking_until_ms: &Arc<AtomicU64>,
                          session_start: Instant,
                          utt_start: &Option<Instant>,
                          first_sent: &mut bool,
                          samples_sent: &mut usize|
     -> Result<()> {
        if shared_epoch.load(Ordering::Acquire) != epoch {
            return Ok(());
        }
        if !*first_sent {
            *first_sent = true;
            if let Some(t0) = utt_start {
                println!(" [tts ttfa {:.0} ms]", t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
        let now_ms = session_start.elapsed().as_millis() as u64;
        let dur_ms = ((pcm.len() as u64) * 1000) / (RATE as u64);
        let prev = speaking_until_ms.load(Ordering::Acquire);
        speaking_until_ms.store(prev.max(now_ms) + dur_ms, Ordering::Release);
        *samples_sent += pcm.len();
        let bytes = to_bytes(&pcm);
        send(&mut *back.lock().unwrap(), &Out::Sound { epoch }, &bytes)
    };

    for cmd in rx {
        match cmd {
            VoiceCmd::Client { back, epoch, speaking_until_ms, start } => {
                let _ = voice.reset();
                speaking_until_ms.store(0, Ordering::Release);
                client = Some((back, epoch, speaking_until_ms, start));
                current_epoch = None;
                utt_start = None;
                first_sent = false;
                synth_s = 0.0;
                samples_sent = 0;
                cur_turn_text.clear();
                last_spoken_text.clear();
                skip_turn = false;
            }
            VoiceCmd::Cancel { new_epoch } => {
                if let Some((_, _, speaking_until_ms, _)) = &client {
                    speaking_until_ms.store(0, Ordering::Release);
                }
                if current_epoch.is_some_and(|e| e < new_epoch) {
                    let _ = voice.reset();
                    current_epoch = None;
                    utt_start = None;
                    first_sent = false;
                    cur_turn_text.clear();
                    skip_turn = false;
                }
            }
            VoiceCmd::Text { epoch, text } => {
                let Some((back, shared_epoch, speaking_until_ms, session_start)) = &client else { continue };
                if shared_epoch.load(Ordering::Acquire) != epoch {
                    continue;
                }
                if current_epoch != Some(epoch) {
                    cur_turn_text.clear();
                    skip_turn = false;
                    if let Err(e) = voice.begin(&cfg.speaker, cfg.instruct.as_deref()) {
                        println!("voice begin failed: {e:#}");
                        continue;
                    }
                    current_epoch = Some(epoch);
                    utt_start = Some(Instant::now());
                    first_sent = false;
                    synth_s = 0.0;
                    samples_sent = 0;
                }
                cur_turn_text.push_str(&text);
                // Suppress verbatim-duplicate consecutive turns (e.g. if Qwen4 loops the same sentence)
                // before synthesizing the first chunk of a repeat turn.
                if !first_sent && !last_spoken_text.is_empty() {
                    let cur_t = cur_turn_text.trim();
                    if cur_t.len() >= 16 && last_spoken_text.starts_with(cur_t) {
                        skip_turn = true;
                        continue;
                    } else if skip_turn && !last_spoken_text.starts_with(cur_t) {
                        skip_turn = false;
                        // Replay buffered prefix that turned out to diverge from the previous turn.
                        let prefix = cur_turn_text.clone();
                        let before = Instant::now();
                        let cancelled = || shared_epoch.load(Ordering::Acquire) != epoch;
                        let mut send_cb = |pcm: Vec<f32>| {
                            emit_chunk(
                                pcm,
                                epoch,
                                back,
                                shared_epoch,
                                speaking_until_ms,
                                *session_start,
                                &utt_start,
                                &mut first_sent,
                                &mut samples_sent,
                            )
                        };
                        if let Err(e) = voice.push_text(&prefix, &cancelled, &mut send_cb) {
                            println!("voice push_text failed: {e:#}");
                            let _ = voice.reset();
                            current_epoch = None;
                        }
                        synth_s += before.elapsed().as_secs_f64();
                        continue;
                    }
                }
                if skip_turn {
                    continue;
                }
                let before = Instant::now();
                let cancelled = || shared_epoch.load(Ordering::Acquire) != epoch;
                let mut send_cb = |pcm: Vec<f32>| {
                    emit_chunk(
                        pcm,
                        epoch,
                        back,
                        shared_epoch,
                        speaking_until_ms,
                        *session_start,
                        &utt_start,
                        &mut first_sent,
                        &mut samples_sent,
                    )
                };
                if let Err(e) = voice.push_text(&text, &cancelled, &mut send_cb) {
                    println!("voice push_text failed: {e:#}");
                    let _ = voice.reset();
                    current_epoch = None;
                }
                synth_s += before.elapsed().as_secs_f64();
                if shared_epoch.load(Ordering::Acquire) != epoch {
                    let _ = voice.reset();
                    current_epoch = None;
                }
            }
            VoiceCmd::Flush { epoch } => {
                let Some((back, shared_epoch, speaking_until_ms, session_start)) = &client else { continue };
                if current_epoch != Some(epoch) || shared_epoch.load(Ordering::Acquire) != epoch {
                    continue;
                }
                if skip_turn {
                    let _ = voice.reset();
                    current_epoch = None;
                    utt_start = None;
                    first_sent = false;
                    cur_turn_text.clear();
                    skip_turn = false;
                    continue;
                }
                let before = Instant::now();
                let cancelled = || shared_epoch.load(Ordering::Acquire) != epoch;
                let mut send_cb = |pcm: Vec<f32>| {
                    emit_chunk(
                        pcm,
                        epoch,
                        back,
                        shared_epoch,
                        speaking_until_ms,
                        *session_start,
                        &utt_start,
                        &mut first_sent,
                        &mut samples_sent,
                    )
                };
                if let Err(e) = voice.finish(&cancelled, &mut send_cb) {
                    println!("voice finish failed: {e:#}");
                }
                synth_s += before.elapsed().as_secs_f64();
                if samples_sent > 0 {
                    let audio_s = samples_sent as f64 / RATE as f64;
                    println!(" [tts {:.2}s audio, rtf {:.2}]", audio_s, synth_s / audio_s.max(1e-6));
                    let trimmed = cur_turn_text.trim();
                    if !trimmed.is_empty() {
                        last_spoken_text = trimmed.to_string();
                    }
                }
                current_epoch = None;
                utt_start = None;
                first_sent = false;
                cur_turn_text.clear();
                skip_turn = false;
            }
        }
    }
}

/// Encodes mono f32 samples (`[-1, 1]`) as a 24 kHz 16-bit LE PCM WAV file (symmetric with `hear::wav`).
pub fn write_wav(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let pcm = to_bytes(samples);
    let data_len = pcm.len() as u32;
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(&pcm);
    out
}
