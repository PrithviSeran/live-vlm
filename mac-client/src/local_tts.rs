//! Local Apple Silicon MLX streaming voice worker + single-utterance turn state machine.
//!
//! Defaults to Kyutai Pocket TTS (`pocket_mlx.py`, ~12x real time, ~150 ms TTFA on M2 Pro, default voice
//! `fantine`), and also auto-detects legacy Caramel-2 weight directories (`caramel_mlx.py`) if passed.
//! Running TTS locally on the Mac leaves the remote H200 GPU 100% dedicated to Qwen4 + Kyutai STT with
//! zero audio contention, zero SSH audio latency, and instant 5 ms local barge-in.

use crate::play::PlaybackQueue;
use anyhow::{Context, Result, bail};
use engine::hear::RATE;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceBackend {
    PocketTts,
    Caramel2,
}

impl VoiceBackend {
    pub fn detect(spec: &str) -> Self {
        let p = Path::new(spec);
        if p.join("voices.safetensors").is_file() {
            Self::Caramel2
        } else {
            Self::PocketTts
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::PocketTts => "Kyutai Pocket TTS MLX",
            Self::Caramel2 => "Caramel-2 MLX",
        }
    }
}

/// Overlap grace window after a proactive mid-sentence interjection so trailing user syllables don't
/// immediately cancel the model's interjection before it finishes speaking.
const INTERJECT_GRACE: Duration = Duration::from_millis(1800);

struct State {
    stdin: ChildStdin,
    /// Raw text accumulated for the currently streaming assistant turn.
    turn_buf: String,
    /// Full sanitized text of the current turn (for verbatim-duplicate suppression).
    full_turn: String,
    /// Last completed assistant spoken turn (prevents looping identical sentences).
    last_spoken: String,
    /// Timestamp when `last_spoken` completed (duplicate suppression only applies within 6 s without cancel).
    last_spoken_at: Option<Instant>,
    /// Whether this turn has already started speaking (at least one sentence dispatched).
    started_speaking: bool,
    /// Whether this turn is suppressed as a verbatim duplicate of `last_spoken`.
    suppress_dup: bool,
    /// Whether we are currently inside an open assistant spoken turn.
    in_turn: bool,
    /// Active overlap grace deadline for a proactive mid-sentence interjection.
    interject_until: Option<Instant>,
}

/// Manages the local MLX Caramel-2 subprocess and enforces a clean single-utterance state machine:
/// - At most one assistant turn speaks at a time (a newer turn replaces any stale unplayed narration).
/// - Verbatim-duplicate consecutive turns are suppressed.
/// - Any user interruption (`cancel`) immediately stops CoreAudio playback (5 ms fade) and cancels MLX.
pub struct LocalVoice {
    backend: VoiceBackend,
    epoch: Arc<AtomicU64>,
    state: Mutex<State>,
    playback: Arc<PlaybackQueue>,
    child: Mutex<Option<Child>>,
}

impl LocalVoice {
    pub fn start(
        model_spec: &str,
        speaker: &str,
        steps: usize,
        playback: Arc<PlaybackQueue>,
    ) -> Result<Self> {
        let backend = VoiceBackend::detect(model_spec);
        let script_name = match backend {
            VoiceBackend::PocketTts => "pocket_mlx.py",
            VoiceBackend::Caramel2 => "caramel_mlx.py",
        };
        let script = find_script(script_name)?;
        let python = find_python(backend);
        let mut cmd = Command::new(&python);
        cmd.arg(&script).arg(model_spec).arg(speaker);
        if backend == VoiceBackend::Caramel2 {
            cmd.arg(steps.to_string());
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| {
                format!(
                    "spawning local {} worker ({} with {})",
                    backend.name(),
                    script.display(),
                    python.display()
                )
            })?;

        let stdin = child.stdin.take().context("missing worker stdin")?;
        let stdout = child.stdout.take().context("missing worker stdout")?;
        let stderr = child.stderr.take().context("missing worker stderr")?;

        // Wait for `READY` line on stderr (typically ~1.5 s including MLX graph warmup).
        let mut err_reader = BufReader::new(stderr);
        let mut line = String::new();
        loop {
            line.clear();
            let n = err_reader.read_line(&mut line)?;
            if n == 0 {
                bail!("local {} worker exited before READY", backend.name());
            }
            if line.trim() == "READY" {
                break;
            }
            eprint!("[local-tts] {line}");
        }
        // Keep draining worker stderr so it never blocks on pipe buffers.
        std::thread::spawn(move || {
            let mut l = String::new();
            while err_reader.read_line(&mut l).unwrap_or(0) > 0 {
                eprint!("[local-tts] {l}");
                l.clear();
            }
        });

        let epoch = Arc::new(AtomicU64::new(1));
        let ep_rx = epoch.clone();
        let pb_rx = playback.clone();
        std::thread::spawn(move || {
            let mut r = BufReader::new(stdout);
            let mut hdr = [0u8; 12];
            while r.read_exact(&mut hdr).is_ok() {
                let chunk_epoch = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
                let n_samples = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
                if n_samples == 0 {
                    continue;
                }
                let mut raw = vec![0u8; n_samples * 4];
                if r.read_exact(&mut raw).is_err() {
                    break;
                }
                if chunk_epoch < ep_rx.load(Ordering::Acquire) {
                    continue;
                }
                let pcm: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                pb_rx.push(chunk_epoch, &pcm);
            }
        });

        Ok(Self {
            backend,
            epoch,
            state: Mutex::new(State {
                stdin,
                turn_buf: String::new(),
                full_turn: String::new(),
                last_spoken: String::new(),
                last_spoken_at: None,
                started_speaking: false,
                suppress_dup: false,
                in_turn: false,
                interject_until: None,
            }),
            playback,
            child: Mutex::new(Some(child)),
        })
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    /// Feeds streamed `Out::Say` text from Qwen4.
    pub fn on_say(&self, text: &str) {
        let mut st = self.state.lock().unwrap();
        if !st.in_turn {
            st.in_turn = true;
            st.turn_buf.clear();
            st.full_turn.clear();
            st.started_speaking = false;
            st.suppress_dup = false;
        }
        st.turn_buf.push_str(text);
        st.full_turn.push_str(text);

        // Suppress verbatim-duplicate consecutive turns only when back-to-back (< 6 s) with no user cancel in between.
        let recent_dup = st.last_spoken_at.is_some_and(|t| t.elapsed() < Duration::from_secs(6));
        if !st.started_speaking && !st.last_spoken.is_empty() {
            let cur = st.full_turn.trim();
            if recent_dup && cur.len() >= 16 && st.last_spoken.starts_with(cur) {
                st.suppress_dup = true;
                return;
            } else if st.suppress_dup && (!recent_dup || !st.last_spoken.starts_with(cur)) {
                st.suppress_dup = false;
            }
        }
        if st.suppress_dup {
            return;
        }

        while let Some(sentence) = take_ready_sentence(&mut st.turn_buf, false) {
            self.dispatch_sentence(&mut st, &sentence);
        }
    }

    /// Flushes any trailing clause when `Out::End` closes an assistant turn.
    pub fn on_end(&self) {
        let mut st = self.state.lock().unwrap();
        if !st.in_turn {
            return;
        }
        if !st.suppress_dup {
            if let Some(rest) = take_ready_sentence(&mut st.turn_buf, true) {
                self.dispatch_sentence(&mut st, &rest);
            }
            let full = st.full_turn.trim().to_string();
            if !full.is_empty() && st.started_speaking {
                st.last_spoken = full;
                st.last_spoken_at = Some(Instant::now());
            }
        }
        st.turn_buf.clear();
        st.full_turn.clear();
        // If playback was cancelled by user speech/barge-in, the user may not have heard the prior turn — never
        // suppress a future reply as a verbatim duplicate of a cancelled utterance.
        st.last_spoken.clear();
        st.last_spoken_at = None;
        st.in_turn = false;
        st.started_speaking = false;
        st.suppress_dup = false;
    }

    /// Marks the current assistant turn as a proactive mid-sentence interjection, enabling a brief
    /// overlap grace window so trailing user words don't immediately clip the interjection.
    pub fn on_interject(&self) {
        self.state.lock().unwrap().interject_until = Some(Instant::now() + INTERJECT_GRACE);
    }

    /// Clears any active interjection overlap grace once the user finishes speaking (`Out::Pause`).
    pub fn on_pause(&self) {
        self.state.lock().unwrap().interject_until = None;
    }

    /// Immediately cancels any in-flight synthesis and flushes CoreAudio playback (5 ms fade-out).
    pub fn cancel(&self, reason: &str) {
        let mut st = self.state.lock().unwrap();
        if reason != "typed" && st.interject_until.is_some_and(|until| Instant::now() < until) {
            return;
        }
        st.interject_until = None;
        let rem = self.playback.queued_samples();
        let new_ep = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        self.playback.stop(new_ep);
        if rem > 0 {
            eprintln!("[local-tts: cancelled ({reason}), cut {:.2}s remaining]", rem as f64 / RATE as f64);
        }
        st.turn_buf.clear();
        st.full_turn.clear();
        // If playback was cancelled by user speech/barge-in, the user may not have heard the prior turn — never
        // suppress a future reply as a verbatim duplicate of a cancelled utterance.
        st.last_spoken.clear();
        st.last_spoken_at = None;
        st.in_turn = false;
        st.started_speaking = false;
        st.suppress_dup = false;
        let _ = send_json(&mut st.stdin, &format!(r#"{{"cmd":"cancel","epoch":{new_ep}}}"#));
    }

    fn dispatch_sentence(&self, st: &mut State, sentence: &str) {
        let trimmed = sentence.trim();
        if trimmed.is_empty() || !trimmed.chars().any(|c| c.is_alphanumeric()) {
            return;
        }
        // Let a normal finishing sentence complete cleanly; only replace unplayed backlog if > 4 s of
        // audio has piled up from rapid back-to-back turns so playback never falls far behind.
        let ep = if !st.started_speaking {
            st.started_speaking = true;
            if self.playback.queued_samples() > RATE * 4 {
                let new_ep = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
                self.playback.stop(new_ep);
                new_ep
            } else {
                self.epoch.load(Ordering::Acquire)
            }
        } else {
            self.epoch.load(Ordering::Acquire)
        };
        let escaped = json_quote(trimmed);
        let _ = send_json(&mut st.stdin, &format!(r#"{{"cmd":"say","epoch":{ep},"text":{escaped}}}"#));
    }
}

impl Drop for LocalVoice {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.lock().unwrap().take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn send_json(stdin: &mut ChildStdin, line: &str) -> Result<()> {
    stdin.write_all(line.as_bytes())?;
    stdin.write_all(b"\n")?;
    stdin.flush()?;
    Ok(())
}

fn find_script(name: &str) -> Result<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(name);
    if manifest_dir.exists() {
        return Ok(manifest_dir);
    }
    let cwd = std::env::current_dir()?.join("mac-client").join(name);
    if cwd.exists() {
        return Ok(cwd);
    }
    bail!("could not locate {name}")
}

fn find_python(backend: VoiceBackend) -> PathBuf {
    if backend == VoiceBackend::PocketTts {
        let manifest_venv = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".venv/bin/python");
        if manifest_venv.exists() {
            return manifest_venv;
        }
        if let Ok(cwd) = std::env::current_dir() {
            let cwd_venv = cwd.join("mac-client/.venv/bin/python");
            if cwd_venv.exists() {
                return cwd_venv;
            }
        }
    }
    PathBuf::from("python3")
}

fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Splits on sentence punctuation (`.!?`) once at least 10 words precede the punctuation (so short
/// two-sentence replies like `"Yep, I hear you. What's up?"` stay in one utterance for steady pitch and
/// natural prosody instead of splitting off tiny 2-word fragments), or on newlines, or flushes everything
/// when `force_all` is true.
fn take_ready_sentence(buf: &mut String, force_all: bool) -> Option<String> {
    if buf.trim().is_empty() {
        if force_all {
            buf.clear();
        }
        return None;
    }
    if force_all {
        return Some(std::mem::take(buf));
    }
    let split_at = buf.char_indices().find_map(|(idx, ch)| {
        let end = idx + ch.len_utf8();
        let is_nl = ch == '\n';
        let is_sent = matches!(ch, '.' | '!' | '?') && buf[..end].split_whitespace().count() >= 10;
        (is_nl || is_sent).then_some(end)
    })?;
    Some(buf.drain(..split_at).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentence_splitter_coalesces_short_interjections() {
        let mut b = "Yep, I hear you. What's up?".to_string();
        assert_eq!(take_ready_sentence(&mut b, false), None);
        assert_eq!(take_ready_sentence(&mut b, true), Some("Yep, I hear you. What's up?".to_string()));

        let mut long = "Cool Math Games is loaded in Safari and ready for you right now. What would you like to play?".to_string();
        assert_eq!(
            take_ready_sentence(&mut long, false),
            Some("Cool Math Games is loaded in Safari and ready for you right now.".to_string())
        );
        assert_eq!(take_ready_sentence(&mut long, true), Some(" What would you like to play?".to_string()));
    }

    #[test]
    fn voice_backend_detects_pocket_tts_by_default() {
        assert_eq!(VoiceBackend::detect("pocket"), VoiceBackend::PocketTts);
        assert_eq!(VoiceBackend::detect("mlx-community/pocket-tts"), VoiceBackend::PocketTts);
    }
}
