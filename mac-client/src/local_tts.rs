//! Local Apple Silicon MLX Kyutai Pocket TTS streaming voice worker + single-utterance turn state machine.
//!
//! Runs Kyutai Pocket TTS (`pocket_mlx.py`, ~13-14x real time, ~15 ms TTFA, default voice `fantine`)
//! locally on the Mac, leaving the remote H200 GPU 100% dedicated to Qwen4 + Kyutai STT with zero
//! audio contention, zero SSH audio latency, and instant 5 ms CoreAudio fade-out barge-in.

use crate::play::PlaybackQueue;
use anyhow::{Context, Result, bail};
use engine::hear::RATE;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const BACKEND_NAME: &str = "Kyutai Pocket TTS MLX";

/// Overlap grace window after a proactive mid-sentence interjection so trailing user syllables don't
/// immediately cancel the model's interjection before it finishes speaking.
const INTERJECT_GRACE: Duration = Duration::from_millis(1800);

/// Duplicate-audio suppression window for back-to-back identical completed turns with no cancel in between.
const DUP_WINDOW: Duration = Duration::from_secs(6);

/// Backpressure high-water mark for the local TTS stdout reader (~20 s buffered ahead in
/// `PlaybackQueue`). Prevents 14-17x real-time synthesis from outrunning CoreAudio and hitting
/// `PlaybackQueue::MAX_QUEUED`, while waking immediately on barge-in cancel.
const PACE_HIGH_WATER: usize = RATE * 20;

struct State {
    stdin: Box<dyn Write + Send>,
    /// Raw text accumulated for the currently streaming assistant turn.
    turn_buf: String,
    /// Full text of the current turn (for verbatim-duplicate suppression).
    full_turn: String,
    /// Last completed assistant spoken turn (prevents looping identical sentences).
    last_spoken: String,
    /// Timestamp when `last_spoken` completed (duplicate suppression only applies within 6 s without cancel).
    last_spoken_at: Option<Instant>,
    /// Whether this turn has already started speaking (at least one sentence dispatched).
    started_speaking: bool,
    /// Whether this turn is currently held/suppressed as a prefix/verbatim duplicate of `last_spoken`.
    suppress_dup: bool,
    /// Whether we are currently inside an open assistant spoken turn.
    in_turn: bool,
    /// Active overlap grace deadline for a proactive mid-sentence interjection.
    interject_until: Option<Instant>,
}

/// Manages the local Kyutai Pocket TTS MLX subprocess and enforces a clean single-utterance state machine:
/// - At most one assistant turn speaks at a time (a newer turn replaces any stale unplayed narration).
/// - Verbatim-duplicate consecutive turns within 6 s are suppressed (unless cancelled by barge-in).
/// - Any user interruption (`cancel`) immediately stops CoreAudio playback (5 ms fade) and cancels MLX.
pub struct LocalVoice {
    epoch: Arc<AtomicU64>,
    state: Mutex<State>,
    playback: Arc<PlaybackQueue>,
    pace_wake: Arc<(Mutex<()>, Condvar)>,
    child: Mutex<Option<Child>>,
    speaker: String,
    model_spec: String,
}

impl LocalVoice {
    pub fn start(
        model_spec: &str,
        speaker: &str,
        playback: Arc<PlaybackQueue>,
    ) -> Result<Self> {
        let script = find_script("pocket_mlx.py")?;
        let python = find_python();
        let mut cmd = Command::new(&python);
        cmd.arg(&script).arg(model_spec).arg(speaker);
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| {
                format!(
                    "spawning local {BACKEND_NAME} worker ({} with {})",
                    script.display(),
                    python.display()
                )
            })?;

        let stdin = child.stdin.take().context("missing worker stdin")?;
        let stdout = child.stdout.take().context("missing worker stdout")?;
        let stderr = child.stderr.take().context("missing worker stderr")?;

        // Guard child so any error or timeout before `from_sink` kills & reaps the Python worker.
        struct ChildGuard(Option<Child>);
        impl Drop for ChildGuard {
            fn drop(&mut self) {
                if let Some(mut c) = self.0.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        }
        let mut child_guard = ChildGuard(Some(child));

        // Wait up to 45 s for `READY` line on stderr (includes speaker KV caching + 2 warmup generations).
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<()>>();
        std::thread::spawn(move || {
            let mut err_reader = BufReader::new(stderr);
            let mut line = String::new();
            let mut ready = false;
            loop {
                line.clear();
                match err_reader.read_line(&mut line) {
                    Ok(0) => {
                        if !ready {
                            let _ = ready_tx.send(Err(anyhow::anyhow!(
                                "local {BACKEND_NAME} worker exited before READY"
                            )));
                        }
                        break;
                    }
                    Ok(_) => {
                        if !ready && line.trim() == "READY" {
                            ready = true;
                            let _ = ready_tx.send(Ok(()));
                        } else {
                            eprint!("[local-tts] {line}");
                        }
                    }
                    Err(e) => {
                        if !ready {
                            let _ = ready_tx.send(Err(e.into()));
                        }
                        break;
                    }
                }
            }
        });
        match ready_rx.recv_timeout(Duration::from_secs(45)) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(e),
            Err(_) => bail!("local {BACKEND_NAME} worker timed out waiting for READY (45 s)"),
        }

        let epoch = Arc::new(AtomicU64::new(1));
        let pace_wake = Arc::new((Mutex::new(()), Condvar::new()));
        let ep_rx = epoch.clone();
        let pb_rx = playback.clone();
        let wake_rx = pace_wake.clone();
        std::thread::spawn(move || {
            let mut r = BufReader::new(stdout);
            let mut hdr = [0u8; 12];
            let mut raw = Vec::<u8>::with_capacity(1920 * 4 * 12);
            let mut pcm = Vec::<f32>::with_capacity(1920 * 12);
            while r.read_exact(&mut hdr).is_ok() {
                let chunk_epoch = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
                let n_samples = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
                if n_samples == 0 {
                    continue;
                }
                raw.resize(n_samples * 4, 0);
                if r.read_exact(&mut raw).is_err() {
                    break;
                }
                if chunk_epoch < ep_rx.load(Ordering::Acquire) {
                    continue;
                }
                // Pace faster-than-real-time synthesis once >=20 s of audio is queued so
                // PlaybackQueue never overflows; wake immediately if a cancel/new epoch arrives.
                while chunk_epoch >= ep_rx.load(Ordering::Acquire)
                    && pb_rx.queued_samples() > PACE_HIGH_WATER
                {
                    let g = wake_rx.0.lock().unwrap();
                    let _ = wake_rx.1.wait_timeout(g, Duration::from_millis(25)).unwrap();
                }
                if chunk_epoch < ep_rx.load(Ordering::Acquire) {
                    continue;
                }
                pcm.clear();
                pcm.extend(raw.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)));
                pb_rx.push(chunk_epoch, &pcm);
            }
        });

        Ok(Self::from_sink(
            Box::new(stdin),
            epoch,
            playback,
            pace_wake,
            child_guard.0.take(),
            speaker.to_string(),
            model_spec.to_string(),
        ))
    }

    fn from_sink(
        stdin: Box<dyn Write + Send>,
        epoch: Arc<AtomicU64>,
        playback: Arc<PlaybackQueue>,
        pace_wake: Arc<(Mutex<()>, Condvar)>,
        child: Option<Child>,
        speaker: String,
        model_spec: String,
    ) -> Self {
        Self {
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
            pace_wake,
            child: Mutex::new(child),
            speaker,
            model_spec,
        }
    }

    pub fn backend_name(&self) -> &'static str {
        BACKEND_NAME
    }

    pub fn speaker(&self) -> &str {
        &self.speaker
    }

    pub fn model_spec(&self) -> &str {
        &self.model_spec
    }

    /// Synthesizes a short one-off voice preview line immediately (cancelling any prior playback).
    pub fn speak_preview(&self, text: &str) {
        self.cancel("typed");
        let mut st = self.state.lock().unwrap();
        self.dispatch_sentence(&mut st, text);
        st.started_speaking = false;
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

        // Hold back dispatch while the incoming turn matches the prefix of a back-to-back (< 6 s)
        // completed turn so verbatim duplicates never leak an opening sentence; if the turn diverges,
        // un-suppress and dispatch immediately.
        let recent_dup = st.last_spoken_at.is_some_and(|t| t.elapsed() < DUP_WINDOW);
        if !st.started_speaking && !st.last_spoken.is_empty() {
            let cur = st.full_turn.trim();
            if recent_dup && !cur.is_empty() && st.last_spoken.starts_with(cur) {
                st.suppress_dup = true;
                return;
            } else if st.suppress_dup {
                st.suppress_dup = false;
            }
        }
        if st.suppress_dup {
            return;
        }

        loop {
            let first_chunk = !st.started_speaking;
            let Some(sentence) = take_ready_sentence(&mut st.turn_buf, first_chunk, false) else {
                break;
            };
            self.dispatch_sentence(&mut st, &sentence);
        }
    }

    /// Flushes any buffered speech immediately (e.g., right before executing `Out::Act` / `Out::Zoom`)
    /// while keeping `in_turn = true` so subsequent text and `Out::End` still work cleanly.
    pub fn flush_pending(&self) {
        let mut st = self.state.lock().unwrap();
        if !st.in_turn || st.suppress_dup || st.turn_buf.trim().is_empty() {
            return;
        }
        loop {
            let first_chunk = !st.started_speaking;
            let Some(sentence) = take_ready_sentence(&mut st.turn_buf, first_chunk, false) else {
                break;
            };
            self.dispatch_sentence(&mut st, &sentence);
        }
        let first_chunk = !st.started_speaking;
        if let Some(rest) = take_ready_sentence(&mut st.turn_buf, first_chunk, true) {
            self.dispatch_sentence(&mut st, &rest);
        }
    }

    /// Flushes any trailing clause when `Out::End` closes an assistant turn.
    pub fn on_end(&self) {
        let mut st = self.state.lock().unwrap();
        if !st.in_turn {
            return;
        }
        let full = st.full_turn.trim().to_string();
        let is_exact_dup = st.suppress_dup && !full.is_empty() && full == st.last_spoken;
        if !is_exact_dup {
            loop {
                let first_chunk = !st.started_speaking;
                let Some(sentence) = take_ready_sentence(&mut st.turn_buf, first_chunk, false) else {
                    break;
                };
                self.dispatch_sentence(&mut st, &sentence);
            }
            let first_chunk = !st.started_speaking;
            if let Some(rest) = take_ready_sentence(&mut st.turn_buf, first_chunk, true) {
                self.dispatch_sentence(&mut st, &rest);
            }
            if !full.is_empty() && st.started_speaking {
                st.last_spoken = full;
                st.last_spoken_at = Some(Instant::now());
            }
        }
        st.turn_buf.clear();
        st.full_turn.clear();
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

    /// Clears the recent-turn duplicate-speech guard (e.g. after a user canvas interaction) so a
    /// matching reply to a new user action is never suppressed.
    pub fn clear_dup_guard(&self) {
        let mut st = self.state.lock().unwrap();
        st.last_spoken.clear();
        st.last_spoken_at = None;
    }

    /// Immediately cancels any in-flight synthesis and flushes CoreAudio playback (5 ms fade-out).
    pub fn cancel(&self, reason: &str) {
        let mut st = self.state.lock().unwrap();
        if reason != "typed" && st.interject_until.is_some_and(|until| Instant::now() < until) {
            st.last_spoken.clear();
            st.last_spoken_at = None;
            return;
        }
        st.interject_until = None;
        let rem = self.playback.queued_samples();
        let new_ep = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        self.playback.stop(new_ep);
        self.pace_wake.1.notify_all();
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
        let _ = send_json(&mut *st.stdin, &format!(r#"{{"cmd":"cancel","epoch":{new_ep}}}"#));
    }

    fn dispatch_sentence(&self, st: &mut State, sentence: &str) {
        let trimmed = sentence.trim();
        if trimmed.is_empty() || !trimmed.chars().any(|c| c.is_alphanumeric()) {
            return;
        }
        // Let a normal finishing sentence complete cleanly; only replace unplayed backlog if > 10 s of
        // audio has piled up from rapid back-to-back turns so playback never falls far behind or
        // abruptly chops short in-progress replies mid-sentence.
        let ep = if !st.started_speaking {
            st.started_speaking = true;
            if self.playback.queued_samples() > RATE * 10 {
                let new_ep = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
                self.playback.stop(new_ep);
                self.pace_wake.1.notify_all();
                new_ep
            } else {
                self.epoch.load(Ordering::Acquire)
            }
        } else {
            self.epoch.load(Ordering::Acquire)
        };
        let escaped = json_quote(trimmed);
        let _ = send_json(&mut *st.stdin, &format!(r#"{{"cmd":"say","epoch":{ep},"text":{escaped}}}"#));
    }
}

impl Drop for LocalVoice {
    fn drop(&mut self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        self.pace_wake.1.notify_all();
        if let Some(mut c) = self.child.lock().unwrap().take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn send_json(stdin: &mut dyn Write, line: &str) -> Result<()> {
    stdin.write_all(line.as_bytes())?;
    stdin.write_all(b"\n")?;
    stdin.flush()?;
    Ok(())
}

fn find_script(name: &str) -> Result<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        // Inside `LiveVLM.app/Contents/Helpers/mac-client`, look in `../Resources/<name>`.
        let bundle_res = dir.join("../Resources").join(name);
        if bundle_res.exists() {
            return Ok(bundle_res);
        }
        let sibling = dir.join(name);
        if sibling.exists() {
            return Ok(sibling);
        }
    }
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

fn find_python() -> PathBuf {
    if let Ok(env_py) = std::env::var("LIVEVLM_TTS_PYTHON") {
        let p = PathBuf::from(env_py);
        if p.exists() {
            return p;
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let bundled = dir.join("../Resources/tts-runtime/bin/python3");
        if bundled.exists() {
            return bundled;
        }
    }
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

fn is_abbreviation_before_dot(before_dot: &str) -> bool {
    let token = before_dot.rsplit(char::is_whitespace).next().unwrap_or("");
    let word = token.trim_start_matches(['"', '\'', '“', '‘', '(', '[']);
    matches!(
        word.to_ascii_lowercase().as_str(),
        "mr" | "mrs" | "ms" | "dr" | "prof" | "sr" | "jr" | "st" | "vs" | "etc" | "e.g" | "i.e"
    )
}

fn is_url_like_token(before_punct: &str) -> bool {
    let token = before_punct.rsplit(char::is_whitespace).next().unwrap_or("");
    token.contains("://") || token.contains('/')
}

/// Splits buffered `Out::Say` text into speech chunks for Pocket TTS:
/// - **Before first dispatch (`first_chunk = true`):** low-latency start — dispatches on `.!?` with
///   `>= 3` words (still coalescing tiny 1-2 word openers like `"Yep!"` or `"Got it."`), on `\n`,
///   or on a clause break (`,` / `;` / `:` / `—`) once `>= 5` words are buffered. Allows `!`, `?`,
///   and `—` at end-of-buffer without waiting for trailing whitespace (guarded against URL query
///   strings like `https://example.com/search?q=1` and doubled punctuation like `?!`).
/// - **After first dispatch (`first_chunk = false`):** batches follow-up sentences on `.!?` with
///   `>= 10` words (or `\n`) so prosody stays smooth while audio is already playing, AND also splits
///   long semicolon/comma-heavy clauses (`;` / `—` at `>= 10` words, `,` / `:` at `>= 20` words)
///   so Pocket TTS never receives >50-token single sentences where alignment degrades on dense numbers.
/// - Requires whitespace after `.`, `,`, `;`, `:` (after skipping any immediate closing quote/bracket
///   `"`, `'`, `”`, `’`, `)`, `]`) so streaming token boundaries never split decimals (`3.14`),
///   grouped numbers (`1,000`), times (`3:30`), URLs (`https://...`), ellipses (`...`), or
///   abbreviations (`Dr.`, `e.g.`). When a turn ends on `.` or triggers a tool call, `Out::End` /
///   `flush_pending()` flushes via `force_all = true`.
fn take_ready_sentence(buf: &mut String, first_chunk: bool, force_all: bool) -> Option<String> {
    if buf.trim().is_empty() {
        if force_all {
            buf.clear();
        }
        return None;
    }
    if force_all {
        return Some(std::mem::take(buf));
    }
    let min_sent_words = if first_chunk { 3 } else { 10 };
    let split_at = buf.char_indices().find_map(|(idx, ch)| {
        let end = idx + ch.len_utf8();
        if ch == '\n' {
            return Some(end);
        }
        if ch == '—' {
            let dash_words = if first_chunk { 5 } else { 10 };
            return (buf[..end].split_whitespace().count() >= dash_words).then_some(end);
        }
        let is_sent = matches!(ch, '.' | '!' | '?');
        let is_semi = ch == ';';
        let is_soft_clause = matches!(ch, ',' | ':');
        if !is_sent && !is_semi && !is_soft_clause {
            return None;
        }
        if ch == '.' {
            // Wait for the final dot of an ellipsis (`...`), and skip common abbreviations (`Dr.`, `e.g.`).
            if buf[end..].starts_with('.') || is_abbreviation_before_dot(&buf[..idx]) {
                return None;
            }
        }
        if matches!(ch, '!' | '?') {
            // Wait for the final mark in repeated punctuation (`?!`, `!!`).
            if buf[end..].starts_with(['!', '?']) {
                return None;
            }
            // Never split inside a URL query string (`https://example.com/search?q=1`).
            if ch == '?' && is_url_like_token(&buf[..idx]) {
                return None;
            }
        }
        let mut split_end = end;
        for c in buf[end..].chars() {
            if matches!(c, '"' | '\'' | '”' | '’' | ')' | ']') {
                split_end += c.len_utf8();
            } else {
                break;
            }
        }
        let next_ch = buf[split_end..].chars().next();
        let boundary_ok = match next_ch {
            Some(c) => c.is_whitespace(),
            // `!` and `?` can dispatch immediately at end-of-buffer without waiting for a trailing space.
            None => matches!(ch, '!' | '?'),
        };
        if !boundary_ok {
            return None;
        }
        let threshold = if is_sent {
            min_sent_words
        } else if first_chunk {
            5
        } else if is_semi {
            10
        } else {
            20
        };
        (buf[..split_end].split_whitespace().count() >= threshold).then_some(split_end)
    })?;
    Some(buf.drain(..split_at).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Default)]
    struct SharedBuf(Arc<Mutex<Vec<u8>>>);

    impl Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn make_test_voice() -> (LocalVoice, SharedBuf) {
        let sink = SharedBuf::default();
        let lv = LocalVoice::from_sink(
            Box::new(sink.clone()),
            Arc::new(AtomicU64::new(1)),
            Arc::new(PlaybackQueue::new()),
            Arc::new((Mutex::new(()), Condvar::new())),
            None,
            "fantine".into(),
            "pocket".into(),
        );
        (lv, sink)
    }

    fn cmds(sink: &SharedBuf) -> Vec<serde_json::Value> {
        let raw = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
        raw.lines().map(|l| serde_json::from_str(l).unwrap()).collect()
    }

    #[test]
    fn first_sentence_dispatches_fast_while_coalescing_tiny_openers() {
        // Tiny 1-2 word opener stays buffered until >=3 words reach sentence punctuation.
        let mut b = "Sure! ".to_string();
        assert_eq!(take_ready_sentence(&mut b, true, false), None);

        // 3-word sentence ending in `.` still waits for trailing whitespace (or flush_pending/on_end)
        // so streaming decimals/ellipses/abbreviations aren't split mid-token.
        let mut three_dot = "Saturday is fixed.".to_string();
        assert_eq!(take_ready_sentence(&mut three_dot, true, false), None);
        three_dot.push_str(" Want anything else?");
        assert_eq!(
            take_ready_sentence(&mut three_dot, true, false),
            Some("Saturday is fixed.".to_string())
        );

        // `!` and `?` dispatch immediately at >=3 words WITHOUT waiting for trailing whitespace.
        let mut bang = "Opening Settings now!".to_string();
        assert_eq!(
            take_ready_sentence(&mut bang, true, false),
            Some("Opening Settings now!".to_string())
        );
        let mut qmark = "Want dark mode?".to_string();
        assert_eq!(
            take_ready_sentence(&mut qmark, true, false),
            Some("Want dark mode?".to_string())
        );

        // Opening clause splits on comma/semicolon/colon once >=5 words + whitespace buffered.
        let mut clause = "I am checking Safari now, and then I will click settings.".to_string();
        assert_eq!(
            take_ready_sentence(&mut clause, true, false),
            Some("I am checking Safari now,".to_string())
        );

        // Em-dash splits immediately at >=5 words even at end-of-buffer (no trailing whitespace needed).
        let mut dash = "I am checking Safari now—".to_string();
        assert_eq!(
            take_ready_sentence(&mut dash, true, false),
            Some("I am checking Safari now—".to_string())
        );

        // Newline always dispatches immediately.
        let mut nl = "Opening now\nnext line".to_string();
        assert_eq!(take_ready_sentence(&mut nl, true, false), Some("Opening now\n".to_string()));
    }

    #[test]
    fn streaming_tokens_do_not_split_decimals_ellipses_numbers_times_urls_abbrevs_or_quotes() {
        let stream_all = |tokens: &[&str]| -> Vec<String> {
            let mut buf = String::new();
            let mut out = Vec::new();
            for t in tokens {
                buf.push_str(t);
                while let Some(s) = take_ready_sentence(&mut buf, out.is_empty(), false) {
                    out.push(s);
                }
            }
            if let Some(rest) = take_ready_sentence(&mut buf, out.is_empty(), true) {
                out.push(rest);
            }
            out
        };

        // Decimal `3.14` split across tokens ("3." then "14")
        assert_eq!(
            stream_all(&["Pi is roughly 3.", "14 in math. ", "Next sentence."]),
            vec!["Pi is roughly 3.14 in math.", " Next sentence."]
        );

        // Ellipsis `...` split across tokens (splits only after final `.` + whitespace)
        assert_eq!(
            stream_all(&["Hold on a second.", ".", ".", " okay we are ready."]),
            vec!["Hold on a second...", " okay we are ready."]
        );

        // Grouped number `1,000` with >=8 words before comma
        assert_eq!(
            stream_all(&["I can see there are now more than 1,", "000 items listed here."]),
            vec!["I can see there are now more than 1,000 items listed here."]
        );

        // Time `3:30` with >=8 words before colon
        assert_eq!(
            stream_all(&["Your next calendar meeting is scheduled right at 3:", "30 pm today."]),
            vec!["Your next calendar meeting is scheduled right at 3:30 pm today."]
        );

        // URL `https://example.com/search?q=1` with >=5 words before colon/dot/question-mark
        assert_eq!(
            stream_all(&[
                "I am opening the webpage at https:",
                "//example.",
                "com/search?",
                "q=1 right now.",
            ]),
            vec!["I am opening the webpage at https://example.com/search?q=1 right now."]
        );

        // Abbreviation `Dr. Smith`
        assert_eq!(
            stream_all(&["I found the email from Dr.", " Smith in Mail. ", "Opening it now."]),
            vec!["I found the email from Dr. Smith in Mail.", " Opening it now."]
        );

        // Abbreviation `e.g. Safari`
        assert_eq!(
            stream_all(&["You can pick any browser e.", "g.", " Safari or Chrome. ", "Which one?"]),
            vec!["You can pick any browser e.g. Safari or Chrome.", " Which one?"]
        );

        // Closing quote stays attached: `"Hello." Next`
        assert_eq!(
            stream_all(&["The dialog clearly says \"Hello.", "\" Next we click OK."]),
            vec!["The dialog clearly says \"Hello.\"", " Next we click OK."]
        );
    }

    #[test]
    fn clear_dup_guard_and_interject_cancel_allow_subsequent_reply() {
        let (lv, sink) = make_test_voice();
        lv.on_say("Got it, updated the chart.");
        lv.on_end();
        assert_eq!(cmds(&sink).len(), 1);

        // User interacts with canvas -> clears dup guard -> same phrase speaks again.
        lv.clear_dup_guard();
        lv.on_say("Got it, updated the chart.");
        lv.on_end();
        assert_eq!(cmds(&sink).len(), 2);

        // Interjection-suppressed cancel also clears dup guard.
        lv.on_interject();
        lv.cancel("vad"); // suppressed during grace window, no cancel JSON emitted
        assert_eq!(cmds(&sink).len(), 2);
        lv.on_say("Got it, updated the chart.");
        lv.on_end();
        assert_eq!(cmds(&sink).len(), 3);
    }

    #[test]
    fn followup_sentences_keep_10_word_coalescing() {
        let mut short = "Yep, I hear you. What's up?".to_string();
        assert_eq!(take_ready_sentence(&mut short, false, false), None);
        assert_eq!(
            take_ready_sentence(&mut short, false, true),
            Some("Yep, I hear you. What's up?".to_string())
        );

        let mut long = "Cool Math Games is loaded in Safari and ready for you right now. What would you like to play?".to_string();
        assert_eq!(
            take_ready_sentence(&mut long, false, false),
            Some("Cool Math Games is loaded in Safari and ready for you right now.".to_string())
        );
        assert_eq!(
            take_ready_sentence(&mut long, false, true),
            Some(" What would you like to play?".to_string())
        );

        // Long semicolon-separated follow-up list splits cleanly so Pocket TTS stays under ~50 tokens.
        let mut semi = "Today, Dec 30: standard showings at 2:45, 6:05, 7:15, 7:35, 8:30, 9:30, 10:45, and 11:00 PM; 3D at 2:30, 3:10, 6:15, 6:30, 7:00, 10:00, 10:25, and 10:30 PM; large format at 3:25, 6:45, and 9:30 PM.".to_string();
        let mut pieces = Vec::new();
        while let Some(chunk) = take_ready_sentence(&mut semi, false, false) {
            pieces.push(chunk.trim().to_string());
        }
        if let Some(rest) = take_ready_sentence(&mut semi, false, true) {
            pieces.push(rest.trim().to_string());
        }
        assert!(pieces.len() >= 3, "expected semicolon list to split into >=3 chunks, got {pieces:?}");
        assert!(pieces.iter().all(|p| p.split_whitespace().count() <= 24), "chunks too long: {pieces:?}");
    }

    #[test]
    fn on_end_preserves_last_spoken_and_suppresses_back_to_back_duplicates() {
        let (lv, sink) = make_test_voice();

        // Turn 1: speaks and completes cleanly.
        lv.on_say("Sure! Opening Settings now.");
        lv.on_end();
        let sent1 = cmds(&sink);
        assert_eq!(sent1.len(), 1);
        assert_eq!(sent1[0]["cmd"], "say");
        assert_eq!(sent1[0]["text"], "Sure! Opening Settings now.");

        // Turn 2 (immediate verbatim duplicate): must be suppressed completely.
        lv.on_say("Sure! ");
        lv.on_say("Opening Settings now.");
        lv.on_end();
        assert_eq!(cmds(&sink).len(), 1, "back-to-back verbatim duplicate should be suppressed");

        // Turn 3 (shares prefix then diverges): must NOT be suppressed.
        lv.on_say("Sure! ");
        lv.on_say("Closing Safari instead.");
        lv.on_end();
        let sent3 = cmds(&sink);
        assert_eq!(sent3.len(), 2);
        assert_eq!(sent3[1]["text"], "Sure! Closing Safari instead.");

        // Turn 4 (shorter non-duplicate prefix of Turn 3): must still speak on on_end().
        lv.on_say("Sure!");
        lv.on_end();
        let sent4 = cmds(&sink);
        assert_eq!(sent4.len(), 3);
        assert_eq!(sent4[2]["text"], "Sure!");
    }

    #[test]
    fn cancel_clears_last_spoken_so_barge_in_allows_repeat() {
        let (lv, sink) = make_test_voice();

        lv.on_say("I can help you with that right now.");
        lv.on_end();
        assert_eq!(cmds(&sink).len(), 1);

        // User barges in -> cancel clears last_spoken.
        lv.cancel("vad");
        assert_eq!(cmds(&sink).len(), 2);
        assert_eq!(cmds(&sink)[1]["cmd"], "cancel");

        // Repeating the exact same sentence after barge-in MUST speak (not be suppressed).
        lv.on_say("I can help you with that right now.");
        lv.on_end();
        let all = cmds(&sink);
        assert_eq!(all.len(), 3);
        assert_eq!(all[2]["cmd"], "say");
        assert_eq!(all[2]["text"], "I can help you with that right now.");
    }

    #[test]
    fn flush_pending_dispatches_before_tool_call_and_keeps_turn_open() {
        let (lv, sink) = make_test_voice();

        // Single sentence ending with `.` (no trailing space, as when followed by `<tool_call>`).
        lv.on_say("Opening Settings now.");
        assert_eq!(cmds(&sink).len(), 0, "dot without trailing space stays buffered until flush");

        // Tool call arrives -> flush_pending dispatches immediately while keeping `in_turn = true`.
        lv.flush_pending();
        let sent1 = cmds(&sink);
        assert_eq!(sent1.len(), 1);
        assert_eq!(sent1[0]["cmd"], "say");
        assert_eq!(sent1[0]["text"], "Opening Settings now.");

        // Calling flush_pending again with nothing buffered is a clean no-op.
        lv.flush_pending();
        assert_eq!(cmds(&sink).len(), 1);

        // Follow-up speech in the same turn + Out::End still dispatches cleanly and records full_turn.
        lv.on_say(" All set!");
        lv.on_end();
        let sent2 = cmds(&sink);
        assert_eq!(sent2.len(), 2);
        assert_eq!(sent2[1]["text"], "All set!");

        // Back-to-back verbatim duplicate of the full combined turn is still suppressed.
        lv.on_say("Opening Settings now.");
        lv.flush_pending();
        lv.on_say(" All set!");
        lv.on_end();
        assert_eq!(cmds(&sink).len(), 2, "full_turn dup guard preserved across flush_pending");
    }
}
