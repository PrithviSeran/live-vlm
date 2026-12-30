//! JSON-Lines stdio control daemon (`mac-client --control-stdio`) for `LiveVLM.app`.
//!
//! When `--control-stdio` is passed, `mac-client` reads newline-delimited JSON commands on stdin
//! and emits newline-delimited JSON events on stdout (keeping all diagnostic logs on stderr).
//!
//! Features:
//! - Persistent warm `AudioIo` + `LocalVoice` (Kyutai Pocket TTS MLX) reused across disconnects
//! - Zero-latency `emergency_stop`: releases all held keys, cancels TTS (5 ms fade), atomically
//!   locks `actions_paused = true` (refusing any in-flight `Out::Act`)
//! - Dynamic `SCContentFilter` window exclusion (`excluded_window_ids`) so the floating Status Pill
//!   and Activity Drawer never cause visual self-feedback while `canvas-overlay` remains visible
//! - Stdin EOF watchdog: if the parent UI crashes (`SIGKILL`), releases held keys and exits cleanly
//! - Supports `tcp://` (local / SSH tunnel) and `wss://` (TLS 1.3 + Bearer JWT + SPKI pin)

use crate::act;
use crate::canvas::CanvasOverlay;
use crate::describe;
use crate::local_tts::LocalVoice;
use crate::play::{AudioIo, PlaybackQueue};
use crate::source::{Made, Screen, Source, TestScreen};
use crate::transport::{self, ConnectOptions, TransportWriter};
use anyhow::{Context, Result, bail};
use engine::action::Action;
use engine::hear::to_bytes;
use engine::patches::UNIT;
use engine::recorder::encode_png;
use engine::stream::Out;
use engine::wire::{Sender, ToEngine};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{BufRead, BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Thread-safe JSONL event emitter writing to stdout (or a test buffer).
#[derive(Clone)]
pub struct EventSink {
    out: Arc<Mutex<Box<dyn Write + Send>>>,
}

impl EventSink {
    pub fn stdout() -> Self {
        Self { out: Arc::new(Mutex::new(Box::new(BufWriter::new(std::io::stdout())))) }
    }

    #[cfg(test)]
    pub fn from_writer(w: Box<dyn Write + Send>) -> Self {
        Self { out: Arc::new(Mutex::new(w)) }
    }

    pub fn emit(&self, payload: Value) {
        let mut guard = self.out.lock().unwrap();
        let _ = writeln!(guard, "{payload}");
        let _ = guard.flush();
    }

    pub fn emit_state(
        &self,
        phase: &str,
        activity: &str,
        rtt_ms: Option<u64>,
        act_enabled: bool,
        actions_paused: bool,
        mic_muted: bool,
    ) {
        self.emit(json!({
            "type": "state",
            "phase": phase,
            "activity": activity,
            "rtt_ms": rtt_ms,
            "act_enabled": act_enabled,
            "actions_paused": actions_paused,
            "mic_muted": mic_muted,
        }));
    }

    pub fn emit_error(&self, code: &str, message: impl Into<String>) {
        self.emit(json!({
            "type": "error",
            "code": code,
            "message": message.into(),
        }));
    }

    pub fn emit_warning(&self, code: &str, message: impl Into<String>) {
        self.emit(json!({
            "type": "warning",
            "code": code,
            "message": message.into(),
        }));
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum Command {
    Probe {},
    Connect(Box<ConnectCmd>),
    Disconnect {
        #[serde(default)]
        reason: Option<String>,
    },
    EmergencyStop {},
    SetConfig(SetConfigCmd),
    Say {
        text: String,
        #[serde(default)]
        as_heard: bool,
    },
    ClearCanvas {},
    PreviewVoice {
        #[serde(default)]
        speaker: Option<String>,
        #[serde(default)]
        text: Option<String>,
        #[serde(default)]
        voice: Option<String>,
    },
    Shutdown {},
}

#[derive(Debug, Deserialize)]
struct ConnectCmd {
    url: String,
    #[serde(default)]
    jwt: Option<String>,
    #[serde(default)]
    spki_sha256: Option<String>,
    #[serde(default = "default_source")]
    source: String,
    #[serde(default)]
    display: usize,
    #[serde(default = "default_max_width")]
    max_width: usize,
    #[serde(default = "default_fps")]
    fps: f64,
    #[serde(default)]
    act: bool,
    #[serde(default = "default_true")]
    canvas: bool,
    #[serde(default = "default_true")]
    mic: bool,
    #[serde(default)]
    mic_muted: bool,
    #[serde(default = "default_true")]
    aec: bool,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default = "default_speaker")]
    speaker: String,
    #[serde(default)]
    excluded_window_ids: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct SetConfigCmd {
    #[serde(default)]
    act: Option<bool>,
    #[serde(default)]
    actions_paused: Option<bool>,
    #[serde(default)]
    mic_muted: Option<bool>,
    #[serde(default)]
    canvas: Option<bool>,
    #[serde(default)]
    speaker: Option<String>,
    #[serde(default)]
    excluded_window_ids: Option<Vec<u32>>,
}

fn default_source() -> String {
    "screen".into()
}
fn default_max_width() -> usize {
    1280
}
fn default_fps() -> f64 {
    5.0
}
fn default_true() -> bool {
    true
}
fn default_speaker() -> String {
    "fantine".into()
}

/// Runtime-mutable flags shared across reader, audio, capture, and control threads.
struct SharedFlags {
    act_enabled: AtomicBool,
    actions_paused: AtomicBool,
    mic_muted: AtomicBool,
    mic_rms_bits: AtomicU32,
    stop: AtomicBool,
    phase: Mutex<String>,
    activity: Mutex<String>,
    rtt_ms: AtomicU64,
}

impl SharedFlags {
    fn new(act_enabled: bool, mic_muted: bool) -> Self {
        Self {
            act_enabled: AtomicBool::new(act_enabled),
            actions_paused: AtomicBool::new(false),
            mic_muted: AtomicBool::new(mic_muted),
            mic_rms_bits: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            phase: Mutex::new("connecting".into()),
            activity: Mutex::new("idle".into()),
            rtt_ms: AtomicU64::new(0),
        }
    }

    fn emit_current(&self, sink: &EventSink) {
        let phase = self.phase.lock().unwrap().clone();
        let activity = self.activity.lock().unwrap().clone();
        let rtt = self.rtt_ms.load(Ordering::Relaxed);
        sink.emit_state(
            &phase,
            &activity,
            (rtt > 0).then_some(rtt),
            self.act_enabled.load(Ordering::Acquire),
            self.actions_paused.load(Ordering::Acquire),
            self.mic_muted.load(Ordering::Acquire),
        );
    }

    fn set_phase_activity(&self, sink: &EventSink, phase: &str, activity: &str) {
        *self.phase.lock().unwrap() = phase.into();
        *self.activity.lock().unwrap() = activity.into();
        self.emit_current(sink);
    }

    fn set_activity(&self, sink: &EventSink, activity: &str) {
        {
            let mut a = self.activity.lock().unwrap();
            if *a == activity {
                return;
            }
            *a = activity.into();
        }
        self.emit_current(sink);
    }
}

/// Persistent warm audio + Pocket TTS state reused across sessions so reconnects have 0 s TTS warmup.
struct WarmAudio {
    audio_io: Option<AudioIo>,
    playback: Option<Arc<PlaybackQueue>>,
    local_voice: Option<Arc<LocalVoice>>,
    mic_router: Arc<Mutex<Option<mpsc::Sender<Vec<f32>>>>>,
    mic_enabled_in_vpio: bool,
    mic_rms_bits: Arc<AtomicU32>,
}

impl WarmAudio {
    fn new() -> Self {
        Self {
            audio_io: None,
            playback: None,
            local_voice: None,
            mic_router: Arc::new(Mutex::new(None)),
            mic_enabled_in_vpio: false,
            mic_rms_bits: Arc::new(AtomicU32::new(0)),
        }
    }

    fn ensure_audio_io(&mut self, want_vpio_mic: bool) -> Result<Arc<PlaybackQueue>> {
        if self.audio_io.is_some() && self.mic_enabled_in_vpio == want_vpio_mic {
            return Ok(self.playback.clone().expect("playback exists with audio_io"));
        }
        // Rebuild audio unit cleanly when VPIO mic mode changes.
        self.local_voice = None;
        self.playback = None;
        self.audio_io = None;

        let mic_tx = if want_vpio_mic {
            let (tx, rx) = mpsc::channel::<Vec<f32>>();
            let router = self.mic_router.clone();
            let rms_bits = self.mic_rms_bits.clone();
            std::thread::Builder::new()
                .name("mac-client-mic-router".into())
                .spawn(move || {
                    for chunk in rx {
                        let rms = compute_rms(&chunk);
                        rms_bits.store(rms.to_bits(), Ordering::Relaxed);
                        if let Some(dest) = router.lock().unwrap().as_ref() {
                            let _ = dest.send(chunk);
                        }
                    }
                })
                .context("spawning mic router thread")?;
            Some(tx)
        } else {
            None
        };
        let io = AudioIo::start(mic_tx, None)?;
        let pb = io.queue();
        self.audio_io = Some(io);
        self.playback = Some(pb.clone());
        self.mic_enabled_in_vpio = want_vpio_mic;
        Ok(pb)
    }

    fn ensure_local_voice(
        &mut self,
        voice_spec: &str,
        speaker: &str,
        want_vpio_mic: bool,
        sink: &EventSink,
    ) -> Result<Arc<LocalVoice>> {
        if let Some(lv) = &self.local_voice
            && lv.speaker() == speaker
            && lv.model_spec() == voice_spec
            && self.mic_enabled_in_vpio == want_vpio_mic
        {
            return Ok(lv.clone());
        }
        let pb = self.ensure_audio_io(want_vpio_mic)?;
        sink.emit(json!({
            "type": "tts_progress",
            "stage": "warming",
            "fraction": 0.35,
            "detail": format!("Loading Pocket TTS ({speaker})..."),
        }));
        match LocalVoice::start(voice_spec, speaker, pb) {
            Ok(lv) => {
                let lv = Arc::new(lv);
                self.local_voice = Some(lv.clone());
                sink.emit(json!({
                    "type": "tts_progress",
                    "stage": "ready",
                    "fraction": 1.0,
                    "detail": format!("{} ready ({speaker})", lv.backend_name()),
                }));
                Ok(lv)
            }
            Err(e) => {
                sink.emit(json!({
                    "type": "tts_progress",
                    "stage": "error",
                    "fraction": 0.0,
                    "detail": format!("{e:#}"),
                }));
                Err(e)
            }
        }
    }

    fn set_mic_dest(&self, dest: Option<mpsc::Sender<Vec<f32>>>) {
        *self.mic_router.lock().unwrap() = dest;
    }

    fn cancel_tts(&self, reason: &str) {
        if let Some(lv) = &self.local_voice {
            lv.cancel(reason);
        } else if let Some(pb) = &self.playback {
            pb.stop(u64::MAX / 2);
        }
    }
}

type SharedDims = Arc<Mutex<((usize, usize), (usize, usize))>>;
type SharedLocalVoice = Arc<Mutex<Option<Arc<LocalVoice>>>>;

struct ActiveSession {
    writer: TransportWriter,
    flags: Arc<SharedFlags>,
    screen: Option<Arc<Screen>>,
    canvas: Arc<Mutex<Option<Arc<CanvasOverlay>>>>,
    local_voice: SharedLocalVoice,
    display: usize,
    logical_size: (usize, usize),
    dims: SharedDims,
    start: Instant,
    capture_thread: Option<JoinHandle<()>>,
    audio_thread: Option<JoinHandle<()>>,
    reader_thread: Option<JoinHandle<()>>,
}

impl ActiveSession {
    fn shutdown(mut self, warm_audio: &WarmAudio) {
        self.flags.stop.store(true, Ordering::Release);
        act::set_takeover_handler(None);
        warm_audio.set_mic_dest(None);
        act::set_emergency_abort(true);
        warm_audio.cancel_tts("disconnect");
        self.writer.shutdown();
        *self.canvas.lock().unwrap() = None;
        // Join capture first and drop Screen so any SCStream Microphone sender is dropped cleanly
        // before joining the audio thread (prevents deadlock when ScreenCaptureKit emits no samples).
        if let Some(h) = self.capture_thread.take() {
            let _ = h.join();
        }
        self.screen = None;
        if let Some(h) = self.audio_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.reader_thread.take() {
            let _ = h.join();
        }
    }
}

pub struct ControlDaemon {
    sink: EventSink,
    warm_audio: WarmAudio,
    session: Option<ActiveSession>,
    excluded_window_ids: Vec<u32>,
    last_mic_muted: bool,
}

impl ControlDaemon {
    pub fn new(sink: EventSink) -> Self {
        Self {
            sink,
            warm_audio: WarmAudio::new(),
            session: None,
            excluded_window_ids: Vec::new(),
            last_mic_muted: false,
        }
    }

    pub fn emit_ready(&self) {
        self.sink.emit(json!({
            "type": "ready",
            "version": env!("CARGO_PKG_VERSION"),
            "tts_state": if self.warm_audio.local_voice.is_some() { "ready" } else { "idle" },
        }));
    }

    /// Processes a single JSON command line. Returns `Ok(true)` to continue, `Ok(false)` on `shutdown`.
    pub fn handle_line(&mut self, line: &str) -> Result<bool> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return Ok(true);
        }
        let cmd: Command = match serde_json::from_str(trimmed) {
            Ok(c) => c,
            Err(e) => {
                self.sink.emit_error("bad_command", format!("invalid control JSON: {e}"));
                return Ok(true);
            }
        };
        match cmd {
            Command::Probe {} => {
                self.handle_probe();
                Ok(true)
            }
            Command::Connect(cfg) => {
                if let Err(e) = self.handle_connect(*cfg) {
                    self.sink.emit_error("connect_failed", format!("{e:#}"));
                    self.sink.emit_state("offline", "idle", None, false, false, self.last_mic_muted);
                }
                Ok(true)
            }
            Command::Disconnect { reason } => {
                if let Some(reason) = reason {
                    eprintln!("[control] disconnect ({reason})");
                }
                self.disconnect_session();
                self.sink.emit_state("offline", "idle", None, false, false, self.last_mic_muted);
                Ok(true)
            }
            Command::EmergencyStop {} => {
                self.handle_emergency_stop();
                Ok(true)
            }
            Command::SetConfig(cfg) => {
                self.handle_set_config(cfg);
                Ok(true)
            }
            Command::Say { text, as_heard } => {
                self.handle_say(&text, as_heard);
                Ok(true)
            }
            Command::ClearCanvas {} => {
                if let Some(sess) = &self.session
                    && let Some(cv) = sess.canvas.lock().unwrap().clone()
                    && let Err(e) = cv.clear()
                {
                    self.sink.emit_warning("canvas_clear_failed", format!("{e:#}"));
                }
                Ok(true)
            }
            Command::PreviewVoice { speaker, text, voice } => {
                let spk = speaker.unwrap_or_else(default_speaker);
                let spec = voice.unwrap_or_else(|| "pocket".into());
                let line = text.unwrap_or_else(|| "Ready when you are.".into());
                let want_mic = self.warm_audio.mic_enabled_in_vpio;
                match self.warm_audio.ensure_local_voice(&spec, &spk, want_mic, &self.sink) {
                    Ok(lv) => lv.speak_preview(&line),
                    Err(e) => self.sink.emit_warning("tts_preview_failed", format!("{e:#}")),
                }
                Ok(true)
            }
            Command::Shutdown {} => {
                self.disconnect_session();
                Ok(false)
            }
        }
    }

    pub fn shutdown_all(&mut self) {
        self.disconnect_session();
        act::release_all_held_keys();
    }

    fn disconnect_session(&mut self) {
        if let Some(sess) = self.session.take() {
            sess.shutdown(&self.warm_audio);
        }
    }

    fn handle_probe(&self) {
        let screen_ok = crate::source::has_screen_permission();
        let access_ok = act::has_access();
        let displays = crate::source::list_displays();
        self.sink.emit(json!({
            "type": "probe_result",
            "permissions": {
                "screen": screen_ok,
                "accessibility": access_ok,
            },
            "displays": displays,
        }));
    }

    fn handle_emergency_stop(&mut self) {
        // Set abort + paused flags BEFORE releasing keys so no racing `act::perform` / `apply_set_keys`
        // can re-acquire `HELD_KEYS` after release.
        if let Some(sess) = &self.session {
            sess.flags.actions_paused.store(true, Ordering::SeqCst);
        }
        act::set_emergency_abort(true);
        self.warm_audio.cancel_tts("typed");
        if let Some(sess) = &self.session {
            sess.flags.set_phase_activity(&self.sink, "paused", "idle");
        }
    }

    fn handle_set_config(&mut self, cfg: SetConfigCmd) {
        if let Some(ids) = cfg.excluded_window_ids {
            self.excluded_window_ids = ids.clone();
            if let Some(sess) = &self.session
                && let Some(screen) = &sess.screen
                && let Err(e) = screen.update_excluded_windows(&ids)
            {
                eprintln!("[control] update_excluded_windows failed: {e:#}");
            }
        }
        if let Some(muted) = cfg.mic_muted {
            self.last_mic_muted = muted;
        }
        let Some(sess) = &self.session else {
            return;
        };
        if let Some(act_on) = cfg.act {
            if act_on && !act::has_access() {
                self.sink.emit_warning(
                    "permission_revoked",
                    "Accessibility permission is required to enable Live Control.",
                );
                sess.flags.act_enabled.store(false, Ordering::SeqCst);
            } else {
                if !act_on {
                    act::release_all_held_keys();
                }
                sess.flags.act_enabled.store(act_on, Ordering::SeqCst);
            }
        }
        if let Some(paused) = cfg.actions_paused {
            if paused {
                sess.flags.actions_paused.store(true, Ordering::SeqCst);
                act::set_emergency_abort(true);
                self.warm_audio.cancel_tts("typed");
                sess.flags.set_phase_activity(&self.sink, "paused", "idle");
            } else {
                act::set_emergency_abort(false);
                sess.flags.actions_paused.store(false, Ordering::SeqCst);
                sess.flags.set_phase_activity(&self.sink, "connected", "listening");
            }
        }
        if let Some(muted) = cfg.mic_muted {
            sess.flags.mic_muted.store(muted, Ordering::SeqCst);
        }
        if let Some(want_canvas) = cfg.canvas {
            let mut cv_guard = sess.canvas.lock().unwrap();
            if !want_canvas && cv_guard.is_some() {
                *cv_guard = None;
                let _ = sess.writer.send_msg(&ToEngine::CanvasMode { enabled: false }, &[]);
            } else if want_canvas && cv_guard.is_none() {
                let writer = sess.writer.clone();
                let lv_slot = sess.local_voice.clone();
                let sink = self.sink.clone();
                match CanvasOverlay::start(sess.display, false, sess.start, move |at, id, event, data| {
                    if let Some(lv) = lv_slot.lock().unwrap().as_ref() {
                        lv.clear_dup_guard();
                    }
                    sink.emit(json!({
                        "type": "action",
                        "id": 0,
                        "kind": "canvas",
                        "summary": format!("canvas event #{id} {event}"),
                        "dry_run": false,
                        "status": "performed",
                    }));
                    let _ = writer.send_msg(&ToEngine::CanvasEvent { at, id, event, data }, &[]);
                }) {
                    Ok(ov) => {
                        let (pic, cap) = *sess.dims.lock().unwrap();
                        let _ = ov.update_dims(pic, cap, sess.logical_size);
                        *cv_guard = Some(Arc::new(ov));
                        let _ = sess.writer.send_msg(&ToEngine::CanvasMode { enabled: true }, &[]);
                    }
                    Err(e) => self.sink.emit_warning("canvas_start_failed", format!("{e:#}")),
                }
            }
        }
        if let Some(spk) = cfg.speaker {
            let need_switch = sess
                .local_voice
                .lock()
                .unwrap()
                .as_ref()
                .filter(|lv| lv.speaker() != spk)
                .map(|lv| lv.model_spec().to_string());
            if let Some(spec) = need_switch {
                let want_mic = self.warm_audio.mic_enabled_in_vpio;
                // Drop active session's clone first so old worker exits cleanly when replaced.
                *sess.local_voice.lock().unwrap() = None;
                self.warm_audio.local_voice = None;
                if let Ok(new_lv) = self.warm_audio.ensure_local_voice(&spec, &spk, want_mic, &self.sink) {
                    *sess.local_voice.lock().unwrap() = Some(new_lv);
                }
            }
        }
        sess.flags.emit_current(&self.sink);
    }

    fn handle_say(&self, text: &str, as_heard: bool) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let Some(sess) = &self.session else {
            self.sink.emit_warning("not_connected", "Connect to an engine before sending a message.");
            return;
        };
        self.warm_audio.cancel_tts("typed");
        let msg = if as_heard {
            ToEngine::Heard(trimmed.to_string())
        } else {
            ToEngine::Typed(trimmed.to_string())
        };
        if let Err(e) = sess.writer.send_msg(&msg, &[]) {
            self.sink.emit_error("send_failed", format!("{e:#}"));
            return;
        }
        self.sink.emit(json!({
            "type": "transcript",
            "role": if as_heard { "user_heard" } else { "user_typed" },
            "text": trimmed,
            "streaming": false,
            "at": sess.start.elapsed().as_secs_f64(),
        }));
    }

    fn handle_connect(&mut self, cfg: ConnectCmd) -> Result<()> {
        self.disconnect_session();
        act::set_emergency_abort(false);
        if !cfg.excluded_window_ids.is_empty() {
            self.excluded_window_ids = cfg.excluded_window_ids.clone();
        }
        self.last_mic_muted = cfg.mic_muted;
        let start = Instant::now();
        let act_allowed = if cfg.act && !act::has_access() {
            self.sink.emit_warning(
                "permission_revoked",
                "Accessibility not granted — starting in safe Observe mode.",
            );
            false
        } else {
            cfg.act
        };
        let flags = Arc::new(SharedFlags::new(act_allowed, cfg.mic_muted));
        flags.set_phase_activity(&self.sink, "connecting", "idle");

        // Warm local TTS + CoreAudio VPIO if voice is configured (non-fatal fallback to text-only on error).
        let want_voice = cfg.voice.as_deref().is_some_and(|v| !v.is_empty() && v != "off");
        let want_vpio_aec = want_voice && cfg.mic && cfg.aec;
        let local_voice = if want_voice {
            let spec = cfg.voice.as_deref().unwrap_or("pocket");
            match self.warm_audio.ensure_local_voice(spec, &cfg.speaker, want_vpio_aec, &self.sink) {
                Ok(lv) => Some(lv),
                Err(e) => {
                    self.sink.emit_warning(
                        "tts_fallback",
                        format!("Pocket TTS unavailable ({e:#}); continuing in text-only mode."),
                    );
                    None
                }
            }
        } else {
            None
        };
        let local_voice_shared: SharedLocalVoice = Arc::new(Mutex::new(local_voice.clone()));
        // Only treat VPIO mic as active if CoreAudio VPIO actually initialized with mic capture.
        let vpio_mic_active = want_vpio_aec && self.warm_audio.audio_io.is_some() && self.warm_audio.mic_enabled_in_vpio;

        let (sound_tx, sound_rx) = mpsc::channel::<Vec<f32>>();
        if vpio_mic_active {
            self.warm_audio.set_mic_dest(Some(sound_tx.clone()));
        } else {
            self.warm_audio.set_mic_dest(None);
        }

        let is_screen = cfg.source == "screen";
        let sc_mic = (cfg.mic && is_screen && !vpio_mic_active).then(|| sound_tx.clone());
        let (source, screen_arc): (Arc<dyn Source + Send + Sync>, Option<Arc<Screen>>) = match cfg.source.as_str() {
            "screen" => {
                let s = Arc::new(Screen::start_with_excluded(
                    start,
                    cfg.display,
                    cfg.max_width,
                    sc_mic,
                    &self.excluded_window_ids,
                )?);
                (s.clone(), Some(s))
            }
            "test" => (Arc::new(TestScreen::start(start, Made::Quiet)), None),
            "busy" => (Arc::new(TestScreen::start(start, Made::Busy)), None),
            "scroll" => (Arc::new(TestScreen::start(start, Made::Scroll)), None),
            other => bail!("unknown source {other:?}"),
        };

        // Dial engine (`tcp://` or `wss://`) and verify `Out::Hello` with a bounded 15 s handshake timeout.
        let dial_t0 = Instant::now();
        let (writer, mut reader) = transport::connect(&ConnectOptions {
            url: cfg.url.clone(),
            jwt: cfg.jwt.clone(),
            spki_sha256: cfg.spki_sha256.clone(),
            connect_timeout: Duration::from_secs(15),
        })?;
        let (hello, _) = reader
            .recv_msg_timeout::<Out>(Duration::from_secs(15))
            .context("waiting for engine Out::Hello")?;
        if hello != Out::Hello {
            bail!("engine did not start with Out::Hello (got {hello:?})");
        }
        let rtt = dial_t0.elapsed().as_millis().max(1) as u64;
        flags.rtt_ms.store(rtt, Ordering::Relaxed);

        let (width, height) = source.size();
        let cap_init = source.capture_size();
        let dims = Arc::new(Mutex::new((
            (cap_init.0.next_multiple_of(UNIT), cap_init.1.next_multiple_of(UNIT)),
            cap_init,
        )));

        let canvas_holder: Arc<Mutex<Option<Arc<CanvasOverlay>>>> = Arc::new(Mutex::new(None));
        let mut canvas_enabled = false;
        if cfg.canvas && is_screen {
            let w_ev = writer.clone();
            let lv_ev = local_voice_shared.clone();
            let sink_ev = self.sink.clone();
            match CanvasOverlay::start(cfg.display, false, start, move |at, id, event, data| {
                if let Some(lv) = lv_ev.lock().unwrap().as_ref() {
                    lv.clear_dup_guard();
                }
                sink_ev.emit(json!({
                    "type": "action",
                    "id": 0,
                    "kind": "canvas",
                    "summary": format!("canvas event #{id} {event}"),
                    "dry_run": false,
                    "status": "performed",
                }));
                let _ = w_ev.send_msg(&ToEngine::CanvasEvent { at, id, event, data }, &[]);
            }) {
                Ok(ov) => {
                    let (pic, cap) = *dims.lock().unwrap();
                    let _ = ov.update_dims(pic, cap, (width, height));
                    *canvas_holder.lock().unwrap() = Some(Arc::new(ov));
                    canvas_enabled = true;
                }
                Err(e) => self.sink.emit_warning("canvas_start_failed", format!("{e:#}")),
            }
        }

        if local_voice.is_some() {
            writer.send_msg(&ToEngine::VoiceMode { enabled: true }, &[])?;
        }
        if canvas_enabled {
            writer.send_msg(&ToEngine::CanvasMode { enabled: true }, &[])?;
        }
        if is_screen {
            writer.send_msg(&ToEngine::NativeZoom { enabled: true }, &[])?;
            let w_take = writer.clone();
            act::set_takeover_handler(Some((
                start,
                Box::new(move |at, input_kind| {
                    let _ = w_take.send_msg(&ToEngine::UserInput { at, kind: input_kind.into() }, &[]);
                }),
            )));
        }
        writer.send_msg(&ToEngine::Clock { at: start.elapsed().as_secs_f64() }, &[])?;

        flags.set_phase_activity(&self.sink, "connected", "listening");

        // 1. Reader thread: handles incoming `Out::*` messages and emits structured JSONL events.
        let reader_thread = {
            let sink = self.sink.clone();
            let flags_r = flags.clone();
            let writer_r = writer.clone();
            let dims_r = dims.clone();
            let source_r = source.clone();
            let canvas_r = canvas_holder.clone();
            let lv_r = local_voice_shared.clone();
            let pb_r = self.warm_audio.playback.clone();
            std::thread::Builder::new()
                .name("control-reader".into())
                .spawn(move || {
                    while let Ok((out, _payload)) = reader.recv_msg::<Out>() {
                        if flags_r.stop.load(Ordering::Acquire) {
                            break;
                        }
                        if handle_engine_out(
                            out,
                            start,
                            (width, height),
                            is_screen,
                            &writer_r,
                            &dims_r,
                            &source_r,
                            &canvas_r,
                            &lv_r,
                            &pb_r,
                            &flags_r,
                            &sink,
                        )
                        .is_err()
                        {
                            break;
                        }
                    }
                    if !flags_r.stop.swap(true, Ordering::AcqRel) {
                        act::set_takeover_handler(None);
                        act::release_all_held_keys();
                        if let Some(lv) = lv_r.lock().unwrap().as_ref() {
                            lv.cancel("disconnect");
                        }
                        sink.emit_warning("ws_dropped", "Connection to engine closed.");
                        flags_r.set_phase_activity(&sink, "offline", "idle");
                    }
                })
                .context("spawning control reader thread")?
        };

        // 2. Audio sender thread: uses recv_timeout(100ms) so shutdown can never deadlock on idle SCStream mic.
        let audio_thread = {
            let flags_a = flags.clone();
            let writer_a = writer.clone();
            let rms_shared = self.warm_audio.mic_rms_bits.clone();
            std::thread::Builder::new()
                .name("control-audio".into())
                .spawn(move || {
                    while !flags_a.stop.load(Ordering::Acquire) {
                        match sound_rx.recv_timeout(Duration::from_millis(100)) {
                            Ok(piece) => {
                                let rms = compute_rms(&piece);
                                flags_a.mic_rms_bits.store(rms.to_bits(), Ordering::Relaxed);
                                rms_shared.store(rms.to_bits(), Ordering::Relaxed);
                                if flags_a.mic_muted.load(Ordering::Acquire) {
                                    continue;
                                }
                                if writer_a.send_msg(&ToEngine::Sound, &to_bytes(&piece)).is_err() {
                                    break;
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Timeout) => continue,
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                })
                .context("spawning control audio thread")?
        };

        // 3. Frame capture + metrics + 30 Hz audio-level telemetry thread.
        let capture_thread = {
            let flags_f = flags.clone();
            let writer_f = writer.clone();
            let dims_f = dims.clone();
            let canvas_f = canvas_holder.clone();
            let source_f = source.clone();
            let sink_f = self.sink.clone();
            let rms_shared = self.warm_audio.mic_rms_bits.clone();
            let pb_shared = self.warm_audio.playback.clone();
            let fps = cfg.fps.clamp(0.5, 30.0);
            std::thread::Builder::new()
                .name("control-capture".into())
                .spawn(move || {
                    let mut sender = Sender::default();
                    let mut next = 0.0f64;
                    let mut sent_any_frame = false;
                    let mut last_metrics = Instant::now();
                    let mut last_audio_emit = Instant::now();
                    let mut frames_in_win = 0usize;
                    let mut bytes_in_win = 0usize;
                    let mut squares_in_win: Vec<usize> = Vec::new();

                    while !flags_f.stop.load(Ordering::Acquire) {
                        // Safety watchdog runs unconditionally — even while paused!
                        if flags_f.actions_paused.load(Ordering::Acquire) && act::held_key_count() > 0 {
                            act::release_all_held_keys();
                        } else if act::maybe_release_stale_held_keys(Duration::from_secs(4)) {
                            sink_f.emit_warning("stale_keys_released", "Auto-released held keys after 4 s idle.");
                        }

                        // Emit 30 Hz speaker + mic audio levels for silky voice-reactive 3D Metal orb.
                        if last_audio_emit.elapsed() >= Duration::from_millis(33) {
                            let mic = if flags_f.mic_muted.load(Ordering::Acquire) {
                                0.0
                            } else {
                                f32::from_bits(rms_shared.load(Ordering::Relaxed))
                            };
                            let (v_lo, v_mi, v_hi) = pb_shared
                                .as_ref()
                                .map_or((0.0, 0.0, 0.0), |pb| pb.voice_levels());
                            sink_f.emit(json!({
                                "type": "audio_levels",
                                "mic": mic,
                                "voice_low": v_lo,
                                "voice_mid": v_mi,
                                "voice_high": v_hi,
                            }));
                            last_audio_emit = Instant::now();
                        }

                        if last_metrics.elapsed() >= Duration::from_millis(500) {
                            let dt = last_metrics.elapsed().as_secs_f64().max(0.001);
                            let med_sq = if squares_in_win.is_empty() {
                                0
                            } else {
                                squares_in_win.sort_unstable();
                                squares_in_win[squares_in_win.len() / 2]
                            };
                            let rms = f32::from_bits(rms_shared.load(Ordering::Relaxed));
                            sink_f.emit(json!({
                                "type": "metrics",
                                "fps": (frames_in_win as f64 / dt * 10.0).round() / 10.0,
                                "median_squares": med_sq,
                                "kb_per_s": (bytes_in_win as f64 / 1000.0 / dt * 10.0).round() / 10.0,
                                "mic_rms": rms,
                                "held_keys": act::held_key_count(),
                            }));
                            frames_in_win = 0;
                            bytes_in_win = 0;
                            squares_in_win.clear();
                            last_metrics = Instant::now();
                        }

                        let now = start.elapsed().as_secs_f64();
                        if now < next {
                            std::thread::sleep(Duration::from_secs_f64((next - now).min(0.02)));
                            continue;
                        }
                        let wait_ms = if sent_any_frame { 50 } else { 150 };
                        let captured = source_f
                            .newest(Duration::from_millis(wait_ms))
                            .or_else(|| if !sent_any_frame { source_f.capture_initial_frame() } else { None });
                        let Some((at, image, cap)) = captured else {
                            continue;
                        };
                        *dims_f.lock().unwrap() = ((image.width, image.height), cap);
                        if let Some(cv) = canvas_f.lock().unwrap().clone() {
                            let _ = cv.update_dims((image.width, image.height), cap, (width, height));
                        }
                        let app = if is_screen { act::active_app() } else { None };
                        let Ok(Some((message, pixels, update))) = sender.prepare_frame(at, &image, false, app) else {
                            continue;
                        };
                        let n_bytes = pixels.len();
                        if writer_f.send_msg(&message, &pixels).is_err() {
                            break;
                        }
                        sent_any_frame = true;
                        frames_in_win += 1;
                        bytes_in_win += n_bytes;
                        squares_in_win.push(update.squares.len());
                        next = start.elapsed().as_secs_f64() + 1.0 / fps;
                    }
                })
                .context("spawning control capture thread")?
        };

        self.session = Some(ActiveSession {
            writer,
            flags,
            screen: screen_arc,
            canvas: canvas_holder,
            local_voice: local_voice_shared,
            display: cfg.display,
            logical_size: (width, height),
            dims,
            start,
            capture_thread: Some(capture_thread),
            audio_thread: Some(audio_thread),
            reader_thread: Some(reader_thread),
        });
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_engine_out(
    out: Out,
    start: Instant,
    (width, height): (usize, usize),
    is_screen: bool,
    writer: &TransportWriter,
    dims: &SharedDims,
    source: &Arc<dyn Source + Send + Sync>,
    canvas: &Arc<Mutex<Option<Arc<CanvasOverlay>>>>,
    local_voice: &SharedLocalVoice,
    playback: &Option<Arc<PlaybackQueue>>,
    flags: &Arc<SharedFlags>,
    sink: &EventSink,
) -> Result<()> {
    let now = start.elapsed().as_secs_f64();
    let lv_opt = local_voice.lock().unwrap().clone();
    match out {
        Out::StopSound { epoch } => {
            if let Some(lv) = &lv_opt {
                lv.cancel("vad");
            } else if let Some(pb) = playback {
                pb.stop(epoch);
            }
            flags.set_activity(sink, "listening");
        }
        Out::Say(words) => {
            flags.set_activity(sink, "speaking");
            if let Some(lv) = &lv_opt {
                lv.on_say(&words);
            }
            sink.emit(json!({
                "type": "transcript",
                "role": "assistant_say",
                "text": words,
                "streaming": true,
                "at": now,
            }));
        }
        Out::Think(words) => {
            flags.set_activity(sink, "thinking");
            sink.emit(json!({
                "type": "transcript",
                "role": "assistant_think",
                "text": words,
                "streaming": true,
                "at": now,
            }));
        }
        Out::Word(word) => {
            flags.set_activity(sink, "listening");
            if let Some(lv) = &lv_opt {
                lv.cancel("word");
            }
            sink.emit(json!({
                "type": "transcript",
                "role": "user_heard",
                "text": word,
                "streaming": false,
                "at": now,
            }));
        }
        Out::End => {
            if let Some(lv) = &lv_opt {
                lv.on_end();
            }
            sink.emit(json!({ "type": "turn_end", "at": now }));
            if !flags.actions_paused.load(Ordering::Acquire) {
                flags.set_activity(sink, "listening");
            }
        }
        Out::Interject => {
            if let Some(lv) = &lv_opt {
                lv.on_interject();
            }
        }
        Out::Pause => {
            if let Some(lv) = &lv_opt {
                lv.on_pause();
            }
        }
        Out::Zoom { id, box_1000 } => {
            let (picture, capture) = *dims.lock().unwrap();
            let source_c = source.clone();
            let writer_c = writer.clone();
            let sink_c = sink.clone();
            std::thread::spawn(move || {
                match source_c.capture_native_zoom(box_1000, picture, capture) {
                    Some(Ok((img, exact_box))) => match encode_png(&img) {
                        Ok(png) => {
                            sink_c.emit(json!({
                                "type": "action",
                                "id": id,
                                "kind": "zoom",
                                "summary": format!("zoom {}×{} {:?}", img.width, img.height, exact_box),
                                "dry_run": false,
                                "status": "performed",
                            }));
                            let _ = writer_c.send_msg(
                                &ToEngine::ZoomImage { id, width: img.width, height: img.height, box_1000: exact_box },
                                &png,
                            );
                        }
                        Err(e) => {
                            let _ = writer_c.send_msg(
                                &ToEngine::Refused { id, why: format!("encode zoom PNG: {e:#}") },
                                &[],
                            );
                        }
                    },
                    Some(Err(e)) => {
                        let _ = writer_c.send_msg(&ToEngine::Refused { id, why: format!("{e:#}") }, &[]);
                    }
                    None => {
                        let _ = writer_c.send_msg(
                            &ToEngine::Refused { id, why: "native zoom unavailable on test source".into() },
                            &[],
                        );
                    }
                }
            });
        }
        Out::Act { id, action } => {
            let (picture, capture) = *dims.lock().unwrap();
            let summary = describe(&action, picture, capture, (width, height));
            let kind = action_kind(&action);

            // Emergency-stop pause check comes FIRST: refuses OS actions immediately.
            if flags.actions_paused.load(Ordering::Acquire) {
                sink.emit(json!({
                    "type": "action",
                    "id": id,
                    "kind": kind,
                    "summary": summary,
                    "dry_run": true,
                    "status": "refused",
                    "error": "paused by user",
                }));
                writer.send_msg(&ToEngine::Refused { id, why: "paused by user".into() }, &[])?;
                return Ok(());
            }

            match &action {
                Action::CanvasDraw(draw_spec) => {
                    let cv = canvas.lock().unwrap().clone();
                    if let Some(cv) = cv {
                        let _ = cv.update_dims(picture, capture, (width, height));
                        match cv.draw(draw_spec) {
                            Ok(output) => {
                                sink.emit(json!({
                                    "type": "action",
                                    "id": id,
                                    "kind": kind,
                                    "summary": summary,
                                    "dry_run": false,
                                    "status": "performed",
                                }));
                                let active_app = if is_screen { act::active_app() } else { None };
                                writer.send_msg(
                                    &ToEngine::Performed { id, at: start.elapsed().as_secs_f64(), active_app, output },
                                    &[],
                                )?;
                            }
                            Err(e) => {
                                let err = format!("{e:#}");
                                sink.emit(json!({
                                    "type": "action",
                                    "id": id,
                                    "kind": kind,
                                    "summary": summary,
                                    "dry_run": false,
                                    "status": "refused",
                                    "error": err,
                                }));
                                writer.send_msg(&ToEngine::Refused { id, why: format!("{e:#}") }, &[])?;
                            }
                        }
                    } else {
                        sink.emit(json!({
                            "type": "action",
                            "id": id,
                            "kind": kind,
                            "summary": summary,
                            "dry_run": true,
                            "status": "performed",
                        }));
                        let active_app = if is_screen { act::active_app() } else { None };
                        writer.send_msg(&ToEngine::Performed { id, at: now, active_app, output: None }, &[])?;
                    }
                }
                Action::Canvas(op_spec) => {
                    let cv = canvas.lock().unwrap().clone();
                    if let Some(cv) = cv {
                        let _ = cv.update_dims(picture, capture, (width, height));
                        match cv.exec(op_spec) {
                            Ok(output) => {
                                sink.emit(json!({
                                    "type": "action",
                                    "id": id,
                                    "kind": kind,
                                    "summary": summary,
                                    "dry_run": false,
                                    "status": "performed",
                                }));
                                let active_app = if is_screen { act::active_app() } else { None };
                                writer.send_msg(
                                    &ToEngine::Performed { id, at: start.elapsed().as_secs_f64(), active_app, output },
                                    &[],
                                )?;
                            }
                            Err(e) => {
                                let err = format!("{e:#}");
                                sink.emit(json!({
                                    "type": "action",
                                    "id": id,
                                    "kind": kind,
                                    "summary": summary,
                                    "dry_run": false,
                                    "status": "refused",
                                    "error": err,
                                }));
                                writer.send_msg(&ToEngine::Refused { id, why: format!("{e:#}") }, &[])?;
                            }
                        }
                    } else {
                        sink.emit(json!({
                            "type": "action",
                            "id": id,
                            "kind": kind,
                            "summary": summary,
                            "dry_run": true,
                            "status": "performed",
                        }));
                        let active_app = if is_screen { act::active_app() } else { None };
                        writer.send_msg(&ToEngine::Performed { id, at: now, active_app, output: None }, &[])?;
                    }
                }
                _ if flags.act_enabled.load(Ordering::Acquire) => {
                    if !act::has_access() {
                        flags.act_enabled.store(false, Ordering::SeqCst);
                        act::release_all_held_keys();
                        sink.emit_warning("permission_revoked", "Accessibility permission revoked — dropped to Observe mode.");
                        flags.emit_current(sink);
                        sink.emit(json!({
                            "type": "action",
                            "id": id,
                            "kind": kind,
                            "summary": summary,
                            "dry_run": true,
                            "status": "refused",
                            "error": "Accessibility permission revoked",
                        }));
                        writer.send_msg(&ToEngine::Refused { id, why: "Accessibility permission revoked".into() }, &[])?;
                        return Ok(());
                    }
                    flags.set_activity(sink, "acting");
                    let perf_res = act::perform(&action, picture, capture, (width, height));
                    if flags.actions_paused.load(Ordering::Acquire) {
                        act::release_all_held_keys();
                    }
                    match perf_res {
                        Ok(()) => {
                            sink.emit(json!({
                                "type": "action",
                                "id": id,
                                "kind": kind,
                                "summary": summary,
                                "dry_run": false,
                                "status": "performed",
                            }));
                            let active_app = if is_screen { act::active_app() } else { None };
                            writer.send_msg(
                                &ToEngine::Performed { id, at: start.elapsed().as_secs_f64(), active_app, output: None },
                                &[],
                            )?;
                        }
                        Err(e) => {
                            let err = format!("{e:#}");
                            sink.emit(json!({
                                "type": "action",
                                "id": id,
                                "kind": kind,
                                "summary": summary,
                                "dry_run": false,
                                "status": "refused",
                                "error": err,
                            }));
                            writer.send_msg(&ToEngine::Refused { id, why: format!("{e:#}") }, &[])?;
                        }
                    }
                    if !flags.actions_paused.load(Ordering::Acquire) {
                        flags.set_activity(sink, "listening");
                    }
                }
                _ => {
                    sink.emit(json!({
                        "type": "action",
                        "id": id,
                        "kind": kind,
                        "summary": summary,
                        "dry_run": true,
                        "status": "performed",
                    }));
                    let active_app = if is_screen { act::active_app() } else { None };
                    writer.send_msg(&ToEngine::Performed { id, at: now, active_app, output: None }, &[])?;
                }
            }
        }
        Out::Hello | Out::Quiet => {}
        other => {
            eprintln!("[control] unhandled engine output: {other:?}");
        }
    }
    Ok(())
}

fn action_kind(action: &Action) -> &'static str {
    match action {
        Action::Click(_) | Action::Double(_) | Action::Right(_) => "click",
        Action::Drag(_, _) => "drag",
        Action::Scroll(_, _) => "scroll",
        Action::Type(_) => "type",
        Action::Key(_) | Action::HoldKey(_, _) | Action::SetKeys(_) => "key",
        Action::Wait(_) => "wait",
        Action::Zoom(_) => "zoom",
        Action::CanvasDraw(_) => "canvas_draw",
        Action::Canvas(_) => "canvas",
    }
}

fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

/// Entry point for `mac-client --control-stdio`. Reads JSON lines on stdin until `shutdown` or EOF.
pub fn run() -> Result<()> {
    struct HeldKeysGuard;
    impl Drop for HeldKeysGuard {
        fn drop(&mut self) {
            act::release_all_held_keys();
        }
    }
    let _guard = HeldKeysGuard;

    let mut daemon = ControlDaemon::new(EventSink::stdout());
    daemon.emit_ready();

    let stdin = std::io::stdin();
    let mut line = String::new();
    let mut locked = stdin.lock();
    loop {
        line.clear();
        let n = locked.read_line(&mut line)?;
        if n == 0 {
            // Parent UI closed stdin (or crashed): clean teardown immediately.
            break;
        }
        if !daemon.handle_line(&line)? {
            break;
        }
    }
    daemon.shutdown_all();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::wire::{receive, send};
    use std::io::BufReader;
    use std::net::TcpListener;

    #[derive(Clone, Default)]
    struct MemOut(Arc<Mutex<Vec<u8>>>);

    impl Write for MemOut {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl MemOut {
        fn events(&self) -> Vec<Value> {
            let s = String::from_utf8(self.0.lock().unwrap().clone()).unwrap();
            s.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect()
        }
    }

    #[test]
    fn control_daemon_roundtrips_probe_connect_say_emergency_stop_and_disconnect() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (srv_tx, srv_rx) = mpsc::channel::<ToEngine>();

        let srv = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            send(&mut sock, &Out::Hello, &[]).unwrap();
            let mut r = BufReader::new(sock.try_clone().unwrap());
            let mut saw_typed = false;
            let mut saw_refused = false;
            while let Ok((msg, _)) = receive::<ToEngine>(&mut r) {
                match &msg {
                    ToEngine::Typed(t) if t == "ping ui" => {
                        saw_typed = true;
                        let _ = srv_tx.send(msg);
                        send(&mut sock, &Out::Say("pong from engine".into()), &[]).unwrap();
                        send(&mut sock, &Out::End, &[]).unwrap();
                        // Send a dry-run action first.
                        send(&mut sock, &Out::Act { id: 1, action: Action::Click((500, 500)) }, &[]).unwrap();
                    }
                    ToEngine::Performed { id: 1, .. } => {
                        let _ = srv_tx.send(msg);
                    }
                    ToEngine::Typed(t) if t == "trigger paused act" => {
                        let _ = srv_tx.send(msg);
                        send(&mut sock, &Out::Act { id: 2, action: Action::Click((100, 100)) }, &[]).unwrap();
                    }
                    ToEngine::Refused { id: 2, why } => {
                        assert_eq!(why, "paused by user");
                        saw_refused = true;
                        let _ = srv_tx.send(msg);
                        break;
                    }
                    _ => {}
                }
            }
            assert!(saw_typed && saw_refused);
        });

        let mem = MemOut::default();
        let mut daemon = ControlDaemon::new(EventSink::from_writer(Box::new(mem.clone())));
        daemon.emit_ready();
        assert!(daemon.handle_line(r#"{"cmd":"probe"}"#).unwrap());

        let connect_cmd = json!({
            "cmd": "connect",
            "url": format!("tcp://127.0.0.1:{port}"),
            "source": "test",
            "act": false,
            "canvas": false,
            "mic": false,
            "voice": "off",
        });
        assert!(daemon.handle_line(&connect_cmd.to_string()).unwrap());
        assert!(daemon.handle_line(r#"{"cmd":"say","text":"ping ui"}"#).unwrap());

        // Wait for server to observe `Performed { id: 1 }` from the dry-run click.
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut got_perf = false;
        while Instant::now() < deadline {
            if let Ok(ToEngine::Performed { id: 1, .. }) = srv_rx.recv_timeout(Duration::from_millis(50)) {
                got_perf = true;
                break;
            }
        }
        assert!(got_perf, "server should receive dry-run Performed for action #1");

        // Trigger Emergency Stop -> subsequent `Out::Act` MUST be refused with "paused by user".
        assert!(daemon.handle_line(r#"{"cmd":"emergency_stop"}"#).unwrap());
        assert!(daemon.handle_line(r#"{"cmd":"say","text":"trigger paused act"}"#).unwrap());

        let mut got_refused = false;
        let deadline2 = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline2 {
            if let Ok(ToEngine::Refused { id: 2, .. }) = srv_rx.recv_timeout(Duration::from_millis(50)) {
                got_refused = true;
                break;
            }
        }
        assert!(got_refused, "emergency_stop must cause action #2 to be refused");

        assert!(daemon.handle_line(r#"{"cmd":"disconnect","reason":"test"}"#).unwrap());
        assert!(!daemon.handle_line(r#"{"cmd":"shutdown"}"#).unwrap());
        srv.join().unwrap();

        let evs = mem.events();
        assert!(evs.iter().any(|e| e["type"] == "ready"));
        assert!(evs.iter().any(|e| e["type"] == "probe_result"));
        assert!(evs.iter().any(|e| e["type"] == "transcript" && e["role"] == "assistant_say" && e["text"] == "pong from engine"));
        assert!(evs.iter().any(|e| e["type"] == "state" && e["phase"] == "paused" && e["actions_paused"] == true));
        assert!(evs.iter().any(|e| e["type"] == "action" && e["id"] == 2 && e["status"] == "refused"));
    }
}
