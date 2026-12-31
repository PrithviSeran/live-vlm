//! Sends the screen and the user's words to the engine, and shows/speaks/executes what comes back.
//!
//! The screen is captured via ScreenCaptureKit, and only what differs from the picture the engine already has
//! is sent: see `engine::wire`. By default actions are logged dry-run; pass `--act` to execute OS mouse/keyboard
//! actions, `--canvas` for the transparent on-screen overlay, and `--voice pocket` for local Kyutai Pocket TTS MLX.
//!
//!     mac-client [--source test|busy|scroll|screen] [--sound mic|FILE.wav [--sound-at 2]] [--act] [--canvas]
//!                [--voice pocket|MODEL_OR_DIR [--speaker fantine]] [--speak] [--no-aec] [--record-audio FILE.wav]
//!                [--max-width 1280] [--fps 5] [--seconds N] [--port 7878] [--say "words"] [--stdin] [--counts FILE] [--display 0]
//!     mac-client --measure FILE [--samples FOLDER [--every 4]] [--source test|busy|scroll|screen] [--seconds N] [--fps 5] [--display 0]
//!
//! While it runs, a typed line is sent as words for the engine (disabled by default while `--act` is active unless
//! `--stdin` is passed, to avoid self-typing into a captured terminal).
//!
//! `--sound mic` sends what the microphone picks up, as it picks it up, alongside the screen. When combined with
//! `--voice` / `--speak` (unless `--no-aec` is set), CoreAudio `VoiceProcessingIO` provides hardware acoustic echo
//! cancellation so user speech barges in cleanly while Kyutai Pocket TTS is speaking.
//! `--sound FILE.wav` plays a sound file to the engine instead, as if it were being said now, starting `--sound-at`
//! seconds in: for trying things without a microphone. A line starting with "heard " sends a phrase as text, as if it
//! had been said in no time.
//!
//! `--counts FILE` writes one line per frame sent: the clock time, how many squares were sent, and how far an area
//! moved. A move is only a shorter way to bring the engine's copy up to date: the model is given squares alone. It holds numbers only. The run also ends early once `FILE.stop` exists.
//!
//! `--measure FILE` needs no engine. It tries the difference function on the screen by itself: see `measure`.

mod act;
mod canvas;
mod control;
mod local_tts;
mod measure;
mod play;
mod source;
mod transport;

use anyhow::{Context, Result, bail};
use canvas::CanvasOverlay;
use engine::action::Action;
use engine::patches::UNIT;
use engine::recorder::encode_png;
use engine::stream::Out;
use engine::hear::{CHUNK, RATE, to_bytes, wav};
use engine::wire::{Sender, ToEngine};
use local_tts::LocalVoice;
use play::{AudioIo, PlaybackQueue};
use source::{Made, Screen, Source, TestScreen};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};
use transport::{ConnectOptions, TransportWriter};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut kind, mut seconds, mut fps, mut port, mut say) = ("test".to_string(), f64::INFINITY, 5.0, 7878, None);
    let mut counts: Option<String> = None;
    let mut display = 0;
    let mut measure: Option<String> = None;
    let mut samples: Option<String> = None;
    let mut every = 4.0;
    let (mut sound, mut sound_at): (Option<String>, f64) = (None, 2.0);
    let mut execute = false;
    let mut allow_stdin = false;
    let mut enable_canvas = false;
    let mut speak = false;
    let mut no_aec = false;
    let mut max_width = 0usize;
    let mut local_voice_spec: Option<String> = None;
    let mut speaker = "fantine".to_string();
    let mut record_audio: Option<PathBuf> = None;
    let mut control_stdio = false;
    let mut url: Option<String> = None;
    let mut jwt: Option<String> = None;
    let mut spki_sha256: Option<String> = None;
    while let Some(a) = args.next() {
        if a == "--control-stdio" {
            control_stdio = true;
            continue;
        }
        if a == "--act" {
            execute = true;
            continue;
        }
        if a == "--stdin" {
            allow_stdin = true;
            continue;
        }
        if a == "--canvas" {
            enable_canvas = true;
            continue;
        }
        if a == "--speak" {
            speak = true;
            continue;
        }
        if a == "--no-aec" {
            no_aec = true;
            continue;
        }
        let value = args.next().with_context(|| format!("{a} needs a value"))?;
        match a.as_str() {
            "--source" => kind = value,
            "--seconds" => seconds = value.parse()?,
            "--fps" => fps = value.parse()?,
            "--port" => port = value.parse()?,
            "--say" => say = Some(value),
            "--counts" => counts = Some(value),
            "--display" => display = value.parse()?,
            "--measure" => measure = Some(value),
            "--samples" => samples = Some(value),
            "--every" => every = value.parse()?,
            "--sound" => sound = Some(value),
            "--sound-at" => sound_at = value.parse()?,
            "--max-width" => max_width = value.parse()?,
            "--voice" => {
                local_voice_spec = Some(value);
                speak = true;
            }
            "--speaker" => speaker = value,
            "--record-audio" => record_audio = Some(PathBuf::from(value)),
            "--url" => url = Some(value),
            "--jwt" => jwt = Some(value),
            "--spki-sha256" => spki_sha256 = Some(value),
            _ => bail!("unknown option {a}"),
        }
    }
    if control_stdio {
        return control::run();
    }
    let start = Instant::now();
    let (to_engine, sounds) = mpsc::channel::<Vec<f32>>();
    let microphone = sound.as_deref() == Some("mic");
    let use_vpio_aec = speak && microphone && !no_aec;
    if microphone && kind != "screen" && !use_vpio_aec {
        bail!("the microphone comes through the screen capture, so --sound mic needs --source screen (or pass --speak for CoreAudio VoiceProcessingIO)");
    }
    let file = match sound.as_deref() {
        Some(path) if !microphone => Some(wav(&std::fs::read(path).with_context(|| format!("reading {path}"))?)?),
        _ => None,
    };
    let audio_io = if speak {
        let io = AudioIo::start(use_vpio_aec.then(|| to_engine.clone()), record_audio.as_deref())?;
        println!(
            "audio playback enabled (24 kHz mono{}{})",
            if use_vpio_aec { ", CoreAudio VoiceProcessingIO hardware AEC + mic" } else { "" },
            record_audio.as_ref().map(|p| format!(", recording speaker WAV to {}", p.display())).unwrap_or_default()
        );
        Some(io)
    } else {
        None
    };
    let playback = audio_io.as_ref().map(|io| io.queue());
    let local_voice = match (&local_voice_spec, &playback) {
        (Some(spec), Some(pb)) => {
            let t0 = Instant::now();
            let lv = LocalVoice::start(spec, &speaker, pb.clone())?;
            println!(
                "local {} voice ready in {:.2} s (speaker={speaker}, model={spec})",
                lv.backend_name(),
                t0.elapsed().as_secs_f64(),
            );
            Some(Arc::new(lv))
        }
        _ => None,
    };
    let sc_mic = (microphone && !use_vpio_aec).then(|| to_engine.clone());
    let source: Arc<dyn Source + Send + Sync> = match kind.as_str() {
        "test" => Arc::new(TestScreen::start(start, Made::Quiet)),
        "busy" => Arc::new(TestScreen::start(start, Made::Busy)),
        "scroll" => Arc::new(TestScreen::start(start, Made::Scroll)),
        "screen" => Arc::new(Screen::start_with_fps(start, display, max_width, fps, sc_mic)?),
        other => bail!("unknown source {other}"),
    };
    if let Some(file) = measure {
        return measure::run(source.as_ref(), UNIT, seconds, fps, &file, samples.as_deref().map(|folder| (folder, every)), start);
    }
    if execute {
        act::check_access()?;
    }
    struct HeldKeysGuard;
    impl Drop for HeldKeysGuard {
        fn drop(&mut self) {
            act::release_all_held_keys();
        }
    }
    let _held_keys_guard = HeldKeysGuard;
    let connect_opts = ConnectOptions {
        url: url.unwrap_or_else(|| format!("tcp://127.0.0.1:{port}")),
        jwt,
        spki_sha256,
        connect_timeout: Duration::from_secs(15),
    };
    let (writer, mut incoming) = transport::connect(&connect_opts).context("the engine is not running")?;
    let (width, height) = source.size();
    let cap_init = source.capture_size();
    println!(
        "screen of {width} x {height} points (capture {} x {}); {}",
        cap_init.0,
        cap_init.1,
        if execute { "LIVE CONTROL ENABLED (--act): actions will be performed!" } else { "actions are logged, not performed (pass --act for real mouse/keyboard control)" }
    );

    let line = Line {
        writer: writer.clone(),
        open: Mutex::new(""),
        start,
        dims: Mutex::new(((cap_init.0.next_multiple_of(UNIT), cap_init.1.next_multiple_of(UNIT)), cap_init)),
        execute,
        is_screen: kind == "screen",
        source: source.clone(),
        playback,
        local_voice,
        canvas: Mutex::new(None),
        last_quiet: AtomicBool::new(false),
    };
    let line = Arc::new(line);
    if enable_canvas {
        let l = line.clone();
        let overlay = CanvasOverlay::start(display, false, start, move |at, id, event, data| {
            println!("[{at:7.2}] [canvas event #{id} {event}]: {data}");
            if let Some(lv) = &l.local_voice {
                lv.clear_dup_guard();
            }
            let _ = l.writer.send_priority_msg(&ToEngine::CanvasEvent { at, id, event, data }, &[]);
        })?;
        let (pic, cap) = *line.dims.lock().unwrap();
        let _ = overlay.update_dims(pic, cap, (width, height));
        *line.canvas.lock().unwrap() = Some(Arc::new(overlay));
        println!("transparent on-screen canvas overlay enabled (--canvas, display {display})");
    }
    // The engine says when it is ready, which may be a while if it is busy with someone else. It keeps its own clock:
    // this says what ours shows, so that it can tell when our pictures were taken.
    if incoming.recv_msg::<Out>()?.0 != Out::Hello {
        bail!("the engine did not start by saying it is ready");
    }
    if line.local_voice.is_some() {
        line.writer.send_priority_msg(&ToEngine::VoiceMode { enabled: true }, &[])?;
    }
    if enable_canvas {
        line.writer.send_priority_msg(&ToEngine::CanvasMode { enabled: true }, &[])?;
    }
    if line.is_screen {
        line.writer.send_priority_msg(&ToEngine::NativeZoom { enabled: true }, &[])?;
    }
    line.writer.send_priority_msg(&ToEngine::Clock { at: line.now() }, &[])?;

    let disconnected = Arc::new(AtomicBool::new(false));
    let l = line.clone();
    let disc = disconnected.clone();
    std::thread::spawn(move || {
        while let Ok((out, _payload)) = incoming.recv_msg::<Out>() {
            if l.act(out, width, height).is_err() {
                break;
            }
        }
        eprintln!("\n[mac-client] disconnected from engine");
        disc.store(true, Ordering::Release);
    });
    if !execute || allow_stdin {
        let l = line.clone();
        std::thread::spawn(move || {
            for text in std::io::stdin().lock().lines().map_while(|t| t.ok()).filter(|t| !t.trim().is_empty()) {
                if l.say(text.trim()).is_err() {
                    break;
                }
            }
        });
    } else {
        println!("terminal stdin chat disabled while --act is active (pass --stdin to enable) to prevent self-typing");
    }

    if let Some(words) = say {
        line.say(&words)?;
    }
    // Passively log physical mouse/keyboard takeovers to the engine trace for debugging.
    if kind == "screen" {
        let l = line.clone();
        act::spawn_takeover_monitor(start, move |at, input_kind| {
            let _ = l.writer.send_priority_msg(&ToEngine::UserInput { at, kind: input_kind.into() }, &[]);
        });
    }
    // Coalesce mic audio to 1920-sample (80 ms) STT chunks and send on the priority lane so speech
    // jumps ahead of queued PNG frames and never triggers a 100 Hz packet storm.
    let l = line.clone();
    std::thread::spawn(move || {
        let mut coal = Vec::with_capacity(CHUNK * 2);
        'audio: for piece in sounds {
            coal.extend_from_slice(&piece);
            while coal.len() >= CHUNK {
                let res = l.writer.send_priority_msg(&ToEngine::Sound, &to_bytes(&coal[..CHUNK]));
                coal.drain(..CHUNK);
                if res.is_err() {
                    break 'audio;
                }
            }
        }
    });
    if let Some(file) = file {
        // As a microphone would give it: quiet, then the file at the speed it was spoken, then quiet again.
        println!("playing {:.1} s of sound to the engine from {sound_at} s on", file.len() as f64 / RATE as f64);
        std::thread::spawn(move || {
            let begins = (sound_at * RATE as f64) as usize / CHUNK * CHUNK;
            for n in 0.. {
                let due = Duration::from_secs_f64((n + 1) as f64 * CHUNK as f64 / RATE as f64);
                std::thread::sleep(due.saturating_sub(start.elapsed()));
                let mut piece = vec![0.0; CHUNK];
                if let Some(from) = (n * CHUNK).checked_sub(begins).filter(|&from| from < file.len()) {
                    let part = &file[from..file.len().min(from + CHUNK)];
                    piece[..part.len()].copy_from_slice(part);
                }
                if to_engine.send(piece).is_err() {
                    break;
                }
            }
        });
    }
    let mut sender = Sender::default();
    let (mut bytes, mut packing, mut squares, mut moves) = (0, vec![], vec![], 0);
    let (mut first, mut next) = (None, 0.0);
    let began = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs_f64();
    let mut log = match &counts {
        Some(path) => Some(std::io::BufWriter::new(std::fs::File::create(path)?)),
        None => None,
    };
    let stop = counts.as_ref().map(|c| std::path::PathBuf::from(format!("{c}.stop")));
    while !disconnected.load(Ordering::Acquire)
        && start.elapsed().as_secs_f64() < seconds
        && !stop.as_ref().is_some_and(|s| s.exists())
    {
        if execute && act::maybe_release_stale_held_keys(Duration::from_secs(4)) {
            println!("[{:7.2}] [watchdog] auto-released stale held keys after 4 s idle", start.elapsed().as_secs_f64());
        }
        let now = start.elapsed().as_secs_f64();
        if now < next {
            std::thread::sleep(Duration::from_secs_f64(next - now));
        }
        // Whatever piled up while sending the last frame is already gone: the source only keeps the newest.
        let Some((at, image, cap)) = source.newest(Duration::from_millis(50)) else { continue };
        *line.dims.lock().unwrap() = ((image.width, image.height), cap);
        if let Some(cv) = line.canvas.lock().unwrap().clone() {
            let _ = cv.update_dims((image.width, image.height), cap, (width, height));
        }
        let t = Instant::now();
        // Diff + PNG encode runs unlocked so 80 ms mic packets never stall on the TCP mutex.
        let app = if kind == "screen" { act::active_app() } else { None };
        let Some((message, pixels, update)) = sender.prepare_frame(at, &image, false, app)? else { continue };
        let size = pixels.len();
        line.writer.send_msg(&message, &pixels)?;
        next = start.elapsed().as_secs_f64() + 1.0 / fps;
        // The first frame is the whole screen, and is reported by itself.
        if first.is_none() {
            first = Some((update.squares.len(), size, at));
            continue;
        }
        packing.push(t.elapsed().as_secs_f64() * 1000.0);
        bytes += size;
        squares.push(update.squares.len());
        moves += update.moved.is_some() as usize;
        if let Some(log) = &mut log {
            let by = update.moved.as_ref().map_or((0, 0), |m| (m.dx, m.dy));
            writeln!(log, "{:.3} frame {} {},{}", began + at, update.squares.len(), by.0, by.1)?;
        }
    }
    writer.shutdown();
    let Some((whole, size, began)) = first else {
        println!("no picture of the screen arrived");
        return Ok(());
    };
    println!("\nthe first frame was the whole screen: {whole} squares, {:.0} KB", size as f64 / 1000.0);
    if squares.is_empty() {
        return Ok(());
    }
    let lasted = start.elapsed().as_secs_f64() - began;
    packing.sort_by(f64::total_cmp);
    squares.sort_unstable();
    let (n, sum) = (squares.len(), squares.iter().sum::<usize>());
    println!(
        "then {n} frames in {lasted:.0} s, each only what had changed: median {} squares, 90% {}, most {}; {:.0} KB each on average; {moves} of them sent an area as moved, which the engine carries out on its copy and the model never hears of",
        squares[n / 2], squares[n * 9 / 10], squares[n - 1], bytes as f64 / 1000.0 / n as f64
    );
    println!(
        "that is {:.0} squares a second, where the whole screen every time would be {:.0}; choosing, compressing and sending took {:.1} ms, 90% {:.1} ms",
        sum as f64 / lasted, (whole * n) as f64 / lasted, packing[n / 2], packing[n * 9 / 10]
    );
    Ok(())
}

/// The connection, and what is being shown of the model's turn.
struct Line {
    writer: TransportWriter,
    /// The line being printed as the model writes it: its words, its thinking, or none.
    open: Mutex<&'static str>,
    start: Instant,
    /// Atomic `(picture, capture)` dimensions in pixels (padded picture size + active capture size) so mouse clicks
    /// never read mismatched dimensions across a display resize.
    dims: Mutex<((usize, usize), (usize, usize))>,
    execute: bool,
    is_screen: bool,
    source: Arc<dyn Source + Send + Sync>,
    playback: Option<Arc<PlaybackQueue>>,
    local_voice: Option<Arc<LocalVoice>>,
    canvas: Mutex<Option<Arc<CanvasOverlay>>>,
    /// Suppresses consecutive `(it looked and had nothing to say)` lines so printing to a captured Terminal window
    /// cannot feed back into ScreenCaptureKit as a self-sustaining loop.
    last_quiet: AtomicBool,
}

impl Line {
    fn now(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    fn say(&self, text: &str) -> Result<()> {
        if let Some(lv) = &self.local_voice {
            lv.cancel("typed");
        }
        let message = match text.strip_prefix("heard ") {
            Some(w) => ToEngine::Heard(w.into()),
            None => ToEngine::Typed(text.into()),
        };
        self.writer.send_priority_msg(&message, &[])
    }

    /// Shows what the model writes as it writes it, and answers for each action. Nothing here judges anything: what
    /// the user's words mean is the model's to decide.
    fn act(&self, out: Out, width: usize, height: usize) -> Result<()> {
        if let Out::StopSound { epoch } = out {
            if let Some(lv) = &self.local_voice {
                lv.cancel("vad");
            } else if let Some(q) = &self.playback {
                q.stop(epoch);
            }
            return Ok(());
        }
        let now = self.now();
        let mut open = self.open.lock().unwrap();
        // Words and thinking come a piece at a time, and stay on one line until something else happens.
        let mut show = |kind: &'static str, text: &str| {
            if *open != kind {
                print!("{}[{now:7.2}] {kind}{text}", if open.is_empty() { "" } else { "\n" });
            } else {
                print!("{text}");
            }
            *open = kind;
            let _ = std::io::stdout().flush();
        };
        match &out {
            Out::Say(words) => {
                self.last_quiet.store(false, Ordering::Relaxed);
                if let Some(lv) = &self.local_voice {
                    lv.on_say(words);
                }
                show("says: ", words);
                return Ok(());
            }
            Out::Think(words) => {
                self.last_quiet.store(false, Ordering::Relaxed);
                show("thinks: ", words);
                return Ok(());
            }
            _ => {}
        }
        if !matches!(out, Out::Quiet | Out::Hello) {
            self.last_quiet.store(false, Ordering::Relaxed);
        }
        if !std::mem::take(&mut *open).is_empty() {
            println!();
        }
        match out {
            Out::Zoom { id, box_1000 } => {
                if let Some(lv) = &self.local_voice {
                    lv.flush_pending();
                }
                // Run SCScreenshotManager off the reader thread so barge-in `Out::StopSound` / `Out::Word` never stall.
                let (picture, capture) = *self.dims.lock().unwrap();
                let source = self.source.clone();
                let writer = self.writer.clone();
                std::thread::spawn(move || {
                    match source.capture_native_zoom(box_1000, picture, capture) {
                        Some(Ok((img, exact_box))) => match encode_png(&img) {
                            Ok(png) => {
                                println!(
                                    "[{now:7.2}] ZOOM (native Retina): {}x{} for {:?}",
                                    img.width, img.height, exact_box
                                );
                                let _ = writer.send_msg(
                                    &ToEngine::ZoomImage { id, width: img.width, height: img.height, box_1000: exact_box },
                                    &png,
                                );
                            }
                            Err(e) => {
                                let _ = writer.send_msg(&ToEngine::Refused { id, why: format!("encode zoom PNG: {e:#}") }, &[]);
                            }
                        },
                        Some(Err(e)) => {
                            println!("[{now:7.2}] ZOOM native capture failed (engine fallback): {e:#}");
                            let _ = writer.send_msg(&ToEngine::Refused { id, why: format!("{e:#}") }, &[]);
                        }
                        None => {
                            let _ = writer.send_msg(&ToEngine::Refused { id, why: "native zoom unavailable on test source".into() }, &[]);
                        }
                    }
                });
            }
            Out::Act { id, action } => {
                if let Some(lv) = &self.local_voice {
                    lv.flush_pending();
                }
                let (picture, capture) = *self.dims.lock().unwrap();
                match &action {
                    Action::CanvasDraw(draw_spec) => {
                        let cv = self.canvas.lock().unwrap().clone();
                        if let Some(cv) = cv {
                            println!("[{now:7.2}] CANVAS: {}", describe(&action, picture, capture, (width, height)));
                            let _ = cv.update_dims(picture, capture, (width, height));
                            match cv.draw(draw_spec) {
                                Ok(output) => {
                                    let active_app = if self.is_screen { act::active_app() } else { None };
                                    self.writer.send_msg(&ToEngine::Performed { id, at: self.now(), active_app, output }, &[])?;
                                }
                                Err(e) => {
                                    println!("[{now:7.2}] CANVAS FAILED: {e:#}");
                                    self.writer.send_msg(&ToEngine::Refused { id, why: format!("{e:#}") }, &[])?;
                                }
                            }
                        } else {
                            println!("[{now:7.2}] would {} (pass --canvas to enable overlay)", describe(&action, picture, capture, (width, height)));
                            let active_app = if self.is_screen { act::active_app() } else { None };
                            self.writer.send_msg(&ToEngine::Performed { id, at: now, active_app, output: None }, &[])?;
                        }
                    }
                    Action::Canvas(op_spec) => {
                        let cv = self.canvas.lock().unwrap().clone();
                        if let Some(cv) = cv {
                            println!("[{now:7.2}] CANVAS: {}", describe(&action, picture, capture, (width, height)));
                            let _ = cv.update_dims(picture, capture, (width, height));
                            match cv.exec(op_spec) {
                                Ok(output) => {
                                    let active_app = if self.is_screen { act::active_app() } else { None };
                                    self.writer.send_msg(&ToEngine::Performed { id, at: self.now(), active_app, output }, &[])?;
                                }
                                Err(e) => {
                                    println!("[{now:7.2}] CANVAS FAILED: {e:#}");
                                    self.writer.send_msg(&ToEngine::Refused { id, why: format!("{e:#}") }, &[])?;
                                }
                            }
                        } else {
                            println!("[{now:7.2}] would {} (pass --canvas to enable overlay)", describe(&action, picture, capture, (width, height)));
                            let active_app = if self.is_screen { act::active_app() } else { None };
                            self.writer.send_msg(&ToEngine::Performed { id, at: now, active_app, output: None }, &[])?;
                        }
                    }
                    _ if self.execute => {
                        println!("[{now:7.2}] ACT: {}", describe(&action, picture, capture, (width, height)));
                        match act::perform(&action, picture, capture, (width, height)) {
                            Ok(()) => {
                                let active_app = if self.is_screen { act::active_app() } else { None };
                                self.writer.send_msg(&ToEngine::Performed { id, at: self.now(), active_app, output: None }, &[])?;
                            }
                            Err(e) => {
                                println!("[{now:7.2}] ACT FAILED: {e:#}");
                                self.writer.send_msg(&ToEngine::Refused { id, why: format!("{e:#}") }, &[])?;
                            }
                        }
                    }
                    _ => {
                        println!("[{now:7.2}] would {}", describe(&action, picture, capture, (width, height)));
                        let active_app = if self.is_screen { act::active_app() } else { None };
                        self.writer.send_msg(&ToEngine::Performed { id, at: now, active_app, output: None }, &[])?;
                    }
                }
            }
            // The engine made out a word. It is shown, and what it means is left to the model.
            Out::Word(word) => {
                if let Some(lv) = &self.local_voice {
                    lv.cancel("word");
                }
                println!("[{now:7.2}] heard: {word}");
            }
            Out::End => {
                if let Some(lv) = &self.local_voice {
                    lv.on_end();
                }
            }
            Out::Interject => {
                if let Some(lv) = &self.local_voice {
                    lv.on_interject();
                }
                println!("[{now:7.2}] [proactive interjection]");
            }
            Out::Pause => {
                if let Some(lv) = &self.local_voice {
                    lv.on_pause();
                }
            }
            Out::Hello => {}
            Out::Quiet => {
                if !self.last_quiet.swap(true, Ordering::Relaxed) {
                    println!("[{now:7.2}] (it looked and had nothing to say)");
                }
            }
            other => println!("[{now:7.2}] {other:?}"),
        }
        Ok(())
    }
}

/// In screen points, as a real client would use them. The model's positions are shares of the padded picture it was
/// sent, scaled from the active capture dimensions onto the display's logical points.
pub(crate) fn describe(action: &Action, picture: (usize, usize), capture: (usize, usize), logical: (usize, usize)) -> String {
    let at = |p: &(u16, u16)| {
        let (x, y) = act::map_point(*p, picture, capture, logical);
        format!("{:.0}, {:.0}", x, y)
    };
    match action {
        Action::Click(p) => format!("click at {}", at(p)),
        Action::Double(p) => format!("double-click at {}", at(p)),
        Action::Right(p) => format!("right-click at {}", at(p)),
        Action::Drag(a, b) => format!("drag from {} to {}", at(a), at(b)),
        Action::Scroll(p, n) => format!("scroll {n} at {}", at(p)),
        Action::Type(t) => format!("type {t:?}"),
        Action::Key(k) => format!("press {}", k.join("+")),
        Action::HoldKey(k, ms) => format!("hold {} for {ms}ms", k.join("+")),
        Action::SetKeys(k) => {
            if k.is_empty() {
                "release all held keys".into()
            } else {
                format!("hold keys {} (non-blocking)", k.join("+"))
            }
        }
        Action::Wait(ms) => format!("wait {ms}ms"),
        Action::Zoom([x0, y0, x1, y1]) => format!("zoom [{x0}, {y0}, {x1}, {y1}]"),
        Action::CanvasDraw(d) => d.id.as_deref().map_or_else(
            || format!("canvas_draw {}", d.shape),
            |id| format!("canvas_draw {} #{id}", d.shape),
        ),
        Action::Canvas(c) => c.id.as_deref().map_or_else(
            || format!("canvas {}", c.action),
            |id| format!("canvas {} #{id}", c.action),
        ),
    }
}
