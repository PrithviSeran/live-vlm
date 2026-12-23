//! The engine as a program: it waits for a client, takes the screen and the user's words from it, and sends back
//! what the model says and does, as it writes it.
//!
//!     engine [--speed 1.0] [--ears DIR] [--answers CASES [--once]] [--record FOLDER] [--port 7878]
//!     engine --model DIR [--ears DIR] [--device cuda] [--dtype bf16] [--max-thought 2048] [--record FOLDER] [--port 7878]
//!     engine replay FOLDER
//!
//! Without `--model` it runs a stand-in: scripted answers at assumed speeds. With `--answers` the stand-in knows the
//! cases in that folder and gets them right, taking each client in turn to play the next case: see the `play`
//! program. With `--model` the model in that folder stays loaded. Either way each client that connects starts a new
//! conversation, and with the real model everything it is given and writes is printed here as it happens.
//!
//! With `--ears` the speech model in that folder is loaded too, and sound the client sends from its microphone is
//! turned into words here, while it is being spoken. Each word goes to the model the moment it is made out.
//!
//! It listens on this machine only. To reach it from another one, forward the port over SSH:
//!
//!     ssh -N -L 7878:127.0.0.1:7878 root@HOST -p PORT

use anyhow::{Context, Result, bail};
use engine::config::Config;
use engine::model::Model;
use engine::ops::default_ops;
use engine::prompt::{self, PromptMode};
use engine::recorder::{Recorder, replay};
use engine::standin::{Real, Script, Scripted, Speeds};
use engine::meter::Meter;
use engine::stream::{Event, Frame, FrameMode, Hold, Mind, Out, Part, Settings, Stream, ThinkMode, Timing};
use engine::tokenizer::Tokenizer;
use engine::vision::{Image, Vision};
use engine::weights::{Weights, place};
use engine::hear::Ears;
use engine::wire::{Arrived, Receiver, send};
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut speed, mut record, mut port, mut again) = (1.0, None, 7878, None);
    let (mut model, mut device, mut dtype) = (None, "cpu".to_string(), "f32".to_string());
    let (mut ears, mut answers, mut once, mut live, mut regions) = (None, None, false, false, false);
    let (mut max_thought, mut diff_threshold, mut compact_idle, mut compact_hard, mut think) = (None, None, None, None, None);
    while let Some(a) = args.next() {
        if a == "--once" {
            once = true;
            continue;
        }
        if a == "--regions" {
            regions = true;
            continue;
        }
        if a == "--live" {
            live = true;
            continue;
        }
        let mut value = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--speed" => speed = value()?.parse()?,
            "--record" => record = Some(PathBuf::from(value()?)),
            "--port" => port = value()?.parse()?,
            "replay" => again = Some(PathBuf::from(value()?)),
            "--model" => model = Some(PathBuf::from(value()?)),
            "--ears" => ears = Some(PathBuf::from(value()?)),
            "--answers" => answers = Some(PathBuf::from(value()?)),
            "--device" => device = value()?,
            "--dtype" => dtype = value()?,
            "--max-thought" => max_thought = Some(value()?.parse()?),
            "--diff-threshold" => diff_threshold = Some(value()?.parse()?),
            "--compact-idle" => compact_idle = Some(value()?.parse()?),
            "--compact-hard" => compact_hard = Some(value()?.parse()?),
            "--think" => think = Some(parse_think(&value()?)?),
            _ => bail!("unknown option {a}"),
        }
    }
    let mut set = if live { Settings::default().with_live() } else { Settings::default() };
    if regions {
        set.frame_mode = FrameMode::Regions;
    }
    if let Some(v) = max_thought {
        set.max_thought = v;
    }
    if let Some(v) = diff_threshold {
        set.diff_threshold = v;
    }
    if let Some(v) = compact_idle {
        set.compact_idle_tokens = v;
    }
    if let Some(v) = compact_hard {
        set.compact_hard_tokens = v;
    }
    if let Some(v) = think {
        set.think_mode = v;
    }
    let tok = Arc::new(Tokenizer::load(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/qwen4"))?);
    if let Some(folder) = again {
        let pmode = if set.frame_mode == FrameMode::Regions { PromptMode::RegionsLocal } else { PromptMode::Squares };
        let effort = if set.think_mode == ThinkMode::Off { prompt::EFFORT_OFF } else { prompt::EFFORT };
        let system = prompt::tokens_with_effort(&tok, pmode, effort);
        println!("identical: {} log lines", replay(&folder, tok.clone(), &system, set)?);
        return Ok(());
    }

    let listener = TcpListener::bind(("127.0.0.1", port))?;
    let ears = ears.map(|folder| listen(&folder, &device)).transpose()?;
    let Some(dir) = model else {
        // With `--answers`, each client in turn is taken to play the next case in that folder, and the stand-in gets
        // it right. That tries everything round the model, end to end, with nothing left to chance.
        let cases = answers.as_deref().map(engine::behave::load).transpose()?;
        let speeds = Speeds::TARGET.times(speed);
        println!("stand-in model at {speed} x the target speed, waiting on port {port}");
        for visit in 1.. {
            let known: Script = match &cases {
                Some(cases) => {
                    let (case, screens) = &cases[(visit - 1) % cases.len()];
                    engine::behave::knows(case, screens)
                }
                None => Box::new(script),
            };
            let recorder = record.as_deref().map(|p| Recorder::folder(&p.join(visit.to_string()))).transpose()?;
            let wait = Box::new(|s: f64| std::thread::sleep(Duration::from_secs_f64(s)));
            let mind = Scripted::new(tok.clone(), known, speeds, wait)?;
            if let Err(e) = serve(mind, tok.clone(), set.clone(), recorder, &listener, Some(speeds), ears.as_ref()) {
                println!("\nthat session ended with an error: {e:#}");
            }
            if once {
                break;
            }
        }
        return Ok(());
    };
    let loading = Instant::now();
    let (device, dtype) = place(&device, &dtype)?;
    let config = Config::load(&dir)?;
    let weights = Weights::open(&dir, &device, dtype)?;
    let (model, vision) = (Arc::new(Model::load(&config, &weights, default_ops(&device))?), Arc::new(Vision::load(&config, &weights)?));
    println!("{} loaded in {:.0} s, {dtype:?} on {device:?}", dir.display(), loading.elapsed().as_secs_f64());
    // The model stays loaded. Each client that connects gets a conversation of its own, from the start.
    for visit in 1.. {
        println!("\nwaiting on port {port}");
        let inner = engine::behave::real(&model, &vision, config.image_token_id)?;
        let mind = Shown { inner, tok: tok.clone(), vocab: config.text_config.vocab_size as u32, encode: (0, 0.0), read: (0, 0.0), wrote: (0, 0.0) };
        let recorder = record.as_deref().map(|p| Recorder::folder(&p.join(visit.to_string()))).transpose()?;
        if let Err(e) = serve(mind, tok.clone(), set.clone(), recorder, &listener, None, ears.as_ref()) {
            println!("\nthat session ended with an error: {e:#}");
        }
    }
    Ok(())
}

/// The real model, with everything it is given and writes printed as it happens, and the time each took.
struct Shown {
    inner: Real,
    tok: Arc<Tokenizer>,
    vocab: u32,
    /// Squares encoded, tokens read and tokens written so far, each with the seconds they took.
    encode: (usize, f64),
    read: (usize, f64),
    wrote: (usize, f64),
}

impl Mind for Shown {
    type Mark = <Real as Mind>::Mark;
    type Picture = <Real as Mind>::Picture;

    fn encode(&mut self, image: &Image, squares: &[usize]) -> Result<Self::Picture> {
        let start = Instant::now();
        let picture = self.inner.encode(image, squares)?;
        self.inner.sync_picture(&picture)?;
        let took = start.elapsed().as_secs_f64();
        self.encode = (self.encode.0 + squares.len(), self.encode.1 + took);
        print!("\n[{} squares, encoded in {:.0} ms] ", squares.len(), took * 1000.0);
        Ok(picture)
    }

    fn encode_full(&mut self, image: &Image) -> Result<Self::Picture> {
        let start = Instant::now();
        let picture = self.inner.encode_full(image)?;
        self.inner.sync_picture(&picture)?;
        let took = start.elapsed().as_secs_f64();
        let n = (image.width / engine::patches::UNIT) * (image.height / engine::patches::UNIT);
        self.encode = (self.encode.0 + n, self.encode.1 + took);
        print!("\n[{} squares crop, encoded in {:.0} ms] ", n, took * 1000.0);
        Ok(picture)
    }

    fn sync_picture(&self, picture: &Self::Picture) -> Result<()> {
        self.inner.sync_picture(picture)
    }

    fn read(&mut self, parts: &[Part<Self::Picture>]) -> Result<()> {
        // The tiny model, used only to try this program, knows 1,000 tokens: fold what it is given into that range.
        let vocab = self.vocab;
        let fold = |t: u32| if t < vocab { t } else { 2 + t % (vocab - 100) };
        let mut tokens = 0;
        let given: Vec<Part<Self::Picture>> = parts
            .iter()
            .map(|p| match p {
                Part::Text(ids) => {
                    tokens += ids.len();
                    // The instructions are long and always the same.
                    let text = self.tok.decode(ids);
                    print!("{}", if ids.len() > 150 { format!("[{} tokens of instructions]\n", ids.len()) } else { text });
                    Part::Text(ids.iter().map(|&t| fold(t)).collect())
                }
                Part::Picture(e) => Part::Picture(*e),
            })
            .collect();
        let start = Instant::now();
        self.inner.read(&given)?;
        let took = start.elapsed().as_secs_f64();
        if given.iter().any(|p| matches!(p, Part::Picture(_))) {
            print!(" [read in {:.0} ms] ", took * 1000.0);
        }
        self.read = (self.read.0 + tokens, self.read.1 + took);
        std::io::stdout().flush()?;
        Ok(())
    }

    fn write(&mut self) -> Result<u32> {
        let start = Instant::now();
        let t = self.inner.write()?;
        self.wrote = (self.wrote.0 + 1, self.wrote.1 + start.elapsed().as_secs_f64());
        print!("{}", self.tok.decode(&[t]));
        std::io::stdout().flush()?;
        Ok(t)
    }

    fn chance(&mut self, token: u32) -> Result<f32> {
        let chance = self.inner.chance(token)?;
        print!(" [{:.0}% for ending here] ", chance * 100.0);
        Ok(chance)
    }

    fn mark(&mut self) -> Self::Mark {
        self.inner.mark()
    }

    fn back(&mut self, to: Self::Mark) -> Result<()> {
        print!(" [taken back] ");
        self.inner.back(to)
    }

    fn context_tokens(&self) -> usize {
        self.inner.context_tokens()
    }

    fn set_base(&mut self) -> Result<()> {
        self.inner.set_base()
    }

    fn restart(&mut self) -> Result<()> {
        let before = self.inner.context_tokens();
        self.inner.restart()?;
        let after = self.inner.context_tokens();
        print!("\n[context compacted: {before} -> {after} tokens]\n");
        std::io::stdout().flush()?;
        Ok(())
    }
}

impl Drop for Shown {
    fn drop(&mut self) {
        let rate = |(n, s): (usize, f64)| n as f64 / s.max(1e-9);
        println!("\nthe model: {} squares encoded at {:.0} a second, {} tokens of text read, {} tokens written at {:.1} a second", self.encode.0, rate(self.encode), self.read.0, self.wrote.0, rate(self.wrote));
    }
}

/// Work for the ears.
enum Sound {
    /// A client has connected. What is heard from now on is theirs: words go to their conversation, and straight back
    /// to them as well.
    Client { events: mpsc::Sender<Event>, back: Arc<Mutex<TcpStream>>, start: Instant },
    Heard(Vec<f32>),
}

/// Loads the speech model and starts it listening, by itself: it never waits for Qwen, and Qwen never waits for it.
/// A word is sent back to the client as soon as it is made out, so the user can see they were heard even while Qwen
/// is in the middle of a long piece of work.
fn listen(folder: &Path, device: &str) -> Result<mpsc::Sender<Sound>> {
    let (to_ears, sounds) = mpsc::channel::<Sound>();
    let (ready, loaded) = mpsc::channel();
    let (folder, device) = (folder.to_path_buf(), device.to_string());
    std::thread::spawn(move || {
        let start = Instant::now();
        let mut ears = match Ears::load(&folder, &device) {
            Ok(ears) => ears,
            Err(e) => {
                let _ = ready.send(Err(e));
                return;
            }
        };
        let _ = ready.send(Ok(()));
        println!("ears from {} loaded in {:.0} s on {device}; words come out {:.1} s after they are said", folder.display(), start.elapsed().as_secs_f64(), ears.delay);
        let mut client = None;
        // Sound taken in and seconds of work, to say how the ears kept up.
        let (mut heard, mut worked) = (0usize, 0.0);
        // Tracks continuous exact-zero microphone audio so a silently muted/dropped mic is immediately visible.
        let (mut zero_samples, mut warned_muted) = (0usize, false);
        for sound in sounds {
            match sound {
                Sound::Client { events, back, start } => {
                    if let Err(e) = ears.fresh() {
                        println!("the ears could not start afresh: {e:#}");
                    }
                    if heard > 0 {
                        println!("the ears: {:.0} s of sound, {:.0} ms of work for each 80 ms", heard as f64 / engine::hear::RATE as f64, 80.0 * worked * engine::hear::RATE as f64 / heard as f64);
                    }
                    (client, heard, worked, zero_samples, warned_muted) = (Some((events, back, start)), 0, 0.0, 0, false);
                }
                Sound::Heard(samples) => {
                    let Some((events, back, start)) = &client else { continue };
                    let peak = samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
                    if peak == 0.0 {
                        zero_samples += samples.len();
                        if !warned_muted && zero_samples >= 5 * engine::hear::RATE {
                            println!("\n[{:7.2}] [ears warning] 5 s of exact-zero audio received (mic muted or capture dropped)", start.elapsed().as_secs_f64());
                            warned_muted = true;
                        }
                    } else {
                        if warned_muted {
                            println!("\n[{:7.2}] [ears] non-zero microphone audio resumed", start.elapsed().as_secs_f64());
                            warned_muted = false;
                        }
                        zero_samples = 0;
                    }
                    let before = Instant::now();
                    let made_out = match ears.hear(&samples) {
                        Ok(events) => events,
                        Err(e) => {
                            println!("the ears failed on a piece of sound: {e:#}");
                            continue;
                        }
                    };
                    (heard, worked) = (heard + samples.len(), worked + before.elapsed().as_secs_f64());
                    for event in made_out {
                        match &event {
                            Event::Word(word) => {
                                println!("\n[{:7.2}] heard: {word}", start.elapsed().as_secs_f64());
                                let _ = send(&mut *back.lock().unwrap(), &Out::Word(word.clone()), &[]);
                            }
                            Event::Pause => {
                                let _ = send(&mut *back.lock().unwrap(), &Out::Pause, &[]);
                            }
                            _ => {}
                        }
                        let _ = events.send(event);
                    }
                }
            }
        }
    });
    loaded.recv().context("the ears stopped while loading")??;
    Ok(to_ears)
}

/// One client, from when it connects until it leaves. `speeds` are the stand-in's, for its report.
fn serve<M: Mind>(mind: M, tok: Arc<Tokenizer>, set: Settings, recorder: Option<Recorder>, listener: &TcpListener, speeds: Option<Speeds>, ears: Option<&mpsc::Sender<Sound>>) -> Result<()> {
    let (client, _) = listener.accept()?;
    client.set_nodelay(true)?;
    let start = Instant::now();
    send(&mut &client, &Out::Hello, &[])?;
    let mut from_client = std::io::BufReader::new(client.try_clone()?);
    // The ears write to the client as well, so each message goes out whole.
    let to_client = Arc::new(Mutex::new(client));
    let (tx, rx) = mpsc::channel::<Event>();
    let mut receiver = Receiver::default();
    if let Some(ears) = ears {
        ears.send(Sound::Client { events: tx.clone(), back: to_client.clone(), start })?;
    }
    let ears = ears.cloned();
    // The ears hold on to the way into this conversation, so the client leaving has to be said outright.
    let gone = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let left = gone.clone();
    std::thread::spawn(move || {
        let mut told = false;
        // How far this engine's clock is ahead of the client's. The client says what its clock shows as it connects.
        let mut ahead = 0.0;
        while let Ok(arrived) = receiver.arrived(&mut from_client) {
            let passed = match (arrived, &ears) {
                (Arrived::Clock(at), _) => {
                    ahead = start.elapsed().as_secs_f64() - at;
                    true
                }
                (Arrived::Event(Event::Frame(f)), _) => tx.send(Event::Frame(Frame { at: f.at + ahead, image: f.image })).is_ok(),
                (Arrived::Event(Event::Performed { id, at }), _) => tx.send(Event::Performed { id, at: at + ahead }).is_ok(),
                (Arrived::Event(e), _) => tx.send(e).is_ok(),
                (Arrived::Sound(samples), Some(ears)) => ears.send(Sound::Heard(samples)).is_ok(),
                (Arrived::Sound(_), None) => {
                    if !std::mem::replace(&mut told, true) {
                        println!("the client is sending sound, and this engine was started without --ears, so nobody is listening");
                    }
                    true
                }
            };
            if !passed {
                break;
            }
        }
        left.store(true, std::sync::atomic::Ordering::Relaxed);
    });

    let pmode = if set.frame_mode == FrameMode::Regions { PromptMode::RegionsLocal } else { PromptMode::Squares };
    let effort = if set.think_mode == ThinkMode::Off { prompt::EFFORT_OFF } else { prompt::EFFORT };
    let system = prompt::tokens_with_effort(&tok, pmode, effort);
    let mut stream = Stream::new(mind, tok, &system, set, recorder)?;
    let mut meter = Meter::default();
    let mut reads: Vec<(f64, Timing)> = vec![];
    let (mut received, mut last_seen) = (0, None);
    let now = || start.elapsed().as_secs_f64();
    let mut next = None;
    while !gone.load(std::sync::atomic::Ordering::Relaxed) {
        // Take in everything that has arrived, then do one piece of work.
        let waiting = match next.take() {
            Some(t) => match rx.recv_timeout(t) {
                Ok(e) => Some(e),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            },
            None => None,
        };
        for e in waiting.into_iter().chain(rx.try_iter()) {
            received += matches!(e, Event::Frame(_)) as usize;
            meter.arrived(&e, now(), stream.writing());
            stream.deliver(e, now())?;
        }
        let began = now();
        let (worked, out) = stream.step(began)?;
        if worked {
            meter.stepped(now() - began, &out, now(), stream.seen(), stream.writing(), &stream.openings);
        }
        for o in &out {
            if send(&mut *to_client.lock().unwrap(), o, &[]).is_err() {
                break;
            }
        }
        if stream.seen().map(|s| s.at) != last_seen {
            last_seen = stream.seen().map(|s| s.at);
            reads.extend(stream.seen().map(|s| (now(), s)));
            if reads.len().is_multiple_of(100) {
                println!("frames {} to {}: {}", reads.len() - 99, reads.len(), lag(&reads[reads.len() - 100..]));
            }
        }
        if !worked {
            next = Some(stream.wake().map_or(Duration::from_millis(500), |w| Duration::from_secs_f64((w - now()).clamp(0.0005, 0.5))));
        }
    }
    let seconds = now();
    println!(
        "\nran {seconds:.0} s: {received} frames received, {} read, {} skipped because a newer one came first, {} actions, {} compactions (final context {} tokens)",
        reads.len(), stream.dropped_frames, meter.acts, stream.compactions, stream.mind.context_tokens()
    );
    print!("{}", meter.report(&stream.openings));
    if reads.is_empty() {
        return Ok(());
    }
    // The first frame is the whole screen, and is reported by itself.
    let (whole, v) = (reads[0], &reads[1..]);
    match speeds {
        Some(s) => println!("the first frame was the whole screen: {} squares, about {:.0} ms to encode and read", whole.1.squares, whole.1.squares as f64 * (1.0 / s.encode + 1.0 / s.read) * 1000.0),
        None => println!("the first frame was the whole screen: {} squares", whole.1.squares),
    }
    if v.is_empty() {
        return Ok(());
    }
    let mut squares: Vec<usize> = v.iter().map(|r| r.1.squares).collect();
    squares.sort_unstable();
    let at = |p: usize| squares[(squares.len() - 1) * p / 10];
    println!(
        "after that, squares given to the model per frame read: median {}, 90% {}, most {}; {:.0} tokens a second over {} frames",
        at(5), at(9), at(10), squares.iter().sum::<usize>() as f64 / seconds, v.len()
    );
    let part = |a: f64, b: f64| v.iter().filter(|x| x.0 >= a * seconds && x.0 < b * seconds).copied().collect::<Vec<_>>();
    println!("  from capture to arriving at the engine: {}", spread(v.iter().map(|r| r.1.arrived - r.1.at)));
    println!("  waiting for the engine, encoding and reading: {}", lag(v));
    println!("  from capture to having been read, when not held on purpose: {}", spread(v.iter().filter(|r| r.1.held.is_none()).map(|r| r.0 - r.1.at)));
    for (when, v) in [("first tenth of the run", part(0.0, 0.1)), ("last tenth of the run", part(0.9, 1.1))] {
        if !v.is_empty() {
            println!("    {when}: {}", lag(&v));
        }
    }
    for (why, name) in [
        (Hold::Writing, "while the model was writing"),
        (Hold::AfterAction, "until the last action had happened"),
        (Hold::Hearing, "while the user was speaking"),
        (Hold::Idle, "while idle waiting for the user"),
    ] {
        let held: Vec<f64> = v.iter().filter(|r| r.1.held == Some(why)).map(|r| r.1.free - r.1.arrived).collect();
        if !held.is_empty() {
            println!("  held on purpose {name}: {} frames, for {}", held.len(), spread(held.into_iter()));
        }
    }
    Ok(())
}

/// Time a frame spent on the engine's side that was not on purpose: from when it could be read until it had been.
fn lag(v: &[(f64, Timing)]) -> String {
    spread(v.iter().map(|(done, t)| done - t.free))
}

fn spread(seconds: impl Iterator<Item = f64>) -> String {
    let mut a: Vec<f64> = seconds.map(|s| s * 1000.0).collect();
    a.sort_by(f64::total_cmp);
    if a.is_empty() {
        return "no frames".into();
    }
    let at = |p: f64| a[((a.len() - 1) as f64 * p) as usize];
    format!("median {:.0} ms, 90% {:.0} ms, longest {:.0} ms", at(0.5), at(0.9), at(1.0))
}

fn parse_think(s: &str) -> Result<ThinkMode> {
    match s {
        "auto" => Ok(ThinkMode::Auto),
        "off" => Ok(ThinkMode::Off),
        other => {
            if let Some(n) = other.strip_prefix("adaptive:") {
                Ok(ThinkMode::Adaptive { followup_max: n.parse().with_context(|| format!("bad --think value {s:?}"))? })
            } else {
                bail!("unknown --think {s:?} (use auto, off, or adaptive:N)")
            }
        }
    }
}

/// Stands in for the model with no case to follow. It answers whatever is typed or said, clicks somewhere when only
/// the screen changed, about one time in four, and otherwise keeps quiet.
fn script(context: &str) -> String {
    // What it has been given since its last turn.
    let closed = context.ends_with("<|im_start|>assistant\n<think></think>");
    let context = context
        .strip_suffix("<|im_start|>assistant\n<think></think>")
        .or_else(|| context.strip_suffix("<|im_start|>assistant\n<think>"))
        .unwrap_or(context);
    let given = match context.rsplit_once("<|im_start|>assistant") {
        Some((_, last)) => last.split_once("<|im_end|>\n").map_or("", |g| g.1),
        None => context.find("<|im_start|>user\n").map_or("", |from| &context[from..]),
    };
    // Mixed up, so that answers vary: the length alone can grow by the same amount every time.
    let n = (context.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize >> 40;
    let click = engine::action::Action::Click(((n % 1000) as u16, (n / 7 % 1000) as u16)).written();
    let words: String = given.split("<|vision_start|>").map(|p| p.split_once("<|vision_end|>").map_or(p, |q| q.1)).collect();
    let words = words.replace("<|im_start|>user\n", "").replace("<|im_start|>tool\n", "").replace("<|im_end|>", "");
    let pre = if closed { "" } else { "</think>" };
    if !words.trim().is_empty() && given.contains("<|im_start|>user") {
        let thought = if closed { "" } else { "This is a stand-in for the model, so there is nothing to think about.</think>" };
        return format!("{thought}I am only a stand-in. I was given: {}<|im_end|>", words.trim().replace('\n', " "));
    }
    match n % 4 {
        0 if given.contains("<|vision_start|>") => format!("{pre}{click}<|im_end|>"),
        _ => format!("{pre}<|im_end|>"),
    }
}
