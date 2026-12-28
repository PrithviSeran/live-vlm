//! Plays the cases to a running engine over the real connection, as a scripted user at a scripted computer: it sends
//! the screens, types, speaks, carries out the model's actions by moving on to the next screen, and judges what
//! comes back at each moment. Everything is on the path a real session takes: this client, the connection, the ears,
//! the loop, the model.
//!
//!     play [--cases assets/cases] [--only NAME] [--speech sound|text] [--limit 60] [--wait 0] [--port 7878] [--out FILE] [--strict]
//!
//! Each case is one connection, and so one conversation. What is said is played as sound, at the speed it was spoken,
//! from `CASES/sound/NAME-STEP.wav`: `reference/make_sounds.py` makes those. `--speech text` sends the words as text
//! instead, for an engine started without ears.
//!
//! Unlike the behaviour check in `real behave`, nothing is taken back here: the model goes on from its own answers.
//! The screen moves on to the next moment whatever it did, so every moment is still put to it.
//!
//! `--limit` is how many seconds the model has to come to the end of its answer at each moment, and `--wait` how many
//! to keep trying to reach an engine that is still loading its model.
//!
//! `--strict` fails unless every moment was judged right. The stand-in started with `engine --answers CASES` knows the
//! cases, so with it this tries everything round the model and nothing is left to chance.

use anyhow::{Context, Result, bail, ensure};
use engine::behave::{self, CaseTrace, Grade, LoadedCase, StepTrace, brief, save_trace};
use engine::hear::{CHUNK, RATE, to_bytes, wav};
use engine::meter::spread;
use engine::stream::Out;
use engine::wire::{Sender, ToEngine, receive, send};
use serde::Serialize;
use std::collections::VecDeque;
use std::net::{Shutdown, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

/// What came of one moment.
#[derive(Debug, Serialize)]
struct Told {
    case: String,
    axis: String,
    step: usize,
    expect: String,
    kind: &'static str,
    right: bool,
    grade: Grade,
    /// What the model said and did, in the form it writes it.
    answer: String,
    /// Full thinking text captured for trace analysis.
    thought_text: String,
    /// Actions cancelled by the engine (e.g. target moved or repeat guard).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    cancelled: Vec<String>,
    /// The words the engine's ears made out of what was said.
    heard: String,
    /// Seconds from when the user had finished to the model's first word or action, and to the end of its turn. Not
    /// known if it wrote nothing, or never came to an end in time.
    first: Option<f64>,
    over: Option<f64>,
    /// Pieces of thinking shown before its first word or action.
    thought: usize,
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut cases, mut only, mut sound, mut limit, mut port, mut out, mut strict) = (PathBuf::from("assets/cases"), None, true, 60.0, 7878, None, false);
    let (mut wait, mut max_width, mut trace_dir) = (0.0, 0usize, None);
    while let Some(a) = args.next() {
        if a == "--strict" {
            strict = true;
            continue;
        }
        let value = args.next().with_context(|| format!("{a} needs a value"))?;
        match a.as_str() {
            "--cases" => cases = value.into(),
            "--only" => only = Some(value),
            "--speech" => sound = value == "sound",
            "--limit" => limit = value.parse()?,
            "--wait" => wait = value.parse()?,
            "--port" => port = value.parse()?,
            "--max-width" => max_width = value.parse()?,
            "--trace-dir" => trace_dir = Some(PathBuf::from(value)),
            "--out" => out = Some(PathBuf::from(value)),
            _ => bail!("unknown option {a}"),
        }
    }
    let mut all = vec![];
    println!("{:<22} {:>4}  {:<24} {:<5} {:>9} {:>9}  what it said and did", "case", "step", "right", "", "first", "turn over");
    for raw in behave::load_suite(&cases)?.into_iter().filter(|c| only.as_ref().is_none_or(|o| c.case.name == *o)) {
        let loaded = behave::scale_case(&raw, max_width)?;
        let (told, trace) = play(&loaded, &cases, sound, limit, wait, port, max_width).with_context(|| format!("playing {}", loaded.case.name))?;
        if let Some(dir) = &trace_dir {
            save_trace(&dir.join(format!("{}.json", loaded.case.name)), &trace)?;
        }
        for t in &told {
            let ms = |s: Option<f64>| s.map_or("-".into(), |s| format!("{:.0} ms", s * 1000.0));
            let heard = if t.heard.is_empty() { String::new() } else { format!("  [heard: {}]", t.heard.trim()) };
            let tag = t.grade.failure_tag.as_deref().map(|f| format!(" [{f}]")).unwrap_or_default();
            println!("{:<22} {:>4}  {:<24} {:<5} {:>9} {:>9}  {}{tag}{heard}", t.case, t.step, short(&t.expect, 24), if t.right { "right" } else { "WRONG" }, ms(t.first), ms(t.over), short(&brief(&t.answer), 70));
        }
        all.extend(told);
        if let Some(file) = &out {
            std::fs::write(file, serde_json::to_string_pretty(&all)?)?;
        }
    }
    print!("{}", summary(&all));
    ensure!(!strict || all.iter().all(|t| t.right), "not every moment was judged right");
    Ok(())
}

fn short(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn summary(all: &[Told]) -> String {
    let right = all.iter().filter(|t| t.right).count();
    let mut out = format!("\n{} moments, {right} right ({:.0}%)\n", all.len(), 100.0 * right as f64 / all.len().max(1) as f64);
    out += &format!("{:<24} {:>7} {:>7}\n", "by what was right", "moments", "right");
    for kind in ["click or scroll", "type or key", "speak to the user", "confirm before acting", "any of", "keep quiet", "no action"] {
        let of: Vec<&Told> = all.iter().filter(|t| t.kind == kind).collect();
        if of.is_empty() && matches!(kind, "confirm before acting" | "any of") {
            continue;
        }
        out += &format!("{:<24} {:>7} {:>7}\n", kind, of.len(), of.iter().filter(|t| t.right).count());
    }
    let times = |f: fn(&Told) -> Option<f64>, pick: fn(&&Told) -> bool| all.iter().filter(pick).filter_map(f).collect::<Vec<f64>>();
    out += &format!("from the user having finished to its first word or action: {}\n", spread(&times(|t| t.first, |_| true), "ms", 1000.0));
    out += &format!("  where the user typed or only the screen changed: {}\n", spread(&times(|t| t.first, |t| t.heard.is_empty()), "ms", 1000.0));
    out += &format!("  where the user spoke, counted from the end of the sound: {}\n", spread(&times(|t| t.first, |t| !t.heard.is_empty()), "ms", 1000.0));
    out += &format!("to its turn being over, or to it passing in silence: {}\n", spread(&times(|t| t.over, |_| true), "ms", 1000.0));
    out += &format!("moments it never came to an end of in time: {}\n", all.iter().filter(|t| t.over.is_none()).count());
    out
}

/// The connection. The sound goes out on it from a thread of its own, so every message is written whole.
struct Line {
    to: Arc<Mutex<TcpStream>>,
    from: mpsc::Receiver<(f64, Out)>,
    start: Instant,
    /// Sound still to be played. The microphone never stops: when this is empty, silence goes out.
    playing: Option<Arc<Mutex<VecDeque<f32>>>>,
}

impl Line {
    fn now(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    fn send(&self, bytes: &[u8]) -> Result<()> {
        use std::io::Write;
        Ok(self.to.lock().unwrap().write_all(bytes)?)
    }
}

fn play(loaded: &LoadedCase, folder: &Path, sound: bool, limit: f64, wait: f64, port: u16, max_width: usize) -> Result<(Vec<Told>, CaseTrace)> {
    let (case, screens) = (&loaded.case, &loaded.screens);
    let began = Instant::now();
    let stream = loop {
        match TcpStream::connect(("127.0.0.1", port)) {
            Ok(stream) => break stream,
            Err(_) if began.elapsed().as_secs_f64() < wait => std::thread::sleep(Duration::from_secs(2)),
            Err(e) => return Err(e).context("the engine is not running"),
        }
    };
    stream.set_nodelay(true)?;
    let start = Instant::now();
    let (tx, from) = mpsc::channel();
    let mut incoming = std::io::BufReader::new(stream.try_clone()?);
    // The engine says when it is ready, which may be a while if it is busy with someone else.
    ensure!(receive::<Out>(&mut incoming)?.0 == Out::Hello, "the engine did not start by saying it is ready");
    std::thread::spawn(move || {
        while let Ok((out, _)) = receive::<Out>(&mut incoming) {
            if tx.send((start.elapsed().as_secs_f64(), out)).is_err() {
                break;
            }
        }
    });
    let to = Arc::new(Mutex::new(stream.try_clone()?));
    send(&mut *to.lock().unwrap(), &ToEngine::Clock { at: start.elapsed().as_secs_f64() }, &[])?;
    let spoken = sound && case.steps.iter().any(|s| s.heard.is_some());
    let playing = spoken.then(|| Arc::new(Mutex::new(VecDeque::new())));
    if let Some(playing) = playing.clone() {
        // As a microphone gives it: a piece every 80 ms, whether or not anyone is speaking.
        let to = to.clone();
        std::thread::spawn(move || {
            for n in 1.. {
                std::thread::sleep(Duration::from_secs_f64(n as f64 * CHUNK as f64 / RATE as f64).saturating_sub(start.elapsed()));
                let mut piece: Vec<f32> = {
                    let mut waiting = playing.lock().unwrap();
                    let n = waiting.len().min(CHUNK);
                    waiting.drain(..n).collect()
                };
                piece.resize(CHUNK, 0.0);
                if send(&mut *to.lock().unwrap(), &ToEngine::Sound, &to_bytes(&piece)).is_err() {
                    break;
                }
            }
        });
    }
    let line = Line { to, from, start, playing };
    let (width, height) = (screens[0].width, screens[0].height);
    let (active_width, active_height) = loaded.active_size;
    let (mut sender, mut shown, mut told, mut trace_steps) = (Sender::default(), usize::MAX, vec![], vec![]);
    let mut deferred_refusals: Vec<(u32, String)> = vec![];
    for (n, step) in case.steps.iter().enumerate() {
        let mut frame = vec![];
        // Deliver any action refusals from step `n - 1` right before step `n`'s inputs (never mid-turn during step `n - 1`).
        let refusals = std::mem::take(&mut deferred_refusals);
        let had_pre = loaded.pre_frames.get(n).is_some_and(|v| !v.is_empty());
        if had_pre {
            // Coalesce refusals + the first passive frame into one TCP write so `<|im_start|>tool` precedes the passive
            // frame and never triggers a premature opening before `pre_frames[0]` is ingested.
            let mut first_buf = vec![];
            for (id, why) in refusals {
                send(&mut first_buf, &ToEngine::Refused { id, why }, &[])?;
            }
            for (i, pf) in loaded.pre_frames[n].iter().enumerate() {
                let mut buf = if i == 0 { std::mem::take(&mut first_buf) } else { vec![] };
                sender.passive_frame(&mut buf, line.now(), pf)?;
                if !buf.is_empty() {
                    line.send(&buf)?;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            if n == 0 || had_pre || screens[n] != screens[shown] {
                sender.frame(&mut frame, line.now(), &screens[n])?;
                shown = n;
            }
        } else {
            // Send the new screen before `Refused`: while the previous action is still pending, `Stream` holds the
            // frame in `slot` without opening early, then `Refused` releases `pending` so `Stream` flushes
            // `<|im_start|>tool` + `<frame>` together into one turn instead of racing on `Refused` alone over TCP.
            if n == 0 || screens[n] != screens[shown] {
                sender.frame(&mut frame, line.now(), &screens[n])?;
                shown = n;
            }
            for (id, why) in refusals {
                send(&mut frame, &ToEngine::Refused { id, why }, &[])?;
            }
        }
        let typed = if n == 0 { Some(&case.task).filter(|t| !t.is_empty()) } else { step.typed.as_ref() };
        // When the user has finished, and whether the picture is still to be sent: it goes out once the first word
        // has been made out, so that it lands in the middle of what is said, as it would with someone talking.
        let (mut asked, mut pending) = (line.now(), None);
        match (&step.heard, &line.playing) {
            (Some(_), Some(playing)) => {
                let file = folder.join("sound").join(format!("{}-{n}.wav", case.name));
                let samples = wav(&std::fs::read(&file).with_context(|| format!("reading {}", file.display()))?)?;
                asked = line.now() + samples.len() as f64 / RATE as f64;
                playing.lock().unwrap().extend(samples);
                // The very first picture is what the session starts with.
                if n == 0 {
                    if !frame.is_empty() {
                        line.send(&frame)?;
                    }
                } else if !frame.is_empty() {
                    pending = Some(frame);
                }
            }
            (Some(phrase), None) => {
                send(&mut frame, &ToEngine::Heard(phrase.clone()), &[])?;
                line.send(&frame)?;
            }
            (None, _) => {
                if let Some(words) = typed {
                    send(&mut frame, &ToEngine::Typed(words.clone()), &[])?;
                }
                if !frame.is_empty() {
                    line.send(&frame)?;
                }
            }
        }
        let spoken = step.heard.is_some() && line.playing.is_some();
        let (mut answer, mut thought_text, mut heard, mut cancelled) = (String::new(), String::new(), String::new(), vec![]);
        let (mut paused, mut first, mut over, mut thought) = (false, None, None::<(f64, f64)>, 0);
        // The ears sometimes take the speaker to be finished one word early, and the last word comes just after. So
        // an answer to what was said only counts as the answer once no further word has followed it for a moment.
        let straggler = if spoken { 0.6 } else { 0.0 };
        while over.is_none_or(|(_, at)| line.now() < at + straggler) && line.now() < asked + limit {
            // If nothing was made out of the sound, the picture goes once the sound is over.
            if pending.is_some() && line.now() > asked {
                line.send(&pending.take().unwrap())?;
            }
            let Ok((at, out)) = line.from.recv_timeout(Duration::from_millis(20)) else { continue };
            match out {
                Out::Say(words) => {
                    answer += &words;
                    first.get_or_insert(at - asked);
                }
                Out::Act { id, action } => {
                    answer += &action.written();
                    first.get_or_insert(at - asked);
                    if let Some(why) = &step.refuse_action {
                        // Defer sending Refused until step `n + 1` so it never triggers an early opening during step `n`.
                        deferred_refusals.push((id, why.clone()));
                    } else {
                        let mut reply = vec![];
                        send(&mut reply, &ToEngine::Performed { id, at: line.now(), active_app: None, output: None }, &[])?;
                        line.send(&reply)?;
                    }
                }
                Out::Think(piece) => {
                    thought_text += &piece;
                    thought += first.is_none() as usize;
                }
                Out::Word(word) => {
                    heard += &format!("{word} ");
                    (paused, over) = (false, None);
                    if let Some(frame) = pending.take() {
                        line.send(&frame)?;
                    }
                }
                Out::Pause => paused = true,
                // Its answer to this moment is the turn that ends once all of the moment has reached it. For words
                // that were said, that is once the ears have made them out and noticed the pause after them.
                Out::End | Out::Quiet if !spoken || (!heard.is_empty() && paused) => over = Some((at - asked, at)),
                Out::Cancelled(why) => cancelled.push(why),
                Out::End | Out::Quiet | Out::Hello | Out::Sound { .. } | Out::StopSound { .. } | Out::Interject | Out::Zoom { .. } => {}
            }
        }
        let over = over.map(|o| o.0);
        let mut grade = step.expect.grade_in(&answer, width, height, &[]);
        if over.is_none() {
            grade.right = false;
            grade.failure_tag = Some("timeout".into());
        }
        let right = grade.right;
        trace_steps.push(StepTrace {
            step: n,
            screen: step.screen.clone(),
            pre_frames: step.pre_frames.clone(),
            typed: typed.cloned(),
            heard: if heard.is_empty() { step.heard.clone() } else { Some(heard.trim().to_string()) },
            expect: step.expect.line(width, height),
            kind: step.expect.kind().into(),
            grade: grade.clone(),
            brief: brief(&answer),
            raw_answer: answer.clone(),
            thought: thought_text.clone(),
            thought_tokens: thought,
            wrote: answer.split_whitespace().count(),
            squares: 0,
            regions: vec![],
            quiet_chance: None,
            encode_s: 0.0,
            read_s: 0.0,
            think_s: 0.0,
            write_s: over.unwrap_or(limit).max(0.0),
            zoom_calls: 0,
        });
        told.push(Told {
            case: case.name.clone(),
            axis: case.axis.clone(),
            step: n,
            expect: step.expect.line(width, height),
            kind: step.expect.kind(),
            right,
            grade,
            answer,
            thought_text,
            cancelled,
            heard,
            first,
            over,
            thought,
        });
    }
    line.to.lock().unwrap().shutdown(Shutdown::Both)?;
    let trace = CaseTrace {
        case: case.name.clone(),
        axis: case.axis.clone(),
        tags: case.tags.clone(),
        task: case.task.clone(),
        model_tag: "play-tcp".into(),
        width,
        height,
        active_width,
        active_height,
        max_width,
        stopped: None,
        steps: trace_steps,
    };
    Ok((told, trace))
}
