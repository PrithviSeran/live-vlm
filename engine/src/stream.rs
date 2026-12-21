//! The loop: one stream in, and the model's own choice of what to do about it.
//!
//! Everything that arrives is read in the order it came, into one open turn of the conversation: what the user types,
//! what is heard, and the squares of the screen that changed. Whenever the model has read something it has had no
//! chance to answer, nothing more is waiting and nobody is in the middle of a sentence, it gets an opening: its turn is
//! opened and it writes what it likes, in Qwen4's own format. A thought, words for the user, calls to its tools, or
//! nothing at all. If it writes nothing, the opening is taken back and leaves no trace.
//!
//! The user interrupts and the screen does not. Words from the user stop the model at its next token: what it had said
//! stays, and a call it had not finished is taken back and never fires. So the conversation always holds exactly what
//! was delivered. The screen is read when the model's turn is over.
//!
//! Nothing in here decides what words mean, when the model should speak, or what it should do. What is here is about
//! seeing correctly: the newest picture wins, only what changed is passed on, a picture from before an action is not
//! shown as its result, and a click whose target has changed since the model looked is called off.
//!
//! The model is never shown the whole screen twice. `shown` holds the screen as the model has read it, and each time
//! the model looks, it is given the squares in which the newest picture differs from that: see `patches::Diff`. It is
//! given squares and nothing else: no time, and no word about what happened.
//!
//! Nothing in here looks at a clock or waits. The caller says what arrived and what time it is, then calls
//! [`Stream::step`], which does one piece of model work. That makes every run repeatable.

use crate::action::{Action, Point};
use crate::patches::{Diff, UNIT};
use crate::recorder::Recorder;
use crate::tokenizer::Tokenizer;
use crate::vision::Image;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::VecDeque;
use std::sync::Arc;

// ---------------------------------------------------------------- what goes in and out

/// The whole screen as it was at one moment, every pixel as captured. `at` is seconds since the session started.
#[derive(Clone)]
pub struct Frame {
    pub at: f64,
    pub image: Arc<Image>,
}

/// Where the timings of a frame are kept as it moves from waiting to read.
const SLOT: usize = 0;
const ENCODED: usize = 1;
const SEEN: usize = 2;

/// Why a frame was kept waiting on purpose, as opposed to the engine being too busy to get to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hold {
    /// The model was in the middle of its turn. The screen does not interrupt it.
    Writing,
    /// It was taken before the last action happened, so it could not show what the action did.
    AfterAction,
}

/// When a frame was taken, when it arrived, and from when the engine could have read it.
#[derive(Debug, Clone, Copy, Default)]
pub struct Timing {
    pub at: f64,
    /// How many squares of it the model was given.
    pub squares: usize,
    pub arrived: f64,
    /// Equal to `arrived` unless the frame was held on purpose.
    pub free: f64,
    pub held: Option<Hold>,
}

pub enum Event {
    Typed(String),
    /// One word of speech, as soon as it has been made out. Words go to the model as they come.
    Word(String),
    /// The speaker has fallen silent.
    Pause,
    /// A whole phrase at once: the same as its words one by one, then a pause.
    Heard(String),
    Frame(Frame),
    /// The client carried out an action, at this time.
    Performed { id: u32, at: f64 },
    /// The client did not carry out an action.
    Refused { id: u32, why: String },
    /// The client is asking the user to confirm an action. The engine goes on waiting for what comes of it.
    Held { id: u32 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Out {
    /// The engine is ready for this client. Sent once, before anything else. The client answers with what its own
    /// clock shows, and only then sends the rest: a client that connects while the engine is busy has to wait, and
    /// that wait must not be taken for a difference between the two clocks. From the program, never from the loop.
    Hello,
    /// Words for the user, sent as they are written.
    Say(String),
    /// The model's thinking, as it is written. For showing only.
    Think(String),
    /// The model's turn is over.
    End,
    /// The model had its opening and wrote nothing. For showing and measuring: nothing of it is in the conversation.
    Quiet,
    Act { id: u32, action: Action },
    /// A word the engine's ears made out, sent the moment it is made out and ahead of anything the model does with it.
    /// The client shows it and does nothing else with it. This comes from the ears, never from the loop.
    Word(String),
    /// The engine's ears noticed that the speaker has fallen silent. From the ears too, and for showing only.
    Pause,
    /// A call was written but not fired, because its target changed first.
    Cancelled(String),
}

/// One opening, and what the model made of it. Kept for the report: it decides nothing.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Opening {
    pub at: f64,
    /// When the turn was over, or taken back.
    pub until: f64,
    /// The model's own chance of ending its turn there and then, where its answer would begin. Not known if the turn
    /// ended before that point.
    pub quiet: Option<f32>,
    /// Tokens of thinking, tokens of words for the user, calls fired, and calls that could not be read.
    pub thought: usize,
    pub said: usize,
    pub calls: usize,
    pub unread: usize,
    /// When the first word or action went out.
    pub first: Option<f64>,
    /// The user's words cut it short.
    pub cut: bool,
    /// Whether anything of it stayed in the conversation. If not, the model kept quiet.
    pub kept: bool,
}

// ---------------------------------------------------------------- the model, as seen from here

pub enum Part<'a, P> {
    Text(Vec<u32>),
    Picture(&'a P),
}

/// Whatever reads and writes: the real session, or a scripted stand-in with made-up speeds.
pub trait Mind {
    type Mark: Copy + PartialEq;
    type Picture;
    /// Prepares what the model is to be shown of this picture: these squares, counted row by row, and nothing else.
    /// It is handed back in `read`, once, or never if a newer picture takes its place first.
    fn encode(&mut self, image: &Image, squares: &[usize]) -> Result<Self::Picture>;
    fn read(&mut self, parts: &[Part<Self::Picture>]) -> Result<()>;
    fn write(&mut self) -> Result<u32>;
    /// The model's own chance, from 0 to 1, of writing this token next.
    fn chance(&mut self, token: u32) -> Result<f32>;
    fn mark(&mut self) -> Self::Mark;
    fn back(&mut self, to: Self::Mark) -> Result<()>;
}

#[derive(Debug, Clone)]
pub struct Settings {
    /// After an action the model is shown the first picture taken after it. If none has come this many seconds after
    /// the client's report, the newest picture there is will do.
    pub patience: f64,
    pub max_thought: usize,
    /// The longest call, in tokens. One that runs on past this is taken back.
    pub max_call: usize,
    /// How different a click target may look, from 0 to 255, before the click is called off.
    pub target_change: f32,
    /// After this many cancelled actions in a row, the next one fires anyway: its target may never hold still.
    pub max_cancels: usize,
    /// The most squares the model is given at a time. What is left over comes next, before anything newer. With no
    /// limit the model never acts on a screen it has only seen part of, and a screen that changed all at once takes
    /// one long read.
    pub budget: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self { patience: 1.0, max_thought: 2048, max_call: 512, target_change: 12.0, max_cancels: 2, budget: usize::MAX }
    }
}

// ---------------------------------------------------------------- state

const START: &str = "<|im_start|>";
const END: &str = "<|im_end|>\n";
/// What closes a turn that stopped in the middle of a thought.
const CUT: &str = "</think><|im_end|>\n";

/// How the conversation stands between two pieces of work.
#[derive(Clone, Copy, Debug)]
struct Stood {
    /// The turn that everything arriving is read into is open.
    input: bool,
    /// The last thing in that turn is text, so more text starts on a new line.
    text: bool,
    /// What still has to be added to close the turn before, if no input turn is open.
    owed: &'static str,
}

/// Which part of its turn the model is writing.
#[derive(Clone, Copy)]
enum Writing<K> {
    Thought { tokens: usize },
    Words,
    /// `mark` is from just before the call began.
    Call { mark: K, tokens: usize },
}

/// The model's turn while it is being written.
#[derive(Clone)]
struct Turn<K> {
    /// From just before the turn was opened, and how the conversation stood then. Until something of the turn is
    /// kept, taking it back leaves no trace.
    opened: K,
    before: Stood,
    part: Writing<K>,
    note: Opening,
}

/// The user's words as they arrive, typed and spoken, in the order they came.
enum Said {
    Typed(String),
    Word(String),
    Pause,
}

/// A picture made ready for the model: what of it is new, and how the model's screen stands once that has been read.
struct Ready<P> {
    frame: Frame,
    squares: Vec<usize>,
    picture: P,
    after: Diff,
}

pub struct Stream<M: Mind> {
    pub mind: M,
    tok: Arc<Tokenizer>,
    set: Settings,
    recorder: Option<Recorder>,

    /// The user's words that have arrived and have not been given to the model yet.
    said: VecDeque<Said>,
    /// Someone is in the middle of a sentence. The model reads and looks, and does not write.
    hearing: bool,
    /// What the client reported of the model's actions, to be added as results: nothing if done, or why not.
    results: VecDeque<Option<String>>,
    /// The newest picture of the screen that the model has not been shown. A newer one takes its place.
    slot: Option<Frame>,
    /// The screen as the model has read it. It moves on only when the model reads, never when a picture arrives, and
    /// a read is never taken back.
    shown: Diff,
    encoded: Option<Ready<M::Picture>>,
    /// Timings of the frames in `slot`, `encoded` and `seen`, for measuring. They decide nothing.
    times: [Timing; 3],

    stood: Stood,
    turn: Option<Turn<M::Mark>>,
    /// Bytes written that do not yet make whole characters, and the call being written.
    partial: Vec<u8>,
    call: Vec<u8>,
    /// The model has read something it has had no chance to answer.
    news: bool,
    /// The user has said something and is waiting: the model's opening does not wait for anything else.
    asked: bool,
    /// A picture has been read since the last opening. One is enough, so a busy screen cannot keep the model from
    /// ever writing.
    looked: bool,
    /// When the picture the model is acting on was taken.
    seen: Option<f64>,
    /// Actions fired that the client has not reported on yet.
    pending: Vec<u32>,
    /// When the last action was carried out. A frame from before that would look as if the action had failed, so it is
    /// held back until something newer arrives or the wait is over.
    acted_at: f64,
    /// Until when the model's opening waits for a picture taken after its last action.
    settle: Option<f64>,
    next_id: u32,
    cancels: usize,
    think_end: u32,
    end: u32,
    call_open: u32,
    call_close: u32,
    pub dropped_frames: usize,
    /// Every opening so far, for the report.
    pub openings: Vec<Opening>,
}

impl<M: Mind> Stream<M> {
    /// Starts a session and reads the start of the conversation: see `prompt::tokens`.
    pub fn new(mut mind: M, tok: Arc<Tokenizer>, system: &[u32], set: Settings, recorder: Option<Recorder>) -> Result<Self> {
        mind.read(&[Part::Text(system.to_vec())])?;
        Ok(Self {
            mind,
            // Nothing is ever left out, and nothing is said to have moved: the model gets every square that differs.
            shown: Diff::new(UNIT, 0.0, set.budget).without_moves(),
            set,
            recorder,
            said: VecDeque::new(),
            hearing: false,
            results: VecDeque::new(),
            slot: None,
            encoded: None,
            times: [Timing::default(); 3],
            stood: Stood { input: false, text: false, owed: "" },
            turn: None,
            partial: vec![],
            call: vec![],
            news: false,
            asked: false,
            looked: false,
            seen: None,
            pending: vec![],
            acted_at: f64::NEG_INFINITY,
            settle: None,
            next_id: 0,
            cancels: 0,
            think_end: tok.control("</think>")?,
            end: tok.control("<|im_end|>")?,
            call_open: tok.control("<tool_call>")?,
            call_close: tok.control("</tool_call>")?,
            dropped_frames: 0,
            openings: vec![],
            tok,
        })
    }

    // ------------------------------------------------------------ arrivals

    /// Takes in something that just arrived. This never does model work, and never judges what words mean.
    pub fn deliver(&mut self, event: Event, now: f64) -> Result<()> {
        if let Some(r) = &mut self.recorder {
            r.event(&event, now)?;
        }
        match event {
            Event::Typed(words) => self.said.push_back(Said::Typed(words)),
            Event::Word(word) => self.said.push_back(Said::Word(word)),
            Event::Pause => self.said.push_back(Said::Pause),
            Event::Heard(words) => {
                self.said.extend(words.split_whitespace().map(|w| Said::Word(w.into())));
                self.said.push_back(Said::Pause);
            }
            Event::Frame(f) => {
                // The newest picture is all that is needed: whatever an older one showed and this one still shows is
                // in the difference from what the model has read.
                self.dropped_frames += self.slot.is_some() as usize;
                self.times[SLOT] = Timing { at: f.at, arrived: now, free: now, ..Timing::default() };
                self.slot = Some(f);
            }
            Event::Performed { id, at } => {
                if self.reported(id) {
                    self.acted_at = at;
                    self.results.push_back(None);
                    self.settle = Some(now + self.set.patience);
                }
            }
            Event::Refused { id, why } => {
                if self.reported(id) {
                    self.results.push_back(Some(format!("Not carried out: {why}")));
                }
            }
            Event::Held { .. } => {}
        }
        Ok(())
    }

    /// Whether this action was waiting for a report, which it now has.
    fn reported(&mut self, id: u32) -> bool {
        let n = self.pending.len();
        self.pending.retain(|p| *p != id);
        self.pending.len() < n
    }

    // ------------------------------------------------------------ one piece of work

    /// Does the most important piece of work, if there is any. Returns whether it did something, and what came of it.
    pub fn step(&mut self, now: f64) -> Result<(bool, Vec<Out>)> {
        let mut out = vec![];
        if let Some(r) = &mut self.recorder {
            r.line(json!({ "step": now }))?;
        }
        let worked = self.work(now, &mut out)?;
        self.record_out(&out)?;
        Ok((worked, out))
    }

    /// Timings of the frame the model is acting on.
    pub fn seen(&self) -> Option<Timing> {
        self.seen.map(|_| self.times[SEEN])
    }

    /// The screen as the model has read it.
    pub fn shown(&self) -> Option<&Image> {
        self.shown.has()
    }

    /// Whether the model is in the middle of its turn.
    pub fn writing(&self) -> bool {
        self.turn.is_some()
    }

    /// Notes which waiting frames are being held on purpose right now, so that time is not counted as lag.
    fn note_holds(&mut self, now: f64) {
        let general = if self.turn.is_some() {
            Some(Hold::Writing)
        } else if !self.pending.is_empty() && !self.hearing && !self.asked {
            Some(Hold::AfterAction)
        } else {
            None
        };
        let waiting = [self.slot.as_ref(), self.encoded.as_ref().map(|e| &e.frame)];
        for (frame, time) in waiting.into_iter().zip(&mut self.times) {
            let Some(frame) = frame else { continue };
            let early = (frame.at < self.acted_at).then_some(Hold::AfterAction);
            if let Some(why) = general.or(early) {
                (time.free, time.held) = (now, Some(why));
            }
        }
    }

    /// When `step` has to be called again even if nothing arrives.
    pub fn wake(&self) -> Option<f64> {
        self.settle.filter(|_| self.turn.is_none() && self.pending.is_empty() && !self.hearing)
    }

    fn work(&mut self, now: f64, out: &mut Vec<Out>) -> Result<bool> {
        self.note_holds(now);
        // 1. The user's words come first. They stop the model if it is writing, and are read at once.
        if matches!(self.said.front(), Some(Said::Typed(_) | Said::Word(_))) {
            self.interrupt(now, out)?;
            // What came of an action goes right after the call, where the model expects it, unless the user is in the
            // middle of a sentence: that is not broken in two.
            if !self.results.is_empty() && !self.hearing {
                self.read_results()?;
            }
            self.read_words()?;
            return Ok(true);
        }
        if let Some(Said::Pause) = self.said.front() {
            self.said.pop_front();
            // A pause with nothing said before it means nothing.
            if std::mem::replace(&mut self.hearing, false) {
                self.asked = true;
            }
            return Ok(true);
        }
        // 2. The model's turn, one token at a time.
        if self.turn.is_some() {
            self.write_token(now, out)?;
            return Ok(true);
        }
        // 3. While someone is speaking the model looks, and does not write.
        if self.hearing {
            return self.read_frame();
        }
        // 4. What came of its actions.
        if !self.results.is_empty() {
            self.read_results()?;
            return Ok(true);
        }
        // 5. The screen. After an action the model waits for the client's report, and then for the first picture
        // taken after it, unless the user is waiting for an answer.
        if self.asked {
            (self.acted_at, self.settle) = (f64::NEG_INFINITY, None);
        } else if !self.pending.is_empty() {
            return Ok(false);
        } else if self.settle.is_some_and(|until| now >= until) {
            // Nothing newer came, so a picture from before the action is the newest view there is.
            (self.acted_at, self.settle) = (f64::NEG_INFINITY, None);
        }
        if !self.looked && self.read_frame()? {
            return Ok(true);
        }
        // 6. The model's opening.
        if self.news && self.settle.is_none() {
            self.open(now)?;
            return Ok(true);
        }
        Ok(false)
    }

    // ------------------------------------------------------------ reading

    /// Makes sure the turn that input is read into is open, closing the turn before it if need be. `text` says that
    /// text is about to be added, which starts on a line of its own.
    fn input(&mut self, ids: &mut Vec<u32>, text: bool) {
        if !self.stood.input {
            ids.extend(self.tok.scaffold(&format!("{}{START}user\n", self.stood.owed)));
            self.stood = Stood { input: true, text: false, owed: "" };
        } else if text && self.stood.text {
            ids.extend(self.tok.text("\n"));
        }
    }

    /// Reads everything the user has typed and said up to now, in one go. Words that were said are marked as heard,
    /// and go in as they come: the model has read every word by the time the speaker pauses.
    fn read_words(&mut self) -> Result<()> {
        let mut ids = vec![];
        while let Some(Said::Typed(_) | Said::Word(_)) = self.said.front() {
            match self.said.pop_front() {
                Some(Said::Typed(words)) => {
                    self.input(&mut ids, true);
                    ids.extend(self.tok.text(&words));
                    // Typed words are whole, and end whatever was being said.
                    (self.hearing, self.asked) = (false, true);
                }
                Some(Said::Word(word)) => {
                    if !self.hearing {
                        self.input(&mut ids, true);
                        ids.extend(self.tok.text("Heard:"));
                        self.hearing = true;
                    }
                    ids.extend(self.tok.text(&format!(" {word}")));
                }
                _ => unreachable!(),
            }
            self.stood.text = true;
        }
        self.news = true;
        self.read(&[Part::Text(ids)])
    }

    /// Adds what the client reported of the model's actions, each as a result of its own, the way Qwen4 is given the
    /// results of its tools. An action that was carried out has nothing to say: what it did is on the screen.
    fn read_results(&mut self) -> Result<()> {
        let mut ids = self.tok.scaffold(if self.stood.input { END } else { self.stood.owed });
        for result in std::mem::take(&mut self.results) {
            ids.extend(self.tok.scaffold(&format!("{START}tool\n")));
            ids.extend(self.tok.text(result.as_deref().unwrap_or("")));
            ids.extend(self.tok.scaffold(&format!("\n{END}")));
        }
        self.stood = Stood { input: false, text: false, owed: "" };
        self.news = true;
        self.read(&[Part::Text(ids)])
    }

    /// Works out what the newest picture shows that the model has not read, or reads it. These are two pieces of work,
    /// so words can get in between. Returns false if there is nothing to do: no picture is waiting, it has to wait, or
    /// it shows the screen exactly as the model has it.
    fn read_frame(&mut self) -> Result<bool> {
        // A frame taken before the last action happened cannot show what the action did.
        let acted_at = self.acted_at;
        if let Some(ready) = self.encoded.take_if(|e| e.frame.at >= acted_at) {
            // A frame is its squares between the markers Qwen4 puts round any picture. No time, no description. It
            // goes into the open turn where it came, between words if someone is speaking.
            let mut before = vec![];
            self.input(&mut before, false);
            before.extend(self.tok.scaffold("<|vision_start|>"));
            if let Some(r) = &mut self.recorder {
                r.line(json!({ "shown": { "at": ready.frame.at, "squares": ready.squares } }))?;
            }
            self.read(&[Part::Text(before), Part::Picture(&ready.picture), Part::Text(self.tok.scaffold("<|vision_end|>"))])?;
            self.times[SEEN] = Timing { squares: ready.squares.len(), ..self.times[ENCODED] };
            // While it listens the model writes nothing, and goes on looking.
            (self.seen, self.looked, self.news, self.settle) = (Some(ready.frame.at), !self.hearing, true, None);
            self.stood.text = false;
            // With a budget, the same picture may hold more that the model has not been given yet.
            if ready.after.left() > 0 && self.slot.is_none() {
                (self.slot, self.times[SLOT]) = (Some(ready.frame), self.times[ENCODED]);
            }
            self.shown = ready.after;
            return Ok(true);
        }
        let Some(frame) = self.slot.take_if(|f| f.at >= acted_at) else { return Ok(false) };
        // Worked out on a copy: the model's screen moves on when the model reads, and this may never be read.
        let mut after = self.shown.clone();
        let squares = after.frame(&frame.image).squares;
        self.dropped_frames += self.encoded.take().is_some() as usize;
        if squares.is_empty() {
            // The screen is as the model has it, perhaps again. There is nothing to read, and nothing was lost.
            self.shown = after;
            return Ok(false);
        }
        let picture = self.mind.encode(&frame.image, &squares)?;
        self.encoded = Some(Ready { frame, squares, picture, after });
        self.times[ENCODED] = self.times[SLOT];
        Ok(true)
    }

    // ------------------------------------------------------------ writing

    /// Gives the model its turn. Each turn opens with a thought, which the model may close at once: how much it
    /// thinks is its own choice.
    fn open(&mut self, now: f64) -> Result<()> {
        let (opened, before) = (self.mind.mark(), self.stood);
        let close = if before.input { END } else { before.owed };
        let ids = self.tok.scaffold(&format!("{close}{START}assistant\n<think>"));
        self.read(&[Part::Text(ids)])?;
        self.stood = Stood { input: false, text: false, owed: "" };
        self.turn = Some(Turn { opened, before, part: Writing::Thought { tokens: 0 }, note: Opening { at: now, ..Opening::default() } });
        (self.news, self.asked) = (false, false);
        self.partial.clear();
        Ok(())
    }

    fn write_token(&mut self, now: f64, out: &mut Vec<Out>) -> Result<()> {
        let mut turn = self.turn.take().expect("only called while the model is writing");
        match turn.part {
            Writing::Thought { tokens } if tokens >= self.set.max_thought => {
                let ids = self.tok.scaffold("</think>");
                self.read(&[Part::Text(ids)])?;
                turn.part = Writing::Words;
            }
            Writing::Thought { tokens } => {
                let mark = self.mind.mark();
                let t = self.write()?;
                if t == self.think_end {
                    self.flush(out, false);
                    turn.part = Writing::Words;
                } else if t == self.end {
                    // A turn that ends in the middle of a thought is over. The thought is closed first, so that the
                    // conversation keeps the form the model knows.
                    self.back(mark)?;
                    return self.finish(turn, CUT, now, out);
                } else {
                    turn.note.kept = true;
                    turn.note.thought += 1;
                    self.put(t, out, false);
                    turn.part = Writing::Thought { tokens: tokens + 1 };
                }
            }
            Writing::Words => {
                if turn.note.quiet.is_none() {
                    turn.note.quiet = Some(self.chance(self.end)?);
                }
                // From before every token, because any of them may begin a call that is then taken back.
                let mark = self.mind.mark();
                let t = self.write()?;
                if t == self.end {
                    return self.finish(turn, "\n", now, out);
                } else if t == self.call_open {
                    self.flush(out, true);
                    self.call.clear();
                    turn.part = Writing::Call { mark, tokens: 0 };
                } else if self.tok.is_control(t) {
                    // A stray marker would garble the conversation. It is taken back, and the turn ends there.
                    self.back(mark)?;
                    return self.finish(turn, END, now, out);
                } else {
                    turn.note.kept = true;
                    turn.note.said += 1;
                    turn.note.first.get_or_insert(now);
                    self.put(t, out, true);
                }
            }
            Writing::Call { mark, tokens } => {
                let t = self.write()?;
                if t == self.call_close {
                    let text = String::from_utf8_lossy(&self.call).into_owned();
                    match Action::parse(&text) {
                        Some(action) if self.cancels < self.set.max_cancels && self.target_moved(&action) => {
                            // What it pointed at has changed since it looked. The call is taken back, and it gets
                            // another opening once it has seen the change.
                            self.cancels += 1;
                            self.back(mark)?;
                            out.push(Out::Cancelled(action.short()));
                            self.finish(turn, END, now, out)?;
                            self.news = true;
                            return Ok(());
                        }
                        Some(action) => {
                            let id = self.next_id;
                            self.next_id += 1;
                            self.pending.push(id);
                            self.cancels = 0;
                            turn.note.calls += 1;
                            turn.note.first.get_or_insert(now);
                            out.push(Out::Act { id, action });
                        }
                        // The call stays where the model wrote it, and it is told that nothing came of it.
                        None => {
                            turn.note.unread += 1;
                            self.results.push_back(Some("That call could not be read, so nothing was done.".into()));
                        }
                    }
                    turn.note.kept = true;
                    turn.part = Writing::Words;
                } else if self.tok.is_control(t) || tokens + 1 >= self.set.max_call {
                    // It never finished the call: the turn ended inside it, or it ran on and on. An unfinished call
                    // never fires, and is taken back.
                    self.back(mark)?;
                    return self.finish(turn, END, now, out);
                } else {
                    self.call.extend(self.tok.token_bytes(t));
                    turn.part = Writing::Call { mark, tokens: tokens + 1 };
                }
            }
        }
        self.turn = Some(turn);
        Ok(())
    }

    /// The model's turn is over. If nothing of it is to be kept, it is taken back whole, and the conversation stands
    /// as it did before the opening. `owed` is what closes the turn otherwise: only a line break if the model ended
    /// it itself.
    fn finish(&mut self, mut turn: Turn<M::Mark>, owed: &'static str, now: f64, out: &mut Vec<Out>) -> Result<()> {
        self.flush(out, !matches!(turn.part, Writing::Thought { .. }));
        if turn.note.kept {
            self.stood = Stood { input: false, text: false, owed };
            out.push(Out::End);
        } else {
            self.back(turn.opened)?;
            self.stood = turn.before;
            // Cut short before it had written anything, it did not choose to keep quiet.
            if !turn.note.cut {
                out.push(Out::Quiet);
            }
        }
        turn.note.until = now;
        self.openings.push(turn.note);
        self.looked = false;
        Ok(())
    }

    /// The user's words stop the model where it is. What it had said stays. A call it had not finished is taken back,
    /// and a thought is closed as far as it got.
    fn interrupt(&mut self, now: f64, out: &mut Vec<Out>) -> Result<()> {
        let Some(mut turn) = self.turn.take() else { return Ok(()) };
        turn.note.cut = true;
        let owed = match turn.part {
            Writing::Thought { .. } => CUT,
            Writing::Words => END,
            Writing::Call { mark, .. } => {
                if turn.note.kept {
                    self.back(mark)?;
                }
                END
            }
        };
        self.finish(turn, owed, now, out)
    }

    /// Passes on what the model wrote, as whole characters: a token may end in the middle of one.
    fn put(&mut self, token: u32, out: &mut Vec<Out>, words: bool) {
        self.partial.extend(self.tok.token_bytes(token));
        let whole = match std::str::from_utf8(&self.partial) {
            Ok(_) => self.partial.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => self.partial.len(),
        };
        if whole > 0 {
            let text = String::from_utf8_lossy(&self.partial[..whole]).into_owned();
            self.partial.drain(..whole);
            out.push(if words { Out::Say(text) } else { Out::Think(text) });
        }
    }

    /// Passes on whatever is left when a thought or the model's words end.
    fn flush(&mut self, out: &mut Vec<Out>, words: bool) {
        if !self.partial.is_empty() {
            let text = String::from_utf8_lossy(&self.partial).into_owned();
            self.partial.clear();
            out.push(if words { Out::Say(text) } else { Out::Think(text) });
        }
    }

    /// Whether the place an action points at looks different now from what the model was shown.
    fn target_moved(&self, action: &Action) -> bool {
        let newest = self.slot.as_ref().or(self.encoded.as_ref().map(|e| &e.frame));
        match (self.shown.has(), newest) {
            (Some(old), Some(new)) => action.targets().iter().any(|&p| difference(old, &new.image, p) > self.set.target_change),
            _ => false,
        }
    }

    // ------------------------------------------------------------ model calls, recorded

    fn read(&mut self, parts: &[Part<M::Picture>]) -> Result<()> {
        if let Some(r) = &mut self.recorder {
            let parts = parts.iter().map(|p| match p {
                Part::Text(t) => json!(t),
                Part::Picture(_) => json!("picture"),
            });
            r.line(json!({ "read": parts.collect::<Vec<_>>() }))?;
        }
        self.mind.read(parts)
    }

    fn write(&mut self) -> Result<u32> {
        let t = self.mind.write()?;
        if let Some(r) = &mut self.recorder {
            r.line(json!({ "wrote": t }))?;
        }
        Ok(t)
    }

    fn chance(&mut self, token: u32) -> Result<f32> {
        let chance = self.mind.chance(token)?;
        if let Some(r) = &mut self.recorder {
            r.line(json!({ "chance": chance }))?;
        }
        Ok(chance)
    }

    fn back(&mut self, to: M::Mark) -> Result<()> {
        if let Some(r) = &mut self.recorder {
            r.line(json!("back"))?;
        }
        self.mind.back(to)
    }

    fn record_out(&mut self, out: &[Out]) -> Result<()> {
        if let Some(r) = &mut self.recorder {
            for o in out {
                r.out(o)?;
            }
        }
        Ok(())
    }
}

/// Average difference, 0 to 255, in a small area around a point. The two pictures may differ in size.
pub fn difference(a: &Image, b: &Image, at: Point) -> f32 {
    const CELLS: usize = 8;
    const REACH: f32 = 0.016; // of the screen, on each side: about 30 of 1920 pixels
    let span = |p: u16, i: usize, n: usize| {
        let low = p as f32 / 1000.0 - REACH + 2.0 * REACH * i as f32 / CELLS as f32;
        let from = (low * n as f32).round().clamp(0.0, n as f32 - 1.0) as usize;
        let to = ((low + 2.0 * REACH / CELLS as f32) * n as f32).round().clamp(from as f32 + 1.0, n as f32) as usize;
        from..to
    };
    let cell = |img: &Image, cx: usize, cy: usize| -> [f32; 3] {
        let (mut sum, mut n) = ([0.0f32; 3], 0.0f32);
        let xs = span(at.0, cx, img.width);
        for y in span(at.1, cy, img.height) {
            let base = y * img.width;
            for x in xs.clone() {
                let p = &img.rgb[(base + x) * 3..];
                (sum[0], sum[1], sum[2], n) = (sum[0] + p[0] as f32, sum[1] + p[1] as f32, sum[2] + p[2] as f32, n + 1.0);
            }
        }
        [sum[0] / n, sum[1] / n, sum[2] / n]
    };
    let mut sum = 0.0;
    for cy in 0..CELLS {
        for cx in 0..CELLS {
            let (ca, cb) = (cell(a, cx, cy), cell(b, cx, cy));
            sum += (ca[0] - cb[0]).abs() + (ca[1] - cb[1]).abs() + (ca[2] - cb[2]).abs();
        }
    }
    sum / (CELLS * CELLS * 3) as f32
}
