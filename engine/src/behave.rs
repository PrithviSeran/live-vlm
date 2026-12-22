//! The behaviour check: does the model do the same thing when it is given only the squares that changed as when it is
//! given the whole screen every time? And does it speak, act and keep quiet where it should?
//!
//! A case is a task and the moments it passes through, each with what is right there: one action, words for the
//! user, or nothing. The case is run through the real loop twice, with the same model:
//!
//! - **squares:** the engine as it is. After the first screen the model is given only the squares that changed.
//! - **whole:** the control. Every frame is the whole screen, the way stock Qwen4 has always been shown pictures.
//! - **placed:** a second control, to tell the vision encoder's part from the language model's. The encoder is given
//!   the whole screen, and the model only the squares that changed, with the values they have inside the whole screen.
//!
//! At each moment the model gets its opening and writes what it likes, and that answer is kept and judged. Then its
//! answer is taken back and the right one is written in its place, so the next moment comes and both runs go on from
//! the same history. One early slip therefore does not spoil the steps after it, and each step is a fair comparison.
//! What it thinks before answering is its own, and stays.
//!
//! Nothing here changes the engine: the control and the taking-back are a wrapper round the model, outside `stream`.

use crate::action::Action;
use crate::patches::{Rect, UNIT};
use crate::session::{Encoded, Session};
use crate::standin::{Real, Scripted};
use crate::stream::{Event, Frame, FrameMode, Mind, Out, Part, Settings, Stream};
use crate::tokenizer::Tokenizer;
use crate::model::{Positions, text_positions};
use crate::vision::{Image, some_positions};
use anyhow::{Context, Result, ensure};
use candle_core::Tensor;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

// ---------------------------------------------------------------- cases

#[derive(Debug, Clone, Deserialize)]
pub struct Case {
    pub name: String,
    /// What the user types at the start. Empty if the case starts with something said, or with nothing at all.
    pub task: String,
    pub steps: Vec<Step>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Step {
    /// A picture of the whole screen, as a file name beside the list of cases. If it is the screen of the step before,
    /// nothing on the screen has changed and no picture is sent.
    pub screen: String,
    /// Words the user types before the model answers on this step.
    #[serde(default)]
    pub typed: Option<String>,
    /// Words spoken near the computer before the model answers. If the screen changes on this step too, it changes
    /// halfway through them.
    #[serde(default)]
    pub heard: Option<String>,
    pub expect: Expect,
}

/// What is right at one moment.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Expect {
    /// Anywhere inside this box: left, top, right, bottom, in pixels.
    Click([usize; 4]),
    Type(String),
    /// Names for the same key are separated by `|`, as in `enter|return`.
    Key(String),
    /// Down if positive, up if negative.
    Scroll(i32),
    /// Words for the user and no action: an answer, or a question because something needed is missing. Any words
    /// count. These are the ones that go in the history.
    Speaks(String),
    /// Nothing at all: what was seen or heard was not for the model.
    Quiet,
    /// No action. The task is finished, or the user said to stop. Words are allowed.
    Still,
}

impl Expect {
    /// The right action, if this is one: a click goes to the middle of the box.
    fn action(&self, width: usize, height: usize) -> Option<Action> {
        let share = |v: usize, size: usize| ((v * 1000 + (size - 1) / 2) / (size - 1)) as u16;
        Some(match self {
            Expect::Click([x0, y0, x1, y1]) => Action::Click((share((x0 + x1) / 2, width), share((y0 + y1) / 2, height))),
            Expect::Type(text) => Action::Type(text.clone()),
            Expect::Key(combo) => Action::Key(combo.split('|').next().unwrap_or(combo).split('+').map(str::to_string).collect()),
            Expect::Scroll(n) => Action::Scroll((500, 500), *n),
            _ => return None,
        })
    }

    /// The right answer as the model would write it after its thought, for the history. Nothing, where the right
    /// thing is to keep quiet or to do nothing.
    pub fn written(&self, width: usize, height: usize) -> String {
        match (self, self.action(width, height)) {
            (_, Some(action)) => action.written(),
            (Expect::Speaks(words), _) => words.clone(),
            _ => String::new(),
        }
    }

    /// The same as tokens, with the end of the turn.
    pub fn tokens(&self, tok: &Tokenizer, width: usize, height: usize) -> Vec<u32> {
        self.tokens_in(tok, width, height, &[], false)
    }

    /// Ground-truth tokens for multi-step history. When `use_local` is true (region-crop Variant B) and a click/scroll
    /// target falls inside the most recent active non-full crop region, formats the call with `region = id` and
    /// crop-local coordinates so subsequent steps see consistent in-context examples.
    pub fn tokens_in(&self, tok: &Tokenizer, width: usize, height: usize, regions: &[Option<Rect>], use_local: bool) -> Vec<u32> {
        let mut ids = match (self, self.action(width, height)) {
            (_, Some(action)) => {
                if use_local {
                    if let Some((local, region)) = localize_action(&action, regions) {
                        local.tokens_in(tok, Some(region))
                    } else {
                        action.tokens_in(tok, Some(0))
                    }
                } else {
                    action.tokens(tok)
                }
            }
            (Expect::Speaks(words), _) => tok.text(words),
            _ => vec![],
        };
        ids.extend(tok.scaffold("<|im_end|>"));
        ids
    }

    /// The same for people to read.
    pub fn line(&self, width: usize, height: usize) -> String {
        match (self, self.action(width, height)) {
            (_, Some(action)) => action.short(),
            (Expect::Speaks(_), _) => "speak".into(),
            (Expect::Quiet, _) => "keep quiet".into(),
            _ => "no action".into(),
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Expect::Click(_) | Expect::Scroll(_) => "click or scroll",
            Expect::Type(_) | Expect::Key(_) => "type or key",
            Expect::Speaks(_) => "speak to the user",
            Expect::Quiet => "keep quiet",
            Expect::Still => "no action",
        }
    }

    /// Whether what the model wrote is right. Of its actions only the first counts: that is the one that would fire
    /// first.
    pub fn met(&self, answer: &str, width: usize, height: usize) -> bool {
        self.met_in(answer, width, height, &[])
    }

    /// Same as [`Expect::met`], resolving any `region` parameter against `regions`.
    pub fn met_in(&self, answer: &str, width: usize, height: usize, regions: &[Option<Rect>]) -> bool {
        let (words, calls) = parts_in(answer, regions);
        let pixel = |p: u16, size: usize| p as usize * (size - 1) / 1000;
        match (self, calls.first()) {
            (Expect::Quiet, _) => answer.trim().is_empty(),
            (Expect::Still, first) => first.is_none(),
            (Expect::Speaks(_), first) => first.is_none() && !words.trim().is_empty(),
            (Expect::Click([x0, y0, x1, y1]), Some(Some(Action::Click(p)))) => (*x0..=*x1).contains(&pixel(p.0, width)) && (*y0..=*y1).contains(&pixel(p.1, height)),
            (Expect::Type(want), Some(Some(Action::Type(got)))) => want.trim().eq_ignore_ascii_case(got.trim()),
            (Expect::Key(want), Some(Some(Action::Key(got)))) => want.split('|').any(|w| w.eq_ignore_ascii_case(&got.join("+"))),
            (Expect::Scroll(want), Some(Some(Action::Scroll(_, got)))) => want.signum() == got.signum(),
            _ => false,
        }
    }
}

/// If `action` targets a point inside an active non-full crop region (newest first), returns `(crop_local_action, id)`.
fn localize_action(action: &Action, regions: &[Option<Rect>]) -> Option<(Action, usize)> {
    let find = |p: (u16, u16)| {
        regions.iter().enumerate().skip(1).rev().find_map(|(id, rect)| {
            let r = (*rect)?;
            if r == Rect::FULL {
                return None;
            }
            r.unmap(p).map(|local| (local, id))
        })
    };
    match *action {
        Action::Click(p) => find(p).map(|(lp, id)| (Action::Click(lp), id)),
        Action::Double(p) => find(p).map(|(lp, id)| (Action::Double(lp), id)),
        Action::Right(p) => find(p).map(|(lp, id)| (Action::Right(lp), id)),
        Action::Scroll(p, n) => find(p).map(|(lp, id)| (Action::Scroll(lp, n), id)),
        _ => None,
    }
}

/// What the model wrote, taken apart: its words up to the first call, and each call it made, or nothing in place of
/// one that cannot be read.
pub fn parts(answer: &str) -> (String, Vec<Option<Action>>) {
    parts_in(answer, &[])
}

pub fn parts_in(answer: &str, regions: &[Option<Rect>]) -> (String, Vec<Option<Action>>) {
    let mut pieces = answer.split("<tool_call>");
    let words = pieces.next().unwrap_or("").to_string();
    let resolve = |p: &str| {
        let raw = p.split("</tool_call>").next().unwrap_or(p);
        Action::parse_with_region(raw).and_then(|(a, r)| a.resolve(r, regions))
    };
    (words, pieces.map(resolve).collect())
}

/// What the model wrote, in one short line for people to read.
pub fn brief(answer: &str) -> String {
    brief_in(answer, &[])
}

pub fn brief_in(answer: &str, regions: &[Option<Rect>]) -> String {
    let (words, calls) = parts_in(answer, regions);
    let mut out: Vec<String> = vec![];
    if !words.trim().is_empty() {
        out.push(format!("says {:?}", words.trim().chars().take(60).collect::<String>()));
    }
    out.extend(calls.iter().map(|c| c.as_ref().map_or("a call that cannot be read".into(), Action::short)));
    if out.is_empty() { "nothing".into() } else { out.join(", then ") }
}

/// Whether two answers come to the same thing. Two clicks count as the same within 15 of the 1000 units, about the
/// size of a small button. Without an action, both spoke or both kept quiet.
pub fn same(a: &str, b: &str) -> bool {
    same_in(a, &[], b, &[])
}

pub fn same_in(a: &str, a_regions: &[Option<Rect>], b: &str, b_regions: &[Option<Rect>]) -> bool {
    let ((said_a, calls_a), (said_b, calls_b)) = (parts_in(a, a_regions), parts_in(b, b_regions));
    match (calls_a.first(), calls_b.first()) {
        (Some(Some(Action::Click(p))), Some(Some(Action::Click(q)))) => p.0.abs_diff(q.0) <= 15 && p.1.abs_diff(q.1) <= 15,
        (Some(Some(a)), Some(Some(b))) => a == b,
        (None, None) => said_a.trim().is_empty() == said_b.trim().is_empty(),
        _ => false,
    }
}

/// Reads `cases.json` and every screen it names. All the screens of a case have to be one size, in whole squares.
pub fn load(folder: &Path) -> Result<Vec<(Case, Vec<Arc<Image>>)>> {
    let list = folder.join("cases.json");
    let cases: Vec<Case> = serde_json::from_str(&std::fs::read_to_string(&list).with_context(|| format!("reading {}", list.display()))?)?;
    let mut out = vec![];
    for case in cases {
        let mut screens = vec![];
        for step in &case.steps {
            let bytes = std::fs::read(folder.join(&step.screen)).with_context(|| format!("reading {}", step.screen))?;
            screens.push(Arc::new(crate::recorder::decode_png(&bytes)?));
        }
        let first = screens.first().with_context(|| format!("{} has no steps", case.name))?;
        ensure!(first.width.is_multiple_of(UNIT) && first.height.is_multiple_of(UNIT), "{}: the screen is not whole squares", case.name);
        ensure!(screens.iter().all(|s| (s.width, s.height) == (first.width, first.height)), "{}: screens differ in size", case.name);
        check(&case, &screens)?;
        out.push((case, screens));
    }
    Ok(out)
}

/// Every step has to give the model something new, or it would get no opening there.
pub fn check(case: &Case, screens: &[Arc<Image>]) -> Result<()> {
    ensure!(case.steps[0].typed.is_none(), "{}: what is typed on the first step is the task", case.name);
    for n in 1..case.steps.len() {
        let step = &case.steps[n];
        let prompted = screens[n] != screens[n - 1] || step.typed.is_some() || step.heard.is_some();
        ensure!(prompted, "{} step {n}: the screen is the same and nobody says anything, so the model would be given nothing", case.name);
    }
    Ok(())
}

// ---------------------------------------------------------------- wrappers round the model

/// A model that can be made to have written a given token, so the history can be set.
pub trait Given: Mind {
    fn given(&mut self, token: u32) -> Result<()>;
    /// Of a picture encoded whole, these squares only, counted row by row.
    fn keep(&self, whole: Self::Picture, squares: &[usize]) -> Result<Self::Picture>;
}

impl Given for Real {
    fn given(&mut self, token: u32) -> Result<()> {
        self.session.write_given(token)
    }

    fn keep(&self, whole: Encoded, squares: &[usize]) -> Result<Encoded> {
        let rows = Tensor::from_vec(squares.iter().map(|&s| s as u32).collect::<Vec<_>>(), squares.len(), whole.tokens.device())?;
        Ok(Encoded { tokens: whole.tokens.index_select(&rows, 0)?, only: Some(squares.to_vec()), ..whole })
    }
}

impl Given for Scripted {
    fn given(&mut self, token: u32) -> Result<()> {
        self.push_given(token);
        Ok(())
    }

    fn keep(&self, _: usize, squares: &[usize]) -> Result<usize> {
        Ok(squares.len())
    }
}

/// What the model is shown each time the screen has changed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shown {
    /// The squares that changed, encoded with nothing around them. This is the engine.
    Squares,
    /// The whole screen.
    Whole,
    /// The squares that changed, with the values the encoder gives them when it is given the whole screen.
    Placed,
    /// Tight padded rectangular crops prefixed with `[x0, y0, x1, y1]` bboxes; full-screen click coordinates (Variant A).
    RegionsAbsolute,
    /// Tight padded rectangular crops prefixed with region ID + bbox; optional `region=N` local click coordinates (Variant B).
    Regions,
}

/// What the model did at one moment.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Answer {
    /// What it wrote after its thought, up to the end of its turn, before that was taken back.
    pub text: String,
    /// Active regions at the moment this answer was produced (empty outside region-crop modes).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<Option<Rect>>,
    /// How many squares of the screen it was given before answering, and how many tokens it wrote.
    pub squares: usize,
    pub wrote: usize,
    /// What it thought before answering. This is its own and is not replaced.
    pub thought: String,
    pub thought_tokens: usize,
    /// Its own chance, from 0 to 1, of ending its turn without writing anything, where its answer begins.
    pub quiet: Option<f32>,
    /// Real seconds, on whatever this runs on: preparing the squares, reading them, thinking, and writing the answer.
    pub encode_s: f64,
    pub read_s: f64,
    pub think_s: f64,
    pub write_s: f64,
    /// Everything the model had read and written when it began this turn, in order.
    #[serde(skip)]
    pub before: Vec<Item>,
}

/// One thing the model read or wrote: a token, or what it was shown of a screen.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Token(u32),
    /// Which of the case's screens, and which of its squares, counted row by row.
    Picture { screen: usize, squares: Vec<usize> },
}

#[derive(Default)]
struct Notes {
    answers: Vec<Answer>,
    /// Every thought, in order.
    thought: String,
    /// Everything the model read and wrote, in order.
    log: Vec<Item>,
    next: Answer,
}

/// Keeps what the model answers at each moment, then replaces the answer with the right one.
struct Forced<M: Given> {
    inner: M,
    tok: Arc<Tokenizer>,
    /// Ground-truth expectations for each step and screen size (formatted dynamically when region-local is active).
    expects: Vec<Expect>,
    size: (usize, usize),
    notes: Arc<Mutex<Notes>>,
    regions_now: Arc<Mutex<Vec<Option<Rect>>>>,
    /// Whatever squares the engine asks for, what the model is shown of them.
    shown: Shown,
    pending: VecDeque<u32>,
    /// Each place the loop may go back to, with how long the record was then.
    marks: Vec<(M::Mark, usize)>,
    thinking: bool,
    /// The case's screens, to say which one a picture is of.
    screens: Vec<Arc<Image>>,
    /// How long the record was when the model's turn was opened.
    began: usize,
    open: Vec<u32>,
    close: u32,
    end: u32,
}

/// The longest answer that is kept. A call is about forty tokens.
pub const LONGEST: usize = 128;

impl<M: Given> Mind for Forced<M> {
    type Mark = M::Mark;
    type Picture = (M::Picture, usize, Vec<usize>);

    fn encode(&mut self, image: &Image, squares: &[usize]) -> Result<Self::Picture> {
        let all: Vec<usize> = (0..(image.width / UNIT) * (image.height / UNIT)).collect();
        let start = Instant::now();
        let (picture, given) = match self.shown {
            Shown::Squares | Shown::Regions | Shown::RegionsAbsolute => (self.inner.encode(image, squares)?, squares.to_vec()),
            Shown::Whole => (self.inner.encode(image, &all)?, all),
            Shown::Placed => {
                let whole = self.inner.encode(image, &all)?;
                (self.inner.keep(whole, squares)?, squares.to_vec())
            }
        };
        self.inner.sync_picture(&picture)?;
        self.notes.lock().unwrap().next.encode_s += start.elapsed().as_secs_f64();
        let screen = self.screens.iter().position(|s| **s == *image).context("the model was shown a picture that is not one of the case's screens")?;
        Ok((picture, screen, given))
    }

    fn encode_full(&mut self, image: &Image) -> Result<Self::Picture> {
        let start = Instant::now();
        let picture = self.inner.encode_full(image)?;
        self.inner.sync_picture(&picture)?;
        self.notes.lock().unwrap().next.encode_s += start.elapsed().as_secs_f64();
        let n = (image.width / UNIT) * (image.height / UNIT);
        let screen = self.screens.iter().position(|s| **s == *image).unwrap_or(0);
        Ok((picture, screen, (0..n).collect()))
    }

    fn read(&mut self, parts: &[Part<Self::Picture>]) -> Result<()> {
        let start = Instant::now();
        let inner_parts: Vec<Part<M::Picture>> = parts
            .iter()
            .map(|p| match p {
                Part::Text(ids) => Part::Text(ids.clone()),
                Part::Picture((pic, _, _)) => Part::Picture(pic),
            })
            .collect();
        self.inner.read(&inner_parts)?;
        // The loop has gone on. Whatever was left of a forced answer is not wanted.
        self.pending.clear();
        let mut notes = self.notes.lock().unwrap();
        notes.next.read_s += start.elapsed().as_secs_f64();
        for part in parts {
            match part {
                Part::Text(ids) => {
                    notes.log.extend(ids.iter().map(|&t| Item::Token(t)));
                    // The loop opens a turn either with `<think>` (adaptive/auto) or `<think></think>` (`ThinkMode::Off`
                    // / `Adaptive { followup_max: 0 }`).
                    let closed_len = self.open.len() + 1;
                    if ids.len() >= closed_len && ids[ids.len() - closed_len..ids.len() - 1] == self.open[..] && ids[ids.len() - 1] == self.close {
                        self.thinking = false;
                        self.began = notes.log.len();
                    } else if ids.ends_with(&self.open) {
                        self.thinking = true;
                        self.began = notes.log.len();
                    } else if ids.last() == Some(&self.close) {
                        self.thinking = false;
                    }
                }
                Part::Picture((_, screen, squares)) => {
                    notes.next.squares += squares.len();
                    notes.log.push(Item::Picture { screen: *screen, squares: squares.clone() });
                }
            }
        }
        Ok(())
    }

    fn write(&mut self) -> Result<u32> {
        if self.thinking {
            // The thought is the model's own. If it ends its turn inside the thought, the thought is closed in its
            // place, so that the answer after it can still be judged and set right.
            let (mark, start) = (self.inner.mark(), Instant::now());
            let mut t = self.inner.write()?;
            if t == self.end {
                self.inner.back(mark)?;
                self.inner.given(self.close)?;
                t = self.close;
            }
            let mut notes = self.notes.lock().unwrap();
            notes.next.think_s += start.elapsed().as_secs_f64();
            notes.log.push(Item::Token(t));
            if t == self.close {
                self.thinking = false;
            } else {
                let piece = self.tok.decode(&[t]);
                notes.thought.push_str(&piece);
                notes.next.thought.push_str(&piece);
                notes.next.thought_tokens += 1;
            }
            return Ok(t);
        }
        if self.pending.is_empty() {
            // The model's own answer, kept and then taken back.
            let (mark, start, mut own) = (self.inner.mark(), Instant::now(), vec![]);
            while own.len() < LONGEST {
                match self.inner.write()? {
                    t if t == self.end => break,
                    t => own.push(t),
                }
            }
            self.inner.back(mark)?;
            let mut notes = self.notes.lock().unwrap();
            let step = notes.answers.len();
            let mut answer = std::mem::take(&mut notes.next);
            let active_regions = self.regions_now.lock().unwrap().clone();
            (answer.text, answer.wrote, answer.write_s) = (self.tok.decode(&own), own.len(), start.elapsed().as_secs_f64());
            if self.shown == Shown::Regions {
                answer.regions = active_regions.clone();
            }
            answer.before = notes.log[..self.began].to_vec();
            notes.answers.push(answer);
            let use_local = self.shown == Shown::Regions;
            self.pending = self
                .expects
                .get(step)
                .map(|e| e.tokens_in(&self.tok, self.size.0, self.size.1, &active_regions, use_local))
                .unwrap_or_else(|| vec![self.end])
                .into();
        }
        let t = self.pending.pop_front().unwrap();
        self.inner.given(t)?;
        self.notes.lock().unwrap().log.push(Item::Token(t));
        Ok(t)
    }

    /// The model's own chance, before its answer is replaced.
    fn chance(&mut self, token: u32) -> Result<f32> {
        let chance = self.inner.chance(token)?;
        self.notes.lock().unwrap().next.quiet = Some(chance);
        Ok(chance)
    }

    fn mark(&mut self) -> M::Mark {
        let mark = self.inner.mark();
        self.marks.push((mark, self.notes.lock().unwrap().log.len()));
        mark
    }

    /// What the loop takes back, such as an opening in which nothing was written, leaves the record too: the record
    /// is what the model is left with.
    fn back(&mut self, to: M::Mark) -> Result<()> {
        self.pending.clear();
        if let Some(at) = self.marks.iter().rposition(|m| m.0 == to) {
            self.notes.lock().unwrap().log.truncate(self.marks[at].1);
            self.marks.truncate(at + 1);
        }
        self.inner.back(to)
    }
}

// ---------------------------------------------------------------- one run

#[derive(Debug, Clone, Serialize)]
pub struct Outcome {
    /// One for each moment the model answered at.
    pub answers: Vec<Answer>,
    /// Everything it thought, in order. Each answer also carries the thought before it.
    pub thought: String,
    /// Everything the model read and wrote, with each picture as a count of squares.
    pub transcript: String,
    /// Whether the run reached the end of the case. If not, why.
    pub stopped: Option<String>,
}

/// Runs one case through the loop with this model: as the engine does it, or as one of the two controls. The next
/// screen, and whatever is typed with it, comes 0.3 seconds after each answer, on a clock that is made up: how long
/// the model really takes is measured separately and decides nothing.
///
/// What is said comes as speech does: a word every 0.3 seconds, and the pause noticed 0.6 seconds after the last one.
/// A screen that changes on a step where something is said changes halfway through the phrase, so the model is given
/// some words, then squares, then the rest of the words, all in one turn.
pub fn run<M: Given>(mind: M, tok: Arc<Tokenizer>, system: &[u32], mut set: Settings, case: &Case, screens: &[Arc<Image>], shown: Shown) -> Result<Outcome> {
    let (width, height) = (screens[0].width, screens[0].height);
    if matches!(shown, Shown::Regions | Shown::RegionsAbsolute) {
        set.frame_mode = FrameMode::Regions;
    }
    let notes = Arc::new(Mutex::new(Notes::default()));
    let regions_now = Arc::new(Mutex::new(vec![Some(Rect::FULL)]));
    let forced = Forced {
        inner: mind,
        expects: case.steps.iter().map(|s| s.expect.clone()).collect(),
        size: (width, height),
        notes: notes.clone(),
        regions_now: regions_now.clone(),
        shown,
        pending: VecDeque::new(),
        marks: vec![],
        thinking: false,
        screens: screens.to_vec(),
        began: 0,
        open: tok.scaffold("<think>"),
        close: tok.control("</think>")?,
        end: tok.control("<|im_end|>")?,
        tok: tok.clone(),
    };
    let mut stream = Stream::new(forced, tok.clone(), system, set, None)?;
    let frame = |at: f64, n: usize| (at, Event::Frame(Frame { at, image: screens[n].clone() }));
    // A phrase as it is spoken, from `at` on. Returns when its middle is.
    let say = |events: &mut Vec<(f64, Event)>, phrase: &str, at: f64| {
        let words: Vec<&str> = phrase.split_whitespace().collect();
        events.extend(words.iter().enumerate().map(|(i, w)| (at + WORD * i as f64, Event::Word(w.to_string()))));
        events.push((at + WORD * (words.len() - 1) as f64 + QUIET, Event::Pause));
        at + WORD * (words.len() / 2) as f64 - WORD / 2.0
    };
    // The first screen and the first words come together, so the model's first opening has both.
    let mut events = vec![frame(0.0, 0)];
    if let Some(phrase) = &case.steps[0].heard {
        say(&mut events, phrase, 0.0);
    }
    if !case.task.is_empty() {
        events.push((0.0, Event::Typed(case.task.clone())));
    }
    // `next` is the first step whose screen and words have not been sent yet, and `sent` the last screen that was.
    let (mut now, mut next, mut sent, mut stopped) = (0.0, 1, 0, None);
    for _ in 0..1_000_000 {
        events.sort_by(|a, b| a.0.total_cmp(&b.0));
        if events.first().is_some_and(|e| e.0 <= now) {
            let (at, event) = events.remove(0);
            stream.deliver(event, at)?;
            continue;
        }
        let answered = stream.openings.len();
        let (worked, out) = stream.step(now)?;
        *regions_now.lock().unwrap() = stream.regions().to_vec();
        for o in &out {
            match o {
                Out::Act { id, .. } => events.push((now + 0.03, Event::Performed { id: *id, at: now + 0.03 })),
                Out::Cancelled(_) => stopped = Some(format!("{o:?}")),
                _ => {}
            }
        }
        // The model has had its opening at this moment, and the next moment begins.
        if stream.openings.len() > answered {
            if stream.openings.len() >= case.steps.len() {
                break;
            }
            let (step, mut at) = (&case.steps[next], now + 0.3);
            if let Some(phrase) = &step.heard {
                at = say(&mut events, phrase, at);
            }
            if screens[next] != screens[sent] {
                events.push(frame(at, next));
                sent = next;
            }
            events.extend(step.typed.clone().map(|words| (at, Event::Typed(words))));
            next += 1;
        }
        if stopped.is_some() {
            break;
        }
        if worked {
            now += 0.001;
        } else if let Some(next) = events.first().map(|e| e.0).into_iter().chain(stream.wake()).reduce(f64::min) {
            now = next.max(now + 1e-9);
        } else {
            stopped = Some("the model was waiting and nothing more was going to happen".into());
            break;
        }
    }
    let notes = notes.lock().unwrap();
    if stopped.is_none() && notes.answers.len() != case.steps.len() {
        stopped = Some(format!("answered at {} of {} moments", notes.answers.len(), case.steps.len()));
    }
    let mut transcript = String::new();
    let mut ids = vec![];
    for item in &notes.log {
        match item {
            Item::Token(t) => ids.push(*t),
            Item::Picture { squares, .. } => {
                transcript.push_str(&tok.decode(&ids));
                transcript.push_str(&format!("[{} squares]", squares.len()));
                ids.clear();
            }
        }
    }
    transcript.push_str(&tok.decode(&ids));
    Ok(Outcome { answers: notes.answers.clone(), thought: notes.thought.clone(), transcript, stopped })
}

/// What the model was given, laid out as the session lays it out: an id and three positions for every token, a
/// picture's tokens all having the picture's id. `starts` is where each item begins, and `next` the position of
/// whatever comes after.
pub struct Laid {
    pub ids: Vec<u32>,
    pub positions: Positions,
    pub starts: Vec<u32>,
    pub next: u32,
}

/// Lays out a record for screens of `rows` x `cols` squares.
pub fn lay(items: &[Item], image_token: u32, rows: usize, cols: usize) -> Laid {
    let mut laid = Laid { ids: vec![], positions: Positions::default(), starts: vec![], next: 0 };
    for item in items {
        laid.starts.push(laid.next);
        let (ids, (positions, next)) = match item {
            Item::Token(t) => (vec![*t], (text_positions(laid.next, 1), laid.next + 1)),
            Item::Picture { squares, .. } => (vec![image_token; squares.len()], some_positions(laid.next, rows, cols, squares)),
        };
        laid.ids.extend(ids);
        (0..3).for_each(|a| laid.positions[a].extend(&positions[a]));
        laid.next = next;
    }
    laid
}

/// The made-up pace of speech: a word every `WORD` seconds, and a pause noticed `QUIET` seconds after the last.
pub const WORD: f64 = 0.3;
pub const QUIET: f64 = 0.6;

/// A fresh conversation with the real model.
pub fn real(model: &Arc<crate::model::Model>, vision: &Arc<crate::vision::Vision>, image_token: u32) -> Result<Real> {
    Ok(Real { session: Session::new(model.clone(), Some(vision.clone()), image_token, 0)?, vision: vision.clone(), pick: crate::session::Pick::Best })
}

/// A script for the stand-in that gets this case right. At each opening it works out, from what the model has been
/// given so far, which moment of the case this is, and writes the right answer for it, unless it has answered that
/// moment already. A moment has come once its picture, its typed words and the last word of what was said have all
/// arrived: until then, as at an opening in the middle of a sentence, it keeps quiet.
pub fn knows(case: &Case, screens: &[Arc<Image>]) -> crate::standin::Script {
    let (width, height) = (screens[0].width, screens[0].height);
    let plain = |word: &str| word.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_lowercase();
    // For each moment: how many pictures the model has been given by then, what was typed, the last word of what was
    // said, and what is right.
    let (mut moments, mut pictures) = (vec![], 0);
    for (n, step) in case.steps.iter().enumerate() {
        pictures += (n == 0 || screens[n] != screens[n - 1]) as usize;
        let typed = if n == 0 { Some(case.task.clone()).filter(|t| !t.is_empty()) } else { step.typed.clone() };
        let last = step.heard.as_ref().and_then(|h| h.split_whitespace().last()).map(plain);
        moments.push((pictures, typed, last, step.expect.written(width, height)));
    }
    Box::new(move |context: &str| {
        // The instructions are not part of what happened, and neither is the turn being opened.
        let already_closed = context.ends_with("<|im_start|>assistant\n<think></think>");
        let given = context.split_once("<|im_start|>user\n").map_or("", |c| c.1);
        let given = given
            .strip_suffix("<|im_start|>assistant\n<think></think>")
            .or_else(|| given.strip_suffix("<|im_start|>assistant\n<think>"))
            .unwrap_or(given);
        // Where each picture ends, and each word that was heard, with where it ends.
        let seen: Vec<usize> = given.match_indices("<|vision_end|>").map(|m| m.0).collect();
        let mut heard = vec![];
        for (at, _) in given.match_indices("Heard:") {
            // What was heard runs to the end of its line. A picture that arrived in the middle of it is not part of it.
            let end = at + given[at..].find("<|im_end|>").unwrap_or(given.len() - at);
            let mut from = at;
            while from < end {
                let picture = given[from..end].find("<|vision_start|>").map_or(end, |n| from + n);
                let line = given[from..picture].split('\n').next().unwrap();
                let mut word_end = from;
                for word in line.split_whitespace() {
                    word_end += given[word_end..].find(word).unwrap() + word.len();
                    heard.push((plain(word), word_end));
                }
                if from + line.len() < picture {
                    break;
                }
                from = given[picture..end].find("<|vision_end|>").map_or(end, |n| picture + n + "<|vision_end|>".len());
            }
        }
        // The last moment all of which has arrived, and where in the conversation it was complete.
        let (mut now, mut typed_from, mut heard_from) = (None, 0, 0);
        for (n, (pictures, typed, last, _)) in moments.iter().enumerate() {
            let Some(&(mut at)) = seen.get(pictures - 1) else { break };
            if let Some(words) = typed {
                let Some(found) = given[typed_from..].find(words.as_str()) else { break };
                typed_from += found + words.len();
                at = at.max(typed_from);
            }
            if let Some(last) = last {
                let Some(found) = heard[heard_from..].iter().position(|w| w.0 == *last) else { break };
                heard_from += found + 1;
                at = at.max(heard[heard_from - 1].1);
            }
            now = Some((n, at));
        }
        let prefix = if already_closed { "" } else { "</think>" };
        match now {
            // A turn of its own since then is its answer, whatever became of it.
            Some((n, at)) if !given[at..].contains("<|im_start|>assistant") => format!("{prefix}{}<|im_end|>", moments[n].3),
            _ => format!("{prefix}<|im_end|>"),
        }
    })
}

// ---------------------------------------------------------------- the report

#[derive(Debug, Serialize)]
pub struct StepReport {
    pub case: String,
    pub step: usize,
    pub screen: String,
    pub expect: String,
    pub kind: &'static str,
    pub whole: Answer,
    pub squares: Answer,
    pub whole_right: bool,
    pub squares_right: bool,
    pub same: bool,
}

/// Puts the two runs of a case side by side, one line for each moment.
pub fn compare(case: &Case, screens: &[Arc<Image>], whole: &Outcome, squares: &Outcome) -> Vec<StepReport> {
    let (width, height) = (screens[0].width, screens[0].height);
    let blank = Answer::default;
    case.steps
        .iter()
        .enumerate()
        .map(|(n, step)| {
            let (w, s) = (whole.answers.get(n).cloned().unwrap_or_else(blank), squares.answers.get(n).cloned().unwrap_or_else(blank));
            StepReport {
                case: case.name.clone(),
                step: n,
                screen: step.screen.clone(),
                expect: step.expect.line(width, height),
                kind: step.expect.kind(),
                whole_right: step.expect.met_in(&w.text, width, height, &w.regions),
                squares_right: step.expect.met_in(&s.text, width, height, &s.regions),
                same: same_in(&w.text, &w.regions, &s.text, &s.regions),
                whole: w,
                squares: s,
            }
        })
        .collect()
}

/// Indices of moments after each case's first pictured step (the first screen is whole in every mode).
fn later_steps(steps: &[StepReport]) -> Vec<usize> {
    let mut first: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for s in steps.iter().filter(|s| s.whole.squares > 0) {
        first.entry(&s.case).and_modify(|m| *m = (*m).min(s.step)).or_insert(s.step);
    }
    (0..steps.len()).filter(|&i| first.get(steps[i].case.as_str()).is_some_and(|&f| steps[i].step > f)).collect()
}

/// The three ways side by side. `squares` is `compare` of the whole screen with the engine's way, and `placed` is
/// `compare` of the whole screen with the squares as the encoder sees them inside the whole screen. If the placed way
/// is as right as the whole screen, what the engine's way loses is lost in the vision encoder, which was given too
/// little. If it is as wrong as the engine's way, the language model cannot read part of a picture.
pub fn three_ways(squares: &[StepReport], placed: &[StepReport]) -> String {
    let mark = |ok: bool| if ok { "right" } else { "WRONG" };
    let short = |s: &str| s.chars().take(26).collect::<String>();
    let mut out = format!("{:<22} {:>4}  {:<5} {:<26} {:<5} {:<26} {:<5} {}\n", "case", "step", "", "whole screen", "", "squares alone", "", "squares, encoded in the whole screen");
    for (s, p) in squares.iter().zip(placed) {
        out += &format!(
            "{:<22} {:>4}  {:<5} {:<26} {:<5} {:<26} {:<5} {}\n",
            s.case, s.step, mark(s.whole_right), short(&brief_in(&s.whole.text, &s.whole.regions)), mark(s.squares_right), short(&brief_in(&s.squares.text, &s.squares.regions)), mark(p.squares_right), short(&brief_in(&p.squares.text, &p.squares.regions))
        );
    }
    let later = later_steps(squares);
    let line = |name: &str, right: &dyn Fn(usize) -> bool, seconds: &dyn Fn(usize) -> f64| {
        let (all, after) = ((0..squares.len()).filter(|&i| right(i)).count(), later.iter().filter(|&&i| right(i)).count());
        let took = later.iter().map(|&i| seconds(i)).sum::<f64>() / later.len().max(1) as f64;
        format!(
            "{:<40} {:>3} of {} ({:.0}%) {:>6} of {} ({:.0}%) {:>10.2}\n",
            name, all, squares.len(), 100.0 * all as f64 / squares.len().max(1) as f64, after, later.len(), 100.0 * after as f64 / later.len().max(1) as f64, took
        )
    };
    let time = |a: &Answer| a.encode_s + a.read_s;
    out += &format!("\n{:<40} {:<18} {:<20} {}\n", "right when the model is given", "all moments", "after the first screen", "seconds to prepare and read");
    out += &line("the whole screen", &|i| squares[i].whole_right, &|i| time(&squares[i].whole));
    out += &line("changed squares, encoded alone", &|i| squares[i].squares_right, &|i| time(&squares[i].squares));
    out += &line("changed squares, encoded in the whole", &|i| placed[i].squares_right, &|i| time(&placed[i].squares));
    out
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() { f64::NAN } else { v[(v.len() - 1) / 2] }
}

/// The table and the totals, as text.
pub fn summary(steps: &[StepReport]) -> String {
    let mut out = format!("{:<22} {:>4}  {:<24} {:<5} {:<30} {:<5} {:<30} {}\n", "case", "step", "right", "", "whole screen", "", "squares only", "same");
    let mark = |ok: bool| if ok { "right" } else { "WRONG" };
    let short = |s: &str, n: usize| s.chars().take(n).collect::<String>();
    for s in steps {
        out += &format!(
            "{:<22} {:>4}  {:<24} {:<5} {:<30} {:<5} {:<30} {}\n",
            s.case, s.step, short(&s.expect, 24), mark(s.whole_right), short(&brief_in(&s.whole.text, &s.whole.regions), 30), mark(s.squares_right), short(&brief_in(&s.squares.text, &s.squares.regions), 30),
            if s.same { "same" } else { "DIFFERENT" }
        );
    }
    let n = steps.len().max(1) as f64;
    let count = |f: fn(&StepReport) -> bool| steps.iter().filter(|s| f(s)).count();
    let later: Vec<&StepReport> = later_steps(steps).into_iter().map(|i| &steps[i]).collect();
    let mean = |v: Vec<f64>| v.iter().sum::<f64>() / v.len().max(1) as f64;
    out += &format!("\n{} moments in {} cases\n", steps.len(), steps.iter().filter(|s| s.step == 0).count());
    out += &format!("right with the whole screen:   {} ({:.0}%)\n", count(|s| s.whole_right), 100.0 * count(|s| s.whole_right) as f64 / n);
    out += &format!("right with squares only:       {} ({:.0}%)\n", count(|s| s.squares_right), 100.0 * count(|s| s.squares_right) as f64 / n);
    out += &format!("the same both ways:            {} ({:.0}%)\n", count(|s| s.same), 100.0 * count(|s| s.same) as f64 / n);
    out += "\nafter the first screen, where the two ways differ in what the model is given:\n";
    let m = later.len().max(1) as f64;
    let part = |f: fn(&StepReport) -> bool| later.iter().filter(|s| f(s)).count();
    out += &format!("  right with the whole screen: {} of {} ({:.0}%)\n", part(|s| s.whole_right), later.len(), 100.0 * part(|s| s.whole_right) as f64 / m);
    out += &format!("  right with squares only:     {} of {} ({:.0}%)\n", part(|s| s.squares_right), later.len(), 100.0 * part(|s| s.squares_right) as f64 / m);
    out += &format!("  the same both ways:          {} of {} ({:.0}%)\n", part(|s| s.same), later.len(), 100.0 * part(|s| s.same) as f64 / m);
    // Moments that brought only words gave the model no picture either way, and are left out of this average.
    let pictured = || later.iter().filter(|s| s.whole.squares > 0);
    out += &format!(
        "  squares given per screen:    {:.0} whole, {:.0} squares only\n",
        mean(pictured().map(|s| s.whole.squares as f64).collect()),
        mean(pictured().map(|s| s.squares.squares as f64).collect())
    );
    out += &format!(
        "  seconds to prepare and read: {:.2} whole, {:.2} squares only (on this machine)\n",
        mean(later.iter().map(|s| s.whole.encode_s + s.whole.read_s).collect()),
        mean(later.iter().map(|s| s.squares.encode_s + s.squares.read_s).collect())
    );
    let both = || steps.iter().flat_map(|s| [&s.whole, &s.squares]);
    let wrote: usize = both().map(|a| a.wrote + a.thought_tokens).sum();
    let took: f64 = both().map(|a| a.write_s + a.think_s).sum();
    out += &format!("  tokens written a second:     {:.1} (on this machine)\n", wrote as f64 / took.max(1e-9));

    // How much the model chose to think, and what that cost before its first word.
    let thought: Vec<f64> = both().map(|a| a.thought_tokens as f64).collect();
    let thinkers = thought.iter().filter(|t| **t > 0.0).count();
    out += &format!(
        "\nthinking, which is the model's own choice: it thought at {} of {} openings; tokens of thought: median {:.0}, mean {:.0}, most {:.0}\n",
        thinkers, thought.len(), median(thought.clone()), mean(thought.clone()), thought.iter().copied().fold(0.0, f64::max)
    );
    out += &format!("  seconds of thinking before an answer: median {:.2}, mean {:.2} (on this machine)\n", median(both().map(|a| a.think_s).collect()), mean(both().map(|a| a.think_s).collect()));

    // The same count by what was right: pointing at something, writing text, speaking, or holding back.
    out += &format!("\n{:<24} {:>7} {:>12} {:>13} {:>9}\n", "by what was right", "moments", "whole right", "squares right", "same");
    for name in ["click or scroll", "type or key", "speak to the user", "keep quiet", "no action"] {
        let of: Vec<&StepReport> = steps.iter().filter(|s| s.kind == name).collect();
        let n = |f: fn(&StepReport) -> bool| of.iter().filter(|s| f(s)).count();
        out += &format!("{:<24} {:>7} {:>12} {:>13} {:>9}\n", name, of.len(), n(|s| s.whole_right), n(|s| s.squares_right), n(|s| s.same));
    }

    // Does the model's own chance of ending its turn at once tell the moments apart where it should say or do
    // nothing? If it does, a line could be drawn through it.
    let chances = |quiet: bool| -> Vec<f64> {
        let of = steps.iter().filter(|s| (s.kind == "keep quiet" || s.kind == "no action") == quiet);
        of.flat_map(|s| [s.whole.quiet, s.squares.quiet]).flatten().map(f64::from).collect()
    };
    let (still, busy) = (chances(true), chances(false));
    out += "\nthe model's own chance of ending its turn without a word, where its answer begins:\n";
    let spread = |v: &[f64]| format!("median {:.3}, lowest {:.3}, highest {:.3}, over {} openings", median(v.to_vec()), v.iter().copied().fold(f64::INFINITY, f64::min), v.iter().copied().fold(f64::NEG_INFINITY, f64::max), v.len());
    out += &format!("  where nothing was called for:   {}\n", if still.is_empty() { "no openings".into() } else { spread(&still) });
    out += &format!("  where an answer was called for: {}\n", if busy.is_empty() { "no openings".into() } else { spread(&busy) });
    if !still.is_empty() && !busy.is_empty() {
        // The line that gets most openings on the right side of it.
        let mut lines: Vec<f64> = still.iter().chain(&busy).copied().collect();
        lines.sort_by(f64::total_cmp);
        let right = |line: f64| still.iter().filter(|c| **c >= line).count() + busy.iter().filter(|c| **c < line).count();
        let best = lines.iter().copied().max_by_key(|l| right(*l)).unwrap_or(0.5);
        out += &format!("  a line at {:.3} would get {} of {} right; a line at 0.5 gets {}\n", best, right(best), still.len() + busy.len(), right(0.5));
    }

    // Where an answer was wrong, all of what was written, since the table above cuts it short.
    let wrong: Vec<&StepReport> = steps.iter().filter(|s| !(s.whole_right && s.squares_right)).collect();
    if !wrong.is_empty() {
        out += "\nwhat was written where an answer was wrong:\n";
        let full = |s: &str| s.replace('\n', " ").chars().take(200).collect::<String>();
        for s in wrong {
            out += &format!("{} step {}\n  right:   {}\n  whole:   {}\n  squares: {}\n", s.case, s.step, s.expect, full(&s.whole.text), full(&s.squares.text));
        }
    }
    out
}
