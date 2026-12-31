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
use crate::patches::{Diff, Rect, RegionConfig, RegionPlan, UNIT, cluster_regions};
use crate::recorder::Recorder;
use crate::tokenizer::Tokenizer;
use crate::vision::Image;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, VecDeque};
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
    /// The user was in the middle of a spoken sentence; waiting for the pause so speech is not split.
    Hearing,
    /// No user task was active; frames wait silently until the user speaks or types.
    Idle,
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
    /// The client carried out an action and returned short tool output text (e.g. canvas JS eval result).
    PerformedOutput { id: u32, at: f64, output: String },
    /// The client did not carry out an action.
    Refused { id: u32, why: String },
    /// The client is asking the user to confirm an action. The engine goes on waiting for what comes of it.
    Held { id: u32 },
    /// Client delivered a native-resolution zoomed crop for an earlier `Out::Zoom { id, .. }` request.
    ZoomImage { id: u32, rect: Rect, image: Arc<Image> },
    /// Structured user interaction emitted from an interactive on-screen canvas widget.
    CanvasEvent { id: String, event: String, data: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[allow(clippy::large_enum_variant)]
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
    /// Requests a native-resolution zoomed crop of `box_1000` (in padded Region 0 `0..=1000` space) from the client.
    Zoom { id: u32, box_1000: [u16; 4] },
    /// A word the engine's ears made out, sent the moment it is made out and ahead of anything the model does with it.
    /// The client shows it and does nothing else with it. This comes from the ears, never from the loop.
    Word(String),
    /// The engine's ears noticed that the speaker has fallen silent. From the ears too, and for showing only.
    Pause,
    /// A call was written but not fired, because its target changed first.
    Cancelled(String),
    /// Immediately stop and flush queued playback for any utterance epoch older than `epoch`.
    StopSound { epoch: u64 },
    /// The model is proactively interjecting mid-sentence while the user is speaking (signals overlap grace).
    Interject,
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
    /// Encodes an entire contiguous image (either the full screen or a rectangular changed-region crop).
    fn encode_full(&mut self, image: &Image) -> Result<Self::Picture> {
        let all: Vec<usize> = (0..(image.width / UNIT) * (image.height / UNIT)).collect();
        self.encode(image, &all)
    }
    /// Encodes a rectangular changed-region crop extracted from `full` at square ranges `(cols, rows)`.
    /// Defaults to [`Mind::encode_full`] on `crop`; instrumentation wrappers override this to record crop geometry.
    fn encode_crop(
        &mut self,
        _full: &Image,
        crop: &Image,
        _cols: std::ops::Range<usize>,
        _rows: std::ops::Range<usize>,
    ) -> Result<Self::Picture> {
        self.encode_full(crop)
    }
    /// Waits for asynchronous device work producing `picture` to finish (used for accurate GPU ViT timing).
    fn sync_picture(&self, _picture: &Self::Picture) -> Result<()> {
        Ok(())
    }
    fn read(&mut self, parts: &[Part<Self::Picture>]) -> Result<()>;
    fn write(&mut self) -> Result<u32>;
    /// The model's own chance, from 0 to 1, of writing this token next.
    fn chance(&mut self, token: u32) -> Result<f32>;
    fn mark(&mut self) -> Self::Mark;
    /// Releases a snapshot mark that is no longer needed (strict LIFO no-op if superseded).
    fn unmark(&mut self, _mark: Self::Mark) {}
    /// Returns `true` when `write()` keeps the newly predicted token buffered as unread (not yet
    /// committed into model state), allowing `discard_unread()` in O(1) and lazy `<tool_call>`
    /// snapshots via `mark_before_unread()` instead of snapshotting before every token.
    fn supports_deferred_unread(&self) -> bool {
        false
    }
    /// Discards the most recently written unread token in O(1) (0 GPU bytes).
    /// Only called when `supports_deferred_unread()` is `true`.
    fn discard_unread(&mut self) {}
    /// Captures a snapshot of the state immediately preceding the currently buffered unread token.
    fn mark_before_unread(&mut self) -> Self::Mark {
        self.mark()
    }
    fn back(&mut self, to: Self::Mark) -> Result<()>;
    /// Total tokens currently held in the model's context (`0` if untracked).
    fn context_tokens(&self) -> usize {
        0
    }
    /// Total tokens held up through the moving episodic ("Upper Sash") checkpoint (`0` if unset/untracked).
    fn episode_tokens(&self) -> usize {
        0
    }
    /// Marks the current state (right after the system prompt) as the immutable compaction base.
    fn set_base(&mut self) -> Result<()> {
        Ok(())
    }
    /// Resets model state back to the saved base (post-system-prompt).
    fn restart(&mut self) -> Result<()> {
        Ok(())
    }
    /// Advances the moving episodic ("Upper Sash") checkpoint to the current state.
    fn set_episode(&mut self) -> Result<()> {
        Ok(())
    }
    /// Resets model state back to the moving episodic checkpoint (dropping Lower Sash frames while preserving
    /// committed Upper Sash text episodes).
    fn restart_episode(&mut self) -> Result<()> {
        self.restart()
    }
}

/// Controls how much `<think>...</think>` reasoning the model performs on each turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThinkMode {
    /// Model chooses freely up to `Settings::max_thought` (default).
    #[default]
    Auto,
    /// Skip thinking completely by prefilling `<think></think>` (matching `encoding_qwen4.py`).
    Off,
    /// Allow `max_thought` when answering new user speech/text; cap (or skip if `0`) on follow-up tool turns.
    Adaptive { followup_max: usize },
}

/// How incremental screen updates are framed for the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrameMode {
    /// Legacy sparse changed squares with no coordinate header.
    #[default]
    Squares,
    /// Tight padded rectangular crops prefixed with monotonic region IDs and normalized `[x0, y0, x1, y1]` bboxes.
    Regions,
}

#[derive(Debug, Clone)]
pub struct Settings {
    /// After an action the model is shown the first picture taken after it. If none has come this many seconds after
    /// the client's report, the newest picture there is will do.
    pub patience: f64,
    pub max_thought: usize,
    /// The longest call, in tokens. One that runs on past this is taken back.
    pub max_call: usize,
    /// The longest canvas call (`canvas` / `canvas_draw`), in tokens, allowing rich HTML/CSS/SVG/JS widgets.
    pub max_canvas_call: usize,
    /// How different a click target may look, from 0 to 255, before the click is called off.
    pub target_change: f32,
    /// After this many cancelled actions in a row, the next one fires anyway: its target may never hold still.
    pub max_cancels: usize,
    /// The most squares the model is given at a time. What is left over comes next, before anything newer. With no
    /// limit the model never acts on a screen it has only seen part of, and a screen that changed all at once takes
    /// one long read.
    pub budget: usize,
    pub frame_mode: FrameMode,
    pub region_cfg: RegionConfig,
    /// Per-square RMS RGB diff threshold (0..255). `0.0` detects any pixel change; `5.0` ignores faint macOS
    /// vibrancy/focus jitter while still catching typed letters (~30) and UI updates.
    pub diff_threshold: f32,
    /// Hold frame reads while the user is mid-sentence, reading one fresh frame after `Pause`.
    pub hold_frames_while_hearing: bool,
    /// Stay silent on background screen changes when no user task is active (still warms the baseline Frame 0).
    pub quiet_when_idle: bool,
    /// Maximum consecutive identical actions before nudging and stopping a repeat loop (`0` disables).
    pub max_repeats: usize,
    /// Soft context token limit: sawtooth-compact Lower Sash visual frames into a text-only Upper Sash episode at the
    /// next idle boundary (`0` disables).
    pub compact_idle_tokens: usize,
    /// Hard context token limit: sawtooth-compact mid-task at the next safe step boundary (`0` disables).
    pub compact_hard_tokens: usize,
    /// Upper Sash (text-only episodic history) token ceiling before rolling up back to the post-system-prompt `base`
    /// checkpoint (`0` auto-derives a safe ceiling below the active compaction trigger).
    pub compact_upper_tokens: usize,
    /// Controls whether turns think freely, skip thinking (`Off`), or adapt based on user vs follow-up turns.
    pub think_mode: ThinkMode,
    /// In `Regions` mode, force a fresh full-screen frame after this many consecutive crop-only updates, on a new user
    /// turn after crop updates, and after a repeat-guard nudge (`0` disables).
    pub full_refresh_every: usize,
    /// In `Regions` mode, send a fresh full-screen frame (`Full screen (region N [0, 0, 1000, 1000])`) on every
    /// event-driven screen change instead of incremental `Changed region` crops (still skipping unchanged frames
    /// and passive micro-jitter, while keeping `zoom` available for tiny targets).
    pub full_frames: bool,
    /// Mid-sentence speculative peek cadence: when `> 0`, while the user is speaking (`self.hearing`), offer a fast
    /// zero-think opening every `peek_words` words so the model can proactively interject (rewinding cleanly on silence).
    pub peek_words: usize,
    /// When true, a turn whose only output is `[silent]` is rewound cleanly as `Out::Quiet` (lets models stay silent
    /// even when EOS probability immediately after `</think>` is near zero).
    pub silent_sentinel: bool,
    /// When true, enables on-demand foveated `zoom` tool handling (up to 2 consecutive zooms per turn/step).
    pub allow_zoom: bool,
    /// When true, `Action::Zoom` requests a native-resolution crop from the connected client via `Out::Zoom`
    /// (falling back seamlessly to local `shown.crop_and_scale_box` if the client refuses).
    pub client_native_zoom: bool,
    /// Minimum seconds between passive (no active tool chain) screen-change turns (`0.0` disables pacing).
    pub passive_frame_cooldown_s: f64,
    /// Minimum changed 32×32 squares required to wake the model on passive screen changes (`0` allows any change).
    pub passive_min_squares: usize,
    /// When true, calls `Mind::chance(self.end)` once when entering `Writing::Words` to populate `Opening::quiet`.
    /// Disabled by `Settings::with_live()` so live MTP sessions do not flush speculative windows or double-run `lm_head`.
    pub measure_quiet: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            patience: 1.0,
            max_thought: 2048,
            max_call: 512,
            max_canvas_call: 4096,
            target_change: 12.0,
            max_cancels: 2,
            budget: usize::MAX,
            frame_mode: FrameMode::Squares,
            region_cfg: RegionConfig::default(),
            diff_threshold: 0.0,
            hold_frames_while_hearing: false,
            quiet_when_idle: false,
            max_repeats: 0,
            compact_idle_tokens: 0,
            compact_hard_tokens: 0,
            compact_upper_tokens: 0,
            think_mode: ThinkMode::Auto,
            full_refresh_every: 0,
            full_frames: false,
            peek_words: 0,
            silent_sentinel: false,
            allow_zoom: false,
            client_native_zoom: false,
            passive_frame_cooldown_s: 0.0,
            passive_min_squares: 0,
            measure_quiet: true,
        }
    }
}

impl Settings {
    /// Always-live desktop defaults: perceptual diff threshold, unbroken spoken turns, always-on passive visual
    /// awareness (paced at ~1.5 Hz / >=10 squares, with `[silent]` sentinel rewinding routine background frames),
    /// repeat-loop protection, periodic full-screen refreshes, advancing sawtooth compaction (16K passive / 26K active
    /// / 12K Upper Sash inside 32K static KV slabs), and concise follow-up thinking.
    pub fn with_live(mut self) -> Self {
        self.diff_threshold = 5.0;
        self.target_change = 24.0;
        self.max_cancels = 1;
        self.hold_frames_while_hearing = true;
        self.quiet_when_idle = false;
        self.max_repeats = 2;
        self.compact_idle_tokens = 16_000;
        self.compact_hard_tokens = 26_000;
        self.compact_upper_tokens = 12_000;
        self.think_mode = ThinkMode::Adaptive { followup_max: 192 };
        self.full_refresh_every = 12;
        self.silent_sentinel = true;
        self.passive_frame_cooldown_s = 0.65;
        self.passive_min_squares = 10;
        self.measure_quiet = false;
        self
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
    /// Whether an action in this turn was cancelled because its target moved.
    cancelled: bool,
    /// Whether the repetition guard injected a refusal warning in this turn.
    repeat_warned: bool,
    /// Whether the repetition guard terminated a repeat loop in this turn.
    repeat_stopped: bool,
    /// Effective thinking token budget for this turn.
    thought_limit: usize,
    /// Short summaries of actions emitted during this turn (for compaction history).
    actions: Vec<String>,
    /// True when opened speculatively mid-sentence while `self.hearing == true`.
    peek: bool,
    /// True once a speculative peek emitted real speech/actions (proactive interjection).
    interjected: bool,
    /// Buffers leading text while checking if the model is writing the `[silent]` sentinel.
    silent_buf: String,
    /// True once leading output has diverged from `[silent]` (zero-latency pass-through afterwards).
    silent_resolved: bool,
    /// Normalized text of the immediately preceding assistant spoken turn on a passive frame (`!self.asked`):
    /// if this turn repeats the same speech verbatim with no tool calls, it is suppressed and rewound as `[silent]`.
    passive_dup_guard: Option<String>,
}

/// One structured text entry captured during the current Lower Sash episode, promoted into the Upper Sash on
/// sawtooth compaction (with zero screenshots).
#[derive(Clone, Debug)]
enum EpisodeEntry {
    User(String),
    UserSpoken(String),
    UserCanvas(String),
    Assistant(String),
    ToolOutput(String),
    Refused(String),
}

/// Pending canvas state mutation applied once the client confirms `Event::Performed` / `PerformedOutput`.
#[derive(Clone, Debug)]
enum CanvasMutation {
    Upsert { id: String, summary: String },
    Remove(String),
    Clear,
}

/// The user's words as they arrive, typed and spoken, in the order they came.
enum Said {
    Typed(String),
    CanvasEvent { id: String, event: String, data: String },
    Word(String),
    Pause,
}

struct ReadyItem<P> {
    /// `None` for `FrameMode::Squares`; `Some((is_full, rect))` for `FrameMode::Regions`.
    region: Option<(bool, Rect)>,
    squares: usize,
    picture: P,
}

/// A picture made ready for the model: what of it is new, and how the model's screen stands once that has been read.
struct Ready<P> {
    frame: Frame,
    squares: Vec<usize>,
    items: Vec<ReadyItem<P>>,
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
    /// Active region bounding boxes indexed by region ID (`0` is always the full screen; superseded crops are `None`).
    regions: Vec<Option<Rect>>,
    encoded: Option<Ready<M::Picture>>,
    /// Timings of the frames in `slot`, `encoded` and `seen`, for measuring. They decide nothing.
    times: [Timing; 3],

    stood: Stood,
    turn: Option<Turn<M::Mark>>,
    /// Bytes written that do not yet make whole characters, and the call being written.
    partial: Vec<u8>,
    call: Vec<u8>,
    /// Spoken text emitted during the current turn (captured for rolling compaction history).
    turn_said: String,
    /// Thinking text emitted during the current turn (captured to detect verbatim KV-copying `<think>` loops
    /// and sentence-boundary grace endings).
    turn_thought: String,
    /// Last 2 normalized non-trivial `<think>` strings (`len >= 30`) for 1-step & 2-step alternating loop detection.
    recent_thoughts: VecDeque<String>,
    /// Consecutive kept turns repeating a recent `<think>` string (matches `t-1` or `t-2`).
    thought_dup_streak: usize,
    /// Grants one recovery thinking boost (up to `384.min(max_thought)`) on the next follow-up turn after a
    /// zoom image, tool refusal, or mid-task compaction so coordinate math isn't truncated.
    boost_next_thought: bool,
    /// Suppresses passive background frame wakeups after a loop hard-stop handoff until the user speaks/types.
    suppress_passive_until_user: bool,
    /// Structured text entries accumulated since the last episodic checkpoint (promoted on sawtooth compaction).
    ep_dialogue: Vec<EpisodeEntry>,
    /// Actions emitted since the last episodic checkpoint (collapsed into a concise summary on promotion).
    ep_actions: Vec<String>,
    /// Monotonic count of committed Upper Sash episodes.
    episode_seq: usize,
    /// Post-system-prompt token count recorded right after `set_base()`.
    base_tokens: usize,
    /// Rolling text-only history of recent User/Assistant dialogue (fallback rollup when Upper Sash overflows).
    conversation: VecDeque<String>,
    /// Rolling text-only history of recent actions / tool refusals (kept separate from dialogue).
    action_history: VecDeque<String>,
    /// Distinct refused/looped approaches so the agent avoids repeating dead ends across compactions.
    failed_approaches: VecDeque<String>,
    /// Current in-progress spoken utterance buffer (flushed to `conversation` on `Pause`).
    heard_buf: String,
    /// Recent distinct substantive user requests / standing preferences (most recent at back; retained across
    /// compactions so a new request or short preference does not wipe out earlier standing directives).
    recent_goals: VecDeque<String>,
    /// Currently live canvas elements confirmed on screen (`id -> concise summary`), preserved across compactions.
    active_canvas: BTreeMap<String, String>,
    /// In-flight canvas mutations awaiting `Event::Performed` / `PerformedOutput` (discarded on `Refused`).
    pending_canvas: Vec<(u32, CanvasMutation)>,
    /// Consecutive crop-only frames read since the last full-screen frame (`Regions` mode).
    crops_since_full: usize,
    /// Next frame read should emit a full-screen refresh even if only a small area changed (or nothing changed).
    force_full_frame: bool,
    /// Opening count at the last compaction (prevents repeated back-to-back compaction loops).
    last_compact_openings: usize,
    /// Suppresses an unprompted opening after idle compaction re-seeds the baseline screen.
    suppress_idle_open: bool,
    /// The model has read something it has had no chance to answer.
    news: bool,
    /// The user has said something and is waiting: the model's opening does not wait for anything else.
    asked: bool,
    /// A user task is currently in flight (multi-step tool loop; passive pacing applies once `false`).
    active: bool,
    /// Earliest timestamp for the next passive screen-change read after a zero-action / `[silent]` turn.
    passive_cooldown_until: f64,
    /// Normalized text of the last kept assistant spoken reply (cleared on user input or silent tool actions)
    /// used to suppress verbatim speech repeats on passive always-live screen frames.
    last_passive_said: Option<String>,
    /// Consecutive passive duplicate-speech turns whose rollback snapshot was evicted by a long `<think>`;
    /// reaching 2 triggers a Sawtooth compaction to shatter greedy verbatim-copying attractors in KV cache.
    passive_dup_streak: usize,
    /// Recent resolved actions since the last user input (used to catch both single-action repeats and 2..=5-step cycles).
    recent_actions: VecDeque<Action>,
    /// Active repeated cycle (1..=5 actions) after the first nudge; emitting any action in it stops the loop immediately.
    repeat_cycle: Vec<Action>,
    /// Set on a long repeat-loop nudge (>=4 repeated actions) to trigger an immediate Sawtooth compaction that breaks
    /// greedy autoregressive text-copying attractors in KV memory.
    loop_compact_pending: bool,
    /// When a repeat loop hard-stops, opens one final spoken-only turn (all tool calls blocked) so the assistant tells
    /// the user what blocked it instead of freezing silently.
    stuck_handoff: Option<String>,
    /// True once the stuck-handoff prompt has been read into context and the final spoken turn is underway.
    stuck_handoff_sent: bool,
    /// A picture has been read since the last opening. One is enough, so a busy screen cannot keep the model from
    /// ever writing.
    looked: bool,
    /// When the picture the model is acting on was taken.
    seen: Option<f64>,
    /// Actions fired that the client has not reported on yet.
    pending: Vec<u32>,
    /// Deferred native `Action::Wait(ms)` queued behind client actions in a multi-tool turn (flushed once `pending` drains).
    pending_wait: Option<u32>,
    /// Optional native full-resolution image + active (unpadded) pixel size on `shown` for exact native `zoom` crops.
    native_frame: Option<(Arc<Image>, (usize, usize))>,
    /// Queued magnified crops from internal `Action::Zoom` calls, injected right after tool results.
    pending_zooms: VecDeque<(usize, Rect, Image)>,
    /// In-flight native-resolution zoom request awaiting `Event::ZoomImage`: `(req_id, region_id, padded_box_1000)`.
    pending_zoom_req: Option<(u32, usize, [u16; 4])>,
    /// Consecutive `Action::Zoom` calls since the last non-zoom action, speech, or new user input (capped at 2).
    consecutive_zooms: usize,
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
    /// Total frames read into the model's context (monotonic; advances even across compaction re-reads).
    pub frames_read: usize,
    /// Latest OS frontmost app/window label sent by the client (e.g. `"Safari — Coolmath Games"`).
    active_app: Option<String>,
    /// Last OS frontmost app/window label already shown to the model in context.
    last_shown_app: Option<String>,
    /// Keys currently held down via non-blocking `Action::SetKeys`.
    held_keys: Vec<String>,
    /// True if the most recently dispatched action was non-blocking `Action::SetKeys` (enables 50 ms fast settle).
    last_action_nonblocking: bool,
    /// Spoken words arrived since the last mid-sentence speculative peek.
    words_since_peek: usize,
    /// Total context compactions performed in this session (`episode_compactions + full_compactions`).
    pub compactions: usize,
    /// Number of advancing sawtooth episode compactions (rewound to `episode_slot`, keeping Upper Sash intact).
    pub episode_compactions: usize,
    /// Number of full Upper Sash overflow rollups back to `base_slot`.
    pub full_compactions: usize,
    /// Every opening so far, for the report.
    pub openings: Vec<Opening>,
}

impl<M: Mind> Stream<M> {
    /// Starts a session and reads the start of the conversation: see `prompt::tokens`.
    pub fn new(mut mind: M, tok: Arc<Tokenizer>, system: &[u32], set: Settings, recorder: Option<Recorder>) -> Result<Self> {
        mind.read(&[Part::Text(system.to_vec())])?;
        Self::new_from_preloaded(mind, tok, set, recorder)
    }

    /// Starts a session whose `mind` already has the shared system prompt preloaded (e.g., via
    /// D2D template clone on `MultiUserScheduler::attach()`), avoiding redundant system prefill.
    pub fn new_from_preloaded(mut mind: M, tok: Arc<Tokenizer>, set: Settings, recorder: Option<Recorder>) -> Result<Self> {
        if set.compact_idle_tokens > 0 || set.compact_hard_tokens > 0 {
            mind.set_base()?;
        }
        let base_tokens = mind.context_tokens();
        let suppress_idle_open = set.passive_frame_cooldown_s > 0.0 || set.quiet_when_idle;
        Ok(Self {
            mind,
            // In Regions mode, region clustering + fallback_ratio replaces per-square budget slicing.
            shown: Diff::new(UNIT, set.diff_threshold, if set.frame_mode == FrameMode::Regions { usize::MAX } else { set.budget }).without_moves(),
            regions: vec![Some(Rect::FULL)],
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
            turn_said: String::new(),
            turn_thought: String::new(),
            recent_thoughts: VecDeque::new(),
            thought_dup_streak: 0,
            boost_next_thought: false,
            suppress_passive_until_user: false,
            ep_dialogue: vec![],
            ep_actions: vec![],
            episode_seq: 0,
            base_tokens,
            conversation: VecDeque::new(),
            action_history: VecDeque::new(),
            failed_approaches: VecDeque::new(),
            heard_buf: String::new(),
            recent_goals: VecDeque::new(),
            active_canvas: BTreeMap::new(),
            pending_canvas: vec![],
            crops_since_full: 0,
            force_full_frame: false,
            last_compact_openings: 0,
            suppress_idle_open,
            news: false,
            asked: false,
            active: false,
            passive_cooldown_until: f64::NEG_INFINITY,
            last_passive_said: None,
            passive_dup_streak: 0,
            recent_actions: VecDeque::new(),
            repeat_cycle: vec![],
            loop_compact_pending: false,
            stuck_handoff: None,
            stuck_handoff_sent: false,
            looked: false,
            seen: None,
            pending: vec![],
            pending_wait: None,
            native_frame: None,
            pending_zooms: VecDeque::new(),
            pending_zoom_req: None,
            consecutive_zooms: 0,
            acted_at: f64::NEG_INFINITY,
            settle: None,
            next_id: 0,
            cancels: 0,
            think_end: tok.control("</think>")?,
            end: tok.control("<|im_end|>")?,
            call_open: tok.control("<tool_call>")?,
            call_close: tok.control("</tool_call>")?,
            dropped_frames: 0,
            frames_read: 0,
            active_app: None,
            last_shown_app: None,
            held_keys: vec![],
            last_action_nonblocking: false,
            words_since_peek: 0,
            compactions: 0,
            episode_compactions: 0,
            full_compactions: 0,
            openings: vec![],
            tok,
        })
    }

    // ------------------------------------------------------------ arrivals

    /// Takes in something that just arrived. This never does model work, and never judges what words mean.
    /// True when passive background screen frames must not wake the model while idle (`!self.active`).
    fn is_idle_suppressed(&self) -> bool {
        self.set.quiet_when_idle || self.suppress_passive_until_user
    }

    /// Maximum extra tokens allowed past `thought_limit` (when `thought_limit >= 32`) to finish an in-progress
    /// sentence/coordinate cleanly instead of slicing a coordinate calculation in half.
    const THOUGHT_GRACE_TOKENS: usize = 32;

    fn thought_ends_sentence(s: &str) -> bool {
        if s.ends_with('\n')
            || s.ends_with(". ")
            || s.ends_with("? ")
            || s.ends_with("! ")
            || s.ends_with('?')
            || s.ends_with('!')
        {
            return true;
        }
        if let Some(before) = s.strip_suffix('.') {
            if before.ends_with('.') {
                return false;
            }
            // Match BPE sentence-final `.` (where the following space belongs to the next token) while avoiding
            // single-digit decimal prefixes like `0.` or `1.`.
            let tail = before.rsplit([' ', '\t', '\n', '(', '[']).next().unwrap_or("");
            let is_decimal_prefix = tail.len() <= 1 && tail.chars().all(|c| c.is_ascii_digit());
            return !tail.is_empty() && !is_decimal_prefix;
        }
        false
    }

    fn thought_should_close(&self, turn: &Turn<M::Mark>) -> bool {
        let Writing::Thought { tokens } = turn.part else {
            return false;
        };
        if tokens < turn.thought_limit {
            return false;
        }
        // `max_thought` is always a strict hard ceiling; the +32 sentence-boundary grace window only applies
        // to soft adaptive follow-up limits (`32 <= thought_limit < max_thought`).
        if turn.thought_limit < 32 || tokens >= self.set.max_thought {
            return true;
        }
        let hard_grace = turn.thought_limit.saturating_add(Self::THOUGHT_GRACE_TOKENS).min(self.set.max_thought);
        if tokens >= hard_grace {
            return true;
        }
        Self::thought_ends_sentence(&self.turn_thought)
    }

    /// Records physical human input (`mouse`, `key`, `scroll`, `move`) detected by the client so passive
    /// background wakeups back off briefly and never fight the user for control.
    pub fn notify_user_input(&mut self, kind: &str, now: f64) {
        if !self.active {
            let backoff = match kind {
                "mouse" | "key" | "scroll" => 3.0,
                _ => 1.5,
            };
            self.passive_cooldown_until = self.passive_cooldown_until.max(now + backoff);
        }
    }

    /// Updates the client-reported OS frontmost application / window title for ground-truth model context.
    pub fn set_active_app(&mut self, app: Option<String>) {
        if app.is_some() {
            self.active_app = app;
        }
    }

    /// Enables or disables client-side native-resolution Retina zoom requests (`Out::Zoom`),
    /// gated by whether zoom is enabled for this session (`allow_zoom`).
    pub fn set_client_native_zoom(&mut self, enabled: bool) {
        self.set.client_native_zoom = enabled && self.set.allow_zoom;
    }

    /// Returns whether client-side native-resolution zoom is currently enabled on this stream.
    pub fn client_native_zoom(&self) -> bool {
        self.set.client_native_zoom
    }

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
                if self.set.hold_frames_while_hearing && self.hearing {
                    if let Some(encoded) = self.encoded.as_mut()
                        && encoded.frame.image == f.image
                    {
                        // Screen pixels did not change since pre-encoding; keep cached ViT output and refresh timestamp.
                        encoded.frame.at = f.at;
                        self.times[ENCODED] = Timing { at: f.at, arrived: now, free: now, ..Timing::default() };
                        self.dropped_frames += self.slot.take().is_some() as usize;
                        return Ok(());
                    }
                    self.dropped_frames += self.encoded.take().is_some() as usize;
                } else if self.is_idle_suppressed() && !self.active && self.shown.has().is_some() {
                    self.dropped_frames += self.encoded.take().is_some() as usize;
                }
                self.dropped_frames += self.slot.is_some() as usize;
                self.times[SLOT] = Timing { at: f.at, arrived: now, free: now, ..Timing::default() };
                self.slot = Some(f);
            }
            Event::Performed { id, at } => {
                if self.reported(id) {
                    self.apply_pending_canvas(id, true);
                    self.acted_at = self.acted_at.max(at);
                    self.results.push_back(None);
                    let wait = if self.last_action_nonblocking { self.set.patience.min(0.05) } else { self.set.patience };
                    let deadline = now + wait;
                    self.settle = Some(self.settle.map_or(deadline, |prev| prev.max(deadline)));
                    if self.pending.is_empty()
                        && let Some(ms) = self.pending_wait.take()
                    {
                        let until = now + (ms as f64 / 1000.0);
                        self.acted_at = self.acted_at.max(until);
                        self.settle = Some(self.settle.map_or(until, |prev| prev.max(until)));
                        self.results.push_back(Some(format!("Waited {ms} ms.")));
                    }
                }
            }
            Event::PerformedOutput { id, at, output } => {
                if self.reported(id) {
                    self.apply_pending_canvas(id, true);
                    self.acted_at = self.acted_at.max(at);
                    let clipped = clip(&output, 1000);
                    if !clipped.is_empty() {
                        let note = clip(&clipped, 400);
                        self.ep_dialogue.push(EpisodeEntry::ToolOutput(note.clone()));
                        self.push_conversation(format!("Tool output: {note}"));
                    }
                    self.results.push_back((!clipped.is_empty()).then_some(clipped));
                    let wait = if self.last_action_nonblocking { self.set.patience.min(0.25) } else { self.set.patience };
                    let deadline = now + wait;
                    self.settle = Some(self.settle.map_or(deadline, |prev| prev.max(deadline)));
                    if self.pending.is_empty()
                        && let Some(ms) = self.pending_wait.take()
                    {
                        let until = now + (ms as f64 / 1000.0);
                        self.acted_at = self.acted_at.max(until);
                        self.settle = Some(self.settle.map_or(until, |prev| prev.max(until)));
                        self.results.push_back(Some(format!("Waited {ms} ms.")));
                    }
                }
            }
            Event::Refused { id, why } => {
                if self.reported(id) {
                    self.apply_pending_canvas(id, false);
                    if let Some((req_id, region_id, padded_box)) = self.pending_zoom_req.take_if(|r| r.0 == id) {
                        let _ = req_id;
                        // Seamless fallback: if client native Retina zoom capture fails, crop locally from `shown`.
                        if let Some(shown) = self.shown.has()
                            && let Ok((zoom_img, exact_rect)) = shown.crop_and_scale_box(padded_box, 1280, 256, UNIT)
                        {
                            if let Some(slot) = self.regions.get_mut(region_id) {
                                *slot = Some(exact_rect);
                            }
                            self.pending_zooms.push_back((region_id, exact_rect, zoom_img));
                            self.results.push_back(Some(zoom_result_text(region_id, exact_rect, self.consecutive_zooms)));
                            self.settle = None;
                        } else {
                            if let Some(slot) = self.regions.get_mut(region_id) {
                                *slot = None;
                            }
                            self.consecutive_zooms = self.consecutive_zooms.saturating_sub(1);
                            self.results.push_back(Some(format!("Zoom failed: {why}")));
                            self.settle = None;
                        }
                    } else {
                        let note = clip(&why, 200);
                        self.push_action(format!("Tool refused: {note}"));
                        self.push_failed(format!("Tool refused: {note}"));
                        self.ep_dialogue.push(EpisodeEntry::Refused(note));
                        self.results.push_back(Some(format!("Not carried out: {why}")));
                        self.boost_next_thought = true;
                        if self.pending.is_empty()
                            && let Some(ms) = self.pending_wait.take()
                        {
                            let until = now + (ms as f64 / 1000.0);
                            self.acted_at = self.acted_at.max(until);
                            self.settle = Some(self.settle.map_or(until, |prev| prev.max(until)));
                            self.results.push_back(Some(format!("Waited {ms} ms.")));
                        }
                    }
                }
            }
            Event::Held { .. } => {}
            Event::ZoomImage { id, mut rect, image } => {
                if self.reported(id)
                    && let Some((_, region_id, _)) = self.pending_zoom_req.take_if(|r| r.0 == id)
                {
                    rect.zoomed = true;
                    if let Some(slot) = self.regions.get_mut(region_id) {
                        *slot = Some(rect);
                    }
                    self.pending_zooms.push_back((region_id, rect, (*image).clone()));
                    self.results.push_back(Some(zoom_result_text(region_id, rect, self.consecutive_zooms)));
                    self.settle = None;
                }
            }
            Event::CanvasEvent { id, event, data } => {
                if event == "closed" {
                    self.active_canvas.remove(&id);
                }
                self.said.push_back(Said::CanvasEvent { id, event, data });
            }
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

    /// Active region bounding boxes for the current session (index 0 is always full screen).
    pub fn regions(&self) -> &[Option<Rect>] {
        &self.regions
    }

    /// Provides an optional native full-resolution image matching the active `(active_w, active_h)` area of the
    /// current screen for high-resolution `Action::Zoom` crops without padding drift.
    pub fn set_native_frame(&mut self, native: Option<(Arc<Image>, (usize, usize))>) {
        self.native_frame = native;
    }

    /// Cancels any uninjected `pending_zooms` or in-flight client zoom request and invalidates their region IDs.
    /// When `emit_cancel_result` is true and a client zoom request was in flight, pushes a paired tool result so
    /// Qwen4's `<tool_call>` -> `<|im_start|>tool` chat-template invariant is never broken.
    fn clear_pending_zooms(&mut self, emit_cancel_result: bool) {
        if let Some((req_id, region_id, _)) = self.pending_zoom_req.take() {
            self.pending.retain(|&p| p != req_id);
            if let Some(slot) = self.regions.get_mut(region_id) {
                *slot = None;
            }
            if emit_cancel_result {
                self.results.push_back(Some("Zoom cancelled.".into()));
            }
        }
        while let Some((id, _, _)) = self.pending_zooms.pop_front() {
            if let Some(slot) = self.regions.get_mut(id) {
                *slot = None;
            }
        }
    }

    /// Whether the model is in the middle of its turn.
    pub fn writing(&self) -> bool {
        self.turn.is_some()
    }

    pub fn mind(&self) -> &M {
        &self.mind
    }

    pub fn mind_mut(&mut self) -> &mut M {
        &mut self.mind
    }

    /// Consumes the `Stream`, returning its underlying `Mind` (used by `MultiUserScheduler` to
    /// reclaim and zeroize pre-allocated `Session` GPU slabs without reallocating).
    pub fn into_mind(self) -> M {
        self.mind
    }

    /// True when the user has urgent input (`Typed`/`CanvasEvent`/`Word`) waiting to interrupt an active turn (P0).
    pub fn has_urgent_barge_in(&self) -> bool {
        if self.turn.is_none() {
            return false;
        }
        let in_peek = self.turn.as_ref().is_some_and(|t| t.peek);
        matches!(self.said.front(), Some(Said::Typed(_) | Said::CanvasEvent { .. }))
            || (!in_peek && matches!(self.said.front(), Some(Said::Word(_))))
    }

    /// True when the very next `Stream::step()` call will invoke `self.write()` directly (eligible for P1-Decode batching).
    /// Excludes `Writing::Thought` at `thought_limit` (which prefills `</think>`) and `Writing::Words` before
    /// `measure_quiet` probes `chance(end)`, both of which run cleanly in P1-Interactive.
    pub fn is_decoding_next(&self) -> bool {
        let Some(turn) = &self.turn else {
            return false;
        };
        let in_peek = turn.peek;
        let has_preempt = matches!(self.said.front(), Some(Said::Typed(_) | Said::CanvasEvent { .. }))
            || (!in_peek && matches!(self.said.front(), Some(Said::Word(_) | Said::Pause)));
        if has_preempt {
            return false;
        }
        match turn.part {
            Writing::Thought { .. } if self.thought_should_close(turn) => false,
            Writing::Words if self.set.measure_quiet && turn.note.quiet.is_none() => false,
            _ => true,
        }
    }

    /// Single shared predicate deciding whether `write_token()` takes an eager pre-write `mark()`
    /// before calling `self.write()`. When `self.mind.supports_deferred_unread()` is `true`,
    /// `write_token()` skips per-token snapshots (>99.5% reduction) and instead uses
    /// `discard_unread()` / `mark_before_unread()`.
    fn eager_pre_write_mark(&self, turn: &Turn<M::Mark>) -> bool {
        if self.mind.supports_deferred_unread() {
            return false;
        }
        match turn.part {
            Writing::Thought { .. } => !self.thought_should_close(turn),
            Writing::Words => turn.silent_resolved || turn.note.thought > 0 || !turn.silent_buf.trim().is_empty(),
            Writing::Call { .. } => false,
        }
    }

    /// True when the upcoming `write_token()` step will call `self.mind.mark()` before `self.write()`.
    /// Used by `MultiUserScheduler` to snapshot pre-token state BEFORE launching a `B >= 2` batch decode step.
    pub fn needs_pre_write_mark(&self) -> bool {
        self.turn.as_ref().is_some_and(|turn| self.eager_pre_write_mark(turn))
    }

    /// True when this slot has interactive (non-passive) prefill/vision/event/opening work ready right now.
    pub fn is_interactive_ready(&self, now: f64) -> bool {
        if self.turn.is_some() {
            return true;
        }
        if !self.said.is_empty() {
            return true;
        }
        if self.hearing {
            return (self.set.peek_words > 0 && self.words_since_peek >= self.set.peek_words)
                || (!self.set.hold_frames_while_hearing && (self.slot.is_some() || self.encoded.is_some()))
                || (self.set.hold_frames_while_hearing && self.slot.as_ref().is_some_and(|f| f.at >= self.acted_at));
        }
        if !self.results.is_empty() && self.pending_zoom_req.is_none() {
            return true;
        }
        if self.pending.is_empty() && self.settle.is_none() && !self.pending_zooms.is_empty() {
            return true;
        }
        if !self.stuck_handoff_sent
            && self.stuck_handoff.is_some()
            && self.pending.is_empty()
            && self.pending_zoom_req.is_none()
        {
            return true;
        }
        if !self.asked && !self.pending.is_empty() {
            return false;
        }
        if self.active || self.asked || self.shown.has().is_none() {
            let settle_elapsed = self.settle.is_none_or(|until| now >= until);
            let acted = if self.asked || settle_elapsed { f64::NEG_INFINITY } else { self.acted_at };
            let frame_ready = !self.looked
                && (self.encoded.as_ref().is_some_and(|e| e.frame.at >= acted)
                    || self.slot.as_ref().is_some_and(|f| f.at >= acted));
            if frame_ready {
                return true;
            }
            let idle = self.is_idle_suppressed() && !self.active;
            if self.news && self.settle.is_none() && !idle && !self.suppress_idle_open {
                return true;
            }
        }
        false
    }

    /// True when the very next `Stream::step()` call is a tiny text-only prefill (`<= 32` tokens:
    /// `Event::Word`, `Pause`, short `Typed`, tool results, `open(<think>)`, or `</think>` close)
    /// that can safely bypass `decode_burst` in multi-user mode without stalling sibling decoders.
    pub fn has_tiny_interactive_work(&self, now: f64) -> bool {
        if let Some(turn) = &self.turn {
            // Non-decoding turn transition (`</think>` close = 1 token or `measure_quiet` probe).
            return !self.is_decoding_next() && !self.has_urgent_barge_in() && !turn.peek;
        }
        if let Some(front) = self.said.front() {
            return match front {
                Said::Word(_) | Said::Pause => true,
                Said::Typed(s) => s.len() <= 128,
                Said::CanvasEvent { data, .. } => data.len() <= 128,
            };
        }
        if self.hearing {
            return self.set.peek_words > 0 && self.words_since_peek >= self.set.peek_words;
        }
        if !self.results.is_empty() && self.pending_zoom_req.is_none() {
            let total_bytes: usize = self.results.iter().map(|r| r.as_deref().map_or(16, str::len)).sum();
            return total_bytes <= 160;
        }
        if !self.pending_zooms.is_empty() || (!self.stuck_handoff_sent && self.stuck_handoff.is_some()) {
            return false;
        }
        if !self.asked && !self.pending.is_empty() {
            return false;
        }
        if self.active || self.asked || self.shown.has().is_none() {
            let settle_elapsed = self.settle.is_none_or(|until| now >= until);
            let acted = if self.asked || settle_elapsed { f64::NEG_INFINITY } else { self.acted_at };
            let frame_ready = !self.looked
                && (self.encoded.as_ref().is_some_and(|e| e.frame.at >= acted)
                    || self.slot.as_ref().is_some_and(|f| f.at >= acted));
            if frame_ready {
                return false;
            }
            // Do not treat compaction as a tiny text prefill.
            if self.pending.is_empty()
                && self.pending_zooms.is_empty()
                && !self.asked
                && self.stuck_handoff.is_none()
                && self.openings.len() > self.last_compact_openings
            {
                let tokens = self.mind.context_tokens();
                if self.loop_compact_pending
                    || (!self.active && self.set.compact_idle_tokens > 0 && tokens >= self.set.compact_idle_tokens)
                    || (self.active && self.set.compact_hard_tokens > 0 && tokens >= self.set.compact_hard_tokens)
                {
                    return false;
                }
            }
            let idle = self.is_idle_suppressed() && !self.active;
            if self.news && self.settle.is_none() && !idle && !self.suppress_idle_open {
                // `open()` only prefills `<|im_end|>\n<|im_start|>assistant\n<think>` (~5 tokens).
                return true;
            }
        }
        false
    }

    /// True when this slot has passive background frame work ready (P2 tier, anti-starvation promoted at 400 ms).
    pub fn is_passive_ready(&self, now: f64) -> bool {
        if self.turn.is_some() || self.hearing || !self.said.is_empty() || !self.results.is_empty() {
            return false;
        }
        if self.active || self.asked || self.is_idle_suppressed() || self.shown.has().is_none() {
            return false;
        }
        if !self.pending.is_empty() || now < self.passive_cooldown_until {
            return false;
        }
        let settle_elapsed = self.settle.is_none_or(|until| now >= until);
        let acted = if settle_elapsed { f64::NEG_INFINITY } else { self.acted_at };
        (!self.looked
            && (self.encoded.as_ref().is_some_and(|e| e.frame.at >= acted)
                || self.slot.as_ref().is_some_and(|f| f.at >= acted)))
            || (self.news && self.settle.is_none() && !self.suppress_idle_open)
    }

    /// Marks the next incoming frame after a sticky client reconnect as requiring a fresh full-screen baseline.
    pub fn request_full_frame_on_reconnect(&mut self) {
        self.force_full_frame = true;
    }

    /// Passively ingests a single video/gameplay frame directly through `Diff` + `Region Crops` + `encode` + `read`
    /// without triggering an assistant opening (used by multi-frame video clip evaluations).
    pub fn ingest_video_frame(&mut self, mut frame: Frame, now: f64) -> Result<()> {
        // Never inject `<|im_start|>user` visual tokens while an assistant turn is open.
        if self.turn.is_some() {
            return Ok(());
        }
        self.clear_pending_zooms(true);
        // Flush any pending tool results before inserting `<|im_start|>user` visual tokens so Qwen4 chat order holds.
        if !self.results.is_empty() && !self.hearing {
            self.read_results()?;
        }
        // Discard any older half-encoded frame so `read_frame` encodes and reads this passive frame cleanly.
        self.dropped_frames += self.encoded.take().is_some() as usize;
        if frame.at < self.acted_at {
            frame.at = self.acted_at;
        }
        self.deliver(Event::Frame(frame), now)?;
        self.looked = false;
        while self.read_frame()? {}
        self.news = false;
        self.looked = false;
        self.settle = None;
        Ok(())
    }

    /// Notes which waiting frames are being held on purpose right now, so that time is not counted as lag.
    fn note_holds(&mut self, now: f64) {
        let general = if self.turn.is_some() {
            Some(Hold::Writing)
        } else if self.hearing && self.set.hold_frames_while_hearing {
            Some(Hold::Hearing)
        } else if self.is_idle_suppressed() && !self.active && self.shown.has().is_some() {
            Some(Hold::Idle)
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
        if self.turn.is_some() || !self.pending.is_empty() || self.hearing {
            return None;
        }
        let mut t = self.settle.filter(|_| !self.is_idle_suppressed() || self.active);
        if !self.active
            && !self.is_idle_suppressed()
            && self.set.passive_frame_cooldown_s > 0.0
            && self.slot.is_some()
            && self.passive_cooldown_until.is_finite()
        {
            t = Some(t.map_or(self.passive_cooldown_until, |prev| prev.min(self.passive_cooldown_until)));
        }
        t
    }

    fn work(&mut self, now: f64, out: &mut Vec<Out>) -> Result<bool> {
        self.note_holds(now);
        // 1. The user's words come first. Typed input always interrupts immediately; spoken words interrupt normal
        // turns, but let an in-flight mid-sentence peek/interjection finish (~15 tokens) so trailing user syllables
        // don't cancel a proactive interjection before it lands.
        let in_peek = self.turn.as_ref().is_some_and(|t| t.peek);
        if matches!(self.said.front(), Some(Said::Typed(_) | Said::CanvasEvent { .. }))
            || (!in_peek && matches!(self.said.front(), Some(Said::Word(_))))
        {
            self.interrupt(now, out)?;
            self.clear_pending_zooms(true);
            // What came of an action goes right after the call, where the model expects it, unless the user is in the
            // middle of a sentence: that is not broken in two.
            if !self.results.is_empty() && !self.hearing {
                self.read_results()?;
            }
            self.read_words()?;
            return Ok(true);
        }
        if !in_peek && matches!(self.said.front(), Some(Said::Pause)) {
            self.said.pop_front();
            self.words_since_peek = 0;
            // A pause with nothing said before it means nothing.
            if std::mem::replace(&mut self.hearing, false) {
                let spoken = std::mem::take(&mut self.heard_buf);
                let spoken = spoken.trim();
                if !spoken.is_empty() {
                    let ep_clipped = clip(spoken, 600);
                    let conv_clipped = clip(spoken, 360);
                    self.maybe_set_goal(&conv_clipped);
                    self.ep_dialogue.push(EpisodeEntry::UserSpoken(ep_clipped));
                    self.push_conversation(format!("User (spoken): {conv_clipped}"));
                }
                self.asked = true;
                self.active = true;
                self.suppress_idle_open = false;
                self.suppress_passive_until_user = false;
                self.boost_next_thought = false;
                self.recent_actions.clear();
                self.repeat_cycle.clear();
                self.loop_compact_pending = false;
                self.last_passive_said = None;
                self.passive_dup_streak = 0;
                self.stuck_handoff = None;
                self.stuck_handoff_sent = false;
                self.pending_wait = None;
                self.clear_pending_zooms(true);
                self.consecutive_zooms = 0;
                if self.set.full_refresh_every > 0 && self.crops_since_full > 0 {
                    self.force_full_frame = true;
                    let have_full_encoded = self.encoded.as_ref().is_some_and(|e| {
                        e.items.first().is_some_and(|i| i.region.is_some_and(|(is_full, _)| is_full))
                    });
                    if !have_full_encoded {
                        self.seed_full_refresh_slot(now);
                    }
                }
                if self.set.quiet_when_idle || self.set.hold_frames_while_hearing || self.force_full_frame {
                    self.looked = false;
                }
            }
            return Ok(true);
        }
        // 2. The model's turn, one token at a time.
        if self.turn.is_some() {
            self.write_token(now, out)?;
            return Ok(true);
        }
        // 3. While someone is speaking, optionally run a fast zero-think mid-sentence peek every `peek_words` words;
        // when `hold_frames_while_hearing` is true, pre-encode `self.slot` into `self.encoded` via ViT without
        // prefilling into the LLM (so `Heard:` stays unbroken and `Event::Pause` skips the 30-100 ms ViT stall).
        if self.hearing {
            if self.set.peek_words > 0 && self.words_since_peek >= self.set.peek_words {
                self.words_since_peek = 0;
                self.open_peek(now)?;
                return Ok(true);
            }
            return if self.set.hold_frames_while_hearing {
                self.pre_encode_while_hearing()
            } else {
                self.read_frame()
            };
        }
        // 4. What came of its actions (wait for any in-flight native zoom request first so tool results stay in order).
        if !self.results.is_empty() && self.pending_zoom_req.is_none() {
            self.read_results()?;
            return Ok(true);
        }
        // 4a. Pending on-demand zoomed crops from internal `Action::Zoom` calls: encode and read right after
        // `<|im_start|>tool` results once any client actions/settle have drained so the next opening sees `Zoomed region N`.
        if self.pending.is_empty()
            && self.settle.is_none()
            && let Some((id, rect, zoom_img)) = self.pending_zooms.pop_front()
        {
            let picture = self.mind.encode_full(&zoom_img)?;
            let mut before = vec![];
            self.input(&mut before, true);
            let [x0, y0, x1, y1] = rect.box_1000;
            before.extend(self.tok.text(&format!("Zoomed region {id} [{x0}, {y0}, {x1}, {y1}]:\n")));
            before.extend(self.tok.scaffold("<|vision_start|>"));
            let after = self.tok.scaffold("<|vision_end|>");
            self.read(&[Part::Text(before), Part::Picture(&picture), Part::Text(after)])?;
            self.stood.text = true;
            self.looked = true;
            self.news = true;
            self.suppress_idle_open = false;
            self.boost_next_thought = true;
            return Ok(true);
        }
        // 4b. Spoken-only stuck handoff after a repeat-loop stop: inject one clean user turn instructing the
        // assistant to explain what blocked it (no tools allowed) instead of going silently mute.
        if !self.stuck_handoff_sent
            && self.pending.is_empty()
            && self.pending_zoom_req.is_none()
            && self.results.is_empty()
            && let Some(desc) = self.stuck_handoff.clone()
        {
            self.clear_pending_zooms(false);
            self.stuck_handoff_sent = true;
            let mut ids = vec![];
            self.input(&mut ids, true);
            ids.extend(self.tok.text(&format!(
                "Loop stopped: you repeated {desc} without progress. Do NOT call any tools — briefly tell the user in one sentence what blocked you and ask how they want to proceed."
            )));
            self.stood.text = true;
            self.active = true;
            self.news = true;
            self.suppress_idle_open = false;
            self.read(&[Part::Text(ids)])?;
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
        // 5a. Two-tier bounded context compaction (only at clean, safe step boundaries: never while actions are
        // pending, a freshly-read user utterance is waiting, or a stuck-handoff explanation is pending).
        if self.pending.is_empty()
            && self.pending_zooms.is_empty()
            && !self.asked
            && self.stuck_handoff.is_none()
            && self.openings.len() > self.last_compact_openings
        {
            let tokens = self.mind.context_tokens();
            let settle_ready = self.settle.is_none() || self.slot.as_ref().is_some_and(|f| f.at >= self.acted_at);
            if self.loop_compact_pending && (self.set.compact_idle_tokens > 0 || self.set.compact_hard_tokens > 0) && settle_ready {
                self.loop_compact_pending = false;
                self.compact(self.active, now)?;
                return Ok(true);
            }
            if !self.active && self.set.compact_idle_tokens > 0 && tokens >= self.set.compact_idle_tokens && self.settle.is_none() {
                self.compact(false, now)?;
                return Ok(true);
            }
            if self.active && self.set.compact_hard_tokens > 0 && tokens >= self.set.compact_hard_tokens && settle_ready {
                self.compact(true, now)?;
                return Ok(true);
            }
        }
        let idle = self.is_idle_suppressed() && !self.active;
        if idle && self.shown.has().is_some() {
            return Ok(false);
        }
        let passive = !self.active && !self.asked && !idle && self.shown.has().is_some();
        if passive && now < self.passive_cooldown_until {
            return Ok(false);
        }
        if !self.looked && self.read_frame()? {
            if (idle || self.suppress_idle_open) && self.shown.has().is_some() {
                // Baseline Frame 0 warmed silently on connect (or right after idle compaction) before any change.
                (self.news, self.looked, self.suppress_idle_open) = (false, false, false);
            }
            return Ok(true);
        }
        // 6. The model's opening.
        if self.news && self.settle.is_none() && !idle && !self.suppress_idle_open {
            self.open(now)?;
            return Ok(true);
        }
        Ok(false)
    }

    // ------------------------------------------------------------ compaction

    fn push_conversation(&mut self, entry: String) {
        self.conversation.push_back(entry);
        while self.conversation.len() > 16 {
            self.conversation.pop_front();
        }
    }

    fn push_action(&mut self, entry: String) {
        self.action_history.push_back(entry);
        while self.action_history.len() > 12 {
            self.action_history.pop_front();
        }
    }

    fn push_failed(&mut self, entry: String) {
        if self.failed_approaches.back().is_some_and(|last| last == &entry) {
            return;
        }
        self.failed_approaches.push_back(entry);
        while self.failed_approaches.len() > 6 {
            self.failed_approaches.pop_front();
        }
    }

    /// Records a substantive user request or standing preference (4+ words, or the first request when none
    /// exist yet), keeping up to 4 recent distinct entries so a newer request or preference does not erase
    /// earlier standing directives across compaction.
    fn maybe_set_goal(&mut self, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.recent_goals.is_empty() || trimmed.split_whitespace().count() >= 4 {
            let norm = normalize_spoken_for_dup(trimmed);
            self.recent_goals.retain(|g| normalize_spoken_for_dup(g) != norm);
            self.recent_goals.push_back(trimmed.to_string());
            while self.recent_goals.len() > 4 {
                self.recent_goals.pop_front();
            }
        }
    }

    /// Applies (when confirmed) or discards (when refused) any queued canvas state change for action `req_id`.
    fn apply_pending_canvas(&mut self, req_id: u32, confirmed: bool) {
        let Some(pos) = self.pending_canvas.iter().position(|(id, _)| *id == req_id) else {
            return;
        };
        let (_, mutation) = self.pending_canvas.remove(pos);
        if !confirmed {
            return;
        }
        match mutation {
            CanvasMutation::Clear => self.active_canvas.clear(),
            CanvasMutation::Remove(id) => {
                self.active_canvas.remove(&id);
            }
            CanvasMutation::Upsert { id, summary } => {
                self.active_canvas.insert(id, summary);
                while self.active_canvas.len() > 12 {
                    let Some(oldest) = self.active_canvas.keys().next().cloned() else { break };
                    self.active_canvas.remove(&oldest);
                }
            }
        }
    }

    /// Appends the current goal, earlier session requests/preferences, and active live canvas elements
    /// to a compaction handoff block.
    fn push_session_state_lines(&self, lines: &mut Vec<String>) {
        if let Some(goal) = self.recent_goals.back() {
            lines.push(format!("Current goal: {}", sanitize_chat_tags(goal)));
        }
        if self.recent_goals.len() > 1 {
            lines.push("Earlier session requests / preferences (keep in mind):".into());
            for earlier in self.recent_goals.iter().take(self.recent_goals.len() - 1) {
                lines.push(format!("- {}", sanitize_chat_tags(earlier)));
            }
        }
        if let Some(app) = &self.active_app {
            lines.push(format!("Active app: {}", sanitize_chat_tags(app)));
        }
        if !self.active_canvas.is_empty() {
            lines.push("Active canvas elements on screen (still live; use `canvas` patch/eval/remove/clear with these IDs):".into());
            for (id, summary) in &self.active_canvas {
                lines.push(format!("- #{}: {}", sanitize_chat_tags(id), sanitize_chat_tags(summary)));
            }
        }
    }

    /// Computes the safe Upper Sash token ceiling for the active compaction trigger so rewinding to `episode_slot`
    /// always leaves headroom for fresh Lower Sash visual frames and turns below `trigger_limit`.
    fn effective_upper_limit(&self, trigger_limit: usize) -> usize {
        let span = trigger_limit.saturating_sub(self.base_tokens);
        let headroom = (span / 3).max(1);
        let max_safe = trigger_limit.saturating_sub(headroom);
        if self.set.compact_upper_tokens > 0 {
            self.set.compact_upper_tokens.min(max_safe)
        } else {
            max_safe
        }
    }

    /// Ensures a frame is waiting in `self.slot` when a full-screen refresh has been requested so the refresh fires
    /// even if the desktop pixels have not changed since the last frame.
    fn seed_full_refresh_slot(&mut self, now: f64) {
        if self.slot.is_none() {
            if let Some(ready) = self.encoded.take() {
                self.slot = Some(ready.frame);
                self.times[SLOT] = self.times[ENCODED];
            } else if let Some(img) = self.shown.has() {
                let at = self.seen.unwrap_or(now).max(self.acted_at);
                self.slot = Some(Frame { at, image: Arc::new(img.clone()) });
                self.times[SLOT] = Timing { at, arrived: now, free: now, ..Timing::default() };
            }
        }
    }

    /// Advancing Sawtooth Compaction ("Upper Sash" + "Lower Sash"):
    /// - Normally rewinds KV/recurrent state to the moving `episode_slot`, promotes the completed Lower Sash text
    ///   (user requests, tool outputs, collapsed actions, and real assistant replies — zero screenshots) into the
    ///   Upper Sash, and advances `episode_slot`.
    /// - When the text-only Upper Sash itself hits `effective_upper_limit`, rolls back to `base_slot`, injects a
    ///   structured session handoff (goal, active app, conversation, failed approaches, recent actions), and resets
    ///   `episode_slot` right after it.
    /// - Always preserves the newest screen frame in `self.slot` so the next step establishes a fresh `Region 0`.
    fn compact(&mut self, mid_task: bool, now: f64) -> Result<()> {
        if self.slot.is_none() {
            if let Some(ready) = self.encoded.take() {
                self.slot = Some(ready.frame);
                self.times[SLOT] = self.times[ENCODED];
            } else if let Some(img) = self.shown.has() {
                let at = self.seen.unwrap_or(now);
                self.slot = Some(Frame { at, image: Arc::new(img.clone()) });
                self.times[SLOT] = Timing { at, arrived: now, free: now, ..Timing::default() };
            }
        }
        if let Some(r) = &mut self.recorder {
            r.line(json!({ "compact": mid_task }))?;
        }

        let trigger_limit = if mid_task && self.set.compact_hard_tokens > 0 {
            self.set.compact_hard_tokens
        } else {
            self.set.compact_idle_tokens.max(self.set.compact_hard_tokens)
        };
        let upper_limit = self.effective_upper_limit(trigger_limit);
        let ep_tokens = self.mind.episode_tokens();
        let full_reset = ep_tokens > self.base_tokens && ep_tokens >= upper_limit;
        self.pending_wait = None;
        self.clear_pending_zooms(false);
        self.consecutive_zooms = 0;

        let ep_dialogue = std::mem::take(&mut self.ep_dialogue);
        let ep_actions = std::mem::take(&mut self.ep_actions);

        if full_reset {
            self.mind.restart()?;
            self.full_compactions += 1;
        } else {
            self.mind.restart_episode()?;
            self.episode_compactions += 1;
        }

        self.stood = Stood { input: false, text: false, owed: "" };
        self.regions = vec![Some(Rect::FULL)];
        self.shown = Diff::new(UNIT, self.set.diff_threshold, if self.set.frame_mode == FrameMode::Regions { usize::MAX } else { self.set.budget }).without_moves();
        self.encoded = None;
        self.looked = false;
        self.crops_since_full = 0;
        self.force_full_frame = false;
        self.passive_dup_streak = 0;
        self.recent_thoughts.clear();
        self.thought_dup_streak = 0;
        self.boost_next_thought = mid_task;
        self.cancels = 0;
        self.settle = None;
        self.acted_at = f64::NEG_INFINITY;
        self.compactions += 1;
        self.last_compact_openings = self.openings.len();
        self.last_shown_app = None;
        self.held_keys.clear();
        self.last_action_nonblocking = false;
        self.words_since_peek = 0;
        self.suppress_idle_open = !mid_task;
        self.news = mid_task;

        // 1. Commit the promoted episode (or structured session rollup on full_reset) into the Upper Sash,
        // ending cleanly on `<|im_end|>\n` so `set_episode()` snapshots a closed turn boundary.
        let mut upper_ids: Vec<u32> = vec![];
        if full_reset {
            let mut lines: Vec<String> = vec!["Context compacted (older screenshots cleared). Session handoff:".into()];
            self.push_session_state_lines(&mut lines);
            if !self.conversation.is_empty() {
                lines.push("Recent conversation:".into());
                for item in &self.conversation {
                    lines.push(format!("- {}", sanitize_chat_tags(item)));
                }
            }
            if !self.failed_approaches.is_empty() {
                lines.push("Failed / refused approaches (avoid repeating):".into());
                for item in &self.failed_approaches {
                    lines.push(format!("- {}", sanitize_chat_tags(item)));
                }
            }
            if !self.action_history.is_empty() {
                lines.push("Recent actions:".into());
                for item in &self.action_history {
                    lines.push(format!("- {}", sanitize_chat_tags(item)));
                }
            }
            if lines.len() > 1 {
                upper_ids.extend(self.tok.scaffold(&format!("{START}user\n")));
                upper_ids.extend(self.tok.text(&lines.join("\n")));
                upper_ids.extend(self.tok.scaffold(END));
            }
        } else if !ep_dialogue.is_empty() || !ep_actions.is_empty() {
            self.episode_seq += 1;
            let mut user_lines: Vec<String> = vec![format!("Context compacted (older screenshots cleared). Episode {}:", self.episode_seq)];
            if let Some(app) = &self.active_app {
                user_lines.push(format!("Active app: {}", sanitize_chat_tags(app)));
            }
            if !self.active_canvas.is_empty() {
                let ids: Vec<String> = self
                    .active_canvas
                    .iter()
                    .map(|(id, s)| format!("#{} ({})", sanitize_chat_tags(id), sanitize_chat_tags(s)))
                    .collect();
                user_lines.push(format!("Active canvas: {}", ids.join(", ")));
            }
            let flush_user = |ids: &mut Vec<u32>, lines: &mut Vec<String>, tok: &Tokenizer| {
                if !lines.is_empty() {
                    ids.extend(tok.scaffold(&format!("{START}user\n")));
                    ids.extend(tok.text(&lines.join("\n")));
                    ids.extend(tok.scaffold(END));
                    lines.clear();
                }
            };
            let mut actions_pending = collapse_actions(&ep_actions);
            for entry in ep_dialogue {
                match entry {
                    EpisodeEntry::User(s) => user_lines.push(format!("- User: {}", sanitize_chat_tags(&s))),
                    EpisodeEntry::UserSpoken(s) => user_lines.push(format!("- User (spoken): {}", sanitize_chat_tags(&s))),
                    EpisodeEntry::UserCanvas(s) => user_lines.push(format!("- User (canvas): {}", sanitize_chat_tags(&s))),
                    EpisodeEntry::ToolOutput(s) => user_lines.push(format!("- Tool output: {}", sanitize_chat_tags(&s))),
                    EpisodeEntry::Refused(s) => user_lines.push(format!("- Refused: {}", sanitize_chat_tags(&s))),
                    EpisodeEntry::Assistant(s) => {
                        let clean = sanitize_chat_tags(&s);
                        if !clean.trim().is_empty() {
                            if let Some(acts) = actions_pending.take() {
                                user_lines.push(format!("- Actions: {acts}"));
                            }
                            if user_lines.is_empty() {
                                user_lines.push(format!("Episode {} continuation:", self.episode_seq));
                            }
                            flush_user(&mut upper_ids, &mut user_lines, &self.tok);
                            upper_ids.extend(self.tok.scaffold(&format!("{START}assistant\n<think></think>")));
                            upper_ids.extend(self.tok.text(clean.trim()));
                            upper_ids.extend(self.tok.scaffold(END));
                        }
                    }
                }
            }
            if let Some(acts) = actions_pending.take() {
                user_lines.push(format!("- Actions: {acts}"));
            }
            flush_user(&mut upper_ids, &mut user_lines, &self.tok);
        }

        if !upper_ids.is_empty() {
            self.read(&[Part::Text(upper_ids)])?;
            self.mind.set_episode()?;
        }

        // 2. For mid-task compaction, open the fresh Lower Sash user turn with an ephemeral continuation cue
        // (goal + immediate recent actions + failed approaches) right before the fresh `Region 0` screen. Because
        // this sits after `episode_slot`, it will not accumulate across future sawtooth rewinds.
        if mid_task {
            let mut lines: Vec<String> = vec![
                "Context compacted mid-task (older screenshots cleared). Continue the current task using the fresh screen below.".into(),
            ];
            self.push_session_state_lines(&mut lines);
            if !self.failed_approaches.is_empty() {
                lines.push("Avoid repeating (previously failed/refused):".into());
                for item in self.failed_approaches.iter().rev().take(3).rev() {
                    lines.push(format!("- {}", sanitize_chat_tags(item)));
                }
            }
            if !self.action_history.is_empty() {
                lines.push("Recent actions:".into());
                for item in self.action_history.iter().rev().take(4).rev() {
                    lines.push(format!("- {}", sanitize_chat_tags(item)));
                }
            }
            let mut ids = vec![];
            self.input(&mut ids, true);
            ids.extend(self.tok.text(&lines.join("\n")));
            self.stood.text = true;
            self.read(&[Part::Text(ids)])?;
        }
        Ok(())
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
        while let Some(Said::Typed(_) | Said::CanvasEvent { .. } | Said::Word(_)) = self.said.front() {
            match self.said.pop_front() {
                Some(Said::Typed(words)) => {
                    if !self.heard_buf.trim().is_empty() {
                        let ep_flushed = clip(self.heard_buf.trim(), 600);
                        let flushed = clip(self.heard_buf.trim(), 360);
                        self.ep_dialogue.push(EpisodeEntry::UserSpoken(ep_flushed));
                        self.push_conversation(format!("User (spoken): {flushed}"));
                        self.heard_buf.clear();
                    }
                    let ep_clipped = clip(&words, 600);
                    let clipped = clip(&words, 360);
                    self.maybe_set_goal(&clipped);
                    self.ep_dialogue.push(EpisodeEntry::User(ep_clipped));
                    self.push_conversation(format!("User: {clipped}"));
                    self.input(&mut ids, true);
                    ids.extend(self.tok.text(&words));
                    // Typed words are whole, and end whatever was being said.
                    (self.hearing, self.asked, self.active, self.suppress_idle_open) = (false, true, true, false);
                    self.words_since_peek = 0;
                    self.recent_thoughts.clear();
                    self.thought_dup_streak = 0;
                    self.boost_next_thought = false;
                    self.suppress_passive_until_user = false;
                    self.clear_pending_zooms(true);
                    self.consecutive_zooms = 0;
                    if self.set.full_refresh_every > 0 && self.crops_since_full > 0 {
                        self.force_full_frame = true;
                        let at = self.seen.unwrap_or(0.0);
                        self.seed_full_refresh_slot(at);
                    }
                    if self.set.quiet_when_idle || self.force_full_frame {
                        self.looked = false;
                    }
                }
                Some(Said::CanvasEvent { id, event, data }) => {
                    if !self.heard_buf.trim().is_empty() {
                        let ep_flushed = clip(self.heard_buf.trim(), 600);
                        let flushed = clip(self.heard_buf.trim(), 360);
                        self.ep_dialogue.push(EpisodeEntry::UserSpoken(ep_flushed));
                        self.push_conversation(format!("User (spoken): {flushed}"));
                        self.heard_buf.clear();
                    }
                    let msg = if data.trim().is_empty() {
                        format!("[Canvas #{id} event={event:?}]")
                    } else {
                        format!("[Canvas #{id} event={event:?}]: {}", clip(&data, 600))
                    };
                    self.ep_dialogue.push(EpisodeEntry::UserCanvas(clip(&msg, 600)));
                    self.push_conversation(format!("User (canvas): {}", clip(&msg, 360)));
                    self.input(&mut ids, true);
                    ids.extend(self.tok.text(&msg));
                    (self.hearing, self.asked, self.active, self.suppress_idle_open) = (false, true, true, false);
                    self.words_since_peek = 0;
                    self.recent_thoughts.clear();
                    self.thought_dup_streak = 0;
                    self.boost_next_thought = false;
                    self.suppress_passive_until_user = false;
                    self.clear_pending_zooms(true);
                    self.consecutive_zooms = 0;
                    if self.set.full_refresh_every > 0 && self.crops_since_full > 0 {
                        self.force_full_frame = true;
                        let at = self.seen.unwrap_or(0.0);
                        self.seed_full_refresh_slot(at);
                    }
                    if self.set.quiet_when_idle || self.force_full_frame {
                        self.looked = false;
                    }
                }
                Some(Said::Word(word)) => {
                    if !self.hearing {
                        self.input(&mut ids, true);
                        ids.extend(self.tok.text("Heard:"));
                        self.hearing = true;
                        self.heard_buf.clear();
                        self.words_since_peek = 0;
                    }
                    if !self.heard_buf.is_empty() {
                        self.heard_buf.push(' ');
                    }
                    self.heard_buf.push_str(&word);
                    self.words_since_peek += 1;
                    ids.extend(self.tok.text(&format!(" {word}")));
                }
                _ => unreachable!(),
            }
            self.stood.text = true;
        }
        self.news = true;
        self.suppress_passive_until_user = false;
        self.recent_actions.clear();
        self.repeat_cycle.clear();
        self.loop_compact_pending = false;
        self.last_passive_said = None;
        self.passive_dup_streak = 0;
        self.stuck_handoff = None;
        self.stuck_handoff_sent = false;
        self.pending_wait = None;
        self.read(&[Part::Text(ids)])
    }

    /// Adds what the client reported of the model's actions, each as a result of its own, the way Qwen4 is given the
    /// results of its tools. An action that was carried out has nothing to say: what it did is on the screen.
    fn read_results(&mut self) -> Result<()> {
        let mut ids = self.tok.scaffold(if self.stood.input { END } else { self.stood.owed });
        for result in std::mem::take(&mut self.results) {
            ids.extend(self.tok.scaffold(&format!("{START}tool\n")));
            match result.as_deref() {
                Some(msg) => ids.extend(self.tok.text(msg)),
                None => {
                    let mut meta = vec![];
                    if let Some(app) = &self.active_app {
                        meta.push(format!("Active app: {app}"));
                    }
                    if !self.held_keys.is_empty() {
                        meta.push(format!("Held keys: {}", self.held_keys.join(", ")));
                    }
                    if !meta.is_empty() {
                        ids.extend(self.tok.text(&meta.join("\n")));
                    }
                }
            }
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
            if let Some(r) = &mut self.recorder {
                r.line(json!({ "shown": { "at": ready.frame.at, "squares": ready.squares } }))?;
            }
            let first_frame = self.shown.has().is_none();
            let mut texts: Vec<Vec<u32>> = Vec::with_capacity(ready.items.len() + 1);
            let mut total_squares = 0usize;
            for (idx, item) in ready.items.iter().enumerate() {
                total_squares += item.squares;
                let mut before = vec![];
                if idx == 0 {
                    let has_app_line = self.active_app.as_ref().is_some_and(|app| {
                        let is_full = item.region.is_some_and(|(f, _)| f) || first_frame;
                        is_full || self.last_shown_app.as_deref() != Some(app.as_str())
                    });
                    let has_held_line = !self.held_keys.is_empty();
                    self.input(&mut before, item.region.is_some() || has_app_line || has_held_line);
                    if has_app_line
                        && let Some(app) = self.active_app.clone()
                    {
                        before.extend(self.tok.text(&format!("Active app: {app}\n")));
                        self.last_shown_app = Some(app);
                    }
                    if has_held_line {
                        before.extend(self.tok.text(&format!("Held keys: {}\n", self.held_keys.join(", "))));
                    }
                } else {
                    before.extend(self.tok.scaffold("<|vision_end|>"));
                    before.extend(self.tok.text("\n"));
                }
                if let Some((is_full, rect)) = item.region {
                    let header = if is_full && first_frame {
                        "Region 0 [0, 0, 1000, 1000]:\n".to_string()
                    } else if is_full {
                        // Full-screen refresh supersedes earlier cropped regions; monotonic ID avoids KV ambiguity.
                        for old in &mut self.regions[1..] {
                            *old = None;
                        }
                        let id = self.regions.len();
                        self.regions.push(Some(Rect::FULL));
                        format!("Full screen (region {id} [0, 0, 1000, 1000]):\n")
                    } else {
                        let id = self.regions.len();
                        self.regions.push(Some(rect));
                        let [x0, y0, x1, y1] = rect.box_1000;
                        format!("Changed region {id} [{x0}, {y0}, {x1}, {y1}]:\n")
                    };
                    before.extend(self.tok.text(&header));
                }
                before.extend(self.tok.scaffold("<|vision_start|>"));
                texts.push(before);
            }
            texts.push(self.tok.scaffold("<|vision_end|>"));
            let mut parts: Vec<Part<M::Picture>> = Vec::with_capacity(ready.items.len() * 2 + 1);
            for (text, item) in texts.iter().zip(&ready.items) {
                parts.push(Part::Text(text.clone()));
                parts.push(Part::Picture(&item.picture));
            }
            parts.push(Part::Text(texts.pop().unwrap()));
            self.read(&parts)?;
            self.frames_read += 1;
            self.consecutive_zooms = 0;
            if self.set.frame_mode == FrameMode::Regions {
                if ready.items.first().is_some_and(|i| i.region.is_some_and(|(is_full, _)| is_full)) {
                    self.crops_since_full = 0;
                    self.force_full_frame = false;
                } else if !ready.items.is_empty() {
                    self.crops_since_full += 1;
                }
            }
            self.times[SEEN] = Timing { squares: total_squares, ..self.times[ENCODED] };
            // While it listens the model writes nothing, and goes on looking.
            (self.seen, self.looked, self.news, self.settle) = (Some(ready.frame.at), !self.hearing, true, None);
            self.stood.text = ready.items.first().is_some_and(|i| i.region.is_some());
            // With a budget, the same picture may hold more that the model has not been given yet.
            if ready.after.left() > 0 && self.slot.is_none() {
                (self.slot, self.times[SLOT]) = (Some(ready.frame), self.times[ENCODED]);
            }
            self.shown = ready.after;
            return Ok(true);
        }
        self.encode_slot_frame(false, false)
    }

    /// Pre-encodes the newest held frame (`self.slot`) through ViT while `self.hearing == true`
    /// without prefilling into the LLM, so `Event::Pause` immediately reads `self.encoded`.
    fn pre_encode_while_hearing(&mut self) -> Result<bool> {
        let will_force_full = self.set.frame_mode == FrameMode::Regions
            && (self.set.full_frames
                || self.force_full_frame
                || (self.set.full_refresh_every > 0 && self.crops_since_full > 0));
        self.encode_slot_frame(will_force_full, true)
    }

    fn encode_slot_frame(&mut self, force_full_override: bool, hearing_pre_encode: bool) -> Result<bool> {
        let acted_at = self.acted_at;
        let Some(frame) = self.slot.take_if(|f| f.at >= acted_at) else { return Ok(false) };
        // Worked out on a copy: the model's screen moves on when the model reads, and this may never be read.
        let first_frame = self.shown.has().is_none();
        let refresh_every = if !self.held_keys.is_empty() {
            self.set.full_refresh_every.saturating_mul(4)
        } else {
            self.set.full_refresh_every
        };
        let need_full = self.set.frame_mode == FrameMode::Regions
            && !first_frame
            && (force_full_override
                || self.force_full_frame
                || (refresh_every > 0 && self.crops_since_full >= refresh_every));
        let mut after = self.shown.clone();
        let squares = after.frame(&frame.image).squares;
        self.dropped_frames += self.encoded.take().is_some() as usize;
        if squares.is_empty() && !need_full {
            // The screen is as the model has it, perhaps again. There is nothing to read, and nothing was lost.
            self.shown = after;
            return Ok(false);
        }
        // In passive always-live mode (no active tool chain in flight), ignore tiny micro-jitter (menu-bar clock ticks,
        // blinking cursor, webcam sensor grain) without advancing `self.shown` so gradual motion accumulates cleanly.
        if !hearing_pre_encode
            && !first_frame
            && !need_full
            && !self.active
            && !self.asked
            && !self.set.quiet_when_idle
            && self.set.passive_min_squares > 0
            && squares.len() < self.set.passive_min_squares
        {
            return Ok(false);
        }
        let items = match self.set.frame_mode {
            FrameMode::Squares => {
                let picture = self.mind.encode(&frame.image, &squares)?;
                vec![ReadyItem { region: None, squares: squares.len(), picture }]
            }
            FrameMode::Regions => {
                let (cols, rows) = (frame.image.width / UNIT, frame.image.height / UNIT);
                if first_frame {
                    let picture = self.mind.encode_full(&frame.image)?;
                    vec![ReadyItem { region: Some((true, Rect::FULL)), squares: cols * rows, picture }]
                } else if need_full || self.set.full_frames {
                    let picture = self.mind.encode_full(&frame.image)?;
                    after.sync_full(&frame.image);
                    vec![ReadyItem { region: Some((true, Rect::FULL)), squares: cols * rows, picture }]
                } else {
                    match cluster_regions(&squares, cols, rows, self.set.region_cfg) {
                        RegionPlan::None => {
                            self.shown = after;
                            return Ok(false);
                        }
                        RegionPlan::Full => {
                            let picture = self.mind.encode_full(&frame.image)?;
                            after.sync_full(&frame.image);
                            vec![ReadyItem { region: Some((true, Rect::FULL)), squares: cols * rows, picture }]
                        }
                        RegionPlan::Crops(crops) => {
                            let mut out = Vec::with_capacity(crops.len());
                            for reg in crops {
                                let crop = frame.image.crop(reg.cols.clone(), reg.rows.clone(), UNIT)?;
                                let picture = self.mind.encode_crop(&frame.image, &crop, reg.cols.clone(), reg.rows.clone())?;
                                after.sync_region(&frame.image, reg.cols.clone(), reg.rows.clone());
                                out.push(ReadyItem { region: Some((false, reg.rect)), squares: reg.squares(), picture });
                            }
                            out
                        }
                    }
                }
            }
        };
        self.encoded = Some(Ready { frame, squares, items, after });
        self.times[ENCODED] = self.times[SLOT];
        Ok(true)
    }

    // ------------------------------------------------------------ writing

    /// Gives the model its turn. Depending on `ThinkMode`, either opens `<think>` with a turn budget or prefills
    /// `<think></think>` (matching `encoding_qwen4.py`) to skip thinking immediately.
    fn open(&mut self, now: f64) -> Result<()> {
        let (opened, before) = (self.mind.mark(), self.stood);
        let close = if before.input { END } else { before.owed };
        let boosted = std::mem::take(&mut self.boost_next_thought);
        let (skip_think, thought_limit) = match self.set.think_mode {
            ThinkMode::Auto => (false, self.set.max_thought),
            ThinkMode::Off => (true, 0),
            ThinkMode::Adaptive { followup_max } => {
                if self.asked {
                    (false, self.set.max_thought)
                } else if boosted && followup_max > 0 {
                    (false, followup_max.max(384).min(self.set.max_thought))
                } else {
                    (followup_max == 0, followup_max.min(self.set.max_thought))
                }
            }
        };
        let opener = if skip_think { "<think></think>" } else { "<think>" };
        let ids = self.tok.scaffold(&format!("{close}{START}assistant\n{opener}"));
        self.read(&[Part::Text(ids)])?;
        self.stood = Stood { input: false, text: false, owed: "" };
        let passive_dup_guard = if !self.asked && self.set.silent_sentinel {
            self.last_passive_said.clone()
        } else {
            None
        };
        self.turn = Some(Turn {
            opened,
            before,
            part: if skip_think { Writing::Words } else { Writing::Thought { tokens: 0 } },
            note: Opening { at: now, ..Opening::default() },
            cancelled: false,
            repeat_warned: false,
            repeat_stopped: false,
            thought_limit,
            actions: vec![],
            peek: false,
            interjected: false,
            silent_buf: String::new(),
            silent_resolved: !self.set.silent_sentinel && passive_dup_guard.is_none(),
            passive_dup_guard,
        });
        (self.news, self.asked) = (false, false);
        self.partial.clear();
        self.turn_said.clear();
        self.turn_thought.clear();
        Ok(())
    }

    /// Opens a fast zero-think speculative turn while the user is still mid-sentence. If the model stays silent
    /// (`<|im_end|>` or `[silent]`), the opening is rolled back with zero trace and `self.hearing` remains unbroken.
    fn open_peek(&mut self, now: f64) -> Result<()> {
        let (opened, before) = (self.mind.mark(), self.stood);
        let close = if before.input { END } else { before.owed };
        let ids = self.tok.scaffold(&format!("{close}{START}assistant\n<think></think>"));
        self.read(&[Part::Text(ids)])?;
        self.stood = Stood { input: false, text: false, owed: "" };
        self.turn = Some(Turn {
            opened,
            before,
            part: Writing::Words,
            note: Opening { at: now, ..Opening::default() },
            cancelled: false,
            repeat_warned: false,
            repeat_stopped: false,
            thought_limit: 0,
            actions: vec![],
            peek: true,
            interjected: false,
            silent_buf: String::new(),
            silent_resolved: !self.set.silent_sentinel,
            passive_dup_guard: None,
        });
        self.partial.clear();
        self.turn_said.clear();
        self.turn_thought.clear();
        Ok(())
    }

    /// Commits a speculative mid-sentence peek as an active proactive interjection right before its first real output.
    fn commit_interjection(&mut self, turn: &mut Turn<M::Mark>, out: &mut Vec<Out>) {
        if turn.peek && !turn.interjected {
            turn.interjected = true;
            let partial = std::mem::take(&mut self.heard_buf);
            if !partial.trim().is_empty() {
                self.ep_dialogue.push(EpisodeEntry::UserSpoken(clip(partial.trim(), 600)));
                self.push_conversation(format!("User (spoken, interrupted): {}", clip(partial.trim(), 360)));
            }
            self.hearing = false;
            self.active = true;
            out.push(Out::Interject);
        }
    }

    fn write_token(&mut self, now: f64, out: &mut Vec<Out>) -> Result<()> {
        let mut turn = self.turn.take().expect("only called while the model is writing");
        match turn.part {
            Writing::Thought { .. } if self.thought_should_close(&turn) => {
                self.flush(out, false);
                let ids = self.tok.scaffold("</think>");
                self.read(&[Part::Text(ids)])?;
                turn.part = Writing::Words;
            }
            Writing::Thought { tokens } => {
                let mark = self.eager_pre_write_mark(&turn).then(|| self.mind.mark());
                let t = self.write()?;
                if t == self.think_end {
                    if let Some(m) = mark {
                        self.mind.unmark(m);
                    }
                    self.flush(out, false);
                    turn.part = Writing::Words;
                } else if t == self.end {
                    // A turn that ends in the middle of a thought is over. The thought is closed first, so that the
                    // conversation keeps the form the model knows.
                    if let Some(m) = mark {
                        self.back(m)?;
                        if m != turn.opened {
                            self.mind.unmark(m);
                        }
                    } else if self.mind.supports_deferred_unread() {
                        self.mind.discard_unread();
                    }
                    return self.finish(turn, CUT, now, out);
                } else {
                    if let Some(m) = mark {
                        self.mind.unmark(m);
                    }
                    turn.note.kept = true;
                    turn.note.thought += 1;
                    self.put(t, out, false);
                    turn.part = Writing::Thought { tokens: tokens + 1 };
                }
            }
            Writing::Words => {
                if self.set.measure_quiet && turn.note.quiet.is_none() {
                    turn.note.quiet = Some(self.chance(self.end)?);
                }
                // Eager pre-write mark is only needed for non-deferred `Mind`s (`Scripted`, etc.).
                // Deferred-unread `Mind`s (`Session` / `SlotMind`) skip per-token 64.58 MB snapshots
                // completely, using O(1) `discard_unread()` on stray control tokens and taking a real
                // snapshot via `mark_before_unread()` ONLY when `t == self.call_open`.
                let mark = self.eager_pre_write_mark(&turn).then(|| self.mind.mark());
                let t = self.write()?;
                if t == self.end {
                    if let Some(m) = mark {
                        self.mind.unmark(m);
                    }
                    if !turn.silent_resolved {
                        // Flush any remaining UTF-8 bytes into `silent_buf` before checking the sentinel.
                        if !self.partial.is_empty() {
                            turn.silent_buf.push_str(&String::from_utf8_lossy(&self.partial));
                            self.partial.clear();
                        }
                        let trimmed = turn.silent_buf.trim();
                        let is_dup = turn.passive_dup_guard.as_deref().is_some_and(|prev| is_dup_final(trimmed, prev));
                        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("[silent]") || is_dup {
                            turn.silent_buf.clear();
                            if turn.note.said == 0 && turn.note.calls == 0 {
                                turn.note.kept = false;
                            }
                            if !is_dup {
                                turn.passive_dup_guard = None;
                            }
                        } else {
                            let text = std::mem::take(&mut turn.silent_buf);
                            turn.silent_resolved = true;
                            turn.passive_dup_guard = None;
                            turn.note.kept = true;
                            turn.note.said += 1;
                            turn.note.first.get_or_insert(now);
                            self.commit_interjection(&mut turn, out);
                            self.turn_said.push_str(&text);
                            out.push(Out::Say(text));
                        }
                    }
                    return self.finish(turn, "\n", now, out);
                } else if t == self.call_open {
                    if !turn.silent_resolved {
                        if !self.partial.is_empty() {
                            turn.silent_buf.push_str(&String::from_utf8_lossy(&self.partial));
                            self.partial.clear();
                        }
                        let text = std::mem::take(&mut turn.silent_buf);
                        turn.silent_resolved = true;
                        let trimmed = text.trim();
                        let is_dup = turn.passive_dup_guard.as_deref().is_some_and(|prev| is_dup_final(trimmed, prev));
                        turn.passive_dup_guard = None;
                        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("[silent]") && !is_dup {
                            turn.note.kept = true;
                            turn.note.said += 1;
                            turn.note.first.get_or_insert(now);
                            self.commit_interjection(&mut turn, out);
                            self.turn_said.push_str(&text);
                            out.push(Out::Say(text));
                        }
                    } else {
                        self.flush(out, true);
                    }
                    let call_mark = if let Some(m) = mark {
                        m
                    } else if self.mind.supports_deferred_unread() && (turn.note.kept || turn.note.thought > 0) {
                        self.mind.mark_before_unread()
                    } else {
                        turn.opened
                    };
                    self.call.clear();
                    turn.part = Writing::Call { mark: call_mark, tokens: 0 };
                } else if self.tok.is_control(t) {
                    // A stray marker would garble the conversation. It is taken back, and the turn ends there.
                    if let Some(m) = mark {
                        let _ = self.back(m);
                        if m != turn.opened {
                            self.mind.unmark(m);
                        }
                    } else if self.mind.supports_deferred_unread() {
                        self.mind.discard_unread();
                    }
                    return self.finish(turn, END, now, out);
                } else if !turn.silent_resolved {
                    if let Some(m) = mark {
                        self.mind.unmark(m);
                    }
                    self.partial.extend(self.tok.token_bytes(t));
                    let whole = match std::str::from_utf8(&self.partial) {
                        Ok(_) => self.partial.len(),
                        Err(e) if e.error_len().is_none() => e.valid_up_to(),
                        Err(_) => self.partial.len(),
                    };
                    if whole > 0 {
                        let chunk = String::from_utf8_lossy(&self.partial[..whole]).into_owned();
                        self.partial.drain(..whole);
                        turn.silent_buf.push_str(&chunk);
                    }
                    let trimmed = turn.silent_buf.trim_start();
                    let silent_prefix = self.set.silent_sentinel
                        && (trimmed.is_empty() || "[silent]".starts_with(&trimmed.to_ascii_lowercase()));
                    let dup_prefix = turn.passive_dup_guard.as_deref().is_some_and(|prev| is_dup_prefix(trimmed, prev));
                    if !silent_prefix && !dup_prefix {
                        let text = std::mem::take(&mut turn.silent_buf);
                        turn.silent_resolved = true;
                        turn.passive_dup_guard = None;
                        turn.note.kept = true;
                        turn.note.said += 1;
                        turn.note.first.get_or_insert(now);
                        self.commit_interjection(&mut turn, out);
                        self.turn_said.push_str(&text);
                        out.push(Out::Say(text));
                    }
                } else {
                    if let Some(m) = mark {
                        self.mind.unmark(m);
                    }
                    turn.note.kept = true;
                    turn.note.said += 1;
                    turn.note.first.get_or_insert(now);
                    self.commit_interjection(&mut turn, out);
                    self.put(t, out, true);
                }
            }
            Writing::Call { mark, tokens } => {
                let t = self.write()?;
                if t == self.call_close {
                    let text = String::from_utf8_lossy(&self.call).into_owned();
                    let prev_click = self.recent_actions.back().and_then(|a| match *a {
                        Action::Click(p) | Action::Double(p) | Action::Right(p) => Some(p),
                        _ => None,
                    });
                    let resolved = Action::parse_with_region_err(&text)
                        .and_then(|(a, r)| a.resolve_err_with_prev(r, &self.regions, prev_click));
                    match resolved {
                        Ok(action) if self.stuck_handoff.is_some() => {
                            // Tool calls are disallowed on the final spoken stuck-handoff turn (checked before target_moved).
                            self.back(mark)?;
                            if mark != turn.opened {
                                self.mind.unmark(mark);
                            }
                            out.push(Out::Cancelled(format!("blocked tool during stuck handoff: {}", action.short())));
                            turn.repeat_stopped = true;
                            self.finish(turn, END, now, out)?;
                            return Ok(());
                        }
                        Ok(action) if self.cancels < self.set.max_cancels && self.target_moved(&action) => {
                            // What it pointed at has changed since it looked. The call is taken back, and it gets
                            // another opening once it has seen the change.
                            self.cancels += 1;
                            self.back(mark)?;
                            if mark != turn.opened {
                                self.mind.unmark(mark);
                            }
                            out.push(Out::Cancelled(action.short()));
                            turn.cancelled = true;
                            self.finish(turn, END, now, out)?;
                            self.news = true;
                            return Ok(());
                        }
                        Ok(action) => {
                            if self.set.max_repeats > 0 && self.repeat_cycle.iter().any(|c| same_action_for_repeat(c, &action)) {
                                self.back(mark)?;
                                if mark != turn.opened {
                                    self.mind.unmark(mark);
                                }
                                out.push(Out::Cancelled(format!("stopped repeat loop: {}", action.short())));
                                turn.repeat_stopped = true;
                                self.stuck_handoff = Some(action.short());
                                self.stuck_handoff_sent = false;
                                self.recent_actions.clear();
                                self.repeat_cycle.clear();
                                self.loop_compact_pending = false;
                                self.finish(turn, END, now, out)?;
                                return Ok(());
                            }
                            let loop_hit = if self.set.max_repeats > 0 {
                                self.detect_repeat_loop(&action)
                            } else {
                                None
                            };
                            if let Some((cycle, limit, desc)) = loop_hit {
                                let period = cycle.len();
                                let is_pointer = |a: &Action| matches!(a, Action::Click(..) | Action::Double(..) | Action::Right(..) | Action::Drag(..));
                                let has_pointer = cycle.iter().any(is_pointer);
                                self.repeat_cycle = cycle;
                                turn.repeat_warned = true;
                                out.push(Out::Cancelled(format!("repeated {}", action.short())));
                                self.push_failed(format!("Repeated loop blocked: {desc}"));
                                let msg = if period == 1 && is_pointer(&action) && self.set.allow_zoom {
                                    format!(
                                        "Not carried out: you already ran {} {} times in a row. Stop clicking that spot — call zoom around the target to inspect it closely and re-verify the exact [x, y] coordinates, try a menu or keyboard shortcut, or stop and tell the user.",
                                        action.short(),
                                        limit
                                    )
                                } else if period == 1 {
                                    format!(
                                        "Not carried out: you already ran {} {} times in a row. Stop repeating it, inspect the current screen, and either try a different action or stop and tell the user.",
                                        action.short(),
                                        limit
                                    )
                                } else if has_pointer {
                                    format!(
                                        "Not carried out: you already repeated the {period}-step loop ({desc}) {limit} times in a row. Stop repeating it, inspect the current screen and re-verify your exact [x, y] coordinates (earlier clicks may have landed on an adjacent target), and either try a genuinely different approach or stop and tell the user."
                                    )
                                } else {
                                    format!(
                                        "Not carried out: you already repeated the {period}-step loop ({desc}) {limit} times in a row. Stop repeating it, inspect the current screen, and either try a genuinely different approach or stop and tell the user."
                                    )
                                };
                                self.results.push_back(Some(msg));
                                if self.set.full_refresh_every > 0 {
                                    self.force_full_frame = true;
                                    self.seed_full_refresh_slot(now);
                                }
                                // On long single-action loops (limit >= 4, e.g. scroll x6 / key x6), trigger an immediate
                                // Sawtooth episode compaction to shatter the greedy KV verbatim-copying attractor.
                                if period == 1
                                    && limit >= 4
                                    && (self.set.compact_idle_tokens > 0 || self.set.compact_hard_tokens > 0)
                                {
                                    self.loop_compact_pending = true;
                                }
                            } else if let Action::Zoom(box_1000) = action {
                                // Internal foveated `zoom` tool: crops and magnifies a rectangular area without touching
                                // OS input or mutating `self.shown`. Capped at 2 consecutive zooms to prevent loops.
                                let bw = box_1000[2].saturating_sub(box_1000[0]);
                                let bh = box_1000[3].saturating_sub(box_1000[1]);
                                if !self.set.allow_zoom {
                                    turn.note.unread += 1;
                                    self.results.push_back(Some("Zoom is not enabled in this session.".into()));
                                } else if !self.pending.is_empty() || self.pending_wait.is_some() {
                                    turn.note.unread += 1;
                                    self.results.push_back(Some(
                                        "Call zoom in its own turn before acting or waiting, not in the same turn as another action.".into(),
                                    ));
                                } else if self.consecutive_zooms >= 2 {
                                    turn.note.unread += 1;
                                    self.results.push_back(Some(
                                        "Already zoomed twice in a row; act on the zoomed region or reply to the user.".into(),
                                    ));
                                } else if bw >= 850 && bh >= 850 {
                                    turn.note.unread += 1;
                                    self.results.push_back(Some(
                                        "Zoom box covers almost the whole screen; pass a smaller [x0, y0, x1, y1] box around the target.".into(),
                                    ));
                                } else if self.set.client_native_zoom && self.shown.has().is_some() {
                                    // Request true native Retina pixels from the connected client; falls back locally on refusal.
                                    let padded = pad_zoom_box_1000(box_1000);
                                    let region_id = self.regions.len();
                                    self.regions.push(Some(Rect { box_1000: padded, zoomed: true }));
                                    let req_id = self.next_id;
                                    self.next_id += 1;
                                    self.pending.push(req_id);
                                    self.pending_zoom_req = Some((req_id, region_id, padded));
                                    self.consecutive_zooms += 1;
                                    self.recent_actions.push_back(Action::Zoom(padded));
                                    while self.recent_actions.len() > 24 {
                                        self.recent_actions.pop_front();
                                    }
                                    self.cancels = 0;
                                    let [x0, y0, x1, y1] = padded;
                                    turn.note.calls += 1;
                                    turn.note.first.get_or_insert(now);
                                    turn.actions.push(format!("zoom [{x0},{y0},{x1},{y1}] -> r{region_id}"));
                                    self.commit_interjection(&mut turn, out);
                                    out.push(Out::Zoom { id: req_id, box_1000: padded });
                                } else if let Some(shown) = self.shown.has() {
                                    let padded = (shown.width, shown.height);
                                    let crop_res = match &self.native_frame {
                                        Some((nat, active)) => nat.crop_and_scale_box_in_padded(box_1000, *active, padded, 1280, 256, UNIT),
                                        None => shown.crop_and_scale_box(box_1000, 1280, 256, UNIT),
                                    };
                                    match crop_res {
                                        Ok((zoom_img, exact_rect)) => {
                                            let id = self.regions.len();
                                            self.regions.push(Some(exact_rect));
                                            let [x0, y0, x1, y1] = exact_rect.box_1000;
                                            self.pending_zooms.push_back((id, exact_rect, zoom_img));
                                            self.consecutive_zooms += 1;
                                            self.recent_actions.push_back(Action::Zoom(exact_rect.box_1000));
                                            while self.recent_actions.len() > 24 {
                                                self.recent_actions.pop_front();
                                            }
                                            self.results.push_back(Some(zoom_result_text(id, exact_rect, self.consecutive_zooms)));
                                            self.cancels = 0;
                                            turn.note.calls += 1;
                                            turn.note.first.get_or_insert(now);
                                            turn.actions.push(format!("zoom [{x0},{y0},{x1},{y1}] -> r{id}"));
                                            self.commit_interjection(&mut turn, out);
                                        }
                                        Err(e) => {
                                            turn.note.unread += 1;
                                            self.results.push_back(Some(format!("Zoom failed: {e}")));
                                        }
                                    }
                                } else {
                                    turn.note.unread += 1;
                                    self.results.push_back(Some("Zoom unavailable: no screen frame has been read yet.".into()));
                                }
                            } else if let Action::Wait(ms) = action {
                                // Native `wait` tool: pauses internally without sending any OS or canvas action.
                                // If earlier client actions in the same turn are still pending, defer flushing the wait
                                // result and timer until `pending` drains so tool-result order stays exact.
                                // Keep `repeat_cycle` intact across `wait` so waiting does not reset a blocked click loop.
                                self.clear_pending_zooms(true);
                                self.consecutive_zooms = 0;
                                self.recent_actions.push_back(Action::Wait(ms));
                                while self.recent_actions.len() > 24 {
                                    self.recent_actions.pop_front();
                                }
                                self.cancels = 0;
                                if self.pending.is_empty() {
                                    let until = now + (ms as f64 / 1000.0);
                                    self.acted_at = self.acted_at.max(until);
                                    self.settle = Some(self.settle.map_or(until, |prev| prev.max(until)));
                                    self.results.push_back(Some(format!("Waited {ms} ms.")));
                                } else {
                                    self.pending_wait = Some(self.pending_wait.map_or(ms, |prev| prev.max(ms)));
                                }
                                turn.note.calls += 1;
                                turn.note.first.get_or_insert(now);
                                turn.actions.push(format!("wait {ms}ms"));
                                self.commit_interjection(&mut turn, out);
                            } else {
                                self.repeat_cycle.clear();
                                self.clear_pending_zooms(true);
                                self.consecutive_zooms = 0;
                                self.recent_actions.push_back(action.clone());
                                while self.recent_actions.len() > 24 {
                                    self.recent_actions.pop_front();
                                }
                                let id = self.next_id;
                                self.next_id += 1;
                                self.pending.push(id);
                                self.cancels = 0;
                                match &action {
                                    Action::SetKeys(keys) => {
                                        self.held_keys = keys.clone();
                                        self.last_action_nonblocking = true;
                                    }
                                    Action::CanvasDraw(draw) => {
                                        self.last_action_nonblocking = true;
                                        match draw.shape.as_str() {
                                            "clear" => self.pending_canvas.push((id, CanvasMutation::Clear)),
                                            "remove" => {
                                                if let Some(cid) = draw.id.clone() {
                                                    self.pending_canvas.push((id, CanvasMutation::Remove(cid)));
                                                }
                                            }
                                            other => {
                                                if let Some(cid) = draw.id.clone() {
                                                    self.pending_canvas.push((
                                                        id,
                                                        CanvasMutation::Upsert {
                                                            id: cid,
                                                            summary: format!("draw {other}"),
                                                        },
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                    Action::Canvas(op) => {
                                        self.last_action_nonblocking = true;
                                        let cid = op.id.clone().unwrap_or_else(|| "main".into());
                                        match op.action.as_str() {
                                            "clear" => self.pending_canvas.push((id, CanvasMutation::Clear)),
                                            "remove" => self.pending_canvas.push((id, CanvasMutation::Remove(cid))),
                                            "mount" | "patch" => {
                                                let mut parts = vec!["card".to_string()];
                                                if let Some(title) = &op.title {
                                                    parts.push(format!("{:?}", clip(title, 48)));
                                                }
                                                if let Some([x0, y0, x1, y1]) = op.r#box {
                                                    parts.push(format!("box [{x0}, {y0}, {x1}, {y1}]"));
                                                }
                                                let summary = if op.action == "patch" && parts.len() == 1 {
                                                    self.active_canvas
                                                        .get(&cid)
                                                        .cloned()
                                                        .unwrap_or_else(|| "card".into())
                                                } else {
                                                    parts.join(" ")
                                                };
                                                self.pending_canvas.push((id, CanvasMutation::Upsert { id: cid, summary }));
                                            }
                                            _ => {}
                                        }
                                    }
                                    Action::Type(_) | Action::Key(_) | Action::HoldKey(..) => {
                                        self.held_keys.clear();
                                        self.last_action_nonblocking = false;
                                    }
                                    _ => {
                                        self.last_action_nonblocking = false;
                                    }
                                }
                                turn.note.calls += 1;
                                turn.note.first.get_or_insert(now);
                                turn.actions.push(action.short());
                                self.commit_interjection(&mut turn, out);
                                out.push(Out::Act { id, action });
                            }
                        }
                        // The call stays where the model wrote it, and it is told specifically why nothing came of it.
                        Err(why) => {
                            turn.note.unread += 1;
                            self.results.push_back(Some(format!("That call could not be read ({why}), so nothing was done.")));
                        }
                    }
                    if mark != turn.opened {
                        self.mind.unmark(mark);
                    }
                    turn.note.kept = true;
                    turn.part = Writing::Words;
                } else if self.tok.is_control(t)
                    || tokens + 1 >= if is_canvas_call(&self.call) { self.set.max_canvas_call.max(self.set.max_call) } else { self.set.max_call }
                {
                    // It never finished the call: the turn ended inside it, or it ran on and on. An unfinished call
                    // never fires, and is taken back.
                    self.back(mark)?;
                    if mark != turn.opened {
                        self.mind.unmark(mark);
                    }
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
        if turn.note.kept {
            self.mind.unmark(turn.opened);
            self.flush(out, !matches!(turn.part, Writing::Thought { .. }));
            self.stood = Stood { input: false, text: false, owed };
            let said = std::mem::take(&mut self.turn_said);
            let thought = std::mem::take(&mut self.turn_thought);
            if !turn.note.cut && self.stuck_handoff.is_none() && !turn.repeat_stopped {
                let norm_thought = normalize_spoken_for_dup(&thought);
                if norm_thought.len() >= 30 {
                    if self.recent_thoughts.iter().any(|prev| prev == &norm_thought) {
                        self.thought_dup_streak += 1;
                        self.recent_thoughts.push_back(norm_thought);
                        while self.recent_thoughts.len() > 2 {
                            self.recent_thoughts.pop_front();
                        }
                        let can_compact = self.set.compact_idle_tokens > 0 || self.set.compact_hard_tokens > 0;
                        if self.thought_dup_streak == 2 && can_compact {
                            // 3 identical or 2-step alternating `<think>` turns: shatter the KV verbatim-copying
                            // attractor via immediate Sawtooth compaction before the model wastes more turns.
                            self.loop_compact_pending = true;
                            self.push_failed("Repeated identical reasoning loop — reset context".into());
                        } else if (self.thought_dup_streak >= 3 || (self.thought_dup_streak >= 2 && !can_compact))
                            && self.set.max_repeats > 0
                        {
                            self.stuck_handoff = Some("the same reasoning".into());
                            self.stuck_handoff_sent = false;
                            self.recent_actions.clear();
                            self.repeat_cycle.clear();
                            self.loop_compact_pending = false;
                            self.recent_thoughts.clear();
                            self.thought_dup_streak = 0;
                            turn.repeat_stopped = true;
                        }
                    } else {
                        self.recent_thoughts.push_back(norm_thought);
                        while self.recent_thoughts.len() > 2 {
                            self.recent_thoughts.pop_front();
                        }
                        self.thought_dup_streak = 0;
                    }
                } else if !norm_thought.is_empty() {
                    self.recent_thoughts.clear();
                    self.thought_dup_streak = 0;
                }
            }
            if !said.trim().is_empty() {
                self.ep_dialogue.push(EpisodeEntry::Assistant(clip(said.trim(), 600)));
                self.push_conversation(format!("Assistant: {}", clip(said.trim(), 360)));
                let norm = normalize_spoken_for_dup(&said);
                if !norm.is_empty() {
                    self.last_passive_said = Some(norm);
                }
                self.passive_dup_streak = 0;
            } else if turn.note.calls > 0 {
                self.last_passive_said = None;
                self.passive_dup_streak = 0;
            }
            for act in turn.actions.drain(..) {
                self.ep_actions.push(act.clone());
                self.push_action(format!("Action: {act}"));
            }
            out.push(Out::End);
        } else {
            self.partial.clear();
            self.turn_said.clear();
            self.turn_thought.clear();
            let rewound = self.back(turn.opened).is_ok();
            if rewound {
                self.mind.unmark(turn.opened);
                self.stood = turn.before;
                self.passive_dup_streak = 0;
            } else {
                // `turn.opened` was evicted from Session's snapshot ring buffer (e.g. a long `<think>` followed
                // by `[silent]` or suppressed duplicate passive speech). Keep the already-closed turn cleanly.
                self.stood = Stood { input: false, text: false, owed };
                if turn.passive_dup_guard.is_some()
                    && (self.set.compact_idle_tokens > 0 || self.set.compact_hard_tokens > 0)
                {
                    self.passive_dup_streak += 1;
                    if self.passive_dup_streak >= 2 {
                        self.loop_compact_pending = true;
                    }
                }
            }
            // Cut short before it had written anything, it did not choose to keep quiet.
            if !turn.note.cut {
                out.push(Out::Quiet);
            }
        }
        turn.note.until = now;
        let done_acting = !turn.note.cut
            && turn.note.calls == 0
            && turn.note.unread == 0
            && !turn.cancelled
            && !turn.repeat_warned
            && self.results.is_empty()
            && self.pending_zooms.is_empty();
        if self.stuck_handoff_sent {
            // The single spoken-only stuck-handoff turn has completed; suppress passive wakeups until
            // the user speaks or types so background screen changes cannot resurrect the stopped loop.
            self.stuck_handoff = None;
            self.stuck_handoff_sent = false;
            self.active = false;
            self.news = false;
            self.suppress_passive_until_user = true;
            if self.set.passive_frame_cooldown_s > 0.0 {
                self.passive_cooldown_until = now + self.set.passive_frame_cooldown_s;
            }
        } else if turn.repeat_stopped {
            // Keep active for the single pending stuck-handoff explanation turn; work() step 4b injects it next.
            self.active = self.stuck_handoff.is_some();
            self.news = self.stuck_handoff.is_some();
        } else if done_acting && !turn.peek {
            self.recent_actions.clear();
            self.repeat_cycle.clear();
            self.active = false;
            if self.set.passive_frame_cooldown_s > 0.0 {
                self.passive_cooldown_until = now + self.set.passive_frame_cooldown_s;
            }
        } else if turn.note.calls > 0 {
            self.passive_cooldown_until = f64::NEG_INFINITY;
        }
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
                    if mark != turn.opened {
                        self.mind.unmark(mark);
                    }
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
            if words {
                self.turn_said.push_str(&text);
            } else {
                self.turn_thought.push_str(&text);
            }
            out.push(if words { Out::Say(text) } else { Out::Think(text) });
        }
    }

    /// Passes on whatever is left when a thought or the model's words end.
    fn flush(&mut self, out: &mut Vec<Out>, words: bool) {
        if !self.partial.is_empty() {
            let text = String::from_utf8_lossy(&self.partial).into_owned();
            self.partial.clear();
            if words {
                self.turn_said.push_str(&text);
            } else {
                self.turn_thought.push_str(&text);
            }
            out.push(if words { Out::Say(text) } else { Out::Think(text) });
        }
    }

    /// Detects whether appending `next` continues a repeating single-action (`period = 1`) or multi-step
    /// (`period = 2..=5`) action cycle beyond `max_repeats` (normalizing auto-incremented canvas IDs and
    /// near-identical jittered clicks).
    fn detect_repeat_loop(&self, next: &Action) -> Option<(Vec<Action>, usize, String)> {
        let n = self.recent_actions.len();
        // Period 1: identical (or normalized-equivalent) consecutive action (`Scroll`/`Key` get 3x, `HoldKey` 4x, `SetKeys` 10x).
        let single_limit = match next {
            Action::SetKeys(..) => self.set.max_repeats.saturating_mul(10),
            Action::HoldKey(..) => self.set.max_repeats.saturating_mul(4),
            Action::Scroll(..) | Action::Key(..) => self.set.max_repeats.saturating_mul(3),
            Action::Wait(..) => self.set.max_repeats.max(3),
            _ => self.set.max_repeats,
        };
        if n >= single_limit && (0..single_limit).all(|i| same_action_for_repeat(&self.recent_actions[n - 1 - i], next)) {
            return Some((vec![next.clone()], single_limit, next.short()));
        }
        // Periods 2..=5: catches alternating loops such as `click -> escape -> click -> escape`,
        // `canvas_draw text -> canvas_draw remove #draw-N`, or Spotlight retries.
        // Pure keyboard cycles (e.g. game movement `d -> w+d -> d` or 2048 arrow cycles) get 3x headroom.
        let is_key = |a: &Action| matches!(a, Action::Key(..) | Action::HoldKey(..) | Action::SetKeys(..));
        for p in 2..=5usize {
            let base_limit = self.set.max_repeats;
            let key_limit = base_limit.saturating_mul(3);
            let limit = if is_key(next) { key_limit } else { base_limit };
            // Check at `base_limit` first for mixed/pointer cycles; only require `key_limit` if the whole cycle is keys.
            let check_limit = |cycle_limit: usize| -> Option<(Vec<Action>, usize, String)> {
                let need = p * cycle_limit;
                if n < need {
                    return None;
                }
                let base = n - need;
                if !same_action_for_repeat(&self.recent_actions[base], next) {
                    return None;
                }
                let all_match = (p..need).all(|k| same_action_for_repeat(&self.recent_actions[base + k], &self.recent_actions[base + k - p]));
                if !all_match {
                    return None;
                }
                let cycle: Vec<Action> = (0..p).map(|k| self.recent_actions[base + k].clone()).collect();
                if cycle.iter().all(|a| same_action_for_repeat(a, &cycle[0])) {
                    return None;
                }
                if cycle_limit == base_limit && cycle.iter().all(is_key) {
                    return None;
                }
                let desc = cycle.iter().map(Action::short).collect::<Vec<_>>().join(" -> ");
                Some((cycle, cycle_limit, desc))
            };
            if let Some(hit) = check_limit(base_limit) {
                return Some(hit);
            }
            if limit > base_limit
                && let Some(hit) = check_limit(limit)
            {
                return Some(hit);
            }
        }
        // Sliding-window pointer repeat guard (checked AFTER periodic 2..=5 cycles so true multi-step oscillations
        // keep their full cycle blocked): catches bouncing back to the same failed click/drag even with an interleaved
        // click or wait in between (e.g. `click A -> click B -> click A -> click A`).
        if matches!(next, Action::Click(..) | Action::Double(..) | Action::Right(..) | Action::Drag(..)) {
            let window = n.min(6);
            let hits = (0..window).filter(|&i| same_action_for_repeat(&self.recent_actions[n - 1 - i], next)).count();
            if hits >= single_limit {
                return Some((vec![next.clone()], hits, next.short()));
            }
        }
        None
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

/// Formats the `<|im_start|>tool` reply for a completed `Action::Zoom`, reminding the model that coordinates
/// passed with `region = {id}` are crop-local `0..1000` (not full-screen Region 0 coordinates), and explicitly
/// signaling on the 2nd consecutive zoom that the zoom limit has been reached.
fn zoom_result_text(id: usize, rect: Rect, consecutive_zooms: usize) -> String {
    let [x0, y0, x1, y1] = rect.box_1000;
    if consecutive_zooms >= 2 {
        format!(
            "Zoomed into region {id} [{x0}, {y0}, {x1}, {y1}]. Coordinates with region = {id} are LOCAL 0..1000 inside this zoomed crop (never pass full-screen region 0 coordinates with region = {id}). Zoom limit reached — now act directly on region {id} or reply to the user; do not call zoom again."
        )
    } else {
        format!(
            "Zoomed into region {id} [{x0}, {y0}, {x1}, {y1}]. Coordinates with region = {id} are LOCAL 0..1000 inside this zoomed crop (top-left [0, 0] to bottom-right [1000, 1000]); use region = 0 for full-screen coordinates."
        )
    }
}

/// Pads narrow zoom boxes symmetrically to at least `160` normalized units on each axis (clamped to `0..=1000`).
fn pad_zoom_box_1000([x0, y0, x1, y1]: [u16; 4]) -> [u16; 4] {
    const MIN_SPAN: i32 = 160;
    let pad = |a: u16, b: u16| -> (u16, u16) {
        if (b as i32 - a as i32) >= MIN_SPAN {
            return (a, b);
        }
        let center = (a as i32 + b as i32) / 2;
        let mut lo = center - MIN_SPAN / 2;
        let mut hi = lo + MIN_SPAN;
        if lo < 0 {
            hi -= lo;
            lo = 0;
        }
        if hi > 1000 {
            lo -= hi - 1000;
            hi = 1000;
        }
        (lo.clamp(0, 999) as u16, hi.clamp(1, 1000) as u16)
    };
    let (nx0, nx1) = pad(x0, x1);
    let (ny0, ny1) = pad(y0, y1);
    [nx0, ny0, nx1, ny1]
}

/// Strips trailing ASCII digits from auto-generated element IDs (e.g. `"draw-16"` -> `"draw-"`) so
/// repeating `canvas_draw` / `remove #draw-N` loops cannot bypass repeat-loop detection.
fn normalize_auto_id(id: Option<&str>) -> Option<&str> {
    id.map(|s| s.trim_end_matches(|c: char| c.is_ascii_digit()))
}

/// Equivalence for repeat-loop detection: treats near-identical jittered clicks (within ±8 normalized units,
/// ~0.8% of screen) and incrementing-ID canvas draw/remove cycles as the same repeated action.
fn same_action_for_repeat(a: &Action, b: &Action) -> bool {
    const CLICK_JITTER: u16 = 8;
    let close = |p1: Point, p2: Point| p1.0.abs_diff(p2.0) <= CLICK_JITTER && p1.1.abs_diff(p2.1) <= CLICK_JITTER;
    match (a, b) {
        (Action::Click(p1), Action::Click(p2))
        | (Action::Double(p1), Action::Double(p2))
        | (Action::Right(p1), Action::Right(p2)) => close(*p1, *p2),
        (Action::CanvasDraw(d1), Action::CanvasDraw(d2)) => {
            d1.shape == d2.shape
                && normalize_auto_id(d1.id.as_deref()) == normalize_auto_id(d2.id.as_deref())
                && d1.text == d2.text
        }
        (Action::Canvas(c1), Action::Canvas(c2)) => {
            c1.action == c2.action
                && normalize_auto_id(c1.id.as_deref()) == normalize_auto_id(c2.id.as_deref())
        }
        (Action::Wait(_), Action::Wait(_)) => true,
        (Action::Zoom(b1), Action::Zoom(b2)) => {
            const ZOOM_JITTER: u16 = 25;
            (0..4).all(|i| b1[i].abs_diff(b2[i]) <= ZOOM_JITTER)
        }
        _ => a == b,
    }
}

/// Returns true when the in-progress `<tool_call>` payload is a `canvas` or `canvas_draw` invocation.
fn is_canvas_call(buf: &[u8]) -> bool {
    let trimmed = buf.iter().position(|&b| !b.is_ascii_whitespace()).map_or(&[][..], |i| &buf[i..]);
    trimmed.starts_with(b"<function=canvas")
}

/// Normalizes spoken text for passive duplicate-speech detection (lowercased, single-spaced, trimmed).
fn normalize_spoken_for_dup(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").to_ascii_lowercase()
}

/// True while buffered leading speech on a passive frame is still a prefix of the immediately preceding spoken turn.
fn is_dup_prefix(buf: &str, prev_norm: &str) -> bool {
    let cur = normalize_spoken_for_dup(buf);
    cur.is_empty() || prev_norm.starts_with(&cur)
}

/// True when a completed passive-frame spoken turn repeats the immediately preceding spoken turn.
fn is_dup_final(buf: &str, prev_norm: &str) -> bool {
    let cur = normalize_spoken_for_dup(buf);
    !cur.is_empty() && (cur == prev_norm || (cur.len() >= 12 && prev_norm.starts_with(&cur)))
}

/// Collapses newlines and truncates to at most `max_chars` Unicode scalar values for compact history summaries.
fn clip(s: &str, max_chars: usize) -> String {
    let single: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out: String = single.chars().take(max_chars).collect();
    if single.chars().count() > max_chars {
        out.push_str("...");
    }
    out
}

/// Neutralizes literal Qwen4 control tag substrings before re-injecting text into Upper Sash episodes so user or
/// tool strings can never corrupt chat turn framing.
fn sanitize_chat_tags(s: &str) -> String {
    s.replace("<|im_start|>", "[im_start]")
        .replace("<|im_end|>", "[im_end]")
        .replace("<think>", "[think]")
        .replace("</think>", "[/think]")
        .replace("<tool_call>", "[tool_call]")
        .replace("</tool_call>", "[/tool_call]")
}

/// Run-length collapses consecutive identical actions (e.g. `scroll 0 -3 (×4)`) and joins them into a compact
/// single-line summary for Upper Sash episodes.
fn collapse_actions(actions: &[String]) -> Option<String> {
    if actions.is_empty() {
        return None;
    }
    let mut parts: Vec<String> = vec![];
    let mut i = 0;
    while i < actions.len() {
        let mut j = i + 1;
        while j < actions.len() && actions[j] == actions[i] {
            j += 1;
        }
        let n = j - i;
        if n > 1 {
            parts.push(format!("{} (x{n})", sanitize_chat_tags(&actions[i])));
        } else {
            parts.push(sanitize_chat_tags(&actions[i]));
        }
        i = j;
    }
    Some(clip(&parts.join("; "), 400))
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
