//! Stand-ins for the model: a scripted one with made-up speeds, to test timing before there is a real GPU, and the
//! adapter that puts the real session behind the same interface.

use crate::session::{Encoded, Pick, Piece, Session, SnapshotId};
use crate::stream::{Mind, Part};
use crate::tokenizer::Tokenizer;
use crate::vision::{Image, Vision};
use anyhow::Result;
use std::sync::Arc;

/// Assumed speeds, in tokens per second.
#[derive(Debug, Clone, Copy)]
pub struct Speeds {
    pub encode: f64,
    pub read: f64,
    pub write: f64,
}

impl Speeds {
    /// The targets for Phase 2.
    pub const TARGET: Speeds = Speeds { encode: 14_250.0, read: 10_000.0, write: 125.0 };

    pub fn times(self, f: f64) -> Speeds {
        Speeds { encode: self.encode * f, read: self.read * f, write: self.write * f }
    }
}

/// Given the conversation so far, up to where the model starts writing, returns what it writes.
pub type Script = Box<dyn FnMut(&str) -> String + Send>;

pub struct Scripted {
    tok: Arc<Tokenizer>,
    script: Script,
    speeds: Speeds,
    /// Lets time pass: moves a simulated clock, or really waits.
    pass: Box<dyn FnMut(f64) + Send>,
    pub log: Vec<u32>,
    /// Cumulative token count (including picture tokens) at each prefix length of `log`.
    cum_tokens: Vec<usize>,
    /// Saved `log.len()` after system prompt for `restart()`.
    base: Option<usize>,
    /// Saved `log.len()` after committed Upper Sash episodes for `restart_episode()`.
    episode: Option<usize>,
    /// Where the model's current turn starts writing.
    turn: usize,
    reply: Option<Vec<u32>>,
    end: u32,
}

impl Scripted {
    pub fn new(tok: Arc<Tokenizer>, script: Script, speeds: Speeds, pass: Box<dyn FnMut(f64) + Send>) -> Result<Self> {
        Ok(Self { end: tok.control("<|im_end|>")?, tok, script, speeds, pass, log: vec![], cum_tokens: vec![0], base: None, episode: None, turn: 0, reply: None })
    }

    pub fn transcript(&self) -> String {
        self.tok.decode(&self.log)
    }

    /// Appends one forced token to `log`, keeping token-count accounting in sync.
    pub fn push_given(&mut self, token: u32) {
        self.push_entry(token, 1);
    }

    fn push_entry(&mut self, token: u32, cost: usize) {
        let next = self.cum_tokens.last().copied().unwrap_or(0) + cost;
        self.log.push(token);
        self.cum_tokens.push(next);
    }
}

impl Mind for Scripted {
    type Mark = (usize, usize);
    type Picture = usize;

    /// One token for each square, and time for those squares only: the encoder is taken to work on what is sent and
    /// nothing around it.
    fn encode(&mut self, _: &Image, squares: &[usize]) -> Result<usize> {
        let n = squares.len();
        (self.pass)(n as f64 / self.speeds.encode);
        Ok(n)
    }

    fn encode_full(&mut self, image: &Image) -> Result<usize> {
        let n = (image.width / crate::patches::UNIT) * (image.height / crate::patches::UNIT);
        (self.pass)(n as f64 / self.speeds.encode);
        Ok(n)
    }

    fn read(&mut self, parts: &[Part<usize>]) -> Result<()> {
        let mut n = 0;
        for p in parts {
            match p {
                Part::Text(t) => {
                    n += t.len();
                    for &id in t {
                        self.push_entry(id, 1);
                    }
                }
                Part::Picture(size) => {
                    n += **size;
                    // One marker is enough to show in the transcript that a picture was here.
                    let pad = self.tok.control("<|image_pad|>")?;
                    self.push_entry(pad, **size);
                }
            }
        }
        (self.pass)(n as f64 / self.speeds.read);
        (self.turn, self.reply) = (self.log.len(), None);
        Ok(())
    }

    fn write(&mut self) -> Result<u32> {
        (self.pass)(1.0 / self.speeds.write);
        if self.reply.is_none() {
            let before = self.tok.decode(&self.log[..self.turn]);
            self.reply = Some(self.tok.scaffold(&(self.script)(&before)));
        }
        let at = self.log.len() - self.turn;
        let t = self.reply.as_ref().and_then(|r| r.get(at)).copied().unwrap_or(self.end);
        self.push_entry(t, 1);
        Ok(t)
    }

    /// The stand-in is certain of what it writes next.
    fn chance(&mut self, token: u32) -> Result<f32> {
        if self.reply.is_none() {
            let before = self.tok.decode(&self.log[..self.turn]);
            self.reply = Some(self.tok.scaffold(&(self.script)(&before)));
        }
        let at = self.log.len() - self.turn;
        let next = self.reply.as_ref().and_then(|r| r.get(at)).copied().unwrap_or(self.end);
        Ok((next == token) as u8 as f32)
    }

    fn mark(&mut self) -> (usize, usize) {
        (self.log.len(), self.turn)
    }

    fn back(&mut self, (len, turn): (usize, usize)) -> Result<()> {
        self.log.truncate(len);
        self.cum_tokens.truncate(len + 1);
        (self.turn, self.reply) = (turn, None);
        Ok(())
    }

    fn context_tokens(&self) -> usize {
        self.cum_tokens.last().copied().unwrap_or(0)
    }

    fn episode_tokens(&self) -> usize {
        self.episode.or(self.base).and_then(|ep| self.cum_tokens.get(ep).copied()).unwrap_or(0)
    }

    fn set_base(&mut self) -> Result<()> {
        self.base = Some(self.log.len());
        self.episode = self.base;
        Ok(())
    }

    fn restart(&mut self) -> Result<()> {
        let base = self.base.ok_or_else(|| anyhow::anyhow!("no starting point was set"))?;
        self.log.truncate(base);
        self.cum_tokens.truncate(base + 1);
        self.episode = Some(base);
        (self.turn, self.reply) = (base, None);
        Ok(())
    }

    fn set_episode(&mut self) -> Result<()> {
        self.episode = Some(self.log.len());
        Ok(())
    }

    fn restart_episode(&mut self) -> Result<()> {
        let ep = self.episode.or(self.base).ok_or_else(|| anyhow::anyhow!("no starting point was set"))?;
        self.log.truncate(ep);
        self.cum_tokens.truncate(ep + 1);
        (self.turn, self.reply) = (ep, None);
        Ok(())
    }
}

/// The real model.
pub struct Real {
    pub session: Session,
    pub vision: Arc<Vision>,
    pub pick: Pick,
}

impl Mind for Real {
    type Mark = SnapshotId;
    type Picture = Encoded;

    /// The encoder is given the squares that are sent and nothing around them, each at its place on the screen.
    /// Whether that reads as well as the whole screen does is not known until the real model is tried.
    fn encode(&mut self, image: &Image, squares: &[usize]) -> Result<Encoded> {
        self.session.encode_image(image, Some(squares))
    }

    fn encode_full(&mut self, image: &Image) -> Result<Encoded> {
        self.session.encode_image(image, None)
    }

    fn sync_picture(&self, picture: &Encoded) -> Result<()> {
        picture.tokens.device().synchronize()?;
        Ok(())
    }

    fn read(&mut self, parts: &[Part<Encoded>]) -> Result<()> {
        let pieces: Vec<Piece> = parts
            .iter()
            .map(|p| match p {
                Part::Text(t) => Piece::Text(t),
                Part::Picture(e) => Piece::Image(e),
            })
            .collect();
        self.session.add(&pieces)
    }

    fn write(&mut self) -> Result<u32> {
        self.session.write(self.pick)
    }

    fn chance(&mut self, token: u32) -> Result<f32> {
        self.session.chance(token)
    }

    fn mark(&mut self) -> SnapshotId {
        self.session.snapshot()
    }

    fn unmark(&mut self, mark: SnapshotId) {
        self.session.release_snapshot(mark);
    }

    fn supports_deferred_unread(&self) -> bool {
        true
    }

    fn discard_unread(&mut self) {
        self.session.discard_unread();
    }

    fn mark_before_unread(&mut self) -> SnapshotId {
        self.session.snapshot_before_unread()
    }

    fn back(&mut self, to: SnapshotId) -> Result<()> {
        self.session.rollback(to)
    }

    fn context_tokens(&self) -> usize {
        self.session.tokens()
    }

    fn episode_tokens(&self) -> usize {
        self.session.episode_tokens()
    }

    fn set_base(&mut self) -> Result<()> {
        self.session.set_base()
    }

    fn restart(&mut self) -> Result<()> {
        self.session.restart()
    }

    fn set_episode(&mut self) -> Result<()> {
        self.session.set_episode()
    }

    fn restart_episode(&mut self) -> Result<()> {
        self.session.restart_episode()
    }
}
