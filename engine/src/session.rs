//! One open conversation with the model. New input is added to the end; nothing is ever sent or read twice.

use crate::model::{Model, Positions, State, Trace, text_positions};
use crate::vision::{Patches, Vision, some_positions};
use anyhow::{Context, Result, ensure};
use candle_core::{D, DType, Device, Tensor};
use std::collections::VecDeque;
use std::sync::Arc;

/// How the next token is picked.
#[derive(Debug, Clone, Copy)]
pub enum Pick {
    /// Always the most likely one.
    Best,
    /// At random, weighted by likelihood.
    Random { temperature: f32, top_p: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotId(u64);

/// Everything that changes as the conversation goes on. A missing field here would corrupt the model's output after a
/// rollback without any error, so all of it lives in one place and is saved together.
#[derive(Clone)]
struct Live {
    state: State,
    /// Where the next token sits. Not the token count: an image takes up fewer positions than tokens.
    position: u32,
    /// The final hidden values of the last token read, from which the next one is predicted.
    last: Option<Tensor>,
    /// A written token the model has not read back yet. It is read together with whatever comes next, which saves a
    /// whole pass at the end of every action.
    unread: Option<u32>,
    random: u64,
}

/// An image after the vision encoder. `rows` and `cols` are the size of the whole image in tokens.
#[derive(Clone)]
pub struct Encoded {
    pub tokens: Tensor,
    pub rows: usize,
    pub cols: usize,
    /// If only some of the image was encoded: which of its tokens, counted row by row.
    pub only: Option<Vec<usize>>,
}

/// A batch of pieces laid out for `Model::read`: embeddings, token ids, 3D positions, and the next position.
pub struct Laid {
    pub x: Tensor,
    pub ids: Vec<u32>,
    pub pos: Positions,
    pub next: u32,
}

/// Incremental state for chunked prefill (`PREFILL_CHUNK_TOKENS = 256`), yielding between chunks
/// so interactive P1-Decode turns never stall behind a long frame or prompt prefill.
pub struct PendingPrefill {
    laid: Laid,
    offset: usize,
    last_hidden: Option<Tensor>,
}

impl PendingPrefill {
    pub fn total_tokens(&self) -> usize {
        self.laid.ids.len()
    }

    pub fn remaining_tokens(&self) -> usize {
        self.laid.ids.len().saturating_sub(self.offset)
    }

    pub fn is_done(&self) -> bool {
        self.offset >= self.laid.ids.len()
    }
}

pub const DEFAULT_PREFILL_CHUNK_TOKENS: usize = 256;

/// A piece of input.
pub enum Piece<'a> {
    Text(&'a [u32]),
    Image(&'a Encoded),
}

#[cfg(feature = "cuda")]
#[derive(Clone)]
struct CudaLiveMeta {
    kv_len: usize,
    mtp_kv_len: usize,
    state_last: [u32; 2],
    tokens: usize,
    position: u32,
    has_last: bool,
    unread: Option<u32>,
    random: u64,
}

#[cfg(feature = "cuda")]
struct MtpWindow {
    base_kv_len: usize,
    queued_outputs: Vec<u32>,
    consumed: usize,
}

#[cfg(feature = "cuda")]
struct CudaSnap {
    id: SnapshotId,
    slot: usize,
    meta: CudaLiveMeta,
    deferred_step: Option<usize>,
}

#[cfg(feature = "cuda")]
struct CudaSession {
    pool: Option<crate::cuda::state::CudaSnapshotPool>,
    snaps: VecDeque<CudaSnap>,
    base: Option<CudaLiveMeta>,
    episode: Option<CudaLiveMeta>,
    has_last: bool,
    mtp_window: Option<MtpWindow>,
    mtp_force_accept: Option<usize>,
    mtp_cycles: usize,
    mtp_drafted: usize,
    mtp_accepted: usize,
}

#[cfg(feature = "cuda")]
impl CudaSession {
    fn new(pool: Option<crate::cuda::state::CudaSnapshotPool>) -> Self {
        Self {
            pool,
            snaps: VecDeque::new(),
            base: None,
            episode: None,
            has_last: false,
            mtp_window: None,
            mtp_force_accept: None,
            mtp_cycles: 0,
            mtp_drafted: 0,
            mtp_accepted: 0,
        }
    }
}

pub struct Session {
    model: Arc<Model>,
    vision: Option<Arc<Vision>>,
    image_token: u32,
    live: Live,
    snapshots: VecDeque<(SnapshotId, Live)>,
    /// The state after the system prompt, kept for the whole session so a new task can start from it.
    base: Option<Live>,
    /// The moving episodic ("Upper Sash") checkpoint; initialized to `base` and advanced after each episode.
    episode: Option<Live>,
    #[cfg(feature = "cuda")]
    cuda: CudaSession,
    next_id: u64,
    keep: usize,
}

impl Session {
    pub fn new(model: Arc<Model>, vision: Option<Arc<Vision>>, image_token: u32, seed: u64) -> Result<Self> {
        let state = model.start()?;
        Self::from_state(model, vision, image_token, seed, state, 8)
    }

    /// Creates a `Session` with a custom KV slab capacity (e.g., `8_192` for short-context `real rollout` batches,
    /// avoiding repeated 3.2 GB allocations while keeping full `CudaDecodePlan` graph reuse).
    pub fn new_with_cap(model: Arc<Model>, vision: Option<Arc<Vision>>, image_token: u32, seed: u64, cap: usize) -> Result<Self> {
        let state = model.start_with_cap(cap)?;
        Self::from_state(model, vision, image_token, seed, state, 8)
    }

    /// Creates a `Session` with custom KV slab capacity AND snapshot pool depth (e.g., `--slot-kv-cap 32768 --snapshot-keep 4`
    /// for multi-user H200 slot pools at 1.252 GiB/slot).
    pub fn new_with_cap_and_keep(
        model: Arc<Model>,
        vision: Option<Arc<Vision>>,
        image_token: u32,
        seed: u64,
        cap: usize,
        keep: usize,
    ) -> Result<Self> {
        let keep = keep.max(1);
        let state = model.start_with_cap(cap)?;
        Self::from_state(model, vision, image_token, seed, state, keep)
    }

    fn from_state(model: Arc<Model>, vision: Option<Arc<Vision>>, image_token: u32, seed: u64, state: State, keep: usize) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let cuda_pool = state
            .cuda
            .as_ref()
            .map(|cs| crate::cuda::state::CudaSnapshotPool::new(cs, keep))
            .transpose()?;
        let live = Live { state, position: 0, last: None, unread: None, random: seed };
        Ok(Self {
            model,
            vision,
            image_token,
            live,
            snapshots: VecDeque::new(),
            base: None,
            episode: None,
            #[cfg(feature = "cuda")]
            cuda: CudaSession::new(cuda_pool),
            next_id: 0,
            keep,
        })
    }

    /// Cryptographic-grade tenant reset: zeroizes all GPU state/KV/snapshot buffers in-place (~0.33 ms on H200)
    /// without freeing or reallocating device addresses, or reinitializes CPU/Metal state cleanly.
    pub fn zeroize_and_reset(&mut self, seed: u64) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(cs) = self.live.state.cuda.as_mut() {
            cs.zeroize_async()?;
            if let Some(pool) = self.cuda.pool.as_mut() {
                pool.zeroize_async()?;
            }
            self.cuda.snaps.clear();
            self.cuda.base = None;
            self.cuda.episode = None;
            self.cuda.has_last = false;
            self.cuda.mtp_window = None;
            self.live.state.last = [self.model.config.eos_token_id; 2];
            self.live.state.tokens = 0;
            self.live.position = 0;
            self.live.last = None;
            self.live.unread = None;
            self.live.random = seed;
            self.snapshots.clear();
            self.base = None;
            self.episode = None;
            self.next_id = 0;
            return Ok(());
        }
        let state = self.model.start()?;
        self.live = Live { state, position: 0, last: None, unread: None, random: seed };
        self.snapshots.clear();
        self.base = None;
        self.episode = None;
        self.next_id = 0;
        Ok(())
    }

    pub fn has_unread(&self) -> bool {
        self.live.unread.is_some()
    }

    /// Discards the most recently predicted unread token in O(1) (0 GPU bytes), leaving the
    /// session state positioned immediately after the preceding committed token.
    pub fn discard_unread(&mut self) {
        self.live.unread = None;
    }

    /// Takes a snapshot of the exact state immediately preceding the currently buffered unread
    /// token (so rolling back to this snapshot removes the unread token as well).
    pub fn snapshot_before_unread(&mut self) -> SnapshotId {
        let saved = self.live.unread.take();
        let id = self.snapshot();
        self.live.unread = saved;
        id
    }

    /// Clones a prefilled read-only template session's prefix (e.g., shared system prompt) into
    /// `self` while preserving `self`'s pre-allocated GPU slab addresses (~0.08 ms D2D on H200).
    pub fn copy_prefix_from(&mut self, template: &Session, seed: u64) -> Result<()> {
        ensure!(template.live.unread.is_none(), "template session must not have unread token");
        #[cfg(feature = "cuda")]
        if let (Some(dst_cs), Some(src_cs)) = (self.live.state.cuda.as_mut(), template.live.state.cuda.as_ref()) {
            ensure!(template.cuda.mtp_window.is_none(), "template session must not have active mtp_window");
            dst_cs.copy_prefix_from(src_cs)?;
            if let Some(pool) = self.cuda.pool.as_mut() {
                for s in self.cuda.snaps.drain(..) {
                    pool.release_slot(s.slot);
                }
            } else {
                self.cuda.snaps.clear();
            }
            self.cuda.base = None;
            self.cuda.episode = None;
            self.cuda.has_last = template.cuda.has_last;
            self.cuda.mtp_window = None;
            self.live.state.last = template.live.state.last;
            self.live.state.tokens = template.live.state.tokens;
            self.live.position = template.live.position;
            self.live.last = None;
            self.live.unread = None;
            self.live.random = seed;
            self.snapshots.clear();
            self.base = None;
            self.episode = None;
            self.next_id = 0;
            return Ok(());
        }
        let state = template.live.state.deep_clone_non_cuda()?;
        let last = template.live.last.as_ref().map(|t| t.copy()).transpose()?;
        self.live = Live {
            state,
            position: template.live.position,
            last,
            unread: None,
            random: seed,
        };
        self.snapshots.clear();
        self.base = None;
        self.episode = None;
        self.next_id = 0;
        Ok(())
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_layout(&self) -> Option<Arc<crate::cuda::state::CudaStateLayout>> {
        self.live.state.cuda.as_ref().map(|c| c.layout.clone())
    }

    /// Returns `(spec_cycles, drafted_tokens, accepted_tokens)` for MTP telemetry.
    pub fn mtp_stats(&self) -> (usize, usize, usize) {
        #[cfg(feature = "cuda")]
        {
            (self.cuda.mtp_cycles, self.cuda.mtp_drafted, self.cuda.mtp_accepted)
        }
        #[cfg(not(feature = "cuda"))]
        {
            (0, 0, 0)
        }
    }

    /// Test hook: clamps MTP accepted drafts per cycle to `Some(cap)` so `accepted = 0..=K` can be tested deterministically.
    pub fn set_mtp_force_accept(&mut self, cap: Option<usize>) {
        #[cfg(feature = "cuda")]
        {
            self.cuda.mtp_force_accept = cap;
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = cap;
        }
    }

    #[cfg(feature = "cuda")]
    fn logical_kv_lens(&self) -> (usize, usize) {
        if let Some(win) = &self.cuda.mtp_window {
            let n = win.base_kv_len + win.consumed;
            (n, n)
        } else {
            self.live.state.cuda.as_ref().map_or((0, 0), |c| (c.kv_len, c.mtp_kv_len))
        }
    }

    #[cfg(feature = "cuda")]
    fn capture_cuda_meta(&self) -> CudaLiveMeta {
        let (kv_len, mtp_kv_len) = self.logical_kv_lens();
        CudaLiveMeta {
            kv_len,
            mtp_kv_len,
            state_last: self.live.state.last,
            tokens: self.live.state.tokens,
            position: self.live.position,
            has_last: self.cuda.has_last,
            unread: self.live.unread,
            random: self.live.random,
        }
    }

    #[cfg(feature = "cuda")]
    fn apply_cuda_meta(&mut self, meta: &CudaLiveMeta) {
        if let Some(cs) = self.live.state.cuda.as_mut() {
            cs.kv_len = meta.kv_len;
            cs.mtp_kv_len = meta.mtp_kv_len;
            if cs.kv_len >= cs.mtp_kv_len && cs.kv_len - cs.mtp_kv_len <= cs.mtp_catchup_meta.len() {
                cs.mtp_catchup_meta.truncate(cs.kv_len - cs.mtp_kv_len);
            } else {
                cs.mtp_catchup_meta.clear();
            }
        }
        self.live.state.last = meta.state_last;
        self.live.state.tokens = meta.tokens;
        self.live.position = meta.position;
        self.cuda.has_last = meta.has_last;
        self.live.last = None;
        self.live.unread = meta.unread;
        self.live.random = meta.random;
    }

    #[cfg(feature = "cuda")]
    fn materialize_deferred_snaps(&mut self, base_kv_len: usize, limit: usize, max_step: Option<usize>) -> Result<()> {
        let Some(pool) = self.cuda.pool.as_mut() else {
            return Ok(());
        };
        let mut pending: Vec<(usize, usize)> = Vec::new();
        for entry in self.cuda.snaps.iter_mut().take(limit) {
            if let Some(step) = entry.deferred_step.take() {
                if let Some(cap) = max_step {
                    ensure!(step <= cap, "deferred snapshot step {step} > consumed {cap}");
                }
                pending.push((entry.slot, step));
            }
        }
        if !pending.is_empty() {
            pending.sort_by_key(|&(_, step)| step);
            self.model.materialize_mtp_snapshots(&mut self.live.state, pool, base_kv_len, &pending)?;
        }
        Ok(())
    }

    /// Materializes any deferred snapshots belonging to the active MTP window and, if unconsumed speculative
    /// tokens remain, rewinds `active_buf` to the exact logical `base_kv_len + consumed` boundary.
    #[cfg(feature = "cuda")]
    fn flush_mtp_to_logical(&mut self) -> Result<()> {
        let Some(win) = self.cuda.mtp_window.take() else {
            return Ok(());
        };
        let n = self.cuda.snaps.len();
        self.materialize_deferred_snaps(win.base_kv_len, n, Some(win.consumed))?;
        if win.consumed < win.queued_outputs.len() {
            self.model.rewind_mtp_prefix(&mut self.live.state, win.base_kv_len, win.consumed)?;
        }
        Ok(())
    }

    fn store_last_hidden(&mut self, last_h: &Tensor) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(cs) = self.live.state.cuda.as_mut() {
            cs.set_last_hidden(last_h)?;
            self.cuda.has_last = true;
            self.live.last = None;
            return Ok(());
        }
        self.live.last = Some(last_h.copy()?);
        Ok(())
    }

    fn live_last_tensor(&self) -> Result<Option<Tensor>> {
        #[cfg(feature = "cuda")]
        if let Some(cs) = self.live.state.cuda.as_ref() {
            return if self.cuda.has_last { Ok(Some(cs.get_last_hidden()?)) } else { Ok(None) };
        }
        Ok(self.live.last.clone())
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_pool_free_slots(&self) -> Option<usize> {
        self.cuda.pool.as_ref().map(|p| p.free_count())
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_active_buf_addr(&self) -> Option<u64> {
        self.live.state.cuda.as_ref().map(|c| c.active_buf_device_addr())
    }

    pub fn encode(&self, p: &Patches) -> Result<Encoded> {
        let vision = self.vision.as_ref().context("this session has no vision encoder")?;
        Ok(Encoded { tokens: vision.encode(p)?, rows: p.rows / 2, cols: p.cols / 2, only: p.only.clone() })
    }

    pub fn encode_image(&self, img: &crate::vision::Image, only: Option<&[usize]>) -> Result<Encoded> {
        let vision = self.vision.as_ref().context("this session has no vision encoder")?;
        let unit = vision.unit();
        Ok(Encoded {
            tokens: vision.encode_image(img, only)?,
            rows: img.height / unit,
            cols: img.width / unit,
            only: only.map(|s| s.to_vec()),
        })
    }

    /// What `add` would read: the values, token ids and positions of these pieces after what is already held, and
    /// where the token after them would sit. Nothing, if there is nothing to read.
    pub fn laid(&self, pieces: &[Piece]) -> Result<Option<Laid>> {
        let (mut ids, mut pos, mut parts) = (vec![], Positions::default(), vec![]);
        let mut at = self.live.position;
        let unread = self.live.unread.map(|t| [t]);
        for piece in unread.iter().map(|t| Piece::Text(t)).chain(pieces.iter().map(|p| match p {
            Piece::Text(t) => Piece::Text(t),
            Piece::Image(e) => Piece::Image(e),
        })) {
            let add = match piece {
                Piece::Text([]) => continue,
                Piece::Text(t) => {
                    ids.extend(t);
                    parts.push(self.model.embed(t)?);
                    let p = text_positions(at, t.len());
                    at += t.len() as u32;
                    p
                }
                Piece::Image(e) => {
                    let all: Vec<usize>;
                    let tokens = match &e.only {
                        Some(only) => only,
                        None => {
                            all = (0..e.rows * e.cols).collect();
                            &all
                        }
                    };
                    let n = tokens.len();
                    ensure!(e.tokens.dim(0)? == n && tokens.iter().all(|t| *t < e.rows * e.cols), "image has the wrong number of tokens");
                    ids.extend(std::iter::repeat_n(self.image_token, n));
                    parts.push(e.tokens.clone());
                    let (p, after) = some_positions(at, e.rows, e.cols, tokens);
                    at = after;
                    p
                }
            };
            (0..3).for_each(|a| pos[a].extend(&add[a]));
        }
        if ids.is_empty() {
            return Ok(None);
        }
        Ok(Some(Laid { x: Tensor::cat(&parts, 0)?, ids, pos, next: at }))
    }

    /// Reads any mix of text and images in one pass.
    pub fn add(&mut self, pieces: &[Piece]) -> Result<()> {
        self.add_traced(pieces, None)
    }

    /// `add`, keeping in `trace` what every part of every layer made of these pieces.
    pub fn add_traced(&mut self, pieces: &[Piece], trace: Option<&mut Trace>) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            self.flush_mtp_to_logical()?;
            self.model.flush_mtp_catchup_ring(&mut self.live.state)?;
        }
        let Some(laid) = self.laid(pieces)? else { return Ok(()) };
        let h = self.model.read_for_session(&laid.x, &laid.ids, &laid.pos, &mut self.live.state, trace)?;
        self.store_last_hidden(&h.narrow(0, laid.ids.len() - 1, 1)?)?;
        self.live.position = laid.next;
        self.live.unread = None;
        Ok(())
    }

    /// Prepares a chunked prefill job (`step_chunked_add`) producing bit-identical state to `add()`.
    /// Flushes any active MTP speculative window and catch-up ring upfront.
    pub fn begin_chunked_add(&mut self, pieces: &[Piece]) -> Result<Option<PendingPrefill>> {
        #[cfg(feature = "cuda")]
        {
            self.flush_mtp_to_logical()?;
            self.model.flush_mtp_catchup_ring(&mut self.live.state)?;
        }
        let Some(laid) = self.laid(pieces)? else { return Ok(None) };
        Ok(Some(PendingPrefill { laid, offset: 0, last_hidden: None }))
    }

    /// Advances `pending` by at most `chunk_tokens` tokens (typically 256).
    /// Returns `Ok(true)` once all tokens have been processed and `last_hidden`/`position`/`unread` committed.
    pub fn step_chunked_add(&mut self, pending: &mut PendingPrefill, chunk_tokens: usize) -> Result<bool> {
        let total = pending.laid.ids.len();
        if pending.offset >= total {
            return Ok(true);
        }
        let take = chunk_tokens.max(1).min(total - pending.offset);
        let start = pending.offset;
        let end = start + take;
        let x_chunk = pending.laid.x.narrow(0, start, take)?;
        let ids_chunk = &pending.laid.ids[start..end];
        let pos_chunk: Positions = [
            pending.laid.pos[0][start..end].to_vec(),
            pending.laid.pos[1][start..end].to_vec(),
            pending.laid.pos[2][start..end].to_vec(),
        ];
        let h = self.model.read_for_session(&x_chunk, ids_chunk, &pos_chunk, &mut self.live.state, None)?;
        pending.offset = end;
        if pending.offset >= total {
            let last_h = h.narrow(0, take - 1, 1)?;
            self.store_last_hidden(&last_h)?;
            pending.last_hidden = None;
            self.live.position = pending.laid.next;
            self.live.unread = None;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn add_text(&mut self, ids: &[u32]) -> Result<()> {
        self.add(&[Piece::Text(ids)])
    }

    /// Scores for the next token.
    pub fn logits(&mut self) -> Result<Tensor> {
        self.add(&[])?;
        let last = self.live_last_tensor()?.context("nothing has been read yet")?;
        Ok(self.model.logits(&last)?.squeeze(0)?.to_dtype(DType::F32)?)
    }

    /// The model's chance, from 0 to 1, of this token coming next, before anything is picked.
    pub fn chance(&mut self, token: u32) -> Result<f32> {
        let scores = self.logits()?;
        let weights = scores.broadcast_sub(&scores.max(D::Minus1)?)?.exp()?;
        Ok(weights.narrow(0, token as usize, 1)?.sum_all()?.to_scalar::<f32>()? / weights.sum_all()?.to_scalar::<f32>()?)
    }

    /// Writes one token.
    pub fn write(&mut self, pick: Pick) -> Result<u32> {
        let token = match pick {
            Pick::Best => {
                #[cfg(feature = "cuda")]
                if self.live.unread.is_some()
                    && let Some(win) = self.cuda.mtp_window.as_mut()
                    && win.consumed < win.queued_outputs.len()
                {
                    let read_tok = self.live.unread.expect("active mtp window requires unread token");
                    let next = win.queued_outputs[win.consumed];
                    win.consumed += 1;
                    self.live.state.last = [self.live.state.last[1], read_tok];
                    self.live.state.tokens += 1;
                    self.live.position += 1;
                    self.cuda.has_last = true;
                    self.live.last = None;
                    self.live.unread = Some(next);
                    return Ok(next);
                }
                #[cfg(feature = "cuda")]
                if self.cuda.pool.is_some()
                    && self.model.can_use_cuda_mtp()
                    && let Some(tok) = self.live.unread
                {
                    self.flush_mtp_to_logical()?;
                    self.model.flush_mtp_catchup_ring(&mut self.live.state)?;
                    let can_spec = self.live.state.cuda.as_ref().is_some_and(|cs| {
                        cs.kv_len == cs.mtp_kv_len && cs.kv_len.saturating_add(self.model.mtp_k() + 1) <= cs.layout.cap
                    });
                    if can_spec {
                        let res = self.model.spec_decode_step(tok, self.live.position, &mut self.live.state, self.cuda.mtp_force_accept)?;
                        self.cuda.mtp_cycles += 1;
                        self.cuda.mtp_drafted += res.draft_tokens.len();
                        self.cuda.mtp_accepted += res.accepted;
                        let first = res.tokens[0];
                        self.live.state.last = [self.live.state.last[1], tok];
                        self.live.state.tokens += 1;
                        self.live.position += 1;
                        self.cuda.has_last = true;
                        self.live.last = None;
                        self.live.unread = Some(first);
                        if res.tokens.len() > 1 {
                            self.cuda.mtp_window = Some(MtpWindow {
                                base_kv_len: res.base_kv_len,
                                queued_outputs: res.tokens,
                                consumed: 1,
                            });
                        }
                        return Ok(first);
                    }
                }
                #[cfg(feature = "cuda")]
                if self.cuda.pool.is_some()
                    && self.model.can_use_cuda_graph()
                    && let Some(tok) = self.live.unread
                {
                    self.flush_mtp_to_logical()?;
                    // Single-graph zero-allocation fast path: embed -> 40 layers -> last_mix -> lm_head -> argmax -> u32.
                    let next = self.model.decode_step_and_pick(tok, self.live.position, &mut self.live.state)?;
                    self.live.position += 1;
                    self.cuda.has_last = true;
                    self.live.last = None;
                    self.live.unread = Some(next);
                    return Ok(next);
                }
                self.add(&[])?;
                let last = self.live_last_tensor()?.context("nothing has been read yet")?;
                let raw = self.model.logits(&last)?.squeeze(0)?;
                argmax_token(&raw)?
            }
            Pick::Random { temperature, top_p } => {
                let logits = self.logits()?;
                let scores: Vec<f32> = logits.to_device(&Device::Cpu)?.to_vec1()?;
                choose(&scores, temperature, top_p, random(&mut self.live.random))
            }
        };
        self.live.unread = Some(token);
        Ok(token)
    }

    /// Writes one token and also returns its exact untempered log-softmax probability `log p(token | prefix)`.
    /// Used by `real rollout` to record exact `old_logprobs` for clipped GRPO policy updates.
    /// Pre-filters negligible-mass logits before sorting for `top_p` to avoid sorting 248k elements on CPU.
    pub fn write_with_logprob(&mut self, pick: Pick) -> Result<(u32, f32)> {
        let logits = self.logits()?;
        let scores: Vec<f32> = logits.to_device(&Device::Cpu)?.to_vec1()?;
        let mut max_s = f32::NEG_INFINITY;
        let mut argmax = 0u32;
        for (i, &s) in scores.iter().enumerate() {
            if s > max_s {
                max_s = s;
                argmax = i as u32;
            }
        }
        let mut sum_exp_untemp = 0.0f64;
        for &s in &scores {
            sum_exp_untemp += ((s - max_s) as f64).exp();
        }
        let lse = max_s + sum_exp_untemp.ln() as f32;
        let token = match pick {
            Pick::Best => argmax,
            Pick::Random { temperature, top_p } => {
                let cutoff = max_s - 15.0 * temperature;
                let mut cands: Vec<(u32, f32)> = Vec::with_capacity(256);
                let mut total_temp = 0.0f64;
                for (i, &s) in scores.iter().enumerate() {
                    if s >= cutoff {
                        let w = ((s - max_s) / temperature).exp();
                        cands.push((i as u32, w));
                        total_temp += w as f64;
                    }
                }
                if cands.is_empty() || total_temp <= 0.0 {
                    argmax
                } else {
                    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    let keep_mass = (top_p as f64).clamp(0.0, 1.0) * total_temp;
                    let mut kept = 0.0f64;
                    let mut n = 0usize;
                    for &(_, w) in &cands {
                        kept += w as f64;
                        n += 1;
                        if kept >= keep_mass {
                            break;
                        }
                    }
                    let mut draw = random(&mut self.live.random) as f64 * kept;
                    let mut chosen = cands[0].0;
                    for &(i, w) in &cands[..n] {
                        draw -= w as f64;
                        if draw <= 0.0 {
                            chosen = i;
                            break;
                        }
                    }
                    chosen
                }
            }
        };
        let logprob = scores[token as usize] - lse;
        self.live.unread = Some(token);
        Ok((token, logprob))
    }

    /// Writes one token in parallel across `1..=8` independent `Session`s.
    ///
    /// On CUDA when `sessions.len() >= 2` and a `CudaBatchDecodePlan` is supplied, launches ONE
    /// multi-slot CUDA Graph step for all lanes whose `unread` token is ready, updating per-slot
    /// KV/GDN/Ngram/MTP-catchup state with zero cross-tenant interference and supporting mixed
    /// `Pick::Best` / `Pick::Random` per lane.
    /// Falls back cleanly to per-session `write()` when `sessions.len() == 1`, on CPU/Metal, or
    /// if any lane needs an unbatched first-token step.
    #[cfg(feature = "cuda")]
    pub fn write_batch_cuda(
        plan: &mut crate::cuda::batch::CudaBatchDecodePlan,
        sessions: &mut [&mut Session],
        picks: &[Pick],
    ) -> Result<Vec<u32>> {
        ensure!(sessions.len() == picks.len(), "sessions/picks length mismatch");
        ensure!(!sessions.is_empty() && sessions.len() <= plan.batch_b(), "batch size {} out of bounds", sessions.len());

        let mut tokens_out: Vec<Option<u32>> = vec![None; sessions.len()];
        let mut batch_count = 0usize;

        // Partition lanes so:
        // 1) Any lane with already-verified free CPU tokens in `MtpWindow` (scaling 1 -> 2+) drains
        //    its next token in 0 GPU us without discarding speculative work via `flush_mtp_to_logical()`.
        // 2) Any lane on token 0 after `open()` (`live.unread == None`, or non-CUDA) runs its cheap
        //    `0.32 ms` `lm_head(last_hidden)` step alone without kicking sibling lanes out of the
        //    `CudaBatchDecodePlan` graph or triggering cold `CudaMtpPlan` capture.
        // 3) Any batch-ready lane whose `mtp_catchup_ring` reached 64 entries flushes it (~0.15 ms)
        //    before `launch_batch` so returning to solo `B = 1` never loses MTP K=3.
        for (i, (s, &pick)) in sessions.iter_mut().zip(picks).enumerate() {
            if matches!(pick, Pick::Best)
                && s.live.unread.is_some()
                && let Some(win) = s.cuda.mtp_window.as_mut()
                && win.consumed < win.queued_outputs.len()
            {
                let read_tok = s.live.unread.expect("checked");
                let next = win.queued_outputs[win.consumed];
                win.consumed += 1;
                s.live.state.last = [s.live.state.last[1], read_tok];
                s.live.state.tokens += 1;
                s.live.position += 1;
                s.cuda.has_last = true;
                s.live.last = None;
                s.live.unread = Some(next);
                tokens_out[i] = Some(next);
                continue;
            }

            s.flush_mtp_to_logical()?;
            let batch_ready = s.live.unread.is_some() && s.live.state.cuda.is_some() && s.model.can_use_cuda_graph();
            if !batch_ready {
                tokens_out[i] = Some(s.write(pick)?);
                continue;
            }

            if s.live
                .state
                .cuda
                .as_ref()
                .is_some_and(|cs| cs.mtp_catchup_meta.len() >= crate::cuda::state::MTP_CATCHUP_RING_CAP)
            {
                s.model.flush_mtp_catchup_ring(&mut s.live.state)?;
            }
            batch_count += 1;
        }

        if batch_count > 0 {
            let need_cpu_ngram = !plan.has_ngram_gpu();
            let mut cpu_ng_bufs: Vec<Option<Vec<u8>>> = Vec::with_capacity(batch_count);
            let mut meta: Vec<(u32, u32, [u32; 2])> = Vec::with_capacity(batch_count);
            for (i, s) in sessions.iter().enumerate() {
                if tokens_out[i].is_some() {
                    continue;
                }
                let tok = s.live.unread.expect("checked");
                let pos = s.live.position;
                let last2 = s.live.state.last;
                meta.push((tok, pos, last2));
                if need_cpu_ngram {
                    let mut buf = Vec::new();
                    let gathered = s.model.gather_cpu_ngram_for_host_plan(tok, last2, &mut buf)?;
                    cpu_ng_bufs.push(gathered.then_some(buf));
                } else {
                    cpu_ng_bufs.push(None);
                }
            }

            let step_out = {
                let mut lanes: Vec<crate::cuda::batch::BatchLaneInput<'_>> = Vec::with_capacity(batch_count);
                let mut b = 0usize;
                for (i, s) in sessions.iter_mut().enumerate() {
                    if tokens_out[i].is_some() {
                        continue;
                    }
                    let &(tok, pos, last2) = &meta[b];
                    let ng_opt = &cpu_ng_bufs[b];
                    let cs = s.live.state.cuda.as_mut().expect("checked");
                    lanes.push(crate::cuda::batch::BatchLaneInput {
                        token_id: tok,
                        pos: [pos, pos, pos],
                        last2,
                        state: cs,
                        cpu_ngram_bytes: ng_opt.as_deref(),
                    });
                    b += 1;
                }
                plan.launch_batch(&mut lanes)?
            };

            let mut b = 0usize;
            for (i, (s, &pick)) in sessions.iter_mut().zip(picks).enumerate() {
                if tokens_out[i].is_some() {
                    continue;
                }
                let &(tok, _, _) = &meta[b];
                let next = match pick {
                    Pick::Best => step_out.greedy_tokens[b],
                    Pick::Random { temperature, top_p } => {
                        let scores = plan.read_lane_logits_f32(b)?;
                        choose(&scores, temperature, top_p, random(&mut s.live.random))
                    }
                };
                s.live.state.last = [s.live.state.last[1], tok];
                s.live.state.tokens += 1;
                s.live.position += 1;
                s.cuda.has_last = true;
                s.live.last = None;
                s.live.unread = Some(next);
                tokens_out[i] = Some(next);
                b += 1;
            }
        }

        Ok(tokens_out.into_iter().map(|t| t.expect("every lane produced a token")).collect())
    }

    /// Writes one token across `sessions` (sequentially on CPU/Metal; delegates to `write_batch_cuda` on CUDA).
    pub fn write_batch_fallback(sessions: &mut [&mut Session], picks: &[Pick]) -> Result<Vec<u32>> {
        ensure!(sessions.len() == picks.len(), "sessions/picks length mismatch");
        let mut out = Vec::with_capacity(sessions.len());
        for (s, &p) in sessions.iter_mut().zip(picks) {
            out.push(s.write(p)?);
        }
        Ok(out)
    }

    /// Writes a given token, as if the model had picked it. For replays and scripted tests.
    pub fn write_given(&mut self, token: u32) -> Result<()> {
        self.add(&[])?;
        self.live.unread = Some(token);
        Ok(())
    }

    pub fn snapshot(&mut self) -> SnapshotId {
        let id = SnapshotId(self.next_id);
        self.next_id += 1;
        #[cfg(feature = "cuda")]
        if self.cuda.pool.is_some() && self.live.state.cuda.is_some() {
            let meta = self.capture_cuda_meta();
            let deferred_step = self
                .cuda
                .mtp_window
                .as_ref()
                .filter(|w| w.consumed < w.queued_outputs.len())
                .map(|w| w.consumed);
            if let (Some(pool), Some(cs)) = (self.cuda.pool.as_mut(), self.live.state.cuda.as_ref()) {
                let slot = if self.cuda.snaps.len() >= self.keep {
                    self.cuda.snaps.pop_front().expect("cuda.snaps non-empty").slot
                } else {
                    pool.alloc_slot().expect("free snapshot pool slot")
                };
                if deferred_step.is_none() {
                    pool.save_slot(cs, slot).expect("CudaSnapshotPool::save_slot failed");
                }
                self.cuda.snaps.push_back(CudaSnap { id, slot, meta, deferred_step });
                return id;
            }
        }
        self.snapshots.push_back((id, self.live.clone()));
        if self.snapshots.len() > self.keep {
            self.snapshots.pop_front();
        }
        id
    }

    /// Releases a snapshot if it is still the most recent one (strict LIFO).
    /// Zero GPU work: returns the pool slot to the free-list and cancels any deferred MTP materialization.
    pub fn release_snapshot(&mut self, id: SnapshotId) {
        #[cfg(feature = "cuda")]
        if let Some(pool) = self.cuda.pool.as_mut() {
            if self.cuda.snaps.back().map(|s| s.id) == Some(id)
                && let Some(snap) = self.cuda.snaps.pop_back()
            {
                pool.release_slot(snap.slot);
            }
            return;
        }
        if self.snapshots.back().is_some_and(|(i, _)| *i == id) {
            self.snapshots.pop_back();
        }
    }

    /// Goes back to a snapshot, which stays valid. Later snapshots are dropped, because the attention cache they point
    /// to is about to be overwritten.
    pub fn rollback(&mut self, id: SnapshotId) -> Result<()> {
        #[cfg(feature = "cuda")]
        if self.cuda.pool.is_some() {
            let at = self.cuda.snaps.iter().position(|s| s.id == id).context("this snapshot is gone")?;
            {
                let pool = self.cuda.pool.as_mut().unwrap();
                for s in self.cuda.snaps.drain(at + 1..) {
                    pool.release_slot(s.slot);
                }
            }
            let (slot, meta, deferred) = (self.cuda.snaps[at].slot, self.cuda.snaps[at].meta.clone(), self.cuda.snaps[at].deferred_step);
            if let Some(win) = self.cuda.mtp_window.take() {
                self.materialize_deferred_snaps(win.base_kv_len, at, None)?;
                if let Some(target_step) = deferred {
                    // Rewind active_buf to `target_step` and persist into `slots[slot]` so `id` stays valid for reuse.
                    self.model.rewind_mtp_prefix(&mut self.live.state, win.base_kv_len, target_step)?;
                    if let (Some(pool), Some(cs)) = (self.cuda.pool.as_mut(), self.live.state.cuda.as_ref()) {
                        pool.save_slot(cs, slot)?;
                    }
                    self.cuda.snaps[at].deferred_step = None;
                    self.apply_cuda_meta(&meta);
                    return Ok(());
                }
            } else {
                ensure!(deferred.is_none(), "deferred snapshot missing active MTP window");
            }
            if let (Some(pool), Some(cs)) = (self.cuda.pool.as_ref(), self.live.state.cuda.as_mut()) {
                pool.restore_slot(cs, slot)?;
            }
            self.apply_cuda_meta(&meta);
            return Ok(());
        }
        let at = self.snapshots.iter().position(|(i, _)| *i == id).context("this snapshot is gone")?;
        self.snapshots.truncate(at + 1);
        self.live = self.snapshots[at].1.clone();
        Ok(())
    }

    /// Marks the current state (the system prompt) as the starting point for new tasks, and initializes the moving
    /// episodic checkpoint to the same boundary.
    pub fn set_base(&mut self) -> Result<()> {
        self.add(&[])?;
        #[cfg(feature = "cuda")]
        if self.cuda.pool.is_some() && self.live.state.cuda.is_some() {
            let meta = self.capture_cuda_meta();
            if let (Some(pool), Some(cs)) = (self.cuda.pool.as_mut(), self.live.state.cuda.as_ref()) {
                pool.save_base(cs)?;
                pool.save_episode(cs)?;
                self.cuda.base = Some(meta.clone());
                self.cuda.episode = Some(meta);
                return Ok(());
            }
        }
        self.base = Some(self.live.clone());
        self.episode = self.base.clone();
        Ok(())
    }

    /// Forgets everything after the starting point (and resets the moving episodic checkpoint back to `base`).
    pub fn restart(&mut self) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(pool) = self.cuda.pool.as_mut() {
            let meta = self.cuda.base.clone().context("no starting point was set")?;
            self.cuda.mtp_window = None;
            for s in self.cuda.snaps.drain(..) {
                pool.release_slot(s.slot);
            }
            if let Some(cs) = self.live.state.cuda.as_mut() {
                pool.restore_base(cs)?;
                pool.save_episode(cs)?;
            }
            self.cuda.episode = Some(meta.clone());
            self.apply_cuda_meta(&meta);
            return Ok(());
        }
        self.live = self.base.clone().context("no starting point was set")?;
        self.episode = self.base.clone();
        self.snapshots.clear();
        Ok(())
    }

    /// Advances the moving episodic ("Upper Sash") checkpoint to the current state and clears earlier rollback
    /// snapshots so no rollback can truncate below the new episodic prefix.
    pub fn set_episode(&mut self) -> Result<()> {
        self.add(&[])?;
        #[cfg(feature = "cuda")]
        if self.cuda.pool.is_some() && self.live.state.cuda.is_some() {
            let meta = self.capture_cuda_meta();
            if let (Some(pool), Some(cs)) = (self.cuda.pool.as_mut(), self.live.state.cuda.as_ref()) {
                for s in self.cuda.snaps.drain(..) {
                    pool.release_slot(s.slot);
                }
                pool.save_episode(cs)?;
                self.cuda.episode = Some(meta);
                return Ok(());
            }
        }
        self.snapshots.clear();
        self.episode = Some(self.live.clone());
        Ok(())
    }

    /// Forgets everything after the current episodic checkpoint (dropping Lower Sash visual frames while preserving
    /// the system prompt and committed Upper Sash episodes bit-exactly).
    pub fn restart_episode(&mut self) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(pool) = self.cuda.pool.as_mut() {
            let meta = self.cuda.episode.clone().or_else(|| self.cuda.base.clone()).context("no starting point was set")?;
            self.cuda.mtp_window = None;
            for s in self.cuda.snaps.drain(..) {
                pool.release_slot(s.slot);
            }
            if let Some(cs) = self.live.state.cuda.as_mut() {
                pool.restore_episode(cs)?;
            }
            self.apply_cuda_meta(&meta);
            return Ok(());
        }
        self.live = self.episode.clone().or_else(|| self.base.clone()).context("no starting point was set")?;
        self.snapshots.clear();
        Ok(())
    }

    /// Tokens held, including one written but not read back yet.
    pub fn tokens(&self) -> usize {
        self.live.state.tokens + self.live.unread.is_some() as usize
    }

    /// Sets the deterministic SplitMix64 sampling seed (used by `real rollout` across GRPO group members).
    pub fn reseed(&mut self, seed: u64) {
        self.live.random = seed;
    }

    /// Tokens held up through the current episodic checkpoint (`0` if unset).
    pub fn episode_tokens(&self) -> usize {
        #[cfg(feature = "cuda")]
        if self.cuda.pool.is_some() {
            return self
                .cuda
                .episode
                .as_ref()
                .or(self.cuda.base.as_ref())
                .map_or(0, |m| m.tokens + m.unread.is_some() as usize);
        }
        self.episode.as_ref().or(self.base.as_ref()).map_or(0, |l| l.state.tokens + l.unread.is_some() as usize)
    }

    fn state_and_last_values(&self) -> Result<Vec<Tensor>> {
        #[cfg(feature = "cuda")]
        if let Some(win) = &self.cuda.mtp_window
            && win.consumed < win.queued_outputs.len()
            && let Some(cs) = self.live.state.cuda.as_ref()
            && let Some(plan) = cs.mtp_plan.as_ref()
        {
            let (mut out, last_h) = plan.values_at_prefix(cs, win.base_kv_len, win.consumed)?;
            out.push(Tensor::new(&[self.live.state.last[0], self.live.state.last[1], self.live.state.tokens as u32], &Device::Cpu)?);
            if self.cuda.has_last {
                out.push(last_h);
            }
            return Ok(out);
        }
        let mut out = self.live.state.values()?;
        out.extend(self.live_last_tensor()?);
        Ok(out)
    }

    /// Every value the model remembers, for exact comparison in tests.
    pub fn values(&self) -> Result<Vec<Tensor>> {
        let mut v = self.state_and_last_values()?;
        let (unread, r) = (self.live.unread.unwrap_or(u32::MAX), self.live.random);
        v.push(Tensor::new(&[self.live.position, unread, r as u32, (r >> 32) as u32], &Device::Cpu)?);
        Ok(v)
    }

    pub fn fixed_bytes(&self) -> usize {
        self.live.state.fixed_bytes()
    }
}

fn argmax_token(raw: &Tensor) -> Result<u32> {
    #[cfg(feature = "cuda")]
    if raw.device().is_cuda() && matches!(raw.dtype(), DType::F32 | DType::BF16) {
        return crate::cuda::argmax_u32(raw);
    }
    Ok(raw.to_dtype(DType::F32)?.argmax(D::Minus1)?.to_scalar::<u32>()?)
}

/// A number from 0 up to 1 (SplitMix64).
fn random(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

/// Picks from the smallest set of likeliest tokens whose chances add up to `top_p`.
/// Pre-filters negligible-mass logits (`< best - 20 * temperature`) before sorting to avoid sorting 248k elements on CPU.
fn choose(scores: &[f32], temperature: f32, top_p: f32, r: f32) -> u32 {
    let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<(u32, f32)> = if temperature > 0.0 && temperature.is_finite() && best.is_finite() {
        let cutoff = best - 20.0 * temperature;
        let mut cands = Vec::with_capacity(256);
        for (i, &s) in scores.iter().enumerate() {
            if s >= cutoff {
                cands.push((i as u32, ((s - best) / temperature).exp()));
            }
        }
        if cands.is_empty() {
            scores.iter().enumerate().map(|(i, s)| (i as u32, ((s - best) / temperature).exp())).collect()
        } else {
            cands
        }
    } else {
        scores.iter().enumerate().map(|(i, s)| (i as u32, ((s - best) / temperature).exp())).collect()
    };
    p.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let total: f64 = p.iter().map(|x| x.1 as f64).sum();
    let keep_mass = (top_p as f64) * total;
    let (mut kept, mut n) = (0.0f64, 0usize);
    while n < p.len() && (n == 0 || kept < keep_mass) {
        kept += p[n].1 as f64;
        n += 1;
    }
    let mut left = (r as f64) * kept;
    for &(id, w) in &p[..n] {
        left -= w as f64;
        if left < 0.0 {
            return id;
        }
    }
    p[n - 1].0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_choice_follows_the_odds() {
        let scores = [0f32, 3f32.ln(), f32::NEG_INFINITY, 0.0];
        let (mut seed, mut seen) = (7, [0; 4]);
        for _ in 0..20_000 {
            seen[choose(&scores, 1.0, 1.0, random(&mut seed)) as usize] += 1;
        }
        assert!((seen[1] as f32 / 20_000.0 - 0.6).abs() < 0.02, "{seen:?}");
        assert_eq!(seen[2], 0);
        assert_eq!(choose(&scores, 1.0, 0.5, 0.99), 1);
    }

    #[test]
    fn choose_prefilter_matches_exact_full_sort() {
        fn exact_full_sort(scores: &[f32], temperature: f32, top_p: f32, r: f32) -> u32 {
            let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut p: Vec<(u32, f32)> = scores
                .iter()
                .enumerate()
                .map(|(i, s)| (i as u32, ((s - best) / temperature).exp()))
                .collect();
            p.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let total: f64 = p.iter().map(|x| x.1 as f64).sum();
            let keep_mass = (top_p as f64) * total;
            let (mut kept, mut n) = (0.0f64, 0usize);
            while n < p.len() && (n == 0 || kept < keep_mass) {
                kept += p[n].1 as f64;
                n += 1;
            }
            let mut left = (r as f64) * kept;
            for &(id, w) in &p[..n] {
                left -= w as f64;
                if left < 0.0 {
                    return id;
                }
            }
            p[n - 1].0
        }

        // Distribution with realistic 4096-vocab tail (< best - 15*T), peaked modes, exact ties, and -INF.
        let mut scores = vec![-50.0f32; 4096];
        scores[7] = 12.0;
        scores[42] = 11.4;
        scores[43] = 11.4; // exact tie
        scores[999] = 10.2;
        scores[2048] = 8.5;
        scores[3000] = f32::NEG_INFINITY;
        scores[4095] = 0.0;

        let mut seed = 12345u64;
        for &temp in &[0.2f32, 0.7, 1.0, 1.8] {
            for &top_p in &[0.5f32, 0.9, 0.95] {
                for _ in 0..200 {
                    let r = random(&mut seed);
                    assert_eq!(
                        choose(&scores, temp, top_p, r),
                        exact_full_sort(&scores, temp, top_p, r),
                        "prefilter mismatch for temp={temp} top_p={top_p} r={r}"
                    );
                }
            }
        }

        // Edge case: all -INFINITY must not panic and must match fallback behavior.
        let all_neg_inf = [f32::NEG_INFINITY; 8];
        assert_eq!(choose(&all_neg_inf, 1.0, 0.9, 0.5), exact_full_sort(&all_neg_inf, 1.0, 0.9, 0.5));
    }
}
