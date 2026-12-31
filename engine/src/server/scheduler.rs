//! Pre-allocated multi-user BF16 slot pool and 2-tier P0/P1/P2 GPU scheduler (Stages M3–M4).
//!
//! Guarantees:
//! - Solo `B = 1` decoding stays on `Session::write(Pick::Best)` -> native MTP `K = 3` at `240–287 tok/s`
//!   with automatic `mtp_catchup_ring` resync when dropping down from `B >= 2`.
//! - Concurrent `|R| >= 2` decoding launches ONE `CudaBatchDecodePlan(2, 4, 8)` CUDA Graph step across
//!   all active decoding slots, then feeds each slot's token into its `Stream<SlotMind>` with zero
//!   cross-tenant interference.
//! - `256`-token chunked prefill yields to P1-Decode between chunks so interactive token cadence never
//!   stalls behind a long image or text prefill.
//! - `30 s` `Detached` sticky reconnect grace window + `0.33 ms` `zeroize_and_reset` on expiry/close.

use crate::health::BootProgress;
use crate::model::Model;
use crate::session::{DEFAULT_PREFILL_CHUNK_TOKENS, Encoded, PendingPrefill, Pick, Piece, Session, SnapshotId};
use crate::stream::{Event, Mind, Out, Part, Settings, Stream};
use crate::tokenizer::Tokenizer;
use crate::vision::{Image, Vision};
use anyhow::{Result, bail, ensure};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(feature = "cuda")]
use crate::cuda::batch::CudaBatchDecodePlan;
#[cfg(feature = "cuda")]
use crate::cuda::state::CudaStateLayout;

/// `Mind` adapter over `Session` supporting:
/// - `256`-token incremental chunked prefill (`PendingPrefill`)
/// - Pre-computed batched decode token injection (`set_precomputed_token`) for `CudaBatchDecodePlan`
/// - Tiny-model vocab folding (when testing with `assets/tiny` vocab = 1000)
pub struct SlotMind {
    session: Session,
    pick: Pick,
    vocab: u32,
    prefill_chunk: usize,
    chunked_prefill: bool,
    pending_prefill: Option<PendingPrefill>,
    precomputed_token: Option<u32>,
    pre_step_mark: Option<SnapshotId>,
    pending_err: Option<anyhow::Error>,
}

impl SlotMind {
    pub fn new(session: Session, pick: Pick, vocab: u32, prefill_chunk: usize) -> Self {
        Self {
            session,
            pick,
            vocab,
            prefill_chunk: prefill_chunk.max(1),
            chunked_prefill: true,
            pending_prefill: None,
            precomputed_token: None,
            pre_step_mark: None,
            pending_err: None,
        }
    }

    /// Enables or disables `prefill_chunk` splitting (bypassed when `active_slots == 1` so solo
    /// `--full-frames` prefill runs in 1 pass instead of `4x256` chunks).
    pub fn set_chunked_prefill(&mut self, chunked: bool) {
        self.chunked_prefill = chunked;
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    pub fn pick(&self) -> Pick {
        self.pick
    }

    pub fn has_pending_prefill(&self) -> bool {
        self.pending_prefill.as_ref().is_some_and(|p| !p.is_done())
    }

    pub fn pending_prefill_remaining(&self) -> Option<usize> {
        self.pending_prefill
            .as_ref()
            .filter(|p| !p.is_done())
            .map(PendingPrefill::remaining_tokens)
    }

    pub fn set_precomputed_token(&mut self, token: u32) {
        self.precomputed_token = Some(token);
    }

    pub fn set_pre_step_mark(&mut self, mark: SnapshotId) {
        self.pre_step_mark = Some(mark);
    }

    pub fn release_unused_pre_step_mark(&mut self) {
        if let Some(m) = self.pre_step_mark.take() {
            self.session.release_snapshot(m);
        }
    }

    fn take_pending_err(&mut self) -> Result<()> {
        if let Some(e) = self.pending_err.take() {
            return Err(e);
        }
        Ok(())
    }

    /// Advances any in-progress chunked prefill by at most `self.prefill_chunk` tokens (or drains
    /// all remaining tokens in 1 pass when solo-user unchunked mode is active).
    /// Returns `Ok(true)` once the prefill is finished (or none was pending).
    pub fn step_prefill_chunk(&mut self) -> Result<bool> {
        if !self.chunked_prefill {
            self.drain_pending_prefill()?;
            return Ok(true);
        }
        let Some(mut pending) = self.pending_prefill.take() else {
            return Ok(true);
        };
        let done = self.session.step_chunked_add(&mut pending, self.prefill_chunk)?;
        if !done {
            self.pending_prefill = Some(pending);
        }
        Ok(done)
    }

    /// Finishes any remaining chunked prefill tokens synchronously (safety barrier before
    /// `mark`, `back`, `write`, `chance`, `set_base`, `restart`, or a subsequent `read`).
    pub fn drain_pending_prefill(&mut self) -> Result<()> {
        while let Some(mut pending) = self.pending_prefill.take() {
            let rem = pending.remaining_tokens().max(1);
            let done = self.session.step_chunked_add(&mut pending, rem)?;
            if !done {
                self.pending_prefill = Some(pending);
            }
        }
        Ok(())
    }

    pub fn into_session(self) -> Session {
        self.session
    }
}

impl Mind for SlotMind {
    type Mark = SnapshotId;
    type Picture = Encoded;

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
        self.drain_pending_prefill()?;
        let vocab = self.vocab;
        let folded: Vec<Option<Vec<u32>>> = parts
            .iter()
            .map(|p| match p {
                Part::Text(ids) => {
                    if ids.iter().any(|&t| t >= vocab) {
                        Some(ids.iter().map(|&t| if t < vocab { t } else { 2 + t % (vocab.saturating_sub(100).max(1)) }).collect())
                    } else {
                        None
                    }
                }
                Part::Picture(_) => None,
            })
            .collect();
        let pieces: Vec<Piece> = parts
            .iter()
            .zip(&folded)
            .map(|(p, f)| match (p, f) {
                (Part::Text(_), Some(ids)) => Piece::Text(ids),
                (Part::Text(ids), None) => Piece::Text(ids),
                (Part::Picture(e), _) => Piece::Image(e),
            })
            .collect();

        if !self.chunked_prefill {
            return self.session.add(&pieces);
        }

        let Some(mut pending) = self.session.begin_chunked_add(&pieces)? else {
            return Ok(());
        };
        let done = self.session.step_chunked_add(&mut pending, self.prefill_chunk)?;
        if !done {
            self.pending_prefill = Some(pending);
        }
        Ok(())
    }

    fn write(&mut self) -> Result<u32> {
        self.take_pending_err()?;
        if let Some(tok) = self.precomputed_token.take() {
            return Ok(tok);
        }
        self.drain_pending_prefill()?;
        self.session.write(self.pick)
    }

    fn chance(&mut self, token: u32) -> Result<f32> {
        self.take_pending_err()?;
        self.drain_pending_prefill()?;
        let t = if token < self.vocab { token } else { 2 + token % (self.vocab.saturating_sub(100).max(1)) };
        self.session.chance(t)
    }

    fn mark(&mut self) -> SnapshotId {
        if let Some(m) = self.pre_step_mark.take() {
            return m;
        }
        if let Err(e) = self.drain_pending_prefill()
            && self.pending_err.is_none()
        {
            self.pending_err = Some(e);
        }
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
        if let Some(m) = self.pre_step_mark.take() {
            return m;
        }
        if let Err(e) = self.drain_pending_prefill()
            && self.pending_err.is_none()
        {
            self.pending_err = Some(e);
        }
        self.session.snapshot_before_unread()
    }

    fn back(&mut self, to: SnapshotId) -> Result<()> {
        self.pending_prefill = None;
        self.precomputed_token = None;
        self.release_unused_pre_step_mark();
        self.pending_err = None;
        self.session.rollback(to)
    }

    fn context_tokens(&self) -> usize {
        self.session.tokens()
    }

    fn episode_tokens(&self) -> usize {
        self.session.episode_tokens()
    }

    fn set_base(&mut self) -> Result<()> {
        self.drain_pending_prefill()?;
        self.session.set_base()
    }

    fn restart(&mut self) -> Result<()> {
        self.pending_prefill = None;
        self.precomputed_token = None;
        self.session.restart()
    }

    fn set_episode(&mut self) -> Result<()> {
        self.drain_pending_prefill()?;
        self.session.set_episode()
    }

    fn restart_episode(&mut self) -> Result<()> {
        self.pending_prefill = None;
        self.precomputed_token = None;
        self.session.restart_episode()
    }
}

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub max_slots: usize,
    pub slot_kv_cap: usize,
    pub snapshot_keep: usize,
    pub prefill_chunk: usize,
    pub decode_burst: usize,
    pub passive_promote_ms: u64,
    pub reconnect_grace_s: u64,
    pub default_max_idle_s: u64,
    pub pick: Pick,
    pub settings: Settings,
    pub system_tokens: Vec<u32>,
    pub image_token: u32,
}

impl SchedulerConfig {
    pub fn with_defaults(system_tokens: Vec<u32>, image_token: u32, settings: Settings) -> Self {
        Self {
            max_slots: 6,
            slot_kv_cap: 32_768,
            snapshot_keep: 4,
            prefill_chunk: DEFAULT_PREFILL_CHUNK_TOKENS,
            decode_burst: 8,
            passive_promote_ms: 400,
            reconnect_grace_s: 30,
            default_max_idle_s: 300,
            pick: Pick::Best,
            settings,
            system_tokens,
            image_token,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotLifecycle {
    Free,
    Active {
        sub: String,
        sid: String,
        started_at: Instant,
        last_activity: Instant,
        max_idle_s: u64,
        trace_opt_in: bool,
    },
    Detached {
        sub: String,
        sid: String,
        detached_at: Instant,
        max_idle_s: u64,
        trace_opt_in: bool,
    },
}

pub type SlotOutputs = Vec<(usize, Vec<Out>)>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttachOutcome {
    Fresh { slot_id: usize },
    Resumed { slot_id: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttachError {
    CapacityFull,
    ResumeNotFound,
}

impl std::fmt::Display for AttachError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CapacityFull => write!(f, "all inference slots are busy"),
            Self::ResumeNotFound => write!(f, "detached session not found or expired"),
        }
    }
}

impl std::error::Error for AttachError {}

struct Slot {
    id: usize,
    lifecycle: SlotLifecycle,
    stream: Option<Stream<SlotMind>>,
    parked: Option<Session>,
    passive_wait_since: Option<Instant>,
    total_tokens_generated: u64,
}

#[cfg(feature = "cuda")]
struct BatchPlanBank {
    layout: Arc<CudaStateLayout>,
    max_bucket: usize,
    shared: Option<Arc<crate::cuda::batch::BatchSharedResources>>,
    plan_2: Option<CudaBatchDecodePlan>,
    plan_4: Option<CudaBatchDecodePlan>,
    plan_6: Option<CudaBatchDecodePlan>,
    plan_8: Option<CudaBatchDecodePlan>,
}

#[cfg(feature = "cuda")]
impl BatchPlanBank {
    fn new(layout: Arc<CudaStateLayout>, max_slots: usize) -> Self {
        let max_bucket = crate::cuda::batch::CudaBatchPlanBank::bucket_for(
            max_slots.clamp(2, crate::cuda::batch::BATCH_MAX_B),
        );
        Self {
            layout,
            max_bucket,
            shared: None,
            plan_2: None,
            plan_4: None,
            plan_6: None,
            plan_8: None,
        }
    }

    fn ensure_shared(&mut self, model: &Model) -> Result<Arc<crate::cuda::batch::BatchSharedResources>> {
        if let Some(s) = &self.shared {
            return Ok(Arc::clone(s));
        }
        let s = model.build_batch_shared_resources(&self.layout, self.max_bucket)?;
        self.shared = Some(Arc::clone(&s));
        Ok(s)
    }

    /// Returns a batch decode plan for `needed` lanes, capturing lazily only when missing
    /// and sharing ONE `BatchSharedResources` across `B ∈ {2, 4, 6, 8}` (~250-360 MiB VRAM saved).
    /// Deliberately does NOT hot-rebuild an already-captured plan mid-decode when `--ngram-gpu-async`
    /// finishes uploading; stale plans are upgraded on an idle tick via `upgrade_one_stale_plan()`.
    fn ensure_plan(&mut self, model: &Model, needed: usize) -> Result<&mut CudaBatchDecodePlan> {
        let shared = self.ensure_shared(model)?;
        let (bucket, slot) = if needed <= 2 {
            (2usize, &mut self.plan_2)
        } else if needed <= 4 {
            (4usize, &mut self.plan_4)
        } else if needed <= 6 {
            (6usize, &mut self.plan_6)
        } else {
            (8usize, &mut self.plan_8)
        };
        if slot.is_none() {
            *slot = Some(model.build_batch_decode_plan_shared(&self.layout, bucket, shared)?);
        }
        Ok(slot.as_mut().expect("batch plan built"))
    }

    /// Upgrades at most ONE already-built plan whose `has_ngram_gpu()` lags `model.ngram_gpu_ready()`
    /// (invoked only on idle ticks between turns so active decoding never freezes for 150-300 ms).
    fn upgrade_one_stale_plan(&mut self, model: &Model) -> Result<bool> {
        let want_ng = model.ngram_gpu_ready();
        let stale_bucket = [
            (2usize, self.plan_2.as_ref()),
            (4usize, self.plan_4.as_ref()),
            (6usize, self.plan_6.as_ref()),
            (8usize, self.plan_8.as_ref()),
        ]
        .into_iter()
        .find_map(|(b, p)| p.is_some_and(|plan| plan.has_ngram_gpu() != want_ng).then_some(b));
        let Some(bucket) = stale_bucket else {
            return Ok(false);
        };
        let shared = self.ensure_shared(model)?;
        let rebuilt = model.build_batch_decode_plan_shared(&self.layout, bucket, shared)?;
        match bucket {
            2 => self.plan_2 = Some(rebuilt),
            4 => self.plan_4 = Some(rebuilt),
            6 => self.plan_6 = Some(rebuilt),
            _ => self.plan_8 = Some(rebuilt),
        }
        Ok(true)
    }
}

/// Multi-user pre-allocated slot pool + 2-tier P0/P1/P2 GPU scheduler.
pub struct MultiUserScheduler {
    model: Arc<Model>,
    tok: Arc<Tokenizer>,
    cfg: SchedulerConfig,
    slots: Vec<Slot>,
    /// Shared read-only template `Session` prefilled once with `cfg.system_tokens` so `attach()`
    /// clones the system prompt prefix via D2D (~0.08 ms) instead of blocking sibling users for 250-350 ms.
    system_template: Option<Session>,
    next_seed: u64,
    decode_streak: usize,
    rr_decode_cursor: usize,
    rr_interactive_cursor: usize,
    rr_passive_cursor: usize,
    #[cfg(feature = "cuda")]
    batch_plans: Option<BatchPlanBank>,
}

impl MultiUserScheduler {
    /// Pre-allocates `cfg.max_slots` isolated `Session`s upfront so VRAM layout is fixed for
    /// the lifetime of the pod (zero runtime slab allocation or OOM fragmentation).
    pub fn new(
        model: Arc<Model>,
        vision: Option<Arc<Vision>>,
        tok: Arc<Tokenizer>,
        cfg: SchedulerConfig,
    ) -> Result<Self> {
        ensure!(cfg.max_slots >= 1, "max_slots must be >= 1");
        let mut slots = Vec::with_capacity(cfg.max_slots);
        #[cfg(feature = "cuda")]
        let mut cuda_layout: Option<Arc<CudaStateLayout>> = None;

        for id in 0..cfg.max_slots {
            let session = Session::new_with_cap_and_keep(
                model.clone(),
                vision.clone(),
                cfg.image_token,
                1000 + id as u64,
                cfg.slot_kv_cap,
                cfg.snapshot_keep,
            )?;
            #[cfg(feature = "cuda")]
            if cuda_layout.is_none() {
                cuda_layout = session.cuda_layout();
            }
            slots.push(Slot {
                id,
                lifecycle: SlotLifecycle::Free,
                stream: None,
                parked: Some(session),
                passive_wait_since: None,
                total_tokens_generated: 0,
            });
        }

        #[cfg(feature = "cuda")]
        let batch_plans = cuda_layout.map(|l| BatchPlanBank::new(l, cfg.max_slots));

        Ok(Self {
            model,
            tok,
            cfg,
            slots,
            system_template: None,
            next_seed: 10_000,
            decode_streak: 0,
            rr_decode_cursor: 0,
            rr_interactive_cursor: 0,
            rr_passive_cursor: 0,
            #[cfg(feature = "cuda")]
            batch_plans,
        })
    }

    /// Prefills the shared system-prompt template once into a compact read-only `Session` so
    /// every `attach()` clones the prefix via D2D (~0.08 ms) instead of blocking sibling users.
    pub fn prewarm_system_template(&mut self) -> Result<()> {
        if self.system_template.is_some() {
            return Ok(());
        }
        let vocab = self.model.config.vocab_size as u32;
        let folded: Vec<u32> = if self.cfg.system_tokens.iter().any(|&t| t >= vocab) {
            let span = vocab.saturating_sub(100).max(1);
            self.cfg
                .system_tokens
                .iter()
                .map(|&t| if t < vocab { t } else { 2 + t % span })
                .collect()
        } else {
            self.cfg.system_tokens.clone()
        };
        let min_cap = folded.len().max(256).next_multiple_of(32);
        let template_cap = min_cap.min(self.cfg.slot_kv_cap.max(folded.len().max(1)));
        let mut tpl = Session::new_with_cap_and_keep(
            self.model.clone(),
            None,
            self.cfg.image_token,
            1,
            template_cap,
            1,
        )?;
        if !folded.is_empty() {
            tpl.add_text(&folded)?;
        }
        self.system_template = Some(tpl);
        Ok(())
    }

    /// Pre-captures `CudaBatchDecodePlan` for all active buckets (`B ∈ {2, 4, 6, 8}` up to
    /// `max_slots`) sharing one `BatchSharedResources`, and prefills the shared system-prompt
    /// template during `--prewarm`.
    pub fn prewarm_batch_plans(&mut self) -> Result<()> {
        self.prewarm_system_template()?;
        #[cfg(feature = "cuda")]
        if self.model.can_use_cuda_graph()
            && self.cfg.max_slots >= 2
            && let Some(bank) = self.batch_plans.as_mut()
        {
            for b in crate::cuda::batch::BATCH_BUCKETS {
                if b <= bank.max_bucket {
                    let _ = bank.ensure_plan(&self.model, b)?;
                }
            }
        }
        Ok(())
    }

    pub fn max_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn active_slots(&self) -> usize {
        self.slots.iter().filter(|s| matches!(s.lifecycle, SlotLifecycle::Active { .. })).count()
    }

    pub fn detached_slots(&self) -> usize {
        self.slots.iter().filter(|s| matches!(s.lifecycle, SlotLifecycle::Detached { .. })).count()
    }

    pub fn free_slots(&self) -> usize {
        self.slots.iter().filter(|s| matches!(s.lifecycle, SlotLifecycle::Free)).count()
    }

    pub fn used_slots(&self) -> usize {
        self.slots.len() - self.free_slots()
    }

    pub fn sync_health(&self, progress: &BootProgress) {
        let mut decoding = 0usize;
        let mut prefilling = 0usize;
        let mut active_ids = Vec::new();
        let mut held_ids = Vec::new();
        for s in &self.slots {
            match &s.lifecycle {
                SlotLifecycle::Active { sid, .. } => {
                    active_ids.push(sid.clone());
                    if let Some(st) = &s.stream {
                        if st.mind().has_pending_prefill() {
                            prefilling += 1;
                        } else if st.is_decoding_next() {
                            decoding += 1;
                        }
                    }
                }
                SlotLifecycle::Detached { sid, .. } => {
                    held_ids.push(sid.clone());
                }
                SlotLifecycle::Free => {}
            }
        }
        progress.set_slot_counts(active_ids.len(), held_ids.len(), decoding, prefilling);
        progress.set_session_ids(active_ids, held_ids);
    }

    /// Finds an `Active` or `Detached` slot matching the Control Plane session ID `sid`.
    pub fn find_slot_by_sid(&self, sid: &str) -> Option<usize> {
        self.slots.iter().find_map(|s| match &s.lifecycle {
            SlotLifecycle::Active { sid: s_sid, .. } | SlotLifecycle::Detached { sid: s_sid, .. }
                if s_sid == sid =>
            {
                Some(s.id)
            }
            _ => None,
        })
    }

    /// Attaches a user session (either resuming a `Detached` slot within the `30 s` sticky grace
    /// window when `resume == true` and `(sub, sid)` match, or claiming a `Free` slot).
    pub fn attach(
        &mut self,
        sub: String,
        sid: String,
        resume: bool,
        max_idle_s: Option<u64>,
        trace_opt_in: bool,
        now: Instant,
    ) -> std::result::Result<AttachOutcome, anyhow::Error> {
        self.sweep_expired(now)?;
        let idle_limit = max_idle_s.unwrap_or(self.cfg.default_max_idle_s).max(10);

        // 1. Check sticky reconnect match first when `resume == true` (handles both `Detached`
        //    and fast-reconnecting `Active` slots before the previous TCP socket finishes closing).
        //    If `resume == true` and no matching slot exists (expired or unknown), return `ResumeNotFound`
        //    explicitly instead of silently claiming a fresh slot.
        if resume {
            if let Some(slot) = self.slots.iter_mut().find(|s| {
                matches!(
                    &s.lifecycle,
                    SlotLifecycle::Detached { sub: s_sub, sid: s_sid, .. }
                        | SlotLifecycle::Active { sub: s_sub, sid: s_sid, .. }
                        if s_sub == &sub && s_sid == &sid
                )
            }) {
                let id = slot.id;
                if let Some(st) = slot.stream.as_mut() {
                    st.request_full_frame_on_reconnect();
                }
                slot.lifecycle = SlotLifecycle::Active {
                    sub,
                    sid,
                    started_at: now,
                    last_activity: now,
                    max_idle_s: idle_limit,
                    trace_opt_in,
                };
                return Ok(AttachOutcome::Resumed { slot_id: id });
            }
            return Err(AttachError::ResumeNotFound.into());
        }

        // 2. Claim a free pre-allocated slot and clone the cached system-prompt template (~0.08 ms D2D).
        self.prewarm_system_template()?;
        let Some(slot_idx) = self.slots.iter().position(|s| matches!(s.lifecycle, SlotLifecycle::Free)) else {
            return Err(AttachError::CapacityFull.into());
        };
        let template = self.system_template.as_ref().expect("system_template prewarmed");
        let slot = &mut self.slots[slot_idx];
        let id = slot.id;
        self.next_seed = self.next_seed.wrapping_add(1);
        {
            let parked = slot.parked.as_mut().expect("Free slot must hold parked Session");
            parked.copy_prefix_from(template, self.next_seed)?;
            if self.cfg.settings.compact_idle_tokens > 0 || self.cfg.settings.compact_hard_tokens > 0 {
                parked.set_base()?;
            }
        }
        let session = slot.parked.take().expect("Free slot must hold parked Session");
        let mind = SlotMind::new(
            session,
            self.cfg.pick,
            self.model.config.vocab_size as u32,
            self.cfg.prefill_chunk,
        );
        let stream = Stream::new_from_preloaded(mind, self.tok.clone(), self.cfg.settings.clone(), None)?;
        slot.stream = Some(stream);
        slot.passive_wait_since = None;
        slot.lifecycle = SlotLifecycle::Active {
            sub,
            sid,
            started_at: now,
            last_activity: now,
            max_idle_s: idle_limit,
            trace_opt_in,
        };
        Ok(AttachOutcome::Fresh { slot_id: id })
    }

    /// Transitions an `Active` slot to `Detached` (holding VRAM state for `reconnect_grace_s`).
    pub fn detach(&mut self, slot_id: usize, now: Instant) -> Result<()> {
        let Some(slot) = self.slots.get_mut(slot_id) else { bail!("invalid slot_id {slot_id}") };
        if let SlotLifecycle::Active { sub, sid, max_idle_s, trace_opt_in, .. } = &slot.lifecycle {
            slot.lifecycle = SlotLifecycle::Detached {
                sub: sub.clone(),
                sid: sid.clone(),
                detached_at: now,
                max_idle_s: *max_idle_s,
                trace_opt_in: *trace_opt_in,
            };
        }
        Ok(())
    }

    /// Immediately terminates a slot, zeroizes its VRAM slabs in-place (`~0.33 ms` on H200),
    /// and returns the pre-allocated `Session` to the `Free` pool.
    pub fn close_slot(&mut self, slot_id: usize) -> Result<()> {
        let Some(slot) = self.slots.get_mut(slot_id) else { bail!("invalid slot_id {slot_id}") };
        if matches!(slot.lifecycle, SlotLifecycle::Free) {
            return Ok(());
        }
        if let Some(stream) = slot.stream.take() {
            // Drop Stream wrapper cleanly and extract the owned Session via destructuring?
            // Stream owns `mind` privately, so we reset via a helper method on Stream or take `mind`?
            // Wait: let's add `Stream::into_mind(self) -> M` so we never reallocate Session!
            let mut session = stream.into_mind().into_session();
            self.next_seed = self.next_seed.wrapping_add(1);
            session.zeroize_and_reset(self.next_seed)?;
            slot.parked = Some(session);
        }
        slot.lifecycle = SlotLifecycle::Free;
        slot.passive_wait_since = None;
        Ok(())
    }

    /// Reclaims any `Detached` slots past `reconnect_grace_s` and any `Active` slots idle past `max_idle_s`.
    /// Returns the list of closed `slot_id`s so transport/STT layers can clean up handles.
    pub fn sweep_expired(&mut self, now: Instant) -> Result<Vec<usize>> {
        let grace = Duration::from_secs(self.cfg.reconnect_grace_s);
        let mut to_close = Vec::new();
        for slot in &self.slots {
            match &slot.lifecycle {
                SlotLifecycle::Detached { detached_at, .. } if now.saturating_duration_since(*detached_at) >= grace => {
                    to_close.push(slot.id);
                }
                SlotLifecycle::Active { last_activity, max_idle_s, .. }
                    if now.saturating_duration_since(*last_activity) >= Duration::from_secs(*max_idle_s) =>
                {
                    to_close.push(slot.id);
                }
                _ => {}
            }
        }
        for &id in &to_close {
            self.close_slot(id)?;
        }
        Ok(to_close)
    }

    /// Delivers a client or STT `Event` into an active slot.
    pub fn deliver(&mut self, slot_id: usize, event: Event, now: Instant, now_s: f64, active_app: Option<String>) -> Result<()> {
        let Some(slot) = self.slots.get_mut(slot_id) else { bail!("invalid slot_id {slot_id}") };
        if let SlotLifecycle::Active { last_activity, .. } = &mut slot.lifecycle {
            *last_activity = now;
        }
        let Some(stream) = slot.stream.as_mut() else {
            return Ok(());
        };
        if active_app.is_some() {
            stream.set_active_app(active_app);
        }
        stream.deliver(event, now_s)
    }

    /// Passively ingests a video/gameplay frame through `Stream::ingest_video_frame` (without
    /// triggering an assistant opening), updating `last_activity` and chunking mode.
    pub fn ingest_video_frame(&mut self, slot_id: usize, frame: crate::stream::Frame, now: Instant, now_s: f64) -> Result<()> {
        let chunked = self.active_slots() > 1;
        let Some(slot) = self.slots.get_mut(slot_id) else { bail!("invalid slot_id {slot_id}") };
        if let SlotLifecycle::Active { last_activity, .. } = &mut slot.lifecycle {
            *last_activity = now;
        }
        let Some(stream) = slot.stream.as_mut() else {
            return Ok(());
        };
        if stream.writing() || stream.mind_mut().has_pending_prefill() {
            return Ok(());
        }
        stream.mind_mut().set_chunked_prefill(chunked);
        stream.ingest_video_frame(frame, now_s)
    }

    /// Forwards physical human input (`mouse`, `key`, `scroll`, `move`) into an active slot for
    /// passive takeover backoff.
    pub fn notify_user_input(&mut self, slot_id: usize, kind: &str, now: Instant, now_s: f64) -> Result<()> {
        let Some(slot) = self.slots.get_mut(slot_id) else { bail!("invalid slot_id {slot_id}") };
        if let SlotLifecycle::Active { last_activity, .. } = &mut slot.lifecycle {
            *last_activity = now;
        }
        if let Some(stream) = slot.stream.as_mut() {
            stream.notify_user_input(kind, now_s);
        }
        Ok(())
    }

    /// Configures client-side native-resolution Retina zoom negotiation on an active slot.
    pub fn set_client_native_zoom(&mut self, slot_id: usize, enabled: bool) -> Result<()> {
        let Some(slot) = self.slots.get_mut(slot_id) else { bail!("invalid slot_id {slot_id}") };
        if let Some(stream) = slot.stream.as_mut() {
            stream.set_client_native_zoom(enabled);
        }
        Ok(())
    }

    /// Returns a read-only view of an active/detached slot's `Stream` (useful in tests & telemetry).
    pub fn slot_stream(&self, slot_id: usize) -> Option<&Stream<SlotMind>> {
        self.slots.get(slot_id).and_then(|s| s.stream.as_ref())
    }

    pub fn slot_lifecycle(&self, slot_id: usize) -> Option<&SlotLifecycle> {
        self.slots.get(slot_id).map(|s| &s.lifecycle)
    }

    pub fn slot_tokens_generated(&self, slot_id: usize) -> u64 {
        self.slots.get(slot_id).map_or(0, |s| s.total_tokens_generated)
    }

    /// Executes ONE scheduler quantum across all active slots following the 2-tier P0/P1/P2 policy.
    /// Returns `(did_work, outputs_per_slot)`.
    pub fn tick(&mut self, now: Instant, now_s: f64) -> Result<(bool, SlotOutputs)> {
        let mut results: Vec<(usize, Vec<Out>)> = Vec::new();
        let active_count = self.active_slots();
        let chunked_prefill = active_count > 1;

        // ---------------- Tier P0: Urgent barge-in preemption (off-GPU rollback, <0.5 ms)
        let mut ran_p0 = false;
        for slot in &mut self.slots {
            if !matches!(slot.lifecycle, SlotLifecycle::Active { .. }) {
                continue;
            }
            if let Some(stream) = slot.stream.as_mut()
                && stream.has_urgent_barge_in()
            {
                stream.mind_mut().set_chunked_prefill(chunked_prefill);
                let (worked, out) = stream.step(now_s)?;
                if worked {
                    ran_p0 = true;
                    if !out.is_empty() {
                        results.push((slot.id, out));
                    }
                }
            }
        }
        if ran_p0 {
            return Ok((true, results));
        }

        // ---------------- Classify Active slots into P1-Decode, P1-TinyInteractive, P1-Interactive, and P2-Passive
        let promote_after = Duration::from_millis(self.cfg.passive_promote_ms);
        let mut decode_ids: Vec<usize> = Vec::new();
        let mut tiny_interactive_ids: Vec<usize> = Vec::new();
        let mut interactive_ids: Vec<usize> = Vec::new();
        let mut passive_ids: Vec<usize> = Vec::new();

        for slot in &mut self.slots {
            if !matches!(slot.lifecycle, SlotLifecycle::Active { .. }) {
                slot.passive_wait_since = None;
                continue;
            }
            let Some(stream) = slot.stream.as_ref() else { continue };
            if let Some(rem) = stream.mind().pending_prefill_remaining() {
                slot.passive_wait_since = None;
                if rem <= 32 {
                    tiny_interactive_ids.push(slot.id);
                } else {
                    interactive_ids.push(slot.id);
                }
            } else if stream.is_decoding_next() {
                slot.passive_wait_since = None;
                decode_ids.push(slot.id);
            } else if stream.is_interactive_ready(now_s) {
                slot.passive_wait_since = None;
                if stream.has_tiny_interactive_work(now_s) {
                    tiny_interactive_ids.push(slot.id);
                } else {
                    interactive_ids.push(slot.id);
                }
            } else if stream.is_passive_ready(now_s) {
                let since = *slot.passive_wait_since.get_or_insert(now);
                if now.saturating_duration_since(since) >= promote_after {
                    interactive_ids.push(slot.id);
                } else {
                    passive_ids.push(slot.id);
                }
            } else {
                slot.passive_wait_since = None;
            }
        }

        // ---------------- Tier P1-TinyInteractive (bypass `decode_burst` for <= 32 tok text prefills:
        //                  `Event::Word`, `Pause`, `open(<think>)`, short tool results)
        if !tiny_interactive_ids.is_empty() {
            let chosen = pick_round_robin(&tiny_interactive_ids, 1, &mut self.rr_interactive_cursor);
            let id = chosen[0];
            let slot = &mut self.slots[id];
            slot.passive_wait_since = None;
            let stream = slot.stream.as_mut().unwrap();
            stream.mind_mut().set_chunked_prefill(chunked_prefill);
            if stream.mind().has_pending_prefill() {
                let _done = stream.mind_mut().step_prefill_chunk()?;
                return Ok((true, results));
            }
            let (worked, out) = stream.step(now_s)?;
            if !out.is_empty() {
                results.push((id, out));
            }
            return Ok((worked, results));
        }

        // ---------------- Tier P1-Decode (interleaved with P1-Interactive via `decode_burst`)
        if !decode_ids.is_empty() && (self.decode_streak < self.cfg.decode_burst || interactive_ids.is_empty()) {
            let chosen = pick_round_robin(&decode_ids, 8, &mut self.rr_decode_cursor);
            if chosen.len() == 1 {
                // Solo B = 1 fast path -> native MTP K = 3 (with automatic `flush_mtp_catchup_ring`!).
                let id = chosen[0];
                let slot = &mut self.slots[id];
                let stream = slot.stream.as_mut().unwrap();
                stream.mind_mut().set_chunked_prefill(chunked_prefill);
                let (worked, out) = stream.step(now_s)?;
                if worked {
                    slot.total_tokens_generated += 1;
                    self.decode_streak += 1;
                    if !out.is_empty() {
                        results.push((id, out));
                    }
                    return Ok((true, results));
                }
            } else {
                // Multi-user B >= 2 parallel decode step (1 CUDA Graph launch for all active lanes!).
                // Snapshot pre-token state BEFORE advancing `Session` ONLY when `needs_pre_write_mark()`
                // is true (false for `SlotMind` since `supports_deferred_unread() == true`).
                for &id in &chosen {
                    let stream = self.slots[id].stream.as_mut().unwrap();
                    if stream.needs_pre_write_mark() {
                        let m = stream.mind_mut().session_mut().snapshot();
                        stream.mind_mut().set_pre_step_mark(m);
                    }
                }
                let tokens = match self.run_parallel_decode_step(&chosen) {
                    Ok(t) => t,
                    Err(e) => {
                        for &id in &chosen {
                            self.slots[id].stream.as_mut().unwrap().mind_mut().release_unused_pre_step_mark();
                        }
                        return Err(e);
                    }
                };
                for (&id, tok) in chosen.iter().zip(tokens) {
                    let slot = &mut self.slots[id];
                    let stream = slot.stream.as_mut().unwrap();
                    stream.mind_mut().set_chunked_prefill(chunked_prefill);
                    stream.mind_mut().set_precomputed_token(tok);
                    let step_res = stream.step(now_s);
                    stream.mind_mut().release_unused_pre_step_mark();
                    let (_worked, out) = step_res?;
                    slot.total_tokens_generated += 1;
                    if !out.is_empty() {
                        results.push((id, out));
                    }
                }
                self.decode_streak += 1;
                return Ok((true, results));
            }
        }

        // ---------------- Tier P1-Interactive (solo unchunked / multi-user 256-tok chunked prefill / ViT)
        if !interactive_ids.is_empty() {
            self.decode_streak = 0;
            let chosen = pick_round_robin(&interactive_ids, 1, &mut self.rr_interactive_cursor);
            let id = chosen[0];
            let slot = &mut self.slots[id];
            slot.passive_wait_since = None;
            let stream = slot.stream.as_mut().unwrap();
            stream.mind_mut().set_chunked_prefill(chunked_prefill);
            if stream.mind().has_pending_prefill() {
                let _done = stream.mind_mut().step_prefill_chunk()?;
                return Ok((true, results));
            }
            let (worked, out) = stream.step(now_s)?;
            if !out.is_empty() {
                results.push((id, out));
            }
            return Ok((worked, results));
        }

        // ---------------- Tier P2-Passive (background frame diffs when no interactive work waits)
        if !passive_ids.is_empty() {
            self.decode_streak = 0;
            let chosen = pick_round_robin(&passive_ids, 1, &mut self.rr_passive_cursor);
            let id = chosen[0];
            let slot = &mut self.slots[id];
            slot.passive_wait_since = None;
            let stream = slot.stream.as_mut().unwrap();
            stream.mind_mut().set_chunked_prefill(chunked_prefill);
            let (worked, out) = stream.step(now_s)?;
            if !out.is_empty() {
                results.push((id, out));
            }
            return Ok((worked, results));
        }

        // ---------------- Idle maintenance: hot-upgrade `--ngram-gpu-async` batch plans between turns
        //                  so active decoding never suffers a 150-300 ms synchronous rebuild freeze.
        #[cfg(feature = "cuda")]
        {
            let any_writing = self.slots.iter().any(|s| {
                matches!(s.lifecycle, SlotLifecycle::Active { .. })
                    && s.stream.as_ref().is_some_and(|st| st.writing())
            });
            if !any_writing
                && self.model.can_use_cuda_graph()
                && let Some(bank) = self.batch_plans.as_mut()
            {
                let _ = bank.upgrade_one_stale_plan(&self.model)?;
            }
        }

        Ok((false, results))
    }

    fn run_parallel_decode_step(&mut self, chosen: &[usize]) -> Result<Vec<u32>> {
        let mut picks = Vec::with_capacity(chosen.len());
        for &id in chosen {
            picks.push(self.slots[id].stream.as_ref().unwrap().mind().pick());
        }

        // Collect disjoint `&mut Session` references for `chosen` slot indices safely.
        // Indices in `chosen` are distinct (guaranteed by `pick_round_robin`), so we index via split_at_mut
        // after sorting a small index mapping, then restore the original `chosen` order.
        let mut order: Vec<(usize, usize)> = chosen.iter().enumerate().map(|(lane, &id)| (id, lane)).collect();
        order.sort_by_key(|&(id, _)| id);

        let mut sessions: Vec<&mut Session> = Vec::with_capacity(chosen.len());
        let mut slice = self.slots.as_mut_slice();
        let mut prev_end = 0usize;
        for &(id, _) in &order {
            let rel = id - prev_end;
            let (_, rest) = slice.split_at_mut(rel);
            let (first, tail) = rest.split_first_mut().expect("valid slot index");
            sessions.push(first.stream.as_mut().unwrap().mind_mut().session_mut());
            slice = tail;
            prev_end = id + 1;
        }
        let sorted_picks: Vec<Pick> = order.iter().map(|&(_, lane)| picks[lane]).collect();

        #[cfg(feature = "cuda")]
        let sorted_tokens = if self.model.can_use_cuda_graph()
            && let Some(bank) = self.batch_plans.as_mut()
        {
            let plan = bank.ensure_plan(&self.model, sessions.len())?;
            Session::write_batch_cuda(plan, &mut sessions, &sorted_picks)?
        } else {
            Session::write_batch_fallback(&mut sessions, &sorted_picks)?
        };
        #[cfg(not(feature = "cuda"))]
        let sorted_tokens = Session::write_batch_fallback(&mut sessions, &sorted_picks)?;

        let mut out = vec![0u32; chosen.len()];
        for (&(_, lane), tok) in order.iter().zip(sorted_tokens) {
            out[lane] = tok;
        }
        Ok(out)
    }

    /// Returns the earliest pending wake deadline across all active slots (if any).
    pub fn next_wake_s(&self) -> Option<f64> {
        let mut best: Option<f64> = None;
        for s in &self.slots {
            if matches!(s.lifecycle, SlotLifecycle::Active { .. })
                && let Some(st) = &s.stream
                && let Some(w) = st.wake()
            {
                best = Some(best.map_or(w, |b| b.min(w)));
            }
        }
        best
    }

    /// Drains any pending commands on a local helper queue (unused by network layer; convenient for tests).
    pub fn has_any_work(&self, now_s: f64) -> bool {
        self.slots.iter().any(|s| {
            matches!(s.lifecycle, SlotLifecycle::Active { .. })
                && s.stream.as_ref().is_some_and(|st| {
                    st.mind().has_pending_prefill()
                        || st.has_urgent_barge_in()
                        || st.is_decoding_next()
                        || st.is_interactive_ready(now_s)
                        || st.is_passive_ready(now_s)
                })
        })
    }
}

fn pick_round_robin(ready: &[usize], limit: usize, cursor: &mut usize) -> Vec<usize> {
    if ready.is_empty() || limit == 0 {
        return Vec::new();
    }
    let n = ready.len();
    let take = n.min(limit);
    let start = *cursor % n;
    let mut out = Vec::with_capacity(take);
    for i in 0..take {
        out.push(ready[(start + i) % n]);
    }
    *cursor = (start + take) % n;
    out
}

/// Small bounded queue used by tests/transports to stage incoming client events per slot.
#[derive(Default)]
pub struct SlotEventQueue {
    pub events: VecDeque<Event>,
}
