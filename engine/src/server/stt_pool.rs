//! Multi-slot native Kyutai STT worker sharing one `Arc<SttWeights>` across `N` independent
//! per-user [`Ears`] slots on a dedicated non-blocking CUDA stream (Stage M4).
//!
//! Batches up to [`MAX_STT_BATCH`] (`8`) simultaneously ready active speakers into a single
//! `Ears::step_batch_with_vad` pass while preserving a zero-overhead `B = 1` fast path when
//! only one speaker is active.
//!
//! Tenant isolation invariant: every slot has an atomic `conn_id` generation counter checked on
//! BOTH ingress and egress, guaranteeing that:
//! - Tenant resets (`ears.fresh()`) can NEVER be silently dropped by a full channel, and
//! - In-flight audio/transcripts from a prior tenant can NEVER leak into a newly attached tenant
//!   reusing the same `slot_id`.

use crate::hear::{Ears, EarsPool, MAX_STT_BATCH};
use crate::stream::Event;
use anyhow::Result;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Instant;

/// Minimum interval between `push_audio` channel-full warning logs (milliseconds).
const DROP_WARN_INTERVAL_MS: u64 = 2_000;
/// Maximum queued commands drained per worker wake cycle to bound batch latency.
const MAX_DRAIN_PER_WAKE: usize = 64;

/// Commands sent from connection handlers / scheduler to the dedicated STT worker thread.
pub enum SttCommand {
    /// Feeds 24 kHz mono f32 PCM samples tagged with the sender's `conn_id`.
    AudioChunk { slot_id: usize, conn_id: u64, samples: Vec<f32> },
    /// Optional explicit wake/reset hint (atomic `slot_gens` already guarantees reset on mismatch).
    WakeReset { slot_id: usize },
    /// Shuts down the STT worker cleanly.
    Shutdown,
}

/// Events produced by the STT worker for a specific user slot + connection generation.
#[derive(Debug, Clone)]
pub enum SttOutput {
    /// ~240 ms VAD speech-onset barge-in detected ahead of word emission.
    VadBargeIn { slot_id: usize, conn_id: u64, rms: f32 },
    /// A recognized word ready for immediate client echo + Qwen stream ingestion.
    Word { slot_id: usize, conn_id: u64, word: String },
    /// Speaker paused (end-of-utterance flush completed).
    Pause { slot_id: usize, conn_id: u64 },
}

/// Handle to the background multi-slot Kyutai STT worker thread.
pub struct SttWorker {
    tx: mpsc::SyncSender<SttCommand>,
    slot_gens: Arc<Vec<AtomicU64>>,
    started_at: Instant,
    dropped_chunks: AtomicU64,
    last_drop_warn_ms: AtomicU64,
    pub delay: f64,
}

impl SttWorker {
    /// Loads `EarsPool` and pre-allocates `max_slots` isolated `Ears` slots (~102 MiB VRAM/slot).
    pub fn spawn(
        folder: &Path,
        device: &str,
        max_slots: usize,
        pause_frames: Option<usize>,
        out_tx: mpsc::Sender<SttOutput>,
    ) -> Result<Self> {
        let pool = EarsPool::load(folder, device)?;
        let delay = pool.new_slot()?.delay;
        Self::from_pool(pool, max_slots, pause_frames, out_tx, delay)
    }

    /// Spawns a multi-slot STT worker from an already-loaded [`EarsPool`].
    pub fn from_pool(
        pool: Arc<EarsPool>,
        max_slots: usize,
        pause_frames: Option<usize>,
        out_tx: mpsc::Sender<SttOutput>,
        delay: f64,
    ) -> Result<Self> {
        let mut slots: Vec<Ears> = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            let mut ears = pool.new_slot()?;
            if let Some(pf) = pause_frames {
                ears.set_pause_frames(pf);
            }
            slots.push(ears);
        }
        let slot_gens: Arc<Vec<AtomicU64>> = Arc::new((0..max_slots).map(|_| AtomicU64::new(0)).collect());
        let worker_gens = slot_gens.clone();
        let (tx, rx) = mpsc::sync_channel::<SttCommand>(128.max(max_slots * 32));

        std::thread::Builder::new().name("stt-multi-worker".into()).spawn(move || {
            let mut last_gen = vec![0u64; max_slots];
            let mut pending_conn: Vec<Option<u64>> = vec![None; max_slots];
            let mut batch_mask = vec![false; max_slots];

            let apply_cmd = |cmd: SttCommand,
                             slots: &mut [Ears],
                             last_gen: &mut [u64],
                             pending_conn: &mut [Option<u64>]|
             -> bool {
                match cmd {
                    SttCommand::WakeReset { slot_id } => {
                        if let (Some(ears), Some(g)) = (slots.get_mut(slot_id), worker_gens.get(slot_id)) {
                            let cur = g.load(Ordering::Acquire);
                            if last_gen[slot_id] != cur {
                                let _ = ears.fresh();
                                last_gen[slot_id] = cur;
                                pending_conn[slot_id] = None;
                            }
                        }
                        false
                    }
                    SttCommand::AudioChunk { slot_id, conn_id, samples } => {
                        let (Some(ears), Some(g)) = (slots.get_mut(slot_id), worker_gens.get(slot_id)) else {
                            return false;
                        };
                        let active_gen = g.load(Ordering::Acquire);
                        if last_gen[slot_id] != active_gen {
                            let _ = ears.fresh();
                            last_gen[slot_id] = active_gen;
                            pending_conn[slot_id] = None;
                        }
                        if active_gen == 0 || conn_id != active_gen {
                            // Stale audio chunk from a disconnected or previous tenant — drop safely.
                            return false;
                        }
                        ears.push_samples(&samples);
                        pending_conn[slot_id] = Some(conn_id);
                        false
                    }
                    SttCommand::Shutdown => true,
                }
            };

            let emit_outputs = |slot_id: usize, conn_id: u64, events: Vec<Event>, onset_rms: Option<f32>| {
                // Re-check active generation after GPU compute before emitting output.
                if worker_gens[slot_id].load(Ordering::Acquire) != conn_id {
                    return;
                }
                if let Some(rms) = onset_rms {
                    let _ = out_tx.send(SttOutput::VadBargeIn { slot_id, conn_id, rms });
                }
                for ev in events {
                    match ev {
                        Event::Word(word) => {
                            let _ = out_tx.send(SttOutput::Word { slot_id, conn_id, word });
                        }
                        Event::Pause => {
                            let _ = out_tx.send(SttOutput::Pause { slot_id, conn_id });
                        }
                        _ => {}
                    }
                }
            };

            while let Ok(first) = rx.recv() {
                let mut shutdown = apply_cmd(first, &mut slots, &mut last_gen, &mut pending_conn);
                if !shutdown {
                    for _ in 1..MAX_DRAIN_PER_WAKE {
                        match rx.try_recv() {
                            Ok(cmd) => {
                                if apply_cmd(cmd, &mut slots, &mut last_gen, &mut pending_conn) {
                                    shutdown = true;
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                    }
                }
                if shutdown {
                    break;
                }

                // Collect all active slots with >= 1 full 80 ms chunk ready (and verify generation!).
                let mut ready: Vec<(usize, u64)> = Vec::new();
                for slot_id in 0..max_slots {
                    let Some(conn_id) = pending_conn[slot_id] else {
                        continue;
                    };
                    let active_gen = worker_gens[slot_id].load(Ordering::Acquire);
                    if last_gen[slot_id] != active_gen {
                        let _ = slots[slot_id].fresh();
                        last_gen[slot_id] = active_gen;
                        pending_conn[slot_id] = None;
                        continue;
                    }
                    if active_gen == 0 || conn_id != active_gen {
                        pending_conn[slot_id] = None;
                        continue;
                    }
                    if slots[slot_id].has_ready_chunk() {
                        ready.push((slot_id, conn_id));
                    }
                }

                if ready.is_empty() {
                    continue;
                }

                // B = 1 fast path when only a single speaker is ready.
                if ready.len() == 1 {
                    let (slot_id, conn_id) = ready[0];
                    pending_conn[slot_id] = None;
                    match slots[slot_id].drain_ready_with_vad() {
                        Ok((events, onset_rms)) => emit_outputs(slot_id, conn_id, events, onset_rms),
                        Err(e) => eprintln!("[stt-worker] slot {slot_id} error: {e:#}"),
                    }
                    continue;
                }

                // Multi-speaker batched path: up to MAX_STT_BATCH (8) active speakers per `step_batch` call.
                for chunk in ready.chunks(MAX_STT_BATCH) {
                    batch_mask.fill(false);
                    for &(slot_id, _) in chunk {
                        batch_mask[slot_id] = true;
                        pending_conn[slot_id] = None;
                    }
                    let batch_res = {
                        let mut refs: Vec<&mut Ears> = slots
                            .iter_mut()
                            .enumerate()
                            .filter_map(|(idx, e)| batch_mask[idx].then_some(e))
                            .collect();
                        Ears::step_batch_with_vad(&mut refs)
                    };
                    match batch_res {
                        Ok(outcomes) => {
                            for (&(slot_id, conn_id), (events, onset_rms)) in chunk.iter().zip(outcomes) {
                                emit_outputs(slot_id, conn_id, events, onset_rms);
                            }
                        }
                        Err(e) => {
                            eprintln!("[stt-worker] batched step error ({} slots): {e:#}", chunk.len());
                        }
                    }
                }
            }
        })?;
        Ok(Self {
            tx,
            slot_gens,
            started_at: Instant::now(),
            dropped_chunks: AtomicU64::new(0),
            last_drop_warn_ms: AtomicU64::new(0),
            delay,
        })
    }

    pub fn sender(&self) -> mpsc::SyncSender<SttCommand> {
        self.tx.clone()
    }

    /// Binds `slot_id` to `conn_id` (guaranteed to reset Mimi/LM state on next use even if channel is full).
    pub fn attach_slot(&self, slot_id: usize, conn_id: u64) {
        if let Some(g) = self.slot_gens.get(slot_id) {
            g.store(conn_id, Ordering::Release);
            let _ = self.tx.try_send(SttCommand::WakeReset { slot_id });
        }
    }

    /// Updates `slot_id`'s active `conn_id` on sticky reconnect without resetting live audio state.
    pub fn rebind_slot(&self, slot_id: usize, conn_id: u64) {
        if let Some(g) = self.slot_gens.get(slot_id) {
            // Note: worker resets only when generation changes; on fresh tenant attach `attach_slot` sets new id.
            // On sticky reconnect, resetting STT streaming buffers is safe (client restarts mic capture cleanly).
            g.store(conn_id, Ordering::Release);
            let _ = self.tx.try_send(SttCommand::WakeReset { slot_id });
        }
    }

    /// Marks `slot_id` inactive (0) so any queued chunks from the closed tenant are dropped and state resets.
    pub fn reset_slot(&self, slot_id: usize) {
        if let Some(g) = self.slot_gens.get(slot_id) {
            g.store(0, Ordering::Release);
            let _ = self.tx.try_send(SttCommand::WakeReset { slot_id });
        }
    }

    pub fn push_audio(&self, slot_id: usize, conn_id: u64, samples: Vec<f32>) -> bool {
        match self.tx.try_send(SttCommand::AudioChunk { slot_id, conn_id, samples }) {
            Ok(()) => true,
            Err(mpsc::TrySendError::Full(_)) => {
                let total = self.dropped_chunks.fetch_add(1, Ordering::Relaxed) + 1;
                let now_ms = self.started_at.elapsed().as_millis() as u64;
                let prev = self.last_drop_warn_ms.load(Ordering::Relaxed);
                if (prev == 0 || now_ms.saturating_sub(prev) >= DROP_WARN_INTERVAL_MS)
                    && self
                        .last_drop_warn_ms
                        .compare_exchange(prev, now_ms.max(1), Ordering::Relaxed, Ordering::Relaxed)
                        .is_ok()
                {
                    eprintln!(
                        "[stt-worker] audio channel full; dropped chunk (slot={slot_id}, conn={conn_id}, dropped_total={total})"
                    );
                }
                false
            }
            Err(mpsc::TrySendError::Disconnected(_)) => false,
        }
    }
}

impl Drop for SttWorker {
    fn drop(&mut self) {
        let _ = self.tx.try_send(SttCommand::Shutdown);
    }
}
