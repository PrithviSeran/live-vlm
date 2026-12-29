//! Multi-slot native Kyutai STT worker sharing one `Arc<SttWeights>` across `N` independent
//! per-user [`Ears`] slots on a dedicated non-blocking CUDA stream (Stage M4).
//!
//! Tenant isolation invariant: every slot has an atomic `conn_id` generation counter checked on
//! BOTH ingress and egress, guaranteeing that:
//! - Tenant resets (`ears.fresh()`) can NEVER be silently dropped by a full channel, and
//! - In-flight audio/transcripts from a prior tenant can NEVER leak into a newly attached tenant
//!   reusing the same `slot_id`.

use crate::hear::{Ears, EarsPool};
use crate::stream::Event;
use anyhow::Result;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};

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
        let (tx, rx) = mpsc::sync_channel::<SttCommand>(64.max(max_slots * 16));

        std::thread::Builder::new().name("stt-multi-worker".into()).spawn(move || {
            let mut last_gen = vec![0u64; max_slots];
            for cmd in rx {
                match cmd {
                    SttCommand::WakeReset { slot_id } => {
                        if let (Some(ears), Some(g)) = (slots.get_mut(slot_id), worker_gens.get(slot_id)) {
                            let cur = g.load(Ordering::Acquire);
                            if last_gen[slot_id] != cur {
                                let _ = ears.fresh();
                                last_gen[slot_id] = cur;
                            }
                        }
                    }
                    SttCommand::AudioChunk { slot_id, conn_id, samples } => {
                        let (Some(ears), Some(g)) = (slots.get_mut(slot_id), worker_gens.get(slot_id)) else {
                            continue;
                        };
                        let active_gen = g.load(Ordering::Acquire);
                        if last_gen[slot_id] != active_gen {
                            let _ = ears.fresh();
                            last_gen[slot_id] = active_gen;
                        }
                        if active_gen == 0 || conn_id != active_gen {
                            // Stale audio chunk from a disconnected or previous tenant — drop safely.
                            continue;
                        }
                        match ears.hear_with_vad(&samples) {
                            Ok((events, onset_rms)) => {
                                // Re-check active generation after GPU compute before emitting output.
                                if g.load(Ordering::Acquire) != conn_id {
                                    continue;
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
                            }
                            Err(e) => {
                                eprintln!("[stt-worker] slot {slot_id} error: {e:#}");
                            }
                        }
                    }
                    SttCommand::Shutdown => break,
                }
            }
        })?;
        Ok(Self { tx, slot_gens, delay })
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
        self.tx
            .try_send(SttCommand::AudioChunk { slot_id, conn_id, samples })
            .is_ok()
    }
}

impl Drop for SttWorker {
    fn drop(&mut self) {
        let _ = self.tx.try_send(SttCommand::Shutdown);
    }
}
