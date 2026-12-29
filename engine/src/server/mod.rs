//! Multi-user parallel inference server runtime (Stages M3–M5):
//!
//! - `scheduler`: Pre-allocated BF16 slot pool (`--max-slots 6..8`), `SlotMind` with `256`-token
//!   chunked prefill, 2-tier P0/P1/P2 priority scheduler with `K_interleave = 8`, adaptive
//!   `B = 1` MTP ↔ `B ∈ {2, 4, 8}` CUDA Graph batching, and `0.33 ms` tenant zeroization.
//! - `stt_pool`: Multi-slot native Kyutai STT sharing one `Arc<SttWeights>` on a dedicated
//!   non-blocking CUDA stream with silent-mic short-circuiting.
//! - `auth`, `ws`, `heartbeat` (gated on `--features server`): Offline Ed25519 JWT verifier,
//!   TLS 1.3 WSS `/v1/stream` carrying exact `engine::wire` binary packets, `30 s` sticky
//!   reconnect grace window, and `5 s` Control Plane heartbeats.

pub mod scheduler;
pub mod stt_pool;

#[cfg(feature = "server")]
pub mod auth;
#[cfg(feature = "server")]
pub mod heartbeat;
#[cfg(feature = "server")]
pub mod ws;
