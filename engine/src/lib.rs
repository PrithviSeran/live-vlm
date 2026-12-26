//! A streaming inference engine for Qwen4. See `Engine design.md` in the parent folder.

pub mod action;
pub mod behave;
pub mod hear;
pub mod meter;
pub mod chat;
pub mod config;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "mlx")]
pub mod mlx;
pub mod model;
pub mod nn;
pub mod ops;
pub mod patches;
pub mod prompt;
pub mod recorder;
pub mod session;
pub mod speak;
pub mod standin;
pub mod stream;
pub mod tokenizer;
pub mod tts;
pub mod vision;
pub mod weights;
pub mod wire;
