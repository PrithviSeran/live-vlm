//! Apple Silicon MLX backend for Qwen4-35B-A3B behind the `Mind` + `Given` traits.
//!
//! See `MLX Mac mini backend design.md` in the repository root for architecture, memory budgets, and gates.

pub mod ffi;
pub mod model;
pub mod vision;
pub mod weights;

use crate::behave::Given;
use crate::config::Config;
use crate::mlx::ffi::{Array, DType};
use crate::mlx::model::{MlxBaseState, MlxModel, MlxSnapshotRing, MlxState, MlxStateSnapshot};
use crate::mlx::vision::{MlxEncoded, MlxVision};
use crate::mlx::weights::MlxWeights;
use crate::model::{Positions, text_positions};
use crate::session::Pick;
use crate::stream::{Mind, Part};
use crate::vision::{Image, some_positions};
use anyhow::{Context, Result, ensure};
use std::path::Path;
use std::sync::Arc;

/// Configures MLX's allocator cache and memory ceiling so Qwen4 MLX coexists cleanly with
/// Kyutai streaming ASR (`moshi` on Candle Metal), Kyutai Pocket TTS MLX, and macOS WindowServer.
pub fn configure_memory_limits() -> Result<(usize, usize)> {
    ffi::init_runtime();
    let total_ram = physical_memory_bytes().unwrap_or(16 * 1024 * 1024 * 1024);
    // Reserve headroom for macOS + WindowServer + moshi (~1.5 GB) + Kyutai Pocket TTS (~0.5 GB).
    let reserve = if total_ram >= 48 * 1024 * 1024 * 1024 {
        12 * 1024 * 1024 * 1024
    } else {
        total_ram / 4
    };
    let mem_limit = total_ram.saturating_sub(reserve);
    let cache_limit = if total_ram >= 48 * 1024 * 1024 * 1024 {
        2 * 1024 * 1024 * 1024
    } else {
        512 * 1024 * 1024
    };
    ffi::set_memory_limit(mem_limit)?;
    ffi::set_cache_limit(cache_limit)?;
    Ok((mem_limit, cache_limit))
}

fn physical_memory_bytes() -> Option<usize> {
    let out = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()?.trim().parse::<usize>().ok()
}

// ---------------------------------------------------------------- MlxMind

#[derive(Clone)]
struct LiveMeta {
    position: u32,
    last: Option<Array>,
    unread: Option<u32>,
    random: u64,
}

/// Complete open-session Qwen4 MLX backend implementing `Mind` + `Given`.
pub struct MlxMind {
    model: Arc<MlxModel>,
    vision: Arc<MlxVision>,
    image_token: u32,
    pub pick: Pick,
    state: MlxState,
    position: u32,
    last: Option<Array>,
    unread: Option<u32>,
    random: u64,
    snapshots: MlxSnapshotRing<LiveMeta>,
    base: Option<(MlxBaseState, LiveMeta)>,
    episode: Option<(MlxStateSnapshot, LiveMeta)>,
}

impl MlxMind {
    /// Loads a checkpoint directory once into shared `(Config, Arc<MlxModel>, Arc<MlxVision>)`.
    pub fn load_shared(dir: &Path, dtype: DType) -> Result<(Config, Arc<MlxModel>, Arc<MlxVision>)> {
        let _ = configure_memory_limits();
        let config = Config::load(dir)?;
        let weights = MlxWeights::open(dir, dtype)?;
        let model = Arc::new(MlxModel::load(&config, &weights)?);
        let vision = Arc::new(MlxVision::load(&config, &weights)?);
        Ok((config, model, vision))
    }

    pub fn from_loaded(
        model: Arc<MlxModel>,
        vision: Arc<MlxVision>,
        image_token: u32,
        pick: Pick,
        seed: u64,
    ) -> Result<Self> {
        let state = model.start()?;
        Ok(Self {
            model,
            vision,
            image_token,
            pick,
            state,
            position: 0,
            last: None,
            unread: None,
            random: seed,
            snapshots: MlxSnapshotRing::new(8),
            base: None,
            episode: None,
        })
    }

    fn capture_meta(&self) -> Result<LiveMeta> {
        Ok(LiveMeta {
            position: self.position,
            last: self.last.as_ref().map(|a| a.deep_copy()).transpose()?,
            unread: self.unread,
            random: self.random,
        })
    }

    fn apply_meta(&mut self, meta: &LiveMeta) -> Result<()> {
        self.position = meta.position;
        self.last = meta.last.as_ref().map(|a| a.deep_copy()).transpose()?;
        self.unread = meta.unread;
        self.random = meta.random;
        Ok(())
    }

    fn flush_unread(&mut self) -> Result<()> {
        if self.unread.is_some() {
            self.read(&[])?;
        }
        Ok(())
    }

    fn next_logits(&mut self) -> Result<Array> {
        self.flush_unread()?;
        let last = self.last.as_ref().context("nothing has been read yet")?;
        self.model.logits(last)?.squeeze(0)
    }

    pub fn state_values_f32(&self) -> Result<Vec<Vec<f32>>> {
        let mut v = self.state.values_f32()?;
        if let Some(last) = &self.last {
            v.push(last.to_vec_f32()?);
        }
        let unread = self.unread.unwrap_or(u32::MAX);
        v.push(vec![self.position as f32, unread as f32, self.random as u32 as f32, (self.random >> 32) as u32 as f32]);
        Ok(v)
    }
}

impl Mind for MlxMind {
    type Mark = u64;
    type Picture = MlxEncoded;

    fn encode(&mut self, image: &Image, squares: &[usize]) -> Result<MlxEncoded> {
        let enc = self.vision.encode_image(image, Some(squares))?;
        ffi::async_eval_all(&[&enc.tokens])?;
        Ok(enc)
    }

    fn encode_full(&mut self, image: &Image) -> Result<MlxEncoded> {
        let enc = self.vision.encode_image(image, None)?;
        ffi::async_eval_all(&[&enc.tokens])?;
        Ok(enc)
    }

    fn sync_picture(&self, picture: &MlxEncoded) -> Result<()> {
        picture.tokens.eval()?;
        ffi::synchronize()
    }

    fn read(&mut self, parts: &[Part<MlxEncoded>]) -> Result<()> {
        let mut ids: Vec<u32> = Vec::new();
        let mut pos: Positions = Default::default();
        let mut embeds: Vec<Array> = Vec::new();
        let mut at = self.position;

        if let Some(tok) = self.unread {
            ids.push(tok);
            embeds.push(self.model.embed(&[tok])?);
            let p = text_positions(at, 1);
            (0..3).for_each(|a| pos[a].extend(&p[a]));
            at += 1;
        }

        for part in parts {
            let add = match part {
                Part::Text(t) if t.is_empty() => continue,
                Part::Text(t) => {
                    ids.extend(t);
                    embeds.push(self.model.embed(t)?);
                    let p = text_positions(at, t.len());
                    at += t.len() as u32;
                    p
                }
                Part::Picture(e) => {
                    let all: Vec<usize>;
                    let tokens = match &e.only {
                        Some(only) => only.as_slice(),
                        None => {
                            all = (0..e.rows * e.cols).collect();
                            &all
                        }
                    };
                    let n = tokens.len();
                    ensure!(
                        e.tokens.dim(0) as usize == n && tokens.iter().all(|&t| t < e.rows * e.cols),
                        "image has the wrong number of tokens (got {}, expected {n})",
                        e.tokens.dim(0)
                    );
                    ids.extend(std::iter::repeat_n(self.image_token, n));
                    embeds.push(e.tokens.clone());
                    let (p, after) = some_positions(at, e.rows, e.cols, tokens);
                    at = after;
                    p
                }
            };
            (0..3).for_each(|a| pos[a].extend(&add[a]));
        }

        if ids.is_empty() {
            return Ok(());
        }

        let refs: Vec<&Array> = embeds.iter().collect();
        let x = Array::concat(&refs, 0)?;
        let h = self.model.read(&x, &ids, &pos, &mut self.state, None)?;
        let last = h.narrow(0, (ids.len() - 1) as i32, 1)?.deep_copy()?;
        self.state.async_eval_with(&[&last])?;
        self.last = Some(last);
        self.position = at;
        self.unread = None;
        Ok(())
    }

    fn write(&mut self) -> Result<u32> {
        let logits = self.next_logits()?;
        let token = match self.pick {
            Pick::Best => logits.astype(DType::Float32)?.argmax_axis(0, false)?.item_u32()?,
            Pick::Random { temperature, top_p } => {
                let scores = logits.to_vec_f32()?;
                choose(&scores, temperature, top_p, random(&mut self.random))
            }
        };
        self.unread = Some(token);
        Ok(token)
    }

    fn chance(&mut self, token: u32) -> Result<f32> {
        let logits = self.next_logits()?;
        let probs = logits.astype(DType::Float32)?.softmax_axis(0, true)?;
        probs.narrow(0, token as i32, 1)?.squeeze(0)?.item_f32()
    }

    fn mark(&mut self) -> u64 {
        let meta = self.capture_meta().expect("MlxMind::capture_meta failed");
        self.snapshots.push(&self.state, meta).expect("MlxMind::mark failed")
    }

    fn back(&mut self, to: u64) -> Result<()> {
        let meta = self.snapshots.restore(to, &mut self.state)?;
        self.apply_meta(&meta)
    }

    fn context_tokens(&self) -> usize {
        self.state.tokens + self.unread.is_some() as usize
    }

    fn episode_tokens(&self) -> usize {
        self.episode.as_ref().map_or_else(
            || self.base.as_ref().map_or(0, |(b, m)| b.snap.tokens + m.unread.is_some() as usize),
            |(s, m)| s.tokens + m.unread.is_some() as usize,
        )
    }

    fn set_base(&mut self) -> Result<()> {
        self.flush_unread()?;
        let base_state = self.state.save_base()?;
        let meta = self.capture_meta()?;
        self.episode = Some((base_state.snap.clone(), meta.clone()));
        self.base = Some((base_state, meta));
        Ok(())
    }

    fn restart(&mut self) -> Result<()> {
        let (base_state, meta) = self.base.clone().context("no starting point was set")?;
        self.state.restore_base(&base_state)?;
        self.apply_meta(&meta)?;
        self.episode = Some((base_state.snap, meta));
        self.snapshots.clear();
        Ok(())
    }

    fn set_episode(&mut self) -> Result<()> {
        self.flush_unread()?;
        self.snapshots.clear();
        let snap = self.state.snapshot()?;
        let meta = self.capture_meta()?;
        self.episode = Some((snap, meta));
        Ok(())
    }

    fn restart_episode(&mut self) -> Result<()> {
        if let Some((snap, meta)) = self.episode.clone() {
            self.state.restore(&snap)?;
            self.apply_meta(&meta)?;
            self.snapshots.clear();
            Ok(())
        } else {
            self.restart()
        }
    }
}

impl Given for MlxMind {
    fn given(&mut self, token: u32) -> Result<()> {
        self.flush_unread()?;
        self.unread = Some(token);
        Ok(())
    }

    fn keep(&self, whole: MlxEncoded, squares: &[usize]) -> Result<MlxEncoded> {
        let rows: Vec<u32> = squares.iter().map(|&s| s as u32).collect();
        let idx = Array::from_slice_u32(&rows, &[rows.len() as i32])?;
        Ok(MlxEncoded {
            tokens: whole.tokens.take_axis(&idx, 0)?,
            only: Some(squares.to_vec()),
            ..whole
        })
    }
}

// Exact SplitMix64 + nucleus sampler matching `session.rs:367-395`.
fn random(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

fn choose(scores: &[f32], temperature: f32, top_p: f32, r: f32) -> u32 {
    let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<(u32, f32)> = scores
        .iter()
        .enumerate()
        .map(|(i, s)| (i as u32, ((s - best) / temperature).exp()))
        .collect();
    p.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let total: f32 = p.iter().map(|x| x.1).sum();
    let (mut kept, mut n) = (0.0, 0);
    while n < p.len() && (n == 0 || kept < top_p * total) {
        kept += p[n].1;
        n += 1;
    }
    let mut left = r * kept;
    for &(id, w) in &p[..n] {
        left -= w;
        if left < 0.0 {
            return id;
        }
    }
    p[n - 1].0
}
