//! Native Qwen4 MTP (`K <= 7`, default `K = 4`) speculative decoding, single-pass `V = K + 1` CUDA Graph verify,
//! zero-weight-read GDN prefix-commit rollback, and incremental deferred snapshot materialization (Stage P2.6B).

use super::graph::{
    AttentionSpec, CUBLAS_WORKSPACE_BYTES, CublasHandle, CudaGraphExec, CudaRawStream, DecodePlanSpec, DecodeStepParams,
    HOST_NGRAM_OFFSET, MixerPtrs, MoeSpec, NgramGpuPtrs, PinnedDecodeModel, PinnedHostBuf, ScratchArena, SmPtrs,
    StreamMixSpec, pin_attn, pin_moe, pin_sm, tensor_dev_ptr,
};
use super::state::{CudaSnapshotPool, CudaState};
use super::{check_cuda, memcpy_d2d_async, memcpy_d2h_sync, memcpy_h2d_async, set_device, stream_ptr};
use anyhow::{Result, ensure};
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use candle_core::{CudaDevice, DType, Tensor};
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

const MTP_MAX_V: usize = 8;

fn mtp_profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ENGINE_MTP_PROFILE").as_deref() == Ok("1"))
}

/// Lossless FR-Spec top-K shortlist size for the MTP draft `lm_head` only (`verify_exec` always runs
/// on the full exact `vocab`!). Qwen4's BPE vocab is ordered by merge frequency, so the first
/// `32768` token IDs cover >99% of drafted tokens while cutting draft `lm_head` bandwidth 7.8x.
/// Controlled via `ENGINE_MTP_SHORTLIST` (`=32768` default when `vocab > 65536`, `=0` to disable).
fn mtp_shortlist_vocab(vocab: usize, override_limit: Option<usize>) -> usize {
    if let Some(limit) = override_limit {
        return if limit == 0 || limit >= vocab { vocab } else { limit };
    }
    match std::env::var("ENGINE_MTP_SHORTLIST") {
        Ok(raw) => {
            let trimmed = raw.trim().to_ascii_lowercase();
            if trimmed == "0" || trimmed == "off" || trimmed == "false" {
                vocab
            } else if let Ok(n) = trimmed.parse::<usize>()
                && n > 0
            {
                n.min(vocab)
            } else if vocab > 65536 {
                32768.min(vocab)
            } else {
                vocab
            }
        }
        Err(_) => {
            if vocab > 65536 {
                32768.min(vocab)
            } else {
                vocab
            }
        }
    }
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct MtpDraftParams {
    base_pos: [u32; 3],
    base_past_len: i32,
    last2: [u32; 2],
}
const DRAFT_PARAMS_LAST2_OFFSET: u64 = 16;

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct MtpVerifyParams {
    tokens: [u32; MTP_MAX_V],
    base_pos: [u32; 3],
    past_len: i32,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct MtpCatchupParams {
    token_id: u32,
    pos: [u32; 3],
    past_len: i32,
    h_src_row: i32,
}

pub struct MtpPlanSpec {
    pub pre_fc_norm_emb_scale: Tensor,
    pub pre_fc_norm_hid_scale: Tensor,
    pub fc_embedding_w: Tensor,
    pub fc_hidden_w: Tensor,
    pub mix_in: StreamMixSpec,
    pub attn: AttentionSpec,
    pub kv_sk_proj: Tensor,
    pub moe_in: StreamMixSpec,
    pub moe: MoeSpec,
    pub last_mix: StreamMixSpec,
    pub eps: f64,
}

pub struct SpecBatchResult {
    /// `accepted + 1` verified tokens `[t_out_0, ..., t_out_accepted]`.
    pub tokens: Vec<u32>,
    /// The `K` drafted tokens `[d_1, ..., d_K]`.
    pub draft_tokens: Vec<u32>,
    /// Number of drafted tokens accepted (`0..=K`).
    pub accepted: usize,
    pub base_kv_len: usize,
    pub base_pos: u32,
}

enum MtpExecGraph {
    Separate { draft: CudaGraphExec, verify: CudaGraphExec },
    Fused(CudaGraphExec),
}

pub struct CudaMtpPlan {
    dev: CudaDevice,
    dtype: DType,
    k_draft: usize,
    v_tokens: usize,
    draft_vocab: usize,
    hidden: usize,
    hc_count: usize,
    ngram_in: usize,
    has_ngram: bool,
    attn_tail_bytes: usize,
    total_fixed_bytes: usize,
    active_buf_addr: u64,
    k_slab_addr: u64,
    v_slab_addr: u64,
    idx_slab_addr: u64,
    mtp_k_slab_addr: u64,
    mtp_v_slab_addr: u64,
    mtp_idx_slab_addr: u64,

    // Offsets & geometry for zero-weight-read commit_range
    num_rec: usize,
    num_attn: usize,
    rec_heads: usize,
    rec_kd: usize,
    rec_vd: usize,
    rec_conv_keep: usize,
    rec_qkv_dim: usize,
    ngram_keep: usize,
    ngram_conv_offset: u64,
    last_hidden_offset: u64,
    pending_h_offset: u64,
    mtp_tail_offset: u64,
    attn_group: usize,
    attn_tail_stride: usize,
    d_rec_mem_offsets: CudaSlice<u64>,
    d_rec_conv_offsets: CudaSlice<u64>,
    d_attn_tail_offsets: CudaSlice<u64>,

    // Handles dropped before GPU scratch/weights (after Drop::drop syncs the stream).
    exec: MtpExecGraph,
    catchup_exec: CudaGraphExec,
    _cublas: CublasHandle,
    host_draft: PinnedHostBuf,
    host_toks_out: PinnedHostBuf,
    host_verify: PinnedHostBuf,
    host_verify_bytes: usize,
    host_catchup: PinnedHostBuf,
    host_catchup_slot_bytes: usize,

    // Device parameter & contiguous [draft_toks[0..v_tokens], target_toks[0..v_tokens]] output buffer
    d_draft_params: CudaSlice<u8>,
    d_fused_toks: CudaSlice<u32>,
    d_verify_params: CudaSlice<u8>,
    d_verify_ngram_rows: CudaSlice<u8>,
    d_catchup_params: CudaSlice<u8>,

    // Backup / rollback / commit scratch
    verify_backup: CudaSlice<u8>,
    materialize_scratch: CudaSlice<u8>,
    d_mtp_tail_per_step: CudaSlice<u8>,
    d_commit_gdn_steps: CudaSlice<f32>,
    d_commit_gdn_qkv: CudaSlice<u8>,
    d_commit_ngram_cin: CudaSlice<u8>,
    d_commit_attn_sk_cs: CudaSlice<u8>,
    d_commit_last_hidden: CudaSlice<u8>,
    d_commit_pending_h: CudaSlice<u8>,

    // Kept alive for the lifetime of the captured graphs
    ngram_buf: Vec<u8>,
    _arena: ScratchArena,
    _keep_alive: Vec<Tensor>,
    _keep_ngram_gpu: Vec<NgramGpuPtrs>,
}

// Exclusive ownership of CUDA graph/cuBLAS handles and pinned memory; `set_device` is called before every use.
unsafe impl Send for CudaMtpPlan {}

impl Drop for CudaMtpPlan {
    fn drop(&mut self) {
        let _ = set_device(&self.dev);
        let _ = self.dev.cuda_stream().synchronize();
    }
}

impl CudaMtpPlan {
    pub fn has_ngram_gpu(&self) -> bool {
        !self._keep_ngram_gpu.is_empty()
    }

    pub fn draft_vocab(&self) -> usize {
        self.draft_vocab
    }

    pub fn matches_state(&self, cs: &CudaState, k_draft: usize) -> bool {
        if self.k_draft != k_draft || !cs.layout.has_mtp {
            return false;
        }
        let stream = cs.dev.cuda_stream();
        let (act, _) = cs.active_buf.device_ptr(&stream);
        let slabs = cs.slabs.lock().unwrap_or_else(|e| e.into_inner());
        let (k, _) = slabs.k_slab.device_ptr(&stream);
        let (v, _) = slabs.v_slab.device_ptr(&stream);
        let (i, _) = slabs.index_slab.device_ptr(&stream);
        let (Some(mk), Some(mv), Some(mi)) = (&slabs.mtp_k_slab, &slabs.mtp_v_slab, &slabs.mtp_index_slab) else {
            return false;
        };
        act == self.active_buf_addr
            && k == self.k_slab_addr
            && v == self.v_slab_addr
            && i == self.idx_slab_addr
            && mk.device_ptr(&stream).0 == self.mtp_k_slab_addr
            && mv.device_ptr(&stream).0 == self.mtp_v_slab_addr
            && mi.device_ptr(&stream).0 == self.mtp_idx_slab_addr
    }

    pub fn build(spec: &DecodePlanSpec, mtp: &MtpPlanSpec, cs: &mut CudaState, k_draft: usize) -> Result<Self> {
        Self::build_with_shortlist(spec, mtp, cs, k_draft, None)
    }

    /// Builds a `CudaMtpPlan` with an explicit optional draft `lm_head` shortlist override
    /// (`Some(0)` forces full `vocab`, `Some(n)` clamps draft `lm_head` to `[hidden, min(n, vocab)]`,
    /// `None` uses `ENGINE_MTP_SHORTLIST` / auto `32768` when `vocab > 65536`).
    pub fn build_with_shortlist(
        spec: &DecodePlanSpec,
        mtp: &MtpPlanSpec,
        cs: &mut CudaState,
        k_draft: usize,
        shortlist_override: Option<usize>,
    ) -> Result<Self> {
        ensure!((1..MTP_MAX_V).contains(&k_draft), "k_draft must be in 1..{}", MTP_MAX_V);
        ensure!(cs.layout.has_mtp, "CudaState was built without MTP slabs");
        let v_tokens = k_draft + 1;
        let dev = cs.dev.clone();
        set_device(&dev)?;
        let dtype = spec.dtype;
        ensure!(matches!(dtype, DType::F32 | DType::BF16), "CudaMtpPlan supports F32/BF16");
        let dtype_bytes = dtype.size_in_bytes();
        let (hidden, hc_count, vocab, rotary) = (spec.hidden, spec.hc_count, spec.vocab_size, spec.rotary);
        let draft_vocab = mtp_shortlist_vocab(vocab, shortlist_override);
        let wide = hidden * hc_count;
        let ngram_keep = cs.layout.ngram_shape.map_or(0, |(h, _)| h);

        ensure!(cs.layout.rec_conv_keep <= 8, "rec_conv_keep {} > 8", cs.layout.rec_conv_keep);
        ensure!(cs.layout.rec_kd <= 128, "rec_kd {} > 128", cs.layout.rec_kd);
        ensure!(cs.layout.attn_dim <= 256 && cs.layout.attn_search_dim <= 256, "attn dim/search_dim > 256");
        ensure!(ngram_keep <= 16, "ngram_keep {} > 16", ngram_keep);

        let pending_h_offset = cs.layout.pending_h_offset.ok_or_else(|| anyhow::anyhow!("missing pending_h_offset"))? as u64;
        let mtp_tail_offset = cs.layout.mtp_tail_offset.ok_or_else(|| anyhow::anyhow!("missing mtp_tail_offset"))? as u64;
        let last_hidden_offset = cs.layout.last_hidden_offset as u64;
        let ngram_conv_offset = cs.layout.ngram_conv_offset.map_or(u64::MAX, |o| o as u64);

        // Pin target model + MTP weights
        let mut pinned = PinnedDecodeModel::pin(spec, &dev, cs.layout.cap)?;
        let mut pin = |t: &Tensor, dt: DType| -> Result<u64> {
            let (kept, ptr) = tensor_dev_ptr(t, dt, &dev)?;
            pinned.keep_alive.push(kept);
            Ok(ptr)
        };
        let mtp_emb_scale_p = pin(&mtp.pre_fc_norm_emb_scale, DType::F32)?;
        let mtp_hid_scale_p = pin(&mtp.pre_fc_norm_hid_scale, DType::F32)?;
        let mtp_fc_emb_p = pin(&mtp.fc_embedding_w, dtype)?;
        let mtp_fc_hid_p = pin(&mtp.fc_hidden_w, dtype)?;
        let mtp_kv_sk_cols = 2 * mtp.attn.kv_heads * mtp.attn.dim + mtp.attn.search_dim;
        ensure!(
            mtp.kv_sk_proj.dims() == [mtp_kv_sk_cols, hidden],
            "MTP kv_sk_proj shape mismatch: {:?} vs [{mtp_kv_sk_cols}, {hidden}]",
            mtp.kv_sk_proj.dims()
        );
        let mtp_kv_sk_p = pin(&mtp.kv_sk_proj, dtype)?;
        let mtp_mix_in = pin_sm(&mtp.mix_in, dtype, &dev, &mut pinned.keep_alive)?;
        let mtp_attn = pin_attn(&mtp.attn, 0, dtype, &dev, &mut pinned.keep_alive)?;
        let mtp_moe_in = pin_sm(&mtp.moe_in, dtype, &dev, &mut pinned.keep_alive)?;
        let mtp_moe = pin_moe(&mtp.moe, dtype, &dev, &mut pinned.keep_alive)?;
        let mtp_last_sm = pin_sm(&mtp.last_mix, dtype, &dev, &mut pinned.keep_alive)?;
        // Optional lossless FR-Spec shortlist for draft `lm_head` (`[hidden, draft_vocab]` contiguous slice).
        let draft_lm_head_p = if draft_vocab < vocab {
            let shortlist_w = spec.lm_head_w.narrow(1, 0, draft_vocab)?.contiguous()?;
            let (kept, ptr) = tensor_dev_ptr(&shortlist_w, dtype, &dev)?;
            pinned.keep_alive.push(kept);
            ptr
        } else {
            pinned.lm_head_p
        };

        let m = &pinned.max;
        let max_lowrank = m.lowrank.max(mtp.mix_in.lowrank).max(mtp.moe_in.lowrank).max(mtp.last_mix.lowrank);
        let max_attn_proj = m.attn_proj.max(mtp_attn.proj_cols());
        let max_attn_q = m.attn_q.max(mtp.attn.heads * mtp.attn.dim);
        let max_attn_sq = m.attn_sq.max(mtp.attn.search_heads * mtp.attn.search_dim);
        let max_attn_heads = m.attn_heads.max(mtp.attn.heads);
        let max_attn_dim = m.attn_dim.max(mtp.attn.dim);
        let max_attn_groups = m.attn_complete_groups.max((cs.layout.cap / mtp.attn.group).max(1));
        let max_attn_sel = m.attn_sel.max((mtp.attn.limit / mtp.attn.group).max(1));
        let max_experts = m.moe_experts.max(mtp.moe.num_experts);
        let max_top_k = m.moe_top_k.max(mtp.moe.top_k);
        let max_moe_inner = m.moe_inner.max(mtp.moe.inner);
        let (ngram_in, has_ngram) = (m.ngram_in, m.has_ngram);

        ensure!(max_top_k <= 32, "moe top_k {max_top_k} > 32");
        ensure!(
            v_tokens * hidden.max(max_moe_inner) * dtype_bytes <= 48 * 1024,
            "verify MoE SMEM exceeds 48 KB for v_tokens={v_tokens} hidden={hidden} inner={max_moe_inner} dtype={dtype:?}"
        );
        ensure!(
            v_tokens * max_attn_sq * 4 <= 48 * 1024,
            "verify attn indexer SMEM exceeds 48 KB for v_tokens={v_tokens} max_attn_sq={max_attn_sq}"
        );

        let mut arena = ScratchArena::default();
        let (p_inv_axis, p_inv_freq) = arena.upload_inv_freq(&dev, &spec.inv_freq)?;
        let p_cublas_ws = arena.alloc_u8(&dev, CUBLAS_WORKSPACE_BYTES)?;

        let upload_offsets = |offs: &[usize]| -> Result<CudaSlice<u64>> {
            let v: Vec<u64> = offs.iter().map(|&o| o as u64).collect();
            Ok(dev.clone_htod(if v.is_empty() { &[0u64][..] } else { &v })?)
        };
        let d_rec_mem_offsets = upload_offsets(&cs.layout.rec_mem_offsets)?;
        let d_rec_conv_offsets = upload_offsets(&cs.layout.rec_conv_offsets)?;
        let d_attn_tail_offsets = upload_offsets(&cs.layout.attn_tail_offsets)?;

        // Parameter, contiguous [draft_toks, target_toks] I/O, backup, and commit buffers
        let d_draft_params = dev.alloc_zeros::<u8>(std::mem::size_of::<MtpDraftParams>().max(32))?;
        let d_fused_toks = dev.alloc_zeros::<u32>(2 * v_tokens)?;
        let d_verify_params = dev.alloc_zeros::<u8>(std::mem::size_of::<MtpVerifyParams>().max(64))?;
        let d_verify_ngram_rows = dev.alloc_zeros::<u8>((v_tokens * ngram_in * dtype_bytes).max(256))?;
        let d_catchup_params = dev.alloc_zeros::<u8>(std::mem::size_of::<MtpCatchupParams>().max(32))?;
        let verify_backup = dev.alloc_zeros::<u8>(cs.layout.total_fixed_bytes)?;
        let materialize_scratch = dev.alloc_zeros::<u8>(cs.layout.total_fixed_bytes)?;
        let d_mtp_tail_per_step = dev.alloc_zeros::<u8>((v_tokens * cs.layout.attn_tail_bytes).max(256))?;
        let step_stride_f32 = cs.layout.rec_kd + cs.layout.rec_vd + 2;
        let d_commit_gdn_steps = dev.alloc_zeros::<f32>((cs.layout.num_rec * v_tokens * cs.layout.rec_heads * step_stride_f32).max(16))?;
        let d_commit_gdn_qkv = dev.alloc_zeros::<u8>((cs.layout.num_rec * v_tokens * cs.layout.rec_qkv_dim * dtype_bytes).max(256))?;
        let d_commit_ngram_cin = dev.alloc_zeros::<u8>((v_tokens * wide * dtype_bytes).max(256))?;
        let d_commit_attn_sk_cs = dev.alloc_zeros::<u8>((cs.layout.num_attn * v_tokens * cs.layout.attn_tail_stride * dtype_bytes).max(256))?;
        let d_commit_last_hidden = dev.alloc_zeros::<u8>((v_tokens * hidden * dtype_bytes).max(256))?;
        let d_commit_pending_h = dev.alloc_zeros::<u8>((v_tokens * wide * dtype_bytes).max(256))?;

        // Shared computation scratch sized for `v_tokens`
        let p_step_params = arena.alloc_u8(&dev, (k_draft + 1) * std::mem::size_of::<DecodeStepParams>())?;
        let p_h_a = arena.alloc_u8(&dev, v_tokens * wide * dtype_bytes)?;
        let p_h_b = arena.alloc_u8(&dev, v_tokens * wide * dtype_bytes)?;
        let p_cos = arena.alloc_u8(&dev, v_tokens * rotary * dtype_bytes)?;
        let p_sin = arena.alloc_u8(&dev, v_tokens * rotary * dtype_bytes)?;
        let p_e_norm = arena.alloc_u8(&dev, hidden * dtype_bytes)?;
        let p_h_norm = arena.alloc_u8(&dev, wide * dtype_bytes)?;
        let p_e_proj = arena.alloc_u8(&dev, hidden * dtype_bytes)?;
        let p_h_proj = arena.alloc_u8(&dev, wide * dtype_bytes)?;
        let p_mtp_last = arena.alloc_u8(&dev, hidden * dtype_bytes)?;

        let p_sm_normed = arena.alloc_u8(&dev, v_tokens * wide * dtype_bytes)?;
        let p_sm_low = arena.alloc_u8(&dev, v_tokens * max_lowrank * dtype_bytes)?;
        let p_sm_back = arena.alloc_u8(&dev, v_tokens * hc_count * dtype_bytes)?;
        let p_layer_in = arena.alloc_u8(&dev, v_tokens * hidden * dtype_bytes)?;
        let p_layer_out = arena.alloc_u8(&dev, v_tokens * hidden * dtype_bytes)?;

        let p_ng_k = arena.alloc_u8(&dev, v_tokens * wide * dtype_bytes)?;
        let p_ng_v = arena.alloc_u8(&dev, v_tokens * hidden * dtype_bytes)?;
        let p_ng_gated = arena.alloc_u8(&dev, v_tokens * wide * dtype_bytes)?;
        let p_ng_out = arena.alloc_u8(&dev, v_tokens * wide * dtype_bytes)?;

        let p_gdn_proj = arena.alloc_u8(&dev, v_tokens * m.gdn_proj * dtype_bytes)?;
        let p_gdn_mixed = arena.alloc_f32(&dev, v_tokens * m.gdn_qkv)?;
        let p_gdn_y = arena.alloc_f32(&dev, v_tokens * m.gdn_z)?;
        let p_gdn_gated = arena.alloc_u8(&dev, v_tokens * m.gdn_z * dtype_bytes)?;

        let p_attn_proj = arena.alloc_u8(&dev, v_tokens * max_attn_proj * dtype_bytes)?;
        let p_attn_q = arena.alloc_u8(&dev, v_tokens * max_attn_q * dtype_bytes)?;
        let p_attn_sq = arena.alloc_f32(&dev, v_tokens * max_attn_sq)?;
        let p_attn_scores = arena.alloc_f32(&dev, v_tokens * max_attn_groups)?;
        let p_attn_sel = arena.alloc_i32(&dev, v_tokens * max_attn_sel)?;
        let p_attn_lse = arena.alloc_f32(&dev, v_tokens * 64 * max_attn_heads)?;
        let p_attn_part = arena.alloc_f32(&dev, v_tokens * 64 * max_attn_heads * max_attn_dim)?;
        let p_attn_out = arena.alloc_u8(&dev, v_tokens * max_attn_q * dtype_bytes)?;

        let p_moe_router = arena.alloc_u8(&dev, v_tokens * (max_experts + 1) * dtype_bytes)?;
        let p_moe_top_idx = arena.alloc_u32(&dev, v_tokens * max_top_k)?;
        let p_moe_top_w = arena.alloc_f32(&dev, v_tokens * max_top_k)?;
        let p_moe_shared_w = arena.alloc_f32(&dev, v_tokens)?;
        let max_moe_unique = v_tokens * max_top_k + 1;
        let p_moe_unique_e = arena.alloc_u32(&dev, max_moe_unique)?;
        let p_moe_unique_mask = arena.alloc_u32(&dev, max_moe_unique)?;
        let p_moe_unique_slot = arena.alloc_u8(&dev, max_moe_unique * MTP_MAX_V)?;
        let p_moe_num_unique = arena.alloc_i32(&dev, 4)?;
        let p_moe_inter = arena.alloc_u8(&dev, v_tokens * (max_top_k + 1) * max_moe_inner * dtype_bytes)?;
        let p_moe_part = arena.alloc_u8(&dev, v_tokens * (max_top_k + 1) * hidden * dtype_bytes)?;

        let p_logits = arena.alloc_u8(&dev, v_tokens * vocab * dtype_bytes)?;
        let am_blocks = (v_tokens * 64).max(1024);
        let p_am_vals = arena.alloc_f32(&dev, am_blocks)?;
        let p_am_idxs = arena.alloc_u32(&dev, am_blocks)?;

        // Pinned host staging buffers (RAII-freed on any error)
        let host_draft = PinnedHostBuf::new(std::mem::size_of::<MtpDraftParams>() + 16, "malloc_host(draft)")?;
        let host_toks_out = PinnedHostBuf::new((2 * MTP_MAX_V * std::mem::size_of::<u32>()).max(64), "malloc_host(toks_out)")?;
        let host_verify_bytes = HOST_NGRAM_OFFSET + (v_tokens * ngram_in * dtype_bytes).max(64);
        let host_verify = PinnedHostBuf::new(host_verify_bytes, "malloc_host(verify)")?;
        let host_catchup_slot_bytes = 32usize;
        let host_catchup = PinnedHostBuf::new(MTP_MAX_V * host_catchup_slot_bytes, "malloc_host(catchup)")?;

        let main_stream = dev.cuda_stream();
        let main_raw_stream = stream_ptr(&main_stream);
        main_stream.synchronize()?;
        let cap_stream = CudaRawStream::new_nonblocking()?;
        let cublas = CublasHandle::new(p_cublas_ws, CUBLAS_WORKSPACE_BYTES, cap_stream.raw())?;

        let p_fused_toks_base = d_fused_toks.device_ptr(&main_stream).0;
        let (p_draft_params, p_draft_toks, p_verify_params, p_verify_ngram_rows, p_target_toks, p_catchup_params) = (
            d_draft_params.device_ptr(&main_stream).0,
            p_fused_toks_base,
            d_verify_params.device_ptr(&main_stream).0,
            d_verify_ngram_rows.device_ptr(&main_stream).0,
            p_fused_toks_base + (v_tokens * std::mem::size_of::<u32>()) as u64,
            d_catchup_params.device_ptr(&main_stream).0,
        );
        let (p_mtp_tail_per_step, p_commit_gdn_steps, p_commit_gdn_qkv, p_commit_ngram_cin, p_commit_attn_sk_cs, p_commit_last_hidden, p_commit_pending_h) = (
            d_mtp_tail_per_step.device_ptr(&main_stream).0,
            d_commit_gdn_steps.device_ptr(&main_stream).0,
            d_commit_gdn_qkv.device_ptr(&main_stream).0,
            d_commit_ngram_cin.device_ptr(&main_stream).0,
            d_commit_attn_sk_cs.device_ptr(&main_stream).0,
            d_commit_last_hidden.device_ptr(&main_stream).0,
            d_commit_pending_h.device_ptr(&main_stream).0,
        );
        let (act_base, k_base, v_base, idx_base, mtp_k_base, mtp_v_base, mtp_idx_base) = {
            let act = cs.active_buf.device_ptr_mut(&main_stream).0;
            let mut slabs_guard = cs.slabs.lock().unwrap_or_else(|e| e.into_inner());
            let slabs = &mut *slabs_guard;
            let kb = slabs.k_slab.device_ptr_mut(&main_stream).0;
            let vb = slabs.v_slab.device_ptr_mut(&main_stream).0;
            let ib = slabs.index_slab.device_ptr_mut(&main_stream).0;
            let mkb = slabs.mtp_k_slab.as_mut().expect("mtp_k_slab").device_ptr_mut(&main_stream).0;
            let mvb = slabs.mtp_v_slab.as_mut().expect("mtp_v_slab").device_ptr_mut(&main_stream).0;
            let mib = slabs.mtp_index_slab.as_mut().expect("mtp_index_slab").device_ptr_mut(&main_stream).0;
            (act, kb, vb, ib, mkb, mvb, mib)
        };

        let raw_stream = cap_stream.raw();
        let gemm = |trans_w: c_int, x: u64, w: u64, y: u64, m_rows: usize, n_cols: usize, k_dim: usize| {
            cublas.gemm(trans_w, x, w, y, m_rows, n_cols, k_dim, dtype)
        };
        let linear_nk = |x: u64, w_nk: u64, y: u64, m_rows: usize, n_cols: usize, k_dim: usize| {
            cublas.linear_nk(x, w_nk, y, m_rows, n_cols, k_dim, dtype, raw_stream)
        };

        let run_sm_v = |sm: &SmPtrs, h_ptr: u64, out_ptr: u64, back_ptr: *mut c_void, tokens: usize, prenormed: bool| -> Result<()> {
            let rc = unsafe {
                super::qwen4_stream_mix_verify_v(
                    dtype, h_ptr as *const c_void, sm.scale as *const c_void, sm.db as *const c_void, sm.up as *const c_void,
                    p_sm_normed as *mut c_void, p_sm_low as *mut c_void, out_ptr as *mut c_void, back_ptr,
                    tokens as c_int, hidden as c_int, sm.lowrank as c_int, sm.streams as c_int,
                    sm.eps, if prenormed { 1 } else { 0 }, raw_stream,
                )
            };
            check_cuda(rc, "mtp_sm_verify_v")
        };

        let run_sm_1tok = |sm: &SmPtrs, h_ptr: u64, out_ptr: *mut c_void, back_ptr: *mut c_void, prenormed: bool| -> Result<()> {
            let rc = unsafe {
                if prenormed {
                    super::qwen4_stream_mix_decode_prenormed(
                        dtype, sm.db as *const c_void, sm.up as *const c_void,
                        p_sm_normed as *mut c_void, p_sm_low as *mut c_void, out_ptr, back_ptr,
                        hidden as c_int, sm.lowrank as c_int, sm.streams as c_int, raw_stream,
                    )
                } else {
                    super::qwen4_stream_mix_decode(
                        dtype, h_ptr as *const c_void, sm.scale as *const c_void, sm.db as *const c_void, sm.up as *const c_void,
                        p_sm_normed as *mut c_void, p_sm_low as *mut c_void, out_ptr, back_ptr,
                        hidden as c_int, sm.lowrank as c_int, sm.streams as c_int, sm.eps, raw_stream,
                    )
                }
            };
            check_cuda(rc, "mtp_sm_decode_1tok")
        };

        let run_add_back = |h_in: u64, h_out: u64, tokens: usize| -> Result<()> {
            let rc = unsafe {
                super::qwen4_add_back(
                    dtype, h_in as *const c_void, p_layer_out as *const c_void, p_sm_back as *const c_void,
                    h_out as *mut c_void, tokens as c_int, hidden as c_int, hc_count as c_int, raw_stream,
                )
            };
            check_cuda(rc, "mtp_add_back")
        };

        let run_add_back_hc_norm = |h_in: u64, h_out: u64, next_sm: &SmPtrs, tokens: usize| -> Result<()> {
            let rc = unsafe {
                super::qwen4_add_back_hc_norm(
                    dtype, h_in as *const c_void, p_layer_out as *const c_void, p_sm_back as *const c_void,
                    next_sm.scale as *const c_void, h_out as *mut c_void, p_sm_normed as *mut c_void,
                    tokens as c_int, hidden as c_int, hc_count as c_int, next_sm.eps, raw_stream,
                )
            };
            check_cuda(rc, "mtp_add_back_hc_norm")
        };

        let mtp_attn_proj_cols = mtp_attn.proj_cols();
        let mtp_tail_ptr = (act_base + mtp_tail_offset) as *mut c_void;

        // 1-token MTP draft layer body (fused StreamMix + add_back_hc_norm + full Attention + MoE + LM head + argmax).
        let emit_mtp_draft_step = |step_params_addr: u64, save_tail_0: bool, step_idx: usize| -> Result<()> {
            linear_nk(p_e_norm, mtp_fc_emb_p, p_e_proj, 1, hidden, hidden)?;
            linear_nk(p_h_norm, mtp_fc_hid_p, p_h_proj, hc_count, hidden, hidden)?;
            let rc_fuse = unsafe {
                super::qwen4_mtp_fuse_add(dtype, p_e_proj as *const c_void, p_h_proj as *const c_void, p_h_a as *mut c_void, hidden as c_int, wide as c_int, raw_stream)
            };
            check_cuda(rc_fuse, "mtp_fuse_add")?;

            run_sm_1tok(&mtp_mix_in, p_h_a, p_layer_in as *mut c_void, p_sm_back as *mut c_void, false)?;
            linear_nk(p_layer_in, mtp_attn.qkv_search_proj, p_attn_proj, 1, mtp_attn_proj_cols, hidden)?;
            let rc_a = unsafe {
                super::qwen4_graph_attn_1tok(
                    dtype, step_params_addr as *const c_void, p_attn_proj as *const c_void, p_cos as *const c_void, p_sin as *const c_void,
                    mtp_attn.q_scale as *const c_void, mtp_attn.k_scale as *const c_void,
                    mtp_attn.sq_scale as *const c_void, mtp_attn.sk_scale as *const c_void,
                    p_attn_q as *mut c_void, p_attn_sq as *mut f32, p_attn_scores as *mut f32,
                    p_attn_sel as *mut c_int, p_attn_lse as *mut f32, p_attn_part as *mut f32,
                    mtp_k_base as *mut c_void, mtp_v_base as *mut c_void, mtp_idx_base as *mut f32,
                    mtp_tail_ptr, p_attn_out as *mut c_void,
                    mtp_attn.heads as c_int, mtp_attn.kv_heads as c_int, mtp_attn.dim as c_int,
                    mtp_attn.search_heads as c_int, mtp_attn.search_dim as c_int, rotary as c_int,
                    mtp_attn.limit as c_int, mtp_attn.group as c_int, mtp_attn.eps, raw_stream,
                )
            };
            check_cuda(rc_a, "mtp_attn_1tok")?;
            if save_tail_0 {
                memcpy_d2d_async(p_mtp_tail_per_step as *mut c_void, mtp_tail_ptr as *const c_void, cs.layout.attn_tail_bytes, raw_stream)?;
            }
            linear_nk(p_attn_out, mtp_attn.out_w, p_layer_out, 1, hidden, mtp_attn.heads * mtp_attn.dim)?;
            run_add_back_hc_norm(p_h_a, p_h_b, &mtp_moe_in, 1)?;

            run_sm_1tok(&mtp_moe_in, p_h_b, p_layer_in as *mut c_void, p_sm_back as *mut c_void, true)?;
            linear_nk(p_layer_in, mtp_moe.router_sg, p_moe_router, 1, mtp_moe.num_experts + 1, hidden)?;
            let rc_moe = unsafe {
                super::qwen4_moe_decode_fused(
                    dtype, p_layer_in as *const c_void, p_moe_router as *const c_void,
                    mtp_moe.gate_up as *const c_void, mtp_moe.down as *const c_void,
                    mtp_moe.shared_gu as *const c_void, mtp_moe.shared_down as *const c_void,
                    p_layer_out as *mut c_void,
                    p_moe_top_idx as *mut u32, p_moe_top_w as *mut f32, p_moe_shared_w as *mut f32,
                    p_moe_inter as *mut c_void,
                    hidden as c_int, mtp_moe.inner as c_int, mtp_moe.num_experts as c_int, mtp_moe.top_k as c_int, raw_stream,
                )
            };
            check_cuda(rc_moe, "mtp_moe_1tok")?;
            run_add_back_hc_norm(p_h_b, p_h_a, &mtp_last_sm, 1)?;

            run_sm_1tok(&mtp_last_sm, p_h_a, p_mtp_last as *mut c_void, std::ptr::null_mut(), true)?;
            gemm(0, p_mtp_last, draft_lm_head_p, p_logits, 1, draft_vocab, hidden)?;
            let dst_tok_ptr = (p_draft_toks + ((step_idx + 1) * std::mem::size_of::<u32>()) as u64) as *mut u32;
            let rc_am = unsafe {
                super::qwen4_argmax(dtype, p_logits as *const c_void, p_am_vals as *mut f32, p_am_idxs as *mut u32, dst_tok_ptr, draft_vocab, raw_stream)
            };
            check_cuda(rc_am, "mtp_draft_argmax")
        };

        // 1. Warm up every distinct cuBLAS GEMM shape on cap_stream before graph capture.
        linear_nk(p_e_norm, mtp_fc_emb_p, p_e_proj, 1, hidden, hidden)?;
        linear_nk(p_h_norm, mtp_fc_hid_p, p_h_proj, hc_count, hidden, hidden)?;
        linear_nk(p_layer_in, mtp_attn.qkv_search_proj, p_attn_proj, 1, mtp_attn_proj_cols, hidden)?;
        linear_nk(p_layer_in, mtp_kv_sk_p, p_attn_proj, 1, mtp_kv_sk_cols, hidden)?;
        linear_nk(p_attn_out, mtp_attn.out_w, p_layer_out, 1, hidden, mtp_attn.heads * mtp_attn.dim)?;
        linear_nk(p_layer_in, mtp_moe.router_sg, p_moe_router, 1, mtp_moe.num_experts + 1, hidden)?;
        gemm(0, p_mtp_last, draft_lm_head_p, p_logits, 1, draft_vocab, hidden)?;
        let (mut w_rec, mut w_attn, mut w_moe) = (false, false, false);
        for l in &pinned.layers {
            if let Some(n) = &l.ngram {
                gemm(0, p_verify_ngram_rows, n.key_w, p_ng_k, v_tokens, wide, n.ngram_in)?;
                gemm(0, p_verify_ngram_rows, n.val_w, p_ng_v, v_tokens, hidden, n.ngram_in)?;
            }
            match &l.mixer {
                MixerPtrs::Rec(r) if !w_rec => {
                    w_rec = true;
                    let proj_cols = 2 * r.key_heads * r.kd + 2 * r.heads * r.vd + 2 * r.heads;
                    linear_nk(p_layer_in, r.in_proj_all, p_gdn_proj, v_tokens, proj_cols, hidden)?;
                    linear_nk(p_gdn_gated, r.out_w, p_layer_out, v_tokens, hidden, r.heads * r.vd)?;
                }
                MixerPtrs::Attn(a) if !w_attn => {
                    w_attn = true;
                    linear_nk(p_layer_in, a.qkv_search_proj, p_attn_proj, v_tokens, a.proj_cols(), hidden)?;
                    linear_nk(p_attn_out, a.out_w, p_layer_out, v_tokens, hidden, a.heads * a.dim)?;
                }
                _ => {}
            }
            if !w_moe {
                w_moe = true;
                linear_nk(p_layer_in, l.moe.router_sg, p_moe_router, v_tokens, l.moe.num_experts + 1, hidden)?;
            }
        }
        gemm(0, p_commit_last_hidden, pinned.lm_head_p, p_logits, v_tokens, vocab, hidden)?;
        cap_stream.sync("warmup_sync(mtp)")?;

        let emit_draft_body = || -> Result<()> {
            let pending_h_ptr = act_base + pending_h_offset;
            for step in 0..k_draft {
                let h_in_ptr = if step == 0 { pending_h_ptr } else { p_h_a };
                let step_p_addr = p_step_params + (step * std::mem::size_of::<DecodeStepParams>()) as u64;
                let rc_prep = unsafe {
                    super::qwen4_mtp_draft_prep_1tok(
                        dtype, p_draft_params as *const c_void, p_draft_toks as *const u32,
                        pinned.embed_p as *const c_void, h_in_ptr as *const c_void,
                        mtp_emb_scale_p as *const c_void, mtp_hid_scale_p as *const c_void,
                        p_inv_axis as *const c_int, p_inv_freq as *const f32,
                        step_p_addr as *mut c_void, p_e_norm as *mut c_void, p_h_norm as *mut c_void,
                        p_cos as *mut c_void, p_sin as *mut c_void,
                        step as c_int, hidden as c_int, hc_count as c_int, rotary as c_int, mtp.eps as f32, raw_stream,
                    )
                };
                check_cuda(rc_prep, "mtp_draft_prep")?;
                emit_mtp_draft_step(step_p_addr, step == 0, step)?;
            }
            Ok(())
        };

        // 2. Capture `catchup_exec` (KV/index/tail-only 1-token MTP catch-up: skips Q/SQ/Attention/MoE/LM head).
        let catchup_exec = CudaGraphExec::capture(raw_stream, "catchup", || {
            let step_p_addr = p_step_params + (k_draft * std::mem::size_of::<DecodeStepParams>()) as u64;
            let rc_prep = unsafe {
                super::qwen4_mtp_catchup_prep_1tok(
                    dtype, p_catchup_params as *const c_void, pinned.embed_p as *const c_void,
                    p_commit_pending_h as *const c_void, mtp_emb_scale_p as *const c_void, mtp_hid_scale_p as *const c_void,
                    p_inv_axis as *const c_int, p_inv_freq as *const f32,
                    step_p_addr as *mut c_void, p_e_norm as *mut c_void, p_h_norm as *mut c_void,
                    p_cos as *mut c_void, p_sin as *mut c_void,
                    hidden as c_int, hc_count as c_int, rotary as c_int, mtp.eps as f32, raw_stream,
                )
            };
            check_cuda(rc_prep, "mtp_catchup_prep")?;
            linear_nk(p_e_norm, mtp_fc_emb_p, p_e_proj, 1, hidden, hidden)?;
            linear_nk(p_h_norm, mtp_fc_hid_p, p_h_proj, hc_count, hidden, hidden)?;
            let rc_fuse = unsafe {
                super::qwen4_mtp_fuse_add(dtype, p_e_proj as *const c_void, p_h_proj as *const c_void, p_h_a as *mut c_void, hidden as c_int, wide as c_int, raw_stream)
            };
            check_cuda(rc_fuse, "mtp_catchup_fuse_add")?;
            run_sm_1tok(&mtp_mix_in, p_h_a, p_layer_in as *mut c_void, std::ptr::null_mut(), false)?;
            linear_nk(p_layer_in, mtp_kv_sk_p, p_attn_proj, 1, mtp_kv_sk_cols, hidden)?;
            let rc_kv = unsafe {
                super::qwen4_graph_attn_kv_only_1tok(
                    dtype, step_p_addr as *const c_void, p_attn_proj as *const c_void,
                    p_cos as *const c_void, p_sin as *const c_void,
                    mtp_attn.k_scale as *const c_void, mtp_attn.sk_scale as *const c_void,
                    mtp_k_base as *mut c_void, mtp_v_base as *mut c_void, mtp_idx_base as *mut f32,
                    mtp_tail_ptr, mtp_attn.kv_heads as c_int, mtp_attn.dim as c_int,
                    mtp_attn.search_dim as c_int, rotary as c_int, mtp_attn.group as c_int,
                    mtp_attn.eps, raw_stream,
                )
            };
            check_cuda(rc_kv, "mtp_catchup_kv_only")
        })?;

        // 4. Capture `verify_exec` (full 40-layer T = V pass + last_mix + lm_head + argmax_v).
        let emit_verify_body = || -> Result<()> {
            let rc_emb = unsafe {
                super::qwen4_verify_embed_rope_v(
                    dtype, p_verify_params as *const c_void, pinned.embed_p as *const c_void,
                    p_inv_axis as *const c_int, p_inv_freq as *const f32,
                    p_h_a as *mut c_void, p_cos as *mut c_void, p_sin as *mut c_void,
                    hidden as c_int, hc_count as c_int, rotary as c_int, v_tokens as c_int, raw_stream,
                )
            };
            check_cuda(rc_emb, "verify_embed_rope_v")?;

            let (mut cur_h, mut alt_h) = (p_h_a, p_h_b);
            let gdn_layer_steps_bytes = (v_tokens * cs.layout.rec_heads * step_stride_f32 * 4) as u64;
            let gdn_layer_qkv_bytes = (v_tokens * cs.layout.rec_qkv_dim * dtype_bytes) as u64;
            let attn_layer_sk_bytes = (v_tokens * cs.layout.attn_tail_stride * dtype_bytes) as u64;
            let mut prenormed = false;
            let mut wrote_commit_pending_h = false;

            for (layer_idx, l) in pinned.layers.iter().enumerate() {
                if let Some(n) = &l.ngram {
                    gemm(0, p_verify_ngram_rows, n.key_w, p_ng_k, v_tokens, wide, n.ngram_in)?;
                    gemm(0, p_verify_ngram_rows, n.val_w, p_ng_v, v_tokens, hidden, n.ngram_in)?;
                    let ng_past_ptr = if ngram_keep > 0 {
                        (act_base + cs.layout.ngram_conv_offset.expect("ngram_conv_offset") as u64) as *mut c_void
                    } else {
                        std::ptr::null_mut()
                    };
                    // `ngram_keep <= 16` is guaranteed by `build()`, so `qwen4_ngram` updates `ng_past_ptr` in place.
                    let rc_ng = unsafe {
                        super::qwen4_ngram(
                            dtype, cur_h as *const c_void, p_ng_k as *const c_void, p_ng_v as *const c_void,
                            n.key_scale as *const c_void, n.query_scale as *const c_void, n.conv_scale as *const c_void,
                            ng_past_ptr as *const c_void, n.conv_w as *const c_void,
                            p_ng_gated as *mut c_void, p_commit_ngram_cin as *mut c_void,
                            p_ng_out as *mut c_void, ng_past_ptr,
                            v_tokens as c_int, hidden as c_int, n.streams as c_int, n.kernel_size as c_int, n.dilation as c_int, n.eps, raw_stream,
                        )
                    };
                    check_cuda(rc_ng, "verify_ngram")?;
                    let rc_add = unsafe {
                        super::qwen4_graph_add_inplace(dtype, cur_h as *mut c_void, p_ng_out as *const c_void, (v_tokens * wide) as c_int, raw_stream)
                    };
                    check_cuda(rc_add, "verify_ngram_add")?;
                    prenormed = false;
                }

                run_sm_v(&l.mix_in, cur_h, p_layer_in, p_sm_back as *mut c_void, v_tokens, prenormed)?;
                match &l.mixer {
                    MixerPtrs::Rec(r) => {
                        let proj_cols = 2 * r.key_heads * r.kd + 2 * r.heads * r.vd + 2 * r.heads;
                        linear_nk(p_layer_in, r.in_proj_all, p_gdn_proj, v_tokens, proj_cols, hidden)?;
                        let mem_ptr = (act_base + cs.layout.rec_mem_offsets[r.rec_idx] as u64) as *mut f32;
                        let conv_ptr = (act_base + cs.layout.rec_conv_offsets[r.rec_idx] as u64) as *mut c_void;
                        let commit_qkv_ptr = (p_commit_gdn_qkv + r.rec_idx as u64 * gdn_layer_qkv_bytes) as *mut c_void;
                        let commit_steps_ptr = (p_commit_gdn_steps + r.rec_idx as u64 * gdn_layer_steps_bytes) as *mut f32;
                        let rc_gdn = unsafe {
                            super::qwen4_verify_gdn_v(
                                dtype, p_gdn_proj as *const c_void, conv_ptr, r.conv_w as *const c_void,
                                r.decay as *const c_void, r.dt_bias as *const c_void, r.norm as *const c_void,
                                mem_ptr, p_gdn_mixed as *mut f32, p_gdn_y as *mut f32,
                                p_gdn_gated as *mut c_void, commit_qkv_ptr, commit_steps_ptr,
                                r.key_heads as c_int, r.heads as c_int, r.kd as c_int, r.vd as c_int,
                                (cs.layout.rec_conv_keep + 1) as c_int, v_tokens as c_int, r.eps, raw_stream,
                            )
                        };
                        check_cuda(rc_gdn, "verify_gdn_v")?;
                        linear_nk(p_gdn_gated, r.out_w, p_layer_out, v_tokens, hidden, r.heads * r.vd)?;
                    }
                    MixerPtrs::Attn(a) => {
                        linear_nk(p_layer_in, a.qkv_search_proj, p_attn_proj, v_tokens, a.proj_cols(), hidden)?;
                        let k_ptr = (k_base + (a.attn_idx * cs.layout.kv_layer_bytes) as u64) as *mut c_void;
                        let v_ptr = (v_base + (a.attn_idx * cs.layout.kv_layer_bytes) as u64) as *mut c_void;
                        let idx_ptr = (idx_base + (a.attn_idx * cs.layout.index_layer_elems * 4) as u64) as *mut f32;
                        let tail_ptr = (act_base + cs.layout.attn_tail_offsets[a.attn_idx] as u64) as *mut c_void;
                        let commit_sk_ptr = (p_commit_attn_sk_cs + a.attn_idx as u64 * attn_layer_sk_bytes) as *mut c_void;
                        let rc_a = unsafe {
                            super::qwen4_verify_attn_v(
                                dtype, p_verify_params as *const c_void,
                                p_attn_proj as *const c_void, p_cos as *const c_void, p_sin as *const c_void,
                                a.q_scale as *const c_void, a.k_scale as *const c_void,
                                a.sq_scale as *const c_void, a.sk_scale as *const c_void,
                                p_attn_q as *mut c_void, p_attn_sq as *mut f32, p_attn_scores as *mut f32,
                                p_attn_sel as *mut c_int, p_attn_lse as *mut f32, p_attn_part as *mut f32,
                                k_ptr, v_ptr, idx_ptr, tail_ptr, commit_sk_ptr, p_attn_out as *mut c_void,
                                a.heads as c_int, a.kv_heads as c_int, a.dim as c_int,
                                a.search_heads as c_int, a.search_dim as c_int, rotary as c_int,
                                a.limit as c_int, a.group as c_int, max_attn_groups as c_int,
                                v_tokens as c_int, a.eps, raw_stream,
                            )
                        };
                        check_cuda(rc_a, "verify_attn_v")?;
                        linear_nk(p_attn_out, a.out_w, p_layer_out, v_tokens, hidden, a.heads * a.dim)?;
                    }
                }
                run_add_back_hc_norm(cur_h, alt_h, &l.moe_in, v_tokens)?;
                std::mem::swap(&mut cur_h, &mut alt_h);

                run_sm_v(&l.moe_in, cur_h, p_layer_in, p_sm_back as *mut c_void, v_tokens, true)?;
                linear_nk(p_layer_in, l.moe.router_sg, p_moe_router, v_tokens, l.moe.num_experts + 1, hidden)?;
                let rc_moe = unsafe {
                    super::qwen4_verify_moe_v(
                        dtype, p_layer_in as *const c_void, p_moe_router as *const c_void,
                        l.moe.gate_up as *const c_void, l.moe.down as *const c_void,
                        l.moe.shared_gu as *const c_void, l.moe.shared_down as *const c_void,
                        p_moe_top_idx as *mut u32, p_moe_top_w as *mut f32, p_moe_shared_w as *mut f32,
                        p_moe_unique_e as *mut u32, p_moe_unique_mask as *mut u32,
                        p_moe_unique_slot as *mut u8, p_moe_num_unique as *mut c_int,
                        p_moe_inter as *mut c_void, p_moe_part as *mut c_void, p_layer_out as *mut c_void,
                        hidden as c_int, l.moe.inner as c_int, l.moe.num_experts as c_int, l.moe.top_k as c_int,
                        v_tokens as c_int, raw_stream,
                    )
                };
                check_cuda(rc_moe, "verify_moe_v")?;

                if let Some(next_layer) = pinned.layers.get(layer_idx + 1) {
                    if next_layer.ngram.is_none() {
                        run_add_back_hc_norm(cur_h, alt_h, &next_layer.mix_in, v_tokens)?;
                        std::mem::swap(&mut cur_h, &mut alt_h);
                        prenormed = true;
                    } else {
                        run_add_back(cur_h, alt_h, v_tokens)?;
                        std::mem::swap(&mut cur_h, &mut alt_h);
                        prenormed = false;
                    }
                } else {
                    // Last layer: write all V rows directly into `p_commit_pending_h` and pre-norm for `last_mix`.
                    run_add_back_hc_norm(cur_h, p_commit_pending_h, &pinned.last_mix, v_tokens)?;
                    cur_h = p_commit_pending_h;
                    prenormed = true;
                    wrote_commit_pending_h = true;
                }
            }

            if !wrote_commit_pending_h {
                memcpy_d2d_async(p_commit_pending_h as *mut c_void, cur_h as *const c_void, v_tokens * wide * dtype_bytes, raw_stream)?;
            }
            memcpy_d2d_async(
                (act_base + pending_h_offset) as *mut c_void,
                (p_commit_pending_h + ((v_tokens - 1) * wide * dtype_bytes) as u64) as *const c_void,
                wide * dtype_bytes,
                raw_stream,
            )?;

            run_sm_v(&pinned.last_mix, cur_h, p_commit_last_hidden, std::ptr::null_mut(), v_tokens, prenormed)?;
            memcpy_d2d_async(
                (act_base + last_hidden_offset) as *mut c_void,
                (p_commit_last_hidden + ((v_tokens - 1) * hidden * dtype_bytes) as u64) as *const c_void,
                hidden * dtype_bytes,
                raw_stream,
            )?;

            gemm(0, p_commit_last_hidden, pinned.lm_head_p, p_logits, v_tokens, vocab, hidden)?;
            let rc_am = unsafe {
                super::qwen4_verify_argmax_v(
                    dtype, p_logits as *const c_void, p_am_vals as *mut f32, p_am_idxs as *mut u32,
                    p_target_toks as *mut u32, vocab as c_int, v_tokens as c_int, raw_stream,
                )
            };
            check_cuda(rc_am, "verify_argmax_v")
        };

        // 3. Stage P2.7F: When Ngram is GPU-resident (or absent), capture ONE single fused `draft_and_verify` graph;
        //    otherwise capture separate `draft` and `verify` graphs (never capturing unused graphs).
        let ngram_gpu_opt = pinned.layers.iter().find_map(|l| l.ngram.as_ref().and_then(|n| n.gpu.as_ref()));
        let can_fuse_dv = !has_ngram || ngram_gpu_opt.is_some();
        let exec = if can_fuse_dv {
            MtpExecGraph::Fused(CudaGraphExec::capture(raw_stream, "draft_and_verify", || {
                emit_draft_body()?;
                let rc_p = unsafe {
                    super::qwen4_mtp_draft_to_verify_params(
                        p_draft_params as *const c_void, p_draft_toks as *const u32,
                        p_verify_params as *mut c_void, v_tokens as c_int, raw_stream,
                    )
                };
                check_cuda(rc_p, "mtp_draft_to_verify_params")?;
                if let Some(ng) = ngram_gpu_opt {
                    let rc_g = unsafe {
                        super::qwen4_ngram_gather_gpu(
                            dtype, p_draft_toks as *const u32, (p_draft_params + DRAFT_PARAMS_LAST2_OFFSET) as *const u32,
                            ng.shard_ptrs as *const u64, ng.multipliers as *const i64,
                            ng.sizes as *const i64, ng.offsets as *const i64,
                            p_verify_ngram_rows as *mut c_void, v_tokens as c_int,
                            ng.num_heads as c_int, ng.per_ngram as c_int, ng.width as c_int,
                            ng.part_rows, ng.eos, raw_stream,
                        )
                    };
                    check_cuda(rc_g, "mtp_ngram_gather_gpu")?;
                }
                emit_verify_body()
            })?)
        } else {
            let draft = CudaGraphExec::capture(raw_stream, "draft", emit_draft_body)?;
            let verify = CudaGraphExec::capture(raw_stream, "verify", emit_verify_body)?;
            MtpExecGraph::Separate { draft, verify }
        };

        cublas.set_stream(main_raw_stream)?;
        drop(cap_stream);

        let keep_ngram_gpu: Vec<NgramGpuPtrs> = pinned.layers.into_iter().filter_map(|l| l.ngram.and_then(|n| n.gpu)).collect();
        Ok(Self {
            dev,
            dtype,
            k_draft,
            v_tokens,
            draft_vocab,
            hidden,
            hc_count,
            ngram_in,
            has_ngram,
            attn_tail_bytes: cs.layout.attn_tail_bytes,
            total_fixed_bytes: cs.layout.total_fixed_bytes,
            active_buf_addr: act_base,
            k_slab_addr: k_base,
            v_slab_addr: v_base,
            idx_slab_addr: idx_base,
            mtp_k_slab_addr: mtp_k_base,
            mtp_v_slab_addr: mtp_v_base,
            mtp_idx_slab_addr: mtp_idx_base,
            num_rec: cs.layout.num_rec,
            num_attn: cs.layout.num_attn,
            rec_heads: cs.layout.rec_heads,
            rec_kd: cs.layout.rec_kd,
            rec_vd: cs.layout.rec_vd,
            rec_conv_keep: cs.layout.rec_conv_keep,
            rec_qkv_dim: cs.layout.rec_qkv_dim,
            ngram_keep,
            ngram_conv_offset,
            last_hidden_offset,
            pending_h_offset,
            mtp_tail_offset,
            attn_group: cs.layout.attn_group,
            attn_tail_stride: cs.layout.attn_tail_stride,
            d_rec_mem_offsets,
            d_rec_conv_offsets,
            d_attn_tail_offsets,
            exec,
            catchup_exec,
            _cublas: cublas,
            host_draft,
            host_toks_out,
            host_verify,
            host_verify_bytes,
            host_catchup,
            host_catchup_slot_bytes,
            d_draft_params,
            d_fused_toks,
            d_verify_params,
            d_verify_ngram_rows,
            d_catchup_params,
            verify_backup,
            materialize_scratch,
            d_mtp_tail_per_step,
            d_commit_gdn_steps,
            d_commit_gdn_qkv,
            d_commit_ngram_cin,
            d_commit_attn_sk_cs,
            d_commit_last_hidden,
            d_commit_pending_h,
            ngram_buf: Vec::with_capacity(if has_ngram { v_tokens * ngram_in * dtype_bytes } else { 0 }),
            _arena: arena,
            _keep_alive: pinned.keep_alive,
            _keep_ngram_gpu: keep_ngram_gpu,
        })
    }

    fn launch_commit_range(&self, dst_active_buf: u64, base_kv_len: usize, start_step: usize, end_step: usize) -> Result<()> {
        if start_step >= end_step {
            return Ok(());
        }
        let stream = self.dev.cuda_stream();
        let (rec_mem_off, _g0) = self.d_rec_mem_offsets.device_ptr(&stream);
        let (rec_conv_off, _g1) = self.d_rec_conv_offsets.device_ptr(&stream);
        let (attn_tail_off, _g2) = self.d_attn_tail_offsets.device_ptr(&stream);
        let (c_gdn_steps, _g3) = self.d_commit_gdn_steps.device_ptr(&stream);
        let (c_gdn_qkv, _g4) = self.d_commit_gdn_qkv.device_ptr(&stream);
        let (c_ngram_cin, _g5) = self.d_commit_ngram_cin.device_ptr(&stream);
        let (c_attn_sk, _g6) = self.d_commit_attn_sk_cs.device_ptr(&stream);
        let (c_last_h, _g7) = self.d_commit_last_hidden.device_ptr(&stream);
        let (c_pend_h, _g8) = self.d_commit_pending_h.device_ptr(&stream);
        let wide = self.hc_count * self.hidden;

        let rc = unsafe {
            super::qwen4_commit_range(
                self.dtype, dst_active_buf as *mut u8,
                rec_mem_off as *const u64, rec_conv_off as *const u64, attn_tail_off as *const u64,
                self.ngram_conv_offset, self.last_hidden_offset, self.pending_h_offset,
                c_gdn_steps as *const f32, c_gdn_qkv as *const c_void, c_ngram_cin as *const c_void,
                c_attn_sk as *const c_void, c_last_h as *const c_void, c_pend_h as *const c_void,
                self.num_rec as c_int, self.num_attn as c_int, self.has_ngram as c_int,
                self.rec_heads as c_int, self.rec_kd as c_int, self.rec_vd as c_int,
                self.rec_conv_keep as c_int, self.rec_qkv_dim as c_int,
                self.ngram_keep as c_int, wide as c_int, self.hidden as c_int,
                self.attn_group as c_int, self.attn_tail_stride as c_int,
                self.v_tokens as c_int, base_kv_len as c_int, start_step as c_int, end_step as c_int,
                stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_commit_range")
    }

    /// Executes one complete `K`-draft + `V = K + 1` single-pass verify + zero-weight-read rollback + MTP catch-up cycle.
    #[allow(clippy::too_many_arguments)]
    pub fn spec_step<F>(
        &mut self,
        cs: &mut CudaState,
        cur_tok: u32,
        pos0: u32,
        last2: [u32; 2],
        mut ngram_gather: F,
        force_accept: Option<usize>,
    ) -> Result<SpecBatchResult>
    where
        F: FnMut(&[u32], [u32; 2], &mut Vec<u8>) -> Result<()>,
    {
        let base_kv_len = cs.kv_len;
        ensure!(cs.mtp_kv_len == base_kv_len, "MTP kv_len {} out of sync with target kv_len {}", cs.mtp_kv_len, base_kv_len);
        cs.check_capacity(self.v_tokens)?;
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);

        let profile = mtp_profile_enabled();
        let t0 = profile.then(std::time::Instant::now);

        // 1. Pre-verify backup (`active_buf` at L -> `verify_backup`).
        {
            let (src, _gs) = cs.active_buf.device_ptr(&stream);
            let (dst, _gd) = self.verify_backup.device_ptr_mut(&stream);
            memcpy_d2d_async(dst as *mut c_void, src as *const c_void, self.total_fixed_bytes, raw_stream)?;
        }

        // 2. Stage MtpDraftParams (including `last2`) + draft_toks[0] = cur_tok.
        let dp = MtpDraftParams { base_pos: [pos0, pos0, pos0], base_past_len: base_kv_len as i32, last2 };
        let draft_ptr = self.host_draft.as_ptr();
        unsafe {
            std::ptr::write(draft_ptr as *mut MtpDraftParams, dp);
            std::ptr::write(draft_ptr.add(std::mem::size_of::<MtpDraftParams>()) as *mut u32, cur_tok);
        }
        {
            let (dp_dev, _g0) = self.d_draft_params.device_ptr_mut(&stream);
            let (dt_dev, _g1) = self.d_fused_toks.device_ptr_mut(&stream);
            memcpy_h2d_async(dp_dev as *mut c_void, draft_ptr as *const c_void, std::mem::size_of::<MtpDraftParams>(), raw_stream, "h2d(draft_params)")?;
            let tok0_src = unsafe { draft_ptr.add(std::mem::size_of::<MtpDraftParams>()) };
            memcpy_h2d_async(dt_dev as *mut c_void, tok0_src as *const c_void, std::mem::size_of::<u32>(), raw_stream, "h2d(draft_tok0)")?;
        }

        let mut draft_arr = [0u32; MTP_MAX_V];
        let mut target_arr = [0u32; MTP_MAX_V];
        let (t_draft, t_verify) = match &self.exec {
            MtpExecGraph::Fused(fused_exec) => {
                // Stage P2.8: Single fused graph `draft + ngram_gather_gpu + verify` with 1 single pinned D2H readback!
                fused_exec.launch(raw_stream, "launch(draft_and_verify_exec)")?;
                {
                    let (ft_dev, _g0) = self.d_fused_toks.device_ptr(&stream);
                    let host_ptr = self.host_toks_out.as_ptr();
                    memcpy_d2h_sync(
                        host_ptr as *mut c_void,
                        ft_dev as *const c_void,
                        2 * self.v_tokens * std::mem::size_of::<u32>(),
                        raw_stream,
                        "d2h(fused_draft_and_target_tokens)",
                    )?;
                    let toks = unsafe { std::slice::from_raw_parts(host_ptr as *const u32, 2 * self.v_tokens) };
                    draft_arr[..self.k_draft].copy_from_slice(&toks[1..=self.k_draft]);
                    target_arr[..self.v_tokens].copy_from_slice(&toks[self.v_tokens..2 * self.v_tokens]);
                }
                (None, profile.then(std::time::Instant::now))
            }
            MtpExecGraph::Separate { draft, verify } => {
                draft.launch(raw_stream, "launch(draft_exec)")?;

                // 3. Read back K drafted tokens [d_1..d_K] via pinned staging buffer.
                {
                    let (ft_dev, _g) = self.d_fused_toks.device_ptr(&stream);
                    let host_ptr = self.host_toks_out.as_ptr();
                    memcpy_d2h_sync(
                        host_ptr as *mut c_void,
                        (ft_dev + std::mem::size_of::<u32>() as u64) as *const c_void,
                        self.k_draft * std::mem::size_of::<u32>(),
                        raw_stream,
                        "d2h(draft_tokens)",
                    )?;
                    let toks = unsafe { std::slice::from_raw_parts(host_ptr as *const u32, self.k_draft) };
                    draft_arr[..self.k_draft].copy_from_slice(toks);
                }
                let t_draft = profile.then(std::time::Instant::now);

                // 4. Prepare V = K + 1 verify tokens [cur_tok, d_1, ..., d_K] + gather Ngram rows on CPU (reusing `self.ngram_buf`).
                let mut vp = MtpVerifyParams { tokens: [0u32; MTP_MAX_V], base_pos: [pos0, pos0, pos0], past_len: base_kv_len as i32 };
                vp.tokens[0] = cur_tok;
                vp.tokens[1..=self.k_draft].copy_from_slice(&draft_arr[..self.k_draft]);
                self.ngram_buf.clear();
                if self.has_ngram {
                    ngram_gather(&vp.tokens[..self.v_tokens], last2, &mut self.ngram_buf)?;
                    let expected = self.v_tokens * self.ngram_in * self.dtype.size_in_bytes();
                    ensure!(
                        self.ngram_buf.len() == expected && HOST_NGRAM_OFFSET + self.ngram_buf.len() <= self.host_verify_bytes,
                        "verify ngram buffer mismatch: got {} expected {expected}", self.ngram_buf.len()
                    );
                }
                let verify_ptr = self.host_verify.as_ptr();
                unsafe {
                    std::ptr::write(verify_ptr as *mut MtpVerifyParams, vp);
                    if !self.ngram_buf.is_empty() {
                        std::ptr::copy_nonoverlapping(self.ngram_buf.as_ptr(), verify_ptr.add(HOST_NGRAM_OFFSET), self.ngram_buf.len());
                    }
                }
                {
                    let (vp_dev, _g0) = self.d_verify_params.device_ptr_mut(&stream);
                    let (ng_dev, _g1) = self.d_verify_ngram_rows.device_ptr_mut(&stream);
                    memcpy_h2d_async(vp_dev as *mut c_void, verify_ptr as *const c_void, std::mem::size_of::<MtpVerifyParams>(), raw_stream, "h2d(verify_params)")?;
                    if !self.ngram_buf.is_empty() {
                        let ng_src = unsafe { verify_ptr.add(HOST_NGRAM_OFFSET) };
                        memcpy_h2d_async(ng_dev as *mut c_void, ng_src as *const c_void, self.ngram_buf.len(), raw_stream, "h2d(verify_ngram)")?;
                    }
                }

                // 5. Launch single-pass 40-layer `verify_exec` (T = V) and read back V target tokens via pinned buffer.
                verify.launch(raw_stream, "launch(verify_exec)")?;
                {
                    let (ft_dev, _g) = self.d_fused_toks.device_ptr(&stream);
                    let host_ptr = self.host_toks_out.as_ptr();
                    memcpy_d2h_sync(
                        host_ptr as *mut c_void,
                        (ft_dev + (self.v_tokens * std::mem::size_of::<u32>()) as u64) as *const c_void,
                        self.v_tokens * std::mem::size_of::<u32>(),
                        raw_stream,
                        "d2h(target_tokens)",
                    )?;
                    let toks = unsafe { std::slice::from_raw_parts(host_ptr as *const u32, self.v_tokens) };
                    target_arr[..self.v_tokens].copy_from_slice(toks);
                }
                let t_verify = profile.then(std::time::Instant::now);
                (t_draft, t_verify)
            }
        };

        // 6. Compute exact greedy acceptance count (optionally clamped by `force_accept` in tests).
        let mut accepted = 0usize;
        while accepted < self.k_draft && target_arr[accepted] == draft_arr[accepted] {
            accepted += 1;
        }
        if let Some(cap_acc) = force_accept {
            accepted = accepted.min(cap_acc);
        }

        // 7. Commit or zero-weight-read rollback of main `active_buf` to `L + accepted + 1`.
        if accepted < self.k_draft {
            let (src, _gs) = self.verify_backup.device_ptr(&stream);
            let (dst, _gd) = cs.active_buf.device_ptr_mut(&stream);
            memcpy_d2d_async(dst as *mut c_void, src as *const c_void, self.total_fixed_bytes, raw_stream)?;
            self.launch_commit_range(dst, base_kv_len, 0, accepted + 1)?;
        }
        cs.kv_len = base_kv_len + accepted + 1;

        // 8. Exact KV-only MTP catch-up.
        {
            let (act, _ga) = cs.active_buf.device_ptr_mut(&stream);
            let (mtps, _gm) = self.d_mtp_tail_per_step.device_ptr(&stream);
            memcpy_d2d_async((act + self.mtp_tail_offset) as *mut c_void, mtps as *const c_void, self.attn_tail_bytes, raw_stream)?;
        }
        for (i, &tok_i) in draft_arr[..accepted].iter().enumerate() {
            let pos_i = pos0 + 1 + i as u32;
            let cp = MtpCatchupParams { token_id: tok_i, pos: [pos_i, pos_i, pos_i], past_len: (base_kv_len + 1 + i) as i32, h_src_row: i as i32 };
            let slot_ptr = unsafe { self.host_catchup.as_ptr().add(i * self.host_catchup_slot_bytes) };
            unsafe { std::ptr::write(slot_ptr as *mut MtpCatchupParams, cp); }
            {
                let (cp_dev, _gc) = self.d_catchup_params.device_ptr_mut(&stream);
                memcpy_h2d_async(cp_dev as *mut c_void, slot_ptr as *const c_void, std::mem::size_of::<MtpCatchupParams>(), raw_stream, "h2d(catchup_params)")?;
            }
            self.catchup_exec.launch(raw_stream, "launch(catchup_exec)")?;
            let (act, _ga) = cs.active_buf.device_ptr(&stream);
            let (mtps, _gm) = self.d_mtp_tail_per_step.device_ptr_mut(&stream);
            memcpy_d2d_async(
                (mtps + ((i + 1) * self.attn_tail_bytes) as u64) as *mut c_void,
                (act + self.mtp_tail_offset) as *const c_void,
                self.attn_tail_bytes,
                raw_stream,
            )?;
        }
        cs.mtp_kv_len = base_kv_len + accepted + 1;

        if let (Some(t0), Some(tv)) = (t0, t_verify) {
            let _ = stream.synchronize();
            let t_end = std::time::Instant::now();
            if let Some(td) = t_draft {
                eprintln!(
                    "[mtp-prof K={}] acc={}/{} draft={:.2}ms verify={:.2}ms commit+catchup={:.2}ms total={:.2}ms",
                    self.k_draft, accepted, self.k_draft,
                    (td - t0).as_secs_f64() * 1000.0,
                    (tv - td).as_secs_f64() * 1000.0,
                    (t_end - tv).as_secs_f64() * 1000.0,
                    (t_end - t0).as_secs_f64() * 1000.0,
                );
            } else {
                eprintln!(
                    "[mtp-prof K={}] acc={}/{} fused={:.2}ms commit+catchup={:.2}ms total={:.2}ms",
                    self.k_draft, accepted, self.k_draft,
                    (tv - t0).as_secs_f64() * 1000.0,
                    (t_end - tv).as_secs_f64() * 1000.0,
                    (t_end - t0).as_secs_f64() * 1000.0,
                );
            }
        }

        Ok(SpecBatchResult {
            tokens: target_arr[..accepted + 1].to_vec(),
            draft_tokens: draft_arr[..self.k_draft].to_vec(),
            accepted,
            base_kv_len,
            base_pos: pos0,
        })
    }

    /// Rewinds `cs.active_buf` (including `mtp_tail`, `last_hidden`, `pending_h`) to exact `base_kv_len + prefix_steps`.
    pub fn rewind_active_to_prefix(&mut self, cs: &mut CudaState, base_kv_len: usize, prefix_steps: usize) -> Result<()> {
        ensure!(prefix_steps <= self.v_tokens, "prefix_steps {prefix_steps} > v_tokens {}", self.v_tokens);
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);
        {
            let (src, _gs) = self.verify_backup.device_ptr(&stream);
            let (dst, _gd) = cs.active_buf.device_ptr_mut(&stream);
            memcpy_d2d_async(dst as *mut c_void, src as *const c_void, self.total_fixed_bytes, raw_stream)?;
            if prefix_steps > 0 {
                self.launch_commit_range(dst, base_kv_len, 0, prefix_steps)?;
                let (mtps, _gm) = self.d_mtp_tail_per_step.device_ptr(&stream);
                memcpy_d2d_async(
                    (dst + self.mtp_tail_offset) as *mut c_void,
                    (mtps + ((prefix_steps - 1) * self.attn_tail_bytes) as u64) as *const c_void,
                    self.attn_tail_bytes,
                    raw_stream,
                )?;
            }
        }
        cs.kv_len = base_kv_len + prefix_steps;
        cs.mtp_kv_len = base_kv_len + prefix_steps;
        Ok(())
    }

    /// Incrementally materializes deferred snapshots `(pool_slot, prefix_steps)` into `pool`, leaving `cs.active_buf` untouched.
    pub fn materialize_deferred_snapshots(
        &mut self,
        pool: &mut CudaSnapshotPool,
        base_kv_len: usize,
        pending: &[(usize, usize)],
    ) -> Result<()> {
        if pending.is_empty() {
            return Ok(());
        }
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);
        let mat_addr = {
            let (src, _gs) = self.verify_backup.device_ptr(&stream);
            let (dst, _gd) = self.materialize_scratch.device_ptr_mut(&stream);
            memcpy_d2d_async(dst as *mut c_void, src as *const c_void, self.total_fixed_bytes, raw_stream)?;
            dst
        };
        let mut cur_step = 0usize;
        for &(slot, target_step) in pending {
            ensure!(target_step >= 1 && target_step <= self.v_tokens, "invalid deferred snapshot step {target_step}");
            ensure!(target_step >= cur_step, "deferred snapshots must be sorted by ascending prefix_steps");
            if target_step > cur_step {
                self.launch_commit_range(mat_addr, base_kv_len, cur_step, target_step)?;
                cur_step = target_step;
            }
            {
                let (mtps, _gm) = self.d_mtp_tail_per_step.device_ptr(&stream);
                memcpy_d2d_async(
                    (mat_addr + self.mtp_tail_offset) as *mut c_void,
                    (mtps + ((target_step - 1) * self.attn_tail_bytes) as u64) as *const c_void,
                    self.attn_tail_bytes,
                    raw_stream,
                )?;
            }
            pool.save_addr_to_slot(mat_addr, slot)?;
        }
        Ok(())
    }

    /// Read-only extraction of `(state_values, last_hidden)` at exact `base_kv_len + prefix_steps` without mutating `cs`.
    pub fn values_at_prefix(&self, cs: &CudaState, base_kv_len: usize, prefix_steps: usize) -> Result<(Vec<Tensor>, Tensor)> {
        ensure!(prefix_steps <= self.v_tokens, "values_at_prefix {prefix_steps} > v_tokens {}", self.v_tokens);
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);
        let mut tmp_buf = self.dev.alloc_zeros::<u8>(self.total_fixed_bytes)?;
        {
            let (src, _gs) = self.verify_backup.device_ptr(&stream);
            let (dst, _gd) = tmp_buf.device_ptr_mut(&stream);
            memcpy_d2d_async(dst as *mut c_void, src as *const c_void, self.total_fixed_bytes, raw_stream)?;
            if prefix_steps > 0 {
                self.launch_commit_range(dst, base_kv_len, 0, prefix_steps)?;
            }
        }
        Ok((cs.values_from_buf(&tmp_buf, base_kv_len + prefix_steps)?, cs.last_hidden_from_buf(&tmp_buf)?))
    }
}
