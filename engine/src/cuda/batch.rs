//! Adaptive parallel batched CUDA Graph decode (`CudaBatchDecodePlan`, `B = 2, 4, 8`) for
//! serving multiple concurrent BF16 sessions on one H200 with zero cross-tenant interference.
//!
//! Reuses existing `gemv_bf16`, `stream_mix_verify_v`, `add_back_hc_norm`, `verify_moe_v_masked`,
//! `lm_head`, and `verify_argmax_v` verbatim, and dispatches the 3 multi-slot stateful kernels
//! (`batch_gdn_decode`, `batch_attn_decode`, `batch_ngram_conv`) over per-lane device pointers in
//! `BatchDecodeParams`.
//!
//! See `Parallel Multi-User H200 Inference design.md` (Section 3).

use super::graph::{
    CUBLAS_WORKSPACE_BYTES, CublasHandle, CudaGraphExec, CudaRawStream, DecodePlanSpec, MixerPtrs, NgramGpuPtrs,
    PinnedDecodeModel, PinnedHostBuf, ScratchArena, SmPtrs,
};
use super::state::{CudaState, CudaStateLayout};
use super::{check_cuda, memcpy_d2h_sync, memcpy_h2d_async, set_device, stream_ptr};
use anyhow::{Result, ensure};
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use candle_core::{CudaDevice, DType, Tensor};
use std::ffi::{c_int, c_void};
use std::sync::{Arc, Mutex};

pub const BATCH_MAX_B: usize = 8;
pub const BATCH_BUCKETS: [usize; 4] = [2, 4, 6, 8];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BatchDecodeParams {
    pub valid_mask: u32,
    pub tokens: [u32; BATCH_MAX_B],
    pub pos: [[u32; 3]; BATCH_MAX_B],
    pub past_lens: [i32; BATCH_MAX_B],
    pub last2: [[u32; 2]; BATCH_MAX_B],
    pub active_buf_ptrs: [u64; BATCH_MAX_B],
    pub k_slab_ptrs: [u64; BATCH_MAX_B],
    pub v_slab_ptrs: [u64; BATCH_MAX_B],
    pub idx_slab_ptrs: [u64; BATCH_MAX_B],
    pub catchup_h_ptrs: [u64; BATCH_MAX_B],
}

impl Default for BatchDecodeParams {
    fn default() -> Self {
        Self {
            valid_mask: 0,
            tokens: [0; BATCH_MAX_B],
            pos: [[0; 3]; BATCH_MAX_B],
            past_lens: [0; BATCH_MAX_B],
            last2: [[0; 2]; BATCH_MAX_B],
            active_buf_ptrs: [0; BATCH_MAX_B],
            k_slab_ptrs: [0; BATCH_MAX_B],
            v_slab_ptrs: [0; BATCH_MAX_B],
            idx_slab_ptrs: [0; BATCH_MAX_B],
            catchup_h_ptrs: [0; BATCH_MAX_B],
        }
    }
}

unsafe extern "C" {
    fn qwen4_batch_embed_rope_f32(
        params: *const c_void, embed: *const c_void, inv_axis: *const i32, inv_freq: *const f32,
        h_out: *mut c_void, cos_out: *mut c_void, sin_out: *mut c_void,
        hidden: c_int, hc_count: c_int, rotary: c_int, batch_b: c_int, stream: *mut c_void,
    ) -> c_int;
    fn qwen4_batch_embed_rope_bf16(
        params: *const c_void, embed: *const c_void, inv_axis: *const i32, inv_freq: *const f32,
        h_out: *mut c_void, cos_out: *mut c_void, sin_out: *mut c_void,
        hidden: c_int, hc_count: c_int, rotary: c_int, batch_b: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_batch_ngram_gather_gpu_f32(
        params: *const c_void, shard_ptrs: *const u64, multipliers: *const i64,
        sizes: *const i64, offsets: *const i64, out: *mut c_void,
        batch_b: c_int, num_heads: c_int, per_ngram: c_int, part_rows: usize, width: c_int, eos: u32,
        stream: *mut c_void,
    ) -> c_int;
    fn qwen4_batch_ngram_gather_gpu_bf16(
        params: *const c_void, shard_ptrs: *const u64, multipliers: *const i64,
        sizes: *const i64, offsets: *const i64, out: *mut c_void,
        batch_b: c_int, num_heads: c_int, per_ngram: c_int, part_rows: usize, width: c_int, eos: u32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_batch_ngram_conv_f32(
        params: *const c_void, conv_in: *const c_void, gated: *const c_void, conv_w: *const c_void, out: *mut c_void,
        ngram_conv_offset: u64, wide: c_int, kernel_size: c_int, dilation: c_int, batch_b: c_int, stream: *mut c_void,
    ) -> c_int;
    fn qwen4_batch_ngram_conv_bf16(
        params: *const c_void, conv_in: *const c_void, gated: *const c_void, conv_w: *const c_void, out: *mut c_void,
        ngram_conv_offset: u64, wide: c_int, kernel_size: c_int, dilation: c_int, batch_b: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_batch_gdn_decode_f32(
        params: *const c_void, proj: *const c_void, conv_w: *const c_void, decay_w: *const f32,
        dt_bias: *const f32, norm_w: *const f32, scratch_mixed: *mut f32, scratch_y: *mut f32, out: *mut c_void,
        rec_mem_offset: u64, rec_conv_offset: u64,
        key_heads: c_int, heads: c_int, kd: c_int, vd: c_int, kernel_size: c_int, eps: f32, batch_b: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn qwen4_batch_gdn_decode_bf16(
        params: *const c_void, proj: *const c_void, conv_w: *const c_void, decay_w: *const f32,
        dt_bias: *const f32, norm_w: *const f32, scratch_mixed: *mut f32, scratch_y: *mut f32, out: *mut c_void,
        rec_mem_offset: u64, rec_conv_offset: u64,
        key_heads: c_int, heads: c_int, kd: c_int, vd: c_int, kernel_size: c_int, eps: f32, batch_b: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_batch_attn_decode_f32(
        params: *const c_void, proj: *const c_void, cos_in: *const c_void, sin_in: *const c_void,
        q_scale: *const f32, k_scale: *const f32, sq_scale: *const f32, sk_scale: *const f32,
        scratch_q: *mut c_void, scratch_sq: *mut f32, scratch_scores: *mut f32, scratch_sel: *mut c_int,
        scratch_lse: *mut f32, scratch_part_out: *mut f32, out: *mut c_void,
        kv_layer_byte_off: u64, idx_layer_byte_off: u64, tail_offset: u64,
        score_stride: c_int, heads: c_int, kv_heads: c_int, dim: c_int, search_heads: c_int, search_dim: c_int,
        rotary: c_int, limit: c_int, group: c_int, eps: f32, batch_b: c_int, stream: *mut c_void,
    ) -> c_int;
    fn qwen4_batch_attn_decode_bf16(
        params: *const c_void, proj: *const c_void, cos_in: *const c_void, sin_in: *const c_void,
        q_scale: *const f32, k_scale: *const f32, sq_scale: *const f32, sk_scale: *const f32,
        scratch_q: *mut c_void, scratch_sq: *mut f32, scratch_scores: *mut f32, scratch_sel: *mut c_int,
        scratch_lse: *mut f32, scratch_part_out: *mut f32, out: *mut c_void,
        kv_layer_byte_off: u64, idx_layer_byte_off: u64, tail_offset: u64,
        score_stride: c_int, heads: c_int, kv_heads: c_int, dim: c_int, search_heads: c_int, search_dim: c_int,
        rotary: c_int, limit: c_int, group: c_int, eps: f32, batch_b: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_batch_scatter_last_states_f32(
        params: *const c_void, final_h_wide: *const c_void, final_last_hidden: *const c_void,
        pending_h_offset: u64, last_hidden_offset: u64, wide: c_int, hidden: c_int, has_mtp: c_int, batch_b: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn qwen4_batch_scatter_last_states_bf16(
        params: *const c_void, final_h_wide: *const c_void, final_last_hidden: *const c_void,
        pending_h_offset: u64, last_hidden_offset: u64, wide: c_int, hidden: c_int, has_mtp: c_int, batch_b: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_moe_v_masked_f32(
        x: *const c_void, router_sg: *const c_void, gate_up: *const c_void, down: *const c_void,
        shared_gate_up: *const c_void, shared_down: *const c_void, valid_mask_ptr: *const u32,
        top_idx: *mut u32, top_w: *mut f32, shared_w: *mut f32,
        unique_e: *mut u32, unique_mask: *mut u32, unique_slot: *mut u8, num_unique: *mut i32,
        inter: *mut c_void, part_out: *mut c_void, out: *mut c_void,
        hidden: c_int, inner: c_int, num_experts: c_int, top_k: c_int, v_tokens: c_int, stream: *mut c_void,
    ) -> c_int;
    fn qwen4_verify_moe_v_masked_bf16(
        x: *const c_void, router_sg: *const c_void, gate_up: *const c_void, down: *const c_void,
        shared_gate_up: *const c_void, shared_down: *const c_void, valid_mask_ptr: *const u32,
        top_idx: *mut u32, top_w: *mut f32, shared_w: *mut f32,
        unique_e: *mut u32, unique_mask: *mut u32, unique_slot: *mut u8, num_unique: *mut i32,
        inter: *mut c_void, part_out: *mut c_void, out: *mut c_void,
        hidden: c_int, inner: c_int, num_experts: c_int, top_k: c_int, v_tokens: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_argmax_v_f32(
        logits: *const c_void, block_vals: *mut f32, block_idxs: *mut u32, out_ids: *mut u32,
        vocab: c_int, v_tokens: c_int, stream: *mut c_void,
    ) -> c_int;
    fn qwen4_verify_argmax_v_bf16(
        logits: *const c_void, block_vals: *mut f32, block_idxs: *mut u32, out_ids: *mut u32,
        vocab: c_int, v_tokens: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_ngram_gate_conv_norm_f32(
        x: *const c_void, k_raw: *const c_void, val: *const c_void,
        key_scale: *const f32, query_scale: *const f32, conv_scale: *const f32,
        gated_out: *mut c_void, conv_in_out: *mut c_void,
        tokens: c_int, hidden: c_int, streams: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;
    fn qwen4_ngram_gate_conv_norm_bf16(
        x: *const c_void, k_raw: *const c_void, val: *const c_void,
        key_scale: *const f32, query_scale: *const f32, conv_scale: *const f32,
        gated_out: *mut c_void, conv_in_out: *mut c_void,
        tokens: c_int, hidden: c_int, streams: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;
}

/// One lane's inputs for `CudaBatchDecodePlan::launch_batch`.
pub struct BatchLaneInput<'a> {
    pub token_id: u32,
    pub pos: [u32; 3],
    pub last2: [u32; 2],
    pub state: &'a mut CudaState,
    /// Optional host-gathered N-gram row bytes (only needed when `!plan.has_ngram_gpu()`).
    pub cpu_ngram_bytes: Option<&'a [u8]>,
}

/// Result of one batched decode step across `B` lanes (`greedy_tokens[b]` valid for active lanes).
pub struct BatchStepOutput {
    pub greedy_tokens: [u32; BATCH_MAX_B],
}

#[derive(Clone, Copy)]
struct BatchSharedPtrs {
    p_inv_axis: u64,
    p_inv_freq: u64,
    p_h_a: u64,
    p_h_b: u64,
    p_cos: u64,
    p_sin: u64,
    p_sm_normed: u64,
    p_sm_low: u64,
    p_mixed: u64,
    p_back: u64,
    p_layer_out: u64,
    p_ng_k: u64,
    p_ng_v: u64,
    p_ng_gated: u64,
    p_ng_cin: u64,
    p_gdn_proj: u64,
    p_gdn_mixed: u64,
    p_gdn_y_f32: u64,
    p_gdn_gated: u64,
    p_attn_proj: u64,
    p_attn_q: u64,
    p_attn_sq: u64,
    p_attn_scores: u64,
    p_attn_sel: u64,
    p_attn_lse: u64,
    p_attn_part: u64,
    p_attn_y: u64,
    p_moe_router: u64,
    p_moe_top_idx: u64,
    p_moe_top_w: u64,
    p_moe_shared_w: u64,
    p_moe_ue: u64,
    p_moe_um: u64,
    p_moe_us: u64,
    p_moe_nu: u64,
    p_moe_inter: u64,
    p_moe_part_out: u64,
    p_logits: u64,
    p_am_vals: u64,
    p_am_idxs: u64,
    score_stride: usize,
}

/// Shared VRAM resources (1 `dummy_active_buf`, 1 `CublasHandle` + workspace, 1 `ScratchArena`)
/// reused across `plan_2`, `plan_4`, `plan_6`, and `plan_8` buckets — saving ~250–360 MiB VRAM!
pub struct BatchSharedResources {
    dev: CudaDevice,
    dtype: DType,
    max_b: usize,
    total_fixed_bytes: usize,
    total_vram_bytes: usize,
    // Drop `cublas` before `_arena` so workspace outlives the cuBLAS handle.
    cublas: Mutex<CublasHandle>,
    dummy_active_buf: CudaSlice<u8>,
    dummy_kv_slab: CudaSlice<u8>,
    dummy_idx_slab: CudaSlice<f32>,
    ptrs: BatchSharedPtrs,
    _arena: ScratchArena,
}

unsafe impl Send for BatchSharedResources {}
unsafe impl Sync for BatchSharedResources {}

impl BatchSharedResources {
    pub fn new(spec: &DecodePlanSpec, layout: &CudaStateLayout, dev: &CudaDevice, max_b: usize) -> Result<Arc<Self>> {
        ensure!((2..=BATCH_MAX_B).contains(&max_b), "max_b must be in 2..={BATCH_MAX_B}, got {max_b}");
        set_device(dev)?;
        let dtype = spec.dtype;
        ensure!(matches!(dtype, DType::F32 | DType::BF16), "BatchSharedResources supports F32/BF16");
        let dt_b = dtype.size_in_bytes();
        let (hidden, hc, vocab, rotary) = (spec.hidden, spec.hc_count, spec.vocab_size, spec.rotary);
        let wide = hidden * hc;

        let pinned = PinnedDecodeModel::pin(spec, dev, layout.cap)?;
        let m = &pinned.max;

        let dummy_active_buf = dev.alloc_zeros::<u8>(layout.total_fixed_bytes)?;
        let dummy_kv_slab = dev.alloc_zeros::<u8>(4096)?;
        let dummy_idx_slab = dev.alloc_zeros::<f32>(64)?;

        let mut arena = ScratchArena::default();
        let mut tracked_bytes = layout.total_fixed_bytes + 4096 + 64 * 4;
        let mut alloc = |bytes: usize| -> Result<u64> {
            let n = bytes.max(256);
            tracked_bytes += n;
            arena.alloc_u8(dev, n)
        };

        let p_cublas_ws = alloc(CUBLAS_WORKSPACE_BYTES)?;
        let (p_inv_axis, p_inv_freq) = arena.upload_inv_freq(dev, &spec.inv_freq)?;

        let p_h_a = alloc(max_b * wide * dt_b)?;
        let p_h_b = alloc(max_b * wide * dt_b)?;
        let p_cos = alloc(max_b * rotary * dt_b)?;
        let p_sin = alloc(max_b * rotary * dt_b)?;

        let p_sm_normed = alloc(max_b * wide * dt_b)?;
        let p_sm_low = alloc(max_b * m.lowrank.max(1) * dt_b)?;
        let p_mixed = alloc(max_b * hidden * dt_b)?;
        let p_back = alloc(max_b * hc * dt_b)?;
        let p_layer_out = alloc(max_b * hidden * dt_b)?;

        let p_ng_k = alloc((max_b * wide * dt_b).max(16))?;
        let p_ng_v = alloc((max_b * hidden * dt_b).max(16))?;
        let p_ng_gated = alloc((max_b * wide * dt_b).max(16))?;
        let p_ng_cin = alloc((max_b * wide * dt_b).max(16))?;

        let p_gdn_proj = alloc((max_b * m.gdn_proj.max(1) * dt_b).max(16))?;
        let p_gdn_mixed = alloc((max_b * m.gdn_qkv.max(1) * 4).max(16))?;
        let p_gdn_y_f32 = alloc((max_b * m.gdn_z.max(1) * 4).max(16))?;
        let p_gdn_gated = alloc((max_b * m.gdn_z.max(1) * dt_b).max(16))?;

        let p_attn_proj = alloc((max_b * m.attn_proj.max(1) * dt_b).max(16))?;
        let p_attn_q = alloc((max_b * m.attn_q.max(1) * dt_b).max(16))?;
        let p_attn_sq = alloc((max_b * m.attn_sq.max(1) * 4).max(16))?;
        let score_stride = m.attn_complete_groups.max(1);
        let p_attn_scores = alloc((max_b * score_stride * 4).max(16))?;
        let p_attn_sel = alloc((max_b * m.attn_sel.max(1) * 4).max(16))?;
        // B < 4 uses 64 splits (max 3*64=192); B >= 4 uses 16 splits (max 8*16=128) — fits both!
        let attn_split_slots = if max_b >= 4 { (max_b * 16).max(3 * 64) } else { max_b * 64 };
        let p_attn_lse = alloc((attn_split_slots * m.attn_heads.max(1) * 4).max(16))?;
        let p_attn_part = alloc((attn_split_slots * m.attn_q.max(1) * 4).max(16))?;
        let p_attn_y = alloc((max_b * m.attn_q.max(1) * dt_b).max(16))?;

        let max_u = max_b * m.moe_top_k.max(1) + 1;
        let p_moe_router = alloc((max_b * (m.moe_experts + 1).max(1) * dt_b).max(16))?;
        let p_moe_top_idx = alloc((max_b * m.moe_top_k.max(1) * 4).max(16))?;
        let p_moe_top_w = alloc((max_b * m.moe_top_k.max(1) * 4).max(16))?;
        let p_moe_shared_w = alloc((max_b * 4).max(16))?;
        let p_moe_ue = alloc((max_u * 4).max(16))?;
        let p_moe_um = alloc((max_u * 4).max(16))?;
        let p_moe_us = alloc((max_u * BATCH_MAX_B).max(16))?;
        let p_moe_nu = alloc(16)?;
        let p_moe_inter = alloc((max_b * (m.moe_top_k + 1).max(1) * m.moe_inner.max(1) * dt_b).max(16))?;
        let p_moe_part_out = alloc((max_b * (m.moe_top_k + 1).max(1) * hidden * dt_b).max(16))?;

        let p_logits = alloc(max_b * vocab * dt_b)?;
        let p_am_vals = alloc(max_b * 64 * 4)?;
        let p_am_idxs = alloc(max_b * 64 * 4)?;

        let default_stream = dev.cuda_stream();
        default_stream.synchronize()?;
        let cublas = CublasHandle::new(p_cublas_ws, CUBLAS_WORKSPACE_BYTES, stream_ptr(&default_stream))?;

        Ok(Arc::new(Self {
            dev: dev.clone(),
            dtype,
            max_b,
            total_fixed_bytes: layout.total_fixed_bytes,
            total_vram_bytes: tracked_bytes,
            cublas: Mutex::new(cublas),
            dummy_active_buf,
            dummy_kv_slab,
            dummy_idx_slab,
            ptrs: BatchSharedPtrs {
                p_inv_axis, p_inv_freq, p_h_a, p_h_b, p_cos, p_sin,
                p_sm_normed, p_sm_low, p_mixed, p_back, p_layer_out,
                p_ng_k, p_ng_v, p_ng_gated, p_ng_cin,
                p_gdn_proj, p_gdn_mixed, p_gdn_y_f32, p_gdn_gated,
                p_attn_proj, p_attn_q, p_attn_sq, p_attn_scores, p_attn_sel, p_attn_lse, p_attn_part, p_attn_y,
                p_moe_router, p_moe_top_idx, p_moe_top_w, p_moe_shared_w,
                p_moe_ue, p_moe_um, p_moe_us, p_moe_nu, p_moe_inter, p_moe_part_out,
                p_logits, p_am_vals, p_am_idxs, score_stride,
            },
            _arena: arena,
        }))
    }

    pub fn max_b(&self) -> usize {
        self.max_b
    }

    pub fn total_vram_bytes(&self) -> usize {
        self.total_vram_bytes
    }

    pub fn dummy_active_buf_addr(&self) -> u64 {
        let st = self.dev.cuda_stream();
        self.dummy_active_buf.device_ptr(&st).0
    }
}

/// Pre-captured static CUDA Graph for `B ∈ {2, 4, 6, 8}` simultaneous independent user slots.
pub struct CudaBatchDecodePlan {
    dev: CudaDevice,
    dtype: DType,
    batch_b: usize,
    vocab_size: usize,
    ngram_row_bytes: usize,
    has_ngram: bool,

    exec: CudaGraphExec,
    host_params: PinnedHostBuf,
    host_ngram: PinnedHostBuf,
    host_logits_row: Vec<u8>,

    d_params: CudaSlice<u8>,
    d_ngram_rows: CudaSlice<u8>,
    d_next_toks: CudaSlice<u32>,
    p_logits: u64,

    shared: Arc<BatchSharedResources>,
    _keep_alive: Vec<Tensor>,
    _keep_ngram_gpu: Vec<NgramGpuPtrs>,
}

unsafe impl Send for CudaBatchDecodePlan {}

impl Drop for CudaBatchDecodePlan {
    fn drop(&mut self) {
        let _ = set_device(&self.dev);
        let _ = self.dev.cuda_stream().synchronize();
    }
}

impl CudaBatchDecodePlan {
    pub fn batch_b(&self) -> usize {
        self.batch_b
    }

    pub fn has_ngram_gpu(&self) -> bool {
        !self._keep_ngram_gpu.is_empty()
    }

    pub fn shared_resources(&self) -> &Arc<BatchSharedResources> {
        &self.shared
    }

    pub fn build(spec: &DecodePlanSpec, layout: &CudaStateLayout, dev: &CudaDevice, batch_b: usize) -> Result<Self> {
        let shared = BatchSharedResources::new(spec, layout, dev, batch_b)?;
        Self::build_shared(spec, layout, dev, batch_b, shared)
    }

    /// Captures a `batch_b` CUDA Graph reusing `shared` (`dummy_active_buf` + `CublasHandle` + `ScratchArena`).
    pub fn build_shared(
        spec: &DecodePlanSpec,
        layout: &CudaStateLayout,
        dev: &CudaDevice,
        batch_b: usize,
        shared: Arc<BatchSharedResources>,
    ) -> Result<Self> {
        ensure!((2..=BATCH_MAX_B).contains(&batch_b), "batch_b must be in 2..={BATCH_MAX_B}, got {batch_b}");
        ensure!(batch_b <= shared.max_b, "batch_b {batch_b} exceeds shared.max_b {}", shared.max_b);
        ensure!(spec.dtype == shared.dtype, "batch plan dtype {:?} != shared {:?}", spec.dtype, shared.dtype);
        ensure!(
            layout.total_fixed_bytes == shared.total_fixed_bytes,
            "layout.total_fixed_bytes {} != shared {}",
            layout.total_fixed_bytes,
            shared.total_fixed_bytes
        );
        set_device(dev)?;
        let dtype = spec.dtype;
        ensure!(matches!(dtype, DType::F32 | DType::BF16), "CudaBatchDecodePlan supports F32/BF16");
        let dt_b = dtype.size_in_bytes();
        let (hidden, hc, vocab, rotary) = (spec.hidden, spec.hc_count, spec.vocab_size, spec.rotary);
        let wide = hidden * hc;

        let pinned = PinnedDecodeModel::pin(spec, dev, layout.cap)?;
        let m = &pinned.max;
        let ngram_row_bytes = m.ngram_in * dt_b;
        let has_ngram = m.has_ngram;

        let host_params = PinnedHostBuf::new(std::mem::size_of::<BatchDecodeParams>().max(64), "batch params host")?;
        let host_ngram = PinnedHostBuf::new((batch_b * ngram_row_bytes).max(64), "batch ngram host")?;
        let mut d_params = dev.alloc_zeros::<u8>(std::mem::size_of::<BatchDecodeParams>().max(64))?;
        let mut d_ngram_rows = dev.alloc_zeros::<u8>((batch_b * ngram_row_bytes).max(64))?;
        let mut d_next_toks = dev.alloc_zeros::<u32>(batch_b)?;

        let BatchSharedPtrs {
            p_inv_axis, p_inv_freq, p_h_a, p_h_b, p_cos, p_sin,
            p_sm_normed, p_sm_low, p_mixed, p_back, p_layer_out,
            p_ng_k, p_ng_v, p_ng_gated, p_ng_cin,
            p_gdn_proj, p_gdn_mixed, p_gdn_y_f32, p_gdn_gated,
            p_attn_proj, p_attn_q, p_attn_sq, p_attn_scores, p_attn_sel, p_attn_lse, p_attn_part, p_attn_y,
            p_moe_router, p_moe_top_idx, p_moe_top_w, p_moe_shared_w,
            p_moe_ue, p_moe_um, p_moe_us, p_moe_nu, p_moe_inter, p_moe_part_out,
            p_logits, p_am_vals, p_am_idxs, score_stride,
        } = shared.ptrs;

        let default_stream = dev.cuda_stream();
        let (p_params, _gp) = d_params.device_ptr_mut(&default_stream);
        let (p_ng_rows, _gn) = d_ngram_rows.device_ptr_mut(&default_stream);
        let (p_out_toks, _gt) = d_next_toks.device_ptr_mut(&default_stream);
        drop(_gp);
        drop(_gn);
        drop(_gt);

        // Synchronize Candle's default stream so all scratch/weight allocations are visible to `cap_stream`,
        // then lock the shared `CublasHandle` exclusively for warmup + graph capture.
        default_stream.synchronize()?;
        let cap_stream = CudaRawStream::new_nonblocking()?;
        let raw_stream = cap_stream.raw();
        let cublas = shared.cublas.lock().unwrap_or_else(|e| e.into_inner());
        cublas.set_stream(raw_stream)?;

        let exec_res: Result<CudaGraphExec> = (|| {
            let gemm = |x: u64, w: u64, y: u64, m_rows: usize, n_cols: usize, k_dim: usize, trans_w: bool| -> Result<()> {
                cublas.gemm(c_int::from(trans_w), x, w, y, m_rows, n_cols, k_dim, dtype)
            };

            let linear_nk = |x: u64, w_nk: u64, y: u64, n_out: usize, k_in: usize| -> Result<()> {
                cublas.linear_nk(x, w_nk, y, batch_b, n_out, k_in, dtype, raw_stream)
            };

            {
            let mut warmed_ng = false;
            let mut warmed_rec = false;
            let mut warmed_attn = false;
            let mut warmed_moe = false;
            for l in &pinned.layers {
                if !warmed_ng
                    && let Some(ng) = &l.ngram
                {
                    gemm(p_ng_rows, ng.key_w, p_ng_k, batch_b, wide, ng.ngram_in, false)?;
                    gemm(p_ng_rows, ng.val_w, p_ng_v, batch_b, hidden, ng.ngram_in, false)?;
                    warmed_ng = true;
                }
                match &l.mixer {
                    MixerPtrs::Rec(r) if !warmed_rec => {
                        let proj_cols = 2 * r.key_heads * r.kd + 2 * r.heads * r.vd + 2 * r.heads;
                        linear_nk(p_mixed, r.in_proj_all, p_gdn_proj, proj_cols, hidden)?;
                        linear_nk(p_gdn_gated, r.out_w, p_layer_out, hidden, r.heads * r.vd)?;
                        warmed_rec = true;
                    }
                    MixerPtrs::Attn(a) if !warmed_attn => {
                        linear_nk(p_mixed, a.qkv_search_proj, p_attn_proj, a.proj_cols(), hidden)?;
                        linear_nk(p_attn_y, a.out_w, p_layer_out, hidden, a.heads * a.dim)?;
                        warmed_attn = true;
                    }
                    _ => {}
                }
                if !warmed_moe {
                    linear_nk(p_mixed, l.moe.router_sg, p_moe_router, l.moe.num_experts + 1, hidden)?;
                    warmed_moe = true;
                }
            }
            gemm(p_mixed, pinned.lm_head_p, p_logits, batch_b, vocab, hidden, false)?;
            cap_stream.sync("batch cublas warmup")?;
        }

        let run_sm = |sm: &SmPtrs, x: u64, mixed_out: u64, back_out: *mut c_void, skip_norm: bool| -> Result<()> {
            let rc = unsafe {
                super::qwen4_stream_mix_verify_v(
                    dtype,
                    x as *const c_void,
                    sm.scale as *const c_void,
                    sm.db as *const c_void,
                    sm.up as *const c_void,
                    p_sm_normed as *mut c_void,
                    p_sm_low as *mut c_void,
                    mixed_out as *mut c_void,
                    back_out,
                    batch_b as c_int,
                    hidden as c_int,
                    sm.lowrank as c_int,
                    sm.streams as c_int,
                    sm.eps,
                    skip_norm as c_int,
                    raw_stream,
                )
            };
            check_cuda(rc, "batch stream_mix_verify_v")
        };

        let run_add_back = |streams_in: u64, dst: u64| -> Result<()> {
            let rc = unsafe {
                super::qwen4_add_back(
                    dtype,
                    streams_in as *const c_void,
                    p_layer_out as *const c_void,
                    p_back as *const c_void,
                    dst as *mut c_void,
                    batch_b as c_int,
                    hidden as c_int,
                    hc as c_int,
                    raw_stream,
                )
            };
            check_cuda(rc, "batch add_back")
        };

        let run_add_back_hc_norm = |streams_in: u64, h_out: u64, next_sm: &SmPtrs| -> Result<()> {
            let rc = unsafe {
                super::qwen4_add_back_hc_norm(
                    dtype,
                    streams_in as *const c_void,
                    p_layer_out as *const c_void,
                    p_back as *const c_void,
                    next_sm.scale as *const c_void,
                    h_out as *mut c_void,
                    p_sm_normed as *mut c_void,
                    batch_b as c_int,
                    hidden as c_int,
                    hc as c_int,
                    next_sm.eps,
                    raw_stream,
                )
            };
            check_cuda(rc, "batch add_back_hc_norm")
        };

        let exec = CudaGraphExec::capture(raw_stream, "batch_decode", || {
            let rc = unsafe {
                match dtype {
                    DType::F32 => qwen4_batch_embed_rope_f32(
                        p_params as *const c_void, pinned.embed_p as *const c_void,
                        p_inv_axis as *const i32, p_inv_freq as *const f32,
                        p_h_a as *mut c_void, p_cos as *mut c_void, p_sin as *mut c_void,
                        hidden as c_int, hc as c_int, rotary as c_int, batch_b as c_int, raw_stream,
                    ),
                    DType::BF16 => qwen4_batch_embed_rope_bf16(
                        p_params as *const c_void, pinned.embed_p as *const c_void,
                        p_inv_axis as *const i32, p_inv_freq as *const f32,
                        p_h_a as *mut c_void, p_cos as *mut c_void, p_sin as *mut c_void,
                        hidden as c_int, hc as c_int, rotary as c_int, batch_b as c_int, raw_stream,
                    ),
                    _ => unreachable!(),
                }
            };
            check_cuda(rc, "batch embed_rope")?;

            let (mut cur_h, mut alt_h) = (p_h_a, p_h_b);
            let mut prenormed = false;

            for (layer_idx, l) in pinned.layers.iter().enumerate() {
                if let Some(ng) = &l.ngram {
                    if let Some(gpu) = &ng.gpu {
                        let rc = unsafe {
                            match dtype {
                                DType::F32 => qwen4_batch_ngram_gather_gpu_f32(
                                    p_params as *const c_void, gpu.shard_ptrs as *const u64,
                                    gpu.multipliers as *const i64, gpu.sizes as *const i64,
                                    gpu.offsets as *const i64, p_ng_rows as *mut c_void,
                                    batch_b as c_int, gpu.num_heads as c_int, gpu.per_ngram as c_int,
                                    gpu.part_rows, gpu.width as c_int, gpu.eos, raw_stream,
                                ),
                                DType::BF16 => qwen4_batch_ngram_gather_gpu_bf16(
                                    p_params as *const c_void, gpu.shard_ptrs as *const u64,
                                    gpu.multipliers as *const i64, gpu.sizes as *const i64,
                                    gpu.offsets as *const i64, p_ng_rows as *mut c_void,
                                    batch_b as c_int, gpu.num_heads as c_int, gpu.per_ngram as c_int,
                                    gpu.part_rows, gpu.width as c_int, gpu.eos, raw_stream,
                                ),
                                _ => unreachable!(),
                            }
                        };
                        check_cuda(rc, "batch ngram_gather_gpu")?;
                    }
                    gemm(p_ng_rows, ng.key_w, p_ng_k, batch_b, wide, ng.ngram_in, false)?;
                    gemm(p_ng_rows, ng.val_w, p_ng_v, batch_b, hidden, ng.ngram_in, false)?;
                    let rc_g = unsafe {
                        match dtype {
                            DType::F32 => qwen4_ngram_gate_conv_norm_f32(
                                cur_h as *const c_void, p_ng_k as *const c_void, p_ng_v as *const c_void,
                                ng.key_scale as *const f32, ng.query_scale as *const f32, ng.conv_scale as *const f32,
                                p_ng_gated as *mut c_void, p_ng_cin as *mut c_void,
                                batch_b as c_int, hidden as c_int, ng.streams as c_int, ng.eps, raw_stream,
                            ),
                            DType::BF16 => qwen4_ngram_gate_conv_norm_bf16(
                                cur_h as *const c_void, p_ng_k as *const c_void, p_ng_v as *const c_void,
                                ng.key_scale as *const f32, ng.query_scale as *const f32, ng.conv_scale as *const f32,
                                p_ng_gated as *mut c_void, p_ng_cin as *mut c_void,
                                batch_b as c_int, hidden as c_int, ng.streams as c_int, ng.eps, raw_stream,
                            ),
                            _ => unreachable!(),
                        }
                    };
                    check_cuda(rc_g, "batch ngram_gate_conv_norm")?;
                    let ng_off = layout.ngram_conv_offset.expect("ngram_conv_offset") as u64;
                    let rc_c = unsafe {
                        match dtype {
                            DType::F32 => qwen4_batch_ngram_conv_f32(
                                p_params as *const c_void, p_ng_cin as *const c_void, p_ng_gated as *const c_void,
                                ng.conv_w as *const c_void, alt_h as *mut c_void,
                                ng_off, wide as c_int, ng.kernel_size as c_int, ng.dilation as c_int, batch_b as c_int, raw_stream,
                            ),
                            DType::BF16 => qwen4_batch_ngram_conv_bf16(
                                p_params as *const c_void, p_ng_cin as *const c_void, p_ng_gated as *const c_void,
                                ng.conv_w as *const c_void, alt_h as *mut c_void,
                                ng_off, wide as c_int, ng.kernel_size as c_int, ng.dilation as c_int, batch_b as c_int, raw_stream,
                            ),
                            _ => unreachable!(),
                        }
                    };
                    check_cuda(rc_c, "batch ngram_conv")?;
                    // Residual add: cur_h += alt_h
                    let rc_add = unsafe {
                        match dtype {
                            DType::F32 => super::qwen4_graph_add_inplace_f32(cur_h as *mut c_void, alt_h as *const c_void, (batch_b * wide) as c_int, raw_stream),
                            DType::BF16 => super::qwen4_graph_add_inplace_bf16(cur_h as *mut c_void, alt_h as *const c_void, (batch_b * wide) as c_int, raw_stream),
                            _ => unreachable!(),
                        }
                    };
                    check_cuda(rc_add, "batch ngram add_inplace")?;
                    prenormed = false;
                }

                run_sm(&l.mix_in, cur_h, p_mixed, p_back as *mut c_void, prenormed)?;
                match &l.mixer {
                    MixerPtrs::Rec(r) => {
                        let proj_cols = 2 * r.key_heads * r.kd + 2 * r.heads * r.vd + 2 * r.heads;
                        linear_nk(p_mixed, r.in_proj_all, p_gdn_proj, proj_cols, hidden)?;
                        let mem_off = layout.rec_mem_offsets[r.rec_idx] as u64;
                        let conv_off = layout.rec_conv_offsets[r.rec_idx] as u64;
                        let rc = unsafe {
                            match dtype {
                                DType::F32 => qwen4_batch_gdn_decode_f32(
                                    p_params as *const c_void, p_gdn_proj as *const c_void, r.conv_w as *const c_void,
                                    r.decay as *const f32, r.dt_bias as *const f32, r.norm as *const f32,
                                    p_gdn_mixed as *mut f32, p_gdn_y_f32 as *mut f32, p_gdn_gated as *mut c_void,
                                    mem_off, conv_off, r.key_heads as c_int, r.heads as c_int, r.kd as c_int,
                                    r.vd as c_int, r.kernel_size as c_int, r.eps, batch_b as c_int, raw_stream,
                                ),
                                DType::BF16 => qwen4_batch_gdn_decode_bf16(
                                    p_params as *const c_void, p_gdn_proj as *const c_void, r.conv_w as *const c_void,
                                    r.decay as *const f32, r.dt_bias as *const f32, r.norm as *const f32,
                                    p_gdn_mixed as *mut f32, p_gdn_y_f32 as *mut f32, p_gdn_gated as *mut c_void,
                                    mem_off, conv_off, r.key_heads as c_int, r.heads as c_int, r.kd as c_int,
                                    r.vd as c_int, r.kernel_size as c_int, r.eps, batch_b as c_int, raw_stream,
                                ),
                                _ => unreachable!(),
                            }
                        };
                        check_cuda(rc, "batch gdn_decode")?;
                        linear_nk(p_gdn_gated, r.out_w, p_layer_out, hidden, r.heads * r.vd)?;
                    }
                    MixerPtrs::Attn(a) => {
                        linear_nk(p_mixed, a.qkv_search_proj, p_attn_proj, a.proj_cols(), hidden)?;
                        let kv_off = (a.attn_idx * layout.kv_layer_bytes) as u64;
                        let idx_off = (a.attn_idx * layout.index_layer_elems * 4) as u64;
                        let tail_off = layout.attn_tail_offsets[a.attn_idx] as u64;
                        let rc = unsafe {
                            match dtype {
                                DType::F32 => qwen4_batch_attn_decode_f32(
                                    p_params as *const c_void, p_attn_proj as *const c_void,
                                    p_cos as *const c_void, p_sin as *const c_void,
                                    a.q_scale as *const f32, a.k_scale as *const f32,
                                    a.sq_scale as *const f32, a.sk_scale as *const f32,
                                    p_attn_q as *mut c_void, p_attn_sq as *mut f32, p_attn_scores as *mut f32,
                                    p_attn_sel as *mut c_int, p_attn_lse as *mut f32, p_attn_part as *mut f32,
                                    p_attn_y as *mut c_void, kv_off, idx_off, tail_off,
                                    score_stride as c_int, a.heads as c_int, a.kv_heads as c_int, a.dim as c_int,
                                    a.search_heads as c_int, a.search_dim as c_int, rotary as c_int,
                                    a.limit as c_int, a.group as c_int, a.eps, batch_b as c_int, raw_stream,
                                ),
                                DType::BF16 => qwen4_batch_attn_decode_bf16(
                                    p_params as *const c_void, p_attn_proj as *const c_void,
                                    p_cos as *const c_void, p_sin as *const c_void,
                                    a.q_scale as *const f32, a.k_scale as *const f32,
                                    a.sq_scale as *const f32, a.sk_scale as *const f32,
                                    p_attn_q as *mut c_void, p_attn_sq as *mut f32, p_attn_scores as *mut f32,
                                    p_attn_sel as *mut c_int, p_attn_lse as *mut f32, p_attn_part as *mut f32,
                                    p_attn_y as *mut c_void, kv_off, idx_off, tail_off,
                                    score_stride as c_int, a.heads as c_int, a.kv_heads as c_int, a.dim as c_int,
                                    a.search_heads as c_int, a.search_dim as c_int, rotary as c_int,
                                    a.limit as c_int, a.group as c_int, a.eps, batch_b as c_int, raw_stream,
                                ),
                                _ => unreachable!(),
                            }
                        };
                        check_cuda(rc, "batch attn_decode")?;
                        linear_nk(p_attn_y, a.out_w, p_layer_out, hidden, a.heads * a.dim)?;
                    }
                }

                run_add_back_hc_norm(cur_h, alt_h, &l.moe_in)?;
                std::mem::swap(&mut cur_h, &mut alt_h);

                run_sm(&l.moe_in, cur_h, p_mixed, p_back as *mut c_void, true)?;
                linear_nk(p_mixed, l.moe.router_sg, p_moe_router, l.moe.num_experts + 1, hidden)?;
                // `valid_mask` is the first field (offset 0) of `BatchDecodeParams`.
                let rc_moe = unsafe {
                    match dtype {
                        DType::F32 => qwen4_verify_moe_v_masked_f32(
                            p_mixed as *const c_void, p_moe_router as *const c_void,
                            l.moe.gate_up as *const c_void, l.moe.down as *const c_void,
                            l.moe.shared_gu as *const c_void, l.moe.shared_down as *const c_void,
                            p_params as *const u32,
                            p_moe_top_idx as *mut u32, p_moe_top_w as *mut f32, p_moe_shared_w as *mut f32,
                            p_moe_ue as *mut u32, p_moe_um as *mut u32, p_moe_us as *mut u8, p_moe_nu as *mut i32,
                            p_moe_inter as *mut c_void, p_moe_part_out as *mut c_void, p_layer_out as *mut c_void,
                            hidden as c_int, l.moe.inner as c_int, l.moe.num_experts as c_int,
                            l.moe.top_k as c_int, batch_b as c_int, raw_stream,
                        ),
                        DType::BF16 => qwen4_verify_moe_v_masked_bf16(
                            p_mixed as *const c_void, p_moe_router as *const c_void,
                            l.moe.gate_up as *const c_void, l.moe.down as *const c_void,
                            l.moe.shared_gu as *const c_void, l.moe.shared_down as *const c_void,
                            p_params as *const u32,
                            p_moe_top_idx as *mut u32, p_moe_top_w as *mut f32, p_moe_shared_w as *mut f32,
                            p_moe_ue as *mut u32, p_moe_um as *mut u32, p_moe_us as *mut u8, p_moe_nu as *mut i32,
                            p_moe_inter as *mut c_void, p_moe_part_out as *mut c_void, p_layer_out as *mut c_void,
                            hidden as c_int, l.moe.inner as c_int, l.moe.num_experts as c_int,
                            l.moe.top_k as c_int, batch_b as c_int, raw_stream,
                        ),
                        _ => unreachable!(),
                    }
                };
                check_cuda(rc_moe, "batch verify_moe_v_masked")?;

                if let Some(next_l) = pinned.layers.get(layer_idx + 1) {
                    if next_l.ngram.is_none() {
                        run_add_back_hc_norm(cur_h, alt_h, &next_l.mix_in)?;
                        std::mem::swap(&mut cur_h, &mut alt_h);
                        prenormed = true;
                    } else {
                        run_add_back(cur_h, alt_h)?;
                        std::mem::swap(&mut cur_h, &mut alt_h);
                        prenormed = false;
                    }
                } else {
                    run_add_back_hc_norm(cur_h, alt_h, &pinned.last_mix)?;
                    std::mem::swap(&mut cur_h, &mut alt_h);
                }
            }

            run_sm(&pinned.last_mix, cur_h, p_mixed, std::ptr::null_mut(), true)?;
            let pend_off = layout.pending_h_offset.unwrap_or(0) as u64;
            let last_off = layout.last_hidden_offset as u64;
            let rc_sc = unsafe {
                match dtype {
                    DType::F32 => qwen4_batch_scatter_last_states_f32(
                        p_params as *const c_void, cur_h as *const c_void, p_mixed as *const c_void,
                        pend_off, last_off, wide as c_int, hidden as c_int, layout.has_mtp as c_int, batch_b as c_int, raw_stream,
                    ),
                    DType::BF16 => qwen4_batch_scatter_last_states_bf16(
                        p_params as *const c_void, cur_h as *const c_void, p_mixed as *const c_void,
                        pend_off, last_off, wide as c_int, hidden as c_int, layout.has_mtp as c_int, batch_b as c_int, raw_stream,
                    ),
                    _ => unreachable!(),
                }
            };
            check_cuda(rc_sc, "batch scatter_last_states")?;

            gemm(p_mixed, pinned.lm_head_p, p_logits, batch_b, vocab, hidden, false)?;
            let rc_am = unsafe {
                match dtype {
                    DType::F32 => qwen4_verify_argmax_v_f32(
                        p_logits as *const c_void, p_am_vals as *mut f32, p_am_idxs as *mut u32,
                        p_out_toks as *mut u32, vocab as c_int, batch_b as c_int, raw_stream,
                    ),
                    DType::BF16 => qwen4_verify_argmax_v_bf16(
                        p_logits as *const c_void, p_am_vals as *mut f32, p_am_idxs as *mut u32,
                        p_out_toks as *mut u32, vocab as c_int, batch_b as c_int, raw_stream,
                    ),
                    _ => unreachable!(),
                }
            };
            check_cuda(rc_am, "batch verify_argmax_v")
            })
        })();
        let rebind_res = cublas.set_stream(stream_ptr(&default_stream));
        drop(cublas);
        drop(cap_stream);
        let exec = exec_res?;
        rebind_res?;

        let keep_ngram_gpu: Vec<NgramGpuPtrs> =
            pinned.layers.into_iter().filter_map(|l| l.ngram.and_then(|n| n.gpu)).collect();

        Ok(Self {
            dev: dev.clone(),
            dtype,
            batch_b,
            vocab_size: vocab,
            ngram_row_bytes,
            has_ngram,
            exec,
            host_params,
            host_ngram,
            host_logits_row: vec![0u8; vocab * dt_b],
            d_params,
            d_ngram_rows,
            d_next_toks,
            p_logits,
            shared,
            _keep_alive: pinned.keep_alive,
            _keep_ngram_gpu: keep_ngram_gpu,
        })
    }

    /// Executes 1 parallel decode step across `1..=self.batch_b` active user slots, padding any unused
    /// lanes safely via `valid_mask` + dummy scratch buffers.
    pub fn launch_batch(&mut self, lanes: &mut [BatchLaneInput<'_>]) -> Result<BatchStepOutput> {
        ensure!(!lanes.is_empty() && lanes.len() <= self.batch_b, "lanes {} out of 1..={}", lanes.len(), self.batch_b);
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);

        let (dummy_act, _) = self.shared.dummy_active_buf.device_ptr(&stream);
        let (dummy_kv, _) = self.shared.dummy_kv_slab.device_ptr(&stream);
        let (dummy_idx, _) = self.shared.dummy_idx_slab.device_ptr(&stream);

        let mut params = BatchDecodeParams::default();
        for b in 0..self.batch_b {
            params.active_buf_ptrs[b] = dummy_act;
            params.k_slab_ptrs[b] = dummy_kv;
            params.v_slab_ptrs[b] = dummy_kv;
            params.idx_slab_ptrs[b] = dummy_idx;
        }

        let need_cpu_ngram = self.has_ngram && !self.has_ngram_gpu();
        let mut host_ng_ptr = self.host_ngram.as_ptr();
        for (b, lane) in lanes.iter().enumerate() {
            lane.state.check_capacity(1)?;
            params.valid_mask |= 1u32 << b;
            params.tokens[b] = lane.token_id;
            params.pos[b] = lane.pos;
            params.past_lens[b] = lane.state.kv_len as i32;
            params.last2[b] = lane.last2;
            let (act, k, v, i) = lane.state.batch_device_addrs();
            params.active_buf_ptrs[b] = act;
            params.k_slab_ptrs[b] = k;
            params.v_slab_ptrs[b] = v;
            params.idx_slab_ptrs[b] = i;
            params.catchup_h_ptrs[b] = lane.state.next_catchup_ring_addr();

            if need_cpu_ngram {
                let bytes = lane.cpu_ngram_bytes.ok_or_else(|| anyhow::anyhow!("missing cpu_ngram_bytes for lane {b}"))?;
                ensure!(bytes.len() == self.ngram_row_bytes, "cpu_ngram_bytes len {} != {}", bytes.len(), self.ngram_row_bytes);
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), host_ng_ptr, bytes.len());
                    host_ng_ptr = host_ng_ptr.add(self.ngram_row_bytes);
                }
            }
        }
        if need_cpu_ngram {
            for b in lanes.len()..self.batch_b {
                unsafe {
                    std::ptr::write_bytes(self.host_ngram.as_ptr().add(b * self.ngram_row_bytes), 0, self.ngram_row_bytes);
                }
            }
        }

        unsafe {
            std::ptr::write(self.host_params.as_ptr() as *mut BatchDecodeParams, params);
        }
        {
            let (dst_p, _g) = self.d_params.device_ptr_mut(&stream);
            memcpy_h2d_async(
                dst_p as *mut c_void,
                self.host_params.as_ptr() as *const c_void,
                std::mem::size_of::<BatchDecodeParams>(),
                raw_stream,
                "h2d(BatchDecodeParams)",
            )?;
        }
        if need_cpu_ngram {
            let (dst_n, _g) = self.d_ngram_rows.device_ptr_mut(&stream);
            memcpy_h2d_async(
                dst_n as *mut c_void,
                self.host_ngram.as_ptr() as *const c_void,
                self.batch_b * self.ngram_row_bytes,
                raw_stream,
                "h2d(batch ngram_rows)",
            )?;
        }

        self.exec.launch(raw_stream, "batch_decode_exec")?;

        let mut greedy_tokens = [0u32; BATCH_MAX_B];
        {
            let (src_t, _g) = self.d_next_toks.device_ptr(&stream);
            memcpy_d2h_sync(
                greedy_tokens.as_mut_ptr() as *mut c_void,
                src_t as *const c_void,
                self.batch_b * 4,
                raw_stream,
                "d2h(batch next_toks)",
            )?;
        }

        // Advance per-slot `kv_len` and record `(token_id, pos)` in `mtp_catchup_meta` if ring had room.
        for (b, lane) in lanes.iter_mut().enumerate() {
            if params.catchup_h_ptrs[b] != 0 {
                lane.state.mtp_catchup_meta.push((lane.token_id, lane.pos));
            }
            lane.state.kv_len += 1;
        }
        Ok(BatchStepOutput { greedy_tokens })
    }

    /// Reads ONLY lane `b`'s logits (`496 KB` in BF16, ~8 us) to host as FP32 for `Pick::Random` sampling.
    pub fn read_lane_logits_f32(&mut self, lane_b: usize) -> Result<Vec<f32>> {
        ensure!(lane_b < self.batch_b, "lane_b {lane_b} >= {}", self.batch_b);
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let row_bytes = self.vocab_size * self.dtype.size_in_bytes();
        let src = self.p_logits + (lane_b * row_bytes) as u64;
        memcpy_d2h_sync(
            self.host_logits_row.as_mut_ptr() as *mut c_void,
            src as *const c_void,
            row_bytes,
            stream_ptr(&stream),
            "d2h(batch lane logits)",
        )?;
        match self.dtype {
            DType::F32 => Ok(self
                .host_logits_row
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()),
            DType::BF16 => Ok(self
                .host_logits_row
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| half::bf16::from_le_bytes(c).to_f32())
                .collect()),
            _ => unreachable!(),
        }
    }
}

/// Bucketed multi-user batch plan bank (`B ∈ {2, 4, 6, 8}`) sharing ONE `BatchSharedResources`
/// (`dummy_active_buf` + `CublasHandle` + `ScratchArena`) across all buckets (~250–360 MiB VRAM saved).
pub struct CudaBatchPlanBank {
    dev: CudaDevice,
    shared: Arc<BatchSharedResources>,
    plan_2: Option<CudaBatchDecodePlan>,
    plan_4: Option<CudaBatchDecodePlan>,
    plan_6: Option<CudaBatchDecodePlan>,
    plan_8: Option<CudaBatchDecodePlan>,
}

impl CudaBatchPlanBank {
    pub fn bucket_for(needed: usize) -> usize {
        match needed {
            0..=2 => 2,
            3..=4 => 4,
            5..=6 => 6,
            _ => 8,
        }
    }

    pub fn new(spec: &DecodePlanSpec, layout: &CudaStateLayout, dev: &CudaDevice, max_b: usize) -> Result<Self> {
        let bucket_max = Self::bucket_for(max_b.clamp(2, BATCH_MAX_B));
        let shared = BatchSharedResources::new(spec, layout, dev, bucket_max)?;
        Ok(Self {
            dev: dev.clone(),
            shared,
            plan_2: None,
            plan_4: None,
            plan_6: None,
            plan_8: None,
        })
    }

    pub fn shared(&self) -> &Arc<BatchSharedResources> {
        &self.shared
    }

    pub fn prewarm_buckets(&mut self, spec: &DecodePlanSpec, layout: &CudaStateLayout) -> Result<()> {
        for b in BATCH_BUCKETS {
            if b <= self.shared.max_b {
                let _ = self.ensure_plan(spec, layout, b)?;
            }
        }
        Ok(())
    }

    pub fn ensure_plan(
        &mut self,
        spec: &DecodePlanSpec,
        layout: &CudaStateLayout,
        needed: usize,
    ) -> Result<&mut CudaBatchDecodePlan> {
        ensure!((2..=self.shared.max_b).contains(&needed), "needed {needed} out of 2..={}", self.shared.max_b);
        let bucket = Self::bucket_for(needed);
        let slot = match bucket {
            2 => &mut self.plan_2,
            4 => &mut self.plan_4,
            6 => &mut self.plan_6,
            _ => &mut self.plan_8,
        };
        if slot.is_none() {
            *slot = Some(CudaBatchDecodePlan::build_shared(
                spec,
                layout,
                &self.dev,
                bucket,
                Arc::clone(&self.shared),
            )?);
        }
        Ok(slot.as_mut().expect("plan just initialized"))
    }
}
