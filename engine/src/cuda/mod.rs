//! Zero-copy Rust FFI bridge to our custom CUDA kernels (`engine/cuda/*.cu`), sharing Candle's active
//! `CUstream` and `CudaDevice` context via `candle_core::cuda_backend::cudarc` (`0.19`).

pub mod batch;
pub mod graph;
pub mod loader;
pub mod mtp;
pub mod state;

use anyhow::{Result, bail, ensure};
use candle_core::backend::{BackendDevice, BackendStorage};
use candle_core::cuda_backend::cudarc::driver::{
    CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, SyncOnDrop, ValidAsZeroBits,
};
use candle_core::cuda_backend::{CudaStorageSlice, DeviceId};
use candle_core::op::BackpropOp;
use candle_core::{CpuStorage, CudaDevice, CudaStorage, DType, Device, DeviceLocation, InplaceOp1, Layout, Shape, Storage, Tensor};
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::ThreadId;

macro_rules! extern_typed {
    (
        $(
            fn $base:ident ($f32_fn:ident, $bf16_fn:ident) (
                $( $arg:ident : $ty:ty ),* $(,)?
            ) -> c_int;
        )*
    ) => {
        unsafe extern "C" {
            $(
                fn $f32_fn( $( $arg : $ty ),* ) -> c_int;
                fn $bf16_fn( $( $arg : $ty ),* ) -> c_int;
            )*
        }
        $(
            #[allow(clippy::too_many_arguments)]
            unsafe fn $base(dtype: DType, $( $arg : $ty ),* ) -> c_int {
                match dtype {
                    DType::F32 => unsafe { $f32_fn( $( $arg ),* ) },
                    DType::BF16 => unsafe { $bf16_fn( $( $arg ),* ) },
                    _ => unreachable!("unsupported CUDA dtype {dtype:?}"),
                }
            }
        )*
    };
}

extern_typed! {
    fn qwen4_rmsnorm(qwen4_rmsnorm_f32, qwen4_rmsnorm_bf16)(
        x: *const c_void, scale: *const c_void, out: *mut c_void,
        rows: c_int, groups: c_int, size: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_layernorm(qwen4_layernorm_f32, qwen4_layernorm_bf16)(
        x: *const c_void, scale: *const c_void, shift: *const c_void, out: *mut c_void,
        rows: c_int, cols: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_vit_qkv_rope_split(qwen4_vit_qkv_rope_split_f32, qwen4_vit_qkv_rope_split_bf16)(
        qkv: *const c_void, cos_tab: *const c_void, sin_tab: *const c_void,
        q_out: *mut c_void, k_out: *mut c_void, v_out: *mut c_void,
        n_tokens: c_int, heads: c_int, dim: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_softmax_scale_inplace(qwen4_softmax_scale_inplace_f32, qwen4_softmax_scale_inplace_bf16)(
        data: *mut c_void, rows: c_int, cols: c_int, scale: f32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_vit_heads_to_tokens(qwen4_vit_heads_to_tokens_f32, qwen4_vit_heads_to_tokens_bf16)(
        src: *const c_void, dst: *mut c_void, heads: c_int, n_tokens: c_int, dim: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_vit_patchify_u8(qwen4_vit_patchify_u8_f32, qwen4_vit_patchify_u8_bf16)(
        rgb: *const u8, coords: *const u32, out: *mut c_void,
        n_patches: c_int, img_width: c_int, p: c_int, frames: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_moe_decode_probs(qwen4_moe_decode_probs_f32, qwen4_moe_decode_probs_bf16)(
        x: *const c_void, probs: *const c_void, gate_up: *const c_void, down: *const c_void, out: *mut c_void,
        top_idx: *mut u32, top_w: *mut f32, inter: *mut c_void,
        hidden: c_int, inner: c_int, num_experts: c_int, top_k: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_moe_decode_fused(qwen4_moe_decode_fused_f32, qwen4_moe_decode_fused_bf16)(
        x: *const c_void, router_sg_logits: *const c_void,
        gate_up: *const c_void, down: *const c_void,
        shared_gate_up: *const c_void, shared_down: *const c_void, out: *mut c_void,
        top_idx: *mut u32, top_w: *mut f32, shared_w: *mut f32, inter: *mut c_void,
        hidden: c_int, inner: c_int, num_experts: c_int, top_k: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_moe_prefill(qwen4_moe_prefill_f32, qwen4_moe_prefill_bf16)(
        x: *const c_void, probs: *const c_void, gate_up: *const c_void, down: *const c_void, out: *mut c_void,
        top_idx: *mut u32, top_w: *mut f32, counts: *mut c_int, cursors: *mut c_int,
        tile_expert: *mut c_int, tile_start: *mut c_int, tile_count: *mut c_int, d_num_tiles: *mut c_int,
        sorted_tokens: *mut c_int, token_slot: *mut c_int, inter: *mut c_void, down_out: *mut c_void,
        tokens: c_int, hidden: c_int, inner: c_int, num_experts: c_int, top_k: c_int, max_tiles: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_stream_mix_decode(qwen4_stream_mix_decode_f32, qwen4_stream_mix_decode_bf16)(
        x: *const c_void, norm_scale: *const c_void, down_and_back: *const c_void, up: *const c_void,
        scratch_normed: *mut c_void, scratch_low: *mut c_void, mixed_out: *mut c_void, back_out: *mut c_void,
        hidden: c_int, lowrank: c_int, streams: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_stream_mix_decode_prenormed(qwen4_stream_mix_decode_prenormed_f32, qwen4_stream_mix_decode_prenormed_bf16)(
        down_and_back: *const c_void, up: *const c_void,
        normed_in: *mut c_void, scratch_low: *mut c_void, mixed_out: *mut c_void, back_out: *mut c_void,
        hidden: c_int, lowrank: c_int, streams: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_stream_mix_verify_v(qwen4_stream_mix_verify_v_f32, qwen4_stream_mix_verify_v_bf16)(
        x: *const c_void, norm_scale: *const c_void, down_and_back: *const c_void, up: *const c_void,
        scratch_normed: *mut c_void, scratch_low: *mut c_void, mixed_out: *mut c_void, back_out: *mut c_void,
        tokens: c_int, hidden: c_int, lowrank: c_int, streams: c_int, eps: f32, skip_norm: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_stream_mix_split_act(qwen4_stream_mix_split_act_f32, qwen4_stream_mix_split_act_bf16)(
        db: *const c_void, low_out: *mut c_void, back_out: *mut c_void,
        tokens: c_int, lowrank: c_int, streams: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_stream_mix_sigmoid_mean(qwen4_stream_mix_sigmoid_mean_f32, qwen4_stream_mix_sigmoid_mean_bf16)(
        up_out: *const c_void, normed: *const c_void, mixed_out: *mut c_void,
        tokens: c_int, hidden: c_int, streams: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_add_back(qwen4_add_back_f32, qwen4_add_back_bf16)(
        streams_in: *const c_void, out_in: *const c_void, back_in: *const c_void, dst: *mut c_void,
        tokens: c_int, hidden: c_int, streams: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_add_back_hc_norm(qwen4_add_back_hc_norm_f32, qwen4_add_back_hc_norm_bf16)(
        streams_in: *const c_void, out_in: *const c_void, back_in: *const c_void, norm_scale: *const c_void,
        h_out: *mut c_void, normed_out: *mut c_void,
        tokens: c_int, hidden: c_int, streams: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_argmax(qwen4_argmax_f32, qwen4_argmax_bf16)(
        data: *const c_void, block_vals: *mut f32, block_idxs: *mut u32, out_idx: *mut u32,
        n: usize, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_ngram(qwen4_ngram_f32, qwen4_ngram_bf16)(
        x: *const c_void, k_raw: *const c_void, val: *const c_void,
        key_scale: *const c_void, query_scale: *const c_void, conv_scale: *const c_void,
        past_in: *const c_void, conv_w: *const c_void,
        scratch_gated: *mut c_void, scratch_conv_in: *mut c_void, out: *mut c_void, past_out: *mut c_void,
        tokens: c_int, hidden: c_int, streams: c_int, kernel_size: c_int, dilation: c_int, eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_ngram_gather_gpu(qwen4_ngram_gather_gpu_f32, qwen4_ngram_gather_gpu_bf16)(
        tok_ids: *const u32, last2: *const u32, shard_ptrs: *const u64,
        multipliers: *const i64, sizes: *const i64, offsets: *const i64,
        out: *mut c_void, tokens: c_int, num_heads: c_int, per_ngram: c_int, width: c_int,
        part_rows: usize, eos: u32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_gdn_decode_step(qwen4_gdn_decode_step_f32, qwen4_gdn_decode_step_bf16)(
        proj: *const c_void, past_in: *const c_void, conv_w: *const c_void, state_in: *const c_void,
        decay_w: *const c_void, dt_bias: *const c_void, norm_w: *const c_void,
        scratch_mixed: *mut f32, scratch_y: *mut f32, out: *mut c_void, state_out: *mut c_void, past_out: *mut c_void,
        key_heads: c_int, heads: c_int, kd: c_int, vd: c_int, kernel_size: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_gdn_prefill_prep(qwen4_gdn_prefill_prep_f32, qwen4_gdn_prefill_prep_bf16)(
        proj: *const c_void, past_in: *const c_void, conv_w: *const c_void,
        decay_w: *const c_void, dt_bias: *const c_void, scratch_mixed: *mut f32,
        q_out: *mut c_void, k_out: *mut c_void, v_out: *mut c_void,
        decay_out: *mut c_void, beta_out: *mut c_void, past_out: *mut c_void,
        tokens: c_int, key_heads: c_int, heads: c_int, kd: c_int, vd: c_int, kernel_size: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_gdn_gated_rmsnorm(qwen4_gdn_gated_rmsnorm_f32, qwen4_gdn_gated_rmsnorm_bf16)(
        y_htv: *const c_void, proj: *const c_void, norm_w: *const c_void, out: *mut c_void,
        tokens: c_int, heads: c_int, vd: c_int, proj_cols: c_int, z_offset: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_attn_prep_and_slab_update(qwen4_attn_prep_and_slab_update_f32, qwen4_attn_prep_and_slab_update_bf16)(
        proj: *const c_void, cos_in: *const c_void, sin_in: *const c_void,
        q_scale: *const c_void, k_scale: *const c_void, sq_scale: *const c_void, sk_scale: *const c_void,
        q_out: *mut c_void, sq_out: *mut f32,
        k_slab: *mut c_void, v_slab: *mut c_void, index_slab: *mut f32, tail: *mut c_void,
        tokens: c_int, past_len: c_int, heads: c_int, kv_heads: c_int, dim: c_int,
        search_heads: c_int, search_dim: c_int, rotary: c_int, group: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_attn_prep_kv_only(qwen4_attn_prep_kv_only_f32, qwen4_attn_prep_kv_only_bf16)(
        proj: *const c_void, cos_in: *const c_void, sin_in: *const c_void,
        k_scale: *const c_void, sk_scale: *const c_void,
        k_slab: *mut c_void, v_slab: *mut c_void, index_slab: *mut f32, tail: *mut c_void,
        tokens: c_int, past_len: c_int, kv_heads: c_int, dim: c_int,
        search_dim: c_int, rotary: c_int, group: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_attn_sparse_forward(qwen4_attn_sparse_forward_f32, qwen4_attn_sparse_forward_bf16)(
        q: *const c_void, k_slab: *const c_void, v_slab: *const c_void,
        sq: *const f32, index_slab: *const f32, proj: *const c_void,
        scratch_scores: *mut f32, scratch_sel: *mut c_int, scratch_lse: *mut f32, scratch_part_out: *mut f32,
        out: *mut c_void,
        tokens: c_int, past_len: c_int, heads: c_int, kv_heads: c_int, dim: c_int,
        search_heads: c_int, search_dim: c_int, limit: c_int, group: c_int, proj_cols: c_int,
        q_is_htd: c_int, has_precomputed_scores: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_graph_embed_rope_1tok(qwen4_graph_embed_rope_1tok_f32, qwen4_graph_embed_rope_1tok_bf16)(
        params: *const c_void, embed_table: *const c_void, x_in: *const c_void,
        inv_axis: *const i32, inv_freq: *const f32,
        h_out: *mut c_void, cos_out: *mut c_void, sin_out: *mut c_void,
        hidden: c_int, hc_count: c_int, rotary: c_int, from_table: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_graph_add_inplace(qwen4_graph_add_inplace_f32, qwen4_graph_add_inplace_bf16)(
        dst: *mut c_void, add: *const c_void, n: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_graph_attn_1tok(qwen4_graph_attn_1tok_f32, qwen4_graph_attn_1tok_bf16)(
        params: *const c_void, proj: *const c_void, cos_in: *const c_void, sin_in: *const c_void,
        q_scale: *const c_void, k_scale: *const c_void, sq_scale: *const c_void, sk_scale: *const c_void,
        scratch_q: *mut c_void, scratch_sq: *mut f32, scratch_scores: *mut f32, scratch_sel: *mut c_int,
        scratch_lse: *mut f32, scratch_part_out: *mut f32,
        k_slab: *mut c_void, v_slab: *mut c_void, index_slab: *mut f32, tail: *mut c_void, out: *mut c_void,
        heads: c_int, kv_heads: c_int, dim: c_int, search_heads: c_int, search_dim: c_int,
        rotary: c_int, limit: c_int, group: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_mtp_draft_prep_1tok(qwen4_mtp_draft_prep_1tok_f32, qwen4_mtp_draft_prep_1tok_bf16)(
        params: *const c_void, draft_toks: *const u32, embed_table: *const c_void, h_in: *const c_void,
        emb_scale: *const c_void, hid_scale: *const c_void, inv_axis: *const c_int, inv_freq: *const f32,
        step_params_out: *mut c_void, e_norm_out: *mut c_void, h_norm_out: *mut c_void,
        cos_out: *mut c_void, sin_out: *mut c_void,
        step: c_int, hidden: c_int, hc_count: c_int, rotary: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_mtp_catchup_prep_1tok(qwen4_mtp_catchup_prep_1tok_f32, qwen4_mtp_catchup_prep_1tok_bf16)(
        params: *const c_void, embed_table: *const c_void, commit_pending_h: *const c_void,
        emb_scale: *const c_void, hid_scale: *const c_void, inv_axis: *const c_int, inv_freq: *const f32,
        step_params_out: *mut c_void, e_norm_out: *mut c_void, h_norm_out: *mut c_void,
        cos_out: *mut c_void, sin_out: *mut c_void,
        hidden: c_int, hc_count: c_int, rotary: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_mtp_fuse_add(qwen4_mtp_fuse_add_f32, qwen4_mtp_fuse_add_bf16)(
        e_proj: *const c_void, h_proj: *const c_void, out: *mut c_void,
        hidden: c_int, wide: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_graph_attn_kv_only_1tok(qwen4_graph_attn_kv_only_1tok_f32, qwen4_graph_attn_kv_only_1tok_bf16)(
        params: *const c_void, proj: *const c_void, cos_in: *const c_void, sin_in: *const c_void,
        k_scale: *const c_void, sk_scale: *const c_void,
        k_slab: *mut c_void, v_slab: *mut c_void, index_slab: *mut f32, tail: *mut c_void,
        kv_heads: c_int, dim: c_int, search_dim: c_int, rotary: c_int, group: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_embed_rope_v(qwen4_verify_embed_rope_v_f32, qwen4_verify_embed_rope_v_bf16)(
        params: *const c_void, embed_table: *const c_void, inv_axis: *const c_int, inv_freq: *const f32,
        h_out: *mut c_void, cos_out: *mut c_void, sin_out: *mut c_void,
        hidden: c_int, hc_count: c_int, rotary: c_int, v_tokens: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_gdn_v(qwen4_verify_gdn_v_f32, qwen4_verify_gdn_v_bf16)(
        proj: *const c_void, past_inout: *mut c_void, conv_w: *const c_void,
        decay_w: *const c_void, dt_bias: *const c_void, norm_w: *const c_void,
        state_inout: *mut f32, mixed_f32: *mut f32, y_f32: *mut f32, gated_out: *mut c_void,
        commit_qkv: *mut c_void, commit_steps: *mut f32,
        key_heads: c_int, heads: c_int, kd: c_int, vd: c_int, kernel_size: c_int, v_tokens: c_int,
        eps: f32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_attn_v(qwen4_verify_attn_v_f32, qwen4_verify_attn_v_bf16)(
        params: *const c_void, proj: *const c_void, cos_in: *const c_void, sin_in: *const c_void,
        q_scale: *const c_void, k_scale: *const c_void, sq_scale: *const c_void, sk_scale: *const c_void,
        scratch_q: *mut c_void, scratch_sq: *mut f32, scratch_scores: *mut f32, scratch_sel: *mut c_int,
        scratch_lse: *mut f32, scratch_part_out: *mut f32,
        k_slab: *mut c_void, v_slab: *mut c_void, index_slab: *mut f32, tail: *mut c_void,
        commit_sk_cs: *mut c_void, out: *mut c_void,
        heads: c_int, kv_heads: c_int, dim: c_int, search_heads: c_int, search_dim: c_int,
        rotary: c_int, limit: c_int, group: c_int, score_stride: c_int, v_tokens: c_int,
        eps: f32, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_moe_v(qwen4_verify_moe_v_f32, qwen4_verify_moe_v_bf16)(
        x: *const c_void, router_sg: *const c_void, gate_up: *const c_void, down: *const c_void,
        shared_gate_up: *const c_void, shared_down: *const c_void,
        top_idx: *mut u32, top_w: *mut f32, shared_w: *mut f32,
        unique_e: *mut u32, unique_mask: *mut u32, unique_slot: *mut u8, num_unique: *mut c_int,
        inter: *mut c_void, part_out: *mut c_void, out: *mut c_void,
        hidden: c_int, inner: c_int, num_experts: c_int, top_k: c_int, v_tokens: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_argmax_v(qwen4_verify_argmax_v_f32, qwen4_verify_argmax_v_bf16)(
        logits: *const c_void, block_vals: *mut f32, block_idxs: *mut u32, out_ids: *mut u32,
        vocab: c_int, v_tokens: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_commit_range(qwen4_commit_range_f32, qwen4_commit_range_bf16)(
        dst_active_buf: *mut u8,
        rec_mem_offsets: *const u64, rec_conv_offsets: *const u64, attn_tail_offsets: *const u64,
        ngram_conv_offset: u64, last_hidden_offset: u64, pending_h_offset: u64,
        commit_gdn_steps: *const f32, commit_gdn_qkv: *const c_void, commit_ngram_cin: *const c_void,
        commit_attn_sk_cs: *const c_void, commit_last_hidden: *const c_void, commit_pending_h: *const c_void,
        num_rec: c_int, num_attn: c_int, has_ngram: c_int,
        heads: c_int, kd: c_int, vd: c_int, rec_conv_keep: c_int, rec_qkv_dim: c_int,
        ngram_keep: c_int, wide: c_int, hidden: c_int, attn_group: c_int, attn_tail_stride: c_int,
        v_stride_tokens: c_int, base_past_len: c_int, start_step: c_int, end_step: c_int, stream: *mut c_void,
    ) -> c_int;
}

unsafe extern "C" {
    fn qwen4_cuda_set_device(device_id: c_int) -> c_int;
    fn qwen4_vit_flash_attn_bf16(
        q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void,
        heads: c_int, n_tokens: c_int, dim: c_int, scale: f32, stream: *mut c_void,
    ) -> c_int;
    fn qwen4_cuda_error_string(code: c_int) -> *const c_char;
    fn qwen4_cuda_memcpy_d2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;
    fn qwen4_cuda_malloc_host(ptr: *mut *mut c_void, bytes: usize) -> c_int;
    fn qwen4_cuda_free_host(ptr: *mut c_void) -> c_int;
    fn qwen4_cuda_memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;
    fn qwen4_cuda_memcpy_d2h_sync(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;
    fn qwen4_cuda_memset_async(dst: *mut c_void, value: c_int, bytes: usize, stream: *mut c_void) -> c_int;
    fn qwen4_cuda_stream_create_nonblocking(out_stream: *mut *mut c_void) -> c_int;
    fn qwen4_cuda_stream_sync(stream: *mut c_void) -> c_int;
    fn qwen4_cuda_stream_destroy(stream: *mut c_void) -> c_int;
    fn qwen4_cuda_event_create_notiming(out_event: *mut *mut c_void) -> c_int;
    fn qwen4_cuda_event_sync(event: *mut c_void) -> c_int;
    fn qwen4_cuda_event_create(out_event: *mut *mut c_void) -> c_int;
    fn qwen4_cuda_event_destroy(event: *mut c_void) -> c_int;
    fn qwen4_cuda_event_record(event: *mut c_void, stream: *mut c_void) -> c_int;
    fn qwen4_cuda_event_sync_elapsed_ms(start: *mut c_void, stop: *mut c_void, out_ms: *mut f32) -> c_int;
    fn qwen4_cuda_l2_flush(scratch: *mut c_void, bytes: usize, stamp: u32, stream: *mut c_void) -> c_int;
    fn qwen4_cuda_device_info(
        device_id: c_int, name_buf: *mut c_char, name_cap: c_int,
        sm_count: *mut c_int, cc_major: *mut c_int, cc_minor: *mut c_int, peak_bw_gb_s: *mut f64,
    ) -> c_int;
    fn qwen4_cuda_mem_get_info(free_bytes: *mut usize, total_bytes: *mut usize) -> c_int;
    fn qwen4_mtp_draft_to_verify_params(
        draft_params: *const c_void, draft_toks: *const u32, verify_params: *mut c_void,
        v_tokens: c_int, stream: *mut c_void,
    ) -> c_int;

    fn qwen4_cublas_create(out_handle: *mut *mut c_void, workspace: *mut c_void, ws_bytes: usize, stream: *mut c_void) -> c_int;
    fn qwen4_cublas_destroy(handle: *mut c_void) -> c_int;
    fn qwen4_gemv_bf16(
        x: *const c_void, w: *const c_void, y: *mut c_void,
        m: c_int, n: c_int, k: c_int, stream: *mut c_void,
    ) -> c_int;
    fn qwen4_cublas_set_stream(handle: *mut c_void, stream: *mut c_void) -> c_int;
    fn qwen4_cublas_gemm(
        handle: *mut c_void, trans_w: c_int, x: *const c_void, w: *const c_void, y: *mut c_void,
        m: c_int, n: c_int, k: c_int, is_bf16: c_int,
    ) -> c_int;

    fn qwen4_graph_begin_capture(stream: *mut c_void) -> c_int;
    fn qwen4_graph_end_capture_and_instantiate(stream: *mut c_void, out_exec: *mut *mut c_void) -> c_int;
    fn qwen4_graph_abort_capture(stream: *mut c_void);
    fn qwen4_graph_launch(exec: *mut c_void, stream: *mut c_void) -> c_int;
    fn qwen4_graph_destroy(exec: *mut c_void) -> c_int;

    fn qwen4_gdn_delta_rule_1tok_f32(
        q: *const c_void, k: *const c_void, v: *const c_void, decay: *const c_void, beta: *const c_void,
        state_in: *const c_void, state_out: *mut c_void, y_out: *mut c_void,
        heads: c_int, kd: c_int, vd: c_int, stream: *mut c_void,
    ) -> c_int;
    fn qwen4_gdn_chunk_scale_f32(
        q: *const c_void, k: *const c_void, v: *const c_void, decay: *const c_void, beta: *const c_void,
        q_pad: *mut c_void, k_pad: *mut c_void, q_decayed: *mut c_void, k_decayed: *mut c_void,
        k_beta: *mut c_void, k_beta_surv: *mut c_void, v_beta: *mut c_void,
        total_out: *mut c_void, block_decay_out: *mut c_void,
        heads: c_int, tokens: c_int, blocks: c_int, chunk_size: c_int, kd: c_int, vd: c_int, stream: *mut c_void,
    ) -> c_int;
    fn qwen4_gdn_chunk_mask_and_inv_f32(
        raw_lower: *const c_void, raw_within: *const c_void, total: *const c_void,
        inv_out: *mut c_void, within_out: *mut c_void,
        heads: c_int, blocks: c_int, chunk_size: c_int, stream: *mut c_void,
    ) -> c_int;
    fn qwen4_gdn_chunk_recurrence_f32(
        new_v: *const c_void, reads: *const c_void, q_decayed: *const c_void, k_decayed: *const c_void,
        within: *const c_void, block_decay: *const c_void,
        state_in: *const c_void, state_out: *mut c_void, y_out: *mut c_void,
        heads: c_int, tokens: c_int, blocks: c_int, chunk_size: c_int, kd: c_int, vd: c_int, stream: *mut c_void,
    ) -> c_int;
    fn qwen4_cublas_sgemm_strided_batched(
        handle: *mut c_void, trans_b: c_int,
        a: *const c_void, b: *const c_void, c: *mut c_void,
        m: c_int, n: c_int, k: c_int, batch_count: c_int,
    ) -> c_int;

    fn qwen4_attn_indexer_topk_f32(
        scores: *const f32, selected_groups: *mut c_int,
        tokens: c_int, past_len: c_int, complete_stride: c_int, group: c_int, max_groups: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

// ---------------------------------------------------------------- Core FFI & Tensor Helpers

/// Checks a CUDA runtime error code returned from C/C++ FFI.
pub(crate) fn check_cuda(code: c_int, ctx: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe {
        let ptr = qwen4_cuda_error_string(code);
        if ptr.is_null() {
            "unknown CUDA error".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };
    bail!("CUDA error in {ctx} (code {code}): {msg}")
}

/// Ensures the CUDA runtime API on the current thread targets the same GPU ordinal as Candle's `CudaDevice`.
pub(crate) fn set_device(dev: &CudaDevice) -> Result<c_int> {
    let gpu_id = match dev.location() {
        DeviceLocation::Cuda { gpu_id } => gpu_id as c_int,
        other => bail!("expected CUDA device, got {other:?}"),
    };
    check_cuda(unsafe { qwen4_cuda_set_device(gpu_id) }, "cudaSetDevice")?;
    Ok(gpu_id)
}

pub(crate) fn stream_ptr(stream: &CudaStream) -> *mut c_void {
    stream.cu_stream() as *mut c_void
}

pub(crate) fn memcpy_d2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> Result<()> {
    check_cuda(unsafe { qwen4_cuda_memcpy_d2d_async(dst, src, bytes, stream) }, "cudaMemcpyAsync(D2D)")
}

pub(crate) fn memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void, ctx: &str) -> Result<()> {
    check_cuda(unsafe { qwen4_cuda_memcpy_h2d_async(dst, src, bytes, stream) }, ctx)
}

pub(crate) fn memcpy_d2h_sync(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void, ctx: &str) -> Result<()> {
    check_cuda(unsafe { qwen4_cuda_memcpy_d2h_sync(dst, src, bytes, stream) }, ctx)
}

pub(crate) fn memset_async(dst: *mut c_void, value: c_int, bytes: usize, stream: *mut c_void, ctx: &str) -> Result<()> {
    check_cuda(unsafe { qwen4_cuda_memset_async(dst, value, bytes, stream) }, ctx)
}

pub(crate) fn graph_launch(exec: *mut c_void, stream: *mut c_void, ctx: &str) -> Result<()> {
    check_cuda(unsafe { qwen4_graph_launch(exec, stream) }, ctx)
}

fn contig(t: &Tensor) -> Result<Tensor> {
    Ok(if t.is_contiguous() { t.clone() } else { t.contiguous()? })
}

fn as_cuda<'a>(s: &'a Storage, ctx: &str) -> Result<&'a CudaStorage> {
    match s {
        Storage::Cuda(c) => Ok(c),
        _ => bail!("{ctx} requires CUDA tensors"),
    }
}

fn check_same_device(dev: &CudaDevice, storages: &[&CudaStorage], ctx: &str) -> Result<()> {
    for s in storages {
        ensure!(dev.same_device(&s.device), "{ctx} tensors on different devices");
    }
    Ok(())
}

fn cuda_tensor(dev: &CudaDevice, slice: CudaStorageSlice, shape: impl Into<Shape>) -> Tensor {
    Tensor::from_storage(Storage::Cuda(CudaStorage { slice, device: dev.clone() }), shape, BackpropOp::none(), false)
}

fn alloc_slice(dev: &CudaDevice, dtype: DType, elems: usize) -> Result<CudaStorageSlice> {
    Ok(match dtype {
        DType::F32 => CudaStorageSlice::F32(unsafe { dev.alloc(elems)? }),
        DType::BF16 => CudaStorageSlice::BF16(unsafe { dev.alloc(elems)? }),
        other => bail!("unsupported dtype {other:?} for CUDA kernel"),
    })
}

fn slice_mut_ptr<'a>(slice: &'a mut CudaStorageSlice, stream: &'a CudaStream) -> (*mut c_void, SyncOnDrop<'a>) {
    match slice {
        CudaStorageSlice::F32(s) => {
            let (p, g) = s.device_ptr_mut(stream);
            (p as *mut c_void, g)
        }
        CudaStorageSlice::BF16(s) => {
            let (p, g) = s.device_ptr_mut(stream);
            (p as *mut c_void, g)
        }
        _ => unreachable!("alloc_slice only constructs F32/BF16"),
    }
}

fn opt_slice_mut_ptr<'a>(slice: &'a mut Option<CudaStorageSlice>, stream: &'a CudaStream) -> (*mut c_void, Option<SyncOnDrop<'a>>) {
    match slice.as_mut() {
        Some(s) => {
            let (p, g) = slice_mut_ptr(s, stream);
            (p, Some(g))
        }
        None => (std::ptr::null_mut(), None),
    }
}

/// Extracts a raw device pointer (including `layout.start_offset()`) and keeps its `SyncOnDrop` guard alive.
fn storage_const_ptr<'a>(
    storage: &'a CudaStorage,
    layout: &Layout,
    stream: &'a CudaStream,
    expected: DType,
) -> Result<(*const c_void, SyncOnDrop<'a>)> {
    ensure!(layout.is_contiguous(), "CUDA kernel requires contiguous input tensor");
    let (base, guard) = match (&storage.slice, expected) {
        (CudaStorageSlice::F32(s), DType::F32) => s.device_ptr(stream),
        (CudaStorageSlice::BF16(s), DType::BF16) => s.device_ptr(stream),
        _ => bail!("expected CUDA {expected:?} storage, got {:?}", storage.dtype()),
    };
    let byte_offset = layout.start_offset() * expected.size_in_bytes();
    Ok(((base as usize + byte_offset) as *const c_void, guard))
}

fn grow<T: DeviceRepr + ValidAsZeroBits>(buf: &mut CudaSlice<T>, dev: &CudaDevice, need: usize) -> Result<()> {
    if buf.len() < need {
        *buf = dev.alloc_zeros::<T>(need)?;
    }
    Ok(())
}

// Keyed by `(DeviceId, ThreadId)` so threads sharing a `CudaDevice` (which uses `CU_STREAM_PER_THREAD`) never alias scratch.
type ScratchMap<T> = Mutex<HashMap<(DeviceId, ThreadId), Arc<Mutex<T>>>>;

fn get_scratch<T>(
    pool: &OnceLock<ScratchMap<T>>,
    dev: &CudaDevice,
    init: impl FnOnce(&CudaDevice) -> Result<T>,
) -> Result<Arc<Mutex<T>>> {
    let map = pool.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let entry = match guard.entry((dev.id(), std::thread::current().id())) {
        std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
        std::collections::hash_map::Entry::Vacant(e) => e.insert(Arc::new(Mutex::new(init(dev)?))).clone(),
    };
    Ok(entry)
}

// ---------------------------------------------------------------- RMSNorm & ViT Kernels (Stage P2.0 / P2.1)

/// Grouped RMSNorm matching `nn::RmsNorm::forward` (accumulates mean-square in FP32, applies FP32 `scale`).
pub fn rmsnorm(x: &Tensor, scale: &Tensor, groups: usize, eps: f64) -> Result<Tensor> {
    ensure!(groups > 0, "groups must be > 0");
    let (x, scale) = (contig(x)?, contig(scale)?);
    let dtype = x.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "rmsnorm CUDA kernel only supports F32/BF16, got {dtype:?}");
    ensure!(scale.dtype() == DType::F32, "rmsnorm scale must be F32, got {:?}", scale.dtype());

    let dims = x.dims();
    ensure!(!dims.is_empty(), "rmsnorm input must be at least 1D");
    let wide = *dims.last().unwrap();
    ensure!(wide > 0 && wide.is_multiple_of(groups), "last dim {wide} must be > 0 and divisible by {groups}");
    let (size, rows) = (wide / groups, x.elem_count() / wide);
    ensure!(scale.elem_count() == wide, "rmsnorm scale len {} != last dim {wide}", scale.elem_count());
    ensure!(
        i32::try_from(groups).is_ok() && i32::try_from(rows.saturating_mul(groups)).is_ok() && i32::try_from(size).is_ok(),
        "rmsnorm dimensions overflow i32: rows={rows}, groups={groups}, size={size}"
    );

    let ((xs, xl), (ss, sl)) = (x.storage_and_layout(), scale.storage_and_layout());
    let (xc, sc) = (as_cuda(&xs, "rmsnorm")?, as_cuda(&ss, "rmsnorm")?);
    let dev = xc.device.clone();
    check_same_device(&dev, &[sc], "rmsnorm")?;
    if x.elem_count() == 0 {
        return Ok(x.clone());
    }
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, x.elem_count())?;
    {
        let (xp, _gx) = storage_const_ptr(xc, xl, &stream, dtype)?;
        let (sp, _gs) = storage_const_ptr(sc, sl, &stream, DType::F32)?;
        let (op, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe { qwen4_rmsnorm(dtype, xp, sp, op, rows as c_int, groups as c_int, size as c_int, eps as f32, stream_ptr(&stream)) };
        check_cuda(rc, "qwen4_rmsnorm")?;
    }
    Ok(cuda_tensor(&dev, out_slice, x.shape().clone()))
}

/// Fused LayerNorm matching `vision::LayerNorm::forward` (two-pass FP32 mean/variance, FP32 scale & shift).
pub fn layernorm(x: &Tensor, scale: &Tensor, shift: &Tensor, eps: f64) -> Result<Tensor> {
    let (x, scale, shift) = (contig(x)?, contig(scale)?, contig(shift)?);
    let dtype = x.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "layernorm CUDA kernel only supports F32/BF16, got {dtype:?}");
    ensure!(scale.dtype() == DType::F32 && shift.dtype() == DType::F32, "layernorm scale/shift must be F32");

    let dims = x.dims();
    ensure!(!dims.is_empty(), "layernorm input must be at least 1D");
    let cols = *dims.last().unwrap();
    ensure!(cols > 0, "layernorm last dim must be > 0");
    let rows = x.elem_count() / cols;
    ensure!(scale.elem_count() == cols && shift.elem_count() == cols, "layernorm scale/shift len mismatch");
    ensure!(i32::try_from(rows).is_ok() && i32::try_from(cols).is_ok(), "layernorm dims overflow i32");

    let ((xs, xl), (scs, scl), (shs, shl)) = (x.storage_and_layout(), scale.storage_and_layout(), shift.storage_and_layout());
    let (xc, scc, shc) = (as_cuda(&xs, "layernorm")?, as_cuda(&scs, "layernorm")?, as_cuda(&shs, "layernorm")?);
    let dev = xc.device.clone();
    check_same_device(&dev, &[scc, shc], "layernorm")?;
    if x.elem_count() == 0 {
        return Ok(x.clone());
    }
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, x.elem_count())?;
    {
        let (xp, _gx) = storage_const_ptr(xc, xl, &stream, dtype)?;
        let (scp, _gsc) = storage_const_ptr(scc, scl, &stream, DType::F32)?;
        let (shp, _gsh) = storage_const_ptr(shc, shl, &stream, DType::F32)?;
        let (op, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe { qwen4_layernorm(dtype, xp, scp, shp, op, rows as c_int, cols as c_int, eps as f32, stream_ptr(&stream)) };
        check_cuda(rc, "qwen4_layernorm")?;
    }
    Ok(cuda_tensor(&dev, out_slice, x.shape().clone()))
}

/// Fused ViT QKV split + FP32 2D RoPE + `[N, 3, H, D] -> 3 × [H, N, D]` transpose in one kernel.
pub fn vit_qkv_rope_split(qkv: &Tensor, cos: &Tensor, sin: &Tensor, heads: usize, dim: usize) -> Result<(Tensor, Tensor, Tensor)> {
    let (qkv, cos, sin) = (contig(qkv)?, contig(cos)?, contig(sin)?);
    let dtype = qkv.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "vit_qkv_rope_split supports F32/BF16, got {dtype:?}");
    ensure!(cos.dtype() == DType::F32 && sin.dtype() == DType::F32, "vit cos/sin must be F32");
    ensure!(heads > 0 && dim > 0 && dim.is_multiple_of(2), "invalid heads={heads} or odd dim={dim}");

    let (n, total_cols) = qkv.dims2()?;
    ensure!(total_cols == 3 * heads * dim, "qkv cols {total_cols} != 3 * {heads} * {dim}");
    ensure!(
        matches!(cos.dims(), [cn, cd] | [cn, 1, cd] if *cn == n && *cd == dim)
            && matches!(sin.dims(), [sn, sd] | [sn, 1, sd] if *sn == n && *sd == dim),
        "cos/sin shape mismatch: cos={:?}, sin={:?}, expected ({n}, [1,] {dim})",
        cos.dims(),
        sin.dims()
    );
    ensure!(i32::try_from(heads.saturating_mul(n)).is_ok() && i32::try_from(dim).is_ok(), "vit_qkv dims overflow i32");

    let ((qkvs, qkvl), (coss, cosl), (sins, sinl)) = (qkv.storage_and_layout(), cos.storage_and_layout(), sin.storage_and_layout());
    let (qkvc, cosc, sinc) = (as_cuda(&qkvs, "vit_qkv_rope_split")?, as_cuda(&coss, "vit_qkv_rope_split")?, as_cuda(&sins, "vit_qkv_rope_split")?);
    let dev = qkvc.device.clone();
    check_same_device(&dev, &[cosc, sinc], "vit_qkv_rope_split")?;
    if n == 0 {
        let empty = qkv.reshape((heads, 0, dim))?;
        return Ok((empty.clone(), empty.clone(), empty));
    }
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let elems = heads * n * dim;
    let (mut q_slice, mut k_slice, mut v_slice) = (alloc_slice(&dev, dtype, elems)?, alloc_slice(&dev, dtype, elems)?, alloc_slice(&dev, dtype, elems)?);
    {
        let (qkvp, _g0) = storage_const_ptr(qkvc, qkvl, &stream, dtype)?;
        let (cosp, _g1) = storage_const_ptr(cosc, cosl, &stream, DType::F32)?;
        let (sinp, _g2) = storage_const_ptr(sinc, sinl, &stream, DType::F32)?;
        let (qp, _gq) = slice_mut_ptr(&mut q_slice, &stream);
        let (kp, _gk) = slice_mut_ptr(&mut k_slice, &stream);
        let (vp, _gv) = slice_mut_ptr(&mut v_slice, &stream);
        let rc = unsafe { qwen4_vit_qkv_rope_split(dtype, qkvp, cosp, sinp, qp, kp, vp, n as c_int, heads as c_int, dim as c_int, stream_ptr(&stream)) };
        check_cuda(rc, "qwen4_vit_qkv_rope_split")?;
    }
    let shape = Shape::from_dims(&[heads, n, dim]);
    Ok((cuda_tensor(&dev, q_slice, shape.clone()), cuda_tensor(&dev, k_slice, shape.clone()), cuda_tensor(&dev, v_slice, shape)))
}

struct SoftmaxScaleInplace {
    scale: f32,
}

impl InplaceOp1 for SoftmaxScaleInplace {
    fn name(&self) -> &'static str {
        "qwen4_softmax_scale_inplace"
    }

    fn cpu_fwd(&self, _storage: &mut CpuStorage, _layout: &Layout) -> candle_core::Result<()> {
        candle_core::bail!("qwen4_softmax_scale_inplace is CUDA-only")
    }

    fn cuda_fwd(&self, storage: &mut CudaStorage, layout: &Layout) -> candle_core::Result<()> {
        if !layout.is_contiguous() {
            candle_core::bail!("softmax_scale_inplace requires contiguous tensor");
        }
        let dims = layout.dims();
        if dims.is_empty() || *dims.last().unwrap() == 0 {
            candle_core::bail!("softmax_scale_inplace requires at least 1D tensor with non-zero last dim");
        }
        let cols = *dims.last().unwrap();
        let total = layout.shape().elem_count();
        if total == 0 {
            return Ok(());
        }
        let rows = total / cols;
        if i32::try_from(rows).is_err() || i32::try_from(cols).is_err() {
            candle_core::bail!("softmax_scale_inplace dims overflow i32: rows={rows}, cols={cols}");
        }
        let dev = storage.device.clone();
        set_device(&dev).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let stream = dev.cuda_stream();
        let dtype = storage.dtype();
        let byte_offset = layout.start_offset() * dtype.size_in_bytes();
        let (base, _guard) = match &mut storage.slice {
            CudaStorageSlice::F32(s) => s.device_ptr_mut(&stream),
            CudaStorageSlice::BF16(s) => s.device_ptr_mut(&stream),
            _ => candle_core::bail!("softmax_scale_inplace supports F32/BF16, got {dtype:?}"),
        };
        let ptr = (base as usize + byte_offset) as *mut c_void;
        let rc = unsafe { qwen4_softmax_scale_inplace(dtype, ptr, rows as c_int, cols as c_int, self.scale, stream_ptr(&stream)) };
        check_cuda(rc, "qwen4_softmax_scale_inplace").map_err(|e| candle_core::Error::Msg(e.to_string()))
    }
}

/// In-place scaled FP32-accumulated softmax over the last dimension of a freshly created contiguous CUDA tensor.
pub fn softmax_scale_inplace(x: &Tensor, scale: f64) -> Result<()> {
    x.inplace_op1(&SoftmaxScaleInplace { scale: scale as f32 })?;
    Ok(())
}

/// Fused `[H, N, D] -> [N, H * D]` transpose + flatten for ViT attention output.
pub fn vit_heads_to_tokens(x: &Tensor) -> Result<Tensor> {
    let x = contig(x)?;
    let dtype = x.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "vit_heads_to_tokens supports F32/BF16, got {dtype:?}");
    let (heads, n, dim) = x.dims3()?;
    ensure!(i32::try_from(heads.saturating_mul(n)).is_ok() && i32::try_from(dim).is_ok(), "vit_heads_to_tokens dims overflow i32");

    let (xs, xl) = x.storage_and_layout();
    let xc = as_cuda(&xs, "vit_heads_to_tokens")?;
    let dev = xc.device.clone();
    if x.elem_count() == 0 {
        return Ok(x.reshape((n, heads * dim))?);
    }
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, x.elem_count())?;
    {
        let (sp, _gs) = storage_const_ptr(xc, xl, &stream, dtype)?;
        let (dp, _gd) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe { qwen4_vit_heads_to_tokens(dtype, sp, dp, heads as c_int, n as c_int, dim as c_int, stream_ptr(&stream)) };
        check_cuda(rc, "qwen4_vit_heads_to_tokens")?;
    }
    Ok(cuda_tensor(&dev, out_slice, (n, heads * dim)))
}

/// Direct GPU `u8` RGB patchify into `[n_patches, 3 * frames * p * p]` in `dtype` (`F32` or `BF16`).
/// Cuts H2D upload by 8x vs CPU `Vec<f32>` patchification while matching `Vision::cut` bit-for-bit.
pub fn vit_patchify_u8(
    rgb: &[u8],
    coords: &[u32],
    img_width: usize,
    p: usize,
    frames: usize,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "vit_patchify_u8 supports F32/BF16, got {dtype:?}");
    ensure!(coords.len().is_multiple_of(2), "vit_patchify_u8 coords length must be even");
    ensure!(img_width > 0 && p > 0 && frames > 0, "vit_patchify_u8 requires positive width/patch/frames");
    ensure!(rgb.len().is_multiple_of(img_width * 3), "vit_patchify_u8 rgb len must be multiple of width*3");
    let img_height = rgb.len() / (img_width * 3);
    let n_patches = coords.len() / 2;
    let patch_elems = 3 * frames * p * p;
    if n_patches == 0 {
        return Ok(Tensor::zeros((0, patch_elems), dtype, device)?);
    }
    for &[r, c] in coords.as_chunks::<2>().0 {
        let (r, c) = (r as usize, c as usize);
        ensure!(
            r.checked_add(1).and_then(|v| v.checked_mul(p)).is_some_and(|y| y <= img_height)
                && c.checked_add(1).and_then(|v| v.checked_mul(p)).is_some_and(|x| x <= img_width),
            "vit_patchify_u8 patch ({r}, {c}) out of bounds for {img_width}x{img_height}"
        );
    }
    ensure!(
        i32::try_from(n_patches).is_ok()
            && i32::try_from(img_width).is_ok()
            && i32::try_from(p).is_ok()
            && i32::try_from(frames).is_ok(),
        "vit_patchify_u8 dims overflow i32"
    );
    let dev = match device {
        Device::Cuda(d) => d,
        _ => bail!("vit_patchify_u8 requires CUDA device"),
    };
    set_device(dev)?;
    let stream = dev.cuda_stream();
    let d_rgb = dev.clone_htod(rgb)?;
    let d_coords = dev.clone_htod(coords)?;
    let mut out_slice = alloc_slice(dev, dtype, n_patches * patch_elems)?;
    {
        let (rp, _gr) = d_rgb.device_ptr(&stream);
        let (cp, _gc) = d_coords.device_ptr(&stream);
        let (op, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe {
            qwen4_vit_patchify_u8(
                dtype,
                rp as *const u8,
                cp as *const u32,
                op,
                n_patches as c_int,
                img_width as c_int,
                p as c_int,
                frames as c_int,
                stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_vit_patchify_u8")?;
    }
    Ok(cuda_tensor(dev, out_slice, (n_patches, patch_elems)))
}

/// Non-causal tiled BF16 WMMA ViT FlashAttention: `[H, N, D]` Q/K/V -> `[N, H * D]` BF16 (fuses `vit_heads_to_tokens`).
pub fn vit_flash_attn_bf16(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Tensor> {
    let (q, k, v) = (contig(q)?, contig(k)?, contig(v)?);
    ensure!(
        q.dtype() == DType::BF16 && k.dtype() == DType::BF16 && v.dtype() == DType::BF16,
        "vit_flash_attn_bf16 requires BF16 Q/K/V"
    );
    let (heads, n, dim) = q.dims3()?;
    ensure!(
        k.dims() == [heads, n, dim] && v.dims() == [heads, n, dim]
            && dim > 0 && dim <= 128 && heads > 0 && heads <= 65535 && n.div_ceil(32) <= 65535
            && i32::try_from(n).is_ok(),
        "vit_flash_attn_bf16 shape/bounds mismatch"
    );
    let ((qs, ql), (ks, kl), (vs, vl)) = (q.storage_and_layout(), k.storage_and_layout(), v.storage_and_layout());
    let (qc, kc, vc) = (as_cuda(&qs, "vit_flash_attn_bf16")?, as_cuda(&ks, "vit_flash_attn_bf16")?, as_cuda(&vs, "vit_flash_attn_bf16")?);
    let dev = qc.device.clone();
    check_same_device(&dev, &[kc, vc], "vit_flash_attn_bf16")?;
    if n == 0 {
        return Ok(Tensor::zeros((0, heads * dim), DType::BF16, &Device::Cuda(dev))?);
    }
    set_device(&dev)?;
    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, DType::BF16, n * heads * dim)?;
    {
        let (qp, _gq) = storage_const_ptr(qc, ql, &stream, DType::BF16)?;
        let (kp, _gk) = storage_const_ptr(kc, kl, &stream, DType::BF16)?;
        let (vp, _gv) = storage_const_ptr(vc, vl, &stream, DType::BF16)?;
        let (op, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe {
            qwen4_vit_flash_attn_bf16(
                qp, kp, vp, op, heads as c_int, n as c_int, dim as c_int, scale as f32, stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_vit_flash_attn_bf16")?;
    }
    Ok(cuda_tensor(&dev, out_slice, (n, heads * dim)))
}

// ---------------------------------------------------------------- MoE Scratch & Kernels (Stage P2.2)

struct MoeScratch {
    top_idx: CudaSlice<u32>,
    top_w: CudaSlice<f32>,
    shared_w: CudaSlice<f32>,
    counts: CudaSlice<i32>,
    cursors: CudaSlice<i32>,
    tile_expert: CudaSlice<i32>,
    tile_start: CudaSlice<i32>,
    tile_count: CudaSlice<i32>,
    d_num_tiles: CudaSlice<i32>,
    sorted_tokens: CudaSlice<i32>,
    token_slot: CudaSlice<i32>,
    inter_bytes: CudaSlice<u8>,
    down_out_bytes: CudaSlice<u8>,
}

impl MoeScratch {
    fn new(dev: &CudaDevice) -> Result<Self> {
        Ok(Self {
            top_idx: dev.alloc_zeros(32)?,
            top_w: dev.alloc_zeros(32)?,
            shared_w: dev.alloc_zeros(1)?,
            counts: dev.alloc_zeros(256)?,
            cursors: dev.alloc_zeros(256)?,
            tile_expert: dev.alloc_zeros(256)?,
            tile_start: dev.alloc_zeros(256)?,
            tile_count: dev.alloc_zeros(256)?,
            d_num_tiles: dev.alloc_zeros(1)?,
            sorted_tokens: dev.alloc_zeros(32)?,
            token_slot: dev.alloc_zeros(32)?,
            inter_bytes: dev.alloc_zeros(64 * 1024)?,
            down_out_bytes: dev.alloc_zeros(64 * 1024)?,
        })
    }

    fn ensure_decode(&mut self, dev: &CudaDevice, top_k: usize, inter_bytes: usize) -> Result<()> {
        grow(&mut self.top_idx, dev, top_k)?;
        grow(&mut self.top_w, dev, top_k)?;
        grow(&mut self.inter_bytes, dev, inter_bytes)
    }

    fn ensure_prefill(
        &mut self, dev: &CudaDevice, total_assigns: usize, num_experts: usize, max_tiles: usize,
        inter_bytes: usize, down_out_bytes: usize,
    ) -> Result<()> {
        grow(&mut self.top_idx, dev, total_assigns)?;
        grow(&mut self.top_w, dev, total_assigns)?;
        grow(&mut self.sorted_tokens, dev, total_assigns)?;
        grow(&mut self.token_slot, dev, total_assigns)?;
        grow(&mut self.counts, dev, num_experts)?;
        grow(&mut self.cursors, dev, num_experts)?;
        grow(&mut self.tile_expert, dev, max_tiles)?;
        grow(&mut self.tile_start, dev, max_tiles)?;
        grow(&mut self.tile_count, dev, max_tiles)?;
        grow(&mut self.inter_bytes, dev, inter_bytes)?;
        grow(&mut self.down_out_bytes, dev, down_out_bytes)
    }
}

static MOE_SCRATCH: OnceLock<ScratchMap<MoeScratch>> = OnceLock::new();

/// Fused CUDA MoE (`Ops::experts` implementation) supporting both `T = 1` decode and `T > 1` deterministic prefill.
/// `gate_up` is `[E, 2 * inner, hidden]` and `down` is `[E, hidden, inner]`.
pub fn moe_experts(x: &Tensor, probs: &Tensor, gate_up: &Tensor, down: &Tensor, top_k: usize) -> Result<Tensor> {
    let (x, probs, gate_up, down) = (contig(x)?, contig(probs)?, contig(gate_up)?, contig(down)?);
    let dtype = x.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "moe_experts supports F32/BF16, got {dtype:?}");
    ensure!(probs.dtype() == DType::F32, "moe_experts expects FP32 probs, got {:?}", probs.dtype());
    ensure!(gate_up.dtype() == dtype && down.dtype() == dtype, "moe weight dtype mismatch");

    let (tokens, hidden) = x.dims2()?;
    let (p_tokens, num_experts) = probs.dims2()?;
    let (e_gu, two_inner, gu_hidden) = gate_up.dims3()?;
    let (e_dn, dn_hidden, inner) = down.dims3()?;
    ensure!(
        p_tokens == tokens && e_gu == num_experts && e_dn == num_experts && two_inner == 2 * inner && gu_hidden == hidden && dn_hidden == hidden,
        "moe_experts shape mismatch: x={:?} probs={:?} gate_up={:?} down={:?}",
        x.dims(), probs.dims(), gate_up.dims(), down.dims()
    );
    ensure!(top_k > 0 && top_k <= 32 && top_k <= num_experts && hidden > 0 && inner > 0, "invalid moe_experts dims");
    ensure!(
        i32::try_from(tokens.saturating_mul(top_k)).is_ok()
            && i32::try_from(hidden).is_ok()
            && i32::try_from(inner).is_ok()
            && i32::try_from(num_experts).is_ok(),
        "moe_experts dims overflow i32"
    );
    if tokens == 0 {
        return Ok(x);
    }

    let ((xs, xl), (ps, pl), (gus, gul), (dns, dnl)) =
        (x.storage_and_layout(), probs.storage_and_layout(), gate_up.storage_and_layout(), down.storage_and_layout());
    let (xc, pc, guc, dnc) =
        (as_cuda(&xs, "moe_experts")?, as_cuda(&ps, "moe_experts")?, as_cuda(&gus, "moe_experts")?, as_cuda(&dns, "moe_experts")?);
    let dev = xc.device.clone();
    check_same_device(&dev, &[pc, guc, dnc], "moe_experts")?;
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, tokens * hidden)?;
    let scratch_arc = get_scratch(&MOE_SCRATCH, &dev, MoeScratch::new)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;

    {
        let (xp, _gx) = storage_const_ptr(xc, xl, &stream, dtype)?;
        let (pp, _gp) = storage_const_ptr(pc, pl, &stream, DType::F32)?;
        let (gup, _ggu) = storage_const_ptr(guc, gul, &stream, dtype)?;
        let (dnp, _gdn) = storage_const_ptr(dnc, dnl, &stream, dtype)?;
        let (outp, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let raw_stream = stream_ptr(&stream);

        if tokens == 1 {
            let smem_gu = hidden * dtype.size_in_bytes();
            let smem_dn = top_k * inner * dtype.size_in_bytes();
            ensure!(smem_gu <= 48 * 1024 && smem_dn <= 48 * 1024, "moe_decode SMEM exceeds 48 KB: gu={smem_gu} dn={smem_dn}");
            scratch.ensure_decode(&dev, top_k, smem_dn.max(16))?;

            let (idx_p, _gi) = scratch.top_idx.device_ptr_mut(&stream);
            let (w_p, _gw) = scratch.top_w.device_ptr_mut(&stream);
            let (inter_p, _gin) = scratch.inter_bytes.device_ptr_mut(&stream);
            let rc = unsafe {
                qwen4_moe_decode_probs(
                    dtype, xp, pp, gup, dnp, outp, idx_p as *mut u32, w_p as *mut f32, inter_p as *mut c_void,
                    hidden as c_int, inner as c_int, num_experts as c_int, top_k as c_int, raw_stream,
                )
            };
            check_cuda(rc, "qwen4_moe_decode_probs")?;
        } else {
            let total_assigns = tokens * top_k;
            let max_tiles = total_assigns / 16 + num_experts;
            ensure!(i32::try_from(max_tiles).is_ok(), "moe_prefill max_tiles overflow");
            let inter_bytes = total_assigns * inner * dtype.size_in_bytes();
            let down_out_bytes = total_assigns * hidden * dtype.size_in_bytes();
            scratch.ensure_prefill(&dev, total_assigns, num_experts, max_tiles, inter_bytes.max(16), down_out_bytes.max(16))?;

            let (idx_p, _g0) = scratch.top_idx.device_ptr_mut(&stream);
            let (w_p, _g1) = scratch.top_w.device_ptr_mut(&stream);
            let (cnt_p, _g2) = scratch.counts.device_ptr_mut(&stream);
            let (cur_p, _g3) = scratch.cursors.device_ptr_mut(&stream);
            let (te_p, _g4) = scratch.tile_expert.device_ptr_mut(&stream);
            let (ts_p, _g5) = scratch.tile_start.device_ptr_mut(&stream);
            let (tc_p, _g6) = scratch.tile_count.device_ptr_mut(&stream);
            let (nt_p, _g7) = scratch.d_num_tiles.device_ptr_mut(&stream);
            let (st_p, _g8) = scratch.sorted_tokens.device_ptr_mut(&stream);
            let (sl_p, _g9) = scratch.token_slot.device_ptr_mut(&stream);
            let (inter_p, _g10) = scratch.inter_bytes.device_ptr_mut(&stream);
            let (dout_p, _g11) = scratch.down_out_bytes.device_ptr_mut(&stream);
            let rc = unsafe {
                qwen4_moe_prefill(
                    dtype, xp, pp, gup, dnp, outp,
                    idx_p as *mut u32, w_p as *mut f32, cnt_p as *mut c_int, cur_p as *mut c_int,
                    te_p as *mut c_int, ts_p as *mut c_int, tc_p as *mut c_int, nt_p as *mut c_int,
                    st_p as *mut c_int, sl_p as *mut c_int, inter_p as *mut c_void, dout_p as *mut c_void,
                    tokens as c_int, hidden as c_int, inner as c_int, num_experts as c_int, top_k as c_int, max_tiles as c_int,
                    raw_stream,
                )
            };
            check_cuda(rc, "qwen4_moe_prefill")?;
        }
    }
    drop(scratch_guard);
    Ok(cuda_tensor(&dev, out_slice, (tokens, hidden)))
}

/// Fully fused `T = 1` MoE decode combining router softmax + top-k + 8 routed experts + shared expert in 3 kernels.
/// `router_sg_logits` is `[1, E + 1]` (last column is the raw `shared_gate` logit).
#[allow(clippy::too_many_arguments)]
pub fn moe_decode_fused(
    x: &Tensor, router_sg_logits: &Tensor, gate_up: &Tensor, down: &Tensor,
    shared_gate_up: &Tensor, shared_down: &Tensor, top_k: usize,
) -> Result<Tensor> {
    let (x, logits, gate_up, down, sgu, sdn) = (
        contig(x)?, contig(router_sg_logits)?, contig(gate_up)?, contig(down)?, contig(shared_gate_up)?, contig(shared_down)?,
    );
    let dtype = x.dtype();
    ensure!(
        matches!(dtype, DType::F32 | DType::BF16)
            && logits.dtype() == dtype && gate_up.dtype() == dtype && down.dtype() == dtype
            && sgu.dtype() == dtype && sdn.dtype() == dtype,
        "moe_decode_fused dtype mismatch"
    );

    let (tokens, hidden) = x.dims2()?;
    ensure!(tokens == 1, "moe_decode_fused requires T == 1, got {tokens}");
    let (ltok, lcols) = logits.dims2()?;
    let (num_experts, two_inner, gu_h) = gate_up.dims3()?;
    let (e_dn, dn_h, inner) = down.dims3()?;
    let (s_two_inner, s_gu_h) = sgu.dims2()?;
    let (s_dn_h, s_inner) = sdn.dims2()?;
    ensure!(
        ltok == 1 && lcols == num_experts + 1 && e_dn == num_experts && two_inner == 2 * inner
            && gu_h == hidden && dn_h == hidden && s_two_inner == 2 * inner && s_gu_h == hidden
            && s_dn_h == hidden && s_inner == inner,
        "moe_decode_fused shape mismatch"
    );
    ensure!(top_k > 0 && top_k <= 32 && top_k <= num_experts && hidden > 0 && inner > 0, "invalid moe_decode_fused dims");
    ensure!(i32::try_from(hidden).is_ok() && i32::try_from(inner).is_ok() && i32::try_from(num_experts).is_ok(), "moe_decode_fused dims overflow i32");
    let smem_gu = hidden * dtype.size_in_bytes();
    let smem_dn = (top_k + 1) * inner * dtype.size_in_bytes();
    ensure!(smem_gu <= 48 * 1024 && smem_dn <= 48 * 1024, "moe_decode_fused SMEM exceeds 48 KB");

    let ((xs, xl), (ls, ll), (gus, gul), (dns, dnl), (sgus, sgul), (sdns, sdnl)) = (
        x.storage_and_layout(), logits.storage_and_layout(), gate_up.storage_and_layout(),
        down.storage_and_layout(), sgu.storage_and_layout(), sdn.storage_and_layout(),
    );
    let (xc, lc, guc, dnc, sguc, sdnc) = (
        as_cuda(&xs, "moe_decode_fused")?, as_cuda(&ls, "moe_decode_fused")?, as_cuda(&gus, "moe_decode_fused")?,
        as_cuda(&dns, "moe_decode_fused")?, as_cuda(&sgus, "moe_decode_fused")?, as_cuda(&sdns, "moe_decode_fused")?,
    );
    let dev = xc.device.clone();
    check_same_device(&dev, &[lc, guc, dnc, sguc, sdnc], "moe_decode_fused")?;
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, hidden)?;
    let scratch_arc = get_scratch(&MOE_SCRATCH, &dev, MoeScratch::new)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    scratch.ensure_decode(&dev, top_k, smem_dn.max(16))?;

    {
        let (xp, _gx) = storage_const_ptr(xc, xl, &stream, dtype)?;
        let (lp, _gl) = storage_const_ptr(lc, ll, &stream, dtype)?;
        let (gup, _ggu) = storage_const_ptr(guc, gul, &stream, dtype)?;
        let (dnp, _gdn) = storage_const_ptr(dnc, dnl, &stream, dtype)?;
        let (sgup, _gsgu) = storage_const_ptr(sguc, sgul, &stream, dtype)?;
        let (sdnp, _gsdn) = storage_const_ptr(sdnc, sdnl, &stream, dtype)?;
        let (outp, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let (idx_p, _gi) = scratch.top_idx.device_ptr_mut(&stream);
        let (w_p, _gw) = scratch.top_w.device_ptr_mut(&stream);
        let (sw_p, _gsw) = scratch.shared_w.device_ptr_mut(&stream);
        let (inter_p, _gin) = scratch.inter_bytes.device_ptr_mut(&stream);
        let rc = unsafe {
            qwen4_moe_decode_fused(
                dtype, xp, lp, gup, dnp, sgup, sdnp, outp,
                idx_p as *mut u32, w_p as *mut f32, sw_p as *mut f32, inter_p as *mut c_void,
                hidden as c_int, inner as c_int, num_experts as c_int, top_k as c_int, stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_moe_decode_fused")?;
    }
    drop(scratch_guard);
    Ok(cuda_tensor(&dev, out_slice, (1, hidden)))
}

// ---------------------------------------------------------------- StreamMix, add_back, Ngram, argmax (Stage P2.3)

struct MixScratch {
    normed_bytes: CudaSlice<u8>,
    low_bytes: CudaSlice<u8>,
    ngram_gated_bytes: CudaSlice<u8>,
    ngram_cin_bytes: CudaSlice<u8>,
    ngram_past_tmp_bytes: CudaSlice<u8>,
    argmax_vals: CudaSlice<f32>,
    argmax_idxs: CudaSlice<u32>,
    argmax_out: CudaSlice<u32>,
}

impl MixScratch {
    fn new(dev: &CudaDevice) -> Result<Self> {
        Ok(Self {
            normed_bytes: dev.alloc_zeros(64 * 1024)?,
            low_bytes: dev.alloc_zeros(4 * 1024)?,
            ngram_gated_bytes: dev.alloc_zeros(64 * 1024)?,
            ngram_cin_bytes: dev.alloc_zeros(64 * 1024)?,
            ngram_past_tmp_bytes: dev.alloc_zeros(256 * 1024)?,
            argmax_vals: dev.alloc_zeros(256)?,
            argmax_idxs: dev.alloc_zeros(256)?,
            argmax_out: dev.alloc_zeros(1)?,
        })
    }
}

static MIX_SCRATCH: OnceLock<ScratchMap<MixScratch>> = OnceLock::new();

/// Fused 3-kernel `T = 1` StreamMix decode (`hc_norm` + `down_and_back` GEMV + `up_mean` GEMV).
#[allow(clippy::too_many_arguments)]
pub fn stream_mix_decode(
    x: &Tensor, norm_scale: &Tensor, down_and_back: &Tensor, up: &Tensor,
    streams: usize, lowrank: usize, has_back: bool, eps: f64,
) -> Result<(Tensor, Option<Tensor>)> {
    let (x, norm_scale, db, up) = (contig(x)?, contig(norm_scale)?, contig(down_and_back)?, contig(up)?);
    let dtype = x.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "stream_mix_decode supports F32/BF16, got {dtype:?}");
    ensure!(norm_scale.dtype() == DType::F32 && db.dtype() == dtype && up.dtype() == dtype, "stream_mix_decode dtype mismatch");

    let (tokens, wide) = x.dims2()?;
    ensure!(tokens == 1 && streams > 0 && lowrank > 0 && wide > 0 && wide.is_multiple_of(streams), "invalid stream_mix_decode dims");
    let hidden = wide / streams;
    let expected_db_rows = lowrank + if has_back { streams } else { 0 };
    ensure!(norm_scale.elem_count() == wide && db.dims() == [expected_db_rows, wide] && up.dims() == [wide, lowrank], "stream_mix_decode weight shape mismatch");
    ensure!(
        i32::try_from(wide).is_ok() && i32::try_from(expected_db_rows).is_ok() && lowrank * dtype.size_in_bytes() <= 48 * 1024,
        "stream_mix_decode dims exceed limits"
    );

    let ((xs, xl), (ns, nl), (dbs, dbl), (ups, upl)) =
        (x.storage_and_layout(), norm_scale.storage_and_layout(), db.storage_and_layout(), up.storage_and_layout());
    let (xc, nc, dbc, upc) =
        (as_cuda(&xs, "stream_mix_decode")?, as_cuda(&ns, "stream_mix_decode")?, as_cuda(&dbs, "stream_mix_decode")?, as_cuda(&ups, "stream_mix_decode")?);
    let dev = xc.device.clone();
    check_same_device(&dev, &[nc, dbc, upc], "stream_mix_decode")?;
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut mixed_slice = alloc_slice(&dev, dtype, hidden)?;
    let mut back_slice = if has_back { Some(alloc_slice(&dev, dtype, streams)?) } else { None };
    let scratch_arc = get_scratch(&MIX_SCRATCH, &dev, MixScratch::new)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    grow(&mut scratch.normed_bytes, &dev, (wide * dtype.size_in_bytes()).max(16))?;
    grow(&mut scratch.low_bytes, &dev, (lowrank * dtype.size_in_bytes()).max(16))?;

    {
        let (xp, _gx) = storage_const_ptr(xc, xl, &stream, dtype)?;
        let (np, _gn) = storage_const_ptr(nc, nl, &stream, DType::F32)?;
        let (dbp, _gdb) = storage_const_ptr(dbc, dbl, &stream, dtype)?;
        let (upp, _gup) = storage_const_ptr(upc, upl, &stream, dtype)?;
        let (sn_p, _gsn) = scratch.normed_bytes.device_ptr_mut(&stream);
        let (sl_p, _gsl) = scratch.low_bytes.device_ptr_mut(&stream);
        let (mp, _gm) = slice_mut_ptr(&mut mixed_slice, &stream);
        let (bp, _gb) = opt_slice_mut_ptr(&mut back_slice, &stream);
        let rc = unsafe {
            qwen4_stream_mix_decode(
                dtype, xp, np, dbp, upp, sn_p as *mut c_void, sl_p as *mut c_void, mp, bp,
                hidden as c_int, lowrank as c_int, streams as c_int, eps as f32, stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_stream_mix_decode")?;
    }
    drop(scratch_guard);
    Ok((cuda_tensor(&dev, mixed_slice, (1, hidden)), back_slice.map(|s| cuda_tensor(&dev, s, (1, streams)))))
}

/// Fused prefill epilogue splitting `db[T, lowrank + has_back * streams]` into `low[T, lowrank]` and optional `back[T, streams]`.
pub fn stream_mix_split_act(db: &Tensor, lowrank: usize, streams: usize, has_back: bool) -> Result<(Tensor, Option<Tensor>)> {
    let db = contig(db)?;
    let dtype = db.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "stream_mix_split_act supports F32/BF16");
    let (tokens, cols) = db.dims2()?;
    ensure!(cols == lowrank + if has_back { streams } else { 0 } && lowrank > 0 && streams > 0, "stream_mix_split_act shape mismatch");
    ensure!(i32::try_from(tokens).is_ok() && i32::try_from(cols).is_ok(), "stream_mix_split_act dims overflow");

    let (dbs, dbl) = db.storage_and_layout();
    let dbc = as_cuda(&dbs, "stream_mix_split_act")?;
    let dev = dbc.device.clone();
    if tokens == 0 {
        return Ok((db.narrow(1, 0, lowrank)?, if has_back { Some(db.narrow(1, lowrank, streams)?) } else { None }));
    }
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut low_slice = alloc_slice(&dev, dtype, tokens * lowrank)?;
    let mut back_slice = if has_back { Some(alloc_slice(&dev, dtype, tokens * streams)?) } else { None };
    {
        let (dbp, _gdb) = storage_const_ptr(dbc, dbl, &stream, dtype)?;
        let (lp, _gl) = slice_mut_ptr(&mut low_slice, &stream);
        let (bp, _gb) = opt_slice_mut_ptr(&mut back_slice, &stream);
        let rc = unsafe { qwen4_stream_mix_split_act(dtype, dbp, lp, bp, tokens as c_int, lowrank as c_int, streams as c_int, stream_ptr(&stream)) };
        check_cuda(rc, "qwen4_stream_mix_split_act")?;
    }
    Ok((cuda_tensor(&dev, low_slice, (tokens, lowrank)), back_slice.map(|s| cuda_tensor(&dev, s, (tokens, streams)))))
}

/// Fused prefill epilogue computing `mean_s(sigmoid(up_out[t, s, d]) * normed[t, s, d])`.
pub fn stream_mix_sigmoid_mean(up_out: &Tensor, normed: &Tensor, streams: usize) -> Result<Tensor> {
    let (up_out, normed) = (contig(up_out)?, contig(normed)?);
    let dtype = up_out.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16) && normed.dtype() == dtype, "stream_mix_sigmoid_mean dtype mismatch");
    let (tokens, wide) = up_out.dims2()?;
    ensure!(normed.dims() == [tokens, wide] && streams > 0 && wide > 0 && wide.is_multiple_of(streams), "stream_mix_sigmoid_mean shape mismatch");
    let hidden = wide / streams;
    ensure!(i32::try_from(tokens).is_ok() && i32::try_from(hidden).is_ok() && i32::try_from(streams).is_ok(), "dims overflow");

    let ((us, ul), (ns, nl)) = (up_out.storage_and_layout(), normed.storage_and_layout());
    let (uc, nc) = (as_cuda(&us, "stream_mix_sigmoid_mean")?, as_cuda(&ns, "stream_mix_sigmoid_mean")?);
    let dev = uc.device.clone();
    check_same_device(&dev, &[nc], "stream_mix_sigmoid_mean")?;
    if tokens == 0 {
        return Ok(up_out.narrow(1, 0, hidden)?);
    }
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, tokens * hidden)?;
    {
        let (up_p, _gu) = storage_const_ptr(uc, ul, &stream, dtype)?;
        let (nm_p, _gn) = storage_const_ptr(nc, nl, &stream, dtype)?;
        let (op, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe { qwen4_stream_mix_sigmoid_mean(dtype, up_p, nm_p, op, tokens as c_int, hidden as c_int, streams as c_int, stream_ptr(&stream)) };
        check_cuda(rc, "qwen4_stream_mix_sigmoid_mean")?;
    }
    Ok(cuda_tensor(&dev, out_slice, (tokens, hidden)))
}

/// Fused `add_back(streams, out, back)`: `dst[t, s, d] = streams[t, s, d] + out[t, d] * back[t, s]`.
pub fn add_back(streams_in: &Tensor, out_in: &Tensor, back_in: &Tensor) -> Result<Tensor> {
    let (streams_in, out_in, back_in) = (contig(streams_in)?, contig(out_in)?, contig(back_in)?);
    let dtype = streams_in.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16) && out_in.dtype() == dtype && back_in.dtype() == dtype, "add_back dtype mismatch");
    let (tokens, wide) = streams_in.dims2()?;
    let (ot, hidden) = out_in.dims2()?;
    let (bt, streams) = back_in.dims2()?;
    ensure!(ot == tokens && bt == tokens && hidden > 0 && streams > 0 && wide == streams * hidden, "add_back shape mismatch");
    ensure!(i32::try_from(tokens).is_ok() && i32::try_from(hidden).is_ok() && i32::try_from(streams).is_ok(), "add_back dims overflow");

    if tokens == 0 {
        return Ok(streams_in);
    }
    let ((ss, sl), (os, ol), (bs, bl)) = (streams_in.storage_and_layout(), out_in.storage_and_layout(), back_in.storage_and_layout());
    let (sc, oc, bc) = (as_cuda(&ss, "add_back")?, as_cuda(&os, "add_back")?, as_cuda(&bs, "add_back")?);
    let dev = sc.device.clone();
    check_same_device(&dev, &[oc, bc], "add_back")?;
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut dst_slice = alloc_slice(&dev, dtype, tokens * wide)?;
    {
        let (sp, _gs) = storage_const_ptr(sc, sl, &stream, dtype)?;
        let (op, _go) = storage_const_ptr(oc, ol, &stream, dtype)?;
        let (bp, _gb) = storage_const_ptr(bc, bl, &stream, dtype)?;
        let (dp, _gd) = slice_mut_ptr(&mut dst_slice, &stream);
        let rc = unsafe { qwen4_add_back(dtype, sp, op, bp, dp, tokens as c_int, hidden as c_int, streams as c_int, stream_ptr(&stream)) };
        check_cuda(rc, "qwen4_add_back")?;
    }
    Ok(cuda_tensor(&dev, dst_slice, (tokens, wide)))
}

/// Fused `add_back + grouped RMSNorm`: returns `(h_out, normed_out)` in one kernel launch (P2.7C).
pub fn add_back_hc_norm(
    streams_in: &Tensor, out_in: &Tensor, back_in: &Tensor, norm_scale: &Tensor, eps: f64,
) -> Result<(Tensor, Tensor)> {
    let (streams_in, out_in, back_in) = (contig(streams_in)?, contig(out_in)?, contig(back_in)?);
    let norm_scale = contig(&norm_scale.to_dtype(DType::F32)?)?;
    let dtype = streams_in.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16) && out_in.dtype() == dtype && back_in.dtype() == dtype, "add_back_hc_norm dtype mismatch");
    let (tokens, wide) = streams_in.dims2()?;
    let (ot, hidden) = out_in.dims2()?;
    let (bt, streams) = back_in.dims2()?;
    ensure!(ot == tokens && bt == tokens && hidden > 0 && streams > 0 && wide == streams * hidden, "add_back_hc_norm shape mismatch");
    ensure!(norm_scale.dims() == [streams, hidden] || norm_scale.dims() == [wide], "add_back_hc_norm scale shape mismatch");

    let ((ss, sl), (os, ol), (bs, bl), (ns, nl)) = (
        streams_in.storage_and_layout(), out_in.storage_and_layout(),
        back_in.storage_and_layout(), norm_scale.storage_and_layout(),
    );
    let (sc, oc, bc, nc) = (
        as_cuda(&ss, "add_back_hc_norm")?, as_cuda(&os, "add_back_hc_norm")?,
        as_cuda(&bs, "add_back_hc_norm")?, as_cuda(&ns, "add_back_hc_norm")?,
    );
    let dev = sc.device.clone();
    check_same_device(&dev, &[oc, bc, nc], "add_back_hc_norm")?;
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut h_out = alloc_slice(&dev, dtype, tokens * wide)?;
    let mut normed_out = alloc_slice(&dev, dtype, tokens * wide)?;
    {
        let (sp, _gs) = storage_const_ptr(sc, sl, &stream, dtype)?;
        let (op, _go) = storage_const_ptr(oc, ol, &stream, dtype)?;
        let (bp, _gb) = storage_const_ptr(bc, bl, &stream, dtype)?;
        let (np, _gn) = storage_const_ptr(nc, nl, &stream, DType::F32)?;
        let (hp, _gh) = slice_mut_ptr(&mut h_out, &stream);
        let (nop, _gno) = slice_mut_ptr(&mut normed_out, &stream);
        let rc = unsafe {
            qwen4_add_back_hc_norm(
                dtype, sp, op, bp, np, hp, nop,
                tokens as c_int, hidden as c_int, streams as c_int, eps as f32, stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_add_back_hc_norm")?;
    }
    Ok((cuda_tensor(&dev, h_out, (tokens, wide)), cuda_tensor(&dev, normed_out, (tokens, wide))))
}

/// Fused `V <= 8` StreamMix verify kernel: returns `(mixed, Option<back>)` (P2.7C).
#[allow(clippy::too_many_arguments)]
pub fn stream_mix_verify_v(
    x: &Tensor, norm_scale: &Tensor, down_and_back: &Tensor, up: &Tensor,
    hidden: usize, lowrank: usize, streams: usize, has_back: bool, eps: f64,
) -> Result<(Tensor, Option<Tensor>)> {
    let (x, down_and_back, up) = (contig(x)?, contig(down_and_back)?, contig(up)?);
    let norm_scale = contig(&norm_scale.to_dtype(DType::F32)?)?;
    let dtype = x.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16) && down_and_back.dtype() == dtype && up.dtype() == dtype, "stream_mix_verify_v dtype mismatch");
    let (tokens, wide) = x.dims2()?;
    ensure!((1..=8).contains(&tokens) && wide == streams * hidden, "stream_mix_verify_v shape mismatch");
    let db_rows = lowrank + if has_back { streams } else { 0 };
    ensure!(down_and_back.dims() == [db_rows, wide] && up.dims() == [wide, lowrank], "stream_mix_verify_v weight shape mismatch");
    ensure!(norm_scale.dims() == [streams, hidden] || norm_scale.dims() == [wide], "stream_mix_verify_v scale shape mismatch");

    let ((xs, xl), (ns, nl), (dbs, dbl), (us, ul)) = (
        x.storage_and_layout(), norm_scale.storage_and_layout(),
        down_and_back.storage_and_layout(), up.storage_and_layout(),
    );
    let (xc, nc, dbc, uc) = (
        as_cuda(&xs, "stream_mix_verify_v")?, as_cuda(&ns, "stream_mix_verify_v")?,
        as_cuda(&dbs, "stream_mix_verify_v")?, as_cuda(&us, "stream_mix_verify_v")?,
    );
    let dev = xc.device.clone();
    check_same_device(&dev, &[nc, dbc, uc], "stream_mix_verify_v")?;
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut s_normed = alloc_slice(&dev, dtype, tokens * wide)?;
    let mut s_low = alloc_slice(&dev, dtype, tokens * lowrank)?;
    let mut mixed = alloc_slice(&dev, dtype, tokens * hidden)?;
    let mut back = if has_back { Some(alloc_slice(&dev, dtype, tokens * streams)?) } else { None };
    {
        let (xp, _gx) = storage_const_ptr(xc, xl, &stream, dtype)?;
        let (np, _gn) = storage_const_ptr(nc, nl, &stream, DType::F32)?;
        let (dbp, _gdb) = storage_const_ptr(dbc, dbl, &stream, dtype)?;
        let (up_p, _gu) = storage_const_ptr(uc, ul, &stream, dtype)?;
        let (snp, _gsn) = slice_mut_ptr(&mut s_normed, &stream);
        let (slp, _gsl) = slice_mut_ptr(&mut s_low, &stream);
        let (mp, _gm) = slice_mut_ptr(&mut mixed, &stream);
        let (bp, _gb) = match back.as_mut() {
            Some(b) => {
                let (p, g) = slice_mut_ptr(b, &stream);
                (p, Some(g))
            }
            None => (std::ptr::null_mut(), None),
        };
        let rc = unsafe {
            qwen4_stream_mix_verify_v(
                dtype, xp, np, dbp, up_p, snp, slp, mp, bp,
                tokens as c_int, hidden as c_int, lowrank as c_int, streams as c_int,
                eps as f32, 0, stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_stream_mix_verify_v")?;
    }
    Ok((
        cuda_tensor(&dev, mixed, (tokens, hidden)),
        back.map(|b| cuda_tensor(&dev, b, (tokens, streams))),
    ))
}

/// Queries `(free_bytes, total_bytes)` of VRAM on `dev` via `cudaMemGetInfo`.
pub fn mem_get_info(dev: &CudaDevice) -> Result<(usize, usize)> {
    set_device(dev)?;
    let (mut free_b, mut total_b) = (0usize, 0usize);
    check_cuda(unsafe { qwen4_cuda_mem_get_info(&mut free_b, &mut total_b) }, "cudaMemGetInfo")?;
    Ok((free_b, total_b))
}

/// Native `[N, K]` row-major BF16 GEMV (`y[M, N] = x[M, K] @ w[N, K]^T`, strict FP32 accumulation) (P2.7E).
pub fn gemv_bf16(x: &Tensor, w_nk: &Tensor) -> Result<Tensor> {
    let (x, w_nk) = (contig(x)?, contig(w_nk)?);
    ensure!(x.dtype() == DType::BF16 && w_nk.dtype() == DType::BF16, "gemv_bf16 requires BF16 tensors");
    let (m, k) = x.dims2()?;
    let (n, wk) = w_nk.dims2()?;
    ensure!(k == wk && m > 0 && n > 0 && k > 0, "gemv_bf16 shape mismatch: x={:?}, w={:?}", x.dims(), w_nk.dims());
    let ((xs, xl), (ws, wl)) = (x.storage_and_layout(), w_nk.storage_and_layout());
    let (xc, wc) = (as_cuda(&xs, "gemv_bf16")?, as_cuda(&ws, "gemv_bf16")?);
    let dev = xc.device.clone();
    check_same_device(&dev, &[wc], "gemv_bf16")?;
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut y_slice = alloc_slice(&dev, DType::BF16, m * n)?;
    {
        let (xp, _gx) = storage_const_ptr(xc, xl, &stream, DType::BF16)?;
        let (wp, _gw) = storage_const_ptr(wc, wl, &stream, DType::BF16)?;
        let (yp, _gy) = slice_mut_ptr(&mut y_slice, &stream);
        let rc = unsafe { qwen4_gemv_bf16(xp, wp, yp, m as c_int, n as c_int, k as c_int, stream_ptr(&stream)) };
        check_cuda(rc, "qwen4_gemv_bf16")?;
    }
    Ok(cuda_tensor(&dev, y_slice, (m, n)))
}

#[allow(clippy::too_many_arguments)]
fn ngram_launch(
    dev: &CudaDevice, stream: &CudaStream, dtype: DType,
    x: &Tensor, k_raw: &Tensor, val: &Tensor,
    key_scale: &Tensor, query_scale: &Tensor, conv_scale: &Tensor, conv_w: &Tensor,
    past_in_ptr: *const c_void, past_out_ptr: *mut c_void,
    tokens: usize, hidden: usize, streams: usize, kernel_size: usize, dilation: usize, eps: f64,
    gated_buf: &mut CudaSlice<u8>, cin_buf: &mut CudaSlice<u8>, ctx: &str,
) -> Result<CudaStorageSlice> {
    let wide = streams * hidden;
    let ((xs, xl), (ks, kl), (vs, vl), (kss, ksl), (qss, qsl), (css, csl), (cws, cwl)) = (
        x.storage_and_layout(), k_raw.storage_and_layout(), val.storage_and_layout(),
        key_scale.storage_and_layout(), query_scale.storage_and_layout(), conv_scale.storage_and_layout(),
        conv_w.storage_and_layout(),
    );
    let (xc, kc, vc, ksc, qsc, csc, cwc) = (
        as_cuda(&xs, ctx)?, as_cuda(&ks, ctx)?, as_cuda(&vs, ctx)?,
        as_cuda(&kss, ctx)?, as_cuda(&qss, ctx)?, as_cuda(&css, ctx)?, as_cuda(&cws, ctx)?,
    );
    check_same_device(dev, &[xc, kc, vc, ksc, qsc, csc, cwc], ctx)?;
    grow(gated_buf, dev, (tokens * wide * dtype.size_in_bytes()).max(16))?;
    grow(cin_buf, dev, (tokens * wide * dtype.size_in_bytes()).max(16))?;

    let mut out_slice = alloc_slice(dev, dtype, tokens * wide)?;
    {
        let (xp, _g0) = storage_const_ptr(xc, xl, stream, dtype)?;
        let (kp, _g1) = storage_const_ptr(kc, kl, stream, dtype)?;
        let (vp, _g2) = storage_const_ptr(vc, vl, stream, dtype)?;
        let (ksp, _g3) = storage_const_ptr(ksc, ksl, stream, DType::F32)?;
        let (qsp, _g4) = storage_const_ptr(qsc, qsl, stream, DType::F32)?;
        let (csp, _g5) = storage_const_ptr(csc, csl, stream, DType::F32)?;
        let (cwp, _g6) = storage_const_ptr(cwc, cwl, stream, dtype)?;
        let (sg_p, _g7) = gated_buf.device_ptr_mut(stream);
        let (sc_p, _g8) = cin_buf.device_ptr_mut(stream);
        let (op, _g9) = slice_mut_ptr(&mut out_slice, stream);
        let rc = unsafe {
            qwen4_ngram(
                dtype, xp, kp, vp, ksp, qsp, csp, past_in_ptr, cwp,
                sg_p as *mut c_void, sc_p as *mut c_void, op, past_out_ptr,
                tokens as c_int, hidden as c_int, streams as c_int, kernel_size as c_int, dilation as c_int, eps as f32,
                stream_ptr(stream),
            )
        };
        check_cuda(rc, ctx)?;
    }
    Ok(out_slice)
}

/// 64-bit GPU-side N-gram table gather (`qwen4_ngram_gather_gpu`) supporting `1..=128` GPU shards
/// without 32-bit `index_select` overflow on the 40.96 GB (`20.48e9` BF16 elements) Qwen4 table.
#[allow(clippy::too_many_arguments)]
pub fn ngram_gather_gpu(
    ids: &[u32],
    last: [u32; 2],
    gpu_parts: &[Tensor],
    multipliers: &[i64],
    sizes: &[i64],
    offsets: &[i64],
    per_ngram: usize,
    width: usize,
    part_rows: usize,
    eos: u32,
    dev: &CudaDevice,
    dtype: DType,
) -> Result<Tensor> {
    let tokens = ids.len();
    let num_heads = sizes.len();
    ensure!(tokens > 0 && num_heads > 0 && !gpu_parts.is_empty(), "invalid ngram_gather_gpu inputs");
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "ngram_gather_gpu supports F32/BF16, got {dtype:?}");
    set_device(dev)?;

    let stream = dev.cuda_stream();
    let mut shard_ptrs_host = Vec::with_capacity(gpu_parts.len());
    for part in gpu_parts {
        ensure!(part.dtype() == dtype && part.is_contiguous(), "ngram_gather_gpu shard dtype/contiguity mismatch");
        let (st, ly) = part.storage_and_layout();
        let sc = as_cuda(&st, "ngram_gather_gpu")?;
        check_same_device(dev, &[sc], "ngram_gather_gpu")?;
        let (ptr, _g) = storage_const_ptr(sc, ly, &stream, dtype)?;
        shard_ptrs_host.push(ptr as u64);
    }

    let d_ids = dev.memcpy_stod(ids)?;
    let d_last2 = dev.memcpy_stod(&last)?;
    let d_ptrs = dev.memcpy_stod(&shard_ptrs_host)?;
    let d_mult = dev.memcpy_stod(multipliers)?;
    let d_sizes = dev.memcpy_stod(sizes)?;
    let d_offsets = dev.memcpy_stod(offsets)?;
    let mut out_slice = alloc_slice(dev, dtype, tokens * num_heads * width)?;

    {
        let (p_ids, _g1) = d_ids.device_ptr(&stream);
        let (p_last2, _g2) = d_last2.device_ptr(&stream);
        let (p_ptrs, _g3) = d_ptrs.device_ptr(&stream);
        let (p_mult, _g4) = d_mult.device_ptr(&stream);
        let (p_sizes, _g5) = d_sizes.device_ptr(&stream);
        let (p_offsets, _g6) = d_offsets.device_ptr(&stream);
        let (p_out, _g7) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe {
            qwen4_ngram_gather_gpu(
                dtype,
                p_ids as *const u32,
                p_last2 as *const u32,
                p_ptrs as *const u64,
                p_mult as *const i64,
                p_sizes as *const i64,
                p_offsets as *const i64,
                p_out,
                tokens as c_int,
                num_heads as c_int,
                per_ngram as c_int,
                width as c_int,
                part_rows,
                eos,
                stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_ngram_gather_gpu")?;
    }
    Ok(cuda_tensor(dev, out_slice, (tokens, num_heads * width)))
}

/// Fused Layer-1 Ngram gating + 3× RmsNorm + dilated causal depthwise conv1d + silu + residual.
/// Returns `(out[T, wide], new_past[keep, wide])`.
#[allow(clippy::too_many_arguments)]
pub fn ngram_fused(
    x: &Tensor, k_raw: &Tensor, val: &Tensor,
    key_scale: &Tensor, query_scale: &Tensor, conv_scale: &Tensor,
    past: &Tensor, conv_w: &Tensor, streams: usize, dilation: usize, eps: f64,
) -> Result<(Tensor, Tensor)> {
    let (x, k_raw, val, key_scale, query_scale, conv_scale, past, conv_w) = (
        contig(x)?, contig(k_raw)?, contig(val)?, contig(key_scale)?,
        contig(query_scale)?, contig(conv_scale)?, contig(past)?, contig(conv_w)?,
    );
    let dtype = x.dtype();
    ensure!(
        matches!(dtype, DType::F32 | DType::BF16) && k_raw.dtype() == dtype && val.dtype() == dtype
            && past.dtype() == dtype && conv_w.dtype() == dtype,
        "ngram_fused dtype mismatch"
    );
    ensure!(key_scale.dtype() == DType::F32 && query_scale.dtype() == DType::F32 && conv_scale.dtype() == DType::F32, "ngram_fused scales must be F32");

    let (tokens, wide) = x.dims2()?;
    ensure!(streams > 0 && wide > 0 && wide.is_multiple_of(streams) && dilation > 0, "invalid ngram_fused dims");
    let hidden = wide / streams;
    let (kernel_size, cw) = conv_w.dims2()?;
    let (keep, pw) = past.dims2()?;
    ensure!(
        k_raw.dims() == [tokens, wide] && val.dims() == [tokens, hidden]
            && key_scale.elem_count() == wide && query_scale.elem_count() == wide && conv_scale.elem_count() == wide
            && kernel_size > 0 && cw == wide && pw == wide && keep == (kernel_size - 1) * dilation,
        "ngram_fused shape mismatch"
    );
    ensure!(
        i32::try_from(tokens).is_ok() && i32::try_from(wide).is_ok() && i32::try_from(kernel_size).is_ok()
            && i32::try_from(dilation).is_ok() && i32::try_from(tokens.saturating_add(keep)).is_ok(),
        "ngram_fused dims overflow"
    );

    if tokens == 0 {
        return Ok((x, past));
    }
    let (ps, pl) = past.storage_and_layout();
    let pc = as_cuda(&ps, "ngram_fused")?;
    let dev = pc.device.clone();
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut past_out_slice = if keep > 0 { Some(alloc_slice(&dev, dtype, keep * wide)?) } else { None };
    let scratch_arc = get_scratch(&MIX_SCRATCH, &dev, MixScratch::new)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    let out_slice = {
        let (pp, _gp) = if keep > 0 {
            let (p, g) = storage_const_ptr(pc, pl, &stream, dtype)?;
            (p, Some(g))
        } else {
            (std::ptr::null(), None)
        };
        let (pop, _gpo) = opt_slice_mut_ptr(&mut past_out_slice, &stream);
        ngram_launch(
            &dev, &stream, dtype, &x, &k_raw, &val, &key_scale, &query_scale, &conv_scale, &conv_w,
            pp, pop, tokens, hidden, streams, kernel_size, dilation, eps,
            &mut scratch.ngram_gated_bytes, &mut scratch.ngram_cin_bytes, "qwen4_ngram",
        )?
    };
    drop((scratch_guard, ps));
    let new_past = match past_out_slice {
        Some(s) => cuda_tensor(&dev, s, (keep, wide)),
        None => past,
    };
    Ok((cuda_tensor(&dev, out_slice, (tokens, wide)), new_past))
}

/// Deterministic 2-stage GPU `argmax` returning a single `u32` (4 bytes D2H, works directly on BF16 or F32).
pub fn argmax_u32(logits: &Tensor) -> Result<u32> {
    let logits = contig(logits)?;
    let dtype = logits.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "argmax_u32 supports F32/BF16, got {dtype:?}");
    let n = logits.elem_count();
    ensure!(n > 0 && u32::try_from(n).is_ok(), "argmax_u32 invalid length {n}");

    let (ls, ll) = logits.storage_and_layout();
    let lc = as_cuda(&ls, "argmax_u32")?;
    let dev = lc.device.clone();
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let scratch_arc = get_scratch(&MIX_SCRATCH, &dev, MixScratch::new)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    {
        let (lp, _gl) = storage_const_ptr(lc, ll, &stream, dtype)?;
        let (bvp, _gbv) = scratch.argmax_vals.device_ptr_mut(&stream);
        let (bip, _gbi) = scratch.argmax_idxs.device_ptr_mut(&stream);
        let (op, _go) = scratch.argmax_out.device_ptr_mut(&stream);
        let rc = unsafe { qwen4_argmax(dtype, lp, bvp as *mut f32, bip as *mut u32, op as *mut u32, n, stream_ptr(&stream)) };
        check_cuda(rc, "qwen4_argmax")?;
    }
    Ok(dev.clone_dtoh(&scratch.argmax_out)?[0])
}

// ---------------------------------------------------------------- Gated DeltaNet (Stage P2.4 + P2.8 static prefill scratch)

const GDN_CUBLAS_WS_BYTES: usize = 4 * 1024 * 1024;

struct GdnScratch {
    // Drop `cublas` before `cublas_ws` so workspace outlives the cuBLAS handle.
    cublas: Option<graph::CublasHandle>,
    cublas_ws: CudaSlice<u8>,
    mixed_f32: CudaSlice<f32>,
    y_f32: CudaSlice<f32>,
    past_tmp_bytes: CudaSlice<u8>,
    // Static reusable chunkwise WY prefill arena (eliminates 600+ cudaMallocAsync per prefill!).
    q_prep: CudaSlice<f32>,
    k_prep: CudaSlice<f32>,
    v_prep: CudaSlice<f32>,
    dec_prep: CudaSlice<f32>,
    beta_prep: CudaSlice<f32>,
    q_pad: CudaSlice<f32>,
    k_pad: CudaSlice<f32>,
    q_dec: CudaSlice<f32>,
    k_dec: CudaSlice<f32>,
    k_beta: CudaSlice<f32>,
    k_beta_surv: CudaSlice<f32>,
    v_beta: CudaSlice<f32>,
    total: CudaSlice<f32>,
    block_decay: CudaSlice<f32>,
    raw_lower: CudaSlice<f32>,
    raw_within: CudaSlice<f32>,
    inv: CudaSlice<f32>,
    within: CudaSlice<f32>,
    new_v: CudaSlice<f32>,
    reads: CudaSlice<f32>,
}

impl GdnScratch {
    fn new(dev: &CudaDevice) -> Result<Self> {
        Ok(Self {
            cublas: None,
            cublas_ws: dev.alloc_zeros(16)?,
            mixed_f32: dev.alloc_zeros(8192)?,
            y_f32: dev.alloc_zeros(4096)?,
            past_tmp_bytes: dev.alloc_zeros(128 * 1024)?,
            q_prep: dev.alloc_zeros(16)?,
            k_prep: dev.alloc_zeros(16)?,
            v_prep: dev.alloc_zeros(16)?,
            dec_prep: dev.alloc_zeros(16)?,
            beta_prep: dev.alloc_zeros(16)?,
            q_pad: dev.alloc_zeros(16)?,
            k_pad: dev.alloc_zeros(16)?,
            q_dec: dev.alloc_zeros(16)?,
            k_dec: dev.alloc_zeros(16)?,
            k_beta: dev.alloc_zeros(16)?,
            k_beta_surv: dev.alloc_zeros(16)?,
            v_beta: dev.alloc_zeros(16)?,
            total: dev.alloc_zeros(16)?,
            block_decay: dev.alloc_zeros(16)?,
            raw_lower: dev.alloc_zeros(16)?,
            raw_within: dev.alloc_zeros(16)?,
            inv: dev.alloc_zeros(16)?,
            within: dev.alloc_zeros(16)?,
            new_v: dev.alloc_zeros(16)?,
            reads: dev.alloc_zeros(16)?,
        })
    }

    fn ensure_prep(&mut self, dev: &CudaDevice, tokens: usize, qkv_dim: usize, heads: usize, kd: usize, vd: usize) -> Result<()> {
        grow(&mut self.mixed_f32, dev, tokens * qkv_dim)?;
        grow(&mut self.q_prep, dev, heads * tokens * kd)?;
        grow(&mut self.k_prep, dev, heads * tokens * kd)?;
        grow(&mut self.v_prep, dev, heads * tokens * vd)?;
        grow(&mut self.dec_prep, dev, heads * tokens)?;
        grow(&mut self.beta_prep, dev, heads * tokens)?;
        grow(&mut self.y_f32, dev, heads * tokens * vd)
    }

    fn ensure_prefill(
        &mut self,
        dev: &CudaDevice,
        stream: &CudaStream,
        hb: usize,
        chunk_size: usize,
        kd: usize,
        vd: usize,
    ) -> Result<()> {
        if self.cublas.is_none() {
            grow(&mut self.cublas_ws, dev, GDN_CUBLAS_WS_BYTES)?;
            let ws_addr = self.cublas_ws.device_ptr(stream).0;
            self.cublas = Some(graph::CublasHandle::new(ws_addr, GDN_CUBLAS_WS_BYTES, stream_ptr(stream))?);
        }
        let hb_ck = hb * chunk_size * kd;
        let hb_cv = hb * chunk_size * vd;
        let hb_cc = hb * chunk_size * chunk_size;
        let hb_c = hb * chunk_size;
        grow(&mut self.q_pad, dev, hb_ck)?;
        grow(&mut self.k_pad, dev, hb_ck)?;
        grow(&mut self.q_dec, dev, hb_ck)?;
        grow(&mut self.k_dec, dev, hb_ck)?;
        grow(&mut self.k_beta, dev, hb_ck)?;
        grow(&mut self.k_beta_surv, dev, hb_ck)?;
        grow(&mut self.v_beta, dev, hb_cv)?;
        grow(&mut self.total, dev, hb_c)?;
        grow(&mut self.block_decay, dev, hb)?;
        grow(&mut self.raw_lower, dev, hb_cc)?;
        grow(&mut self.raw_within, dev, hb_cc)?;
        grow(&mut self.inv, dev, hb_cc)?;
        grow(&mut self.within, dev, hb_cc)?;
        grow(&mut self.new_v, dev, hb_cv)?;
        grow(&mut self.reads, dev, hb_ck)?;
        Ok(())
    }
}

static GDN_SCRATCH: OnceLock<ScratchMap<GdnScratch>> = OnceLock::new();

#[allow(clippy::too_many_arguments)]
fn gdn_decode_launch(
    dev: &CudaDevice, stream: &CudaStream, dtype: DType,
    proj: &Tensor, conv_w: &Tensor, decay_w: &Tensor, dt_bias: &Tensor, norm_w: &Tensor,
    past_in: *const c_void, state_in: *const c_void, state_out: *mut c_void, past_out: *mut c_void,
    key_heads: usize, heads: usize, kd: usize, vd: usize, kernel_size: usize, eps: f64, ctx: &str,
) -> Result<CudaStorageSlice> {
    let qkv_dim = 2 * key_heads * kd + heads * vd;
    let z_dim = heads * vd;
    let ((ps, pl), (cws, cwl), (ds, dl), (bs, bl), (ns, nl)) = (
        proj.storage_and_layout(), conv_w.storage_and_layout(), decay_w.storage_and_layout(),
        dt_bias.storage_and_layout(), norm_w.storage_and_layout(),
    );
    let (pc, cwc, dc, bc, nc) = (as_cuda(&ps, ctx)?, as_cuda(&cws, ctx)?, as_cuda(&ds, ctx)?, as_cuda(&bs, ctx)?, as_cuda(&ns, ctx)?);
    check_same_device(dev, &[pc, cwc, dc, bc, nc], ctx)?;

    let mut out_slice = alloc_slice(dev, dtype, z_dim)?;
    let scratch_arc = get_scratch(&GDN_SCRATCH, dev, GdnScratch::new)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    grow(&mut scratch.mixed_f32, dev, qkv_dim)?;
    grow(&mut scratch.y_f32, dev, z_dim)?;

    {
        let (pp, _g0) = storage_const_ptr(pc, pl, stream, dtype)?;
        let (cwp, _g1) = storage_const_ptr(cwc, cwl, stream, dtype)?;
        let (dp, _g2) = storage_const_ptr(dc, dl, stream, DType::F32)?;
        let (bp, _g3) = storage_const_ptr(bc, bl, stream, DType::F32)?;
        let (np, _g4) = storage_const_ptr(nc, nl, stream, DType::F32)?;
        let (sm_p, _g5) = scratch.mixed_f32.device_ptr_mut(stream);
        let (sy_p, _g6) = scratch.y_f32.device_ptr_mut(stream);
        let (op, _g7) = slice_mut_ptr(&mut out_slice, stream);
        let rc = unsafe {
            qwen4_gdn_decode_step(
                dtype, pp, past_in, cwp, state_in, dp, bp, np,
                sm_p as *mut f32, sy_p as *mut f32, op, state_out, past_out,
                key_heads as c_int, heads as c_int, kd as c_int, vd as c_int, kernel_size as c_int, eps as f32,
                stream_ptr(stream),
            )
        };
        check_cuda(rc, ctx)?;
    }
    Ok(out_slice)
}

/// Fused `T = 1` Gated DeltaNet decode step:
/// causal conv1d + SiLU -> L2-normed Q/K + FP32 rank-1 DeltaNet state update -> gated RMSNorm.
/// Returns `(gated[1, heads*vd], new_state[heads, kd, vd], new_past[keep, qkv_dim])`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_decode_step(
    proj: &Tensor, past_conv: &Tensor, conv_w: &Tensor, state: &Tensor,
    decay_w: &Tensor, dt_bias: &Tensor, norm_w: &Tensor,
    key_heads: usize, heads: usize, kd: usize, vd: usize, eps: f64,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (proj, past_conv, conv_w, state, decay_w, dt_bias, norm_w) = (
        contig(proj)?, contig(past_conv)?, contig(conv_w)?, contig(state)?,
        contig(decay_w)?, contig(dt_bias)?, contig(norm_w)?,
    );
    let dtype = proj.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16) && past_conv.dtype() == dtype && conv_w.dtype() == dtype, "gdn_decode_step dtype mismatch");
    ensure!(
        state.dtype() == DType::F32 && decay_w.dtype() == DType::F32 && dt_bias.dtype() == DType::F32 && norm_w.dtype() == DType::F32,
        "gdn_decode_step expects FP32 state/decay/dt_bias/norm"
    );
    ensure!(key_heads > 0 && heads > 0 && heads.is_multiple_of(key_heads) && kd > 0 && kd <= 128 && vd > 0, "invalid gdn dims");

    let qkv_dim = 2 * key_heads * kd + heads * vd;
    let z_dim = heads * vd;
    let proj_cols = qkv_dim + z_dim + 2 * heads;
    let (tokens, cols) = proj.dims2()?;
    let (kernel_size, cw) = conv_w.dims2()?;
    let (keep, pw) = past_conv.dims2()?;
    ensure!(
        tokens == 1 && cols == proj_cols && kernel_size > 0 && cw == qkv_dim && pw == qkv_dim && keep == kernel_size - 1
            && state.dims() == [heads, kd, vd] && decay_w.elem_count() == heads
            && dt_bias.elem_count() == heads && norm_w.elem_count() == vd,
        "gdn_decode_step shape mismatch"
    );
    ensure!(i32::try_from(proj_cols).is_ok() && i32::try_from(kernel_size).is_ok(), "gdn_decode_step dims overflow");

    let ((pcs, pcl), (ss, sl)) = (past_conv.storage_and_layout(), state.storage_and_layout());
    let (pcc, sc) = (as_cuda(&pcs, "gdn_decode_step")?, as_cuda(&ss, "gdn_decode_step")?);
    let dev = sc.device.clone();
    check_same_device(&dev, &[pcc], "gdn_decode_step")?;
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut state_out_slice = alloc_slice(&dev, DType::F32, heads * kd * vd)?;
    let mut past_out_slice = if keep > 0 { Some(alloc_slice(&dev, dtype, keep * qkv_dim)?) } else { None };
    let out_slice = {
        let (pcp, _g1) = if keep > 0 {
            let (p, g) = storage_const_ptr(pcc, pcl, &stream, dtype)?;
            (p, Some(g))
        } else {
            (std::ptr::null(), None)
        };
        let (sp, _g3) = storage_const_ptr(sc, sl, &stream, DType::F32)?;
        let (sop, _g10) = slice_mut_ptr(&mut state_out_slice, &stream);
        let (pop, _g11) = opt_slice_mut_ptr(&mut past_out_slice, &stream);
        gdn_decode_launch(
            &dev, &stream, dtype, &proj, &conv_w, &decay_w, &dt_bias, &norm_w,
            pcp, sp, sop, pop, key_heads, heads, kd, vd, kernel_size, eps, "qwen4_gdn_decode_step",
        )?
    };
    drop((pcs, ss));
    let new_past = match past_out_slice {
        Some(s) => cuda_tensor(&dev, s, (keep, qkv_dim)),
        None => past_conv,
    };
    Ok((cuda_tensor(&dev, out_slice, (1, z_dim)), cuda_tensor(&dev, state_out_slice, (heads, kd, vd)), new_past))
}

#[allow(clippy::too_many_arguments)]
fn gdn_prefill_prep_launch(
    dev: &CudaDevice, stream: &CudaStream, dtype: DType,
    proj: &Tensor, conv_w: &Tensor, decay_w: &Tensor, dt_bias: &Tensor,
    past_in: *const c_void, past_out: *mut c_void,
    tokens: usize, key_heads: usize, heads: usize, kd: usize, vd: usize, kernel_size: usize,
    mixed_buf: &mut CudaSlice<f32>, ctx: &str,
) -> Result<(CudaStorageSlice, CudaStorageSlice, CudaStorageSlice, CudaStorageSlice, CudaStorageSlice)> {
    let qkv_dim = 2 * key_heads * kd + heads * vd;
    let ((ps, pl), (cws, cwl), (ds, dl), (bs, bl)) =
        (proj.storage_and_layout(), conv_w.storage_and_layout(), decay_w.storage_and_layout(), dt_bias.storage_and_layout());
    let (pc, cwc, dc, bc) = (as_cuda(&ps, ctx)?, as_cuda(&cws, ctx)?, as_cuda(&ds, ctx)?, as_cuda(&bs, ctx)?);
    check_same_device(dev, &[pc, cwc, dc, bc], ctx)?;
    grow(mixed_buf, dev, tokens * qkv_dim)?;

    let mut q_slice = alloc_slice(dev, DType::F32, heads * tokens * kd)?;
    let mut k_slice = alloc_slice(dev, DType::F32, heads * tokens * kd)?;
    let mut v_slice = alloc_slice(dev, DType::F32, heads * tokens * vd)?;
    let mut dec_slice = alloc_slice(dev, DType::F32, heads * tokens)?;
    let mut beta_slice = alloc_slice(dev, DType::F32, heads * tokens)?;
    {
        let (pp, _g0) = storage_const_ptr(pc, pl, stream, dtype)?;
        let (cwp, _g1) = storage_const_ptr(cwc, cwl, stream, dtype)?;
        let (dp, _g2) = storage_const_ptr(dc, dl, stream, DType::F32)?;
        let (bp, _g3) = storage_const_ptr(bc, bl, stream, DType::F32)?;
        let (sm_p, _g4) = mixed_buf.device_ptr_mut(stream);
        let (qp, _g5) = slice_mut_ptr(&mut q_slice, stream);
        let (kp, _g6) = slice_mut_ptr(&mut k_slice, stream);
        let (vp, _g7) = slice_mut_ptr(&mut v_slice, stream);
        let (decp, _g8) = slice_mut_ptr(&mut dec_slice, stream);
        let (betap, _g9) = slice_mut_ptr(&mut beta_slice, stream);
        let rc = unsafe {
            qwen4_gdn_prefill_prep(
                dtype, pp, past_in, cwp, dp, bp, sm_p as *mut f32, qp, kp, vp, decp, betap, past_out,
                tokens as c_int, key_heads as c_int, heads as c_int, kd as c_int, vd as c_int, kernel_size as c_int,
                stream_ptr(stream),
            )
        };
        check_cuda(rc, ctx)?;
    }
    Ok((q_slice, k_slice, v_slice, dec_slice, beta_slice))
}

/// Fused prefill prep for `T >= 1`: causal conv1d + SiLU + GQA-expanded L2-norm Q/K + V + decay + beta + new_past.
/// Returns `(q, k, v, decay, beta, new_past)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gdn_prefill_prep(
    proj: &Tensor, past_conv: &Tensor, conv_w: &Tensor, decay_w: &Tensor, dt_bias: &Tensor,
    key_heads: usize, heads: usize, kd: usize, vd: usize,
) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)> {
    let (proj, past_conv, conv_w, decay_w, dt_bias) =
        (contig(proj)?, contig(past_conv)?, contig(conv_w)?, contig(decay_w)?, contig(dt_bias)?);
    let dtype = proj.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16) && past_conv.dtype() == dtype && conv_w.dtype() == dtype, "gdn_prefill_prep dtype mismatch");
    ensure!(decay_w.dtype() == DType::F32 && dt_bias.dtype() == DType::F32, "gdn_prefill_prep expects FP32 decay/dt_bias");
    ensure!(key_heads > 0 && heads > 0 && heads.is_multiple_of(key_heads) && kd > 0 && vd > 0, "invalid gdn dims");

    let qkv_dim = 2 * key_heads * kd + heads * vd;
    let proj_cols = qkv_dim + heads * vd + 2 * heads;
    let (tokens, cols) = proj.dims2()?;
    let (kernel_size, cw) = conv_w.dims2()?;
    let (keep, pw) = past_conv.dims2()?;
    ensure!(
        tokens > 0 && cols == proj_cols && kernel_size > 0 && cw == qkv_dim && pw == qkv_dim && keep == kernel_size - 1
            && decay_w.elem_count() == heads && dt_bias.elem_count() == heads,
        "gdn_prefill_prep shape mismatch"
    );
    ensure!(
        i32::try_from(tokens.saturating_add(keep)).is_ok() && i32::try_from(proj_cols).is_ok()
            && tokens.div_ceil(16) <= 65535 && heads <= 65535,
        "gdn_prefill_prep dims overflow"
    );

    let (pcs, pcl) = past_conv.storage_and_layout();
    let pcc = as_cuda(&pcs, "gdn_prefill_prep")?;
    let dev = pcc.device.clone();
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut past_out_slice = if keep > 0 { Some(alloc_slice(&dev, dtype, keep * qkv_dim)?) } else { None };
    let scratch_arc = get_scratch(&GDN_SCRATCH, &dev, GdnScratch::new)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    let (q_s, k_s, v_s, dec_s, beta_s) = {
        let (pcp, _g1) = if keep > 0 {
            let (p, g) = storage_const_ptr(pcc, pcl, &stream, dtype)?;
            (p, Some(g))
        } else {
            (std::ptr::null(), None)
        };
        let (pop, _g2) = opt_slice_mut_ptr(&mut past_out_slice, &stream);
        gdn_prefill_prep_launch(
            &dev, &stream, dtype, &proj, &conv_w, &decay_w, &dt_bias, pcp, pop,
            tokens, key_heads, heads, kd, vd, kernel_size, &mut scratch.mixed_f32, "qwen4_gdn_prefill_prep",
        )?
    };
    drop((scratch_guard, pcs));
    let new_past = match past_out_slice {
        Some(s) => cuda_tensor(&dev, s, (keep, qkv_dim)),
        None => past_conv,
    };
    Ok((
        cuda_tensor(&dev, q_s, (heads, tokens, kd)),
        cuda_tensor(&dev, k_s, (heads, tokens, kd)),
        cuda_tensor(&dev, v_s, (heads, tokens, vd)),
        cuda_tensor(&dev, dec_s, (heads, tokens)),
        cuda_tensor(&dev, beta_s, (heads, tokens)),
        new_past,
    ))
}

/// Fused `[heads, T, vd]` FP32 -> transpose -> RMSNorm(norm_w) * sigmoid(proj[:, z_offset..]) -> `[T, heads*vd]` in `proj.dtype()`.
pub fn gdn_gated_rmsnorm(y_htv: &Tensor, proj: &Tensor, norm_w: &Tensor, z_offset: usize, eps: f64) -> Result<Tensor> {
    let (y_htv, proj, norm_w) = (contig(y_htv)?, contig(proj)?, contig(norm_w)?);
    let dtype = proj.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "gdn_gated_rmsnorm supports F32/BF16");
    ensure!(y_htv.dtype() == DType::F32 && norm_w.dtype() == DType::F32, "gdn_gated_rmsnorm expects FP32 y/norm");
    let (heads, tokens, vd) = y_htv.dims3()?;
    let (pt, proj_cols) = proj.dims2()?;
    ensure!(pt == tokens && heads > 0 && vd > 0 && norm_w.elem_count() == vd && z_offset + heads * vd <= proj_cols, "gdn_gated_rmsnorm shape mismatch");
    ensure!(i32::try_from(tokens.saturating_mul(heads)).is_ok() && i32::try_from(proj_cols).is_ok(), "gdn_gated_rmsnorm dims overflow");

    let ((ys, yl), (ps, pl), (ns, nl)) = (y_htv.storage_and_layout(), proj.storage_and_layout(), norm_w.storage_and_layout());
    let (yc, pc, nc) = (as_cuda(&ys, "gdn_gated_rmsnorm")?, as_cuda(&ps, "gdn_gated_rmsnorm")?, as_cuda(&ns, "gdn_gated_rmsnorm")?);
    let dev = pc.device.clone();
    check_same_device(&dev, &[yc, nc], "gdn_gated_rmsnorm")?;
    if tokens == 0 {
        return Ok(proj.narrow(1, z_offset, heads * vd)?);
    }
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, tokens * heads * vd)?;
    {
        let (yp, _g0) = storage_const_ptr(yc, yl, &stream, DType::F32)?;
        let (pp, _g1) = storage_const_ptr(pc, pl, &stream, dtype)?;
        let (np, _g2) = storage_const_ptr(nc, nl, &stream, DType::F32)?;
        let (op, _g3) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe {
            qwen4_gdn_gated_rmsnorm(
                dtype, yp, pp, np, op, tokens as c_int, heads as c_int, vd as c_int,
                proj_cols as c_int, z_offset as c_int, eps as f32, stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_gdn_gated_rmsnorm")?;
    }
    Ok(cuda_tensor(&dev, out_slice, (tokens, heads * vd)))
}

#[allow(clippy::too_many_arguments)]
fn gdn_chunkwise_wy_into_ptr(
    dev: &CudaDevice,
    stream: &CudaStream,
    s: &mut GdnScratch,
    qp: *const c_void,
    kp: *const c_void,
    vp: *const c_void,
    dp: *const c_void,
    bp: *const c_void,
    state_in: *const c_void,
    state_out: *mut c_void,
    y_out_ptr: *mut c_void,
    heads: usize,
    tokens: usize,
    kd: usize,
    vd: usize,
) -> Result<()> {
    let chunk_size = tokens.next_power_of_two().min(64);
    let blocks = tokens.div_ceil(chunk_size);
    ensure!(
        i32::try_from(tokens).is_ok()
            && i32::try_from(blocks).is_ok()
            && i32::try_from(heads.saturating_mul(blocks)).is_ok(),
        "gdn chunkwise dims overflow"
    );
    let hb = heads * blocks;
    let raw_stream = stream_ptr(stream);

    s.ensure_prefill(dev, stream, hb, chunk_size, kd, vd)?;

    let cublas = s.cublas.as_ref().expect("gdn cublas initialized");
    cublas.set_stream(raw_stream)?;
    let cb_handle = cublas.raw();

    let (p_q_pad, _g0) = s.q_pad.device_ptr_mut(stream);
    let (p_k_pad, _g1) = s.k_pad.device_ptr_mut(stream);
    let (p_q_dec, _g2) = s.q_dec.device_ptr_mut(stream);
    let (p_k_dec, _g3) = s.k_dec.device_ptr_mut(stream);
    let (p_k_beta, _g4) = s.k_beta.device_ptr_mut(stream);
    let (p_k_beta_surv, _g5) = s.k_beta_surv.device_ptr_mut(stream);
    let (p_v_beta, _g6) = s.v_beta.device_ptr_mut(stream);
    let (p_total, _g7) = s.total.device_ptr_mut(stream);
    let (p_block_decay, _g8) = s.block_decay.device_ptr_mut(stream);
    let (p_raw_lower, _g9) = s.raw_lower.device_ptr_mut(stream);
    let (p_raw_within, _g10) = s.raw_within.device_ptr_mut(stream);
    let (p_inv, _g11) = s.inv.device_ptr_mut(stream);
    let (p_within, _g12) = s.within.device_ptr_mut(stream);
    let (p_new_v, _g13) = s.new_v.device_ptr_mut(stream);
    let (p_reads, _g14) = s.reads.device_ptr_mut(stream);

    // 1. Scale & pad into static scratch.
    let rc = unsafe {
        qwen4_gdn_chunk_scale_f32(
            qp, kp, vp, dp, bp,
            p_q_pad as *mut c_void, p_k_pad as *mut c_void,
            p_q_dec as *mut c_void, p_k_dec as *mut c_void,
            p_k_beta as *mut c_void, p_k_beta_surv as *mut c_void,
            p_v_beta as *mut c_void, p_total as *mut c_void, p_block_decay as *mut c_void,
            heads as c_int, tokens as c_int, blocks as c_int, chunk_size as c_int, kd as c_int, vd as c_int, raw_stream,
        )
    };
    check_cuda(rc, "qwen4_gdn_chunk_scale")?;

    // 2. Intra-chunk raw_lower = k_beta @ k_pad^T, raw_within = q_pad @ k_pad^T (strict FP32 cuBLAS).
    let rc_l = unsafe {
        qwen4_cublas_sgemm_strided_batched(
            cb_handle, 1, p_k_beta as *const c_void, p_k_pad as *const c_void, p_raw_lower as *mut c_void,
            chunk_size as c_int, chunk_size as c_int, kd as c_int, hb as c_int,
        )
    };
    graph::check_cublas(rc_l, "gdn_raw_lower_sgemm")?;
    let rc_w = unsafe {
        qwen4_cublas_sgemm_strided_batched(
            cb_handle, 1, p_q_pad as *const c_void, p_k_pad as *const c_void, p_raw_within as *mut c_void,
            chunk_size as c_int, chunk_size as c_int, kd as c_int, hb as c_int,
        )
    };
    graph::check_cublas(rc_w, "gdn_raw_within_sgemm")?;

    // 3. Causal mask + 3-step 16x16 block inversion inv = (I + lower)^{-1}.
    let rc_inv = unsafe {
        qwen4_gdn_chunk_mask_and_inv_f32(
            p_raw_lower as *const c_void, p_raw_within as *const c_void, p_total as *const c_void,
            p_inv as *mut c_void, p_within as *mut c_void,
            heads as c_int, blocks as c_int, chunk_size as c_int, raw_stream,
        )
    };
    check_cuda(rc_inv, "qwen4_gdn_chunk_mask_and_inv")?;

    // 4. WY transforms: new_v = inv @ v_beta, reads = inv @ k_beta_surv (strict FP32 cuBLAS).
    let rc_nv = unsafe {
        qwen4_cublas_sgemm_strided_batched(
            cb_handle, 0, p_inv as *const c_void, p_v_beta as *const c_void, p_new_v as *mut c_void,
            chunk_size as c_int, vd as c_int, chunk_size as c_int, hb as c_int,
        )
    };
    graph::check_cublas(rc_nv, "gdn_new_v_sgemm")?;
    let rc_rd = unsafe {
        qwen4_cublas_sgemm_strided_batched(
            cb_handle, 0, p_inv as *const c_void, p_k_beta_surv as *const c_void, p_reads as *mut c_void,
            chunk_size as c_int, kd as c_int, chunk_size as c_int, hb as c_int,
        )
    };
    graph::check_cublas(rc_rd, "gdn_reads_sgemm")?;

    // 5. Tiled vd_tile=32 on-chip FP32 chunk recurrence.
    let rc_rec = unsafe {
        qwen4_gdn_chunk_recurrence_f32(
            p_new_v as *const c_void, p_reads as *const c_void, p_q_dec as *const c_void,
            p_k_dec as *const c_void, p_within as *const c_void, p_block_decay as *const c_void,
            state_in, state_out, y_out_ptr,
            heads as c_int, tokens as c_int, blocks as c_int, chunk_size as c_int, kd as c_int, vd as c_int, raw_stream,
        )
    };
    check_cuda(rc_rec, "qwen4_gdn_chunk_recurrence")
}

#[allow(clippy::too_many_arguments)]
fn gdn_chunkwise_wy_static(
    dev: &CudaDevice,
    stream: &CudaStream,
    qp: *const c_void,
    kp: *const c_void,
    vp: *const c_void,
    dp: *const c_void,
    bp: *const c_void,
    state_in: *const c_void,
    state_out: *mut c_void,
    heads: usize,
    tokens: usize,
    kd: usize,
    vd: usize,
) -> Result<Tensor> {
    let scratch_arc = get_scratch(&GDN_SCRATCH, dev, GdnScratch::new)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let mut y_slice = alloc_slice(dev, DType::F32, heads * tokens * vd)?;
    {
        let (p_y, _gy) = slice_mut_ptr(&mut y_slice, stream);
        gdn_chunkwise_wy_into_ptr(
            dev, stream, &mut scratch_guard, qp, kp, vp, dp, bp, state_in, state_out, p_y, heads, tokens, kd, vd,
        )?;
    }
    drop(scratch_guard);
    Ok(cuda_tensor(dev, y_slice, (heads, tokens, vd)))
}

/// Strict IEEE-FP32 Gated DeltaNet `Ops::delta_rule` on CUDA (both `T = 1` direct recurrence and `T > 1` chunkwise WY + on-chip recurrence).
pub fn gdn_delta_rule(
    q: &Tensor, k: &Tensor, v: &Tensor, decay: &Tensor, beta: &Tensor, state: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (q, k, v, decay, beta, state) =
        (contig(q)?, contig(k)?, contig(v)?, contig(decay)?, contig(beta)?, contig(state)?);
    ensure!(
        q.dtype() == DType::F32 && k.dtype() == DType::F32 && v.dtype() == DType::F32
            && decay.dtype() == DType::F32 && beta.dtype() == DType::F32 && state.dtype() == DType::F32,
        "gdn_delta_rule requires FP32 tensors"
    );
    let (heads, tokens, kd) = k.dims3()?;
    let vd = v.dim(2)?;
    ensure!(
        heads > 0 && heads <= 65535 && kd > 0 && kd <= 128 && vd > 0 && i32::try_from(vd).is_ok() && vd.div_ceil(8) <= 65535
            && q.dims() == [heads, tokens, kd] && v.dims() == [heads, tokens, vd]
            && decay.dims() == [heads, tokens] && beta.dims() == [heads, tokens] && state.dims() == [heads, kd, vd],
        "gdn_delta_rule shape mismatch"
    );
    if tokens == 0 {
        return Ok((v, state));
    }

    let ((qs, ql), (ks, kl), (vs, vl), (ds, dl), (bs, bl), (ss, sl)) = (
        q.storage_and_layout(), k.storage_and_layout(), v.storage_and_layout(),
        decay.storage_and_layout(), beta.storage_and_layout(), state.storage_and_layout(),
    );
    let (qc, kc, vc, dc, bc, sc) = (
        as_cuda(&qs, "gdn_delta_rule")?, as_cuda(&ks, "gdn_delta_rule")?, as_cuda(&vs, "gdn_delta_rule")?,
        as_cuda(&ds, "gdn_delta_rule")?, as_cuda(&bs, "gdn_delta_rule")?, as_cuda(&ss, "gdn_delta_rule")?,
    );
    let dev = sc.device.clone();
    check_same_device(&dev, &[qc, kc, vc, dc, bc], "gdn_delta_rule")?;
    set_device(&dev)?;
    let stream = dev.cuda_stream();

    let mut state_out_slice = alloc_slice(&dev, DType::F32, heads * kd * vd)?;
    if tokens == 1 {
        let mut y_slice = alloc_slice(&dev, DType::F32, heads * vd)?;
        {
            let (qp, _g0) = storage_const_ptr(qc, ql, &stream, DType::F32)?;
            let (kp, _g1) = storage_const_ptr(kc, kl, &stream, DType::F32)?;
            let (vp, _g2) = storage_const_ptr(vc, vl, &stream, DType::F32)?;
            let (dp, _g3) = storage_const_ptr(dc, dl, &stream, DType::F32)?;
            let (bp, _g4) = storage_const_ptr(bc, bl, &stream, DType::F32)?;
            let (sp, _g5) = storage_const_ptr(sc, sl, &stream, DType::F32)?;
            let (sop, _g6) = slice_mut_ptr(&mut state_out_slice, &stream);
            let (yp, _g7) = slice_mut_ptr(&mut y_slice, &stream);
            let rc = unsafe {
                qwen4_gdn_delta_rule_1tok_f32(qp, kp, vp, dp, bp, sp, sop, yp, heads as c_int, kd as c_int, vd as c_int, stream_ptr(&stream))
            };
            check_cuda(rc, "qwen4_gdn_delta_rule_1tok")?;
        }
        return Ok((cuda_tensor(&dev, y_slice, (heads, 1, vd)), cuda_tensor(&dev, state_out_slice, (heads, kd, vd))));
    }

    let y = {
        let (qp, _g0) = storage_const_ptr(qc, ql, &stream, DType::F32)?;
        let (kp, _g1) = storage_const_ptr(kc, kl, &stream, DType::F32)?;
        let (vp, _g2) = storage_const_ptr(vc, vl, &stream, DType::F32)?;
        let (dp, _g3) = storage_const_ptr(dc, dl, &stream, DType::F32)?;
        let (bp, _g4) = storage_const_ptr(bc, bl, &stream, DType::F32)?;
        let (sp, _g5) = storage_const_ptr(sc, sl, &stream, DType::F32)?;
        let (sop, _g6) = slice_mut_ptr(&mut state_out_slice, &stream);
        gdn_chunkwise_wy_static(&dev, &stream, qp, kp, vp, dp, bp, sp, sop, heads, tokens, kd, vd)?
    };
    Ok((y, cuda_tensor(&dev, state_out_slice, (heads, kd, vd))))
}

// ---------------------------------------------------------------- In-place CudaState Ops & Sparse Attention (Stage P2.5)

struct AttnScratch {
    q_bytes: CudaSlice<u8>,
    sq_f32: CudaSlice<f32>,
    scores_f32: CudaSlice<f32>,
    sel_i32: CudaSlice<c_int>,
    partial_lse: CudaSlice<f32>,
    partial_out: CudaSlice<f32>,
}

impl AttnScratch {
    fn new(dev: &CudaDevice) -> Result<Self> {
        Ok(Self {
            q_bytes: dev.alloc_zeros(64 * 1024)?,
            sq_f32: dev.alloc_zeros(4096)?,
            scores_f32: dev.alloc_zeros(8192)?,
            sel_i32: dev.alloc_zeros(1024)?,
            partial_lse: dev.alloc_zeros(64 * 32)?,
            partial_out: dev.alloc_zeros(64 * 32 * 256)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self, dev: &CudaDevice, q_bytes: usize, sq_elems: usize, scores_elems: usize,
        sel_elems: usize, lse_elems: usize, part_out_elems: usize,
    ) -> Result<()> {
        grow(&mut self.q_bytes, dev, q_bytes)?;
        grow(&mut self.sq_f32, dev, sq_elems)?;
        grow(&mut self.scores_f32, dev, scores_elems)?;
        grow(&mut self.sel_i32, dev, sel_elems)?;
        grow(&mut self.partial_lse, dev, lse_elems)?;
        grow(&mut self.partial_out, dev, part_out_elems)
    }
}

static ATTN_SCRATCH: OnceLock<ScratchMap<AttnScratch>> = OnceLock::new();

/// In-place Layer-1 Ngram update operating directly on `CudaState::active_buf`.
#[allow(clippy::too_many_arguments)]
pub fn ngram_fused_state(
    x: &Tensor, k_raw: &Tensor, val: &Tensor,
    key_scale: &Tensor, query_scale: &Tensor, conv_scale: &Tensor, conv_w: &Tensor,
    state: &mut state::CudaState, streams: usize, dilation: usize, eps: f64,
) -> Result<Tensor> {
    let (x, k_raw, val, key_scale, query_scale, conv_scale, conv_w) = (
        contig(x)?, contig(k_raw)?, contig(val)?, contig(key_scale)?,
        contig(query_scale)?, contig(conv_scale)?, contig(conv_w)?,
    );
    let dtype = x.dtype();
    let (tokens, wide) = x.dims2()?;
    let hidden = wide / streams;
    let (kernel_size, _) = conv_w.dims2()?;
    let keep = (kernel_size - 1) * dilation;
    let past_off = state.layout.ngram_conv_offset.ok_or_else(|| anyhow::anyhow!("CudaState has no ngram_conv slot"))?;
    let past_bytes = state.layout.ngram_conv_bytes;
    ensure!(dtype == state.layout.dtype && i32::try_from(tokens.saturating_add(keep)).is_ok(), "ngram_fused_state dtype/dim mismatch");
    if tokens == 0 {
        return Ok(x);
    }

    let dev = state.dev.clone();
    set_device(&dev)?;
    let stream = dev.cuda_stream();
    let scratch_arc = get_scratch(&MIX_SCRATCH, &dev, MixScratch::new)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    let in_place = keep > 0 && keep <= 16;
    if keep > 0 && !in_place {
        grow(&mut scratch.ngram_past_tmp_bytes, &dev, past_bytes.max(16))?;
    }

    let out_slice = {
        let (pt_p, _g9) = scratch.ngram_past_tmp_bytes.device_ptr_mut(&stream);
        let (act_base, _ga) = state.active_buf.device_ptr_mut(&stream);
        let past_ptr = if keep > 0 { (act_base + past_off as u64) as *mut c_void } else { std::ptr::null_mut() };
        let past_out_ptr = if keep == 0 {
            std::ptr::null_mut()
        } else if in_place {
            past_ptr
        } else {
            pt_p as *mut c_void
        };
        let out_slice = ngram_launch(
            &dev, &stream, dtype, &x, &k_raw, &val, &key_scale, &query_scale, &conv_scale, &conv_w,
            past_ptr as *const c_void, past_out_ptr, tokens, hidden, streams, kernel_size, dilation, eps,
            &mut scratch.ngram_gated_bytes, &mut scratch.ngram_cin_bytes, "qwen4_ngram_state",
        )?;
        if keep > 0 && !in_place {
            memcpy_d2d_async(past_ptr, past_out_ptr as *const c_void, past_bytes, stream_ptr(&stream))?;
        }
        out_slice
    };
    drop(scratch_guard);
    Ok(cuda_tensor(&dev, out_slice, (tokens, wide)))
}

/// Zero-state-allocation in-place `T = 1` GDN decode step directly on `CudaState::active_buf`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_decode_step_state(
    proj: &Tensor, conv_w: &Tensor, decay_w: &Tensor, dt_bias: &Tensor, norm_w: &Tensor,
    state: &mut state::CudaState, rec_idx: usize, key_heads: usize, heads: usize, kd: usize, vd: usize, eps: f64,
) -> Result<Tensor> {
    let (proj, conv_w, decay_w, dt_bias, norm_w) =
        (contig(proj)?, contig(conv_w)?, contig(decay_w)?, contig(dt_bias)?, contig(norm_w)?);
    let dtype = proj.dtype();
    let (kernel_size, _) = conv_w.dims2()?;
    let keep = kernel_size - 1;
    ensure!(dtype == state.layout.dtype && kd <= 128 && rec_idx < state.layout.num_rec, "gdn_decode_step_state mismatch");

    let dev = state.dev.clone();
    set_device(&dev)?;
    let stream = dev.cuda_stream();
    let (mem_off, conv_off) = (state.layout.rec_mem_offsets[rec_idx], state.layout.rec_conv_offsets[rec_idx]);
    let out_slice = {
        let (act_base, _ga) = state.active_buf.device_ptr_mut(&stream);
        let mem_ptr = (act_base + mem_off as u64) as *mut c_void;
        let conv_ptr = if keep > 0 { (act_base + conv_off as u64) as *mut c_void } else { std::ptr::null_mut() };
        gdn_decode_launch(
            &dev, &stream, dtype, &proj, &conv_w, &decay_w, &dt_bias, &norm_w,
            conv_ptr as *const c_void, mem_ptr as *const c_void, mem_ptr, conv_ptr,
            key_heads, heads, kd, vd, kernel_size, eps, "qwen4_gdn_decode_step_state",
        )?
    };
    Ok(cuda_tensor(&dev, out_slice, (1, heads * vd)))
}

/// In-place `T > 1` GDN prefill operating directly on `CudaState::active_buf` with zero intermediate
/// GPU allocations (all 20 prefill intermediates live in the thread/device-cached `GdnScratch` arena).
#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill_state(
    proj: &Tensor, conv_w: &Tensor, decay_w: &Tensor, dt_bias: &Tensor, norm_w: &Tensor,
    state: &mut state::CudaState, rec_idx: usize, key_heads: usize, heads: usize, kd: usize, vd: usize, eps: f64,
) -> Result<Tensor> {
    let (proj, conv_w, decay_w, dt_bias, norm_w) =
        (contig(proj)?, contig(conv_w)?, contig(decay_w)?, contig(dt_bias)?, contig(norm_w)?);
    let dtype = proj.dtype();
    let (tokens, proj_cols) = proj.dims2()?;
    let qkv_dim = 2 * key_heads * kd + heads * vd;
    let (kernel_size, _) = conv_w.dims2()?;
    let keep = kernel_size - 1;
    let conv_bytes = state.layout.rec_conv_bytes;
    ensure!(
        dtype == state.layout.dtype && tokens > 1 && kd <= 128 && heads <= 65535
            && tokens.div_ceil(16) <= 65535 && rec_idx < state.layout.num_rec
            && qkv_dim + heads * vd <= proj_cols && norm_w.dtype() == DType::F32 && norm_w.elem_count() == vd,
        "gdn_prefill_state mismatch"
    );
    let (mem_off, conv_off) = (state.layout.rec_mem_offsets[rec_idx], state.layout.rec_conv_offsets[rec_idx]);

    let dev = state.dev.clone();
    set_device(&dev)?;
    let stream = dev.cuda_stream();
    let raw_stream = stream_ptr(&stream);

    let ((ps, pl), (cws, cwl), (ds, dl), (bs, bl), (ns, nl)) = (
        proj.storage_and_layout(), conv_w.storage_and_layout(), decay_w.storage_and_layout(),
        dt_bias.storage_and_layout(), norm_w.storage_and_layout(),
    );
    let (pc, cwc, dc, bc, nc) = (
        as_cuda(&ps, "gdn_prefill_state")?, as_cuda(&cws, "gdn_prefill_state")?,
        as_cuda(&ds, "gdn_prefill_state")?, as_cuda(&bs, "gdn_prefill_state")?,
        as_cuda(&ns, "gdn_prefill_state")?,
    );
    check_same_device(&dev, &[pc, cwc, dc, bc, nc], "gdn_prefill_state")?;

    let mut out_slice = alloc_slice(&dev, dtype, tokens * heads * vd)?;
    let scratch_arc = get_scratch(&GDN_SCRATCH, &dev, GdnScratch::new)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    if keep > 0 {
        grow(&mut scratch.past_tmp_bytes, &dev, conv_bytes.max(16))?;
    }
    scratch.ensure_prep(&dev, tokens, qkv_dim, heads, kd, vd)?;

    // 1. Prefill prep + race-free conv past update directly into static scratch.
    let (qp_u64, kp_u64, vp_u64, dp_u64, bp_u64, yp_u64) = {
        let (pp, _g0) = storage_const_ptr(pc, pl, &stream, dtype)?;
        let (cwp, _g1) = storage_const_ptr(cwc, cwl, &stream, dtype)?;
        let (dp, _g2) = storage_const_ptr(dc, dl, &stream, DType::F32)?;
        let (bp, _g3) = storage_const_ptr(bc, bl, &stream, DType::F32)?;
        let (sm_p, _g4) = scratch.mixed_f32.device_ptr_mut(&stream);
        let (pt_p, _g5) = scratch.past_tmp_bytes.device_ptr_mut(&stream);
        let (qp, _gq) = scratch.q_prep.device_ptr_mut(&stream);
        let (kp, _gk) = scratch.k_prep.device_ptr_mut(&stream);
        let (vp, _gv) = scratch.v_prep.device_ptr_mut(&stream);
        let (decp, _gd) = scratch.dec_prep.device_ptr_mut(&stream);
        let (betap, _gb) = scratch.beta_prep.device_ptr_mut(&stream);
        let (yp, _gy) = scratch.y_f32.device_ptr_mut(&stream);
        let (act_base, _ga) = state.active_buf.device_ptr_mut(&stream);
        let conv_ptr = if keep > 0 { (act_base + conv_off as u64) as *mut c_void } else { std::ptr::null_mut() };
        let past_out_ptr = if keep > 0 { pt_p as *mut c_void } else { std::ptr::null_mut() };
        let rc = unsafe {
            qwen4_gdn_prefill_prep(
                dtype, pp, conv_ptr as *const c_void, cwp, dp, bp, sm_p as *mut f32,
                qp as *mut c_void, kp as *mut c_void, vp as *mut c_void,
                decp as *mut c_void, betap as *mut c_void, past_out_ptr,
                tokens as c_int, key_heads as c_int, heads as c_int, kd as c_int, vd as c_int, kernel_size as c_int,
                raw_stream,
            )
        };
        check_cuda(rc, "qwen4_gdn_prefill_prep_state")?;
        if keep > 0 {
            memcpy_d2d_async(conv_ptr, past_out_ptr as *const c_void, conv_bytes, raw_stream)?;
        }
        (qp, kp, vp, decp, betap, yp)
    };

    // 2. Chunkwise IEEE-FP32 WY + tiled vd_tile=32 recurrence directly into `scratch.y_f32` and `active_buf + mem_off`.
    {
        let (act_base, _ga) = state.active_buf.device_ptr_mut(&stream);
        let mem_ptr = (act_base + mem_off as u64) as *mut c_void;
        gdn_chunkwise_wy_into_ptr(
            &dev, &stream, scratch,
            qp_u64 as *const c_void, kp_u64 as *const c_void, vp_u64 as *const c_void,
            dp_u64 as *const c_void, bp_u64 as *const c_void,
            mem_ptr as *const c_void, mem_ptr, yp_u64 as *mut c_void,
            heads, tokens, kd, vd,
        )?;
    }

    // 3. Fused gated RMSNorm reading `scratch.y_f32` -> `out_slice` (only 1 output alloc per layer!).
    {
        let (pp, _g1) = storage_const_ptr(pc, pl, &stream, dtype)?;
        let (np, _g2) = storage_const_ptr(nc, nl, &stream, DType::F32)?;
        let (op, _g3) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe {
            qwen4_gdn_gated_rmsnorm(
                dtype, yp_u64 as *const c_void, pp, np, op,
                tokens as c_int, heads as c_int, vd as c_int,
                proj_cols as c_int, qkv_dim as c_int, eps as f32, raw_stream,
            )
        };
        check_cuda(rc, "qwen4_gdn_gated_rmsnorm")?;
    }
    drop(scratch_guard);
    Ok(cuda_tensor(&dev, out_slice, (tokens, heads * vd)))
}

/// Fused Sparse Attention forward directly on `CudaState`'s static KV/index slabs and flat `tail` buffer.
#[allow(clippy::too_many_arguments)]
pub fn attn_forward_state(
    proj: &Tensor, cos: &Tensor, sin: &Tensor,
    q_scale: &Tensor, k_scale: &Tensor, sq_scale: &Tensor, sk_scale: &Tensor,
    state: &mut state::CudaState, attn_idx: usize,
    heads: usize, kv_heads: usize, dim: usize, search_heads: usize, search_dim: usize,
    limit: usize, group: usize, eps: f64,
) -> Result<Tensor> {
    attn_forward_state_inner(
        proj, cos, sin, q_scale, k_scale, sq_scale, sk_scale,
        state, Some(attn_idx), heads, kv_heads, dim, search_heads, search_dim, limit, group, eps,
    )
}

/// Fused Sparse Attention forward on `CudaState`'s dedicated MTP 1-layer KV/index slab and `mtp_tail`.
#[allow(clippy::too_many_arguments)]
pub fn attn_forward_mtp_state(
    proj: &Tensor, cos: &Tensor, sin: &Tensor,
    q_scale: &Tensor, k_scale: &Tensor, sq_scale: &Tensor, sk_scale: &Tensor,
    state: &mut state::CudaState,
    heads: usize, kv_heads: usize, dim: usize, search_heads: usize, search_dim: usize,
    limit: usize, group: usize, eps: f64,
) -> Result<Tensor> {
    attn_forward_state_inner(
        proj, cos, sin, q_scale, k_scale, sq_scale, sk_scale,
        state, None, heads, kv_heads, dim, search_heads, search_dim, limit, group, eps,
    )
}

/// KV/index/tail-only MTP slab update for `T >= 1` (`proj` is packed `[K, V, SK]` with `2*kv_heads*dim + search_dim` cols).
/// Skips Q, SQ, indexer scoring/top-K, split-K/prefill attention, and output projection.
#[allow(clippy::too_many_arguments)]
pub fn attn_prep_kv_only_mtp_state(
    proj: &Tensor, cos: &Tensor, sin: &Tensor,
    k_scale: &Tensor, sk_scale: &Tensor,
    state: &mut state::CudaState,
    kv_heads: usize, dim: usize, search_dim: usize,
    group: usize, eps: f64,
) -> Result<()> {
    let (proj, cos, sin, k_scale, sk_scale) = (
        contig(proj)?, contig(cos)?, contig(sin)?, contig(k_scale)?, contig(sk_scale)?,
    );
    let dtype = proj.dtype();
    let (tokens, proj_cols) = proj.dims2()?;
    let rotary = cos.dim(1)?;
    let past_len = state.mtp_kv_len;
    ensure!(
        past_len.saturating_add(tokens) <= state.layout.cap,
        "MTP KV slab capacity {} exceeded (past={past_len} + {tokens})",
        state.layout.cap
    );
    let expected_proj_cols = 2 * kv_heads * dim + search_dim;
    ensure!(
        state.layout.has_mtp
            && dtype == state.layout.dtype && cos.dtype() == dtype && sin.dtype() == dtype
            && cos.dims() == [tokens, rotary] && sin.dims() == [tokens, rotary]
            && k_scale.dtype() == DType::F32 && sk_scale.dtype() == DType::F32
            && k_scale.elem_count() == dim && sk_scale.elem_count() == search_dim
            && proj_cols == expected_proj_cols && tokens > 0 && tokens <= 65535
            && kv_heads > 0 && kv_heads <= 65535 && dim > 0 && dim <= 256
            && search_dim > 0 && search_dim <= 256 && rotary.is_multiple_of(2)
            && rotary <= dim && rotary <= search_dim && group > 0
            && i32::try_from(past_len.saturating_add(tokens)).is_ok(),
        "attn_prep_kv_only_mtp_state dim/bounds check failed"
    );

    let ((ps, pl), (cs, cl), (ss, sl), (kss, ksl), (skss, sksl)) = (
        proj.storage_and_layout(), cos.storage_and_layout(), sin.storage_and_layout(),
        k_scale.storage_and_layout(), sk_scale.storage_and_layout(),
    );
    let (pc, cc, sc, ksc, sksc) = (
        as_cuda(&ps, "attn_prep_kv_only_mtp_state")?, as_cuda(&cs, "attn_prep_kv_only_mtp_state")?,
        as_cuda(&ss, "attn_prep_kv_only_mtp_state")?, as_cuda(&kss, "attn_prep_kv_only_mtp_state")?,
        as_cuda(&skss, "attn_prep_kv_only_mtp_state")?,
    );
    let dev = state.dev.clone();
    check_same_device(&dev, &[pc, cc, sc, ksc, sksc], "attn_prep_kv_only_mtp_state")?;
    set_device(&dev)?;
    let stream = dev.cuda_stream();

    let mut slabs_guard = state.slabs.lock().unwrap_or_else(|e| e.into_inner());
    let slabs = &mut *slabs_guard;
    let tail_off = state.layout.mtp_tail_offset.ok_or_else(|| anyhow::anyhow!("missing mtp_tail_offset"))? as u64;

    {
        let (pp, _g0) = storage_const_ptr(pc, pl, &stream, dtype)?;
        let (cp, _g1) = storage_const_ptr(cc, cl, &stream, dtype)?;
        let (sp, _g2) = storage_const_ptr(sc, sl, &stream, dtype)?;
        let (ksp, _g3) = storage_const_ptr(ksc, ksl, &stream, DType::F32)?;
        let (sksp, _g4) = storage_const_ptr(sksc, sksl, &stream, DType::F32)?;

        let k_slice = slabs.mtp_k_slab.as_mut().ok_or_else(|| anyhow::anyhow!("missing mtp_k_slab"))?;
        let v_slice = slabs.mtp_v_slab.as_mut().ok_or_else(|| anyhow::anyhow!("missing mtp_v_slab"))?;
        let idx_slice = slabs.mtp_index_slab.as_mut().ok_or_else(|| anyhow::anyhow!("missing mtp_index_slab"))?;
        let (k_base, _gk) = k_slice.device_ptr_mut(&stream);
        let (v_base, _gv) = v_slice.device_ptr_mut(&stream);
        let (idx_base, _gi) = idx_slice.device_ptr_mut(&stream);
        let (act_base, _ga) = state.active_buf.device_ptr_mut(&stream);

        let rc = unsafe {
            qwen4_attn_prep_kv_only(
                dtype, pp, cp, sp, ksp, sksp,
                k_base as *mut c_void, v_base as *mut c_void, idx_base as *mut f32,
                (act_base + tail_off) as *mut c_void,
                tokens as c_int, past_len as c_int, kv_heads as c_int, dim as c_int,
                search_dim as c_int, rotary as c_int, group as c_int, eps as f32, stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_attn_prep_kv_only")?;
    }
    drop(slabs_guard);
    Ok(())
}

/// Direct 2-stage multi-block `verify_argmax_v` helper for unit-testing F32/BF16 parity and tie-breaking.
pub fn verify_argmax_v(logits: &Tensor) -> Result<Vec<u32>> {
    let logits = contig(logits)?;
    let dtype = logits.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "verify_argmax_v expects F32/BF16");
    let (v_tokens, vocab) = logits.dims2()?;
    ensure!(v_tokens > 0 && v_tokens <= 65535 && vocab > 0 && i32::try_from(vocab).is_ok(), "verify_argmax_v invalid shape");
    let (ls, ll) = logits.storage_and_layout();
    let lc = as_cuda(&ls, "verify_argmax_v")?;
    let dev = lc.device.clone();
    set_device(&dev)?;
    let stream = dev.cuda_stream();
    let mut block_vals = dev.alloc_zeros::<f32>(v_tokens * 64)?;
    let mut block_idxs = dev.alloc_zeros::<u32>(v_tokens * 64)?;
    let mut out_ids = dev.alloc_zeros::<u32>(v_tokens)?;
    {
        let (lp, _gl) = storage_const_ptr(lc, ll, &stream, dtype)?;
        let (bvp, _gv) = block_vals.device_ptr_mut(&stream);
        let (bip, _gi) = block_idxs.device_ptr_mut(&stream);
        let (op, _go) = out_ids.device_ptr_mut(&stream);
        let rc = unsafe {
            qwen4_verify_argmax_v(
                dtype, lp, bvp as *mut f32, bip as *mut u32, op as *mut u32,
                vocab as c_int, v_tokens as c_int, stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_verify_argmax_v")?;
    }
    Ok(dev.clone_dtoh(&out_ids)?)
}

#[allow(clippy::too_many_arguments)]
fn attn_forward_state_inner(
    proj: &Tensor, cos: &Tensor, sin: &Tensor,
    q_scale: &Tensor, k_scale: &Tensor, sq_scale: &Tensor, sk_scale: &Tensor,
    state: &mut state::CudaState, attn_idx: Option<usize>,
    heads: usize, kv_heads: usize, dim: usize, search_heads: usize, search_dim: usize,
    limit: usize, group: usize, eps: f64,
) -> Result<Tensor> {
    let (proj, cos, sin, q_scale, k_scale, sq_scale, sk_scale) = (
        contig(proj)?, contig(cos)?, contig(sin)?,
        contig(q_scale)?, contig(k_scale)?, contig(sq_scale)?, contig(sk_scale)?,
    );
    let dtype = proj.dtype();
    let (tokens, proj_cols) = proj.dims2()?;
    let rotary = cos.dim(1)?;
    let past_len = if attn_idx.is_some() { state.kv_len } else { state.mtp_kv_len };
    ensure!(past_len.saturating_add(tokens) <= state.layout.cap, "KV slab capacity {} exceeded (past={past_len} + {tokens})", state.layout.cap);
    let expected_proj_cols = heads * 2 * dim + 2 * kv_heads * dim + (search_heads + 1) * search_dim;
    ensure!(
        dtype == state.layout.dtype && cos.dtype() == dtype && sin.dtype() == dtype
            && cos.dims() == [tokens, rotary] && sin.dims() == [tokens, rotary]
            && q_scale.dtype() == DType::F32 && k_scale.dtype() == DType::F32
            && sq_scale.dtype() == DType::F32 && sk_scale.dtype() == DType::F32
            && q_scale.elem_count() == dim && k_scale.elem_count() == dim
            && sq_scale.elem_count() == search_dim && sk_scale.elem_count() == search_dim
            && proj_cols == expected_proj_cols && tokens > 0 && dim > 0 && dim <= 256
            && search_dim > 0 && search_dim <= 256 && rotary.is_multiple_of(2) && rotary <= dim && rotary <= search_dim
            && heads > 0 && kv_heads > 0 && group > 0 && heads.is_multiple_of(kv_heads)
            && (heads / kv_heads) * 32 <= 1024
            && attn_idx.map_or(state.layout.has_mtp, |i| i < state.layout.num_attn)
            && limit.is_multiple_of(group) && (heads + kv_heads + search_heads) <= 65535
            && tokens <= 65535 && i32::try_from(past_len.saturating_add(tokens)).is_ok(),
        "attn_forward_state dim/bounds check failed"
    );

    let ((ps, pl), (cs, cl), (ss, sl), (qss, qsl), (kss, ksl), (sqss, sqsl), (skss, sksl)) = (
        proj.storage_and_layout(), cos.storage_and_layout(), sin.storage_and_layout(),
        q_scale.storage_and_layout(), k_scale.storage_and_layout(), sq_scale.storage_and_layout(), sk_scale.storage_and_layout(),
    );
    let (pc, cc, sc, qsc, ksc, sqsc, sksc) = (
        as_cuda(&ps, "attn_forward_state")?, as_cuda(&cs, "attn_forward_state")?, as_cuda(&ss, "attn_forward_state")?,
        as_cuda(&qss, "attn_forward_state")?, as_cuda(&kss, "attn_forward_state")?,
        as_cuda(&sqss, "attn_forward_state")?, as_cuda(&skss, "attn_forward_state")?,
    );
    let dev = state.dev.clone();
    check_same_device(&dev, &[pc, cc, sc, qsc, ksc, sqsc, sksc], "attn_forward_state")?;
    set_device(&dev)?;
    let stream = dev.cuda_stream();

    let complete_total = (past_len + tokens) / group;
    let max_groups = limit / group;
    let mut out_slice = alloc_slice(&dev, dtype, tokens * heads * dim)?;
    let scratch_arc = get_scratch(&ATTN_SCRATCH, &dev, AttnScratch::new)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    scratch.ensure(
        &dev,
        (tokens * heads * dim * dtype.size_in_bytes()).max(16),
        (tokens * search_heads * search_dim).max(16),
        (tokens * complete_total).max(16),
        (tokens * max_groups).max(16),
        (64 * heads).max(16),
        (64 * heads * dim).max(16),
    )?;

    let mut slabs_guard = state.slabs.lock().unwrap_or_else(|e| e.into_inner());
    let slabs = &mut *slabs_guard;
    let tail_off = match attn_idx {
        Some(i) => state.layout.attn_tail_offsets[i] as u64,
        None => state.layout.mtp_tail_offset.ok_or_else(|| anyhow::anyhow!("missing mtp_tail_offset"))? as u64,
    };

    {
        let (pp, _g0) = storage_const_ptr(pc, pl, &stream, dtype)?;
        let (cp, _g1) = storage_const_ptr(cc, cl, &stream, dtype)?;
        let (sp, _g2) = storage_const_ptr(sc, sl, &stream, dtype)?;
        let (qsp, _g3) = storage_const_ptr(qsc, qsl, &stream, DType::F32)?;
        let (ksp, _g4) = storage_const_ptr(ksc, ksl, &stream, DType::F32)?;
        let (sqsp, _g5) = storage_const_ptr(sqsc, sqsl, &stream, DType::F32)?;
        let (sksp, _g6) = storage_const_ptr(sksc, sksl, &stream, DType::F32)?;

        let (qp, _gq) = scratch.q_bytes.device_ptr_mut(&stream);
        let (sqp, _gsq) = scratch.sq_f32.device_ptr_mut(&stream);
        let (scp, _gsc) = scratch.scores_f32.device_ptr_mut(&stream);
        let (selp, _gsel) = scratch.sel_i32.device_ptr_mut(&stream);
        let (lsep, _glse) = scratch.partial_lse.device_ptr_mut(&stream);
        let (partp, _gpart) = scratch.partial_out.device_ptr_mut(&stream);

        let (k_slice, v_slice, idx_slice, kv_off, idx_off) = match attn_idx {
            Some(i) => (
                &mut slabs.k_slab, &mut slabs.v_slab, &mut slabs.index_slab,
                (i * state.layout.kv_layer_bytes) as u64, (i * state.layout.index_layer_elems * 4) as u64,
            ),
            None => (
                slabs.mtp_k_slab.as_mut().ok_or_else(|| anyhow::anyhow!("missing mtp_k_slab"))?,
                slabs.mtp_v_slab.as_mut().ok_or_else(|| anyhow::anyhow!("missing mtp_v_slab"))?,
                slabs.mtp_index_slab.as_mut().ok_or_else(|| anyhow::anyhow!("missing mtp_index_slab"))?,
                0u64, 0u64,
            ),
        };
        let (k_base, _gk) = k_slice.device_ptr_mut(&stream);
        let (v_base, _gv) = v_slice.device_ptr_mut(&stream);
        let (idx_base, _gi) = idx_slice.device_ptr_mut(&stream);
        let (act_base, _ga) = state.active_buf.device_ptr_mut(&stream);

        let k_ptr = (k_base + kv_off) as *mut c_void;
        let v_ptr = (v_base + kv_off) as *mut c_void;
        let idx_ptr = (idx_base + idx_off) as *mut f32;
        let tail_ptr = (act_base + tail_off) as *mut c_void;
        let (op, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let raw_stream = stream_ptr(&stream);

        let rc1 = unsafe {
            qwen4_attn_prep_and_slab_update(
                dtype, pp, cp, sp, qsp, ksp, sqsp, sksp,
                qp as *mut c_void, sqp as *mut f32, k_ptr, v_ptr, idx_ptr, tail_ptr,
                tokens as c_int, past_len as c_int, heads as c_int, kv_heads as c_int, dim as c_int,
                search_heads as c_int, search_dim as c_int, rotary as c_int, group as c_int, eps as f32, raw_stream,
            )
        };
        check_cuda(rc1, "qwen4_attn_prep_and_slab_update")?;

        let rc2 = unsafe {
            qwen4_attn_sparse_forward(
                dtype, qp as *const c_void, k_ptr as *const c_void, v_ptr as *const c_void,
                sqp as *const f32, idx_ptr as *const f32, pp,
                scp as *mut f32, selp as *mut c_int, lsep as *mut f32, partp as *mut f32, op,
                tokens as c_int, past_len as c_int, heads as c_int, kv_heads as c_int, dim as c_int,
                search_heads as c_int, search_dim as c_int, limit as c_int, group as c_int, proj_cols as c_int,
                0, 0, raw_stream,
            )
        };
        check_cuda(rc2, "qwen4_attn_sparse_forward")?;
    }
    drop((slabs_guard, scratch_guard));
    Ok(cuda_tensor(&dev, out_slice, (tokens, heads * dim)))
}

/// Standalone `CudaOps::sparse_attention` implementation taking `[heads, tokens, dim]` Q, `[total, kv_heads, dim]` K/V,
/// and precomputed `[tokens, complete]` FP32 scores.
pub fn sparse_attention_ops(q: &Tensor, k: &Tensor, v: &Tensor, scores: &Tensor, limit: usize, group: usize) -> Result<Tensor> {
    let (q, k, v, scores) = (contig(q)?, contig(k)?, contig(v)?, contig(scores)?);
    let dtype = q.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16) && k.dtype() == dtype && v.dtype() == dtype && scores.dtype() == DType::F32, "sparse_attention_ops dtype mismatch");
    let (heads, tokens, dim) = q.dims3()?;
    let (total, kv_heads, k_dim) = k.dims3()?;
    ensure!(
        v.dims() == [total, kv_heads, dim] && k_dim == dim && total >= tokens && tokens > 0
            && dim > 0 && dim <= 256 && kv_heads > 0 && kv_heads <= 65535 && group > 0
            && heads.is_multiple_of(kv_heads) && (heads / kv_heads) * 32 <= 1024 && limit.is_multiple_of(group),
        "sparse_attention_ops shape mismatch"
    );
    let (past_len, complete_total, max_groups) = (total - tokens, total / group, limit / group);
    let scores_nonempty = complete_total > max_groups;
    ensure!(!scores_nonempty || scores.dims() == [tokens, complete_total], "sparse_attention_ops scores shape mismatch: {:?} vs ({tokens}, {complete_total})", scores.dims());

    let ((qs, ql), (ks, kl), (vs, vl)) = (q.storage_and_layout(), k.storage_and_layout(), v.storage_and_layout());
    let (qc, kc, vc) = (as_cuda(&qs, "sparse_attention_ops")?, as_cuda(&ks, "sparse_attention_ops")?, as_cuda(&vs, "sparse_attention_ops")?);
    let dev = qc.device.clone();
    check_same_device(&dev, &[kc, vc], "sparse_attention_ops")?;
    set_device(&dev)?;
    let stream = dev.cuda_stream();

    let mut out_slice = alloc_slice(&dev, dtype, heads * tokens * dim)?;
    let scratch_arc = get_scratch(&ATTN_SCRATCH, &dev, AttnScratch::new)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    scratch.ensure(&dev, 16, 16, (tokens * complete_total).max(16), (tokens * max_groups).max(16), (64 * heads).max(16), (64 * heads * dim).max(16))?;

    let (sc_s, sc_l) = scores.storage_and_layout();
    {
        let (qp, _g0) = storage_const_ptr(qc, ql, &stream, dtype)?;
        let (kp, _g1) = storage_const_ptr(kc, kl, &stream, dtype)?;
        let (vp, _g2) = storage_const_ptr(vc, vl, &stream, dtype)?;
        let (scp, _gsc) = if scores_nonempty {
            let scc = as_cuda(&sc_s, "sparse_attention_ops scores")?;
            check_same_device(&dev, &[scc], "sparse_attention_ops scores")?;
            let (p, g) = storage_const_ptr(scc, sc_l, &stream, DType::F32)?;
            (p as *mut f32, Some(g))
        } else {
            (std::ptr::null_mut(), None)
        };
        let (selp, _gsel) = scratch.sel_i32.device_ptr_mut(&stream);
        let (lsep, _glse) = scratch.partial_lse.device_ptr_mut(&stream);
        let (partp, _gpart) = scratch.partial_out.device_ptr_mut(&stream);
        let (op, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe {
            qwen4_attn_sparse_forward(
                dtype, qp, kp, vp, std::ptr::null(), std::ptr::null(), std::ptr::null(),
                scp, selp as *mut c_int, lsep as *mut f32, partp as *mut f32, op,
                tokens as c_int, past_len as c_int, heads as c_int, kv_heads as c_int, dim as c_int,
                0, 0, limit as c_int, group as c_int, 0, 1, 1, stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_attn_sparse_forward_ops")?;
    }
    drop(scratch_guard);
    Ok(cuda_tensor(&dev, out_slice, (heads, tokens, dim)))
}

/// Direct GPU deterministic Radix Top-K helper for unit-testing exact ReLU-zero tie-breaking.
pub fn attn_indexer_topk(scores: &Tensor, past_len: usize, group: usize, max_groups: usize) -> Result<Vec<i32>> {
    let scores = contig(scores)?;
    ensure!(scores.dtype() == DType::F32, "attn_indexer_topk expects F32");
    let (tokens, complete_stride) = scores.dims2()?;
    let (ss, sl) = scores.storage_and_layout();
    let sc = as_cuda(&ss, "attn_indexer_topk")?;
    let dev = sc.device.clone();
    set_device(&dev)?;
    let stream = dev.cuda_stream();
    let mut out = dev.alloc_zeros::<c_int>(tokens * max_groups)?;
    {
        let (sp, _gs) = storage_const_ptr(sc, sl, &stream, DType::F32)?;
        let (op, _go) = out.device_ptr_mut(&stream);
        let rc = unsafe {
            qwen4_attn_indexer_topk_f32(
                sp as *const f32, op as *mut c_int,
                tokens as c_int, past_len as c_int, complete_stride as c_int, group as c_int, max_groups as c_int,
                stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_attn_indexer_topk")?;
    }
    Ok(dev.clone_dtoh(&out)?)
}

// ---------------------------------------------------------------- Benchmark Helpers

/// Hardware properties of the active CUDA GPU for roofline bandwidth reporting.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub sm_count: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub peak_bw_gb_s: f64,
}

impl DeviceInfo {
    pub fn query(dev: &CudaDevice) -> Result<Self> {
        let gpu_id = set_device(dev)?;
        let mut buf: [c_char; 256] = [0; 256];
        let (mut sm, mut maj, mut min, mut bw) = (0, 0, 0, 0.0);
        let rc = unsafe {
            qwen4_cuda_device_info(gpu_id, buf.as_mut_ptr(), buf.len() as c_int, &mut sm, &mut maj, &mut min, &mut bw)
        };
        check_cuda(rc, "qwen4_cuda_device_info")?;
        let name = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned();
        Ok(Self { name, sm_count: sm, cc_major: maj, cc_minor: min, peak_bw_gb_s: bw })
    }
}

/// GPU-side event pair measuring exact kernel duration on Candle's active CUDA stream.
pub struct CudaTimer {
    start: *mut c_void,
    stop: *mut c_void,
    stream: Arc<CudaStream>,
}

impl CudaTimer {
    pub fn new(dev: &CudaDevice) -> Result<Self> {
        set_device(dev)?;
        let (mut start, mut stop) = (std::ptr::null_mut(), std::ptr::null_mut());
        check_cuda(unsafe { qwen4_cuda_event_create(&mut start) }, "cudaEventCreate(start)")?;
        if let Err(e) = check_cuda(unsafe { qwen4_cuda_event_create(&mut stop) }, "cudaEventCreate(stop)") {
            unsafe { qwen4_cuda_event_destroy(start) };
            return Err(e);
        }
        Ok(Self { start, stop, stream: dev.cuda_stream() })
    }

    fn bind_device(&self) -> Result<()> {
        check_cuda(unsafe { qwen4_cuda_set_device(self.stream.context().ordinal() as c_int) }, "cudaSetDevice")
    }

    pub fn record_start(&self) -> Result<()> {
        self.bind_device()?;
        check_cuda(unsafe { qwen4_cuda_event_record(self.start, stream_ptr(&self.stream)) }, "cudaEventRecord(start)")
    }

    pub fn record_stop_and_ms(&self) -> Result<f64> {
        self.bind_device()?;
        check_cuda(unsafe { qwen4_cuda_event_record(self.stop, stream_ptr(&self.stream)) }, "cudaEventRecord(stop)")?;
        let mut ms = 0.0f32;
        check_cuda(unsafe { qwen4_cuda_event_sync_elapsed_ms(self.start, self.stop, &mut ms) }, "cudaEventElapsedTime")?;
        Ok(ms as f64)
    }
}

impl Drop for CudaTimer {
    fn drop(&mut self) {
        unsafe {
            qwen4_cuda_event_destroy(self.start);
            qwen4_cuda_event_destroy(self.stop);
        }
    }
}

/// Evicts the GPU's L2 cache between microbenchmark iterations so single-layer benchmarks reflect cold HBM reads.
pub struct L2Flusher {
    buf: CudaSlice<u8>,
    stream: Arc<CudaStream>,
    stamp: u32,
}

impl L2Flusher {
    pub fn new(dev: &CudaDevice, bytes: usize) -> Result<Self> {
        set_device(dev)?;
        let buf = dev.alloc_zeros::<u8>(bytes)?;
        Ok(Self { buf, stream: dev.cuda_stream(), stamp: 1 })
    }

    pub fn flush(&mut self) -> Result<()> {
        check_cuda(unsafe { qwen4_cuda_set_device(self.stream.context().ordinal() as c_int) }, "cudaSetDevice")?;
        self.stamp = self.stamp.wrapping_add(1);
        let len = self.buf.len();
        let (ptr, _guard) = self.buf.device_ptr_mut(&self.stream);
        let rc = unsafe { qwen4_cuda_l2_flush(ptr as *mut c_void, len, self.stamp, stream_ptr(&self.stream)) };
        check_cuda(rc, "qwen4_cuda_l2_flush")
    }
}
