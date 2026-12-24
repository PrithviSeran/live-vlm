//! Zero-copy Rust FFI bridge to our custom CUDA kernels (`engine/cuda/*.cu`), sharing Candle's active
//! `CUstream` and `CudaDevice` context via `candle_core::cuda_backend::cudarc` (`0.19`).

pub mod graph;
pub mod mtp;
pub mod state;

use anyhow::{Result, bail, ensure};
use candle_core::backend::{BackendDevice, BackendStorage};
use candle_core::cuda_backend::{CudaStorageSlice, DeviceId};
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut, SyncOnDrop};
use candle_core::op::BackpropOp;
use candle_core::{CpuStorage, CudaDevice, CudaStorage, DType, DeviceLocation, InplaceOp1, Layout, Storage, Tensor};
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::ThreadId;

unsafe extern "C" {
    fn qwen4_cuda_set_device(device_id: c_int) -> c_int;
    fn qwen4_cuda_error_string(code: c_int) -> *const c_char;

    fn qwen4_rmsnorm_f32(
        x: *const c_void,
        scale: *const c_void,
        out: *mut c_void,
        rows: c_int,
        groups: c_int,
        size: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_rmsnorm_bf16(
        x: *const c_void,
        scale: *const c_void,
        out: *mut c_void,
        rows: c_int,
        groups: c_int,
        size: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_layernorm_f32(
        x: *const c_void,
        scale: *const c_void,
        shift: *const c_void,
        out: *mut c_void,
        rows: c_int,
        cols: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_layernorm_bf16(
        x: *const c_void,
        scale: *const c_void,
        shift: *const c_void,
        out: *mut c_void,
        rows: c_int,
        cols: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_vit_qkv_rope_split_f32(
        qkv: *const c_void,
        cos_tab: *const c_void,
        sin_tab: *const c_void,
        q_out: *mut c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        n_tokens: c_int,
        heads: c_int,
        dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_vit_qkv_rope_split_bf16(
        qkv: *const c_void,
        cos_tab: *const c_void,
        sin_tab: *const c_void,
        q_out: *mut c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        n_tokens: c_int,
        heads: c_int,
        dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_softmax_scale_inplace_f32(
        data: *mut c_void,
        rows: c_int,
        cols: c_int,
        scale: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_softmax_scale_inplace_bf16(
        data: *mut c_void,
        rows: c_int,
        cols: c_int,
        scale: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_vit_heads_to_tokens_f32(
        src: *const c_void,
        dst: *mut c_void,
        heads: c_int,
        n_tokens: c_int,
        dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_vit_heads_to_tokens_bf16(
        src: *const c_void,
        dst: *mut c_void,
        heads: c_int,
        n_tokens: c_int,
        dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_moe_decode_probs_f32(
        x: *const c_void,
        probs: *const c_void,
        gate_up: *const c_void,
        down: *const c_void,
        out: *mut c_void,
        top_idx: *mut u32,
        top_w: *mut f32,
        inter: *mut c_void,
        hidden: c_int,
        inner: c_int,
        num_experts: c_int,
        top_k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_moe_decode_probs_bf16(
        x: *const c_void,
        probs: *const c_void,
        gate_up: *const c_void,
        down: *const c_void,
        out: *mut c_void,
        top_idx: *mut u32,
        top_w: *mut f32,
        inter: *mut c_void,
        hidden: c_int,
        inner: c_int,
        num_experts: c_int,
        top_k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_moe_decode_fused_f32(
        x: *const c_void,
        router_sg_logits: *const c_void,
        gate_up: *const c_void,
        down: *const c_void,
        shared_gate_up: *const c_void,
        shared_down: *const c_void,
        out: *mut c_void,
        top_idx: *mut u32,
        top_w: *mut f32,
        shared_w: *mut f32,
        inter: *mut c_void,
        hidden: c_int,
        inner: c_int,
        num_experts: c_int,
        top_k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_moe_decode_fused_bf16(
        x: *const c_void,
        router_sg_logits: *const c_void,
        gate_up: *const c_void,
        down: *const c_void,
        shared_gate_up: *const c_void,
        shared_down: *const c_void,
        out: *mut c_void,
        top_idx: *mut u32,
        top_w: *mut f32,
        shared_w: *mut f32,
        inter: *mut c_void,
        hidden: c_int,
        inner: c_int,
        num_experts: c_int,
        top_k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_moe_prefill_f32(
        x: *const c_void,
        probs: *const c_void,
        gate_up: *const c_void,
        down: *const c_void,
        out: *mut c_void,
        top_idx: *mut u32,
        top_w: *mut f32,
        counts: *mut c_int,
        cursors: *mut c_int,
        tile_expert: *mut c_int,
        tile_start: *mut c_int,
        tile_count: *mut c_int,
        d_num_tiles: *mut c_int,
        sorted_tokens: *mut c_int,
        token_slot: *mut c_int,
        inter: *mut c_void,
        down_out: *mut c_void,
        tokens: c_int,
        hidden: c_int,
        inner: c_int,
        num_experts: c_int,
        top_k: c_int,
        max_tiles: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_moe_prefill_bf16(
        x: *const c_void,
        probs: *const c_void,
        gate_up: *const c_void,
        down: *const c_void,
        out: *mut c_void,
        top_idx: *mut u32,
        top_w: *mut f32,
        counts: *mut c_int,
        cursors: *mut c_int,
        tile_expert: *mut c_int,
        tile_start: *mut c_int,
        tile_count: *mut c_int,
        d_num_tiles: *mut c_int,
        sorted_tokens: *mut c_int,
        token_slot: *mut c_int,
        inter: *mut c_void,
        down_out: *mut c_void,
        tokens: c_int,
        hidden: c_int,
        inner: c_int,
        num_experts: c_int,
        top_k: c_int,
        max_tiles: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_stream_mix_decode_f32(
        x: *const c_void,
        norm_scale: *const c_void,
        down_and_back: *const c_void,
        up: *const c_void,
        scratch_normed: *mut c_void,
        scratch_low: *mut c_void,
        mixed_out: *mut c_void,
        back_out: *mut c_void,
        hidden: c_int,
        lowrank: c_int,
        streams: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_stream_mix_decode_bf16(
        x: *const c_void,
        norm_scale: *const c_void,
        down_and_back: *const c_void,
        up: *const c_void,
        scratch_normed: *mut c_void,
        scratch_low: *mut c_void,
        mixed_out: *mut c_void,
        back_out: *mut c_void,
        hidden: c_int,
        lowrank: c_int,
        streams: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_stream_mix_split_act_f32(
        db: *const c_void,
        low_out: *mut c_void,
        back_out: *mut c_void,
        tokens: c_int,
        lowrank: c_int,
        streams: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_stream_mix_split_act_bf16(
        db: *const c_void,
        low_out: *mut c_void,
        back_out: *mut c_void,
        tokens: c_int,
        lowrank: c_int,
        streams: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_stream_mix_sigmoid_mean_f32(
        up_out: *const c_void,
        normed: *const c_void,
        mixed_out: *mut c_void,
        tokens: c_int,
        hidden: c_int,
        streams: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_stream_mix_sigmoid_mean_bf16(
        up_out: *const c_void,
        normed: *const c_void,
        mixed_out: *mut c_void,
        tokens: c_int,
        hidden: c_int,
        streams: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_add_back_f32(
        streams_in: *const c_void,
        out_in: *const c_void,
        back_in: *const c_void,
        dst: *mut c_void,
        tokens: c_int,
        hidden: c_int,
        streams: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_add_back_bf16(
        streams_in: *const c_void,
        out_in: *const c_void,
        back_in: *const c_void,
        dst: *mut c_void,
        tokens: c_int,
        hidden: c_int,
        streams: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_argmax_f32(
        data: *const c_void,
        block_vals: *mut f32,
        block_idxs: *mut u32,
        out_idx: *mut u32,
        n: usize,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_argmax_bf16(
        data: *const c_void,
        block_vals: *mut f32,
        block_idxs: *mut u32,
        out_idx: *mut u32,
        n: usize,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_ngram_f32(
        x: *const c_void,
        k_raw: *const c_void,
        val: *const c_void,
        key_scale: *const c_void,
        query_scale: *const c_void,
        conv_scale: *const c_void,
        past_in: *const c_void,
        conv_w: *const c_void,
        scratch_gated: *mut c_void,
        scratch_conv_in: *mut c_void,
        out: *mut c_void,
        past_out: *mut c_void,
        tokens: c_int,
        hidden: c_int,
        streams: c_int,
        kernel_size: c_int,
        dilation: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_ngram_bf16(
        x: *const c_void,
        k_raw: *const c_void,
        val: *const c_void,
        key_scale: *const c_void,
        query_scale: *const c_void,
        conv_scale: *const c_void,
        past_in: *const c_void,
        conv_w: *const c_void,
        scratch_gated: *mut c_void,
        scratch_conv_in: *mut c_void,
        out: *mut c_void,
        past_out: *mut c_void,
        tokens: c_int,
        hidden: c_int,
        streams: c_int,
        kernel_size: c_int,
        dilation: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_gdn_decode_step_f32(
        proj: *const c_void,
        past_in: *const c_void,
        conv_w: *const c_void,
        state_in: *const c_void,
        decay_w: *const c_void,
        dt_bias: *const c_void,
        norm_w: *const c_void,
        scratch_mixed: *mut f32,
        scratch_y: *mut f32,
        out: *mut c_void,
        state_out: *mut c_void,
        past_out: *mut c_void,
        key_heads: c_int,
        heads: c_int,
        kd: c_int,
        vd: c_int,
        kernel_size: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_gdn_decode_step_bf16(
        proj: *const c_void,
        past_in: *const c_void,
        conv_w: *const c_void,
        state_in: *const c_void,
        decay_w: *const c_void,
        dt_bias: *const c_void,
        norm_w: *const c_void,
        scratch_mixed: *mut f32,
        scratch_y: *mut f32,
        out: *mut c_void,
        state_out: *mut c_void,
        past_out: *mut c_void,
        key_heads: c_int,
        heads: c_int,
        kd: c_int,
        vd: c_int,
        kernel_size: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_gdn_delta_rule_1tok_f32(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        decay: *const c_void,
        beta: *const c_void,
        state_in: *const c_void,
        state_out: *mut c_void,
        y_out: *mut c_void,
        heads: c_int,
        kd: c_int,
        vd: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_gdn_prefill_prep_f32(
        proj: *const c_void,
        past_in: *const c_void,
        conv_w: *const c_void,
        decay_w: *const c_void,
        dt_bias: *const c_void,
        scratch_mixed: *mut f32,
        q_out: *mut c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        decay_out: *mut c_void,
        beta_out: *mut c_void,
        past_out: *mut c_void,
        tokens: c_int,
        key_heads: c_int,
        heads: c_int,
        kd: c_int,
        vd: c_int,
        kernel_size: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_gdn_prefill_prep_bf16(
        proj: *const c_void,
        past_in: *const c_void,
        conv_w: *const c_void,
        decay_w: *const c_void,
        dt_bias: *const c_void,
        scratch_mixed: *mut f32,
        q_out: *mut c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        decay_out: *mut c_void,
        beta_out: *mut c_void,
        past_out: *mut c_void,
        tokens: c_int,
        key_heads: c_int,
        heads: c_int,
        kd: c_int,
        vd: c_int,
        kernel_size: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_gdn_gated_rmsnorm_f32(
        y_htv: *const c_void,
        proj: *const c_void,
        norm_w: *const c_void,
        out: *mut c_void,
        tokens: c_int,
        heads: c_int,
        vd: c_int,
        proj_cols: c_int,
        z_offset: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_gdn_gated_rmsnorm_bf16(
        y_htv: *const c_void,
        proj: *const c_void,
        norm_w: *const c_void,
        out: *mut c_void,
        tokens: c_int,
        heads: c_int,
        vd: c_int,
        proj_cols: c_int,
        z_offset: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_gdn_chunk_scale_f32(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        decay: *const c_void,
        beta: *const c_void,
        q_pad: *mut c_void,
        k_pad: *mut c_void,
        q_decayed: *mut c_void,
        k_decayed: *mut c_void,
        k_beta: *mut c_void,
        k_beta_surv: *mut c_void,
        v_beta: *mut c_void,
        total_out: *mut c_void,
        block_decay_out: *mut c_void,
        heads: c_int,
        tokens: c_int,
        blocks: c_int,
        chunk_size: c_int,
        kd: c_int,
        vd: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_gdn_chunk_mask_and_inv_f32(
        raw_lower: *const c_void,
        raw_within: *const c_void,
        total: *const c_void,
        inv_out: *mut c_void,
        within_out: *mut c_void,
        heads: c_int,
        blocks: c_int,
        chunk_size: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_gdn_chunk_recurrence_f32(
        new_v: *const c_void,
        reads: *const c_void,
        q_decayed: *const c_void,
        k_decayed: *const c_void,
        within: *const c_void,
        block_decay: *const c_void,
        state_in: *const c_void,
        state_out: *mut c_void,
        y_out: *mut c_void,
        heads: c_int,
        tokens: c_int,
        blocks: c_int,
        chunk_size: c_int,
        kd: c_int,
        vd: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_cuda_memcpy_d2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;

    fn qwen4_attn_prep_and_slab_update_f32(
        proj: *const c_void,
        cos_in: *const c_void,
        sin_in: *const c_void,
        q_scale: *const c_void,
        k_scale: *const c_void,
        sq_scale: *const c_void,
        sk_scale: *const c_void,
        q_out: *mut c_void,
        sq_out: *mut f32,
        k_slab: *mut c_void,
        v_slab: *mut c_void,
        index_slab: *mut f32,
        tail: *mut c_void,
        tokens: c_int,
        past_len: c_int,
        heads: c_int,
        kv_heads: c_int,
        dim: c_int,
        search_heads: c_int,
        search_dim: c_int,
        rotary: c_int,
        group: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_attn_prep_and_slab_update_bf16(
        proj: *const c_void,
        cos_in: *const c_void,
        sin_in: *const c_void,
        q_scale: *const c_void,
        k_scale: *const c_void,
        sq_scale: *const c_void,
        sk_scale: *const c_void,
        q_out: *mut c_void,
        sq_out: *mut f32,
        k_slab: *mut c_void,
        v_slab: *mut c_void,
        index_slab: *mut f32,
        tail: *mut c_void,
        tokens: c_int,
        past_len: c_int,
        heads: c_int,
        kv_heads: c_int,
        dim: c_int,
        search_heads: c_int,
        search_dim: c_int,
        rotary: c_int,
        group: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_attn_sparse_forward_f32(
        q: *const c_void,
        k_slab: *const c_void,
        v_slab: *const c_void,
        sq: *const f32,
        index_slab: *const f32,
        proj: *const c_void,
        scratch_scores: *mut f32,
        scratch_sel: *mut c_int,
        scratch_lse: *mut f32,
        scratch_part_out: *mut f32,
        out: *mut c_void,
        tokens: c_int,
        past_len: c_int,
        heads: c_int,
        kv_heads: c_int,
        dim: c_int,
        search_heads: c_int,
        search_dim: c_int,
        limit: c_int,
        group: c_int,
        proj_cols: c_int,
        q_is_htd: c_int,
        has_precomputed_scores: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_attn_sparse_forward_bf16(
        q: *const c_void,
        k_slab: *const c_void,
        v_slab: *const c_void,
        sq: *const f32,
        index_slab: *const f32,
        proj: *const c_void,
        scratch_scores: *mut f32,
        scratch_sel: *mut c_int,
        scratch_lse: *mut f32,
        scratch_part_out: *mut f32,
        out: *mut c_void,
        tokens: c_int,
        past_len: c_int,
        heads: c_int,
        kv_heads: c_int,
        dim: c_int,
        search_heads: c_int,
        search_dim: c_int,
        limit: c_int,
        group: c_int,
        proj_cols: c_int,
        q_is_htd: c_int,
        has_precomputed_scores: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_attn_indexer_topk_f32(
        scores: *const f32,
        selected_groups: *mut c_int,
        tokens: c_int,
        past_len: c_int,
        complete_stride: c_int,
        group: c_int,
        max_groups: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_cublas_create(out_handle: *mut *mut c_void, workspace: *mut c_void, ws_bytes: usize, stream: *mut c_void) -> c_int;
    fn qwen4_cublas_destroy(handle: *mut c_void) -> c_int;
    fn qwen4_cublas_set_stream(handle: *mut c_void, stream: *mut c_void) -> c_int;
    fn qwen4_cublas_gemm_1tok(
        handle: *mut c_void,
        trans_w: c_int,
        x: *const c_void,
        w: *const c_void,
        y: *mut c_void,
        n: c_int,
        k: c_int,
        is_bf16: c_int,
    ) -> c_int;
    fn qwen4_cuda_malloc_host(ptr: *mut *mut c_void, bytes: usize) -> c_int;
    fn qwen4_cuda_free_host(ptr: *mut c_void) -> c_int;
    fn qwen4_cuda_memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;
    fn qwen4_cuda_memcpy_d2h_sync(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;
    fn qwen4_cuda_stream_create_nonblocking(out_stream: *mut *mut c_void) -> c_int;
    fn qwen4_cuda_stream_sync(stream: *mut c_void) -> c_int;
    fn qwen4_cuda_stream_destroy(stream: *mut c_void) -> c_int;
    fn qwen4_cuda_event_create_notiming(out_event: *mut *mut c_void) -> c_int;
    fn qwen4_cuda_event_sync(event: *mut c_void) -> c_int;
    fn qwen4_graph_begin_capture(stream: *mut c_void) -> c_int;
    fn qwen4_graph_end_capture_and_instantiate(stream: *mut c_void, out_exec: *mut *mut c_void) -> c_int;
    fn qwen4_graph_abort_capture(stream: *mut c_void);
    fn qwen4_graph_launch(exec: *mut c_void, stream: *mut c_void) -> c_int;
    fn qwen4_graph_destroy(exec: *mut c_void) -> c_int;

    fn qwen4_graph_embed_rope_1tok_f32(
        params: *const c_void,
        embed_table: *const c_void,
        x_in: *const c_void,
        inv_axis: *const i32,
        inv_freq: *const f32,
        h_out: *mut c_void,
        cos_out: *mut c_void,
        sin_out: *mut c_void,
        hidden: c_int,
        hc_count: c_int,
        rotary: c_int,
        from_table: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_graph_embed_rope_1tok_bf16(
        params: *const c_void,
        embed_table: *const c_void,
        x_in: *const c_void,
        inv_axis: *const i32,
        inv_freq: *const f32,
        h_out: *mut c_void,
        cos_out: *mut c_void,
        sin_out: *mut c_void,
        hidden: c_int,
        hc_count: c_int,
        rotary: c_int,
        from_table: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_graph_add_inplace_f32(dst: *mut c_void, add: *const c_void, n: c_int, stream: *mut c_void) -> c_int;
    fn qwen4_graph_add_inplace_bf16(dst: *mut c_void, add: *const c_void, n: c_int, stream: *mut c_void) -> c_int;

    fn qwen4_graph_attn_1tok_f32(
        params: *const c_void,
        proj: *const c_void,
        cos_in: *const c_void,
        sin_in: *const c_void,
        q_scale: *const c_void,
        k_scale: *const c_void,
        sq_scale: *const c_void,
        sk_scale: *const c_void,
        scratch_q: *mut c_void,
        scratch_sq: *mut f32,
        scratch_scores: *mut f32,
        scratch_sel: *mut c_int,
        scratch_lse: *mut f32,
        scratch_part_out: *mut f32,
        k_slab: *mut c_void,
        v_slab: *mut c_void,
        index_slab: *mut f32,
        tail: *mut c_void,
        out: *mut c_void,
        heads: c_int,
        kv_heads: c_int,
        dim: c_int,
        search_heads: c_int,
        search_dim: c_int,
        rotary: c_int,
        limit: c_int,
        group: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_graph_attn_1tok_bf16(
        params: *const c_void,
        proj: *const c_void,
        cos_in: *const c_void,
        sin_in: *const c_void,
        q_scale: *const c_void,
        k_scale: *const c_void,
        sq_scale: *const c_void,
        sk_scale: *const c_void,
        scratch_q: *mut c_void,
        scratch_sq: *mut f32,
        scratch_scores: *mut f32,
        scratch_sel: *mut c_int,
        scratch_lse: *mut f32,
        scratch_part_out: *mut f32,
        k_slab: *mut c_void,
        v_slab: *mut c_void,
        index_slab: *mut f32,
        tail: *mut c_void,
        out: *mut c_void,
        heads: c_int,
        kv_heads: c_int,
        dim: c_int,
        search_heads: c_int,
        search_dim: c_int,
        rotary: c_int,
        limit: c_int,
        group: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_cublas_gemm(
        handle: *mut c_void,
        trans_w: c_int,
        x: *const c_void,
        w: *const c_void,
        y: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        is_bf16: c_int,
    ) -> c_int;

    fn qwen4_mtp_draft_prep_1tok_f32(
        params: *const c_void,
        draft_toks: *const u32,
        embed_table: *const c_void,
        h_in: *const c_void,
        emb_scale: *const c_void,
        hid_scale: *const c_void,
        inv_axis: *const c_int,
        inv_freq: *const f32,
        step_params_out: *mut c_void,
        e_norm_out: *mut c_void,
        h_norm_out: *mut c_void,
        cos_out: *mut c_void,
        sin_out: *mut c_void,
        step: c_int,
        hidden: c_int,
        hc_count: c_int,
        rotary: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_mtp_draft_prep_1tok_bf16(
        params: *const c_void,
        draft_toks: *const u32,
        embed_table: *const c_void,
        h_in: *const c_void,
        emb_scale: *const c_void,
        hid_scale: *const c_void,
        inv_axis: *const c_int,
        inv_freq: *const f32,
        step_params_out: *mut c_void,
        e_norm_out: *mut c_void,
        h_norm_out: *mut c_void,
        cos_out: *mut c_void,
        sin_out: *mut c_void,
        step: c_int,
        hidden: c_int,
        hc_count: c_int,
        rotary: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_mtp_catchup_prep_1tok_f32(
        params: *const c_void,
        embed_table: *const c_void,
        commit_pending_h: *const c_void,
        emb_scale: *const c_void,
        hid_scale: *const c_void,
        inv_axis: *const c_int,
        inv_freq: *const f32,
        step_params_out: *mut c_void,
        e_norm_out: *mut c_void,
        h_norm_out: *mut c_void,
        cos_out: *mut c_void,
        sin_out: *mut c_void,
        hidden: c_int,
        hc_count: c_int,
        rotary: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_mtp_catchup_prep_1tok_bf16(
        params: *const c_void,
        embed_table: *const c_void,
        commit_pending_h: *const c_void,
        emb_scale: *const c_void,
        hid_scale: *const c_void,
        inv_axis: *const c_int,
        inv_freq: *const f32,
        step_params_out: *mut c_void,
        e_norm_out: *mut c_void,
        h_norm_out: *mut c_void,
        cos_out: *mut c_void,
        sin_out: *mut c_void,
        hidden: c_int,
        hc_count: c_int,
        rotary: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_mtp_fuse_add_f32(
        e_proj: *const c_void,
        h_proj: *const c_void,
        out: *mut c_void,
        hidden: c_int,
        wide: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_mtp_fuse_add_bf16(
        e_proj: *const c_void,
        h_proj: *const c_void,
        out: *mut c_void,
        hidden: c_int,
        wide: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_embed_rope_v_f32(
        params: *const c_void,
        embed_table: *const c_void,
        inv_axis: *const c_int,
        inv_freq: *const f32,
        h_out: *mut c_void,
        cos_out: *mut c_void,
        sin_out: *mut c_void,
        hidden: c_int,
        hc_count: c_int,
        rotary: c_int,
        v_tokens: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_embed_rope_v_bf16(
        params: *const c_void,
        embed_table: *const c_void,
        inv_axis: *const c_int,
        inv_freq: *const f32,
        h_out: *mut c_void,
        cos_out: *mut c_void,
        sin_out: *mut c_void,
        hidden: c_int,
        hc_count: c_int,
        rotary: c_int,
        v_tokens: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_gdn_v_f32(
        proj: *const c_void,
        past_inout: *mut c_void,
        conv_w: *const c_void,
        decay_w: *const c_void,
        dt_bias: *const c_void,
        norm_w: *const c_void,
        state_inout: *mut f32,
        mixed_f32: *mut f32,
        y_f32: *mut f32,
        gated_out: *mut c_void,
        commit_qkv: *mut c_void,
        commit_steps: *mut f32,
        key_heads: c_int,
        heads: c_int,
        kd: c_int,
        vd: c_int,
        kernel_size: c_int,
        v_tokens: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_gdn_v_bf16(
        proj: *const c_void,
        past_inout: *mut c_void,
        conv_w: *const c_void,
        decay_w: *const c_void,
        dt_bias: *const c_void,
        norm_w: *const c_void,
        state_inout: *mut f32,
        mixed_f32: *mut f32,
        y_f32: *mut f32,
        gated_out: *mut c_void,
        commit_qkv: *mut c_void,
        commit_steps: *mut f32,
        key_heads: c_int,
        heads: c_int,
        kd: c_int,
        vd: c_int,
        kernel_size: c_int,
        v_tokens: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_attn_v_f32(
        params: *const c_void,
        proj: *const c_void,
        cos_in: *const c_void,
        sin_in: *const c_void,
        q_scale: *const c_void,
        k_scale: *const c_void,
        sq_scale: *const c_void,
        sk_scale: *const c_void,
        scratch_q: *mut c_void,
        scratch_sq: *mut f32,
        scratch_scores: *mut f32,
        scratch_sel: *mut c_int,
        scratch_lse: *mut f32,
        scratch_part_out: *mut f32,
        k_slab: *mut c_void,
        v_slab: *mut c_void,
        index_slab: *mut f32,
        tail: *mut c_void,
        commit_sk_cs: *mut c_void,
        out: *mut c_void,
        heads: c_int,
        kv_heads: c_int,
        dim: c_int,
        search_heads: c_int,
        search_dim: c_int,
        rotary: c_int,
        limit: c_int,
        group: c_int,
        score_stride: c_int,
        v_tokens: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_attn_v_bf16(
        params: *const c_void,
        proj: *const c_void,
        cos_in: *const c_void,
        sin_in: *const c_void,
        q_scale: *const c_void,
        k_scale: *const c_void,
        sq_scale: *const c_void,
        sk_scale: *const c_void,
        scratch_q: *mut c_void,
        scratch_sq: *mut f32,
        scratch_scores: *mut f32,
        scratch_sel: *mut c_int,
        scratch_lse: *mut f32,
        scratch_part_out: *mut f32,
        k_slab: *mut c_void,
        v_slab: *mut c_void,
        index_slab: *mut f32,
        tail: *mut c_void,
        commit_sk_cs: *mut c_void,
        out: *mut c_void,
        heads: c_int,
        kv_heads: c_int,
        dim: c_int,
        search_heads: c_int,
        search_dim: c_int,
        rotary: c_int,
        limit: c_int,
        group: c_int,
        score_stride: c_int,
        v_tokens: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_silu_mul_v_f32(
        gate_up: *const c_void,
        out: *mut c_void,
        inner: c_int,
        v_tokens: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_silu_mul_v_bf16(
        gate_up: *const c_void,
        out: *mut c_void,
        inner: c_int,
        v_tokens: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_moe_v_f32(
        x: *const c_void,
        router_sg: *const c_void,
        gate_up: *const c_void,
        down: *const c_void,
        shared_out: *const c_void,
        top_idx: *mut u32,
        top_w: *mut f32,
        shared_w: *mut f32,
        unique_e: *mut u32,
        unique_mask: *mut u32,
        unique_slot: *mut u8,
        num_unique: *mut c_int,
        inter: *mut c_void,
        part_out: *mut c_void,
        out: *mut c_void,
        hidden: c_int,
        inner: c_int,
        num_experts: c_int,
        top_k: c_int,
        v_tokens: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_moe_v_bf16(
        x: *const c_void,
        router_sg: *const c_void,
        gate_up: *const c_void,
        down: *const c_void,
        shared_out: *const c_void,
        top_idx: *mut u32,
        top_w: *mut f32,
        shared_w: *mut f32,
        unique_e: *mut u32,
        unique_mask: *mut u32,
        unique_slot: *mut u8,
        num_unique: *mut c_int,
        inter: *mut c_void,
        part_out: *mut c_void,
        out: *mut c_void,
        hidden: c_int,
        inner: c_int,
        num_experts: c_int,
        top_k: c_int,
        v_tokens: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_argmax_v_f32(
        logits: *const c_void,
        out_ids: *mut u32,
        vocab: c_int,
        v_tokens: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_verify_argmax_v_bf16(
        logits: *const c_void,
        out_ids: *mut u32,
        vocab: c_int,
        v_tokens: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_commit_range_f32(
        dst_active_buf: *mut u8,
        rec_mem_offsets: *const u64,
        rec_conv_offsets: *const u64,
        attn_tail_offsets: *const u64,
        ngram_conv_offset: u64,
        last_hidden_offset: u64,
        pending_h_offset: u64,
        commit_gdn_steps: *const f32,
        commit_gdn_qkv: *const c_void,
        commit_ngram_cin: *const c_void,
        commit_attn_sk_cs: *const c_void,
        commit_last_hidden: *const c_void,
        commit_pending_h: *const c_void,
        num_rec: c_int,
        num_attn: c_int,
        has_ngram: c_int,
        heads: c_int,
        kd: c_int,
        vd: c_int,
        rec_conv_keep: c_int,
        rec_qkv_dim: c_int,
        ngram_keep: c_int,
        wide: c_int,
        hidden: c_int,
        attn_group: c_int,
        attn_tail_stride: c_int,
        v_stride_tokens: c_int,
        base_past_len: c_int,
        start_step: c_int,
        end_step: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_commit_range_bf16(
        dst_active_buf: *mut u8,
        rec_mem_offsets: *const u64,
        rec_conv_offsets: *const u64,
        attn_tail_offsets: *const u64,
        ngram_conv_offset: u64,
        last_hidden_offset: u64,
        pending_h_offset: u64,
        commit_gdn_steps: *const f32,
        commit_gdn_qkv: *const c_void,
        commit_ngram_cin: *const c_void,
        commit_attn_sk_cs: *const c_void,
        commit_last_hidden: *const c_void,
        commit_pending_h: *const c_void,
        num_rec: c_int,
        num_attn: c_int,
        has_ngram: c_int,
        heads: c_int,
        kd: c_int,
        vd: c_int,
        rec_conv_keep: c_int,
        rec_qkv_dim: c_int,
        ngram_keep: c_int,
        wide: c_int,
        hidden: c_int,
        attn_group: c_int,
        attn_tail_stride: c_int,
        v_stride_tokens: c_int,
        base_past_len: c_int,
        start_step: c_int,
        end_step: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn qwen4_cuda_event_create(out_event: *mut *mut c_void) -> c_int;
    fn qwen4_cuda_event_destroy(event: *mut c_void) -> c_int;
    fn qwen4_cuda_event_record(event: *mut c_void, stream: *mut c_void) -> c_int;
    fn qwen4_cuda_event_sync_elapsed_ms(start: *mut c_void, stop: *mut c_void, out_ms: *mut f32) -> c_int;
    fn qwen4_cuda_l2_flush(scratch: *mut c_void, bytes: usize, stamp: u32, stream: *mut c_void) -> c_int;
    fn qwen4_cuda_device_info(
        device_id: c_int,
        name_buf: *mut c_char,
        name_cap: c_int,
        sm_count: *mut c_int,
        cc_major: *mut c_int,
        cc_minor: *mut c_int,
        peak_bw_gb_s: *mut f64,
    ) -> c_int;
}

/// Checks a CUDA runtime error code returned from C/C++ FFI.
pub fn check_cuda(code: c_int, ctx: &str) -> Result<()> {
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
pub fn set_device(dev: &CudaDevice) -> Result<c_int> {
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
    let ptr = (base as usize + byte_offset) as *const c_void;
    Ok((ptr, guard))
}

/// Grouped RMSNorm matching `nn::RmsNorm::forward` (accumulates mean-square in FP32, applies FP32 `scale`).
pub fn rmsnorm(x: &Tensor, scale: &Tensor, groups: usize, eps: f64) -> Result<Tensor> {
    ensure!(groups > 0, "groups must be > 0");
    let x = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
    let scale = if scale.is_contiguous() { scale.clone() } else { scale.contiguous()? };
    let dtype = x.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "rmsnorm CUDA kernel only supports F32/BF16, got {dtype:?}");
    ensure!(scale.dtype() == DType::F32, "rmsnorm scale must be F32, got {:?}", scale.dtype());

    let dims = x.dims();
    ensure!(!dims.is_empty(), "rmsnorm input must be at least 1D");
    let wide = *dims.last().unwrap();
    ensure!(wide > 0, "rmsnorm last dim must be > 0");
    ensure!(wide.is_multiple_of(groups), "last dim {wide} is not divisible by {groups} groups");
    let size = wide / groups;
    let rows = x.elem_count() / wide;
    ensure!(scale.elem_count() == wide, "rmsnorm scale len {} != last dim {wide}", scale.elem_count());
    ensure!(
        i32::try_from(groups).is_ok()
            && i32::try_from(rows.saturating_mul(groups)).is_ok()
            && i32::try_from(size).is_ok(),
        "rmsnorm dimensions overflow i32: rows={rows}, groups={groups}, size={size}"
    );

    let (x_store, x_layout) = x.storage_and_layout();
    let (s_store, s_layout) = scale.storage_and_layout();
    let Storage::Cuda(x_cuda) = &*x_store else {
        bail!("rmsnorm CUDA kernel called with non-CUDA input");
    };
    let Storage::Cuda(s_cuda) = &*s_store else {
        bail!("rmsnorm CUDA kernel called with non-CUDA scale");
    };
    let dev = x_cuda.device.clone();
    ensure!(dev.same_device(&s_cuda.device), "rmsnorm input and scale are on different CUDA devices");
    if x.elem_count() == 0 {
        return Ok(x.clone());
    }
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let out_elems = x.elem_count();
    let mut out_slice = match dtype {
        DType::F32 => CudaStorageSlice::F32(unsafe { dev.alloc(out_elems)? }),
        DType::BF16 => CudaStorageSlice::BF16(unsafe { dev.alloc(out_elems)? }),
        _ => unreachable!(),
    };

    {
        let (x_ptr, _xg) = storage_const_ptr(x_cuda, x_layout, &stream, dtype)?;
        let (s_ptr, _sg) = storage_const_ptr(s_cuda, s_layout, &stream, DType::F32)?;
        let (out_ptr, _og) = match &mut out_slice {
            CudaStorageSlice::F32(s) => {
                let (p, g) = s.device_ptr_mut(&stream);
                (p as *mut c_void, g)
            }
            CudaStorageSlice::BF16(s) => {
                let (p, g) = s.device_ptr_mut(&stream);
                (p as *mut c_void, g)
            }
            _ => unreachable!(),
        };
        let raw_stream = stream_ptr(&stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_rmsnorm_f32(
                    x_ptr, s_ptr, out_ptr, rows as c_int, groups as c_int, size as c_int, eps as f32, raw_stream,
                ),
                DType::BF16 => qwen4_rmsnorm_bf16(
                    x_ptr, s_ptr, out_ptr, rows as c_int, groups as c_int, size as c_int, eps as f32, raw_stream,
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_rmsnorm")?;
    }

    let storage = Storage::Cuda(CudaStorage { slice: out_slice, device: dev });
    Ok(Tensor::from_storage(storage, x.shape().clone(), BackpropOp::none(), false))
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

/// Fused LayerNorm matching `vision::LayerNorm::forward` (two-pass FP32 mean/variance, FP32 scale & shift).
pub fn layernorm(x: &Tensor, scale: &Tensor, shift: &Tensor, eps: f64) -> Result<Tensor> {
    let x = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
    let scale = if scale.is_contiguous() { scale.clone() } else { scale.contiguous()? };
    let shift = if shift.is_contiguous() { shift.clone() } else { shift.contiguous()? };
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

    let (x_store, x_layout) = x.storage_and_layout();
    let (sc_store, sc_layout) = scale.storage_and_layout();
    let (sh_store, sh_layout) = shift.storage_and_layout();
    let (Storage::Cuda(x_cuda), Storage::Cuda(sc_cuda), Storage::Cuda(sh_cuda)) = (&*x_store, &*sc_store, &*sh_store) else {
        bail!("layernorm CUDA kernel requires CUDA tensors");
    };
    let dev = x_cuda.device.clone();
    ensure!(dev.same_device(&sc_cuda.device) && dev.same_device(&sh_cuda.device), "layernorm tensors on different devices");
    if x.elem_count() == 0 {
        return Ok(x.clone());
    }
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, x.elem_count())?;
    {
        let (x_ptr, _xg) = storage_const_ptr(x_cuda, x_layout, &stream, dtype)?;
        let (sc_ptr, _scg) = storage_const_ptr(sc_cuda, sc_layout, &stream, DType::F32)?;
        let (sh_ptr, _shg) = storage_const_ptr(sh_cuda, sh_layout, &stream, DType::F32)?;
        let (out_ptr, _og) = slice_mut_ptr(&mut out_slice, &stream);
        let raw_stream = stream_ptr(&stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_layernorm_f32(x_ptr, sc_ptr, sh_ptr, out_ptr, rows as c_int, cols as c_int, eps as f32, raw_stream),
                DType::BF16 => qwen4_layernorm_bf16(x_ptr, sc_ptr, sh_ptr, out_ptr, rows as c_int, cols as c_int, eps as f32, raw_stream),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_layernorm")?;
    }
    let storage = Storage::Cuda(CudaStorage { slice: out_slice, device: dev });
    Ok(Tensor::from_storage(storage, x.shape().clone(), BackpropOp::none(), false))
}

/// Fused ViT QKV split + FP32 2D RoPE + `[N, 3, H, D] -> 3 × [H, N, D]` transpose in one kernel.
pub fn vit_qkv_rope_split(qkv: &Tensor, cos: &Tensor, sin: &Tensor, heads: usize, dim: usize) -> Result<(Tensor, Tensor, Tensor)> {
    let qkv = if qkv.is_contiguous() { qkv.clone() } else { qkv.contiguous()? };
    let cos = if cos.is_contiguous() { cos.clone() } else { cos.contiguous()? };
    let sin = if sin.is_contiguous() { sin.clone() } else { sin.contiguous()? };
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

    let (qkv_s, qkv_l) = qkv.storage_and_layout();
    let (cos_s, cos_l) = cos.storage_and_layout();
    let (sin_s, sin_l) = sin.storage_and_layout();
    let (Storage::Cuda(qkv_c), Storage::Cuda(cos_c), Storage::Cuda(sin_c)) = (&*qkv_s, &*cos_s, &*sin_s) else {
        bail!("vit_qkv_rope_split requires CUDA tensors");
    };
    let dev = qkv_c.device.clone();
    ensure!(dev.same_device(&cos_c.device) && dev.same_device(&sin_c.device), "vit_qkv tensors on different devices");
    if n == 0 {
        let empty = qkv.reshape((heads, 0, dim))?;
        return Ok((empty.clone(), empty.clone(), empty));
    }
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let elems = heads * n * dim;
    let mut q_slice = alloc_slice(&dev, dtype, elems)?;
    let mut k_slice = alloc_slice(&dev, dtype, elems)?;
    let mut v_slice = alloc_slice(&dev, dtype, elems)?;
    {
        let (qkv_p, _g0) = storage_const_ptr(qkv_c, qkv_l, &stream, dtype)?;
        let (cos_p, _g1) = storage_const_ptr(cos_c, cos_l, &stream, DType::F32)?;
        let (sin_p, _g2) = storage_const_ptr(sin_c, sin_l, &stream, DType::F32)?;
        let (qp, _gq) = slice_mut_ptr(&mut q_slice, &stream);
        let (kp, _gk) = slice_mut_ptr(&mut k_slice, &stream);
        let (vp, _gv) = slice_mut_ptr(&mut v_slice, &stream);
        let raw_stream = stream_ptr(&stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_vit_qkv_rope_split_f32(qkv_p, cos_p, sin_p, qp, kp, vp, n as c_int, heads as c_int, dim as c_int, raw_stream),
                DType::BF16 => qwen4_vit_qkv_rope_split_bf16(qkv_p, cos_p, sin_p, qp, kp, vp, n as c_int, heads as c_int, dim as c_int, raw_stream),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_vit_qkv_rope_split")?;
    }
    let shape = candle_core::Shape::from_dims(&[heads, n, dim]);
    let mk = |slice| Tensor::from_storage(Storage::Cuda(CudaStorage { slice, device: dev.clone() }), shape.clone(), BackpropOp::none(), false);
    Ok((mk(q_slice), mk(k_slice), mk(v_slice)))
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
        if dims.is_empty() {
            candle_core::bail!("softmax_scale_inplace requires at least 1D tensor");
        }
        let cols = *dims.last().unwrap();
        if cols == 0 {
            candle_core::bail!("softmax_scale_inplace last dim must be > 0");
        }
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
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_softmax_scale_inplace_f32(ptr, rows as c_int, cols as c_int, self.scale, stream_ptr(&stream)),
                DType::BF16 => qwen4_softmax_scale_inplace_bf16(ptr, rows as c_int, cols as c_int, self.scale, stream_ptr(&stream)),
                _ => unreachable!(),
            }
        };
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
    let x = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
    let dtype = x.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "vit_heads_to_tokens supports F32/BF16, got {dtype:?}");
    let (heads, n, dim) = x.dims3()?;
    ensure!(i32::try_from(heads.saturating_mul(n)).is_ok() && i32::try_from(dim).is_ok(), "vit_heads_to_tokens dims overflow i32");

    let (x_s, x_l) = x.storage_and_layout();
    let Storage::Cuda(x_c) = &*x_s else {
        bail!("vit_heads_to_tokens requires CUDA tensor");
    };
    let dev = x_c.device.clone();
    if x.elem_count() == 0 {
        return Ok(x.reshape((n, heads * dim))?);
    }
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, x.elem_count())?;
    {
        let (src_p, _gs) = storage_const_ptr(x_c, x_l, &stream, dtype)?;
        let (dst_p, _gd) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_vit_heads_to_tokens_f32(src_p, dst_p, heads as c_int, n as c_int, dim as c_int, stream_ptr(&stream)),
                DType::BF16 => qwen4_vit_heads_to_tokens_bf16(src_p, dst_p, heads as c_int, n as c_int, dim as c_int, stream_ptr(&stream)),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_vit_heads_to_tokens")?;
    }
    let storage = Storage::Cuda(CudaStorage { slice: out_slice, device: dev });
    Ok(Tensor::from_storage(storage, (n, heads * dim), BackpropOp::none(), false))
}

// ---------------------------------------------------------------- MoE scratch & kernels (Stage P2.2)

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
            top_idx: dev.alloc_zeros::<u32>(32)?,
            top_w: dev.alloc_zeros::<f32>(32)?,
            shared_w: dev.alloc_zeros::<f32>(1)?,
            counts: dev.alloc_zeros::<i32>(256)?,
            cursors: dev.alloc_zeros::<i32>(256)?,
            tile_expert: dev.alloc_zeros::<i32>(256)?,
            tile_start: dev.alloc_zeros::<i32>(256)?,
            tile_count: dev.alloc_zeros::<i32>(256)?,
            d_num_tiles: dev.alloc_zeros::<i32>(1)?,
            sorted_tokens: dev.alloc_zeros::<i32>(32)?,
            token_slot: dev.alloc_zeros::<i32>(32)?,
            inter_bytes: dev.alloc_zeros::<u8>(64 * 1024)?,
            down_out_bytes: dev.alloc_zeros::<u8>(64 * 1024)?,
        })
    }

    fn ensure_decode(&mut self, dev: &CudaDevice, top_k: usize, inter_bytes: usize) -> Result<()> {
        if self.top_idx.len() < top_k {
            self.top_idx = dev.alloc_zeros::<u32>(top_k)?;
        }
        if self.top_w.len() < top_k {
            self.top_w = dev.alloc_zeros::<f32>(top_k)?;
        }
        if self.inter_bytes.len() < inter_bytes {
            self.inter_bytes = dev.alloc_zeros::<u8>(inter_bytes)?;
        }
        Ok(())
    }

    fn ensure_prefill(
        &mut self,
        dev: &CudaDevice,
        total_assigns: usize,
        num_experts: usize,
        max_tiles: usize,
        inter_bytes: usize,
        down_out_bytes: usize,
    ) -> Result<()> {
        if self.top_idx.len() < total_assigns {
            self.top_idx = dev.alloc_zeros::<u32>(total_assigns)?;
        }
        if self.top_w.len() < total_assigns {
            self.top_w = dev.alloc_zeros::<f32>(total_assigns)?;
        }
        if self.sorted_tokens.len() < total_assigns {
            self.sorted_tokens = dev.alloc_zeros::<i32>(total_assigns)?;
        }
        if self.token_slot.len() < total_assigns {
            self.token_slot = dev.alloc_zeros::<i32>(total_assigns)?;
        }
        if self.counts.len() < num_experts {
            self.counts = dev.alloc_zeros::<i32>(num_experts)?;
        }
        if self.cursors.len() < num_experts {
            self.cursors = dev.alloc_zeros::<i32>(num_experts)?;
        }
        if self.tile_expert.len() < max_tiles {
            self.tile_expert = dev.alloc_zeros::<i32>(max_tiles)?;
        }
        if self.tile_start.len() < max_tiles {
            self.tile_start = dev.alloc_zeros::<i32>(max_tiles)?;
        }
        if self.tile_count.len() < max_tiles {
            self.tile_count = dev.alloc_zeros::<i32>(max_tiles)?;
        }
        if self.inter_bytes.len() < inter_bytes {
            self.inter_bytes = dev.alloc_zeros::<u8>(inter_bytes)?;
        }
        if self.down_out_bytes.len() < down_out_bytes {
            self.down_out_bytes = dev.alloc_zeros::<u8>(down_out_bytes)?;
        }
        Ok(())
    }
}

// Keyed by `(DeviceId, ThreadId)` so threads sharing a `CudaDevice` (which uses `CU_STREAM_PER_THREAD`) never alias scratch.
static MOE_SCRATCH: OnceLock<Mutex<HashMap<(DeviceId, ThreadId), MoeScratch>>> = OnceLock::new();

/// Fused CUDA MoE (`Ops::experts` implementation) supporting both `T = 1` decode and `T > 1` deterministic prefill.
/// `gate_up` is `[E, 2 * inner, hidden]` and `down` is `[E, hidden, inner]`.
pub fn moe_experts(x: &Tensor, probs: &Tensor, gate_up: &Tensor, down: &Tensor, top_k: usize) -> Result<Tensor> {
    let x = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
    let probs = if probs.is_contiguous() { probs.clone() } else { probs.contiguous()? };
    let gate_up = if gate_up.is_contiguous() { gate_up.clone() } else { gate_up.contiguous()? };
    let down = if down.is_contiguous() { down.clone() } else { down.contiguous()? };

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
    ensure!(top_k > 0 && top_k <= 32 && top_k <= num_experts, "invalid top_k={top_k} for num_experts={num_experts}");
    ensure!(hidden > 0 && inner > 0, "moe hidden={hidden} and inner={inner} must be > 0");
    ensure!(
        i32::try_from(tokens.saturating_mul(top_k)).is_ok()
            && i32::try_from(hidden).is_ok()
            && i32::try_from(inner).is_ok()
            && i32::try_from(num_experts).is_ok(),
        "moe_experts dims overflow i32"
    );

    if tokens == 0 {
        return Ok(x.clone());
    }

    let (xs, xl) = x.storage_and_layout();
    let (ps, pl) = probs.storage_and_layout();
    let (gus, gul) = gate_up.storage_and_layout();
    let (dns, dnl) = down.storage_and_layout();
    let (Storage::Cuda(xc), Storage::Cuda(pc), Storage::Cuda(guc), Storage::Cuda(dnc)) = (&*xs, &*ps, &*gus, &*dns) else {
        bail!("moe_experts requires CUDA tensors");
    };
    let dev = xc.device.clone();
    ensure!(
        dev.same_device(&pc.device) && dev.same_device(&guc.device) && dev.same_device(&dnc.device),
        "moe_experts tensors on different devices"
    );
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, tokens * hidden)?;
    let pool = MOE_SCRATCH.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard_map = pool.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = match guard_map.entry((dev.id(), std::thread::current().id())) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(e) => e.insert(MoeScratch::new(&dev)?),
    };

    if tokens == 1 {
        let smem_gu = hidden * dtype.size_in_bytes();
        let smem_dn = top_k * inner * dtype.size_in_bytes();
        ensure!(smem_gu <= 48 * 1024 && smem_dn <= 48 * 1024, "moe_decode SMEM exceeds 48 KB: gu={smem_gu} dn={smem_dn}");
        scratch.ensure_decode(&dev, top_k, smem_dn.max(16))?;

        let (xp, _gx) = storage_const_ptr(xc, xl, &stream, dtype)?;
        let (pp, _gp) = storage_const_ptr(pc, pl, &stream, DType::F32)?;
        let (gup, _ggu) = storage_const_ptr(guc, gul, &stream, dtype)?;
        let (dnp, _gdn) = storage_const_ptr(dnc, dnl, &stream, dtype)?;
        let (outp, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let (idx_p, _gi) = scratch.top_idx.device_ptr_mut(&stream);
        let (w_p, _gw) = scratch.top_w.device_ptr_mut(&stream);
        let (inter_p, _gin) = scratch.inter_bytes.device_ptr_mut(&stream);
        let raw_stream = stream_ptr(&stream);

        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_moe_decode_probs_f32(
                    xp, pp, gup, dnp, outp, idx_p as *mut u32, w_p as *mut f32, inter_p as *mut c_void,
                    hidden as c_int, inner as c_int, num_experts as c_int, top_k as c_int, raw_stream,
                ),
                DType::BF16 => qwen4_moe_decode_probs_bf16(
                    xp, pp, gup, dnp, outp, idx_p as *mut u32, w_p as *mut f32, inter_p as *mut c_void,
                    hidden as c_int, inner as c_int, num_experts as c_int, top_k as c_int, raw_stream,
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_moe_decode_probs")?;
    } else {
        let total_assigns = tokens * top_k;
        let max_tiles = total_assigns / 16 + num_experts;
        ensure!(i32::try_from(max_tiles).is_ok(), "moe_prefill max_tiles overflow");
        let inter_bytes = total_assigns * inner * dtype.size_in_bytes();
        let down_out_bytes = total_assigns * hidden * dtype.size_in_bytes();
        scratch.ensure_prefill(&dev, total_assigns, num_experts, max_tiles, inter_bytes.max(16), down_out_bytes.max(16))?;

        let (xp, _gx) = storage_const_ptr(xc, xl, &stream, dtype)?;
        let (pp, _gp) = storage_const_ptr(pc, pl, &stream, DType::F32)?;
        let (gup, _ggu) = storage_const_ptr(guc, gul, &stream, dtype)?;
        let (dnp, _gdn) = storage_const_ptr(dnc, dnl, &stream, dtype)?;
        let (outp, _go) = slice_mut_ptr(&mut out_slice, &stream);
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
        let raw_stream = stream_ptr(&stream);

        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_moe_prefill_f32(
                    xp, pp, gup, dnp, outp,
                    idx_p as *mut u32, w_p as *mut f32, cnt_p as *mut c_int, cur_p as *mut c_int,
                    te_p as *mut c_int, ts_p as *mut c_int, tc_p as *mut c_int, nt_p as *mut c_int,
                    st_p as *mut c_int, sl_p as *mut c_int, inter_p as *mut c_void, dout_p as *mut c_void,
                    tokens as c_int, hidden as c_int, inner as c_int, num_experts as c_int, top_k as c_int, max_tiles as c_int, raw_stream,
                ),
                DType::BF16 => qwen4_moe_prefill_bf16(
                    xp, pp, gup, dnp, outp,
                    idx_p as *mut u32, w_p as *mut f32, cnt_p as *mut c_int, cur_p as *mut c_int,
                    te_p as *mut c_int, ts_p as *mut c_int, tc_p as *mut c_int, nt_p as *mut c_int,
                    st_p as *mut c_int, sl_p as *mut c_int, inter_p as *mut c_void, dout_p as *mut c_void,
                    tokens as c_int, hidden as c_int, inner as c_int, num_experts as c_int, top_k as c_int, max_tiles as c_int, raw_stream,
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_moe_prefill")?;
    }

    drop(guard_map);
    let storage = Storage::Cuda(CudaStorage { slice: out_slice, device: dev });
    Ok(Tensor::from_storage(storage, (tokens, hidden), BackpropOp::none(), false))
}

/// Fully fused `T = 1` MoE decode combining router softmax + top-k + 8 routed experts + shared expert in 3 kernels.
/// `router_sg_logits` is `[1, E + 1]` (last column is the raw `shared_gate` logit).
#[allow(clippy::too_many_arguments)]
pub fn moe_decode_fused(
    x: &Tensor,
    router_sg_logits: &Tensor,
    gate_up: &Tensor,
    down: &Tensor,
    shared_gate_up: &Tensor,
    shared_down: &Tensor,
    top_k: usize,
) -> Result<Tensor> {
    let x = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
    let logits = if router_sg_logits.is_contiguous() { router_sg_logits.clone() } else { router_sg_logits.contiguous()? };
    let gate_up = if gate_up.is_contiguous() { gate_up.clone() } else { gate_up.contiguous()? };
    let down = if down.is_contiguous() { down.clone() } else { down.contiguous()? };
    let sgu = if shared_gate_up.is_contiguous() { shared_gate_up.clone() } else { shared_gate_up.contiguous()? };
    let sdn = if shared_down.is_contiguous() { shared_down.clone() } else { shared_down.contiguous()? };

    let dtype = x.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "moe_decode_fused supports F32/BF16, got {dtype:?}");
    ensure!(
        logits.dtype() == dtype && gate_up.dtype() == dtype && down.dtype() == dtype && sgu.dtype() == dtype && sdn.dtype() == dtype,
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
        ltok == 1
            && lcols == num_experts + 1
            && e_dn == num_experts
            && two_inner == 2 * inner
            && gu_h == hidden
            && dn_h == hidden
            && s_two_inner == 2 * inner
            && s_gu_h == hidden
            && s_dn_h == hidden
            && s_inner == inner,
        "moe_decode_fused shape mismatch"
    );
    ensure!(top_k > 0 && top_k <= 32 && top_k <= num_experts, "invalid top_k={top_k}");
    ensure!(hidden > 0 && inner > 0, "moe_decode_fused hidden={hidden} and inner={inner} must be > 0");
    ensure!(
        i32::try_from(hidden).is_ok() && i32::try_from(inner).is_ok() && i32::try_from(num_experts).is_ok(),
        "moe_decode_fused dims overflow i32"
    );
    let smem_gu = hidden * dtype.size_in_bytes();
    let smem_dn = (top_k + 1) * inner * dtype.size_in_bytes();
    ensure!(smem_gu <= 48 * 1024 && smem_dn <= 48 * 1024, "moe_decode_fused SMEM exceeds 48 KB");

    let (xs, xl) = x.storage_and_layout();
    let (ls, ll) = logits.storage_and_layout();
    let (gus, gul) = gate_up.storage_and_layout();
    let (dns, dnl) = down.storage_and_layout();
    let (sgus, sgul) = sgu.storage_and_layout();
    let (sdns, sdnl) = sdn.storage_and_layout();
    let (
        Storage::Cuda(xc),
        Storage::Cuda(lc),
        Storage::Cuda(guc),
        Storage::Cuda(dnc),
        Storage::Cuda(sguc),
        Storage::Cuda(sdnc),
    ) = (&*xs, &*ls, &*gus, &*dns, &*sgus, &*sdns)
    else {
        bail!("moe_decode_fused requires CUDA tensors");
    };
    let dev = xc.device.clone();
    ensure!(
        dev.same_device(&lc.device)
            && dev.same_device(&guc.device)
            && dev.same_device(&dnc.device)
            && dev.same_device(&sguc.device)
            && dev.same_device(&sdnc.device),
        "moe_decode_fused tensors on different devices"
    );
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, hidden)?;
    let pool = MOE_SCRATCH.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard_map = pool.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = match guard_map.entry((dev.id(), std::thread::current().id())) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(e) => e.insert(MoeScratch::new(&dev)?),
    };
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
        let raw_stream = stream_ptr(&stream);

        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_moe_decode_fused_f32(
                    xp, lp, gup, dnp, sgup, sdnp, outp,
                    idx_p as *mut u32, w_p as *mut f32, sw_p as *mut f32, inter_p as *mut c_void,
                    hidden as c_int, inner as c_int, num_experts as c_int, top_k as c_int, raw_stream,
                ),
                DType::BF16 => qwen4_moe_decode_fused_bf16(
                    xp, lp, gup, dnp, sgup, sdnp, outp,
                    idx_p as *mut u32, w_p as *mut f32, sw_p as *mut f32, inter_p as *mut c_void,
                    hidden as c_int, inner as c_int, num_experts as c_int, top_k as c_int, raw_stream,
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_moe_decode_fused")?;
    }

    drop(guard_map);
    let storage = Storage::Cuda(CudaStorage { slice: out_slice, device: dev });
    Ok(Tensor::from_storage(storage, (1, hidden), BackpropOp::none(), false))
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
            normed_bytes: dev.alloc_zeros::<u8>(64 * 1024)?,
            low_bytes: dev.alloc_zeros::<u8>(4 * 1024)?,
            ngram_gated_bytes: dev.alloc_zeros::<u8>(64 * 1024)?,
            ngram_cin_bytes: dev.alloc_zeros::<u8>(64 * 1024)?,
            ngram_past_tmp_bytes: dev.alloc_zeros::<u8>(256 * 1024)?,
            argmax_vals: dev.alloc_zeros::<f32>(256)?,
            argmax_idxs: dev.alloc_zeros::<u32>(256)?,
            argmax_out: dev.alloc_zeros::<u32>(1)?,
        })
    }

    fn ensure_mix(&mut self, dev: &CudaDevice, normed_bytes: usize, low_bytes: usize) -> Result<()> {
        if self.normed_bytes.len() < normed_bytes {
            self.normed_bytes = dev.alloc_zeros::<u8>(normed_bytes)?;
        }
        if self.low_bytes.len() < low_bytes {
            self.low_bytes = dev.alloc_zeros::<u8>(low_bytes)?;
        }
        Ok(())
    }

    fn ensure_ngram(&mut self, dev: &CudaDevice, buf_bytes: usize) -> Result<()> {
        if self.ngram_gated_bytes.len() < buf_bytes {
            self.ngram_gated_bytes = dev.alloc_zeros::<u8>(buf_bytes)?;
        }
        if self.ngram_cin_bytes.len() < buf_bytes {
            self.ngram_cin_bytes = dev.alloc_zeros::<u8>(buf_bytes)?;
        }
        Ok(())
    }

    fn ensure_ngram_past(&mut self, dev: &CudaDevice, past_bytes: usize) -> Result<()> {
        if self.ngram_past_tmp_bytes.len() < past_bytes {
            self.ngram_past_tmp_bytes = dev.alloc_zeros::<u8>(past_bytes)?;
        }
        Ok(())
    }
}

type MixScratchPool = Mutex<HashMap<(DeviceId, ThreadId), Arc<Mutex<MixScratch>>>>;

static MIX_SCRATCH: OnceLock<MixScratchPool> = OnceLock::new();

fn get_mix_scratch(dev: &CudaDevice) -> Result<Arc<Mutex<MixScratch>>> {
    let pool = MIX_SCRATCH.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard_map = pool.lock().unwrap_or_else(|e| e.into_inner());
    let entry = match guard_map.entry((dev.id(), std::thread::current().id())) {
        std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
        std::collections::hash_map::Entry::Vacant(e) => e.insert(Arc::new(Mutex::new(MixScratch::new(dev)?))).clone(),
    };
    Ok(entry)
}

/// Fused 3-kernel `T = 1` StreamMix decode (`hc_norm` + `down_and_back` GEMV + `up_mean` GEMV).
#[allow(clippy::too_many_arguments)]
pub fn stream_mix_decode(
    x: &Tensor,
    norm_scale: &Tensor,
    down_and_back: &Tensor,
    up: &Tensor,
    streams: usize,
    lowrank: usize,
    has_back: bool,
    eps: f64,
) -> Result<(Tensor, Option<Tensor>)> {
    let x = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
    let norm_scale = if norm_scale.is_contiguous() { norm_scale.clone() } else { norm_scale.contiguous()? };
    let db = if down_and_back.is_contiguous() { down_and_back.clone() } else { down_and_back.contiguous()? };
    let up = if up.is_contiguous() { up.clone() } else { up.contiguous()? };

    let dtype = x.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "stream_mix_decode supports F32/BF16, got {dtype:?}");
    ensure!(norm_scale.dtype() == DType::F32 && db.dtype() == dtype && up.dtype() == dtype, "stream_mix_decode dtype mismatch");

    let (tokens, wide) = x.dims2()?;
    ensure!(tokens == 1 && streams > 0 && lowrank > 0 && wide > 0 && wide.is_multiple_of(streams), "invalid stream_mix_decode dims");
    let hidden = wide / streams;
    let expected_db_rows = lowrank + if has_back { streams } else { 0 };
    ensure!(
        norm_scale.elem_count() == wide && db.dims() == [expected_db_rows, wide] && up.dims() == [wide, lowrank],
        "stream_mix_decode weight shape mismatch"
    );
    ensure!(
        i32::try_from(wide).is_ok() && i32::try_from(expected_db_rows).is_ok() && lowrank * dtype.size_in_bytes() <= 48 * 1024,
        "stream_mix_decode dims exceed limits"
    );

    let (xs, xl) = x.storage_and_layout();
    let (ns, nl) = norm_scale.storage_and_layout();
    let (dbs, dbl) = db.storage_and_layout();
    let (ups, upl) = up.storage_and_layout();
    let (Storage::Cuda(xc), Storage::Cuda(nc), Storage::Cuda(dbc), Storage::Cuda(upc)) = (&*xs, &*ns, &*dbs, &*ups) else {
        bail!("stream_mix_decode requires CUDA tensors");
    };
    let dev = xc.device.clone();
    ensure!(
        dev.same_device(&nc.device) && dev.same_device(&dbc.device) && dev.same_device(&upc.device),
        "stream_mix_decode tensors on different devices"
    );
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut mixed_slice = alloc_slice(&dev, dtype, hidden)?;
    let mut back_slice = if has_back { Some(alloc_slice(&dev, dtype, streams)?) } else { None };

    let scratch_arc = get_mix_scratch(&dev)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    scratch.ensure_mix(&dev, (wide * dtype.size_in_bytes()).max(16), (lowrank * dtype.size_in_bytes()).max(16))?;

    {
        let (xp, _gx) = storage_const_ptr(xc, xl, &stream, dtype)?;
        let (np, _gn) = storage_const_ptr(nc, nl, &stream, DType::F32)?;
        let (dbp, _gdb) = storage_const_ptr(dbc, dbl, &stream, dtype)?;
        let (upp, _gup) = storage_const_ptr(upc, upl, &stream, dtype)?;
        let (sn_p, _gsn) = scratch.normed_bytes.device_ptr_mut(&stream);
        let (sl_p, _gsl) = scratch.low_bytes.device_ptr_mut(&stream);
        let (mp, _gm) = slice_mut_ptr(&mut mixed_slice, &stream);
        let (bp, _gb_opt) = match back_slice.as_mut() {
            Some(s) => {
                let (p, g) = slice_mut_ptr(s, &stream);
                (p, Some(g))
            }
            None => (std::ptr::null_mut(), None),
        };
        let raw_stream = stream_ptr(&stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_stream_mix_decode_f32(
                    xp, np, dbp, upp, sn_p as *mut c_void, sl_p as *mut c_void, mp, bp,
                    hidden as c_int, lowrank as c_int, streams as c_int, eps as f32, raw_stream,
                ),
                DType::BF16 => qwen4_stream_mix_decode_bf16(
                    xp, np, dbp, upp, sn_p as *mut c_void, sl_p as *mut c_void, mp, bp,
                    hidden as c_int, lowrank as c_int, streams as c_int, eps as f32, raw_stream,
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_stream_mix_decode")?;
    }

    drop(scratch_guard);
    let mixed = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: mixed_slice, device: dev.clone() }), (1, hidden), BackpropOp::none(), false);
    let back = back_slice.map(|s| Tensor::from_storage(Storage::Cuda(CudaStorage { slice: s, device: dev }), (1, streams), BackpropOp::none(), false));
    Ok((mixed, back))
}

/// Fused prefill epilogue splitting `db[T, lowrank + has_back * streams]` into `low[T, lowrank]` and optional `back[T, streams]`.
pub fn stream_mix_split_act(db: &Tensor, lowrank: usize, streams: usize, has_back: bool) -> Result<(Tensor, Option<Tensor>)> {
    let db = if db.is_contiguous() { db.clone() } else { db.contiguous()? };
    let dtype = db.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "stream_mix_split_act supports F32/BF16");
    let (tokens, cols) = db.dims2()?;
    let expected = lowrank + if has_back { streams } else { 0 };
    ensure!(cols == expected && lowrank > 0 && streams > 0, "stream_mix_split_act shape mismatch");
    ensure!(i32::try_from(tokens).is_ok() && i32::try_from(cols).is_ok(), "stream_mix_split_act dims overflow");

    let (dbs, dbl) = db.storage_and_layout();
    let Storage::Cuda(dbc) = &*dbs else {
        bail!("stream_mix_split_act requires CUDA tensor");
    };
    let dev = dbc.device.clone();
    if tokens == 0 {
        let low = db.narrow(1, 0, lowrank)?;
        let back = if has_back { Some(db.narrow(1, lowrank, streams)?) } else { None };
        return Ok((low, back));
    }
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut low_slice = alloc_slice(&dev, dtype, tokens * lowrank)?;
    let mut back_slice = if has_back { Some(alloc_slice(&dev, dtype, tokens * streams)?) } else { None };
    {
        let (dbp, _gdb) = storage_const_ptr(dbc, dbl, &stream, dtype)?;
        let (lp, _gl) = slice_mut_ptr(&mut low_slice, &stream);
        let (bp, _gb_opt) = match back_slice.as_mut() {
            Some(s) => {
                let (p, g) = slice_mut_ptr(s, &stream);
                (p, Some(g))
            }
            None => (std::ptr::null_mut(), None),
        };
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_stream_mix_split_act_f32(dbp, lp, bp, tokens as c_int, lowrank as c_int, streams as c_int, stream_ptr(&stream)),
                DType::BF16 => qwen4_stream_mix_split_act_bf16(dbp, lp, bp, tokens as c_int, lowrank as c_int, streams as c_int, stream_ptr(&stream)),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_stream_mix_split_act")?;
    }
    let low = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: low_slice, device: dev.clone() }), (tokens, lowrank), BackpropOp::none(), false);
    let back = back_slice.map(|s| Tensor::from_storage(Storage::Cuda(CudaStorage { slice: s, device: dev }), (tokens, streams), BackpropOp::none(), false));
    Ok((low, back))
}

/// Fused prefill epilogue computing `mean_s(sigmoid(up_out[t, s, d]) * normed[t, s, d])`.
pub fn stream_mix_sigmoid_mean(up_out: &Tensor, normed: &Tensor, streams: usize) -> Result<Tensor> {
    let up_out = if up_out.is_contiguous() { up_out.clone() } else { up_out.contiguous()? };
    let normed = if normed.is_contiguous() { normed.clone() } else { normed.contiguous()? };
    let dtype = up_out.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16) && normed.dtype() == dtype, "stream_mix_sigmoid_mean dtype mismatch");
    let (tokens, wide) = up_out.dims2()?;
    ensure!(normed.dims() == [tokens, wide] && streams > 0 && wide > 0 && wide.is_multiple_of(streams), "stream_mix_sigmoid_mean shape mismatch");
    let hidden = wide / streams;
    ensure!(i32::try_from(tokens).is_ok() && i32::try_from(hidden).is_ok() && i32::try_from(streams).is_ok(), "dims overflow");

    let (us, ul) = up_out.storage_and_layout();
    let (ns, nl) = normed.storage_and_layout();
    let (Storage::Cuda(uc), Storage::Cuda(nc)) = (&*us, &*ns) else {
        bail!("stream_mix_sigmoid_mean requires CUDA tensors");
    };
    let dev = uc.device.clone();
    ensure!(dev.same_device(&nc.device), "stream_mix_sigmoid_mean tensors on different devices");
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
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_stream_mix_sigmoid_mean_f32(up_p, nm_p, op, tokens as c_int, hidden as c_int, streams as c_int, stream_ptr(&stream)),
                DType::BF16 => qwen4_stream_mix_sigmoid_mean_bf16(up_p, nm_p, op, tokens as c_int, hidden as c_int, streams as c_int, stream_ptr(&stream)),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_stream_mix_sigmoid_mean")?;
    }
    Ok(Tensor::from_storage(Storage::Cuda(CudaStorage { slice: out_slice, device: dev }), (tokens, hidden), BackpropOp::none(), false))
}

/// Fused `add_back(streams, out, back)`: `dst[t, s, d] = streams[t, s, d] + out[t, d] * back[t, s]`.
pub fn add_back(streams_in: &Tensor, out_in: &Tensor, back_in: &Tensor) -> Result<Tensor> {
    let streams_in = if streams_in.is_contiguous() { streams_in.clone() } else { streams_in.contiguous()? };
    let out_in = if out_in.is_contiguous() { out_in.clone() } else { out_in.contiguous()? };
    let back_in = if back_in.is_contiguous() { back_in.clone() } else { back_in.contiguous()? };
    let dtype = streams_in.dtype();
    ensure!(
        matches!(dtype, DType::F32 | DType::BF16) && out_in.dtype() == dtype && back_in.dtype() == dtype,
        "add_back dtype mismatch"
    );
    let (tokens, wide) = streams_in.dims2()?;
    let (ot, hidden) = out_in.dims2()?;
    let (bt, streams) = back_in.dims2()?;
    ensure!(ot == tokens && bt == tokens && hidden > 0 && streams > 0 && wide == streams * hidden, "add_back shape mismatch");
    ensure!(i32::try_from(tokens).is_ok() && i32::try_from(hidden).is_ok() && i32::try_from(streams).is_ok(), "add_back dims overflow");

    let (ss, sl) = streams_in.storage_and_layout();
    let (os, ol) = out_in.storage_and_layout();
    let (bs, bl) = back_in.storage_and_layout();
    let (Storage::Cuda(sc), Storage::Cuda(oc), Storage::Cuda(bc)) = (&*ss, &*os, &*bs) else {
        bail!("add_back requires CUDA tensors");
    };
    let dev = sc.device.clone();
    ensure!(dev.same_device(&oc.device) && dev.same_device(&bc.device), "add_back tensors on different devices");
    if tokens == 0 {
        return Ok(streams_in.clone());
    }
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut dst_slice = alloc_slice(&dev, dtype, tokens * wide)?;
    {
        let (sp, _gs) = storage_const_ptr(sc, sl, &stream, dtype)?;
        let (op, _go) = storage_const_ptr(oc, ol, &stream, dtype)?;
        let (bp, _gb) = storage_const_ptr(bc, bl, &stream, dtype)?;
        let (dp, _gd) = slice_mut_ptr(&mut dst_slice, &stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_add_back_f32(sp, op, bp, dp, tokens as c_int, hidden as c_int, streams as c_int, stream_ptr(&stream)),
                DType::BF16 => qwen4_add_back_bf16(sp, op, bp, dp, tokens as c_int, hidden as c_int, streams as c_int, stream_ptr(&stream)),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_add_back")?;
    }
    Ok(Tensor::from_storage(Storage::Cuda(CudaStorage { slice: dst_slice, device: dev }), (tokens, wide), BackpropOp::none(), false))
}

/// Fused Layer-1 Ngram gating + 3× RmsNorm + dilated causal depthwise conv1d + silu + residual.
/// Returns `(out[T, wide], new_past[keep, wide])`.
#[allow(clippy::too_many_arguments)]
pub fn ngram_fused(
    x: &Tensor,
    k_raw: &Tensor,
    val: &Tensor,
    key_scale: &Tensor,
    query_scale: &Tensor,
    conv_scale: &Tensor,
    past: &Tensor,
    conv_w: &Tensor,
    streams: usize,
    dilation: usize,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    let x = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
    let k_raw = if k_raw.is_contiguous() { k_raw.clone() } else { k_raw.contiguous()? };
    let val = if val.is_contiguous() { val.clone() } else { val.contiguous()? };
    let key_scale = if key_scale.is_contiguous() { key_scale.clone() } else { key_scale.contiguous()? };
    let query_scale = if query_scale.is_contiguous() { query_scale.clone() } else { query_scale.contiguous()? };
    let conv_scale = if conv_scale.is_contiguous() { conv_scale.clone() } else { conv_scale.contiguous()? };
    let past = if past.is_contiguous() { past.clone() } else { past.contiguous()? };
    let conv_w = if conv_w.is_contiguous() { conv_w.clone() } else { conv_w.contiguous()? };

    let dtype = x.dtype();
    ensure!(
        matches!(dtype, DType::F32 | DType::BF16)
            && k_raw.dtype() == dtype
            && val.dtype() == dtype
            && past.dtype() == dtype
            && conv_w.dtype() == dtype,
        "ngram_fused dtype mismatch"
    );
    ensure!(
        key_scale.dtype() == DType::F32 && query_scale.dtype() == DType::F32 && conv_scale.dtype() == DType::F32,
        "ngram_fused scales must be F32"
    );

    let (tokens, wide) = x.dims2()?;
    ensure!(streams > 0 && wide > 0 && wide.is_multiple_of(streams) && dilation > 0, "invalid ngram_fused dims");
    let hidden = wide / streams;
    let (kernel_size, cw) = conv_w.dims2()?;
    let (keep, pw) = past.dims2()?;
    ensure!(
        k_raw.dims() == [tokens, wide]
            && val.dims() == [tokens, hidden]
            && key_scale.elem_count() == wide
            && query_scale.elem_count() == wide
            && conv_scale.elem_count() == wide
            && kernel_size > 0
            && cw == wide
            && pw == wide
            && keep == (kernel_size - 1) * dilation,
        "ngram_fused shape mismatch"
    );
    ensure!(
        i32::try_from(tokens).is_ok()
            && i32::try_from(wide).is_ok()
            && i32::try_from(kernel_size).is_ok()
            && i32::try_from(dilation).is_ok()
            && i32::try_from(tokens.saturating_add(keep)).is_ok(),
        "ngram_fused dims overflow"
    );

    let (xs, xl) = x.storage_and_layout();
    let (ks, kl) = k_raw.storage_and_layout();
    let (vs, vl) = val.storage_and_layout();
    let (kss, ksl) = key_scale.storage_and_layout();
    let (qss, qsl) = query_scale.storage_and_layout();
    let (css, csl) = conv_scale.storage_and_layout();
    let (ps, pl) = past.storage_and_layout();
    let (cws, cwl) = conv_w.storage_and_layout();
    let (
        Storage::Cuda(xc),
        Storage::Cuda(kc),
        Storage::Cuda(vc),
        Storage::Cuda(ksc),
        Storage::Cuda(qsc),
        Storage::Cuda(csc),
        Storage::Cuda(pc),
        Storage::Cuda(cwc),
    ) = (&*xs, &*ks, &*vs, &*kss, &*qss, &*css, &*ps, &*cws)
    else {
        bail!("ngram_fused requires CUDA tensors");
    };
    let dev = xc.device.clone();
    ensure!(
        dev.same_device(&kc.device)
            && dev.same_device(&vc.device)
            && dev.same_device(&ksc.device)
            && dev.same_device(&qsc.device)
            && dev.same_device(&csc.device)
            && dev.same_device(&pc.device)
            && dev.same_device(&cwc.device),
        "ngram_fused tensors on different devices"
    );
    if tokens == 0 {
        return Ok((x.clone(), past.clone()));
    }
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, tokens * wide)?;
    let mut past_out_slice = if keep > 0 { Some(alloc_slice(&dev, dtype, keep * wide)?) } else { None };

    let scratch_arc = get_mix_scratch(&dev)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    scratch.ensure_ngram(&dev, (tokens * wide * dtype.size_in_bytes()).max(16))?;

    {
        let (xp, _g0) = storage_const_ptr(xc, xl, &stream, dtype)?;
        let (kp, _g1) = storage_const_ptr(kc, kl, &stream, dtype)?;
        let (vp, _g2) = storage_const_ptr(vc, vl, &stream, dtype)?;
        let (ksp, _g3) = storage_const_ptr(ksc, ksl, &stream, DType::F32)?;
        let (qsp, _g4) = storage_const_ptr(qsc, qsl, &stream, DType::F32)?;
        let (csp, _g5) = storage_const_ptr(csc, csl, &stream, DType::F32)?;
        let (pp, _g6) = if keep > 0 {
            let (p, g) = storage_const_ptr(pc, pl, &stream, dtype)?;
            (p, Some(g))
        } else {
            (std::ptr::null(), None)
        };
        let (cwp, _g7) = storage_const_ptr(cwc, cwl, &stream, dtype)?;
        let (sg_p, _g8) = scratch.ngram_gated_bytes.device_ptr_mut(&stream);
        let (sc_p, _g9) = scratch.ngram_cin_bytes.device_ptr_mut(&stream);
        let (op, _g10) = slice_mut_ptr(&mut out_slice, &stream);
        let (pop, _g11) = match past_out_slice.as_mut() {
            Some(s) => {
                let (p, g) = slice_mut_ptr(s, &stream);
                (p, Some(g))
            }
            None => (std::ptr::null_mut(), None),
        };
        let raw_stream = stream_ptr(&stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_ngram_f32(
                    xp, kp, vp, ksp, qsp, csp, pp, cwp,
                    sg_p as *mut c_void, sc_p as *mut c_void, op, pop,
                    tokens as c_int, hidden as c_int, streams as c_int, kernel_size as c_int, dilation as c_int, eps as f32, raw_stream,
                ),
                DType::BF16 => qwen4_ngram_bf16(
                    xp, kp, vp, ksp, qsp, csp, pp, cwp,
                    sg_p as *mut c_void, sc_p as *mut c_void, op, pop,
                    tokens as c_int, hidden as c_int, streams as c_int, kernel_size as c_int, dilation as c_int, eps as f32, raw_stream,
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_ngram")?;
    }

    drop(scratch_guard);
    let out = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: out_slice, device: dev.clone() }), (tokens, wide), BackpropOp::none(), false);
    let new_past = match past_out_slice {
        Some(s) => Tensor::from_storage(Storage::Cuda(CudaStorage { slice: s, device: dev }), (keep, wide), BackpropOp::none(), false),
        None => past.clone(),
    };
    Ok((out, new_past))
}

/// Deterministic 2-stage GPU `argmax` returning a single `u32` (4 bytes D2H, works directly on BF16 or F32).
pub fn argmax_u32(logits: &Tensor) -> Result<u32> {
    let logits = if logits.is_contiguous() { logits.clone() } else { logits.contiguous()? };
    let dtype = logits.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "argmax_u32 supports F32/BF16, got {dtype:?}");
    let n = logits.elem_count();
    ensure!(n > 0 && u32::try_from(n).is_ok(), "argmax_u32 invalid length {n}");

    let (ls, ll) = logits.storage_and_layout();
    let Storage::Cuda(lc) = &*ls else {
        bail!("argmax_u32 requires CUDA tensor");
    };
    let dev = lc.device.clone();
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let scratch_arc = get_mix_scratch(&dev)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;

    {
        let (lp, _gl) = storage_const_ptr(lc, ll, &stream, dtype)?;
        let (bvp, _gbv) = scratch.argmax_vals.device_ptr_mut(&stream);
        let (bip, _gbi) = scratch.argmax_idxs.device_ptr_mut(&stream);
        let (op, _go) = scratch.argmax_out.device_ptr_mut(&stream);
        let raw_stream = stream_ptr(&stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_argmax_f32(lp, bvp as *mut f32, bip as *mut u32, op as *mut u32, n, raw_stream),
                DType::BF16 => qwen4_argmax_bf16(lp, bvp as *mut f32, bip as *mut u32, op as *mut u32, n, raw_stream),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_argmax")?;
    }
    let host = dev.clone_dtoh(&scratch.argmax_out)?;
    Ok(host[0])
}

// ---------------------------------------------------------------- Gated DeltaNet (Stage P2.4)

struct GdnScratch {
    mixed_f32: CudaSlice<f32>,
    y_f32: CudaSlice<f32>,
    past_tmp_bytes: CudaSlice<u8>,
}

impl GdnScratch {
    fn new(dev: &CudaDevice) -> Result<Self> {
        Ok(Self {
            mixed_f32: dev.alloc_zeros::<f32>(8192)?,
            y_f32: dev.alloc_zeros::<f32>(4096)?,
            past_tmp_bytes: dev.alloc_zeros::<u8>(128 * 1024)?,
        })
    }

    fn ensure_mixed(&mut self, dev: &CudaDevice, elems: usize) -> Result<()> {
        if self.mixed_f32.len() < elems {
            self.mixed_f32 = dev.alloc_zeros::<f32>(elems)?;
        }
        Ok(())
    }

    fn ensure_y(&mut self, dev: &CudaDevice, elems: usize) -> Result<()> {
        if self.y_f32.len() < elems {
            self.y_f32 = dev.alloc_zeros::<f32>(elems)?;
        }
        Ok(())
    }

    fn ensure_past_tmp(&mut self, dev: &CudaDevice, bytes: usize) -> Result<()> {
        if self.past_tmp_bytes.len() < bytes {
            self.past_tmp_bytes = dev.alloc_zeros::<u8>(bytes)?;
        }
        Ok(())
    }
}

type GdnScratchPool = Mutex<HashMap<(DeviceId, ThreadId), Arc<Mutex<GdnScratch>>>>;

static GDN_SCRATCH: OnceLock<GdnScratchPool> = OnceLock::new();

fn get_gdn_scratch(dev: &CudaDevice) -> Result<Arc<Mutex<GdnScratch>>> {
    let pool = GDN_SCRATCH.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard_map = pool.lock().unwrap_or_else(|e| e.into_inner());
    let entry = match guard_map.entry((dev.id(), std::thread::current().id())) {
        std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
        std::collections::hash_map::Entry::Vacant(e) => e.insert(Arc::new(Mutex::new(GdnScratch::new(dev)?))).clone(),
    };
    Ok(entry)
}

/// Fused `T = 1` Gated DeltaNet decode step:
/// causal conv1d + SiLU -> L2-normed Q/K + FP32 rank-1 DeltaNet state update -> gated RMSNorm.
/// Returns `(gated[1, heads*vd], new_state[heads, kd, vd], new_past[keep, qkv_dim])`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_decode_step(
    proj: &Tensor,
    past_conv: &Tensor,
    conv_w: &Tensor,
    state: &Tensor,
    decay_w: &Tensor,
    dt_bias: &Tensor,
    norm_w: &Tensor,
    key_heads: usize,
    heads: usize,
    kd: usize,
    vd: usize,
    eps: f64,
) -> Result<(Tensor, Tensor, Tensor)> {
    let proj = if proj.is_contiguous() { proj.clone() } else { proj.contiguous()? };
    let past_conv = if past_conv.is_contiguous() { past_conv.clone() } else { past_conv.contiguous()? };
    let conv_w = if conv_w.is_contiguous() { conv_w.clone() } else { conv_w.contiguous()? };
    let state = if state.is_contiguous() { state.clone() } else { state.contiguous()? };
    let decay_w = if decay_w.is_contiguous() { decay_w.clone() } else { decay_w.contiguous()? };
    let dt_bias = if dt_bias.is_contiguous() { dt_bias.clone() } else { dt_bias.contiguous()? };
    let norm_w = if norm_w.is_contiguous() { norm_w.clone() } else { norm_w.contiguous()? };

    let dtype = proj.dtype();
    ensure!(
        matches!(dtype, DType::F32 | DType::BF16) && past_conv.dtype() == dtype && conv_w.dtype() == dtype,
        "gdn_decode_step dtype mismatch"
    );
    ensure!(
        state.dtype() == DType::F32
            && decay_w.dtype() == DType::F32
            && dt_bias.dtype() == DType::F32
            && norm_w.dtype() == DType::F32,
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
        tokens == 1
            && cols == proj_cols
            && kernel_size > 0
            && cw == qkv_dim
            && pw == qkv_dim
            && keep == kernel_size - 1
            && state.dims() == [heads, kd, vd]
            && decay_w.elem_count() == heads
            && dt_bias.elem_count() == heads
            && norm_w.elem_count() == vd,
        "gdn_decode_step shape mismatch"
    );
    ensure!(
        i32::try_from(proj_cols).is_ok() && i32::try_from(kernel_size).is_ok(),
        "gdn_decode_step dims overflow"
    );

    let (ps, pl) = proj.storage_and_layout();
    let (pcs, pcl) = past_conv.storage_and_layout();
    let (cws, cwl) = conv_w.storage_and_layout();
    let (ss, sl) = state.storage_and_layout();
    let (ds, dl) = decay_w.storage_and_layout();
    let (bs, bl) = dt_bias.storage_and_layout();
    let (ns, nl) = norm_w.storage_and_layout();
    let (
        Storage::Cuda(pc),
        Storage::Cuda(pcc),
        Storage::Cuda(cwc),
        Storage::Cuda(sc),
        Storage::Cuda(dc),
        Storage::Cuda(bc),
        Storage::Cuda(nc),
    ) = (&*ps, &*pcs, &*cws, &*ss, &*ds, &*bs, &*ns)
    else {
        bail!("gdn_decode_step requires CUDA tensors");
    };
    let dev = pc.device.clone();
    ensure!(
        dev.same_device(&pcc.device)
            && dev.same_device(&cwc.device)
            && dev.same_device(&sc.device)
            && dev.same_device(&dc.device)
            && dev.same_device(&bc.device)
            && dev.same_device(&nc.device),
        "gdn_decode_step tensors on different devices"
    );
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, z_dim)?;
    let mut state_out_slice = alloc_slice(&dev, DType::F32, heads * kd * vd)?;
    let mut past_out_slice = if keep > 0 { Some(alloc_slice(&dev, dtype, keep * qkv_dim)?) } else { None };

    let scratch_arc = get_gdn_scratch(&dev)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    scratch.ensure_mixed(&dev, qkv_dim)?;
    scratch.ensure_y(&dev, z_dim)?;

    {
        let (pp, _g0) = storage_const_ptr(pc, pl, &stream, dtype)?;
        let (pcp, _g1) = if keep > 0 {
            let (p, g) = storage_const_ptr(pcc, pcl, &stream, dtype)?;
            (p, Some(g))
        } else {
            (std::ptr::null(), None)
        };
        let (cwp, _g2) = storage_const_ptr(cwc, cwl, &stream, dtype)?;
        let (sp, _g3) = storage_const_ptr(sc, sl, &stream, DType::F32)?;
        let (dp, _g4) = storage_const_ptr(dc, dl, &stream, DType::F32)?;
        let (bp, _g5) = storage_const_ptr(bc, bl, &stream, DType::F32)?;
        let (np, _g6) = storage_const_ptr(nc, nl, &stream, DType::F32)?;
        let (sm_p, _g7) = scratch.mixed_f32.device_ptr_mut(&stream);
        let (sy_p, _g8) = scratch.y_f32.device_ptr_mut(&stream);
        let (op, _g9) = slice_mut_ptr(&mut out_slice, &stream);
        let (sop, _g10) = slice_mut_ptr(&mut state_out_slice, &stream);
        let (pop, _g11) = match past_out_slice.as_mut() {
            Some(s) => {
                let (p, g) = slice_mut_ptr(s, &stream);
                (p, Some(g))
            }
            None => (std::ptr::null_mut(), None),
        };
        let raw_stream = stream_ptr(&stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_gdn_decode_step_f32(
                    pp, pcp, cwp, sp, dp, bp, np, sm_p as *mut f32, sy_p as *mut f32, op, sop, pop,
                    key_heads as c_int, heads as c_int, kd as c_int, vd as c_int, kernel_size as c_int, eps as f32, raw_stream,
                ),
                DType::BF16 => qwen4_gdn_decode_step_bf16(
                    pp, pcp, cwp, sp, dp, bp, np, sm_p as *mut f32, sy_p as *mut f32, op, sop, pop,
                    key_heads as c_int, heads as c_int, kd as c_int, vd as c_int, kernel_size as c_int, eps as f32, raw_stream,
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_gdn_decode_step")?;
    }

    drop(scratch_guard);
    let out = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: out_slice, device: dev.clone() }), (1, z_dim), BackpropOp::none(), false);
    let new_state = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: state_out_slice, device: dev.clone() }), (heads, kd, vd), BackpropOp::none(), false);
    let new_past = match past_out_slice {
        Some(s) => Tensor::from_storage(Storage::Cuda(CudaStorage { slice: s, device: dev }), (keep, qkv_dim), BackpropOp::none(), false),
        None => past_conv.clone(),
    };
    Ok((out, new_state, new_past))
}

/// Fused prefill prep for `T >= 1`: causal conv1d + SiLU + GQA-expanded L2-norm Q/K + V + decay + beta + new_past.
/// Returns `(q, k, v, decay, beta, new_past)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gdn_prefill_prep(
    proj: &Tensor,
    past_conv: &Tensor,
    conv_w: &Tensor,
    decay_w: &Tensor,
    dt_bias: &Tensor,
    key_heads: usize,
    heads: usize,
    kd: usize,
    vd: usize,
) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)> {
    let proj = if proj.is_contiguous() { proj.clone() } else { proj.contiguous()? };
    let past_conv = if past_conv.is_contiguous() { past_conv.clone() } else { past_conv.contiguous()? };
    let conv_w = if conv_w.is_contiguous() { conv_w.clone() } else { conv_w.contiguous()? };
    let decay_w = if decay_w.is_contiguous() { decay_w.clone() } else { decay_w.contiguous()? };
    let dt_bias = if dt_bias.is_contiguous() { dt_bias.clone() } else { dt_bias.contiguous()? };

    let dtype = proj.dtype();
    ensure!(
        matches!(dtype, DType::F32 | DType::BF16) && past_conv.dtype() == dtype && conv_w.dtype() == dtype,
        "gdn_prefill_prep dtype mismatch"
    );
    ensure!(decay_w.dtype() == DType::F32 && dt_bias.dtype() == DType::F32, "gdn_prefill_prep expects FP32 decay/dt_bias");
    ensure!(key_heads > 0 && heads > 0 && heads.is_multiple_of(key_heads) && kd > 0 && vd > 0, "invalid gdn dims");

    let qkv_dim = 2 * key_heads * kd + heads * vd;
    let z_dim = heads * vd;
    let proj_cols = qkv_dim + z_dim + 2 * heads;
    let (tokens, cols) = proj.dims2()?;
    let (kernel_size, cw) = conv_w.dims2()?;
    let (keep, pw) = past_conv.dims2()?;
    ensure!(
        tokens > 0
            && cols == proj_cols
            && kernel_size > 0
            && cw == qkv_dim
            && pw == qkv_dim
            && keep == kernel_size - 1
            && decay_w.elem_count() == heads
            && dt_bias.elem_count() == heads,
        "gdn_prefill_prep shape mismatch"
    );
    ensure!(
        i32::try_from(tokens.saturating_add(keep)).is_ok()
            && i32::try_from(proj_cols).is_ok()
            && tokens.div_ceil(16) <= 65535
            && heads <= 65535,
        "gdn_prefill_prep dims overflow"
    );

    let (ps, pl) = proj.storage_and_layout();
    let (pcs, pcl) = past_conv.storage_and_layout();
    let (cws, cwl) = conv_w.storage_and_layout();
    let (ds, dl) = decay_w.storage_and_layout();
    let (bs, bl) = dt_bias.storage_and_layout();
    let (Storage::Cuda(pc), Storage::Cuda(pcc), Storage::Cuda(cwc), Storage::Cuda(dc), Storage::Cuda(bc)) =
        (&*ps, &*pcs, &*cws, &*ds, &*bs)
    else {
        bail!("gdn_prefill_prep requires CUDA tensors");
    };
    let dev = pc.device.clone();
    ensure!(
        dev.same_device(&pcc.device) && dev.same_device(&cwc.device) && dev.same_device(&dc.device) && dev.same_device(&bc.device),
        "gdn_prefill_prep tensors on different devices"
    );
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut q_slice = alloc_slice(&dev, DType::F32, heads * tokens * kd)?;
    let mut k_slice = alloc_slice(&dev, DType::F32, heads * tokens * kd)?;
    let mut v_slice = alloc_slice(&dev, DType::F32, heads * tokens * vd)?;
    let mut dec_slice = alloc_slice(&dev, DType::F32, heads * tokens)?;
    let mut beta_slice = alloc_slice(&dev, DType::F32, heads * tokens)?;
    let mut past_out_slice = if keep > 0 { Some(alloc_slice(&dev, dtype, keep * qkv_dim)?) } else { None };

    let scratch_arc = get_gdn_scratch(&dev)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    scratch.ensure_mixed(&dev, tokens * qkv_dim)?;

    {
        let (pp, _g0) = storage_const_ptr(pc, pl, &stream, dtype)?;
        let (pcp, _g1) = if keep > 0 {
            let (p, g) = storage_const_ptr(pcc, pcl, &stream, dtype)?;
            (p, Some(g))
        } else {
            (std::ptr::null(), None)
        };
        let (cwp, _g2) = storage_const_ptr(cwc, cwl, &stream, dtype)?;
        let (dp, _g3) = storage_const_ptr(dc, dl, &stream, DType::F32)?;
        let (bp, _g4) = storage_const_ptr(bc, bl, &stream, DType::F32)?;
        let (sm_p, _g5) = scratch.mixed_f32.device_ptr_mut(&stream);
        let (qp, _g6) = slice_mut_ptr(&mut q_slice, &stream);
        let (kp, _g7) = slice_mut_ptr(&mut k_slice, &stream);
        let (vp, _g8) = slice_mut_ptr(&mut v_slice, &stream);
        let (decp, _g9) = slice_mut_ptr(&mut dec_slice, &stream);
        let (betap, _g10) = slice_mut_ptr(&mut beta_slice, &stream);
        let (pop, _g11) = match past_out_slice.as_mut() {
            Some(s) => {
                let (p, g) = slice_mut_ptr(s, &stream);
                (p, Some(g))
            }
            None => (std::ptr::null_mut(), None),
        };
        let raw_stream = stream_ptr(&stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_gdn_prefill_prep_f32(
                    pp, pcp, cwp, dp, bp, sm_p as *mut f32, qp, kp, vp, decp, betap, pop,
                    tokens as c_int, key_heads as c_int, heads as c_int, kd as c_int, vd as c_int, kernel_size as c_int, raw_stream,
                ),
                DType::BF16 => qwen4_gdn_prefill_prep_bf16(
                    pp, pcp, cwp, dp, bp, sm_p as *mut f32, qp, kp, vp, decp, betap, pop,
                    tokens as c_int, key_heads as c_int, heads as c_int, kd as c_int, vd as c_int, kernel_size as c_int, raw_stream,
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_gdn_prefill_prep")?;
    }

    drop(scratch_guard);
    let q = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: q_slice, device: dev.clone() }), (heads, tokens, kd), BackpropOp::none(), false);
    let k = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: k_slice, device: dev.clone() }), (heads, tokens, kd), BackpropOp::none(), false);
    let v = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: v_slice, device: dev.clone() }), (heads, tokens, vd), BackpropOp::none(), false);
    let decay = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: dec_slice, device: dev.clone() }), (heads, tokens), BackpropOp::none(), false);
    let beta = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: beta_slice, device: dev.clone() }), (heads, tokens), BackpropOp::none(), false);
    let new_past = match past_out_slice {
        Some(s) => Tensor::from_storage(Storage::Cuda(CudaStorage { slice: s, device: dev }), (keep, qkv_dim), BackpropOp::none(), false),
        None => past_conv.clone(),
    };
    Ok((q, k, v, decay, beta, new_past))
}

/// Fused `[heads, T, vd]` FP32 -> transpose -> RMSNorm(norm_w) * sigmoid(proj[:, z_offset..]) -> `[T, heads*vd]` in `proj.dtype()`.
pub fn gdn_gated_rmsnorm(y_htv: &Tensor, proj: &Tensor, norm_w: &Tensor, z_offset: usize, eps: f64) -> Result<Tensor> {
    let y_htv = if y_htv.is_contiguous() { y_htv.clone() } else { y_htv.contiguous()? };
    let proj = if proj.is_contiguous() { proj.clone() } else { proj.contiguous()? };
    let norm_w = if norm_w.is_contiguous() { norm_w.clone() } else { norm_w.contiguous()? };

    let dtype = proj.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "gdn_gated_rmsnorm supports F32/BF16");
    ensure!(y_htv.dtype() == DType::F32 && norm_w.dtype() == DType::F32, "gdn_gated_rmsnorm expects FP32 y/norm");
    let (heads, tokens, vd) = y_htv.dims3()?;
    let (pt, proj_cols) = proj.dims2()?;
    ensure!(
        pt == tokens && heads > 0 && vd > 0 && norm_w.elem_count() == vd && z_offset + heads * vd <= proj_cols,
        "gdn_gated_rmsnorm shape mismatch"
    );
    ensure!(
        i32::try_from(tokens.saturating_mul(heads)).is_ok() && i32::try_from(proj_cols).is_ok(),
        "gdn_gated_rmsnorm dims overflow"
    );

    let (ys, yl) = y_htv.storage_and_layout();
    let (ps, pl) = proj.storage_and_layout();
    let (ns, nl) = norm_w.storage_and_layout();
    let (Storage::Cuda(yc), Storage::Cuda(pc), Storage::Cuda(nc)) = (&*ys, &*ps, &*ns) else {
        bail!("gdn_gated_rmsnorm requires CUDA tensors");
    };
    let dev = pc.device.clone();
    ensure!(dev.same_device(&yc.device) && dev.same_device(&nc.device), "gdn_gated_rmsnorm tensors on different devices");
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
        let raw_stream = stream_ptr(&stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_gdn_gated_rmsnorm_f32(
                    yp, pp, np, op, tokens as c_int, heads as c_int, vd as c_int, proj_cols as c_int, z_offset as c_int, eps as f32, raw_stream,
                ),
                DType::BF16 => qwen4_gdn_gated_rmsnorm_bf16(
                    yp, pp, np, op, tokens as c_int, heads as c_int, vd as c_int, proj_cols as c_int, z_offset as c_int, eps as f32, raw_stream,
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_gdn_gated_rmsnorm")?;
    }
    Ok(Tensor::from_storage(Storage::Cuda(CudaStorage { slice: out_slice, device: dev }), (tokens, heads * vd), BackpropOp::none(), false))
}

/// Strict IEEE-FP32 Gated DeltaNet `Ops::delta_rule` on CUDA (both `T = 1` direct recurrence and `T > 1` chunkwise WY + on-chip recurrence).
pub fn gdn_delta_rule(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    decay: &Tensor,
    beta: &Tensor,
    state: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let q = if q.is_contiguous() { q.clone() } else { q.contiguous()? };
    let k = if k.is_contiguous() { k.clone() } else { k.contiguous()? };
    let v = if v.is_contiguous() { v.clone() } else { v.contiguous()? };
    let decay = if decay.is_contiguous() { decay.clone() } else { decay.contiguous()? };
    let beta = if beta.is_contiguous() { beta.clone() } else { beta.contiguous()? };
    let state = if state.is_contiguous() { state.clone() } else { state.contiguous()? };

    ensure!(
        q.dtype() == DType::F32
            && k.dtype() == DType::F32
            && v.dtype() == DType::F32
            && decay.dtype() == DType::F32
            && beta.dtype() == DType::F32
            && state.dtype() == DType::F32,
        "gdn_delta_rule requires FP32 tensors"
    );
    let (heads, tokens, kd) = k.dims3()?;
    let vd = v.dim(2)?;
    ensure!(
        heads > 0
            && heads <= 65535
            && kd > 0
            && kd <= 128
            && vd > 0
            && i32::try_from(vd).is_ok()
            && vd.div_ceil(8) <= 65535
            && q.dims() == [heads, tokens, kd]
            && v.dims() == [heads, tokens, vd]
            && decay.dims() == [heads, tokens]
            && beta.dims() == [heads, tokens]
            && state.dims() == [heads, kd, vd],
        "gdn_delta_rule shape mismatch"
    );
    if tokens == 0 {
        return Ok((v.clone(), state.clone()));
    }

    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k.storage_and_layout();
    let (vs, vl) = v.storage_and_layout();
    let (ds, dl) = decay.storage_and_layout();
    let (bs, bl) = beta.storage_and_layout();
    let (ss, sl) = state.storage_and_layout();
    let (
        Storage::Cuda(qc),
        Storage::Cuda(kc),
        Storage::Cuda(vc),
        Storage::Cuda(dc),
        Storage::Cuda(bc),
        Storage::Cuda(sc),
    ) = (&*qs, &*ks, &*vs, &*ds, &*bs, &*ss)
    else {
        bail!("gdn_delta_rule requires CUDA tensors");
    };
    let dev = sc.device.clone();
    ensure!(
        dev.same_device(&qc.device)
            && dev.same_device(&kc.device)
            && dev.same_device(&vc.device)
            && dev.same_device(&dc.device)
            && dev.same_device(&bc.device),
        "gdn_delta_rule tensors on different devices"
    );
    set_device(&dev)?;
    let stream = dev.cuda_stream();

    if tokens == 1 {
        let mut y_slice = alloc_slice(&dev, DType::F32, heads * vd)?;
        let mut state_out_slice = alloc_slice(&dev, DType::F32, heads * kd * vd)?;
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
                qwen4_gdn_delta_rule_1tok_f32(
                    qp, kp, vp, dp, bp, sp, sop, yp, heads as c_int, kd as c_int, vd as c_int, stream_ptr(&stream),
                )
            };
            check_cuda(rc, "qwen4_gdn_delta_rule_1tok")?;
        }
        let y = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: y_slice, device: dev.clone() }), (heads, 1, vd), BackpropOp::none(), false);
        let new_state = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: state_out_slice, device: dev }), (heads, kd, vd), BackpropOp::none(), false);
        return Ok((y, new_state));
    }

    // Chunkwise IEEE-FP32 path for T > 1.
    let chunk_size = tokens.next_power_of_two().min(64);
    let blocks = tokens.div_ceil(chunk_size);
    ensure!(
        i32::try_from(tokens).is_ok()
            && i32::try_from(blocks).is_ok()
            && i32::try_from(heads.saturating_mul(blocks)).is_ok(),
        "gdn_delta_rule dims overflow"
    );

    let hb_ck = heads * blocks * chunk_size * kd;
    let hb_cv = heads * blocks * chunk_size * vd;
    let hb_c = heads * blocks * chunk_size;
    let hb = heads * blocks;

    let mut q_pad_s = alloc_slice(&dev, DType::F32, hb_ck)?;
    let mut k_pad_s = alloc_slice(&dev, DType::F32, hb_ck)?;
    let mut q_dec_s = alloc_slice(&dev, DType::F32, hb_ck)?;
    let mut k_dec_s = alloc_slice(&dev, DType::F32, hb_ck)?;
    let mut k_beta_s = alloc_slice(&dev, DType::F32, hb_ck)?;
    let mut k_beta_surv_s = alloc_slice(&dev, DType::F32, hb_ck)?;
    let mut v_beta_s = alloc_slice(&dev, DType::F32, hb_cv)?;
    let mut total_s = alloc_slice(&dev, DType::F32, hb_c)?;
    let mut block_decay_s = alloc_slice(&dev, DType::F32, hb)?;

    {
        let (qp, _g0) = storage_const_ptr(qc, ql, &stream, DType::F32)?;
        let (kp, _g1) = storage_const_ptr(kc, kl, &stream, DType::F32)?;
        let (vp, _g2) = storage_const_ptr(vc, vl, &stream, DType::F32)?;
        let (dp, _g3) = storage_const_ptr(dc, dl, &stream, DType::F32)?;
        let (bp, _g4) = storage_const_ptr(bc, bl, &stream, DType::F32)?;
        let (p0, _o0) = slice_mut_ptr(&mut q_pad_s, &stream);
        let (p1, _o1) = slice_mut_ptr(&mut k_pad_s, &stream);
        let (p2, _o2) = slice_mut_ptr(&mut q_dec_s, &stream);
        let (p3, _o3) = slice_mut_ptr(&mut k_dec_s, &stream);
        let (p4, _o4) = slice_mut_ptr(&mut k_beta_s, &stream);
        let (p5, _o5) = slice_mut_ptr(&mut k_beta_surv_s, &stream);
        let (p6, _o6) = slice_mut_ptr(&mut v_beta_s, &stream);
        let (p7, _o7) = slice_mut_ptr(&mut total_s, &stream);
        let (p8, _o8) = slice_mut_ptr(&mut block_decay_s, &stream);
        let rc = unsafe {
            qwen4_gdn_chunk_scale_f32(
                qp, kp, vp, dp, bp, p0, p1, p2, p3, p4, p5, p6, p7, p8,
                heads as c_int, tokens as c_int, blocks as c_int, chunk_size as c_int, kd as c_int, vd as c_int, stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_gdn_chunk_scale")?;
    }

    let mk4 = |slice, d3| Tensor::from_storage(Storage::Cuda(CudaStorage { slice, device: dev.clone() }), (heads, blocks, chunk_size, d3), BackpropOp::none(), false);
    let q_pad = mk4(q_pad_s, kd);
    let k_pad = mk4(k_pad_s, kd);
    let q_dec = mk4(q_dec_s, kd);
    let k_dec = mk4(k_dec_s, kd);
    let k_beta = mk4(k_beta_s, kd);
    let k_beta_surv = mk4(k_beta_surv_s, kd);
    let v_beta = mk4(v_beta_s, vd);
    let total = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: total_s, device: dev.clone() }), (heads, blocks, chunk_size), BackpropOp::none(), false);
    let block_decay = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: block_decay_s, device: dev.clone() }), (heads, blocks), BackpropOp::none(), false);

    // 2 cuBLAS IEEE-FP32 batched GEMMs: raw_lower = k_beta @ k_pad^T, raw_within = q_pad @ k_pad^T.
    let kt = k_pad.transpose(2, 3)?;
    let raw_lower = k_beta.matmul(&kt)?;
    let raw_within = q_pad.matmul(&kt)?;
    drop((q_pad, k_pad, k_beta, kt));

    // Causal decay mask + exact SMEM forward substitution inv = (I + lower)^{-1}.
    let mut inv_s = alloc_slice(&dev, DType::F32, hb * chunk_size * chunk_size)?;
    let mut within_s = alloc_slice(&dev, DType::F32, hb * chunk_size * chunk_size)?;
    {
        let (rls, rll) = raw_lower.storage_and_layout();
        let (rws, rwl) = raw_within.storage_and_layout();
        let (ts, tl) = total.storage_and_layout();
        let (Storage::Cuda(rlc), Storage::Cuda(rwc), Storage::Cuda(tc)) = (&*rls, &*rws, &*ts) else {
            unreachable!()
        };
        let (rlp, _g0) = storage_const_ptr(rlc, rll, &stream, DType::F32)?;
        let (rwp, _g1) = storage_const_ptr(rwc, rwl, &stream, DType::F32)?;
        let (tp, _g2) = storage_const_ptr(tc, tl, &stream, DType::F32)?;
        let (ip, _o0) = slice_mut_ptr(&mut inv_s, &stream);
        let (wp, _o1) = slice_mut_ptr(&mut within_s, &stream);
        let rc = unsafe {
            qwen4_gdn_chunk_mask_and_inv_f32(
                rlp, rwp, tp, ip, wp, heads as c_int, blocks as c_int, chunk_size as c_int, stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_gdn_chunk_mask_and_inv")?;
    }
    drop((raw_lower, raw_within, total));

    let inv = mk4(inv_s, chunk_size);
    let within = mk4(within_s, chunk_size);

    // 2 cuBLAS IEEE-FP32 batched GEMMs: new_v = inv @ v_beta, reads = inv @ k_beta_surv.
    let new_v = inv.matmul(&v_beta)?;
    let reads = inv.matmul(&k_beta_surv)?;
    drop((inv, v_beta, k_beta_surv));

    // Single on-chip chunk recurrence kernel over all blocks with S pinned in registers.
    let mut y_slice = alloc_slice(&dev, DType::F32, heads * tokens * vd)?;
    let mut state_out_slice = alloc_slice(&dev, DType::F32, heads * kd * vd)?;
    {
        let (nvs, nvl) = new_v.storage_and_layout();
        let (rds, rdl) = reads.storage_and_layout();
        let (qds, qdl) = q_dec.storage_and_layout();
        let (kds, kdl) = k_dec.storage_and_layout();
        let (wis, wil) = within.storage_and_layout();
        let (bds, bdl) = block_decay.storage_and_layout();
        let (
            Storage::Cuda(nvc),
            Storage::Cuda(rdc),
            Storage::Cuda(qdc),
            Storage::Cuda(kdc),
            Storage::Cuda(wic),
            Storage::Cuda(bdc),
        ) = (&*nvs, &*rds, &*qds, &*kds, &*wis, &*bds)
        else {
            unreachable!()
        };
        let (nvp, _g0) = storage_const_ptr(nvc, nvl, &stream, DType::F32)?;
        let (rdp, _g1) = storage_const_ptr(rdc, rdl, &stream, DType::F32)?;
        let (qdp, _g2) = storage_const_ptr(qdc, qdl, &stream, DType::F32)?;
        let (kdp, _g3) = storage_const_ptr(kdc, kdl, &stream, DType::F32)?;
        let (wip, _g4) = storage_const_ptr(wic, wil, &stream, DType::F32)?;
        let (bdp, _g5) = storage_const_ptr(bdc, bdl, &stream, DType::F32)?;
        let (sp, _g6) = storage_const_ptr(sc, sl, &stream, DType::F32)?;
        let (sop, _o0) = slice_mut_ptr(&mut state_out_slice, &stream);
        let (yp, _o1) = slice_mut_ptr(&mut y_slice, &stream);
        let rc = unsafe {
            qwen4_gdn_chunk_recurrence_f32(
                nvp, rdp, qdp, kdp, wip, bdp, sp, sop, yp,
                heads as c_int, tokens as c_int, blocks as c_int, chunk_size as c_int, kd as c_int, vd as c_int, stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_gdn_chunk_recurrence")?;
    }

    let y = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: y_slice, device: dev.clone() }), (heads, tokens, vd), BackpropOp::none(), false);
    let new_state = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: state_out_slice, device: dev }), (heads, kd, vd), BackpropOp::none(), false);
    Ok((y, new_state))
}

// ---------------------------------------------------------------- In-place CudaState ops & Sparse Attention (Stage P2.5)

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
            q_bytes: dev.alloc_zeros::<u8>(64 * 1024)?,
            sq_f32: dev.alloc_zeros::<f32>(4096)?,
            scores_f32: dev.alloc_zeros::<f32>(8192)?,
            sel_i32: dev.alloc_zeros::<c_int>(1024)?,
            partial_lse: dev.alloc_zeros::<f32>(64 * 32)?,
            partial_out: dev.alloc_zeros::<f32>(64 * 32 * 256)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        dev: &CudaDevice,
        q_bytes: usize,
        sq_elems: usize,
        scores_elems: usize,
        sel_elems: usize,
        lse_elems: usize,
        part_out_elems: usize,
    ) -> Result<()> {
        if self.q_bytes.len() < q_bytes {
            self.q_bytes = dev.alloc_zeros::<u8>(q_bytes)?;
        }
        if self.sq_f32.len() < sq_elems {
            self.sq_f32 = dev.alloc_zeros::<f32>(sq_elems)?;
        }
        if self.scores_f32.len() < scores_elems {
            self.scores_f32 = dev.alloc_zeros::<f32>(scores_elems)?;
        }
        if self.sel_i32.len() < sel_elems {
            self.sel_i32 = dev.alloc_zeros::<c_int>(sel_elems)?;
        }
        if self.partial_lse.len() < lse_elems {
            self.partial_lse = dev.alloc_zeros::<f32>(lse_elems)?;
        }
        if self.partial_out.len() < part_out_elems {
            self.partial_out = dev.alloc_zeros::<f32>(part_out_elems)?;
        }
        Ok(())
    }
}

type AttnScratchPool = Mutex<HashMap<(DeviceId, ThreadId), Arc<Mutex<AttnScratch>>>>;

static ATTN_SCRATCH: OnceLock<AttnScratchPool> = OnceLock::new();

fn get_attn_scratch(dev: &CudaDevice) -> Result<Arc<Mutex<AttnScratch>>> {
    let pool = ATTN_SCRATCH.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard_map = pool.lock().unwrap_or_else(|e| e.into_inner());
    let entry = match guard_map.entry((dev.id(), std::thread::current().id())) {
        std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
        std::collections::hash_map::Entry::Vacant(e) => e.insert(Arc::new(Mutex::new(AttnScratch::new(dev)?))).clone(),
    };
    Ok(entry)
}

/// In-place Layer-1 Ngram update operating directly on `CudaState::active_buf`.
#[allow(clippy::too_many_arguments)]
pub fn ngram_fused_state(
    x: &Tensor,
    k_raw: &Tensor,
    val: &Tensor,
    key_scale: &Tensor,
    query_scale: &Tensor,
    conv_scale: &Tensor,
    conv_w: &Tensor,
    state: &mut state::CudaState,
    streams: usize,
    dilation: usize,
    eps: f64,
) -> Result<Tensor> {
    let x = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
    let k_raw = if k_raw.is_contiguous() { k_raw.clone() } else { k_raw.contiguous()? };
    let val = if val.is_contiguous() { val.clone() } else { val.contiguous()? };
    let key_scale = if key_scale.is_contiguous() { key_scale.clone() } else { key_scale.contiguous()? };
    let query_scale = if query_scale.is_contiguous() { query_scale.clone() } else { query_scale.contiguous()? };
    let conv_scale = if conv_scale.is_contiguous() { conv_scale.clone() } else { conv_scale.contiguous()? };
    let conv_w = if conv_w.is_contiguous() { conv_w.clone() } else { conv_w.contiguous()? };

    let dtype = x.dtype();
    let (tokens, wide) = x.dims2()?;
    let hidden = wide / streams;
    let (kernel_size, _) = conv_w.dims2()?;
    let keep = (kernel_size - 1) * dilation;
    let past_off = state.layout.ngram_conv_offset.ok_or_else(|| anyhow::anyhow!("CudaState has no ngram_conv slot"))?;
    let past_bytes = state.layout.ngram_conv_bytes;
    ensure!(
        dtype == state.layout.dtype && i32::try_from(tokens.saturating_add(keep)).is_ok(),
        "ngram_fused_state dtype/dim mismatch"
    );
    if tokens == 0 {
        return Ok(x);
    }

    let (xs, xl) = x.storage_and_layout();
    let (ks, kl) = k_raw.storage_and_layout();
    let (vs, vl) = val.storage_and_layout();
    let (kss, ksl) = key_scale.storage_and_layout();
    let (qss, qsl) = query_scale.storage_and_layout();
    let (css, csl) = conv_scale.storage_and_layout();
    let (cws, cwl) = conv_w.storage_and_layout();
    let (
        Storage::Cuda(xc),
        Storage::Cuda(kc),
        Storage::Cuda(vc),
        Storage::Cuda(ksc),
        Storage::Cuda(qsc),
        Storage::Cuda(csc),
        Storage::Cuda(cwc),
    ) = (&*xs, &*ks, &*vs, &*kss, &*qss, &*css, &*cws)
    else {
        bail!("ngram_fused_state requires CUDA tensors");
    };
    let dev = state.dev.clone();
    ensure!(
        dev.same_device(&xc.device)
            && dev.same_device(&kc.device)
            && dev.same_device(&vc.device)
            && dev.same_device(&ksc.device)
            && dev.same_device(&qsc.device)
            && dev.same_device(&csc.device)
            && dev.same_device(&cwc.device),
        "ngram_fused_state tensors on different devices"
    );
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, tokens * wide)?;
    let scratch_arc = get_mix_scratch(&dev)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    scratch.ensure_ngram(&dev, (tokens * wide * dtype.size_in_bytes()).max(16))?;
    if keep > 0 {
        scratch.ensure_ngram_past(&dev, past_bytes.max(16))?;
    }

    {
        let (xp, _g0) = storage_const_ptr(xc, xl, &stream, dtype)?;
        let (kp, _g1) = storage_const_ptr(kc, kl, &stream, dtype)?;
        let (vp, _g2) = storage_const_ptr(vc, vl, &stream, dtype)?;
        let (ksp, _g3) = storage_const_ptr(ksc, ksl, &stream, DType::F32)?;
        let (qsp, _g4) = storage_const_ptr(qsc, qsl, &stream, DType::F32)?;
        let (csp, _g5) = storage_const_ptr(csc, csl, &stream, DType::F32)?;
        let (cwp, _g6) = storage_const_ptr(cwc, cwl, &stream, dtype)?;
        let (sg_p, _g7) = scratch.ngram_gated_bytes.device_ptr_mut(&stream);
        let (sc_p, _g8) = scratch.ngram_cin_bytes.device_ptr_mut(&stream);
        let (pt_p, _g9) = scratch.ngram_past_tmp_bytes.device_ptr_mut(&stream);
        let (act_base, _ga) = state.active_buf.device_ptr_mut(&stream);
        let past_ptr = if keep > 0 { (act_base + past_off as u64) as *mut c_void } else { std::ptr::null_mut() };
        let past_out_ptr = if keep > 0 { pt_p as *mut c_void } else { std::ptr::null_mut() };
        let (op, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let raw_stream = stream_ptr(&stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_ngram_f32(
                    xp, kp, vp, ksp, qsp, csp, past_ptr as *const c_void, cwp,
                    sg_p as *mut c_void, sc_p as *mut c_void, op, past_out_ptr,
                    tokens as c_int, hidden as c_int, streams as c_int, kernel_size as c_int, dilation as c_int, eps as f32, raw_stream,
                ),
                DType::BF16 => qwen4_ngram_bf16(
                    xp, kp, vp, ksp, qsp, csp, past_ptr as *const c_void, cwp,
                    sg_p as *mut c_void, sc_p as *mut c_void, op, past_out_ptr,
                    tokens as c_int, hidden as c_int, streams as c_int, kernel_size as c_int, dilation as c_int, eps as f32, raw_stream,
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_ngram_state")?;
        if keep > 0 {
            memcpy_d2d_async(past_ptr, past_out_ptr as *const c_void, past_bytes, raw_stream)?;
        }
    }

    drop(scratch_guard);
    Ok(Tensor::from_storage(Storage::Cuda(CudaStorage { slice: out_slice, device: dev }), (tokens, wide), BackpropOp::none(), false))
}

/// Zero-state-allocation in-place `T = 1` GDN decode step directly on `CudaState::active_buf`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_decode_step_state(
    proj: &Tensor,
    conv_w: &Tensor,
    decay_w: &Tensor,
    dt_bias: &Tensor,
    norm_w: &Tensor,
    state: &mut state::CudaState,
    rec_idx: usize,
    key_heads: usize,
    heads: usize,
    kd: usize,
    vd: usize,
    eps: f64,
) -> Result<Tensor> {
    let proj = if proj.is_contiguous() { proj.clone() } else { proj.contiguous()? };
    let conv_w = if conv_w.is_contiguous() { conv_w.clone() } else { conv_w.contiguous()? };
    let decay_w = if decay_w.is_contiguous() { decay_w.clone() } else { decay_w.contiguous()? };
    let dt_bias = if dt_bias.is_contiguous() { dt_bias.clone() } else { dt_bias.contiguous()? };
    let norm_w = if norm_w.is_contiguous() { norm_w.clone() } else { norm_w.contiguous()? };

    let dtype = proj.dtype();
    let qkv_dim = 2 * key_heads * kd + heads * vd;
    let z_dim = heads * vd;
    let (kernel_size, _) = conv_w.dims2()?;
    let keep = kernel_size - 1;
    ensure!(dtype == state.layout.dtype && kd <= 128 && rec_idx < state.layout.num_rec, "gdn_decode_step_state mismatch");

    let (ps, pl) = proj.storage_and_layout();
    let (cws, cwl) = conv_w.storage_and_layout();
    let (ds, dl) = decay_w.storage_and_layout();
    let (bs, bl) = dt_bias.storage_and_layout();
    let (ns, nl) = norm_w.storage_and_layout();
    let (Storage::Cuda(pc), Storage::Cuda(cwc), Storage::Cuda(dc), Storage::Cuda(bc), Storage::Cuda(nc)) =
        (&*ps, &*cws, &*ds, &*bs, &*ns)
    else {
        bail!("gdn_decode_step_state requires CUDA tensors");
    };
    let dev = state.dev.clone();
    ensure!(
        dev.same_device(&pc.device)
            && dev.same_device(&cwc.device)
            && dev.same_device(&dc.device)
            && dev.same_device(&bc.device)
            && dev.same_device(&nc.device),
        "gdn_decode_step_state tensors on different devices"
    );
    set_device(&dev)?;

    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, z_dim)?;
    let scratch_arc = get_gdn_scratch(&dev)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    scratch.ensure_mixed(&dev, qkv_dim)?;
    scratch.ensure_y(&dev, z_dim)?;

    let mem_off = state.layout.rec_mem_offsets[rec_idx];
    let conv_off = state.layout.rec_conv_offsets[rec_idx];

    {
        let (pp, _g0) = storage_const_ptr(pc, pl, &stream, dtype)?;
        let (cwp, _g1) = storage_const_ptr(cwc, cwl, &stream, dtype)?;
        let (dp, _g2) = storage_const_ptr(dc, dl, &stream, DType::F32)?;
        let (bp, _g3) = storage_const_ptr(bc, bl, &stream, DType::F32)?;
        let (np, _g4) = storage_const_ptr(nc, nl, &stream, DType::F32)?;
        let (sm_p, _g5) = scratch.mixed_f32.device_ptr_mut(&stream);
        let (sy_p, _g6) = scratch.y_f32.device_ptr_mut(&stream);
        let (op, _g7) = slice_mut_ptr(&mut out_slice, &stream);
        let (act_base, _ga) = state.active_buf.device_ptr_mut(&stream);
        let mem_ptr = (act_base + mem_off as u64) as *mut c_void;
        let conv_ptr = if keep > 0 { (act_base + conv_off as u64) as *mut c_void } else { std::ptr::null_mut() };
        let raw_stream = stream_ptr(&stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_gdn_decode_step_f32(
                    pp, conv_ptr as *const c_void, cwp, mem_ptr as *const c_void, dp, bp, np,
                    sm_p as *mut f32, sy_p as *mut f32, op, mem_ptr, conv_ptr,
                    key_heads as c_int, heads as c_int, kd as c_int, vd as c_int, kernel_size as c_int, eps as f32, raw_stream,
                ),
                DType::BF16 => qwen4_gdn_decode_step_bf16(
                    pp, conv_ptr as *const c_void, cwp, mem_ptr as *const c_void, dp, bp, np,
                    sm_p as *mut f32, sy_p as *mut f32, op, mem_ptr, conv_ptr,
                    key_heads as c_int, heads as c_int, kd as c_int, vd as c_int, kernel_size as c_int, eps as f32, raw_stream,
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_gdn_decode_step_state")?;
    }

    drop(scratch_guard);
    Ok(Tensor::from_storage(Storage::Cuda(CudaStorage { slice: out_slice, device: dev }), (1, z_dim), BackpropOp::none(), false))
}

/// In-place `T > 1` GDN prefill operating directly on `CudaState::active_buf`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill_state(
    proj: &Tensor,
    conv_w: &Tensor,
    decay_w: &Tensor,
    dt_bias: &Tensor,
    norm_w: &Tensor,
    state: &mut state::CudaState,
    rec_idx: usize,
    key_heads: usize,
    heads: usize,
    kd: usize,
    vd: usize,
    eps: f64,
) -> Result<Tensor> {
    let proj = if proj.is_contiguous() { proj.clone() } else { proj.contiguous()? };
    let conv_w = if conv_w.is_contiguous() { conv_w.clone() } else { conv_w.contiguous()? };
    let decay_w = if decay_w.is_contiguous() { decay_w.clone() } else { decay_w.contiguous()? };
    let dt_bias = if dt_bias.is_contiguous() { dt_bias.clone() } else { dt_bias.contiguous()? };
    let norm_w = if norm_w.is_contiguous() { norm_w.clone() } else { norm_w.contiguous()? };

    let dtype = proj.dtype();
    let (tokens, _) = proj.dims2()?;
    let qkv_dim = 2 * key_heads * kd + heads * vd;
    let (kernel_size, _) = conv_w.dims2()?;
    let keep = kernel_size - 1;
    let conv_bytes = state.layout.rec_conv_bytes;
    ensure!(
        dtype == state.layout.dtype
            && tokens > 1
            && kd <= 128
            && heads <= 65535
            && tokens.div_ceil(16) <= 65535
            && rec_idx < state.layout.num_rec,
        "gdn_prefill_state mismatch"
    );
    let mem_off = state.layout.rec_mem_offsets[rec_idx];
    let conv_off = state.layout.rec_conv_offsets[rec_idx];

    let dev = state.dev.clone();
    set_device(&dev)?;
    let stream = dev.cuda_stream();

    // 1. Prefill prep (conv1d + SiLU + L2-norm Q/K + V + decay + beta) + race-free conv past update.
    let mut q_slice = alloc_slice(&dev, DType::F32, heads * tokens * kd)?;
    let mut k_slice = alloc_slice(&dev, DType::F32, heads * tokens * kd)?;
    let mut v_slice = alloc_slice(&dev, DType::F32, heads * tokens * vd)?;
    let mut dec_slice = alloc_slice(&dev, DType::F32, heads * tokens)?;
    let mut beta_slice = alloc_slice(&dev, DType::F32, heads * tokens)?;

    let scratch_arc = get_gdn_scratch(&dev)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    scratch.ensure_mixed(&dev, tokens * qkv_dim)?;
    if keep > 0 {
        scratch.ensure_past_tmp(&dev, conv_bytes.max(16))?;
    }

    {
        let (ps, pl) = proj.storage_and_layout();
        let (cws, cwl) = conv_w.storage_and_layout();
        let (ds, dl) = decay_w.storage_and_layout();
        let (bs, bl) = dt_bias.storage_and_layout();
        let (Storage::Cuda(pc), Storage::Cuda(cwc), Storage::Cuda(dc), Storage::Cuda(bc)) = (&*ps, &*cws, &*ds, &*bs) else {
            bail!("gdn_prefill_state requires CUDA tensors");
        };
        ensure!(
            dev.same_device(&pc.device)
                && dev.same_device(&cwc.device)
                && dev.same_device(&dc.device)
                && dev.same_device(&bc.device),
            "gdn_prefill_state tensors on different devices"
        );
        let (pp, _g0) = storage_const_ptr(pc, pl, &stream, dtype)?;
        let (cwp, _g1) = storage_const_ptr(cwc, cwl, &stream, dtype)?;
        let (dp, _g2) = storage_const_ptr(dc, dl, &stream, DType::F32)?;
        let (bp, _g3) = storage_const_ptr(bc, bl, &stream, DType::F32)?;
        let (sm_p, _g4) = scratch.mixed_f32.device_ptr_mut(&stream);
        let (pt_p, _g5) = scratch.past_tmp_bytes.device_ptr_mut(&stream);
        let (qp, _g6) = slice_mut_ptr(&mut q_slice, &stream);
        let (kp, _g7) = slice_mut_ptr(&mut k_slice, &stream);
        let (vp, _g8) = slice_mut_ptr(&mut v_slice, &stream);
        let (decp, _g9) = slice_mut_ptr(&mut dec_slice, &stream);
        let (betap, _g10) = slice_mut_ptr(&mut beta_slice, &stream);
        let (act_base, _ga) = state.active_buf.device_ptr_mut(&stream);
        let conv_ptr = if keep > 0 { (act_base + conv_off as u64) as *mut c_void } else { std::ptr::null_mut() };
        let past_out_ptr = if keep > 0 { pt_p as *mut c_void } else { std::ptr::null_mut() };
        let raw_stream = stream_ptr(&stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_gdn_prefill_prep_f32(
                    pp, conv_ptr as *const c_void, cwp, dp, bp, sm_p as *mut f32,
                    qp, kp, vp, decp, betap, past_out_ptr,
                    tokens as c_int, key_heads as c_int, heads as c_int, kd as c_int, vd as c_int, kernel_size as c_int, raw_stream,
                ),
                DType::BF16 => qwen4_gdn_prefill_prep_bf16(
                    pp, conv_ptr as *const c_void, cwp, dp, bp, sm_p as *mut f32,
                    qp, kp, vp, decp, betap, past_out_ptr,
                    tokens as c_int, key_heads as c_int, heads as c_int, kd as c_int, vd as c_int, kernel_size as c_int, raw_stream,
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_gdn_prefill_prep_state")?;
        if keep > 0 {
            memcpy_d2d_async(conv_ptr, past_out_ptr as *const c_void, conv_bytes, raw_stream)?;
        }
    }
    drop(scratch_guard);

    // 2. Chunkwise IEEE-FP32 WY + on-chip recurrence updating `active_buf + mem_off` directly in-place!
    let chunk_size = tokens.next_power_of_two().min(64);
    let blocks = tokens.div_ceil(chunk_size);
    ensure!(
        i32::try_from(tokens).is_ok()
            && i32::try_from(blocks).is_ok()
            && i32::try_from(heads.saturating_mul(blocks)).is_ok(),
        "gdn_prefill_state dims overflow"
    );

    let hb_ck = heads * blocks * chunk_size * kd;
    let hb_cv = heads * blocks * chunk_size * vd;
    let hb_c = heads * blocks * chunk_size;
    let hb = heads * blocks;

    let mut q_pad_s = alloc_slice(&dev, DType::F32, hb_ck)?;
    let mut k_pad_s = alloc_slice(&dev, DType::F32, hb_ck)?;
    let mut q_dec_s = alloc_slice(&dev, DType::F32, hb_ck)?;
    let mut k_dec_s = alloc_slice(&dev, DType::F32, hb_ck)?;
    let mut k_beta_s = alloc_slice(&dev, DType::F32, hb_ck)?;
    let mut k_beta_surv_s = alloc_slice(&dev, DType::F32, hb_ck)?;
    let mut v_beta_s = alloc_slice(&dev, DType::F32, hb_cv)?;
    let mut total_s = alloc_slice(&dev, DType::F32, hb_c)?;
    let mut block_decay_s = alloc_slice(&dev, DType::F32, hb)?;
    {
        let (qp, _g0) = slice_mut_ptr(&mut q_slice, &stream);
        let (kp, _g1) = slice_mut_ptr(&mut k_slice, &stream);
        let (vp, _g2) = slice_mut_ptr(&mut v_slice, &stream);
        let (dp, _g3) = slice_mut_ptr(&mut dec_slice, &stream);
        let (bp, _g4) = slice_mut_ptr(&mut beta_slice, &stream);
        let (p0, _o0) = slice_mut_ptr(&mut q_pad_s, &stream);
        let (p1, _o1) = slice_mut_ptr(&mut k_pad_s, &stream);
        let (p2, _o2) = slice_mut_ptr(&mut q_dec_s, &stream);
        let (p3, _o3) = slice_mut_ptr(&mut k_dec_s, &stream);
        let (p4, _o4) = slice_mut_ptr(&mut k_beta_s, &stream);
        let (p5, _o5) = slice_mut_ptr(&mut k_beta_surv_s, &stream);
        let (p6, _o6) = slice_mut_ptr(&mut v_beta_s, &stream);
        let (p7, _o7) = slice_mut_ptr(&mut total_s, &stream);
        let (p8, _o8) = slice_mut_ptr(&mut block_decay_s, &stream);
        let rc = unsafe {
            qwen4_gdn_chunk_scale_f32(
                qp as *const c_void, kp as *const c_void, vp as *const c_void, dp as *const c_void, bp as *const c_void,
                p0, p1, p2, p3, p4, p5, p6, p7, p8,
                heads as c_int, tokens as c_int, blocks as c_int, chunk_size as c_int, kd as c_int, vd as c_int, stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_gdn_chunk_scale_state")?;
    }
    drop((q_slice, k_slice, v_slice, dec_slice, beta_slice));

    let mk4 = |slice, d3| Tensor::from_storage(Storage::Cuda(CudaStorage { slice, device: dev.clone() }), (heads, blocks, chunk_size, d3), BackpropOp::none(), false);
    let q_pad = mk4(q_pad_s, kd);
    let k_pad = mk4(k_pad_s, kd);
    let q_dec = mk4(q_dec_s, kd);
    let k_dec = mk4(k_dec_s, kd);
    let k_beta = mk4(k_beta_s, kd);
    let k_beta_surv = mk4(k_beta_surv_s, kd);
    let v_beta = mk4(v_beta_s, vd);
    let total = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: total_s, device: dev.clone() }), (heads, blocks, chunk_size), BackpropOp::none(), false);
    let block_decay = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: block_decay_s, device: dev.clone() }), (heads, blocks), BackpropOp::none(), false);

    let kt = k_pad.transpose(2, 3)?;
    let raw_lower = k_beta.matmul(&kt)?;
    let raw_within = q_pad.matmul(&kt)?;
    drop((q_pad, k_pad, k_beta, kt));

    let mut inv_s = alloc_slice(&dev, DType::F32, hb * chunk_size * chunk_size)?;
    let mut within_s = alloc_slice(&dev, DType::F32, hb * chunk_size * chunk_size)?;
    {
        let (rls, rll) = raw_lower.storage_and_layout();
        let (rws, rwl) = raw_within.storage_and_layout();
        let (ts, tl) = total.storage_and_layout();
        let (Storage::Cuda(rlc), Storage::Cuda(rwc), Storage::Cuda(tc)) = (&*rls, &*rws, &*ts) else { unreachable!() };
        let (rlp, _g0) = storage_const_ptr(rlc, rll, &stream, DType::F32)?;
        let (rwp, _g1) = storage_const_ptr(rwc, rwl, &stream, DType::F32)?;
        let (tp, _g2) = storage_const_ptr(tc, tl, &stream, DType::F32)?;
        let (ip, _o0) = slice_mut_ptr(&mut inv_s, &stream);
        let (wp, _o1) = slice_mut_ptr(&mut within_s, &stream);
        let rc = unsafe {
            qwen4_gdn_chunk_mask_and_inv_f32(rlp, rwp, tp, ip, wp, heads as c_int, blocks as c_int, chunk_size as c_int, stream_ptr(&stream))
        };
        check_cuda(rc, "qwen4_gdn_chunk_mask_and_inv_state")?;
    }
    drop((raw_lower, raw_within, total));

    let inv = mk4(inv_s, chunk_size);
    let within = mk4(within_s, chunk_size);
    let new_v = inv.matmul(&v_beta)?;
    let reads = inv.matmul(&k_beta_surv)?;
    drop((inv, v_beta, k_beta_surv));

    let mut y_slice = alloc_slice(&dev, DType::F32, heads * tokens * vd)?;
    {
        let (nvs, nvl) = new_v.storage_and_layout();
        let (rds, rdl) = reads.storage_and_layout();
        let (qds, qdl) = q_dec.storage_and_layout();
        let (kds, kdl) = k_dec.storage_and_layout();
        let (wis, wil) = within.storage_and_layout();
        let (bds, bdl) = block_decay.storage_and_layout();
        let (Storage::Cuda(nvc), Storage::Cuda(rdc), Storage::Cuda(qdc), Storage::Cuda(kdc), Storage::Cuda(wic), Storage::Cuda(bdc)) =
            (&*nvs, &*rds, &*qds, &*kds, &*wis, &*bds)
        else {
            unreachable!()
        };
        let (nvp, _g0) = storage_const_ptr(nvc, nvl, &stream, DType::F32)?;
        let (rdp, _g1) = storage_const_ptr(rdc, rdl, &stream, DType::F32)?;
        let (qdp, _g2) = storage_const_ptr(qdc, qdl, &stream, DType::F32)?;
        let (kdp, _g3) = storage_const_ptr(kdc, kdl, &stream, DType::F32)?;
        let (wip, _g4) = storage_const_ptr(wic, wil, &stream, DType::F32)?;
        let (bdp, _g5) = storage_const_ptr(bdc, bdl, &stream, DType::F32)?;
        let (act_base, _ga) = state.active_buf.device_ptr_mut(&stream);
        let mem_ptr = (act_base + mem_off as u64) as *mut c_void;
        let (yp, _o1) = slice_mut_ptr(&mut y_slice, &stream);
        let rc = unsafe {
            qwen4_gdn_chunk_recurrence_f32(
                nvp, rdp, qdp, kdp, wip, bdp, mem_ptr as *const c_void, mem_ptr, yp,
                heads as c_int, tokens as c_int, blocks as c_int, chunk_size as c_int, kd as c_int, vd as c_int, stream_ptr(&stream),
            )
        };
        check_cuda(rc, "qwen4_gdn_chunk_recurrence_state")?;
    }
    let y = Tensor::from_storage(Storage::Cuda(CudaStorage { slice: y_slice, device: dev }), (heads, tokens, vd), BackpropOp::none(), false);
    gdn_gated_rmsnorm(&y, &proj, &norm_w, qkv_dim, eps)
}

/// Fused Sparse Attention forward directly on `CudaState`'s static KV/index slabs and flat `tail` buffer.
/// Handles both `T = 1` (64-split Flash Decoding) and `T > 1` (GQA-shared SMEM FlashAttention), fusing `* sigmoid(gate)`.
#[allow(clippy::too_many_arguments)]
pub fn attn_forward_state(
    proj: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    q_scale: &Tensor,
    k_scale: &Tensor,
    sq_scale: &Tensor,
    sk_scale: &Tensor,
    state: &mut state::CudaState,
    attn_idx: usize,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    search_heads: usize,
    search_dim: usize,
    limit: usize,
    group: usize,
    eps: f64,
) -> Result<Tensor> {
    attn_forward_state_inner(
        proj, cos, sin, q_scale, k_scale, sq_scale, sk_scale,
        state, Some(attn_idx), heads, kv_heads, dim, search_heads, search_dim, limit, group, eps,
    )
}

/// Fused Sparse Attention forward on `CudaState`'s dedicated MTP 1-layer KV/index slab and `mtp_tail`.
#[allow(clippy::too_many_arguments)]
pub fn attn_forward_mtp_state(
    proj: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    q_scale: &Tensor,
    k_scale: &Tensor,
    sq_scale: &Tensor,
    sk_scale: &Tensor,
    state: &mut state::CudaState,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    search_heads: usize,
    search_dim: usize,
    limit: usize,
    group: usize,
    eps: f64,
) -> Result<Tensor> {
    attn_forward_state_inner(
        proj, cos, sin, q_scale, k_scale, sq_scale, sk_scale,
        state, None, heads, kv_heads, dim, search_heads, search_dim, limit, group, eps,
    )
}

#[allow(clippy::too_many_arguments)]
fn attn_forward_state_inner(
    proj: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    q_scale: &Tensor,
    k_scale: &Tensor,
    sq_scale: &Tensor,
    sk_scale: &Tensor,
    state: &mut state::CudaState,
    attn_idx: Option<usize>,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    search_heads: usize,
    search_dim: usize,
    limit: usize,
    group: usize,
    eps: f64,
) -> Result<Tensor> {
    let proj = if proj.is_contiguous() { proj.clone() } else { proj.contiguous()? };
    let cos = if cos.is_contiguous() { cos.clone() } else { cos.contiguous()? };
    let sin = if sin.is_contiguous() { sin.clone() } else { sin.contiguous()? };
    let q_scale = if q_scale.is_contiguous() { q_scale.clone() } else { q_scale.contiguous()? };
    let k_scale = if k_scale.is_contiguous() { k_scale.clone() } else { k_scale.contiguous()? };
    let sq_scale = if sq_scale.is_contiguous() { sq_scale.clone() } else { sq_scale.contiguous()? };
    let sk_scale = if sk_scale.is_contiguous() { sk_scale.clone() } else { sk_scale.contiguous()? };

    let dtype = proj.dtype();
    let (tokens, proj_cols) = proj.dims2()?;
    let rotary = cos.dim(1)?;
    let past_len = if attn_idx.is_some() { state.kv_len } else { state.mtp_kv_len };
    ensure!(past_len.saturating_add(tokens) <= state.layout.cap, "KV slab capacity {} exceeded (past={past_len} + {tokens})", state.layout.cap);
    let expected_proj_cols = heads * 2 * dim + 2 * kv_heads * dim + (search_heads + 1) * search_dim;
    ensure!(
        dtype == state.layout.dtype
            && cos.dtype() == dtype
            && sin.dtype() == dtype
            && cos.dims() == [tokens, rotary]
            && sin.dims() == [tokens, rotary]
            && q_scale.dtype() == DType::F32
            && k_scale.dtype() == DType::F32
            && sq_scale.dtype() == DType::F32
            && sk_scale.dtype() == DType::F32
            && q_scale.elem_count() == dim
            && k_scale.elem_count() == dim
            && sq_scale.elem_count() == search_dim
            && sk_scale.elem_count() == search_dim
            && proj_cols == expected_proj_cols
            && tokens > 0
            && dim > 0
            && dim <= 256
            && search_dim > 0
            && search_dim <= 256
            && rotary.is_multiple_of(2)
            && rotary <= dim
            && rotary <= search_dim
            && heads > 0
            && kv_heads > 0
            && group > 0
            && heads.is_multiple_of(kv_heads)
            && (heads / kv_heads) * 32 <= 1024
            && attn_idx.map_or(state.layout.has_mtp, |i| i < state.layout.num_attn)
            && limit.is_multiple_of(group)
            && (heads + kv_heads + search_heads) <= 65535
            && tokens <= 65535
            && i32::try_from(past_len.saturating_add(tokens)).is_ok(),
        "attn_forward_state dim/bounds check failed"
    );

    let (ps, pl) = proj.storage_and_layout();
    let (cs, cl) = cos.storage_and_layout();
    let (ss, sl) = sin.storage_and_layout();
    let (qss, qsl) = q_scale.storage_and_layout();
    let (kss, ksl) = k_scale.storage_and_layout();
    let (sqss, sqsl) = sq_scale.storage_and_layout();
    let (skss, sksl) = sk_scale.storage_and_layout();
    let (
        Storage::Cuda(pc),
        Storage::Cuda(cc),
        Storage::Cuda(sc),
        Storage::Cuda(qsc),
        Storage::Cuda(ksc),
        Storage::Cuda(sqsc),
        Storage::Cuda(sksc),
    ) = (&*ps, &*cs, &*ss, &*qss, &*kss, &*sqss, &*skss)
    else {
        bail!("attn_forward_state requires CUDA tensors");
    };
    let dev = state.dev.clone();
    ensure!(
        dev.same_device(&pc.device)
            && dev.same_device(&cc.device)
            && dev.same_device(&sc.device)
            && dev.same_device(&qsc.device)
            && dev.same_device(&ksc.device)
            && dev.same_device(&sqsc.device)
            && dev.same_device(&sksc.device),
        "attn_forward_state tensors on different devices"
    );
    set_device(&dev)?;
    let stream = dev.cuda_stream();

    let total_tokens = past_len + tokens;
    let complete_total = total_tokens / group;
    let max_groups = limit / group;

    let mut out_slice = alloc_slice(&dev, dtype, tokens * heads * dim)?;
    let scratch_arc = get_attn_scratch(&dev)?;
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
                &mut slabs.k_slab,
                &mut slabs.v_slab,
                &mut slabs.index_slab,
                (i * state.layout.kv_layer_bytes) as u64,
                (i * state.layout.index_layer_elems * 4) as u64,
            ),
            None => (
                slabs.mtp_k_slab.as_mut().ok_or_else(|| anyhow::anyhow!("missing mtp_k_slab"))?,
                slabs.mtp_v_slab.as_mut().ok_or_else(|| anyhow::anyhow!("missing mtp_v_slab"))?,
                slabs.mtp_index_slab.as_mut().ok_or_else(|| anyhow::anyhow!("missing mtp_index_slab"))?,
                0u64,
                0u64,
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
            match dtype {
                DType::F32 => qwen4_attn_prep_and_slab_update_f32(
                    pp, cp, sp, qsp, ksp, sqsp, sksp,
                    qp as *mut c_void, sqp as *mut f32, k_ptr, v_ptr, idx_ptr, tail_ptr,
                    tokens as c_int, past_len as c_int, heads as c_int, kv_heads as c_int, dim as c_int,
                    search_heads as c_int, search_dim as c_int, rotary as c_int, group as c_int, eps as f32, raw_stream,
                ),
                DType::BF16 => qwen4_attn_prep_and_slab_update_bf16(
                    pp, cp, sp, qsp, ksp, sqsp, sksp,
                    qp as *mut c_void, sqp as *mut f32, k_ptr, v_ptr, idx_ptr, tail_ptr,
                    tokens as c_int, past_len as c_int, heads as c_int, kv_heads as c_int, dim as c_int,
                    search_heads as c_int, search_dim as c_int, rotary as c_int, group as c_int, eps as f32, raw_stream,
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc1, "qwen4_attn_prep_and_slab_update")?;

        let rc2 = unsafe {
            match dtype {
                DType::F32 => qwen4_attn_sparse_forward_f32(
                    qp as *const c_void, k_ptr as *const c_void, v_ptr as *const c_void,
                    sqp as *const f32, idx_ptr as *const f32, pp,
                    scp as *mut f32, selp as *mut c_int, lsep as *mut f32, partp as *mut f32, op,
                    tokens as c_int, past_len as c_int, heads as c_int, kv_heads as c_int, dim as c_int,
                    search_heads as c_int, search_dim as c_int, limit as c_int, group as c_int, proj_cols as c_int,
                    0, 0, raw_stream,
                ),
                DType::BF16 => qwen4_attn_sparse_forward_bf16(
                    qp as *const c_void, k_ptr as *const c_void, v_ptr as *const c_void,
                    sqp as *const f32, idx_ptr as *const f32, pp,
                    scp as *mut f32, selp as *mut c_int, lsep as *mut f32, partp as *mut f32, op,
                    tokens as c_int, past_len as c_int, heads as c_int, kv_heads as c_int, dim as c_int,
                    search_heads as c_int, search_dim as c_int, limit as c_int, group as c_int, proj_cols as c_int,
                    0, 0, raw_stream,
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc2, "qwen4_attn_sparse_forward")?;
    }

    drop(slabs_guard);
    drop(scratch_guard);
    Ok(Tensor::from_storage(Storage::Cuda(CudaStorage { slice: out_slice, device: dev }), (tokens, heads * dim), BackpropOp::none(), false))
}

/// Standalone `CudaOps::sparse_attention` implementation taking `[heads, tokens, dim]` Q, `[total, kv_heads, dim]` K/V,
/// and precomputed `[tokens, complete]` FP32 scores.
pub fn sparse_attention_ops(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scores: &Tensor,
    limit: usize,
    group: usize,
) -> Result<Tensor> {
    let q = if q.is_contiguous() { q.clone() } else { q.contiguous()? };
    let k = if k.is_contiguous() { k.clone() } else { k.contiguous()? };
    let v = if v.is_contiguous() { v.clone() } else { v.contiguous()? };
    let scores = if scores.is_contiguous() { scores.clone() } else { scores.contiguous()? };

    let dtype = q.dtype();
    ensure!(
        matches!(dtype, DType::F32 | DType::BF16) && k.dtype() == dtype && v.dtype() == dtype && scores.dtype() == DType::F32,
        "sparse_attention_ops dtype mismatch"
    );
    let (heads, tokens, dim) = q.dims3()?;
    let (total, kv_heads, k_dim) = k.dims3()?;
    ensure!(
        v.dims() == [total, kv_heads, dim]
            && k_dim == dim
            && total >= tokens
            && tokens > 0
            && dim > 0
            && dim <= 256
            && kv_heads > 0
            && kv_heads <= 65535
            && group > 0
            && heads.is_multiple_of(kv_heads)
            && (heads / kv_heads) * 32 <= 1024
            && limit.is_multiple_of(group),
        "sparse_attention_ops shape mismatch"
    );
    let past_len = total - tokens;
    let complete_total = total / group;
    let max_groups = limit / group;
    let scores_nonempty = complete_total > max_groups;
    ensure!(
        !scores_nonempty || scores.dims() == [tokens, complete_total],
        "sparse_attention_ops scores shape mismatch: {:?} vs ({tokens}, {complete_total})",
        scores.dims()
    );

    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k.storage_and_layout();
    let (vs, vl) = v.storage_and_layout();
    let (Storage::Cuda(qc), Storage::Cuda(kc), Storage::Cuda(vc)) = (&*qs, &*ks, &*vs) else {
        bail!("sparse_attention_ops requires CUDA tensors");
    };
    let dev = qc.device.clone();
    ensure!(dev.same_device(&kc.device) && dev.same_device(&vc.device), "sparse_attention_ops tensors on different devices");
    set_device(&dev)?;
    let stream = dev.cuda_stream();

    let mut out_slice = alloc_slice(&dev, dtype, heads * tokens * dim)?;
    let scratch_arc = get_attn_scratch(&dev)?;
    let mut scratch_guard = scratch_arc.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = &mut *scratch_guard;
    scratch.ensure(
        &dev,
        16,
        16,
        (tokens * complete_total).max(16),
        (tokens * max_groups).max(16),
        (64 * heads).max(16),
        (64 * heads * dim).max(16),
    )?;

    let (sc_s, sc_l) = scores.storage_and_layout();
    {
        let (qp, _g0) = storage_const_ptr(qc, ql, &stream, dtype)?;
        let (kp, _g1) = storage_const_ptr(kc, kl, &stream, dtype)?;
        let (vp, _g2) = storage_const_ptr(vc, vl, &stream, dtype)?;
        let (scp, _gsc_opt) = if scores_nonempty {
            let Storage::Cuda(scc) = &*sc_s else { bail!("scores must be CUDA tensor"); };
            ensure!(dev.same_device(&scc.device), "sparse_attention_ops scores on different device");
            let (p, g) = storage_const_ptr(scc, sc_l, &stream, DType::F32)?;
            (p as *mut f32, Some(g))
        } else {
            (std::ptr::null_mut(), None)
        };
        let (selp, _gsel) = scratch.sel_i32.device_ptr_mut(&stream);
        let (lsep, _glse) = scratch.partial_lse.device_ptr_mut(&stream);
        let (partp, _gpart) = scratch.partial_out.device_ptr_mut(&stream);
        let (op, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let raw_stream = stream_ptr(&stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => qwen4_attn_sparse_forward_f32(
                    qp, kp, vp, std::ptr::null(), std::ptr::null(), std::ptr::null(),
                    scp, selp as *mut c_int, lsep as *mut f32, partp as *mut f32, op,
                    tokens as c_int, past_len as c_int, heads as c_int, kv_heads as c_int, dim as c_int,
                    0, 0, limit as c_int, group as c_int, 0,
                    1, 1, raw_stream,
                ),
                DType::BF16 => qwen4_attn_sparse_forward_bf16(
                    qp, kp, vp, std::ptr::null(), std::ptr::null(), std::ptr::null(),
                    scp, selp as *mut c_int, lsep as *mut f32, partp as *mut f32, op,
                    tokens as c_int, past_len as c_int, heads as c_int, kv_heads as c_int, dim as c_int,
                    0, 0, limit as c_int, group as c_int, 0,
                    1, 1, raw_stream,
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "qwen4_attn_sparse_forward_ops")?;
    }
    drop(scratch_guard);
    Ok(Tensor::from_storage(Storage::Cuda(CudaStorage { slice: out_slice, device: dev }), (heads, tokens, dim), BackpropOp::none(), false))
}

/// Direct GPU deterministic Radix Top-K helper for unit-testing exact ReLU-zero tie-breaking.
pub fn attn_indexer_topk(scores: &Tensor, past_len: usize, group: usize, max_groups: usize) -> Result<Vec<i32>> {
    let scores = if scores.is_contiguous() { scores.clone() } else { scores.contiguous()? };
    ensure!(scores.dtype() == DType::F32, "attn_indexer_topk expects F32");
    let (tokens, complete_stride) = scores.dims2()?;
    let (ss, sl) = scores.storage_and_layout();
    let Storage::Cuda(sc) = &*ss else { bail!("attn_indexer_topk requires CUDA tensor"); };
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

// ---------------------------------------------------------------- benchmark helpers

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
