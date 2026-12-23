//! Zero-copy Rust FFI bridge to our custom CUDA kernels (`engine/cuda/*.cu`), sharing Candle's active
//! `CUstream` and `CudaDevice` context via `candle_core::cuda_backend::cudarc` (`0.19`).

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

fn stream_ptr(stream: &CudaStream) -> *mut c_void {
    stream.cu_stream() as *mut c_void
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
