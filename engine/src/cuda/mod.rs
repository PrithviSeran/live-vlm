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
