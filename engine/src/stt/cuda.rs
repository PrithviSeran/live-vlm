//! Standalone CUDA FFI bridge for Kyutai STT fused kernels (`engine/cuda/stt.cu`) and
//! `SttLmCudaGraph` (`B ∈ {1, 2, 4, 8}` + chained multi-step silence flush with 1 pinned D2H sync).
//!
//! Kept exclusively in `engine/src/stt/cuda.rs` (zero edits to `engine/src/cuda/*`) while reusing
//! Candle's active `CUstream`, `crate::cuda::{check_cuda, set_device, stream_ptr, memcpy_h2d_async,
//! memcpy_d2h_sync, graph_launch}`, and `libqwen4_cuda.a` symbols (`qwen4_gemv_bf16`, `qwen4_rmsnorm_*`,
//! `qwen4_graph_*`, `qwen4_cuda_malloc_host`, `qwen4_cublas_*`).

use crate::cuda::{check_cuda, graph_launch, memcpy_d2h_sync, memcpy_h2d_async, set_device, stream_ptr};
use anyhow::{Result, bail, ensure};
use candle_core::backend::{BackendDevice, BackendStorage};
use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, SyncOnDrop};
use candle_core::op::BackpropOp;
use candle_core::{CudaDevice, CudaStorage, DType, Layout, Shape, Storage, Tensor};
use std::ffi::{c_int, c_void};

pub(crate) const STT_MAX_B: usize = 8;
pub(crate) const STT_MAX_CHAIN_STEPS: usize = 16;
const CUBLAS_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;

// ---------------------------------------------------------------- Shared C ABI Structs

#[repr(C)]
#[derive(Clone, Copy)]
struct SttConvBatchArgs {
    prev_in_ptrs: [u64; STT_MAX_B],
    prev_out_ptrs: [u64; STT_MAX_B],
    pad_modes: [u32; STT_MAX_B],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SttMimiRingArgs {
    k_ptrs: [u64; STT_MAX_B],
    v_ptrs: [u64; STT_MAX_B],
    start_pos: [u32; STT_MAX_B],
    start_offset: [i32; STT_MAX_B],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SttLmStepParams {
    valid_mask: u32,
    use_dev_text_tok: u32,
    out_step_idx: u32,
    codes_stride_bytes: u32,
    text_tok: [u32; STT_MAX_B],
    pos: [u32; STT_MAX_B],
    slot: [i32; STT_MAX_B],
    seq_len_after: [i32; STT_MAX_B],
    codes_ptrs: [u64; STT_MAX_B],
    next_codes_base: [u64; STT_MAX_B],
    k_cache_base: [u64; STT_MAX_B],
    v_cache_base: [u64; STT_MAX_B],
}

impl Default for SttLmStepParams {
    fn default() -> Self {
        Self {
            valid_mask: 0,
            use_dev_text_tok: 0,
            out_step_idx: 0,
            codes_stride_bytes: 0,
            text_tok: [0; STT_MAX_B],
            pos: [0; STT_MAX_B],
            slot: [0; STT_MAX_B],
            seq_len_after: [0; STT_MAX_B],
            codes_ptrs: [0; STT_MAX_B],
            next_codes_base: [0; STT_MAX_B],
            k_cache_base: [0; STT_MAX_B],
            v_cache_base: [0; STT_MAX_B],
        }
    }
}

// ---------------------------------------------------------------- Extern C Signatures

unsafe extern "C" {
    // Existing linked libqwen4_cuda.a symbols (signatures verified against engine/src/cuda/mod.rs & engine/cuda/*.cu)
    fn qwen4_gemv_bf16(
        x: *const c_void, w: *const c_void, y: *mut c_void,
        m: c_int, n: c_int, k: c_int, stream: *mut c_void,
    ) -> c_int;
    fn qwen4_rmsnorm_f32(
        x: *const c_void, scale: *const c_void, out: *mut c_void,
        rows: c_int, groups: c_int, size: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;
    fn qwen4_rmsnorm_bf16(
        x: *const c_void, scale: *const c_void, out: *mut c_void,
        rows: c_int, groups: c_int, size: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;
    fn qwen4_graph_add_inplace_f32(dst: *mut c_void, add: *const c_void, n: c_int, stream: *mut c_void) -> c_int;
    fn qwen4_graph_add_inplace_bf16(dst: *mut c_void, add: *const c_void, n: c_int, stream: *mut c_void) -> c_int;

    fn qwen4_graph_begin_capture(stream: *mut c_void) -> c_int;
    fn qwen4_graph_end_capture_and_instantiate(stream: *mut c_void, out_exec: *mut *mut c_void) -> c_int;
    fn qwen4_graph_abort_capture(stream: *mut c_void);
    fn qwen4_graph_destroy(exec: *mut c_void) -> c_int;

    fn qwen4_cuda_malloc_host(ptr: *mut *mut c_void, bytes: usize) -> c_int;
    fn qwen4_cuda_free_host(ptr: *mut c_void) -> c_int;
    fn qwen4_cuda_stream_create_nonblocking(out_stream: *mut *mut c_void) -> c_int;
    fn qwen4_cuda_stream_sync(stream: *mut c_void) -> c_int;
    fn qwen4_cuda_stream_destroy(stream: *mut c_void) -> c_int;

    fn qwen4_cublas_create(out_handle: *mut *mut c_void, workspace: *mut c_void, ws_bytes: usize, stream: *mut c_void) -> c_int;
    fn qwen4_cublas_set_stream(handle: *mut c_void, stream: *mut c_void) -> c_int;
    fn qwen4_cublas_destroy(handle: *mut c_void) -> c_int;
    fn qwen4_cublas_gemm(
        handle: *mut c_void, trans_w: c_int, x: *const c_void, w: *const c_void, y: *mut c_void,
        m: c_int, n: c_int, k: c_int, is_bf16: c_int,
    ) -> c_int;

    // Fused Mimi F32 kernels (engine/cuda/stt.cu)
    fn stt_conv_batch_cat_and_save_f32(
        args_ptr: *const c_void, xs: *const f32, in_buf: *mut f32,
        batch_b: c_int, channels: c_int, prev_len: c_int, xs_len: c_int, offset: c_int, rem: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn stt_mimi_bias_act_f32(
        conv_out: *const f32, bias: *const f32, residual: *const f32, out: *mut f32,
        batch_b: c_int, channels: c_int, length: c_int, apply_elu: c_int, stream: *mut c_void,
    ) -> c_int;
    fn stt_mimi_qkv_rope_ring_t2_f32(
        args_ptr: *const c_void, qkv: *const f32, inv_freq: *const f32, q_out: *mut f32,
        batch_b: c_int, t_len: c_int, heads: c_int, context: c_int, head_dim: c_int, stream: *mut c_void,
    ) -> c_int;
    fn stt_mimi_attn_ring_t2_f32(
        args_ptr: *const c_void, q: *const f32, out: *mut f32,
        batch_b: c_int, t_len: c_int, heads: c_int, context: c_int, head_dim: c_int, scale: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn stt_mimi_gelu_erf_inplace_f32(x: *mut f32, n: c_int, stream: *mut c_void) -> c_int;
    fn stt_mimi_gelu_ls_add_f32(
        xs: *const f32, y: *const f32, ls: *const f32, out: *mut f32,
        rows: c_int, d_model: c_int, apply_gelu: c_int, stream: *mut c_void,
    ) -> c_int;
    fn stt_mimi_ls_add_layernorm_f32(
        xs: *const f32, y: *const f32, ls: *const f32, ln_w: *const f32, ln_b: *const f32,
        xs_out: *mut f32, h_out: *mut f32, rows: c_int, d_model: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;
    fn stt_rvq32_encode_f32(
        first_in: *const f32, rest_in: *const f32, embeddings: *const f32, c2: *const f32,
        codes_out: *mut u32, n_items: c_int, n_q: c_int, cb_size: c_int, dim: c_int, stream: *mut c_void,
    ) -> c_int;

    // Graph-capturable batched STT LM kernels (engine/cuda/stt.cu)
    fn stt_silu_mul_batch_f32(
        gate_up: *const c_void, out: *mut c_void, batch_b: c_int, hidden: c_int, stream: *mut c_void,
    ) -> c_int;
    fn stt_silu_mul_batch_bf16(
        gate_up: *const c_void, out: *mut c_void, batch_b: c_int, hidden: c_int, stream: *mut c_void,
    ) -> c_int;
    fn stt_lm_embed_sum_graph_f32(
        params: *const c_void, dev_text_tok: *const u32, text_emb: *const c_void, audio_emb: *const c_void,
        out: *mut c_void, batch_b: c_int, text_vocab: c_int, n_q: c_int, audio_vocab: c_int, d_model: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn stt_lm_embed_sum_graph_bf16(
        params: *const c_void, dev_text_tok: *const u32, text_emb: *const c_void, audio_emb: *const c_void,
        out: *mut c_void, batch_b: c_int, text_vocab: c_int, n_q: c_int, audio_vocab: c_int, d_model: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn stt_lm_qkv_rope_ring_graph_f32(
        params: *const c_void, qkv: *const c_void, inv_freq: *const f32, q_out: *mut c_void,
        layer_idx: c_int, batch_b: c_int, heads: c_int, context: c_int, head_dim: c_int, stream: *mut c_void,
    ) -> c_int;
    fn stt_lm_qkv_rope_ring_graph_bf16(
        params: *const c_void, qkv: *const c_void, inv_freq: *const f32, q_out: *mut c_void,
        layer_idx: c_int, batch_b: c_int, heads: c_int, context: c_int, head_dim: c_int, stream: *mut c_void,
    ) -> c_int;
    fn stt_lm_attn_ring_f32(
        params: *const c_void, q: *const c_void, out: *mut c_void,
        layer_idx: c_int, batch_b: c_int, heads: c_int, context: c_int, head_dim: c_int, scale: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn stt_lm_attn_ring_bf16(
        params: *const c_void, q: *const c_void, out: *mut c_void,
        layer_idx: c_int, batch_b: c_int, heads: c_int, context: c_int, head_dim: c_int, scale: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn stt_lm_pack_out_graph_f32(
        params: *const c_void, logits: *const c_void, extra2: *const c_void, dev_text_tok: *mut u32,
        out_pairs: *mut f32, batch_b: c_int, vocab: c_int, extra_dim: c_int, stream: *mut c_void,
    ) -> c_int;
    fn stt_lm_pack_out_graph_bf16(
        params: *const c_void, logits: *const c_void, extra2: *const c_void, dev_text_tok: *mut u32,
        out_pairs: *mut f32, batch_b: c_int, vocab: c_int, extra_dim: c_int, stream: *mut c_void,
    ) -> c_int;
    fn stt_lm_advance_params(params: *mut c_void, batch_b: c_int, context: c_int, stream: *mut c_void) -> c_int;
}

// ---------------------------------------------------------------- Core Tensor / Pointer Helpers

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
        DType::U32 => CudaStorageSlice::U32(unsafe { dev.alloc(elems)? }),
        other => bail!("unsupported STT CUDA dtype {other:?}"),
    })
}

fn const_ptr<'a>(
    storage: &'a CudaStorage,
    layout: &Layout,
    stream: &'a candle_core::cuda_backend::cudarc::driver::CudaStream,
    expected: DType,
) -> Result<(*const c_void, SyncOnDrop<'a>)> {
    ensure!(layout.is_contiguous(), "STT CUDA kernel requires contiguous input");
    let (base, guard) = match (&storage.slice, expected) {
        (CudaStorageSlice::F32(s), DType::F32) => s.device_ptr(stream),
        (CudaStorageSlice::BF16(s), DType::BF16) => s.device_ptr(stream),
        (CudaStorageSlice::U32(s), DType::U32) => s.device_ptr(stream),
        _ => bail!("expected CUDA {expected:?}, got {:?}", storage.dtype()),
    };
    let byte_offset = layout.start_offset() * expected.size_in_bytes();
    Ok(((base as usize + byte_offset) as *const c_void, guard))
}

fn slice_mut_ptr<'a>(
    slice: &'a mut CudaStorageSlice,
    stream: &'a candle_core::cuda_backend::cudarc::driver::CudaStream,
) -> (*mut c_void, SyncOnDrop<'a>) {
    match slice {
        CudaStorageSlice::F32(s) => {
            let (p, g) = s.device_ptr_mut(stream);
            (p as *mut c_void, g)
        }
        CudaStorageSlice::BF16(s) => {
            let (p, g) = s.device_ptr_mut(stream);
            (p as *mut c_void, g)
        }
        CudaStorageSlice::U32(s) => {
            let (p, g) = s.device_ptr_mut(stream);
            (p as *mut c_void, g)
        }
        _ => unreachable!("alloc_slice only creates F32/BF16/U32"),
    }
}

fn tensor_dev_addr(t: &Tensor, expected: DType, dev: &CudaDevice) -> Result<u64> {
    ensure!(t.is_contiguous(), "CUDA graph tensor must be contiguous");
    let stream = dev.cuda_stream();
    let (s, l) = t.storage_and_layout();
    let c = as_cuda(&s, "tensor_dev_addr")?;
    ensure!(dev.same_device(&c.device), "tensor on wrong CUDA device");
    let (p, _g) = const_ptr(c, l, &stream, expected)?;
    Ok(p as u64)
}

fn pin_tensor(t: &Tensor, expected: DType, dev: &CudaDevice, keep: &mut Vec<Tensor>) -> Result<u64> {
    let t = contig(t)?;
    ensure!(t.dtype() == expected, "expected {expected:?}, got {:?}", t.dtype());
    let addr = tensor_dev_addr(&t, expected, dev)?;
    keep.push(t);
    Ok(addr)
}

fn check_cublas(code: c_int, ctx: &str) -> Result<()> {
    if code == 0 { Ok(()) } else { bail!("cuBLAS error in {ctx} (status {code})") }
}

// ---------------------------------------------------------------- RAII Graph & Pinned Handles

struct PinnedHostBuf(*mut u8);

impl PinnedHostBuf {
    fn new(bytes: usize, ctx: &str) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check_cuda(unsafe { qwen4_cuda_malloc_host(&mut raw, bytes) }, ctx)?;
        Ok(Self(raw as *mut u8))
    }

    fn as_ptr(&self) -> *mut u8 {
        self.0
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = qwen4_cuda_free_host(self.0 as *mut c_void);
            }
        }
    }
}

struct CudaRawStream(*mut c_void);

impl CudaRawStream {
    fn new_nonblocking() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check_cuda(unsafe { qwen4_cuda_stream_create_nonblocking(&mut raw) }, "cudaStreamCreateWithFlags")?;
        Ok(Self(raw))
    }

    fn raw(&self) -> *mut c_void {
        self.0
    }

    fn sync(&self, ctx: &str) -> Result<()> {
        check_cuda(unsafe { qwen4_cuda_stream_sync(self.0) }, ctx)
    }
}

impl Drop for CudaRawStream {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = qwen4_cuda_stream_sync(self.0);
                let _ = qwen4_cuda_stream_destroy(self.0);
            }
        }
    }
}

struct CudaGraphExec(*mut c_void);

impl CudaGraphExec {
    fn capture(stream: *mut c_void, name: &str, body: impl FnOnce() -> Result<()>) -> Result<Self> {
        check_cuda(unsafe { qwen4_graph_begin_capture(stream) }, &format!("begin_capture({name})"))?;
        if let Err(e) = body() {
            unsafe { qwen4_graph_abort_capture(stream) };
            return Err(e);
        }
        let mut exec = std::ptr::null_mut();
        check_cuda(
            unsafe { qwen4_graph_end_capture_and_instantiate(stream, &mut exec) },
            &format!("end_capture({name})"),
        )?;
        Ok(Self(exec))
    }

    fn launch(&self, stream: *mut c_void, ctx: &str) -> Result<()> {
        graph_launch(self.0, stream, ctx)
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = qwen4_graph_destroy(self.0);
            }
        }
    }
}

struct CublasHandle(*mut c_void);

impl CublasHandle {
    fn new(ws_addr: u64, ws_bytes: usize, stream: *mut c_void) -> Result<Self> {
        let mut handle = std::ptr::null_mut();
        check_cublas(
            unsafe { qwen4_cublas_create(&mut handle, ws_addr as *mut c_void, ws_bytes, stream) },
            "qwen4_cublas_create",
        )?;
        Ok(Self(handle))
    }

    fn set_stream(&self, stream: *mut c_void) -> Result<()> {
        check_cublas(unsafe { qwen4_cublas_set_stream(self.0, stream) }, "qwen4_cublas_set_stream")
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, trans_w: c_int, x: u64, w: u64, y: u64, m: usize, n: usize, k: usize, dtype: DType) -> Result<()> {
        let is_bf16 = c_int::from(dtype == DType::BF16);
        check_cublas(
            unsafe {
                qwen4_cublas_gemm(
                    self.0, trans_w, x as *const c_void, w as *const c_void, y as *mut c_void,
                    m as c_int, n as c_int, k as c_int, is_bf16,
                )
            },
            "qwen4_cublas_gemm",
        )
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = qwen4_cublas_destroy(self.0);
            }
        }
    }
}

// ---------------------------------------------------------------- Fused Mimi F32 Wrappers (B = 1..8)

/// Per-lane descriptors for `conv_batch_cat_and_save_f32`:
/// `(prev_in_opt, prev_out, pad_mode)` where `pad_mode` is `0` (copy `prev_in`), `1` (zero), or `2` (replicate).
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_batch_cat_and_save_f32(
    xs: &Tensor,
    in_buf: &Tensor,
    prev_ins: &[Option<&Tensor>],
    prev_outs: &[&Tensor],
    pad_modes: &[u32],
    prev_len: usize,
    offset: usize,
    rem: usize,
) -> Result<()> {
    let xs = contig(xs)?;
    let (batch_b, channels, xs_len) = xs.dims3()?;
    ensure!(
        batch_b > 0 && batch_b <= STT_MAX_B && prev_ins.len() == batch_b && prev_outs.len() == batch_b && pad_modes.len() == batch_b,
        "conv_batch_cat_and_save_f32 invalid batch_b {batch_b}"
    );
    ensure!(xs.dtype() == DType::F32 && in_buf.dtype() == DType::F32, "conv_batch_cat_and_save_f32 expects F32");
    ensure!(in_buf.is_contiguous() && in_buf.dims3()? == (batch_b, channels, prev_len + xs_len), "in_buf shape mismatch");

    let (xs_s, xs_l) = xs.storage_and_layout();
    let (ib_s, ib_l) = in_buf.storage_and_layout();
    let (xs_c, ib_c) = (as_cuda(&xs_s, "stt_conv_cat")?, as_cuda(&ib_s, "stt_conv_cat")?);
    let dev = xs_c.device.clone();
    check_same_device(&dev, &[ib_c], "stt_conv_cat")?;
    set_device(&dev)?;
    let stream = dev.cuda_stream();

    let mut args = SttConvBatchArgs {
        prev_in_ptrs: [0; STT_MAX_B],
        prev_out_ptrs: [0; STT_MAX_B],
        pad_modes: [1; STT_MAX_B],
    };
    for b in 0..batch_b {
        args.pad_modes[b] = pad_modes[b];
        if pad_modes[b] == 0 {
            let pin = prev_ins[b].ok_or_else(|| anyhow::anyhow!("missing prev_in for lane {b}"))?;
            ensure!(pin.is_contiguous() && pin.dims3()? == (1, channels, prev_len), "prev_in shape mismatch");
            args.prev_in_ptrs[b] = tensor_dev_addr(pin, DType::F32, &dev)?;
        }
        ensure!(prev_outs[b].is_contiguous() && prev_outs[b].dims3()? == (1, channels, rem), "prev_out shape mismatch");
        args.prev_out_ptrs[b] = tensor_dev_addr(prev_outs[b], DType::F32, &dev)?;
    }

    let (xp, _gx) = const_ptr(xs_c, xs_l, &stream, DType::F32)?;
    let (ip, _gi) = const_ptr(ib_c, ib_l, &stream, DType::F32)?;
    let rc = unsafe {
        stt_conv_batch_cat_and_save_f32(
            &args as *const SttConvBatchArgs as *const c_void,
            xp as *const f32,
            ip as *mut f32,
            batch_b as c_int,
            channels as c_int,
            prev_len as c_int,
            xs_len as c_int,
            offset as c_int,
            rem as c_int,
            stream_ptr(&stream),
        )
    };
    check_cuda(rc, "stt_conv_batch_cat_and_save_f32")
}

/// Fused `act(conv_out + bias) + residual` (`bias`, `residual` optional; `apply_elu` applies `elu(1.0)`).
pub(crate) fn mimi_bias_act_f32(
    conv_out: &Tensor,
    bias: Option<&Tensor>,
    residual: Option<&Tensor>,
    apply_elu: bool,
) -> Result<Tensor> {
    let conv_out = contig(conv_out)?;
    let (batch_b, channels, length) = conv_out.dims3()?;
    ensure!(conv_out.dtype() == DType::F32, "stt_mimi_bias_act_f32 expects F32");
    let bias = match bias {
        Some(b) => Some(contig(b)?),
        None => None,
    };
    let residual = match residual {
        Some(r) => {
            let r = contig(r)?;
            ensure!(r.dims3()? == (batch_b, channels, length) && r.dtype() == DType::F32, "residual shape/dtype mismatch");
            Some(r)
        }
        None => None,
    };

    let (cs, cl) = conv_out.storage_and_layout();
    let cc = as_cuda(&cs, "stt_mimi_bias_act")?;
    let dev = cc.device.clone();
    set_device(&dev)?;
    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, DType::F32, batch_b * channels * length)?;
    {
        let (cp, _gc) = const_ptr(cc, cl, &stream, DType::F32)?;
        let bp = match &bias {
            Some(b) => tensor_dev_addr(b, DType::F32, &dev)? as *const f32,
            None => std::ptr::null(),
        };
        let rp = match &residual {
            Some(r) => tensor_dev_addr(r, DType::F32, &dev)? as *const f32,
            None => std::ptr::null(),
        };
        let (op, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe {
            stt_mimi_bias_act_f32(
                cp as *const f32,
                bp,
                rp,
                op as *mut f32,
                batch_b as c_int,
                channels as c_int,
                length as c_int,
                c_int::from(apply_elu),
                stream_ptr(&stream),
            )
        };
        check_cuda(rc, "stt_mimi_bias_act_f32")?;
    }
    Ok(cuda_tensor(&dev, out_slice, (batch_b, channels, length)))
}

/// Fused Mimi TF QKV split + FP32 interleaved RoPE + per-lane ring KV write (`B = 1..8`, `1 <= T < context`).
/// `qkv`: `[B * T, 3 * heads * head_dim]`, returns rotated `q` `[B, heads, T, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mimi_qkv_rope_ring_t2_f32(
    qkv: &Tensor,
    inv_freq: &Tensor,
    k_caches: &[&Tensor],
    v_caches: &[&Tensor],
    start_pos: &[usize],
    start_offset: &[usize],
    t_len: usize,
    heads: usize,
    context: usize,
    head_dim: usize,
) -> Result<Tensor> {
    let batch_b = k_caches.len();
    ensure!(
        batch_b > 0 && batch_b <= STT_MAX_B && v_caches.len() == batch_b && start_pos.len() == batch_b && start_offset.len() == batch_b,
        "mimi_qkv_rope_ring_t2_f32 invalid batch_b {batch_b}"
    );
    ensure!(t_len > 0 && t_len < context && head_dim.is_multiple_of(2) && head_dim <= 512, "invalid Mimi TF dims");
    let (qkv, inv_freq) = (contig(qkv)?, contig(inv_freq)?);
    ensure!(qkv.dtype() == DType::F32 && inv_freq.dtype() == DType::F32, "Mimi TF expects F32");
    ensure!(qkv.dims2()? == (batch_b * t_len, 3 * heads * head_dim), "qkv shape mismatch");
    ensure!(inv_freq.dims1()? == head_dim / 2, "inv_freq mismatch");

    let ((qs, ql), (fs, fl)) = (qkv.storage_and_layout(), inv_freq.storage_and_layout());
    let (qc, fc) = (as_cuda(&qs, "stt_mimi_qkv_rope")?, as_cuda(&fs, "stt_mimi_qkv_rope")?);
    let dev = qc.device.clone();
    check_same_device(&dev, &[fc], "stt_mimi_qkv_rope")?;
    set_device(&dev)?;
    let stream = dev.cuda_stream();

    let mut args = SttMimiRingArgs {
        k_ptrs: [0; STT_MAX_B],
        v_ptrs: [0; STT_MAX_B],
        start_pos: [0; STT_MAX_B],
        start_offset: [0; STT_MAX_B],
    };
    for b in 0..batch_b {
        ensure!(k_caches[b].dims3()? == (heads, context, head_dim) && v_caches[b].dims3()? == (heads, context, head_dim), "Mimi KV shape mismatch");
        args.k_ptrs[b] = tensor_dev_addr(k_caches[b], DType::F32, &dev)?;
        args.v_ptrs[b] = tensor_dev_addr(v_caches[b], DType::F32, &dev)?;
        args.start_pos[b] = start_pos[b] as u32;
        args.start_offset[b] = start_offset[b] as i32;
    }

    let mut q_out = alloc_slice(&dev, DType::F32, batch_b * heads * t_len * head_dim)?;
    {
        let (qp, _gq) = const_ptr(qc, ql, &stream, DType::F32)?;
        let (fp, _gf) = const_ptr(fc, fl, &stream, DType::F32)?;
        let (op, _go) = slice_mut_ptr(&mut q_out, &stream);
        let rc = unsafe {
            stt_mimi_qkv_rope_ring_t2_f32(
                &args as *const SttMimiRingArgs as *const c_void,
                qp as *const f32,
                fp as *const f32,
                op as *mut f32,
                batch_b as c_int,
                t_len as c_int,
                heads as c_int,
                context as c_int,
                head_dim as c_int,
                stream_ptr(&stream),
            )
        };
        check_cuda(rc, "stt_mimi_qkv_rope_ring_t2_f32")?;
    }
    Ok(cuda_tensor(&dev, q_out, (batch_b, heads, t_len, head_dim)))
}

/// Fused Mimi TF ring-KV causal attention with inline causal mask (`B = 1..8`, `1 <= T < context`).
/// Returns token-major `[B * T, heads * head_dim]` ready directly for `out_proj`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mimi_attn_ring_t2_f32(
    q: &Tensor,
    k_caches: &[&Tensor],
    v_caches: &[&Tensor],
    start_pos: &[usize],
    start_offset: &[usize],
    t_len: usize,
    heads: usize,
    context: usize,
    head_dim: usize,
    scale: f32,
) -> Result<Tensor> {
    let batch_b = k_caches.len();
    ensure!(batch_b > 0 && batch_b <= STT_MAX_B, "invalid batch_b {batch_b}");
    ensure!((9 * head_dim + context) * 4 <= 48 * 1024, "Mimi attn SMEM exceeds 48 KB");
    let q = contig(q)?;
    ensure!(q.dtype() == DType::F32 && q.dims4()? == (batch_b, heads, t_len, head_dim), "q shape/dtype mismatch");

    let (qs, ql) = q.storage_and_layout();
    let qc = as_cuda(&qs, "stt_mimi_attn_ring")?;
    let dev = qc.device.clone();
    set_device(&dev)?;
    let stream = dev.cuda_stream();

    let mut args = SttMimiRingArgs {
        k_ptrs: [0; STT_MAX_B],
        v_ptrs: [0; STT_MAX_B],
        start_pos: [0; STT_MAX_B],
        start_offset: [0; STT_MAX_B],
    };
    for b in 0..batch_b {
        args.k_ptrs[b] = tensor_dev_addr(k_caches[b], DType::F32, &dev)?;
        args.v_ptrs[b] = tensor_dev_addr(v_caches[b], DType::F32, &dev)?;
        args.start_pos[b] = start_pos[b] as u32;
        args.start_offset[b] = start_offset[b] as i32;
    }

    let mut out_slice = alloc_slice(&dev, DType::F32, batch_b * t_len * heads * head_dim)?;
    {
        let (qp, _gq) = const_ptr(qc, ql, &stream, DType::F32)?;
        let (op, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe {
            stt_mimi_attn_ring_t2_f32(
                &args as *const SttMimiRingArgs as *const c_void,
                qp as *const f32,
                op as *mut f32,
                batch_b as c_int,
                t_len as c_int,
                heads as c_int,
                context as c_int,
                head_dim as c_int,
                scale,
                stream_ptr(&stream),
            )
        };
        check_cuda(rc, "stt_mimi_attn_ring_t2_f32")?;
    }
    Ok(cuda_tensor(&dev, out_slice, (batch_b * t_len, heads * head_dim)))
}

/// In-place exact `gelu_erf` on an exclusively owned contiguous F32 CUDA tensor.
pub(crate) fn mimi_gelu_erf_inplace_f32(x: &Tensor) -> Result<()> {
    ensure!(x.is_contiguous() && x.dtype() == DType::F32, "mimi_gelu_erf_inplace_f32 expects contiguous F32");
    let n = x.elem_count();
    let (xs, xl) = x.storage_and_layout();
    let xc = as_cuda(&xs, "stt_mimi_gelu_erf")?;
    let dev = xc.device.clone();
    set_device(&dev)?;
    let stream = dev.cuda_stream();
    let (xp, _gx) = const_ptr(xc, xl, &stream, DType::F32)?;
    let rc = unsafe { stt_mimi_gelu_erf_inplace_f32(xp as *mut f32, n as c_int, stream_ptr(&stream)) };
    check_cuda(rc, "stt_mimi_gelu_erf_inplace_f32")
}

/// Fused `xs + (apply_gelu ? gelu_erf(y) : y) * ls` (`[rows, d_model]`).
pub(crate) fn mimi_gelu_ls_add_f32(xs: &Tensor, y: &Tensor, ls: &Tensor, apply_gelu: bool) -> Result<Tensor> {
    let (xs, y, ls) = (contig(xs)?, contig(y)?, contig(ls)?);
    let (rows, d_model) = xs.dims2()?;
    ensure!(
        xs.dtype() == DType::F32 && y.dtype() == DType::F32 && ls.dtype() == DType::F32 && y.dims2()? == (rows, d_model) && ls.dims1()? == d_model,
        "mimi_gelu_ls_add_f32 shape/dtype mismatch"
    );
    let ((xs_s, xs_l), (y_s, y_l), (ls_s, ls_l)) = (xs.storage_and_layout(), y.storage_and_layout(), ls.storage_and_layout());
    let (xs_c, y_c, ls_c) = (
        as_cuda(&xs_s, "stt_mimi_ls_add")?,
        as_cuda(&y_s, "stt_mimi_ls_add")?,
        as_cuda(&ls_s, "stt_mimi_ls_add")?,
    );
    let dev = xs_c.device.clone();
    check_same_device(&dev, &[y_c, ls_c], "stt_mimi_ls_add")?;
    set_device(&dev)?;
    let stream = dev.cuda_stream();
    let mut out = alloc_slice(&dev, DType::F32, rows * d_model)?;
    {
        let (xp, _gx) = const_ptr(xs_c, xs_l, &stream, DType::F32)?;
        let (yp, _gy) = const_ptr(y_c, y_l, &stream, DType::F32)?;
        let (lp, _gl) = const_ptr(ls_c, ls_l, &stream, DType::F32)?;
        let (op, _go) = slice_mut_ptr(&mut out, &stream);
        let rc = unsafe {
            stt_mimi_gelu_ls_add_f32(
                xp as *const f32,
                yp as *const f32,
                lp as *const f32,
                op as *mut f32,
                rows as c_int,
                d_model as c_int,
                c_int::from(apply_gelu),
                stream_ptr(&stream),
            )
        };
        check_cuda(rc, "stt_mimi_gelu_ls_add_f32")?;
    }
    Ok(cuda_tensor(&dev, out, (rows, d_model)))
}

/// Fuses `xs_out = xs + y * ls` AND `h_out = layernorm(xs_out, ln_w, ln_b, eps)` into 1 kernel.
pub(crate) fn mimi_ls_add_layernorm_f32(
    xs: &Tensor,
    y: &Tensor,
    ls: &Tensor,
    ln_w: &Tensor,
    ln_b: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let (xs, y, ls, ln_w, ln_b) = (contig(xs)?, contig(y)?, contig(ls)?, contig(ln_w)?, contig(ln_b)?);
    let (rows, d_model) = xs.dims2()?;
    ensure!(
        y.dims2()? == (rows, d_model) && ls.dims1()? == d_model && ln_w.dims1()? == d_model && ln_b.dims1()? == d_model,
        "mimi_ls_add_layernorm_f32 shape mismatch"
    );
    let ((xs_s, xs_l), (y_s, y_l), (ls_s, ls_l), (w_s, w_l), (b_s, b_l)) = (
        xs.storage_and_layout(),
        y.storage_and_layout(),
        ls.storage_and_layout(),
        ln_w.storage_and_layout(),
        ln_b.storage_and_layout(),
    );
    let (xs_c, y_c, ls_c, w_c, b_c) = (
        as_cuda(&xs_s, "stt_mimi_ls_ln")?,
        as_cuda(&y_s, "stt_mimi_ls_ln")?,
        as_cuda(&ls_s, "stt_mimi_ls_ln")?,
        as_cuda(&w_s, "stt_mimi_ls_ln")?,
        as_cuda(&b_s, "stt_mimi_ls_ln")?,
    );
    let dev = xs_c.device.clone();
    check_same_device(&dev, &[y_c, ls_c, w_c, b_c], "stt_mimi_ls_ln")?;
    set_device(&dev)?;
    let stream = dev.cuda_stream();
    let mut xs_out = alloc_slice(&dev, DType::F32, rows * d_model)?;
    let mut h_out = alloc_slice(&dev, DType::F32, rows * d_model)?;
    {
        let (xp, _gx) = const_ptr(xs_c, xs_l, &stream, DType::F32)?;
        let (yp, _gy) = const_ptr(y_c, y_l, &stream, DType::F32)?;
        let (lp, _gl) = const_ptr(ls_c, ls_l, &stream, DType::F32)?;
        let (wp, _gw) = const_ptr(w_c, w_l, &stream, DType::F32)?;
        let (bp, _gb) = const_ptr(b_c, b_l, &stream, DType::F32)?;
        let (xop, _gxo) = slice_mut_ptr(&mut xs_out, &stream);
        let (hop, _gho) = slice_mut_ptr(&mut h_out, &stream);
        let rc = unsafe {
            stt_mimi_ls_add_layernorm_f32(
                xp as *const f32,
                yp as *const f32,
                lp as *const f32,
                wp as *const f32,
                bp as *const f32,
                xop as *mut f32,
                hop as *mut f32,
                rows as c_int,
                d_model as c_int,
                eps,
                stream_ptr(&stream),
            )
        };
        check_cuda(rc, "stt_mimi_ls_add_layernorm_f32")?;
    }
    Ok((cuda_tensor(&dev, xs_out, (rows, d_model)), cuda_tensor(&dev, h_out, (rows, d_model))))
}

/// Persistent 1-kernel 32-stage RVQ encoder: `[N, dim]` -> `[N, n_q]` `u32` codes on device.
pub(crate) fn rvq32_encode_f32(
    first_in: &Tensor,
    rest_in: Option<&Tensor>,
    all_embeddings: &Tensor,
    all_c2: &Tensor,
) -> Result<Tensor> {
    let (first_in, all_embeddings, all_c2) = (contig(first_in)?, contig(all_embeddings)?, contig(all_c2)?);
    let (n_items, dim) = first_in.dims2()?;
    let (n_q, cb_size, emb_dim) = all_embeddings.dims3()?;
    ensure!(dim == emb_dim && all_c2.dims2()? == (n_q, cb_size), "rvq32 shape mismatch");
    ensure!(dim * 4 <= 40 * 1024, "rvq32 dim exceeds SMEM budget");
    let rest_in = match rest_in {
        Some(r) => {
            let r = contig(r)?;
            ensure!(r.dims2()? == (n_items, dim) && r.dtype() == DType::F32, "rest_in shape/dtype mismatch");
            Some(r)
        }
        None => {
            ensure!(n_q == 1, "rest_in required when n_q > 1");
            None
        }
    };

    let ((fs, fl), (es, el), (cs, cl)) = (
        first_in.storage_and_layout(),
        all_embeddings.storage_and_layout(),
        all_c2.storage_and_layout(),
    );
    let (fc, ec, cc) = (
        as_cuda(&fs, "stt_rvq32")?,
        as_cuda(&es, "stt_rvq32")?,
        as_cuda(&cs, "stt_rvq32")?,
    );
    let dev = fc.device.clone();
    check_same_device(&dev, &[ec, cc], "stt_rvq32")?;
    set_device(&dev)?;
    let stream = dev.cuda_stream();
    let mut codes_out = alloc_slice(&dev, DType::U32, n_items * n_q)?;
    {
        let (fp, _gf) = const_ptr(fc, fl, &stream, DType::F32)?;
        let rp = match &rest_in {
            Some(r) => tensor_dev_addr(r, DType::F32, &dev)? as *const f32,
            None => std::ptr::null(),
        };
        let (ep, _ge) = const_ptr(ec, el, &stream, DType::F32)?;
        let (cp, _gc) = const_ptr(cc, cl, &stream, DType::F32)?;
        let (op, _go) = slice_mut_ptr(&mut codes_out, &stream);
        let rc = unsafe {
            stt_rvq32_encode_f32(
                fp as *const f32,
                rp,
                ep as *const f32,
                cp as *const f32,
                op as *mut u32,
                n_items as c_int,
                n_q as c_int,
                cb_size as c_int,
                dim as c_int,
                stream_ptr(&stream),
            )
        };
        check_cuda(rc, "stt_rvq32_encode_f32")?;
    }
    Ok(cuda_tensor(&dev, codes_out, (n_items, n_q)))
}

// ---------------------------------------------------------------- SttLm Contiguous KV & CUDA Graph

/// Per-user contiguous 16-layer KV cache slab (`[num_layers, heads, context, head_dim]`) for `SttLmCudaGraph`.
pub(crate) struct CudaSttLmKv {
    _k_slab: Tensor,
    _v_slab: Tensor,
    pub(crate) k_ptr: u64,
    pub(crate) v_ptr: u64,
    pub(crate) offset: usize,
    pub(crate) seq_len: usize,
    pub(crate) context: usize,
}

impl CudaSttLmKv {
    pub(crate) fn new(
        num_layers: usize,
        heads: usize,
        context: usize,
        head_dim: usize,
        dtype: DType,
        dev: &CudaDevice,
    ) -> Result<Self> {
        let device = candle_core::Device::Cuda(dev.clone());
        let k_slab = Tensor::zeros((num_layers, heads, context, head_dim), dtype, &device)?;
        let v_slab = Tensor::zeros((num_layers, heads, context, head_dim), dtype, &device)?;
        let k_ptr = tensor_dev_addr(&k_slab, dtype, dev)?;
        let v_ptr = tensor_dev_addr(&v_slab, dtype, dev)?;
        Ok(Self { _k_slab: k_slab, _v_slab: v_slab, k_ptr, v_ptr, offset: 0, seq_len: 0, context })
    }

    pub(crate) fn reset(&mut self) {
        self.offset = 0;
        self.seq_len = 0;
    }

    pub(crate) fn advance(&mut self, steps: usize) {
        self.offset = (self.offset + steps) % self.context;
        self.seq_len += steps;
    }
}

pub(crate) struct SttLmLayerSpec<'a> {
    pub norm1_alpha: &'a Tensor,
    pub norm2_alpha: &'a Tensor,
    pub in_proj: &'a Tensor,
    pub out_proj: &'a Tensor,
    pub gate_up: &'a Tensor,
    pub down: &'a Tensor,
}

pub(crate) struct SttLmGraphSpec<'a> {
    pub dtype: DType,
    pub d_model: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub context: usize,
    pub hidden: usize,
    pub n_q: usize,
    pub audio_vocab: usize,
    pub text_vocab: usize,
    pub extra_dim: usize,
    pub text_emb: &'a Tensor,
    pub audio_emb: &'a Tensor,
    pub inv_freq_1d: &'a Tensor,
    pub out_norm_alpha: &'a Tensor,
    pub text_linear: &'a Tensor,
    pub extra_head_2: &'a Tensor,
    pub layers: Vec<SttLmLayerSpec<'a>>,
}

pub(crate) struct SttLmLaneInput<'a> {
    pub text_tok: u32,
    pub audio_codes: &'a Tensor,
    pub kv: &'a mut CudaSttLmKv,
}

/// Pre-captured static CUDA Graph for `SttLm` supporting `B ∈ {1, 2, 4, 8}` and chained multi-step
/// silence flushes (up to `STT_MAX_CHAIN_STEPS` replays with 1 single pinned D2H readback).
pub(crate) struct SttLmCudaGraph {
    dev: CudaDevice,
    dtype: DType,
    batch_b: usize,
    text_vocab: usize,
    n_q: usize,
    context: usize,

    // Drop order: exec/cublas/pinned host drop BEFORE device scratch & kept weights (Drop syncs stream first).
    exec: CudaGraphExec,
    _cublas: Option<CublasHandle>,
    host_params: PinnedHostBuf,
    host_out: PinnedHostBuf,

    d_params: CudaSlice<u8>,
    d_out_pairs: CudaSlice<f32>,
    d_logits: CudaSlice<u8>,
    p_dummy_codes: u64,
    p_dummy_kv: u64,

    _scratch_u8: Vec<CudaSlice<u8>>,
    _scratch_u32: Vec<CudaSlice<u32>>,
    _keep_alive: Vec<Tensor>,
}

// Exclusive ownership behind Mutex in SttLmWeights; `set_device` is called before every launch.
unsafe impl Send for SttLmCudaGraph {}

impl Drop for SttLmCudaGraph {
    fn drop(&mut self) {
        let _ = set_device(&self.dev);
        let _ = self.dev.cuda_stream().synchronize();
    }
}

impl SttLmCudaGraph {
    pub(crate) fn build(spec: &SttLmGraphSpec<'_>, dev: &CudaDevice, batch_b: usize) -> Result<Self> {
        ensure!((1..=STT_MAX_B).contains(&batch_b), "SttLmCudaGraph batch_b {batch_b} out of 1..={STT_MAX_B}");
        let dtype = spec.dtype;
        ensure!(matches!(dtype, DType::F32 | DType::BF16), "SttLmCudaGraph supports F32/BF16, got {dtype:?}");
        ensure!(
            (9 * spec.head_dim + spec.context) * 4 <= 48 * 1024,
            "SttLm attn SMEM exceeds 48 KB"
        );
        set_device(dev)?;

        let dt_b = dtype.size_in_bytes();
        let mut keep = Vec::with_capacity(6 + spec.layers.len() * 6);
        let p_text_emb = pin_tensor(spec.text_emb, dtype, dev, &mut keep)?;
        let p_audio_emb = pin_tensor(spec.audio_emb, dtype, dev, &mut keep)?;
        let p_inv_freq = pin_tensor(spec.inv_freq_1d, DType::F32, dev, &mut keep)?;
        let p_out_norm = pin_tensor(spec.out_norm_alpha, DType::F32, dev, &mut keep)?;
        let p_text_linear = pin_tensor(spec.text_linear, dtype, dev, &mut keep)?;
        let p_extra_head = pin_tensor(spec.extra_head_2, dtype, dev, &mut keep)?;

        struct LayerPtrs {
            norm1: u64,
            norm2: u64,
            in_proj: u64,
            out_proj: u64,
            gate_up: u64,
            down: u64,
        }
        let mut layers = Vec::with_capacity(spec.layers.len());
        for l in &spec.layers {
            layers.push(LayerPtrs {
                norm1: pin_tensor(l.norm1_alpha, DType::F32, dev, &mut keep)?,
                norm2: pin_tensor(l.norm2_alpha, DType::F32, dev, &mut keep)?,
                in_proj: pin_tensor(l.in_proj, dtype, dev, &mut keep)?,
                out_proj: pin_tensor(l.out_proj, dtype, dev, &mut keep)?,
                gate_up: pin_tensor(l.gate_up, dtype, dev, &mut keep)?,
                down: pin_tensor(l.down, dtype, dev, &mut keep)?,
            });
        }

        let mut scratch_u8: Vec<CudaSlice<u8>> = Vec::new();
        let mut scratch_u32: Vec<CudaSlice<u32>> = Vec::new();
        let alloc_u8 = |bufs: &mut Vec<CudaSlice<u8>>, bytes: usize| -> Result<u64> {
            let s = dev.alloc_zeros::<u8>(bytes.max(256))?;
            let p = {
                let st = dev.cuda_stream();
                s.device_ptr(&st).0
            };
            bufs.push(s);
            Ok(p)
        };
        let alloc_u32 = |bufs: &mut Vec<CudaSlice<u32>>, len: usize| -> Result<u64> {
            let s = dev.alloc_zeros::<u32>(len.max(16))?;
            let p = {
                let st = dev.cuda_stream();
                s.device_ptr(&st).0
            };
            bufs.push(s);
            Ok(p)
        };

        let host_params = PinnedHostBuf::new(std::mem::size_of::<SttLmStepParams>().max(64), "stt_lm host_params")?;
        let host_out = PinnedHostBuf::new(
            (STT_MAX_CHAIN_STEPS * batch_b * 2 * std::mem::size_of::<f32>()).max(64),
            "stt_lm host_out",
        )?;

        let mut d_params = dev.alloc_zeros::<u8>(std::mem::size_of::<SttLmStepParams>().max(256))?;
        let mut d_out_pairs = dev.alloc_zeros::<f32>((STT_MAX_CHAIN_STEPS * batch_b * 2).max(16))?;
        let mut d_logits = dev.alloc_zeros::<u8>((batch_b * spec.text_vocab * dt_b).max(256))?;

        let p_dev_text_tok = alloc_u32(&mut scratch_u32, batch_b.max(STT_MAX_B))?;
        let p_dummy_codes = alloc_u32(&mut scratch_u32, spec.n_q.max(32))?;
        let p_dummy_kv = alloc_u8(&mut scratch_u8, 4096)?;

        let p_x = alloc_u8(&mut scratch_u8, batch_b * spec.d_model * dt_b)?;
        let p_h = alloc_u8(&mut scratch_u8, batch_b * spec.d_model * dt_b)?;
        let p_qkv = alloc_u8(&mut scratch_u8, batch_b * 3 * spec.d_model * dt_b)?;
        let p_q = alloc_u8(&mut scratch_u8, batch_b * spec.d_model * dt_b)?;
        let p_attn = alloc_u8(&mut scratch_u8, batch_b * spec.d_model * dt_b)?;
        let p_proj = alloc_u8(&mut scratch_u8, batch_b * spec.d_model * dt_b)?;
        let p_gu = alloc_u8(&mut scratch_u8, batch_b * 2 * spec.hidden * dt_b)?;
        let p_gated = alloc_u8(&mut scratch_u8, batch_b * spec.hidden * dt_b)?;
        let p_extra2 = alloc_u8(&mut scratch_u8, batch_b * spec.extra_dim * dt_b)?;

        let all_bf16_gemv_aligned = dtype == DType::BF16
            && spec.d_model.is_multiple_of(8)
            && spec.hidden.is_multiple_of(8)
            && (p_h & 15) == 0
            && (p_attn & 15) == 0
            && (p_gated & 15) == 0
            && (p_text_linear & 15) == 0
            && (p_extra_head & 15) == 0
            && layers.iter().all(|l| {
                (l.in_proj & 15) == 0
                    && (l.out_proj & 15) == 0
                    && (l.gate_up & 15) == 0
                    && (l.down & 15) == 0
            });
        let needs_cublas = !all_bf16_gemv_aligned;
        let p_cublas_ws = if needs_cublas {
            alloc_u8(&mut scratch_u8, CUBLAS_WORKSPACE_BYTES)?
        } else {
            0
        };

        let def_stream = dev.cuda_stream();
        def_stream.synchronize()?;
        let cap_stream = CudaRawStream::new_nonblocking()?;
        let cublas = if needs_cublas {
            Some(CublasHandle::new(p_cublas_ws, CUBLAS_WORKSPACE_BYTES, cap_stream.raw())?)
        } else {
            None
        };

        let (p_params, _gp) = d_params.device_ptr_mut(&def_stream);
        let (p_out_pairs, _go) = d_out_pairs.device_ptr_mut(&def_stream);
        let (p_logits, _gl) = d_logits.device_ptr_mut(&def_stream);
        drop(_gp);
        drop(_go);
        drop(_gl);

        let raw_stream = cap_stream.raw();
        let linear_nk = |x: u64, w_nk: u64, y: u64, n: usize, k: usize| -> Result<()> {
            if dtype == DType::BF16 && (k & 7) == 0 && (x & 15) == 0 && (w_nk & 15) == 0 {
                check_cuda(
                    unsafe {
                        qwen4_gemv_bf16(
                            x as *const c_void, w_nk as *const c_void, y as *mut c_void,
                            batch_b as c_int, n as c_int, k as c_int, raw_stream,
                        )
                    },
                    "qwen4_gemv_bf16",
                )
            } else {
                cublas
                    .as_ref()
                    .expect("cublas handle allocated when GEMV unsupported")
                    .gemm(1, x, w_nk, y, batch_b, n, k, dtype)
            }
        };

        let exec_res = (|| -> Result<CudaGraphExec> {
            // Warm up cuBLAS shapes once before capture if F32 or unaligned fallback path is active.
            if cublas.is_some() {
                linear_nk(p_h, layers[0].in_proj, p_qkv, 3 * spec.d_model, spec.d_model)?;
                linear_nk(p_attn, layers[0].out_proj, p_proj, spec.d_model, spec.d_model)?;
                linear_nk(p_h, layers[0].gate_up, p_gu, 2 * spec.hidden, spec.d_model)?;
                linear_nk(p_gated, layers[0].down, p_proj, spec.d_model, spec.hidden)?;
                linear_nk(p_h, p_text_linear, p_logits, spec.text_vocab, spec.d_model)?;
                linear_nk(p_h, p_extra_head, p_extra2, spec.extra_dim, spec.d_model)?;
                cap_stream.sync("stt_lm cublas warmup")?;
            }

            let text_emb_vocab = spec.text_emb.dim(0)?;
            let scale = (spec.head_dim as f32).powf(-0.5);
            let eps = 1e-8f32;

            CudaGraphExec::capture(raw_stream, &format!("stt_lm_b{batch_b}"), || {
            // 1. Embed sum (reads dev_text_tok if chained, else params.text_tok)
            let rc = unsafe {
                match dtype {
                    DType::F32 => stt_lm_embed_sum_graph_f32(
                        p_params as *const c_void, p_dev_text_tok as *const u32,
                        p_text_emb as *const c_void, p_audio_emb as *const c_void, p_x as *mut c_void,
                        batch_b as c_int, text_emb_vocab as c_int, spec.n_q as c_int,
                        spec.audio_vocab as c_int, spec.d_model as c_int, raw_stream,
                    ),
                    DType::BF16 => stt_lm_embed_sum_graph_bf16(
                        p_params as *const c_void, p_dev_text_tok as *const u32,
                        p_text_emb as *const c_void, p_audio_emb as *const c_void, p_x as *mut c_void,
                        batch_b as c_int, text_emb_vocab as c_int, spec.n_q as c_int,
                        spec.audio_vocab as c_int, spec.d_model as c_int, raw_stream,
                    ),
                    _ => unreachable!(),
                }
            };
            check_cuda(rc, "stt_lm_embed_sum_graph")?;

            // 2. 16 transformer layers
            for (layer_idx, l) in layers.iter().enumerate() {
                // norm1
                let rc = unsafe {
                    match dtype {
                        DType::F32 => qwen4_rmsnorm_f32(
                            p_x as *const c_void, l.norm1 as *const c_void, p_h as *mut c_void,
                            batch_b as c_int, 1, spec.d_model as c_int, eps, raw_stream,
                        ),
                        DType::BF16 => qwen4_rmsnorm_bf16(
                            p_x as *const c_void, l.norm1 as *const c_void, p_h as *mut c_void,
                            batch_b as c_int, 1, spec.d_model as c_int, eps, raw_stream,
                        ),
                        _ => unreachable!(),
                    }
                };
                check_cuda(rc, "stt_lm norm1")?;

                // qkv = h @ in_proj^T
                linear_nk(p_h, l.in_proj, p_qkv, 3 * spec.d_model, spec.d_model)?;

                // qkv_rope_ring
                let rc = unsafe {
                    match dtype {
                        DType::F32 => stt_lm_qkv_rope_ring_graph_f32(
                            p_params as *const c_void, p_qkv as *const c_void, p_inv_freq as *const f32,
                            p_q as *mut c_void, layer_idx as c_int, batch_b as c_int,
                            spec.num_heads as c_int, spec.context as c_int, spec.head_dim as c_int, raw_stream,
                        ),
                        DType::BF16 => stt_lm_qkv_rope_ring_graph_bf16(
                            p_params as *const c_void, p_qkv as *const c_void, p_inv_freq as *const f32,
                            p_q as *mut c_void, layer_idx as c_int, batch_b as c_int,
                            spec.num_heads as c_int, spec.context as c_int, spec.head_dim as c_int, raw_stream,
                        ),
                        _ => unreachable!(),
                    }
                };
                check_cuda(rc, "stt_lm_qkv_rope_ring_graph")?;

                // fused ring attention
                let rc = unsafe {
                    match dtype {
                        DType::F32 => stt_lm_attn_ring_f32(
                            p_params as *const c_void, p_q as *const c_void, p_attn as *mut c_void,
                            layer_idx as c_int, batch_b as c_int, spec.num_heads as c_int,
                            spec.context as c_int, spec.head_dim as c_int, scale, raw_stream,
                        ),
                        DType::BF16 => stt_lm_attn_ring_bf16(
                            p_params as *const c_void, p_q as *const c_void, p_attn as *mut c_void,
                            layer_idx as c_int, batch_b as c_int, spec.num_heads as c_int,
                            spec.context as c_int, spec.head_dim as c_int, scale, raw_stream,
                        ),
                        _ => unreachable!(),
                    }
                };
                check_cuda(rc, "stt_lm_attn_ring")?;

                // out_proj + residual add
                linear_nk(p_attn, l.out_proj, p_proj, spec.d_model, spec.d_model)?;
                let rc = unsafe {
                    match dtype {
                        DType::F32 => qwen4_graph_add_inplace_f32(
                            p_x as *mut c_void, p_proj as *const c_void, (batch_b * spec.d_model) as c_int, raw_stream,
                        ),
                        DType::BF16 => qwen4_graph_add_inplace_bf16(
                            p_x as *mut c_void, p_proj as *const c_void, (batch_b * spec.d_model) as c_int, raw_stream,
                        ),
                        _ => unreachable!(),
                    }
                };
                check_cuda(rc, "stt_lm attn residual add")?;

                // norm2
                let rc = unsafe {
                    match dtype {
                        DType::F32 => qwen4_rmsnorm_f32(
                            p_x as *const c_void, l.norm2 as *const c_void, p_h as *mut c_void,
                            batch_b as c_int, 1, spec.d_model as c_int, eps, raw_stream,
                        ),
                        DType::BF16 => qwen4_rmsnorm_bf16(
                            p_x as *const c_void, l.norm2 as *const c_void, p_h as *mut c_void,
                            batch_b as c_int, 1, spec.d_model as c_int, eps, raw_stream,
                        ),
                        _ => unreachable!(),
                    }
                };
                check_cuda(rc, "stt_lm norm2")?;

                // gate_up + silu_mul + down + residual add
                linear_nk(p_h, l.gate_up, p_gu, 2 * spec.hidden, spec.d_model)?;
                let rc = unsafe {
                    match dtype {
                        DType::F32 => stt_silu_mul_batch_f32(
                            p_gu as *const c_void, p_gated as *mut c_void, batch_b as c_int, spec.hidden as c_int, raw_stream,
                        ),
                        DType::BF16 => stt_silu_mul_batch_bf16(
                            p_gu as *const c_void, p_gated as *mut c_void, batch_b as c_int, spec.hidden as c_int, raw_stream,
                        ),
                        _ => unreachable!(),
                    }
                };
                check_cuda(rc, "stt_silu_mul_batch")?;

                linear_nk(p_gated, l.down, p_proj, spec.d_model, spec.hidden)?;
                let rc = unsafe {
                    match dtype {
                        DType::F32 => qwen4_graph_add_inplace_f32(
                            p_x as *mut c_void, p_proj as *const c_void, (batch_b * spec.d_model) as c_int, raw_stream,
                        ),
                        DType::BF16 => qwen4_graph_add_inplace_bf16(
                            p_x as *mut c_void, p_proj as *const c_void, (batch_b * spec.d_model) as c_int, raw_stream,
                        ),
                        _ => unreachable!(),
                    }
                };
                check_cuda(rc, "stt_lm mlp residual add")?;
            }

            // 3. Final out_norm + text_linear + extra_head_2
            let rc = unsafe {
                match dtype {
                    DType::F32 => qwen4_rmsnorm_f32(
                        p_x as *const c_void, p_out_norm as *const c_void, p_h as *mut c_void,
                        batch_b as c_int, 1, spec.d_model as c_int, eps, raw_stream,
                    ),
                    DType::BF16 => qwen4_rmsnorm_bf16(
                        p_x as *const c_void, p_out_norm as *const c_void, p_h as *mut c_void,
                        batch_b as c_int, 1, spec.d_model as c_int, eps, raw_stream,
                    ),
                    _ => unreachable!(),
                }
            };
            check_cuda(rc, "stt_lm out_norm")?;

            linear_nk(p_h, p_text_linear, p_logits, spec.text_vocab, spec.d_model)?;
            linear_nk(p_h, p_extra_head, p_extra2, spec.extra_dim, spec.d_model)?;

            // 4. Pack argmax(logits) + softmax(extra2)[0] -> dev_text_tok & d_out_pairs
            let rc = unsafe {
                match dtype {
                    DType::F32 => stt_lm_pack_out_graph_f32(
                        p_params as *const c_void, p_logits as *const c_void, p_extra2 as *const c_void,
                        p_dev_text_tok as *mut u32, p_out_pairs as *mut f32,
                        batch_b as c_int, spec.text_vocab as c_int, spec.extra_dim as c_int, raw_stream,
                    ),
                    DType::BF16 => stt_lm_pack_out_graph_bf16(
                        p_params as *const c_void, p_logits as *const c_void, p_extra2 as *const c_void,
                        p_dev_text_tok as *mut u32, p_out_pairs as *mut f32,
                        batch_b as c_int, spec.text_vocab as c_int, spec.extra_dim as c_int, raw_stream,
                    ),
                    _ => unreachable!(),
                }
            };
            check_cuda(rc, "stt_lm_pack_out_graph")?;

            // 5. Advance params on-device so chained replays need 0 H2D copies and 1 D2H sync
            check_cuda(
                unsafe { stt_lm_advance_params(p_params as *mut c_void, batch_b as c_int, spec.context as c_int, raw_stream) },
                "stt_lm_advance_params",
            )
            })
        })();
        if let Some(cb) = &cublas {
            let _ = cb.set_stream(stream_ptr(&def_stream));
        }
        drop(cap_stream);
        let exec = exec_res?;

        Ok(Self {
            dev: dev.clone(),
            dtype,
            batch_b,
            text_vocab: spec.text_vocab,
            n_q: spec.n_q,
            context: spec.context,
            exec,
            _cublas: cublas,
            host_params,
            host_out,
            d_params,
            d_out_pairs,
            d_logits,
            p_dummy_codes,
            p_dummy_kv,
            _scratch_u8: scratch_u8,
            _scratch_u32: scratch_u32,
            _keep_alive: keep,
        })
    }

    /// Launches 1 batched step for `active_b <= self.batch_b` lanes with 1 H2D + 1 graph launch + 1 pinned D2H sync.
    pub(crate) fn step_batch(&mut self, lanes: &mut [SttLmLaneInput<'_>]) -> Result<Vec<(u32, f32)>> {
        let active_b = lanes.len();
        ensure!(active_b > 0 && active_b <= self.batch_b, "active_b {active_b} exceeds graph bucket {}", self.batch_b);
        set_device(&self.dev)?;

        let mut params = SttLmStepParams {
            codes_stride_bytes: (self.n_q * std::mem::size_of::<u32>()) as u32,
            ..Default::default()
        };
        for b in 0..self.batch_b {
            params.codes_ptrs[b] = self.p_dummy_codes;
            params.k_cache_base[b] = self.p_dummy_kv;
            params.v_cache_base[b] = self.p_dummy_kv;
        }
        // Keep contiguous code tensors alive until after D2H sync.
        let mut owned_codes = Vec::with_capacity(active_b);
        for (b, lane) in lanes.iter().enumerate() {
            let c = contig(lane.audio_codes)?;
            ensure!(c.dims1()? == self.n_q && c.dtype() == DType::U32, "audio_codes shape/dtype mismatch");
            let c_ptr = tensor_dev_addr(&c, DType::U32, &self.dev)?;
            owned_codes.push(c);

            params.valid_mask |= 1u32 << b;
            params.text_tok[b] = lane.text_tok;
            params.pos[b] = lane.kv.seq_len as u32;
            params.slot[b] = lane.kv.offset as i32;
            params.seq_len_after[b] = (lane.kv.seq_len + 1).min(self.context) as i32;
            params.codes_ptrs[b] = c_ptr;
            params.k_cache_base[b] = lane.kv.k_ptr;
            params.v_cache_base[b] = lane.kv.v_ptr;
        }

        let stream = self.dev.cuda_stream();
        let raw_s = stream_ptr(&stream);
        unsafe {
            std::ptr::write(self.host_params.as_ptr() as *mut SttLmStepParams, params);
        }
        {
            let (p_params, _gp) = self.d_params.device_ptr_mut(&stream);
            memcpy_h2d_async(
                p_params as *mut c_void,
                self.host_params.as_ptr() as *const c_void,
                std::mem::size_of::<SttLmStepParams>(),
                raw_s,
                "stt_lm params H2D",
            )?;
        }

        self.exec.launch(raw_s, "stt_lm graph launch")?;

        let out_floats = self.batch_b * 2;
        {
            let (p_out, _go) = self.d_out_pairs.device_ptr(&stream);
            memcpy_d2h_sync(
                self.host_out.as_ptr() as *mut c_void,
                p_out as *const c_void,
                out_floats * std::mem::size_of::<f32>(),
                raw_s,
                "stt_lm out D2H",
            )?;
        }
        drop(owned_codes);

        for lane in lanes.iter_mut() {
            lane.kv.advance(1);
        }

        let host_slice = unsafe { std::slice::from_raw_parts(self.host_out.as_ptr() as *const f32, out_floats) };
        let mut results = Vec::with_capacity(active_b);
        for b in 0..active_b {
            results.push((host_slice[b * 2].to_bits(), host_slice[b * 2 + 1]));
        }
        Ok(results)
    }

    /// Chains `steps` sequential `B = 1` LM steps on-device (for 1-chunk normal steps and 4-chunk
    /// silence flushes!) using `dev_text_tok` and 1 single pinned D2H readback per <=16-step chunk.
    ///
    /// Step `s = 0` uses `(init_text_tok, prev_codes)`; step `s >= 1` uses `(tok_{s-1}, step_codes[s-1])`.
    pub(crate) fn step_chain_b1(
        &mut self,
        init_text_tok: u32,
        prev_codes: &Tensor,
        step_codes: &Tensor,
        kv: &mut CudaSttLmKv,
    ) -> Result<Vec<(u32, f32)>> {
        ensure!(self.batch_b == 1, "step_chain_b1 requires B=1 graph");
        let (total_steps, n_q) = step_codes.dims2()?;
        ensure!(n_q == self.n_q && step_codes.dtype() == DType::U32, "step_codes shape/dtype mismatch");
        if total_steps == 0 {
            return Ok(Vec::new());
        }
        set_device(&self.dev)?;

        let prev_codes = contig(prev_codes)?;
        let step_codes = contig(step_codes)?;
        ensure!(prev_codes.dims1()? == self.n_q && prev_codes.dtype() == DType::U32, "prev_codes mismatch");

        let p_prev = tensor_dev_addr(&prev_codes, DType::U32, &self.dev)?;
        let p_steps_base = tensor_dev_addr(&step_codes, DType::U32, &self.dev)?;
        let row_bytes = (self.n_q * std::mem::size_of::<u32>()) as u64;

        let mut all_out = Vec::with_capacity(total_steps);
        let mut cur_tok = init_text_tok;
        let mut done = 0usize;

        while done < total_steps {
            let chunk = (total_steps - done).min(STT_MAX_CHAIN_STEPS);
            let mut params = SttLmStepParams {
                valid_mask: 1u32,
                use_dev_text_tok: 0u32,
                out_step_idx: 0u32,
                codes_stride_bytes: row_bytes as u32,
                ..Default::default()
            };
            params.text_tok[0] = cur_tok;
            params.pos[0] = kv.seq_len as u32;
            params.slot[0] = kv.offset as i32;
            params.seq_len_after[0] = (kv.seq_len + 1).min(self.context) as i32;
            params.codes_ptrs[0] = if done == 0 {
                p_prev
            } else {
                p_steps_base + (done as u64 - 1) * row_bytes
            };
            params.next_codes_base[0] = p_steps_base + (done as u64) * row_bytes;
            params.k_cache_base[0] = kv.k_ptr;
            params.v_cache_base[0] = kv.v_ptr;

            let stream = self.dev.cuda_stream();
            let raw_s = stream_ptr(&stream);
            unsafe {
                std::ptr::write(self.host_params.as_ptr() as *mut SttLmStepParams, params);
            }
            {
                let (p_params, _gp) = self.d_params.device_ptr_mut(&stream);
                memcpy_h2d_async(
                    p_params as *mut c_void,
                    self.host_params.as_ptr() as *const c_void,
                    std::mem::size_of::<SttLmStepParams>(),
                    raw_s,
                    "stt_lm chain params H2D",
                )?;
            }

            for _ in 0..chunk {
                self.exec.launch(raw_s, "stt_lm chain graph launch")?;
            }

            let out_floats = chunk * 2;
            {
                let (p_out, _go) = self.d_out_pairs.device_ptr(&stream);
                memcpy_d2h_sync(
                    self.host_out.as_ptr() as *mut c_void,
                    p_out as *const c_void,
                    out_floats * std::mem::size_of::<f32>(),
                    raw_s,
                    "stt_lm chain out D2H",
                )?;
            }

            kv.advance(chunk);
            let host_slice = unsafe { std::slice::from_raw_parts(self.host_out.as_ptr() as *const f32, out_floats) };
            for s in 0..chunk {
                let tok = host_slice[s * 2].to_bits();
                let prob = host_slice[s * 2 + 1];
                cur_tok = tok;
                all_out.push((tok, prob));
            }
            done += chunk;
        }
        Ok(all_out)
    }

    /// Runs 1 `B = 1` graph step and also reads back the exact `[text_vocab]` F32 logits for parity testing.
    pub(crate) fn step_with_logits_b1(
        &mut self,
        text_tok: u32,
        audio_codes: &Tensor,
        kv: &mut CudaSttLmKv,
    ) -> Result<(u32, Vec<f32>, f32)> {
        ensure!(self.batch_b == 1, "step_with_logits_b1 requires B=1 graph");
        let mut lane = [SttLmLaneInput { text_tok, audio_codes, kv }];
        let (tok, prob) = self.step_batch(&mut lane)?[0];

        let stream = self.dev.cuda_stream();
        let raw_s = stream_ptr(&stream);
        let dt_b = self.dtype.size_in_bytes();
        let bytes = self.text_vocab * dt_b;
        let mut raw_logits = vec![0u8; bytes];
        {
            let (p_logits, _gl) = self.d_logits.device_ptr(&stream);
            memcpy_d2h_sync(
                raw_logits.as_mut_ptr() as *mut c_void,
                p_logits as *const c_void,
                bytes,
                raw_s,
                "stt_lm debug logits D2H",
            )?;
        }
        let logits_f32 = match self.dtype {
            DType::F32 => raw_logits
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect(),
            DType::BF16 => raw_logits
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
                .collect(),
            _ => unreachable!(),
        };
        Ok((tok, logits_f32, prob))
    }
}
