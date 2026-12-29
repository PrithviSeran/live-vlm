//! Standalone CUDA FFI bridge for Kyutai STT fused kernels (`engine/cuda/stt.cu`).
//!
//! Kept in `engine/src/stt/cuda.rs` (zero edits to `engine/src/cuda/mod.rs`) while reusing
//! Candle's active `CUstream` and `crate::cuda::{check_cuda, set_device, stream_ptr}`.

use crate::cuda::{check_cuda, set_device, stream_ptr};
use anyhow::{Result, bail, ensure};
use candle_core::backend::{BackendDevice, BackendStorage};
use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut, SyncOnDrop};
use candle_core::op::BackpropOp;
use candle_core::{CudaDevice, CudaStorage, DType, Layout, Shape, Storage, Tensor};
use std::ffi::{c_int, c_void};

unsafe extern "C" {
    fn stt_embed_sum_f32(
        text_emb: *const c_void, audio_emb: *const c_void, codes: *const u32, out: *mut c_void,
        text_tok: u32, n_q: c_int, audio_vocab: c_int, d_model: c_int, stream: *mut c_void,
    ) -> c_int;
    fn stt_embed_sum_bf16(
        text_emb: *const c_void, audio_emb: *const c_void, codes: *const u32, out: *mut c_void,
        text_tok: u32, n_q: c_int, audio_vocab: c_int, d_model: c_int, stream: *mut c_void,
    ) -> c_int;

    fn stt_qkv_rope_ring_f32(
        qkv: *const c_void, inv_freq: *const f32,
        q_out: *mut c_void, k_cache: *mut c_void, v_cache: *mut c_void,
        pos: u32, slot: c_int, heads: c_int, context: c_int, head_dim: c_int, stream: *mut c_void,
    ) -> c_int;
    fn stt_qkv_rope_ring_bf16(
        qkv: *const c_void, inv_freq: *const f32,
        q_out: *mut c_void, k_cache: *mut c_void, v_cache: *mut c_void,
        pos: u32, slot: c_int, heads: c_int, context: c_int, head_dim: c_int, stream: *mut c_void,
    ) -> c_int;

    fn stt_silu_mul_f32(
        gate_up: *const c_void, out: *mut c_void, hidden: c_int, stream: *mut c_void,
    ) -> c_int;
    fn stt_silu_mul_bf16(
        gate_up: *const c_void, out: *mut c_void, hidden: c_int, stream: *mut c_void,
    ) -> c_int;

    fn stt_pack_out_f32(
        logits: *const c_void, extra2: *const c_void, out_pair: *mut f32,
        vocab: c_int, extra_dim: c_int, stream: *mut c_void,
    ) -> c_int;
    fn stt_pack_out_bf16(
        logits: *const c_void, extra2: *const c_void, out_pair: *mut f32,
        vocab: c_int, extra_dim: c_int, stream: *mut c_void,
    ) -> c_int;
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
        _ => unreachable!("alloc_slice only creates F32/BF16"),
    }
}

/// Fused `text_emb[text_tok] + sum_{q=0..n_q} audio_emb[q * audio_vocab + codes[q]]` -> `[1, d_model]`.
pub(crate) fn embed_sum(
    text_emb: &Tensor,
    audio_emb: &Tensor,
    codes: &Tensor,
    text_tok: u32,
    n_q: usize,
    audio_vocab: usize,
    d_model: usize,
) -> Result<Tensor> {
    let (text_emb, audio_emb, codes) = (contig(text_emb)?, contig(audio_emb)?, contig(codes)?);
    let dtype = text_emb.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "stt embed_sum supports F32/BF16, got {dtype:?}");
    ensure!(d_model > 0 && n_q > 0 && audio_vocab > 0, "stt embed_sum requires positive dims");
    ensure!(
        i32::try_from(n_q).is_ok() && i32::try_from(audio_vocab).is_ok() && i32::try_from(d_model).is_ok(),
        "stt embed_sum dims overflow i32"
    );
    let (text_vocab, text_dim) = text_emb.dims2()?;
    ensure!(text_dim == d_model, "text_emb hidden dim {text_dim} != d_model {d_model}");
    ensure!((text_tok as usize) < text_vocab, "text_tok {text_tok} out of bounds ({text_vocab})");
    ensure!(codes.dims1()? == n_q, "codes len != n_q ({n_q})");
    ensure!(audio_emb.dims2()? == (n_q * audio_vocab, d_model), "audio_emb shape mismatch");
    let ((ts, tl), (as_, al), (cs, cl)) = (
        text_emb.storage_and_layout(),
        audio_emb.storage_and_layout(),
        codes.storage_and_layout(),
    );
    let (tc, ac, cc) = (as_cuda(&ts, "stt_embed_sum")?, as_cuda(&as_, "stt_embed_sum")?, as_cuda(&cs, "stt_embed_sum")?);
    let dev = tc.device.clone();
    check_same_device(&dev, &[ac, cc], "stt_embed_sum")?;
    set_device(&dev)?;
    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, d_model)?;
    {
        let (tp, _gt) = const_ptr(tc, tl, &stream, dtype)?;
        let (ap, _ga) = const_ptr(ac, al, &stream, dtype)?;
        let (cp, _gc) = const_ptr(cc, cl, &stream, DType::U32)?;
        let (op, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => stt_embed_sum_f32(
                    tp, ap, cp as *const u32, op, text_tok, n_q as c_int, audio_vocab as c_int, d_model as c_int, stream_ptr(&stream),
                ),
                DType::BF16 => stt_embed_sum_bf16(
                    tp, ap, cp as *const u32, op, text_tok, n_q as c_int, audio_vocab as c_int, d_model as c_int, stream_ptr(&stream),
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "stt_embed_sum")?;
    }
    Ok(cuda_tensor(&dev, out_slice, (1, d_model)))
}

/// Fused QKV split + FP32 interleaved RoPE (`rope_i`) + in-place ring-buffer KV write at `slot`.
/// Returns rotated `q` of shape `[heads, 1, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qkv_rope_ring(
    qkv: &Tensor,
    inv_freq: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    pos: u32,
    slot: usize,
    heads: usize,
    context: usize,
    head_dim: usize,
) -> Result<Tensor> {
    let (qkv, inv_freq) = (contig(qkv)?, contig(inv_freq)?);
    let dtype = qkv.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "stt qkv_rope_ring supports F32/BF16, got {dtype:?}");
    ensure!(heads > 0 && context > 0 && head_dim > 0 && head_dim.is_multiple_of(2) && head_dim <= 2048, "invalid qkv_rope_ring dims");
    ensure!(slot < context, "slot {slot} >= context {context}");
    ensure!(qkv.elem_count() == 3 * heads * head_dim, "qkv elem_count mismatch");
    ensure!(inv_freq.dims1()? == head_dim / 2, "inv_freq len != head_dim / 2");
    ensure!(k_cache.dims3()? == (heads, context, head_dim), "k_cache shape mismatch");
    ensure!(v_cache.dims3()? == (heads, context, head_dim), "v_cache shape mismatch");
    ensure!(
        i32::try_from(slot).is_ok()
            && i32::try_from(heads).is_ok()
            && i32::try_from(context).is_ok()
            && i32::try_from(head_dim).is_ok(),
        "stt qkv_rope_ring dims overflow i32"
    );
    let ((qs, ql), (fs, fl), (ks, kl), (vs, vl)) = (
        qkv.storage_and_layout(),
        inv_freq.storage_and_layout(),
        k_cache.storage_and_layout(),
        v_cache.storage_and_layout(),
    );
    let (qc, fc, kc, vc) = (
        as_cuda(&qs, "stt_qkv_rope_ring")?,
        as_cuda(&fs, "stt_qkv_rope_ring")?,
        as_cuda(&ks, "stt_qkv_rope_ring")?,
        as_cuda(&vs, "stt_qkv_rope_ring")?,
    );
    let dev = qc.device.clone();
    check_same_device(&dev, &[fc, kc, vc], "stt_qkv_rope_ring")?;
    set_device(&dev)?;
    let stream = dev.cuda_stream();
    let mut q_out = alloc_slice(&dev, dtype, heads * head_dim)?;
    {
        let (qkvp, _gq) = const_ptr(qc, ql, &stream, dtype)?;
        let (fp, _gf) = const_ptr(fc, fl, &stream, DType::F32)?;
        // Safety (single-stream exclusive ownership): `k_cache` and `v_cache` are private ring buffers
        // inside `RotatingKvCache`, accessed solely via `&mut self` on `dev.cuda_stream()` (the same
        // stream used by all subsequent attention matmuls), so FIFO stream ordering guarantees no
        // cross-stream read/write race.
        let (kp, _gk) = const_ptr(kc, kl, &stream, dtype)?;
        let (vp, _gv) = const_ptr(vc, vl, &stream, dtype)?;
        let (op, _go) = slice_mut_ptr(&mut q_out, &stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => stt_qkv_rope_ring_f32(
                    qkvp, fp as *const f32, op, kp as *mut c_void, vp as *mut c_void,
                    pos, slot as c_int, heads as c_int, context as c_int, head_dim as c_int, stream_ptr(&stream),
                ),
                DType::BF16 => stt_qkv_rope_ring_bf16(
                    qkvp, fp as *const f32, op, kp as *mut c_void, vp as *mut c_void,
                    pos, slot as c_int, heads as c_int, context as c_int, head_dim as c_int, stream_ptr(&stream),
                ),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "stt_qkv_rope_ring")?;
    }
    Ok(cuda_tensor(&dev, q_out, (heads, 1, head_dim)))
}

/// Fused `silu(gate_up[0..hidden]) * gate_up[hidden..2*hidden]` -> `[1, hidden]`.
pub(crate) fn silu_mul(gate_up: &Tensor, hidden: usize) -> Result<Tensor> {
    let gate_up = contig(gate_up)?;
    let dtype = gate_up.dtype();
    ensure!(matches!(dtype, DType::F32 | DType::BF16), "stt silu_mul supports F32/BF16, got {dtype:?}");
    ensure!(hidden > 0 && gate_up.elem_count() == 2 * hidden, "stt silu_mul shape mismatch");
    ensure!(i32::try_from(hidden).is_ok(), "stt silu_mul hidden overflows i32");
    let (gs, gl) = gate_up.storage_and_layout();
    let gc = as_cuda(&gs, "stt_silu_mul")?;
    let dev = gc.device.clone();
    set_device(&dev)?;
    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, dtype, hidden)?;
    {
        let (gp, _gg) = const_ptr(gc, gl, &stream, dtype)?;
        let (op, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => stt_silu_mul_f32(gp, op, hidden as c_int, stream_ptr(&stream)),
                DType::BF16 => stt_silu_mul_bf16(gp, op, hidden as c_int, stream_ptr(&stream)),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "stt_silu_mul")?;
    }
    Ok(cuda_tensor(&dev, out_slice, (1, hidden)))
}

/// Fused `argmax(logits)` + `softmax(extra2)[0]` packed into ONE 8-byte D2H sync.
pub(crate) fn pack_step_output(logits: &Tensor, extra2: &Tensor) -> Result<(u32, f32)> {
    let (logits, extra2) = (contig(logits)?, contig(extra2)?);
    let dtype = logits.dtype();
    ensure!(
        matches!(dtype, DType::F32 | DType::BF16) && extra2.dtype() == dtype,
        "stt pack_step_output expects matching F32/BF16"
    );
    let vocab = logits.dims1()?;
    let extra_dim = extra2.dims1()?;
    ensure!(vocab > 0 && extra_dim > 0, "empty logits/extra2");
    ensure!(i32::try_from(vocab).is_ok() && i32::try_from(extra_dim).is_ok(), "stt pack_out dims overflow i32");
    let ((ls, ll), (es, el)) = (logits.storage_and_layout(), extra2.storage_and_layout());
    let (lc, ec) = (as_cuda(&ls, "stt_pack_out")?, as_cuda(&es, "stt_pack_out")?);
    let dev = lc.device.clone();
    check_same_device(&dev, &[ec], "stt_pack_out")?;
    set_device(&dev)?;
    let stream = dev.cuda_stream();
    let mut out_slice = alloc_slice(&dev, DType::F32, 2)?;
    {
        let (lp, _gl) = const_ptr(lc, ll, &stream, dtype)?;
        let (ep, _ge) = const_ptr(ec, el, &stream, dtype)?;
        let (op, _go) = slice_mut_ptr(&mut out_slice, &stream);
        let rc = unsafe {
            match dtype {
                DType::F32 => stt_pack_out_f32(lp, ep, op as *mut f32, vocab as c_int, extra_dim as c_int, stream_ptr(&stream)),
                DType::BF16 => stt_pack_out_bf16(lp, ep, op as *mut f32, vocab as c_int, extra_dim as c_int, stream_ptr(&stream)),
                _ => unreachable!(),
            }
        };
        check_cuda(rc, "stt_pack_out")?;
    }
    let out_tensor = cuda_tensor(&dev, out_slice, (2,));
    let pair = out_tensor.to_device(&candle_core::Device::Cpu)?.to_vec1::<f32>()?;
    Ok((pair[0].to_bits(), pair[1]))
}
