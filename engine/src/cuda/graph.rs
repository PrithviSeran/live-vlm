//! Zero-allocation single-graph decode (`cudaGraphExec_t`) for Qwen4 `T = 1` (Stage P2.6),
//! plus shared RAII handles, scratch arena, and weight-pinning utilities used by `mtp.rs`.

use super::state::CudaState;
use super::{
    check_cuda, contig, graph_launch, memcpy_d2d_async, memcpy_d2h_sync, memcpy_h2d_async, set_device, storage_const_ptr, stream_ptr,
};
use anyhow::{Result, bail, ensure};
use candle_core::backend::BackendDevice;
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, DeviceRepr, ValidAsZeroBits};
use candle_core::{CudaDevice, DType, Storage, Tensor};
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

/// Maximum batch/verify `M` routed to our custom `qwen4_gemv_bf16` kernel when `N >= 2048`
/// (`ENGINE_GEMV_MAX_M`, default `3`, so `M >= 4 && N >= 2048` uses cuBLAS Tensor Cores;
/// set `ENGINE_GEMV_MAX_M=8` on H200 to A/B pure GEMV against cuBLAS for `M = 4, 6, 8`).
fn gemv_max_m() -> usize {
    static MAX_M: OnceLock<usize> = OnceLock::new();
    *MAX_M.get_or_init(|| {
        std::env::var("ENGINE_GEMV_MAX_M")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(3)
            .min(8)
    })
}

pub(super) const CUBLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
pub(super) const HOST_NGRAM_OFFSET: usize = 64;
const HOST_RING_SLOTS: usize = 16;

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct DecodeStepParams {
    pub token_id: u32,
    pub pos: [u32; 3],
    pub past_len: i32,
    pub last2: [u32; 2],
}
pub(super) const DECODE_PARAMS_LAST2_OFFSET: u64 = 20;

// ---------------------------------------------------------------- Public Plan Specs

pub struct StreamMixSpec {
    pub norm_scale: Tensor,
    pub down_and_back: Tensor,
    pub up: Tensor,
    pub lowrank: usize,
    pub has_back: bool,
    pub streams: usize,
    pub eps: f64,
}

pub struct NgramGpuSpec {
    pub gpu_parts: Vec<Tensor>,
    pub part_rows: usize,
    pub width: usize,
    pub per_ngram: usize,
    pub eos: u32,
    pub multipliers: Vec<i64>,
    pub sizes: Vec<i64>,
    pub offsets: Vec<i64>,
}

pub struct NgramSpec {
    pub key_w: Tensor,
    pub val_w: Tensor,
    pub key_scale: Tensor,
    pub query_scale: Tensor,
    pub conv_scale: Tensor,
    pub conv_w: Tensor,
    pub ngram_in: usize,
    pub streams: usize,
    pub dilation: usize,
    pub eps: f64,
    pub gpu_table: Option<NgramGpuSpec>,
}

pub struct RecurrentSpec {
    pub in_proj_all: Tensor,
    pub out_w: Tensor,
    pub conv_w: Tensor,
    pub decay: Tensor,
    pub dt_bias: Tensor,
    pub norm: Tensor,
    pub key_heads: usize,
    pub heads: usize,
    pub kd: usize,
    pub vd: usize,
    pub eps: f64,
}

pub struct AttentionSpec {
    pub qkv_search_proj: Tensor,
    pub out_w: Tensor,
    pub q_scale: Tensor,
    pub k_scale: Tensor,
    pub sq_scale: Tensor,
    pub sk_scale: Tensor,
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub search_heads: usize,
    pub search_dim: usize,
    pub limit: usize,
    pub group: usize,
    pub eps: f64,
}

pub struct MoeSpec {
    pub router_and_sg_w: Tensor,
    pub gate_up: Tensor,
    pub down: Tensor,
    pub shared_gate_up: Tensor,
    pub shared_down: Tensor,
    pub num_experts: usize,
    pub top_k: usize,
    pub inner: usize,
}

pub enum MixerSpec {
    Recurrent(RecurrentSpec),
    Attention(AttentionSpec),
}

pub struct LayerSpec {
    pub ngram: Option<NgramSpec>,
    pub mix_in: StreamMixSpec,
    pub mixer: MixerSpec,
    pub moe_in: StreamMixSpec,
    pub moe: MoeSpec,
}

pub struct DecodePlanSpec {
    pub dtype: DType,
    pub hidden: usize,
    pub hc_count: usize,
    pub vocab_size: usize,
    pub rotary: usize,
    pub inv_freq: Vec<(usize, f32)>,
    pub embed: Tensor,
    pub layers: Vec<LayerSpec>,
    pub last_mix: StreamMixSpec,
    pub lm_head_w: Tensor,
}

// ---------------------------------------------------------------- Shared RAII Handles & Arena (graph + mtp)

pub(super) fn check_cublas(code: c_int, ctx: &str) -> Result<()> {
    if code == 0 { Ok(()) } else { bail!("cuBLAS error in {ctx} (status {code})") }
}

pub(super) fn tensor_dev_ptr(t: &Tensor, expected_dtype: DType, dev: &CudaDevice) -> Result<(Tensor, u64)> {
    let t = contig(t)?;
    ensure!(t.dtype() == expected_dtype, "graph weight dtype mismatch: {:?} vs {expected_dtype:?}", t.dtype());
    let stream = dev.cuda_stream();
    let p = {
        let (s, l) = t.storage_and_layout();
        let Storage::Cuda(c) = &*s else { bail!("graph weight must reside on CUDA"); };
        ensure!(dev.same_device(&c.device), "graph weight on wrong CUDA device");
        let (p, _g) = storage_const_ptr(c, l, &stream, expected_dtype)?;
        p as u64
    };
    Ok((t, p))
}

pub(super) struct CudaGraphExec(*mut c_void);

impl CudaGraphExec {
    pub(super) fn capture(stream: *mut c_void, name: &str, body: impl FnOnce() -> Result<()>) -> Result<Self> {
        check_cuda(unsafe { super::qwen4_graph_begin_capture(stream) }, &format!("begin_capture({name})"))?;
        if let Err(e) = body() {
            unsafe { super::qwen4_graph_abort_capture(stream) };
            return Err(e);
        }
        let mut exec = std::ptr::null_mut();
        check_cuda(unsafe { super::qwen4_graph_end_capture_and_instantiate(stream, &mut exec) }, &format!("end_capture({name})"))?;
        Ok(Self(exec))
    }

    pub(super) fn launch(&self, stream: *mut c_void, ctx: &str) -> Result<()> {
        graph_launch(self.0, stream, ctx)
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { let _ = super::qwen4_graph_destroy(self.0); }
        }
    }
}

pub(super) struct CublasHandle(*mut c_void);

unsafe impl Send for CublasHandle {}

impl CublasHandle {
    pub(super) fn new(ws_addr: u64, ws_bytes: usize, stream: *mut c_void) -> Result<Self> {
        let mut handle = std::ptr::null_mut();
        check_cublas(unsafe { super::qwen4_cublas_create(&mut handle, ws_addr as *mut c_void, ws_bytes, stream) }, "qwen4_cublas_create")?;
        Ok(Self(handle))
    }

    pub(super) fn raw(&self) -> *mut c_void {
        self.0
    }

    pub(super) fn set_stream(&self, stream: *mut c_void) -> Result<()> {
        check_cublas(unsafe { super::qwen4_cublas_set_stream(self.0, stream) }, "cublasSetStream")
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm(&self, trans_w: c_int, x: u64, w: u64, y: u64, m: usize, n: usize, k: usize, dtype: DType) -> Result<()> {
        let is_bf16 = c_int::from(dtype == DType::BF16);
        check_cublas(
            unsafe {
                super::qwen4_cublas_gemm(
                    self.0, trans_w, x as *const c_void, w as *const c_void, y as *mut c_void,
                    m as c_int, n as c_int, k as c_int, is_bf16,
                )
            },
            "qwen4_cublas_gemm",
        )
    }

    /// Native `[N, K]` linear projection (`y[m, n] = x[m, k] @ w_nk[n, k]^T`):
    /// dispatches small-M BF16 (`1 <= m <= 8`) to our high-bandwidth `qwen4_gemv_bf16` kernel
    /// unless `m > ENGINE_GEMV_MAX_M && n >= 2048` (where cuBLAS `trans_w = 1` Tensor Cores win),
    /// and falls back to cuBLAS `trans_w = 1` for F32 / unaligned / `m > 8`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn linear_nk(
        &self, x: u64, w_nk: u64, y: u64, m: usize, n: usize, k: usize, dtype: DType, stream: *mut c_void,
    ) -> Result<()> {
        let use_gemv = dtype == DType::BF16
            && (1..=8).contains(&m)
            && (m <= gemv_max_m() || n < 2048)
            && (k & 7) == 0
            && (x & 15) == 0
            && (w_nk & 15) == 0;
        if use_gemv {
            check_cuda(
                unsafe {
                    super::qwen4_gemv_bf16(
                        x as *const c_void, w_nk as *const c_void, y as *mut c_void,
                        m as c_int, n as c_int, k as c_int, stream,
                    )
                },
                "qwen4_gemv_bf16",
            )
        } else {
            self.gemm(1, x, w_nk, y, m, n, k, dtype)
        }
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { let _ = super::qwen4_cublas_destroy(self.0); }
        }
    }
}

pub(super) struct PinnedHostBuf(*mut u8);

impl PinnedHostBuf {
    pub(super) fn new(bytes: usize, ctx: &str) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check_cuda(unsafe { super::qwen4_cuda_malloc_host(&mut raw, bytes) }, ctx)?;
        Ok(Self(raw as *mut u8))
    }

    pub(super) fn as_ptr(&self) -> *mut u8 {
        self.0
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { let _ = super::qwen4_cuda_free_host(self.0 as *mut c_void); }
        }
    }
}

pub(super) struct CudaRawStream(*mut c_void);

impl CudaRawStream {
    pub(super) fn new_nonblocking() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check_cuda(unsafe { super::qwen4_cuda_stream_create_nonblocking(&mut raw) }, "cudaStreamCreateWithFlags")?;
        Ok(Self(raw))
    }

    pub(super) fn raw(&self) -> *mut c_void {
        self.0
    }

    pub(super) fn sync(&self, ctx: &str) -> Result<()> {
        check_cuda(unsafe { super::qwen4_cuda_stream_sync(self.0) }, ctx)
    }
}

impl Drop for CudaRawStream {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = super::qwen4_cuda_stream_sync(self.0);
                let _ = super::qwen4_cuda_stream_destroy(self.0);
            }
        }
    }
}

struct CudaEventNoTiming(*mut c_void);

impl CudaEventNoTiming {
    fn new() -> Result<Self> {
        let mut ev = std::ptr::null_mut();
        check_cuda(unsafe { super::qwen4_cuda_event_create_notiming(&mut ev) }, "cudaEventCreateWithFlags")?;
        Ok(Self(ev))
    }

    fn sync(&self) -> Result<()> {
        check_cuda(unsafe { super::qwen4_cuda_event_sync(self.0) }, "event_sync")
    }

    fn record(&self, stream: *mut c_void) -> Result<()> {
        check_cuda(unsafe { super::qwen4_cuda_event_record(self.0, stream) }, "event_record")
    }
}

impl Drop for CudaEventNoTiming {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { let _ = super::qwen4_cuda_event_destroy(self.0); }
        }
    }
}

#[derive(Default)]
pub(super) struct ScratchArena {
    u8s: Vec<CudaSlice<u8>>,
    f32s: Vec<CudaSlice<f32>>,
    i32s: Vec<CudaSlice<i32>>,
    u32s: Vec<CudaSlice<u32>>,
}

impl ScratchArena {
    fn alloc_in<T: DeviceRepr + ValidAsZeroBits>(dev: &CudaDevice, vec: &mut Vec<CudaSlice<T>>, len: usize, min_len: usize) -> Result<u64> {
        let slice = dev.alloc_zeros::<T>(len.max(min_len))?;
        let ptr = {
            let st = dev.cuda_stream();
            let (p, _) = slice.device_ptr(&st);
            p
        };
        vec.push(slice);
        Ok(ptr)
    }

    pub(super) fn alloc_u8(&mut self, dev: &CudaDevice, bytes: usize) -> Result<u64> {
        Self::alloc_in(dev, &mut self.u8s, bytes, 256)
    }

    pub(super) fn alloc_f32(&mut self, dev: &CudaDevice, len: usize) -> Result<u64> {
        Self::alloc_in(dev, &mut self.f32s, len, 16)
    }

    pub(super) fn alloc_i32(&mut self, dev: &CudaDevice, len: usize) -> Result<u64> {
        Self::alloc_in(dev, &mut self.i32s, len, 16)
    }

    pub(super) fn alloc_u32(&mut self, dev: &CudaDevice, len: usize) -> Result<u64> {
        Self::alloc_in(dev, &mut self.u32s, len, 16)
    }

    pub(super) fn upload_inv_freq(&mut self, dev: &CudaDevice, inv_freq: &[(usize, f32)]) -> Result<(u64, u64)> {
        let mut axes: Vec<i32> = inv_freq.iter().map(|&(a, _)| a as i32).collect();
        let mut freqs: Vec<f32> = inv_freq.iter().map(|&(_, f)| f).collect();
        if axes.is_empty() {
            axes.push(0);
            freqs.push(0.0);
        }
        let d_axis = dev.clone_htod(&axes)?;
        let d_freq = dev.clone_htod(&freqs)?;
        let (pa, pf) = {
            let st = dev.cuda_stream();
            (d_axis.device_ptr(&st).0, d_freq.device_ptr(&st).0)
        };
        self.i32s.push(d_axis);
        self.f32s.push(d_freq);
        Ok((pa, pf))
    }
}

// ---------------------------------------------------------------- Shared Pinned Weight Tables

pub(super) struct SmPtrs {
    pub scale: u64,
    pub db: u64,
    pub up: u64,
    pub lowrank: usize,
    pub streams: usize,
    pub eps: f32,
}

pub(super) struct NgramGpuPtrs {
    pub shard_ptrs: u64,
    pub multipliers: u64,
    pub sizes: u64,
    pub offsets: u64,
    pub num_heads: usize,
    pub per_ngram: usize,
    pub width: usize,
    pub part_rows: usize,
    pub eos: u32,
    _d_shard_ptrs: CudaSlice<u64>,
    _d_multipliers: CudaSlice<i64>,
    _d_sizes: CudaSlice<i64>,
    _d_offsets: CudaSlice<i64>,
}

pub(super) struct NgramPtrs {
    pub key_w: u64,
    pub val_w: u64,
    pub key_scale: u64,
    pub query_scale: u64,
    pub conv_scale: u64,
    pub conv_w: u64,
    pub ngram_in: usize,
    pub kernel_size: usize,
    pub streams: usize,
    pub dilation: usize,
    pub eps: f32,
    pub gpu: Option<NgramGpuPtrs>,
}

pub(super) struct RecPtrs {
    pub rec_idx: usize,
    pub in_proj_all: u64,
    pub out_w: u64,
    pub conv_w: u64,
    pub decay: u64,
    pub dt_bias: u64,
    pub norm: u64,
    pub key_heads: usize,
    pub heads: usize,
    pub kd: usize,
    pub vd: usize,
    pub kernel_size: usize,
    pub eps: f32,
}

pub(super) struct AttnPtrs {
    pub attn_idx: usize,
    pub qkv_search_proj: u64,
    pub out_w: u64,
    pub q_scale: u64,
    pub k_scale: u64,
    pub sq_scale: u64,
    pub sk_scale: u64,
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub search_heads: usize,
    pub search_dim: usize,
    pub limit: usize,
    pub group: usize,
    pub eps: f32,
}

impl AttnPtrs {
    pub(super) fn proj_cols(&self) -> usize {
        self.heads * 2 * self.dim + 2 * self.kv_heads * self.dim + (self.search_heads + 1) * self.search_dim
    }
}

pub(super) enum MixerPtrs {
    Rec(RecPtrs),
    Attn(AttnPtrs),
}

pub(super) struct MoePtrs {
    pub router_sg: u64,
    pub gate_up: u64,
    pub down: u64,
    pub shared_gu: u64,
    pub shared_down: u64,
    pub num_experts: usize,
    pub top_k: usize,
    pub inner: usize,
}

pub(super) struct LayerPtrs {
    pub ngram: Option<NgramPtrs>,
    pub mix_in: SmPtrs,
    pub mixer: MixerPtrs,
    pub moe_in: SmPtrs,
    pub moe: MoePtrs,
}

pub(super) struct ModelMaxDims {
    pub lowrank: usize,
    pub ngram_in: usize,
    pub has_ngram: bool,
    pub gdn_proj: usize,
    pub gdn_qkv: usize,
    pub gdn_z: usize,
    pub attn_proj: usize,
    pub attn_q: usize,
    pub attn_sq: usize,
    pub attn_heads: usize,
    pub attn_dim: usize,
    pub attn_sel: usize,
    pub attn_complete_groups: usize,
    pub moe_experts: usize,
    pub moe_top_k: usize,
    pub moe_inner: usize,
    pub moe_inter: usize,
}

pub(super) struct PinnedDecodeModel {
    pub embed_p: u64,
    pub lm_head_p: u64,
    pub last_mix: SmPtrs,
    pub layers: Vec<LayerPtrs>,
    pub max: ModelMaxDims,
    pub keep_alive: Vec<Tensor>,
}

pub(super) fn pin_sm(sm: &StreamMixSpec, dtype: DType, dev: &CudaDevice, keep: &mut Vec<Tensor>) -> Result<SmPtrs> {
    let mut pin = |t: &Tensor, dt: DType| -> Result<u64> {
        let (kept, addr) = tensor_dev_ptr(t, dt, dev)?;
        keep.push(kept);
        Ok(addr)
    };
    Ok(SmPtrs {
        scale: pin(&sm.norm_scale, DType::F32)?,
        db: pin(&sm.down_and_back, dtype)?,
        up: pin(&sm.up, dtype)?,
        lowrank: sm.lowrank,
        streams: sm.streams,
        eps: sm.eps as f32,
    })
}

pub(super) fn pin_attn(a: &AttentionSpec, attn_idx: usize, dtype: DType, dev: &CudaDevice, keep: &mut Vec<Tensor>) -> Result<AttnPtrs> {
    let mut pin = |t: &Tensor, dt: DType| -> Result<u64> {
        let (kept, addr) = tensor_dev_ptr(t, dt, dev)?;
        keep.push(kept);
        Ok(addr)
    };
    Ok(AttnPtrs {
        attn_idx,
        qkv_search_proj: pin(&a.qkv_search_proj, dtype)?,
        out_w: pin(&a.out_w, dtype)?,
        q_scale: pin(&a.q_scale, DType::F32)?,
        k_scale: pin(&a.k_scale, DType::F32)?,
        sq_scale: pin(&a.sq_scale, DType::F32)?,
        sk_scale: pin(&a.sk_scale, DType::F32)?,
        heads: a.heads,
        kv_heads: a.kv_heads,
        dim: a.dim,
        search_heads: a.search_heads,
        search_dim: a.search_dim,
        limit: a.limit,
        group: a.group,
        eps: a.eps as f32,
    })
}

pub(super) fn pin_moe(m: &MoeSpec, dtype: DType, dev: &CudaDevice, keep: &mut Vec<Tensor>) -> Result<MoePtrs> {
    let mut pin = |t: &Tensor, dt: DType| -> Result<u64> {
        let (kept, addr) = tensor_dev_ptr(t, dt, dev)?;
        keep.push(kept);
        Ok(addr)
    };
    Ok(MoePtrs {
        router_sg: pin(&m.router_and_sg_w, dtype)?,
        gate_up: pin(&m.gate_up, dtype)?,
        down: pin(&m.down, dtype)?,
        shared_gu: pin(&m.shared_gate_up, dtype)?,
        shared_down: pin(&m.shared_down, dtype)?,
        num_experts: m.num_experts,
        top_k: m.top_k,
        inner: m.inner,
    })
}

impl PinnedDecodeModel {
    pub(super) fn pin(spec: &DecodePlanSpec, dev: &CudaDevice, cap: usize) -> Result<Self> {
        let dtype = spec.dtype;
        let mut keep = Vec::new();
        let (k_emb, embed_p) = tensor_dev_ptr(&spec.embed, dtype, dev)?;
        let (k_lm, lm_head_p) = tensor_dev_ptr(&spec.lm_head_w, dtype, dev)?;
        keep.push(k_emb);
        keep.push(k_lm);
        let last_mix = pin_sm(&spec.last_mix, dtype, dev, &mut keep)?;

        let mut max = ModelMaxDims {
            lowrank: spec.last_mix.lowrank,
            ngram_in: 0,
            has_ngram: false,
            gdn_proj: 0,
            gdn_qkv: 0,
            gdn_z: 0,
            attn_proj: 0,
            attn_q: 0,
            attn_sq: 0,
            attn_heads: 0,
            attn_dim: 0,
            attn_sel: 0,
            attn_complete_groups: 1,
            moe_experts: 0,
            moe_top_k: 0,
            moe_inner: 0,
            moe_inter: 0,
        };

        let mut layers = Vec::with_capacity(spec.layers.len());
        let (mut r_i, mut a_i) = (0usize, 0usize);
        for l in &spec.layers {
            max.lowrank = max.lowrank.max(l.mix_in.lowrank).max(l.moe_in.lowrank);
            let ngram = match &l.ngram {
                Some(n) => {
                    max.has_ngram = true;
                    max.ngram_in = max.ngram_in.max(n.ngram_in);
                    let mut pin = |t: &Tensor, dt: DType| -> Result<u64> {
                        let (kept, addr) = tensor_dev_ptr(t, dt, dev)?;
                        keep.push(kept);
                        Ok(addr)
                    };
                    let gpu = match &n.gpu_table {
                        Some(gt) => {
                            let mut ptrs = Vec::with_capacity(gt.gpu_parts.len());
                            for p in &gt.gpu_parts {
                                ptrs.push(pin(p, dtype)?);
                            }
                            let d_shard_ptrs = dev.clone_htod(&ptrs)?;
                            let d_multipliers = dev.clone_htod(&gt.multipliers)?;
                            let d_sizes = dev.clone_htod(&gt.sizes)?;
                            let d_offsets = dev.clone_htod(&gt.offsets)?;
                            let st = dev.cuda_stream();
                            let (sp, mp, szp, op) = (
                                d_shard_ptrs.device_ptr(&st).0,
                                d_multipliers.device_ptr(&st).0,
                                d_sizes.device_ptr(&st).0,
                                d_offsets.device_ptr(&st).0,
                            );
                            Some(NgramGpuPtrs {
                                shard_ptrs: sp,
                                multipliers: mp,
                                sizes: szp,
                                offsets: op,
                                num_heads: gt.sizes.len(),
                                per_ngram: gt.per_ngram,
                                width: gt.width,
                                part_rows: gt.part_rows,
                                eos: gt.eos,
                                _d_shard_ptrs: d_shard_ptrs,
                                _d_multipliers: d_multipliers,
                                _d_sizes: d_sizes,
                                _d_offsets: d_offsets,
                            })
                        }
                        None => None,
                    };
                    Some(NgramPtrs {
                        key_w: pin(&n.key_w, dtype)?,
                        val_w: pin(&n.val_w, dtype)?,
                        key_scale: pin(&n.key_scale, DType::F32)?,
                        query_scale: pin(&n.query_scale, DType::F32)?,
                        conv_scale: pin(&n.conv_scale, DType::F32)?,
                        conv_w: pin(&n.conv_w, dtype)?,
                        ngram_in: n.ngram_in,
                        kernel_size: n.conv_w.dim(0)?,
                        streams: n.streams,
                        dilation: n.dilation,
                        eps: n.eps as f32,
                        gpu,
                    })
                }
                None => None,
            };
            let mix_in = pin_sm(&l.mix_in, dtype, dev, &mut keep)?;
            let mixer = match &l.mixer {
                MixerSpec::Recurrent(r) => {
                    let qkv = 2 * r.key_heads * r.kd + r.heads * r.vd;
                    let z = r.heads * r.vd;
                    max.gdn_proj = max.gdn_proj.max(qkv + z + 2 * r.heads);
                    max.gdn_qkv = max.gdn_qkv.max(qkv);
                    max.gdn_z = max.gdn_z.max(z);
                    let mut pin = |t: &Tensor, dt: DType| -> Result<u64> {
                        let (kept, addr) = tensor_dev_ptr(t, dt, dev)?;
                        keep.push(kept);
                        Ok(addr)
                    };
                    let rec = RecPtrs {
                        rec_idx: r_i,
                        in_proj_all: pin(&r.in_proj_all, dtype)?,
                        out_w: pin(&r.out_w, dtype)?,
                        conv_w: pin(&r.conv_w, dtype)?,
                        decay: pin(&r.decay, DType::F32)?,
                        dt_bias: pin(&r.dt_bias, DType::F32)?,
                        norm: pin(&r.norm, DType::F32)?,
                        key_heads: r.key_heads,
                        heads: r.heads,
                        kd: r.kd,
                        vd: r.vd,
                        kernel_size: r.conv_w.dim(0)?,
                        eps: r.eps as f32,
                    };
                    r_i += 1;
                    MixerPtrs::Rec(rec)
                }
                MixerSpec::Attention(a) => {
                    let ap = pin_attn(a, a_i, dtype, dev, &mut keep)?;
                    max.attn_proj = max.attn_proj.max(ap.proj_cols());
                    max.attn_q = max.attn_q.max(a.heads * a.dim);
                    max.attn_sq = max.attn_sq.max(a.search_heads * a.search_dim);
                    max.attn_heads = max.attn_heads.max(a.heads);
                    max.attn_dim = max.attn_dim.max(a.dim);
                    max.attn_sel = max.attn_sel.max((a.limit / a.group).max(1));
                    max.attn_complete_groups = max.attn_complete_groups.max((cap / a.group).max(1));
                    a_i += 1;
                    MixerPtrs::Attn(ap)
                }
            };
            let moe_in = pin_sm(&l.moe_in, dtype, dev, &mut keep)?;
            let moe = pin_moe(&l.moe, dtype, dev, &mut keep)?;
            max.moe_experts = max.moe_experts.max(l.moe.num_experts);
            max.moe_top_k = max.moe_top_k.max(l.moe.top_k);
            max.moe_inner = max.moe_inner.max(l.moe.inner);
            max.moe_inter = max.moe_inter.max((l.moe.top_k + 1) * l.moe.inner);
            layers.push(LayerPtrs { ngram, mix_in, mixer, moe_in, moe });
        }

        Ok(Self { embed_p, lm_head_p, last_mix, layers, max, keep_alive: keep })
    }
}

// ---------------------------------------------------------------- CudaDecodePlan

/// Owns static scratch buffers, a dedicated cuBLAS handle with static workspace, pinned host staging,
/// and two instantiated CUDA Graphs (`step_graph` and `step_and_pick_graph`) bound to one `CudaState`.
pub struct CudaDecodePlan {
    dev: CudaDevice,
    dtype: DType,
    hidden: usize,
    vocab_size: usize,
    ngram_e_bytes: usize,
    active_buf_addr: u64,

    // Handles dropped before GPU scratch/weights (after Drop::drop syncs the stream).
    step_exec: CudaGraphExec,
    step_pick_exec: CudaGraphExec,
    _cublas: CublasHandle,
    slot_events: Vec<CudaEventNoTiming>,
    host_pinned: PinnedHostBuf,
    host_slot_stride: usize,
    host_ring_idx: usize,

    // Directly written/read device buffers
    d_params: CudaSlice<u8>,
    d_x_in: CudaSlice<u8>,
    d_ngram_e: CudaSlice<u8>,
    d_next_token: CudaSlice<u32>,

    // Kept alive for the lifetime of the captured graphs
    _arena: ScratchArena,
    _keep_alive: Vec<Tensor>,
    _keep_ngram_gpu: Vec<NgramGpuPtrs>,
}

// Exclusive ownership of CUDA graph/cuBLAS handles and pinned memory; `set_device` is called before every use.
unsafe impl Send for CudaDecodePlan {}

impl Drop for CudaDecodePlan {
    fn drop(&mut self) {
        let _ = set_device(&self.dev);
        let _ = self.dev.cuda_stream().synchronize();
    }
}

impl CudaDecodePlan {
    pub fn build(spec: &DecodePlanSpec, state: &mut CudaState) -> Result<Self> {
        let dev = state.dev.clone();
        let dtype = spec.dtype;
        ensure!(matches!(dtype, DType::F32 | DType::BF16), "CudaDecodePlan supports F32/BF16, got {dtype:?}");
        ensure!(dtype == state.layout.dtype, "CudaDecodePlan dtype mismatch with CudaState");
        ensure!(
            spec.layers.iter().all(|l| l.mix_in.has_back && l.moe_in.has_back) && !spec.last_mix.has_back,
            "CudaDecodePlan expects layer StreamMix has_back=true and last_mix has_back=false"
        );
        set_device(&dev)?;

        let dt_b = dtype.size_in_bytes();
        let (hidden, hc, rotary, vocab) = (spec.hidden, spec.hc_count, spec.rotary, spec.vocab_size);
        let wide = hc * hidden;
        let pinned = PinnedDecodeModel::pin(spec, &dev, state.layout.cap)?;
        let m = &pinned.max;

        let ngram_e_bytes = m.ngram_in * dt_b;
        let host_slot_stride = (HOST_NGRAM_OFFSET + ngram_e_bytes.max(64) + 63) & !63;
        let host_pinned = PinnedHostBuf::new(host_slot_stride * HOST_RING_SLOTS, "cudaMallocHost")?;
        let slot_events: Vec<CudaEventNoTiming> = (0..HOST_RING_SLOTS).map(|_| CudaEventNoTiming::new()).collect::<Result<_>>()?;

        let mut arena = ScratchArena::default();
        let p_cublas_ws = arena.alloc_u8(&dev, CUBLAS_WORKSPACE_BYTES)?;
        let (p_inv_axis, p_inv_freq) = arena.upload_inv_freq(&dev, &spec.inv_freq)?;

        let mut d_params = dev.alloc_zeros::<u8>(64)?;
        let mut d_x_in = dev.alloc_zeros::<u8>((hidden * dt_b).max(16))?;
        let mut d_ngram_e = dev.alloc_zeros::<u8>(ngram_e_bytes.max(16))?;
        let mut d_next_token = dev.alloc_zeros::<u32>(1)?;

        let p_h_a = arena.alloc_u8(&dev, wide * dt_b)?;
        let p_h_b = arena.alloc_u8(&dev, wide * dt_b)?;
        let p_cos = arena.alloc_u8(&dev, rotary * dt_b)?;
        let p_sin = arena.alloc_u8(&dev, rotary * dt_b)?;
        let p_sm_normed = arena.alloc_u8(&dev, wide * dt_b)?;
        let p_sm_low = arena.alloc_u8(&dev, m.lowrank * dt_b)?;
        let p_mixed = arena.alloc_u8(&dev, hidden * dt_b)?;
        let p_back = arena.alloc_u8(&dev, hc * dt_b)?;
        let p_layer_out = arena.alloc_u8(&dev, hidden * dt_b)?;
        let p_ngram_k = arena.alloc_u8(&dev, wide * dt_b)?;
        let p_ngram_v = arena.alloc_u8(&dev, hidden * dt_b)?;
        let p_ngram_gated = arena.alloc_u8(&dev, wide * dt_b)?;
        let p_ngram_cin = arena.alloc_u8(&dev, wide * dt_b)?;
        let p_ngram_out = arena.alloc_u8(&dev, wide * dt_b)?;
        let p_ngram_past_tmp = arena.alloc_u8(&dev, state.layout.ngram_conv_bytes)?;
        let p_gdn_proj = arena.alloc_u8(&dev, m.gdn_proj * dt_b)?;
        let p_gdn_mixed = arena.alloc_f32(&dev, m.gdn_qkv)?;
        let p_gdn_y = arena.alloc_f32(&dev, m.gdn_z)?;
        let p_gdn_gated = arena.alloc_u8(&dev, m.gdn_z * dt_b)?;
        let p_attn_proj = arena.alloc_u8(&dev, m.attn_proj * dt_b)?;
        let p_attn_q = arena.alloc_u8(&dev, m.attn_q * dt_b)?;
        let p_attn_sq = arena.alloc_f32(&dev, m.attn_sq)?;
        let max_complete_groups = (state.layout.cap / state.layout.attn_group).max(16);
        let p_attn_scores = arena.alloc_f32(&dev, max_complete_groups)?;
        let p_attn_sel = arena.alloc_i32(&dev, m.attn_sel)?;
        let p_attn_lse = arena.alloc_f32(&dev, 64 * m.attn_heads)?;
        let p_attn_part_out = arena.alloc_f32(&dev, 64 * m.attn_heads * m.attn_dim)?;
        let p_attn_y = arena.alloc_u8(&dev, m.attn_q * dt_b)?;
        let p_moe_router = arena.alloc_u8(&dev, (m.moe_experts + 1) * dt_b)?;
        let p_moe_top_idx = arena.alloc_u32(&dev, m.moe_top_k)?;
        let p_moe_top_w = arena.alloc_f32(&dev, m.moe_top_k)?;
        let p_moe_shared_w = arena.alloc_f32(&dev, 1)?;
        let p_moe_inter = arena.alloc_u8(&dev, m.moe_inter * dt_b)?;
        let p_logits = arena.alloc_u8(&dev, vocab * dt_b)?;
        let p_am_vals = arena.alloc_f32(&dev, 256)?;
        let p_am_idxs = arena.alloc_u32(&dev, 256)?;

        let active_buf_addr = state.active_buf_device_addr();
        let stream = dev.cuda_stream();
        stream.synchronize()?;
        let cap_stream = CudaRawStream::new_nonblocking()?;
        let cublas = CublasHandle::new(p_cublas_ws, CUBLAS_WORKSPACE_BYTES, cap_stream.raw())?;

        let (step_exec, step_pick_exec) = {
            let (p_params, _g0) = d_params.device_ptr_mut(&stream);
            let (p_x_in, _g1) = d_x_in.device_ptr_mut(&stream);
            let (p_ngram_e, _g2) = d_ngram_e.device_ptr_mut(&stream);
            let (p_next_token, _g3) = d_next_token.device_ptr_mut(&stream);
            let (act_base, _ga) = state.active_buf.device_ptr_mut(&stream);
            let last_hidden_ptr = (act_base + state.layout.last_hidden_offset as u64) as *mut c_void;
            let mut slabs_guard = state.slabs.lock().unwrap_or_else(|e| e.into_inner());
            let slabs = &mut *slabs_guard;
            let (k_base, _gk) = slabs.k_slab.device_ptr_mut(&stream);
            let (v_base, _gv) = slabs.v_slab.device_ptr_mut(&stream);
            let (idx_base, _gi) = slabs.index_slab.device_ptr_mut(&stream);

            let raw_stream = cap_stream.raw();
            let gemm1 = |trans_w: c_int, x: u64, w: u64, y: u64, n: usize, k: usize| {
                cublas.gemm(trans_w, x, w, y, 1, n, k, dtype)
            };
            let linear1_nk = |x: u64, w_nk: u64, y: u64, n: usize, k: usize| {
                cublas.linear_nk(x, w_nk, y, 1, n, k, dtype, raw_stream)
            };

            // 1. Warm up every distinct cuBLAS GEMM shape before capture (caches cuBLASLt heuristics).
            let (mut warmed_rec, mut warmed_attn, mut warmed_moe, mut warmed_ngram) = (false, false, false, false);
            for l in &pinned.layers {
                if let Some(n) = &l.ngram
                    && !warmed_ngram
                {
                    gemm1(0, p_ngram_e, n.key_w, p_ngram_k, wide, n.ngram_in)?;
                    gemm1(0, p_ngram_e, n.val_w, p_ngram_v, hidden, n.ngram_in)?;
                    warmed_ngram = true;
                }
                match &l.mixer {
                    MixerPtrs::Rec(r) if !warmed_rec => {
                        let (qkv, z) = (2 * r.key_heads * r.kd + r.heads * r.vd, r.heads * r.vd);
                        linear1_nk(p_mixed, r.in_proj_all, p_gdn_proj, qkv + z + 2 * r.heads, hidden)?;
                        linear1_nk(p_gdn_gated, r.out_w, p_layer_out, hidden, z)?;
                        warmed_rec = true;
                    }
                    MixerPtrs::Attn(a) if !warmed_attn => {
                        linear1_nk(p_mixed, a.qkv_search_proj, p_attn_proj, a.proj_cols(), hidden)?;
                        linear1_nk(p_attn_y, a.out_w, p_layer_out, hidden, a.heads * a.dim)?;
                        warmed_attn = true;
                    }
                    _ => {}
                }
                if !warmed_moe {
                    linear1_nk(p_mixed, l.moe.router_sg, p_moe_router, l.moe.num_experts + 1, hidden)?;
                    warmed_moe = true;
                }
            }
            gemm1(0, p_mixed, pinned.lm_head_p, p_logits, vocab, hidden)?;
            cap_stream.sync("stream_sync(warmup)")?;

            let emit_body = |from_table: c_int, include_head: bool| -> Result<()> {
                let (mut cur_h, mut alt_h) = (p_h_a, p_h_b);
                let rc = unsafe {
                    super::qwen4_graph_embed_rope_1tok(
                        dtype, p_params as *const c_void, pinned.embed_p as *const c_void, p_x_in as *const c_void,
                        p_inv_axis as *const i32, p_inv_freq as *const f32,
                        cur_h as *mut c_void, p_cos as *mut c_void, p_sin as *mut c_void,
                        hidden as c_int, hc as c_int, rotary as c_int, from_table, raw_stream,
                    )
                };
                check_cuda(rc, "graph_embed_rope_1tok")?;

                let run_sm = |sm: &SmPtrs, h_in: u64, mixed_out: *mut c_void, back_out: *mut c_void, prenormed: bool| -> Result<()> {
                    let rc = unsafe {
                        if prenormed {
                            super::qwen4_stream_mix_decode_prenormed(
                                dtype, sm.db as *const c_void, sm.up as *const c_void,
                                p_sm_normed as *mut c_void, p_sm_low as *mut c_void, mixed_out, back_out,
                                hidden as c_int, sm.lowrank as c_int, sm.streams as c_int, raw_stream,
                            )
                        } else {
                            super::qwen4_stream_mix_decode(
                                dtype, h_in as *const c_void, sm.scale as *const c_void, sm.db as *const c_void, sm.up as *const c_void,
                                p_sm_normed as *mut c_void, p_sm_low as *mut c_void, mixed_out, back_out,
                                hidden as c_int, sm.lowrank as c_int, sm.streams as c_int, sm.eps, raw_stream,
                            )
                        }
                    };
                    check_cuda(rc, "graph_stream_mix")
                };

                let run_add_back = |h_in: u64, h_out: u64| -> Result<()> {
                    let rc = unsafe {
                        super::qwen4_add_back(
                            dtype, h_in as *const c_void, p_layer_out as *const c_void, p_back as *const c_void,
                            h_out as *mut c_void, 1, hidden as c_int, hc as c_int, raw_stream,
                        )
                    };
                    check_cuda(rc, "graph_add_back")
                };

                let run_add_back_hc_norm = |h_in: u64, h_out: u64, next_sm: &SmPtrs| -> Result<()> {
                    let rc = unsafe {
                        super::qwen4_add_back_hc_norm(
                            dtype, h_in as *const c_void, p_layer_out as *const c_void, p_back as *const c_void,
                            next_sm.scale as *const c_void, h_out as *mut c_void, p_sm_normed as *mut c_void,
                            1, hidden as c_int, hc as c_int, next_sm.eps, raw_stream,
                        )
                    };
                    check_cuda(rc, "graph_add_back_hc_norm")
                };

                let mut prenormed = false;
                let mut wrote_pending_h = false;

                for (layer_idx, l) in pinned.layers.iter().enumerate() {
                    if let Some(n) = &l.ngram {
                        if let Some(ng) = &n.gpu {
                            let rc_g = unsafe {
                                super::qwen4_ngram_gather_gpu(
                                    dtype, p_params as *const u32, (p_params + DECODE_PARAMS_LAST2_OFFSET) as *const u32,
                                    ng.shard_ptrs as *const u64, ng.multipliers as *const i64,
                                    ng.sizes as *const i64, ng.offsets as *const i64,
                                    p_ngram_e as *mut c_void, 1, ng.num_heads as c_int,
                                    ng.per_ngram as c_int, ng.width as c_int, ng.part_rows, ng.eos, raw_stream,
                                )
                            };
                            check_cuda(rc_g, "graph_ngram_gather_gpu")?;
                        }
                        gemm1(0, p_ngram_e, n.key_w, p_ngram_k, wide, n.ngram_in)?;
                        gemm1(0, p_ngram_e, n.val_w, p_ngram_v, hidden, n.ngram_in)?;
                        let keep = (n.kernel_size - 1) * n.dilation;
                        let past_off = state.layout.ngram_conv_offset.expect("ngram_conv slot");
                        let past_ptr = if keep > 0 { (act_base + past_off as u64) as *mut c_void } else { std::ptr::null_mut() };
                        let in_place = keep > 0 && keep <= 16;
                        let past_out_ptr = if keep == 0 {
                            std::ptr::null_mut()
                        } else if in_place {
                            past_ptr
                        } else {
                            p_ngram_past_tmp as *mut c_void
                        };
                        let rc = unsafe {
                            super::qwen4_ngram(
                                dtype, cur_h as *const c_void, p_ngram_k as *const c_void, p_ngram_v as *const c_void,
                                n.key_scale as *const c_void, n.query_scale as *const c_void, n.conv_scale as *const c_void,
                                past_ptr as *const c_void, n.conv_w as *const c_void,
                                p_ngram_gated as *mut c_void, p_ngram_cin as *mut c_void,
                                p_ngram_out as *mut c_void, past_out_ptr,
                                1, hidden as c_int, n.streams as c_int, n.kernel_size as c_int, n.dilation as c_int, n.eps, raw_stream,
                            )
                        };
                        check_cuda(rc, "graph_ngram")?;
                        if keep > 0 && !in_place {
                            memcpy_d2d_async(past_ptr, past_out_ptr as *const c_void, state.layout.ngram_conv_bytes, raw_stream)?;
                        }
                        let rc_add = unsafe {
                            super::qwen4_graph_add_inplace(dtype, cur_h as *mut c_void, p_ngram_out as *const c_void, wide as c_int, raw_stream)
                        };
                        check_cuda(rc_add, "graph_ngram_add")?;
                        prenormed = false;
                    }

                    run_sm(&l.mix_in, cur_h, p_mixed as *mut c_void, p_back as *mut c_void, prenormed)?;
                    match &l.mixer {
                        MixerPtrs::Rec(r) => {
                            let (qkv, z) = (2 * r.key_heads * r.kd + r.heads * r.vd, r.heads * r.vd);
                            linear1_nk(p_mixed, r.in_proj_all, p_gdn_proj, qkv + z + 2 * r.heads, hidden)?;
                            let mem_ptr = (act_base + state.layout.rec_mem_offsets[r.rec_idx] as u64) as *mut c_void;
                            let conv_ptr = if r.kernel_size > 1 {
                                (act_base + state.layout.rec_conv_offsets[r.rec_idx] as u64) as *mut c_void
                            } else {
                                std::ptr::null_mut()
                            };
                            let rc = unsafe {
                                super::qwen4_gdn_decode_step(
                                    dtype, p_gdn_proj as *const c_void, conv_ptr as *const c_void, r.conv_w as *const c_void,
                                    mem_ptr as *const c_void, r.decay as *const c_void, r.dt_bias as *const c_void, r.norm as *const c_void,
                                    p_gdn_mixed as *mut f32, p_gdn_y as *mut f32, p_gdn_gated as *mut c_void, mem_ptr, conv_ptr,
                                    r.key_heads as c_int, r.heads as c_int, r.kd as c_int, r.vd as c_int, r.kernel_size as c_int, r.eps, raw_stream,
                                )
                            };
                            check_cuda(rc, "graph_gdn")?;
                            linear1_nk(p_gdn_gated, r.out_w, p_layer_out, hidden, z)?;
                        }
                        MixerPtrs::Attn(a) => {
                            linear1_nk(p_mixed, a.qkv_search_proj, p_attn_proj, a.proj_cols(), hidden)?;
                            let k_ptr = (k_base + (a.attn_idx * state.layout.kv_layer_bytes) as u64) as *mut c_void;
                            let v_ptr = (v_base + (a.attn_idx * state.layout.kv_layer_bytes) as u64) as *mut c_void;
                            let idx_ptr = (idx_base + (a.attn_idx * state.layout.index_layer_elems * 4) as u64) as *mut f32;
                            let tail_ptr = (act_base + state.layout.attn_tail_offsets[a.attn_idx] as u64) as *mut c_void;
                            let rc = unsafe {
                                super::qwen4_graph_attn_1tok(
                                    dtype, p_params as *const c_void, p_attn_proj as *const c_void, p_cos as *const c_void, p_sin as *const c_void,
                                    a.q_scale as *const c_void, a.k_scale as *const c_void, a.sq_scale as *const c_void, a.sk_scale as *const c_void,
                                    p_attn_q as *mut c_void, p_attn_sq as *mut f32, p_attn_scores as *mut f32, p_attn_sel as *mut c_int,
                                    p_attn_lse as *mut f32, p_attn_part_out as *mut f32,
                                    k_ptr, v_ptr, idx_ptr, tail_ptr, p_attn_y as *mut c_void,
                                    a.heads as c_int, a.kv_heads as c_int, a.dim as c_int, a.search_heads as c_int, a.search_dim as c_int,
                                    rotary as c_int, a.limit as c_int, a.group as c_int, a.eps, raw_stream,
                                )
                            };
                            check_cuda(rc, "graph_attn_1tok")?;
                            linear1_nk(p_attn_y, a.out_w, p_layer_out, hidden, a.heads * a.dim)?;
                        }
                    }

                    // Fuse mixer add_back with this layer's `moe_in` HC-Norm.
                    run_add_back_hc_norm(cur_h, alt_h, &l.moe_in)?;
                    std::mem::swap(&mut cur_h, &mut alt_h);

                    run_sm(&l.moe_in, cur_h, p_mixed as *mut c_void, p_back as *mut c_void, true)?;
                    linear1_nk(p_mixed, l.moe.router_sg, p_moe_router, l.moe.num_experts + 1, hidden)?;
                    let rc_moe = unsafe {
                        super::qwen4_moe_decode_fused(
                            dtype, p_mixed as *const c_void, p_moe_router as *const c_void,
                            l.moe.gate_up as *const c_void, l.moe.down as *const c_void,
                            l.moe.shared_gu as *const c_void, l.moe.shared_down as *const c_void,
                            p_layer_out as *mut c_void,
                            p_moe_top_idx as *mut u32, p_moe_top_w as *mut f32, p_moe_shared_w as *mut f32,
                            p_moe_inter as *mut c_void,
                            hidden as c_int, l.moe.inner as c_int, l.moe.num_experts as c_int, l.moe.top_k as c_int, raw_stream,
                        )
                    };
                    check_cuda(rc_moe, "graph_moe")?;

                    if let Some(next_layer) = pinned.layers.get(layer_idx + 1) {
                        if next_layer.ngram.is_none() {
                            run_add_back_hc_norm(cur_h, alt_h, &next_layer.mix_in)?;
                            std::mem::swap(&mut cur_h, &mut alt_h);
                            prenormed = true;
                        } else {
                            run_add_back(cur_h, alt_h)?;
                            std::mem::swap(&mut cur_h, &mut alt_h);
                            prenormed = false;
                        }
                    } else {
                        // Last layer: write directly to `pending_h_offset` (if present) and pre-norm for `last_mix`.
                        let h_dst = match state.layout.pending_h_offset {
                            Some(ph_off) => {
                                wrote_pending_h = true;
                                act_base + ph_off as u64
                            }
                            None => alt_h,
                        };
                        run_add_back_hc_norm(cur_h, h_dst, &pinned.last_mix)?;
                        cur_h = h_dst;
                        prenormed = true;
                    }
                }

                if !wrote_pending_h
                    && let Some(ph_off) = state.layout.pending_h_offset
                {
                    memcpy_d2d_async((act_base + ph_off as u64) as *mut c_void, cur_h as *const c_void, wide * dt_b, raw_stream)?;
                }

                run_sm(&pinned.last_mix, cur_h, last_hidden_ptr, std::ptr::null_mut(), prenormed)?;

                if include_head {
                    gemm1(0, last_hidden_ptr as u64, pinned.lm_head_p, p_logits, vocab, hidden)?;
                    let rc_am = unsafe {
                        super::qwen4_argmax(
                            dtype, p_logits as *const c_void, p_am_vals as *mut f32, p_am_idxs as *mut u32,
                            p_next_token as *mut u32, vocab, raw_stream,
                        )
                    };
                    check_cuda(rc_am, "graph_argmax")?;
                }
                Ok(())
            };

            let step = CudaGraphExec::capture(raw_stream, "step", || emit_body(0, false))?;
            let step_pick = CudaGraphExec::capture(raw_stream, "step_pick", || emit_body(1, true))?;
            cublas.set_stream(stream_ptr(&stream))?;
            (step, step_pick)
        };
        drop(cap_stream);

        let keep_ngram_gpu: Vec<NgramGpuPtrs> = pinned.layers.into_iter().filter_map(|l| l.ngram.and_then(|n| n.gpu)).collect();
        Ok(Self {
            dev,
            dtype,
            hidden,
            vocab_size: vocab,
            ngram_e_bytes,
            active_buf_addr,
            step_exec,
            step_pick_exec,
            _cublas: cublas,
            slot_events,
            host_pinned,
            host_slot_stride,
            host_ring_idx: 0,
            d_params,
            d_x_in,
            d_ngram_e,
            d_next_token,
            _arena: arena,
            _keep_alive: pinned.keep_alive,
            _keep_ngram_gpu: keep_ngram_gpu,
        })
    }

    pub fn matches_state(&self, state: &CudaState) -> bool {
        state.active_buf_device_addr() == self.active_buf_addr
    }

    pub fn has_ngram_gpu(&self) -> bool {
        !self._keep_ngram_gpu.is_empty()
    }

    fn upload_step_inputs(
        &mut self, token_id: u32, pos: [u32; 3], past_len: usize, last2: [u32; 2], ngram_bytes: Option<&[u8]>,
    ) -> Result<()> {
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);

        let slot = self.host_ring_idx % HOST_RING_SLOTS;
        self.host_ring_idx = self.host_ring_idx.wrapping_add(1);
        self.slot_events[slot].sync()?;
        let slot_base = unsafe { self.host_pinned.as_ptr().add(slot * self.host_slot_stride) };

        let params = DecodeStepParams { token_id, pos, past_len: past_len as i32, last2 };
        unsafe { std::ptr::write(slot_base as *mut DecodeStepParams, params); }
        {
            let (dst_p, _g) = self.d_params.device_ptr_mut(&stream);
            memcpy_h2d_async(dst_p as *mut c_void, slot_base as *const c_void, std::mem::size_of::<DecodeStepParams>(), raw_stream, "h2d(DecodeStepParams)")?;
        }

        if let Some(bytes) = ngram_bytes {
            ensure!(
                bytes.len() == self.ngram_e_bytes && HOST_NGRAM_OFFSET + bytes.len() <= self.host_slot_stride,
                "ngram_e_bytes length mismatch: {} vs {}", bytes.len(), self.ngram_e_bytes
            );
            let ngram_host = unsafe { slot_base.add(HOST_NGRAM_OFFSET) };
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ngram_host, bytes.len()); }
            let (dst_ng, _g) = self.d_ngram_e.device_ptr_mut(&stream);
            memcpy_h2d_async(dst_ng as *mut c_void, ngram_host as *const c_void, bytes.len(), raw_stream, "h2d(ngram_e)")?;
        }
        self.slot_events[slot].record(raw_stream)
    }

    /// Launches `step_graph` for `Model::read` (`T = 1`, untraced, arbitrary embedding `x_in[1, hidden]`).
    pub fn launch_step(
        &mut self, x_in: &Tensor, token_id: u32, pos: [u32; 3], past_len: usize, last2: [u32; 2], ngram_bytes: Option<&[u8]>,
    ) -> Result<()> {
        let x_in = contig(x_in)?;
        ensure!(x_in.dtype() == self.dtype && x_in.dims() == [1, self.hidden], "graph launch_step x_in shape/dtype mismatch");
        self.upload_step_inputs(token_id, pos, past_len, last2, ngram_bytes)?;
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);
        {
            let (xs, xl) = x_in.storage_and_layout();
            let Storage::Cuda(xc) = &*xs else { bail!("x_in must be on CUDA"); };
            ensure!(self.dev.same_device(&xc.device), "graph launch_step x_in on wrong CUDA device");
            let (xp, _gx) = storage_const_ptr(xc, xl, &stream, self.dtype)?;
            let (dst_x, _gd) = self.d_x_in.device_ptr_mut(&stream);
            memcpy_d2d_async(dst_x as *mut c_void, xp, self.hidden * self.dtype.size_in_bytes(), raw_stream)?;
        }
        self.step_exec.launch(raw_stream, "cudaGraphLaunch(step)")
    }

    /// Launches `step_and_pick_graph` for `Session::write(Pick::Best)`: 1 graph launch + 4-byte D2H readback.
    pub fn launch_step_and_pick(
        &mut self, token_id: u32, pos: [u32; 3], past_len: usize, last2: [u32; 2], ngram_bytes: Option<&[u8]>,
    ) -> Result<u32> {
        ensure!((token_id as usize) < self.vocab_size, "token_id {token_id} >= vocab_size {}", self.vocab_size);
        self.upload_step_inputs(token_id, pos, past_len, last2, ngram_bytes)?;
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);
        self.step_pick_exec.launch(raw_stream, "cudaGraphLaunch(step_pick)")?;
        let mut next_tok: u32 = 0;
        let (src_tok, _gt) = self.d_next_token.device_ptr(&stream);
        memcpy_d2h_sync((&mut next_tok as *mut u32) as *mut c_void, src_tok as *const c_void, std::mem::size_of::<u32>(), raw_stream, "d2h(next_token)")?;
        Ok(next_tok)
    }
}
