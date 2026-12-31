//! Static KV slab (default 106,496 tokens on Qwen4), flat contiguous fixed-state buffer, and free-list `8+1` snapshot pool (Stage P2.5).
//!
//! All recurrent memories, conv histories, Layer-1 Ngram conv history, and attention tail rows live inside ONE
//! contiguous `active_buf` (~64.6 MB on Qwen4) so every `Session::snapshot`, `rollback`, `set_base`, and `restart`
//! executes as a single async D2D `cudaMemcpyAsync` (~36 us on H200) without ever changing active GPU pointers.

use super::{alloc_slice, memcpy_d2d_async, memset_async, set_device, slice_mut_ptr, storage_const_ptr, stream_ptr};
use anyhow::{Result, bail, ensure};
use candle_core::backend::BackendDevice;
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use candle_core::op::BackpropOp;
use candle_core::{CudaDevice, CudaStorage, DType, Device, Shape, Storage, Tensor};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

const ALIGN_BYTES: usize = 256;

fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    Recurrent(usize),
    Attention(usize),
}

/// Byte offsets and shapes of every tensor packed inside `CudaState::active_buf` and `CudaSlabs`.
#[derive(Debug, Clone)]
pub struct CudaStateLayout {
    pub layer_kinds: Vec<LayerKind>,
    pub num_rec: usize,
    pub num_attn: usize,
    pub dtype: DType,
    pub dtype_bytes: usize,
    pub cap: usize,

    // Recurrent geometry
    pub rec_heads: usize,
    pub rec_kd: usize,
    pub rec_vd: usize,
    pub rec_qkv_dim: usize,
    pub rec_conv_keep: usize,
    pub rec_mem_bytes: usize,
    pub rec_conv_bytes: usize,
    pub rec_mem_offsets: Vec<usize>,
    pub rec_conv_offsets: Vec<usize>,

    // Layer-1 Ngram geometry
    pub ngram_shape: Option<(usize, usize)>,
    pub ngram_conv_offset: Option<usize>,
    pub ngram_conv_bytes: usize,

    // Attention geometry
    pub attn_kv_heads: usize,
    pub attn_dim: usize,
    pub attn_search_dim: usize,
    pub attn_rotary: usize,
    pub attn_group: usize,
    pub attn_tail_stride: usize,
    pub attn_tail_bytes: usize,
    pub attn_tail_offsets: Vec<usize>,

    // Final hidden state of last read token (`[1, hidden]`, packed in active_buf so snapshots include it for free!)
    pub hidden: usize,
    pub hc_count: usize,
    pub last_hidden_offset: usize,
    pub last_hidden_bytes: usize,

    // Native MTP state (packed in active_buf when `has_mtp`, so snapshots preserve pending_h + mtp_tail for free!)
    pub has_mtp: bool,
    pub pending_h_offset: Option<usize>,
    pub pending_h_bytes: usize,
    pub mtp_tail_offset: Option<usize>,

    // Per-layer KV / Index slab strides
    pub kv_layer_bytes: usize,
    pub index_layer_elems: usize,

    // Total contiguous active_buf size (256-byte aligned, >= 256)
    pub total_fixed_bytes: usize,
}

impl CudaStateLayout {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layer_kinds: Vec<LayerKind>,
        dtype: DType,
        cap: usize,
        hidden: usize,
        hc_count: usize,
        rec_heads: usize,
        rec_kd: usize,
        rec_vd: usize,
        rec_qkv_dim: usize,
        rec_conv_keep: usize,
        attn_kv_heads: usize,
        attn_dim: usize,
        attn_search_dim: usize,
        attn_rotary: usize,
        attn_group: usize,
        ngram_shape: Option<(usize, usize)>,
        has_mtp: bool,
    ) -> Result<Self> {
        ensure!(matches!(dtype, DType::F32 | DType::BF16), "CudaState supports F32/BF16, got {dtype:?}");
        ensure!(cap > 0 && hidden > 0 && hc_count > 0 && attn_group > 0, "invalid CudaState cap={cap} hidden={hidden} hc={hc_count} group={attn_group}");
        let dtype_bytes = dtype.size_in_bytes();
        let num_rec = layer_kinds.iter().filter(|k| matches!(k, LayerKind::Recurrent(_))).count();
        let num_attn = layer_kinds.iter().filter(|k| matches!(k, LayerKind::Attention(_))).count();

        let rec_mem_bytes = rec_heads * rec_kd * rec_vd * 4;
        let rec_conv_bytes = rec_conv_keep * rec_qkv_dim * dtype_bytes;
        let attn_tail_stride = attn_search_dim + 2 * attn_rotary;
        let attn_tail_bytes = attn_group * attn_tail_stride * dtype_bytes;
        let ngram_conv_bytes = ngram_shape.map_or(0, |(h, w)| h * w * dtype_bytes);

        let mut off = 0usize;
        let mut alloc_off = |bytes: usize| -> usize {
            off = align_up(off, ALIGN_BYTES);
            let o = off;
            off += bytes;
            o
        };
        let rec_mem_offsets = (0..num_rec).map(|_| alloc_off(rec_mem_bytes)).collect();
        let rec_conv_offsets = (0..num_rec).map(|_| alloc_off(rec_conv_bytes)).collect();
        let ngram_conv_offset = ngram_shape.map(|_| alloc_off(ngram_conv_bytes));
        let attn_tail_offsets = (0..num_attn).map(|_| alloc_off(attn_tail_bytes)).collect();
        let last_hidden_offset = alloc_off(hidden * dtype_bytes);
        let last_hidden_bytes = hidden * dtype_bytes;
        let pending_h_bytes = if has_mtp { hc_count * hidden * dtype_bytes } else { 0 };
        let (pending_h_offset, mtp_tail_offset) = if has_mtp {
            (Some(alloc_off(pending_h_bytes)), Some(alloc_off(attn_tail_bytes)))
        } else {
            (None, None)
        };
        let total_fixed_bytes = align_up(off.max(ALIGN_BYTES), ALIGN_BYTES);

        let kv_layer_bytes = cap * attn_kv_heads * attn_dim * dtype_bytes;
        let index_layer_elems = (cap / attn_group).max(1) * attn_search_dim;

        Ok(Self {
            layer_kinds,
            num_rec,
            num_attn,
            dtype,
            dtype_bytes,
            cap,
            rec_heads,
            rec_kd,
            rec_vd,
            rec_qkv_dim,
            rec_conv_keep,
            rec_mem_bytes,
            rec_conv_bytes,
            rec_mem_offsets,
            rec_conv_offsets,
            ngram_shape,
            ngram_conv_offset,
            ngram_conv_bytes,
            attn_kv_heads,
            attn_dim,
            attn_search_dim,
            attn_rotary,
            attn_group,
            attn_tail_stride,
            attn_tail_bytes,
            attn_tail_offsets,
            hidden,
            hc_count,
            last_hidden_offset,
            last_hidden_bytes,
            has_mtp,
            pending_h_offset,
            pending_h_bytes,
            mtp_tail_offset,
            kv_layer_bytes,
            index_layer_elems,
            total_fixed_bytes,
        })
    }
}

/// Static pre-allocated KV & Index slabs shared across all attention layers of a session.
pub struct CudaSlabs {
    pub k_slab: CudaSlice<u8>,
    pub v_slab: CudaSlice<u8>,
    pub index_slab: CudaSlice<f32>,
    pub mtp_k_slab: Option<CudaSlice<u8>>,
    pub mtp_v_slab: Option<CudaSlice<u8>>,
    pub mtp_index_slab: Option<CudaSlice<f32>>,
}

/// Contiguous GPU state for Qwen4 inference: 1 flat `active_buf` + static `cap`-token KV/Index slabs.
pub struct CudaState {
    pub layout: Arc<CudaStateLayout>,
    pub dev: CudaDevice,
    pub active_buf: CudaSlice<u8>,
    pub slabs: Arc<Mutex<CudaSlabs>>,
    /// Number of valid tokens written into `k_slab` / `v_slab`.
    pub kv_len: usize,
    /// Number of valid tokens written into `mtp_k_slab` / `mtp_v_slab`.
    pub mtp_kv_len: usize,
    /// Lazily captured single-graph decode plan bound to this `CudaState`'s `active_buf` and `slabs`.
    pub decode_plan: Option<Box<super::graph::CudaDecodePlan>>,
    /// Lazily captured MTP speculative decode & verify plan bound to this `CudaState`.
    pub mtp_plan: Option<Box<super::mtp::CudaMtpPlan>>,
    /// Reusable host staging buffer for Layer-1 Ngram row gathers (avoids per-step `Vec` allocations).
    pub ngram_buf: Vec<u8>,
    /// 64-entry `pending_h` ring buffer (`1.0 MiB` on Qwen4 BF16) recording pre-step `pending_h` during
    /// `B >= 2` batched decode so dropping back to `B = 1` MTP runs a single `0.06–0.15 ms` KV-only resync.
    pub mtp_catchup_ring: Option<CudaSlice<u8>>,
    pub mtp_catchup_meta: Vec<(u32, [u32; 3])>,
}

pub const MTP_CATCHUP_RING_CAP: usize = 64;

impl CudaState {
    pub fn new(dev: &CudaDevice, layout: Arc<CudaStateLayout>) -> Result<Self> {
        set_device(dev)?;
        let active_buf = dev.alloc_zeros::<u8>(layout.total_fixed_bytes)?;
        let kv_total_bytes = (layout.num_attn * layout.kv_layer_bytes).max(ALIGN_BYTES);
        let idx_total_elems = (layout.num_attn * layout.index_layer_elems).max(1);
        let (mtp_k_slab, mtp_v_slab, mtp_index_slab, mtp_catchup_ring) = if layout.has_mtp {
            (
                Some(dev.alloc_zeros::<u8>(layout.kv_layer_bytes.max(ALIGN_BYTES))?),
                Some(dev.alloc_zeros::<u8>(layout.kv_layer_bytes.max(ALIGN_BYTES))?),
                Some(dev.alloc_zeros::<f32>(layout.index_layer_elems.max(1))?),
                Some(dev.alloc_zeros::<u8>((MTP_CATCHUP_RING_CAP * layout.pending_h_bytes).max(ALIGN_BYTES))?),
            )
        } else {
            (None, None, None, None)
        };
        let slabs = CudaSlabs {
            k_slab: dev.alloc_zeros::<u8>(kv_total_bytes)?,
            v_slab: dev.alloc_zeros::<u8>(kv_total_bytes)?,
            index_slab: dev.alloc_zeros::<f32>(idx_total_elems)?,
            mtp_k_slab,
            mtp_v_slab,
            mtp_index_slab,
        };
        Ok(Self {
            layout,
            dev: dev.clone(),
            active_buf,
            slabs: Arc::new(Mutex::new(slabs)),
            kv_len: 0,
            mtp_kv_len: 0,
            decode_plan: None,
            mtp_plan: None,
            ngram_buf: Vec::new(),
            mtp_catchup_ring,
            mtp_catchup_meta: Vec::with_capacity(MTP_CATCHUP_RING_CAP),
        })
    }

    /// Returns `(active_buf, k_slab, v_slab, index_slab)` raw device base addresses for `BatchDecodeParams`.
    pub fn batch_device_addrs(&self) -> (u64, u64, u64, u64) {
        let stream = self.dev.cuda_stream();
        let (act, _) = self.active_buf.device_ptr(&stream);
        let slabs = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
        let (k, _) = slabs.k_slab.device_ptr(&stream);
        let (v, _) = slabs.v_slab.device_ptr(&stream);
        let (i, _) = slabs.index_slab.device_ptr(&stream);
        (act, k, v, i)
    }

    /// Device pointer to the next free entry in `mtp_catchup_ring` (or `0` if full / no MTP).
    pub fn next_catchup_ring_addr(&self) -> u64 {
        let Some(ring) = &self.mtp_catchup_ring else { return 0 };
        if self.mtp_catchup_meta.len() >= MTP_CATCHUP_RING_CAP {
            return 0;
        }
        let stream = self.dev.cuda_stream();
        let (base, _) = ring.device_ptr(&stream);
        base + (self.mtp_catchup_meta.len() * self.layout.pending_h_bytes) as u64
    }

    /// Copies the `[n, hc_count * hidden]` buffered `pending_h` entries out of `mtp_catchup_ring` as a Candle Tensor.
    pub fn take_catchup_ring_tensor(&self, n: usize) -> Result<Tensor> {
        let ring = self
            .mtp_catchup_ring
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("CudaState has no mtp_catchup_ring"))?;
        ensure!(n > 0 && n <= MTP_CATCHUP_RING_CAP, "invalid catchup ring count {n}");
        let stream = self.dev.cuda_stream();
        let (base, _) = ring.device_ptr(&stream);
        self.copy_out_tensor(base, self.layout.dtype, (n, self.layout.hc_count * self.layout.hidden))
    }

    /// Copies `active_buf` and the populated prefix (`0..src.kv_len` of KV/index slabs and
    /// `0..src.mtp_kv_len` of MTP KV/index slabs) from a prefilled read-only template `CudaState`
    /// into `self` via async D2D copies (~0.08 ms on H200) while preserving all of `self`'s device
    /// buffer addresses.
    pub fn copy_prefix_from(&mut self, src: &CudaState) -> Result<()> {
        ensure!(!Arc::ptr_eq(&self.slabs, &src.slabs), "cannot copy_prefix_from self");
        ensure!(
            self.layout.total_fixed_bytes == src.layout.total_fixed_bytes
                && self.layout.num_attn == src.layout.num_attn
                && self.layout.attn_kv_heads == src.layout.attn_kv_heads
                && self.layout.attn_dim == src.layout.attn_dim
                && self.layout.attn_group == src.layout.attn_group
                && self.layout.attn_search_dim == src.layout.attn_search_dim
                && self.layout.dtype == src.layout.dtype
                && self.layout.has_mtp == src.layout.has_mtp,
            "CudaState template layout mismatch"
        );
        ensure!(
            src.kv_len <= self.layout.cap,
            "template kv_len {} exceeds slot cap {}",
            src.kv_len,
            self.layout.cap
        );
        ensure!(
            src.mtp_kv_len <= self.layout.cap,
            "template mtp_kv_len {} exceeds slot cap {}",
            src.mtp_kv_len,
            self.layout.cap
        );
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let raw = stream_ptr(&stream);

        copy_d2d(&self.dev, &src.active_buf, &mut self.active_buf, self.layout.total_fixed_bytes)?;

        let l = &self.layout;
        let kv_prefix_bytes = src.kv_len * l.attn_kv_heads * l.attn_dim * l.dtype_bytes;
        let complete = src.kv_len / l.attn_group;
        let idx_prefix_bytes = complete * l.attn_search_dim * 4;
        if kv_prefix_bytes > 0 || idx_prefix_bytes > 0 || (l.has_mtp && src.mtp_kv_len > 0) {
            let src_guard = src.slabs.lock().unwrap_or_else(|e| e.into_inner());
            let mut dst_guard = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
            let src_slabs = &*src_guard;
            let dst_slabs = &mut *dst_guard;
            {
                let (sk_base, _gsk) = src_slabs.k_slab.device_ptr(&stream);
                let (sv_base, _gsv) = src_slabs.v_slab.device_ptr(&stream);
                let (si_base, _gsi) = src_slabs.index_slab.device_ptr(&stream);
                let (dk_base, _gdk) = dst_slabs.k_slab.device_ptr_mut(&stream);
                let (dv_base, _gdv) = dst_slabs.v_slab.device_ptr_mut(&stream);
                let (di_base, _gdi) = dst_slabs.index_slab.device_ptr_mut(&stream);
                for a in 0..l.num_attn {
                    if kv_prefix_bytes > 0 {
                        let src_kv_off = (a * src.layout.kv_layer_bytes) as u64;
                        let dst_kv_off = (a * l.kv_layer_bytes) as u64;
                        memcpy_d2d_async(
                            (dk_base + dst_kv_off) as *mut c_void,
                            (sk_base + src_kv_off) as *const c_void,
                            kv_prefix_bytes,
                            raw,
                        )?;
                        memcpy_d2d_async(
                            (dv_base + dst_kv_off) as *mut c_void,
                            (sv_base + src_kv_off) as *const c_void,
                            kv_prefix_bytes,
                            raw,
                        )?;
                    }
                    if idx_prefix_bytes > 0 {
                        let src_idx_off = (a * src.layout.index_layer_elems * 4) as u64;
                        let dst_idx_off = (a * l.index_layer_elems * 4) as u64;
                        memcpy_d2d_async(
                            (di_base + dst_idx_off) as *mut c_void,
                            (si_base + src_idx_off) as *const c_void,
                            idx_prefix_bytes,
                            raw,
                        )?;
                    }
                }
            }
            if l.has_mtp && src.mtp_kv_len > 0 {
                let mtp_kv_bytes = src.mtp_kv_len * l.attn_kv_heads * l.attn_dim * l.dtype_bytes;
                let mtp_idx_bytes = (src.mtp_kv_len / l.attn_group) * l.attn_search_dim * 4;
                if let (Some(sk), Some(dk)) = (&src_slabs.mtp_k_slab, &mut dst_slabs.mtp_k_slab) {
                    let (s, _gs) = sk.device_ptr(&stream);
                    let (d, _gd) = dk.device_ptr_mut(&stream);
                    memcpy_d2d_async(d as *mut c_void, s as *const c_void, mtp_kv_bytes, raw)?;
                }
                if let (Some(sv), Some(dv)) = (&src_slabs.mtp_v_slab, &mut dst_slabs.mtp_v_slab) {
                    let (s, _gs) = sv.device_ptr(&stream);
                    let (d, _gd) = dv.device_ptr_mut(&stream);
                    memcpy_d2d_async(d as *mut c_void, s as *const c_void, mtp_kv_bytes, raw)?;
                }
                if mtp_idx_bytes > 0
                    && let (Some(si), Some(di)) = (&src_slabs.mtp_index_slab, &mut dst_slabs.mtp_index_slab)
                {
                    let (s, _gs) = si.device_ptr(&stream);
                    let (d, _gd) = di.device_ptr_mut(&stream);
                    memcpy_d2d_async(d as *mut c_void, s as *const c_void, mtp_idx_bytes, raw)?;
                }
            }
        }
        self.kv_len = src.kv_len;
        self.mtp_kv_len = src.mtp_kv_len;
        self.mtp_catchup_meta.clear();
        self.ngram_buf.clear();
        Ok(())
    }

    /// Cryptographic-grade tenant zeroization: asynchronously zeroes `active_buf`, KV/index/MTP slabs,
    /// and `mtp_catchup_ring` (~0.33 ms on H200) and resets counters while preserving allocated addresses.
    pub fn zeroize_async(&mut self) -> Result<()> {
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let raw = stream_ptr(&stream);
        {
            let (p, _g) = self.active_buf.device_ptr_mut(&stream);
            memset_async(p as *mut c_void, 0, self.layout.total_fixed_bytes, raw, "zeroize active_buf")?;
        }
        {
            let mut slabs_guard = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
            let slabs = &mut *slabs_guard;
            let kv_bytes = slabs.k_slab.len();
            {
                let (kp, _gk) = slabs.k_slab.device_ptr_mut(&stream);
                memset_async(kp as *mut c_void, 0, kv_bytes, raw, "zeroize k_slab")?;
            }
            {
                let (vp, _gv) = slabs.v_slab.device_ptr_mut(&stream);
                memset_async(vp as *mut c_void, 0, kv_bytes, raw, "zeroize v_slab")?;
            }
            {
                let idx_bytes = slabs.index_slab.len() * 4;
                let (ip, _gi) = slabs.index_slab.device_ptr_mut(&stream);
                memset_async(ip as *mut c_void, 0, idx_bytes, raw, "zeroize index_slab")?;
            }
            if let Some(mk) = slabs.mtp_k_slab.as_mut() {
                let len = mk.len();
                let (p, _g) = mk.device_ptr_mut(&stream);
                memset_async(p as *mut c_void, 0, len, raw, "zeroize mtp_k_slab")?;
            }
            if let Some(mv) = slabs.mtp_v_slab.as_mut() {
                let len = mv.len();
                let (p, _g) = mv.device_ptr_mut(&stream);
                memset_async(p as *mut c_void, 0, len, raw, "zeroize mtp_v_slab")?;
            }
            if let Some(mi) = slabs.mtp_index_slab.as_mut() {
                let len = mi.len() * 4;
                let (p, _g) = mi.device_ptr_mut(&stream);
                memset_async(p as *mut c_void, 0, len, raw, "zeroize mtp_index_slab")?;
            }
        }
        if let Some(ring) = self.mtp_catchup_ring.as_mut() {
            let len = ring.len();
            let (p, _g) = ring.device_ptr_mut(&stream);
            memset_async(p as *mut c_void, 0, len, raw, "zeroize mtp_catchup_ring")?;
        }
        self.kv_len = 0;
        self.mtp_kv_len = 0;
        self.mtp_catchup_meta.clear();
        self.ngram_buf.clear();
        Ok(())
    }

    fn copy_into_active(&mut self, t: &Tensor, cols: usize, offset: usize, bytes: usize, label: &str) -> Result<()> {
        let t = if t.is_contiguous() { t.clone() } else { t.contiguous()? };
        ensure!(t.dtype() == self.layout.dtype && t.dims() == [1, cols], "{label} shape/dtype mismatch");
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let (ts, tl) = t.storage_and_layout();
        let Storage::Cuda(tc) = &*ts else { bail!("{label} requires CUDA tensor"); };
        ensure!(self.dev.same_device(&tc.device), "{label} device mismatch");
        let (src, _gs) = storage_const_ptr(tc, tl, &stream, self.layout.dtype)?;
        let (act_base, _ga) = self.active_buf.device_ptr_mut(&stream);
        memcpy_d2d_async((act_base + offset as u64) as *mut c_void, src, bytes, stream_ptr(&stream))
    }

    /// Copies a `[1, hc_count * hidden]` CUDA tensor into `active_buf.pending_h`.
    pub fn set_pending_h(&mut self, t: &Tensor) -> Result<()> {
        let Some(off) = self.layout.pending_h_offset else { return Ok(()) };
        self.copy_into_active(t, self.layout.hc_count * self.layout.hidden, off, self.layout.pending_h_bytes, "set_pending_h")
    }

    /// Returns a fresh `[1, hc_count * hidden]` Candle tensor copied from `active_buf.pending_h`.
    pub fn get_pending_h(&self) -> Result<Tensor> {
        let off = self.layout.pending_h_offset.ok_or_else(|| anyhow::anyhow!("CudaState has no MTP pending_h"))?;
        let wide = self.layout.hc_count * self.layout.hidden;
        let stream = self.dev.cuda_stream();
        let (act_base, _ga) = self.active_buf.device_ptr(&stream);
        self.copy_out_tensor(act_base + off as u64, self.layout.dtype, (1, wide))
    }

    /// Copies a `[1, hidden]` CUDA tensor into `active_buf.last_hidden`.
    pub fn set_last_hidden(&mut self, t: &Tensor) -> Result<()> {
        self.copy_into_active(t, self.layout.hidden, self.layout.last_hidden_offset, self.layout.last_hidden_bytes, "set_last_hidden")
    }

    /// Returns a fresh `[1, hidden]` Candle tensor copied from `active_buf.last_hidden`.
    pub fn get_last_hidden(&self) -> Result<Tensor> {
        self.last_hidden_from_buf(&self.active_buf)
    }

    pub fn fixed_bytes(&self) -> usize {
        self.layout.total_fixed_bytes
    }

    pub fn active_buf_device_addr(&self) -> u64 {
        let stream = self.dev.cuda_stream();
        let (ptr, _g) = self.active_buf.device_ptr(&stream);
        ptr
    }

    /// Ensures `kv_len + add <= cap` before any GPU write (never silent OOB).
    pub fn check_capacity(&self, add: usize) -> Result<()> {
        ensure!(
            self.kv_len.saturating_add(add) <= self.layout.cap,
            "KV slab capacity {} exceeded (kv_len={} + add={add})",
            self.layout.cap,
            self.kv_len
        );
        Ok(())
    }

    /// Deep-copies `active_buf` into a fresh `CudaState` sharing the same static KV/index slabs.
    pub fn try_clone(&self) -> Result<Self> {
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let mut copy_buf = self.dev.alloc_zeros::<u8>(self.layout.total_fixed_bytes)?;
        {
            let (src, _gs) = self.active_buf.device_ptr(&stream);
            let (dst, _gd) = copy_buf.device_ptr_mut(&stream);
            memcpy_d2d_async(dst as *mut c_void, src as *const c_void, self.layout.total_fixed_bytes, stream_ptr(&stream))?;
        }
        Ok(Self {
            layout: self.layout.clone(),
            dev: self.dev.clone(),
            active_buf: copy_buf,
            slabs: self.slabs.clone(),
            kv_len: self.kv_len,
            mtp_kv_len: self.mtp_kv_len,
            decode_plan: None,
            mtp_plan: None,
            ngram_buf: Vec::new(),
            mtp_catchup_ring: None,
            mtp_catchup_meta: Vec::new(),
        })
    }

    /// Extracts MTP's dedicated 1-layer `[mtp_k, mtp_v, mtp_index, mtp_tail]` tensors for parity testing.
    pub fn mtp_values(&self) -> Result<Vec<Tensor>> {
        ensure!(self.layout.has_mtp, "CudaState has no MTP slabs");
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let l = &self.layout;
        let slabs = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
        let (act_base, _ga) = self.active_buf.device_ptr(&stream);
        let k_addr = slabs.mtp_k_slab.as_ref().ok_or_else(|| anyhow::anyhow!("missing mtp_k_slab"))?.device_ptr(&stream).0;
        let v_addr = slabs.mtp_v_slab.as_ref().ok_or_else(|| anyhow::anyhow!("missing mtp_v_slab"))?.device_ptr(&stream).0;
        let idx_addr = slabs.mtp_index_slab.as_ref().ok_or_else(|| anyhow::anyhow!("missing mtp_index_slab"))?.device_ptr(&stream).0;
        let tail_off = l.mtp_tail_offset.ok_or_else(|| anyhow::anyhow!("missing mtp_tail_offset"))?;
        let complete = self.mtp_kv_len / l.attn_group;
        let tail_len = self.mtp_kv_len % l.attn_group;
        let kv_width = l.attn_kv_heads * l.attn_dim;
        Ok(vec![
            self.copy_out_tensor(k_addr, l.dtype, (self.mtp_kv_len, kv_width))?,
            self.copy_out_tensor(v_addr, l.dtype, (self.mtp_kv_len, kv_width))?,
            self.copy_out_tensor(idx_addr, DType::F32, (complete, l.attn_search_dim))?,
            self.copy_out_tensor(act_base + tail_off as u64, l.dtype, (tail_len, l.attn_tail_stride))?,
        ])
    }

    /// Copies a byte range from a raw device address into a fresh Candle `Tensor` for `State::values()` parity tests.
    fn copy_out_tensor(&self, src_addr: u64, dtype: DType, shape: impl Into<Shape>) -> Result<Tensor> {
        let shape: Shape = shape.into();
        let elems = shape.elem_count();
        if elems == 0 {
            return Ok(Tensor::zeros(shape, dtype, &Device::Cpu)?);
        }
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let bytes = elems * dtype.size_in_bytes();
        let mut slice = alloc_slice(&self.dev, dtype, elems)?;
        {
            let (dst, _gd) = slice_mut_ptr(&mut slice, &stream);
            memcpy_d2d_async(dst, src_addr as *const c_void, bytes, stream_ptr(&stream))?;
        }
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage { slice, device: self.dev.clone() }),
            shape,
            BackpropOp::none(),
            false,
        ))
    }

    /// Extracts every remembered tensor in the exact order and shape of `State::values()`.
    pub fn values(&self) -> Result<Vec<Tensor>> {
        self.values_from_buf(&self.active_buf, self.kv_len)
    }

    /// Extracts every remembered tensor using an alternate fixed-state buffer and explicit `kv_len`.
    pub fn values_from_buf(&self, buf: &CudaSlice<u8>, kv_len: usize) -> Result<Vec<Tensor>> {
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let l = &self.layout;
        let slabs = self.slabs.lock().unwrap_or_else(|e| e.into_inner());
        let (act_base, _ga) = buf.device_ptr(&stream);
        let (k_base, _gk) = slabs.k_slab.device_ptr(&stream);
        let (v_base, _gv) = slabs.v_slab.device_ptr(&stream);
        let (idx_base, _gi) = slabs.index_slab.device_ptr(&stream);

        let complete = kv_len / l.attn_group;
        let tail_len = kv_len % l.attn_group;
        let kv_width = l.attn_kv_heads * l.attn_dim;

        let mut out = Vec::new();
        for &kind in &l.layer_kinds {
            match kind {
                LayerKind::Recurrent(r) => {
                    let mem_addr = act_base + l.rec_mem_offsets[r] as u64;
                    let conv_addr = act_base + l.rec_conv_offsets[r] as u64;
                    out.push(self.copy_out_tensor(mem_addr, DType::F32, (l.rec_heads, l.rec_kd, l.rec_vd))?);
                    out.push(self.copy_out_tensor(conv_addr, l.dtype, (l.rec_conv_keep, l.rec_qkv_dim))?);
                }
                LayerKind::Attention(a) => {
                    let k_addr = k_base + (a * l.kv_layer_bytes) as u64;
                    let v_addr = v_base + (a * l.kv_layer_bytes) as u64;
                    let idx_addr = idx_base + (a * l.index_layer_elems * 4) as u64;
                    let tail_addr = act_base + l.attn_tail_offsets[a] as u64;
                    out.push(self.copy_out_tensor(k_addr, l.dtype, (kv_len, kv_width))?);
                    out.push(self.copy_out_tensor(v_addr, l.dtype, (kv_len, kv_width))?);
                    out.push(self.copy_out_tensor(idx_addr, DType::F32, (complete, l.attn_search_dim))?);
                    out.push(self.copy_out_tensor(tail_addr, l.dtype, (tail_len, l.attn_tail_stride))?);
                }
            }
        }
        if let (Some((h, w)), Some(off)) = (l.ngram_shape, l.ngram_conv_offset) {
            out.push(self.copy_out_tensor(act_base + off as u64, l.dtype, (h, w))?);
        }
        Ok(out)
    }

    /// Copies `last_hidden` (`[1, hidden]`) from an arbitrary fixed-state buffer.
    pub fn last_hidden_from_buf(&self, buf: &CudaSlice<u8>) -> Result<Tensor> {
        let stream = self.dev.cuda_stream();
        let (act_base, _ga) = buf.device_ptr(&stream);
        self.copy_out_tensor(act_base + self.layout.last_hidden_offset as u64, self.layout.dtype, (1, self.layout.hidden))
    }
}

/// Free-list `keep + 2` GPU snapshot pool (8 rollback slots + 1 permanent `base` slot + 1 moving `episode` slot).
/// Never indexes by `id % keep`, preventing silent slot collisions across nested rollbacks and evictions.
pub struct CudaSnapshotPool {
    dev: CudaDevice,
    bytes: usize,
    slots: Vec<CudaSlice<u8>>,
    free_slots: Vec<usize>,
    base_slot: CudaSlice<u8>,
    episode_slot: CudaSlice<u8>,
}

impl CudaSnapshotPool {
    pub fn new(state: &CudaState, keep: usize) -> Result<Self> {
        ensure!(keep > 0, "snapshot pool keep must be > 0");
        set_device(&state.dev)?;
        let bytes = state.layout.total_fixed_bytes;
        let mut slots = Vec::with_capacity(keep);
        for _ in 0..keep {
            slots.push(state.dev.alloc_zeros::<u8>(bytes)?);
        }
        let base_slot = state.dev.alloc_zeros::<u8>(bytes)?;
        let episode_slot = state.dev.alloc_zeros::<u8>(bytes)?;
        let free_slots = (0..keep).rev().collect();
        Ok(Self { dev: state.dev.clone(), bytes, slots, free_slots, base_slot, episode_slot })
    }

    pub fn free_count(&self) -> usize {
        self.free_slots.len()
    }

    pub fn alloc_slot(&mut self) -> Option<usize> {
        self.free_slots.pop()
    }

    pub fn release_slot(&mut self, slot: usize) {
        debug_assert!(slot < self.slots.len());
        debug_assert!(!self.free_slots.contains(&slot), "double release of snapshot slot {slot}");
        self.free_slots.push(slot);
    }

    /// 1 single async D2D copy from an arbitrary device address (`bytes` long) into `slots[slot]`.
    pub(super) fn save_addr_to_slot(&mut self, src_addr: u64, slot: usize) -> Result<()> {
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let (dst, _gd) = self.slots[slot].device_ptr_mut(&stream);
        memcpy_d2d_async(dst as *mut c_void, src_addr as *const c_void, self.bytes, stream_ptr(&stream))
    }

    /// 1 single async D2D copy from `state.active_buf` into `slots[slot]`.
    pub fn save_slot(&mut self, state: &CudaState, slot: usize) -> Result<()> {
        copy_d2d(&self.dev, &state.active_buf, &mut self.slots[slot], self.bytes)
    }

    /// 1 single async D2D copy from `slots[slot]` back into `state.active_buf` (active pointer unchanged!).
    pub fn restore_slot(&self, state: &mut CudaState, slot: usize) -> Result<()> {
        copy_d2d(&self.dev, &self.slots[slot], &mut state.active_buf, self.bytes)
    }

    /// 1 single async D2D copy from `state.active_buf` into the dedicated permanent `base_slot`.
    pub fn save_base(&mut self, state: &CudaState) -> Result<()> {
        copy_d2d(&self.dev, &state.active_buf, &mut self.base_slot, self.bytes)
    }

    /// 1 single async D2D copy from `base_slot` back into `state.active_buf` (active pointer unchanged!).
    pub fn restore_base(&self, state: &mut CudaState) -> Result<()> {
        copy_d2d(&self.dev, &self.base_slot, &mut state.active_buf, self.bytes)
    }

    /// 1 single async D2D copy from `state.active_buf` into the dedicated moving `episode_slot`.
    pub fn save_episode(&mut self, state: &CudaState) -> Result<()> {
        copy_d2d(&self.dev, &state.active_buf, &mut self.episode_slot, self.bytes)
    }

    /// 1 single async D2D copy from `episode_slot` back into `state.active_buf` (active pointer unchanged!).
    pub fn restore_episode(&self, state: &mut CudaState) -> Result<()> {
        copy_d2d(&self.dev, &self.episode_slot, &mut state.active_buf, self.bytes)
    }

    /// Asynchronously zeroes every snapshot slot + `base_slot` + `episode_slot` and resets the free list.
    pub fn zeroize_async(&mut self) -> Result<()> {
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let raw = stream_ptr(&stream);
        for s in &mut self.slots {
            let (p, _g) = s.device_ptr_mut(&stream);
            memset_async(p as *mut c_void, 0, self.bytes, raw, "zeroize snap slot")?;
        }
        {
            let (p, _g) = self.base_slot.device_ptr_mut(&stream);
            memset_async(p as *mut c_void, 0, self.bytes, raw, "zeroize base_slot")?;
        }
        {
            let (p, _g) = self.episode_slot.device_ptr_mut(&stream);
            memset_async(p as *mut c_void, 0, self.bytes, raw, "zeroize episode_slot")?;
        }
        self.free_slots = (0..self.slots.len()).rev().collect();
        Ok(())
    }
}

fn copy_d2d(dev: &CudaDevice, src: &CudaSlice<u8>, dst: &mut CudaSlice<u8>, bytes: usize) -> Result<()> {
    set_device(dev)?;
    let stream = dev.cuda_stream();
    let (s, _gs) = src.device_ptr(&stream);
    let (d, _gd) = dst.device_ptr_mut(&stream);
    memcpy_d2d_async(d as *mut c_void, s as *const c_void, bytes, stream_ptr(&stream))
}

/// Cached GPU metadata for `qwen4_ngram_gather_gpu` (shard base pointers + hash parameters),
/// enabling direct HBM gather on `T > 1` prefill even across multi-shard N-gram checkpoints.
pub struct NgramGpuGatherCache {
    dev: CudaDevice,
    dtype: DType,
    d_shard_ptrs: CudaSlice<u64>,
    d_multipliers: CudaSlice<i64>,
    d_sizes: CudaSlice<i64>,
    d_offsets: CudaSlice<i64>,
    num_heads: usize,
    per_ngram: usize,
    width: usize,
    part_rows: usize,
    eos: u32,
}

impl NgramGpuGatherCache {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu_parts: &[Tensor],
        multipliers: &[i64],
        sizes: &[i64],
        offsets: &[i64],
        per_ngram: usize,
        width: usize,
        part_rows: usize,
        eos: u32,
    ) -> Result<Self> {
        ensure!(!gpu_parts.is_empty(), "gpu_parts must be non-empty");
        let dtype = gpu_parts[0].dtype();
        ensure!(matches!(dtype, DType::F32 | DType::BF16), "unsupported ngram dtype {dtype:?}");
        let dev = gpu_parts[0].device().as_cuda_device()?.clone();
        set_device(&dev)?;
        let stream = dev.cuda_stream();
        let mut ptrs = Vec::with_capacity(gpu_parts.len());
        for p in gpu_parts {
            ensure!(
                p.is_contiguous() && p.dtype() == dtype,
                "ngram gpu_part must be contiguous with matching dtype"
            );
            let (s, l) = p.storage_and_layout();
            let Storage::Cuda(c) = &*s else {
                bail!("ngram gpu_part not on CUDA");
            };
            ensure!(dev.same_device(&c.device), "ngram gpu_part device mismatch");
            let (ptr, _g) = storage_const_ptr(c, l, &stream, dtype)?;
            ptrs.push(ptr as u64);
        }
        let d_shard_ptrs = dev.clone_htod(&ptrs)?;
        let d_multipliers = dev.clone_htod(multipliers)?;
        let d_sizes = dev.clone_htod(sizes)?;
        let d_offsets = dev.clone_htod(offsets)?;
        Ok(Self {
            dev,
            dtype,
            d_shard_ptrs,
            d_multipliers,
            d_sizes,
            d_offsets,
            num_heads: sizes.len(),
            per_ngram,
            width,
            part_rows,
            eos,
        })
    }

    /// Gathers `[ids.len(), num_heads * width]` directly from HBM shards via `qwen4_ngram_gather_gpu`.
    pub fn gather(&self, ids: &[u32], last2: [u32; 2], target_dtype: DType) -> Result<Tensor> {
        let t = ids.len();
        ensure!(t > 0, "ngram gather requires t > 0");
        ensure!(
            target_dtype == self.dtype,
            "ngram gather dtype mismatch: {target_dtype:?} != {:?}",
            self.dtype
        );
        set_device(&self.dev)?;
        let d_ids = self.dev.clone_htod(ids)?;
        let d_last2 = self.dev.clone_htod(&last2)?;
        let elems = t * self.num_heads * self.width;
        let mut out_slice = alloc_slice(&self.dev, self.dtype, elems)?;
        {
            let stream = self.dev.cuda_stream();
            let (p_ids, _g1) = d_ids.device_ptr(&stream);
            let (p_last2, _g2) = d_last2.device_ptr(&stream);
            let (p_shards, _g3) = self.d_shard_ptrs.device_ptr(&stream);
            let (p_mult, _g4) = self.d_multipliers.device_ptr(&stream);
            let (p_sizes, _g5) = self.d_sizes.device_ptr(&stream);
            let (p_offs, _g6) = self.d_offsets.device_ptr(&stream);
            let (p_out, _g7) = slice_mut_ptr(&mut out_slice, &stream);
            let rc = unsafe {
                super::qwen4_ngram_gather_gpu(
                    self.dtype,
                    p_ids as *const u32,
                    p_last2 as *const u32,
                    p_shards as *const u64,
                    p_mult as *const i64,
                    p_sizes as *const i64,
                    p_offs as *const i64,
                    p_out,
                    t as std::ffi::c_int,
                    self.num_heads as std::ffi::c_int,
                    self.per_ngram as std::ffi::c_int,
                    self.width as std::ffi::c_int,
                    self.part_rows,
                    self.eos,
                    stream_ptr(&stream),
                )
            };
            super::check_cuda(rc, "qwen4_ngram_gather_gpu")?;
        }
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage { slice: out_slice, device: self.dev.clone() }),
            Shape::from((t, self.num_heads * self.width)),
            BackpropOp::none(),
            false,
        ))
    }
}
