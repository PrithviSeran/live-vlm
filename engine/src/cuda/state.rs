//! Static KV slab (default 106,496 tokens on Qwen4), flat contiguous fixed-state buffer, and free-list `8+1` snapshot pool (Stage P2.5).
//!
//! All recurrent memories, conv histories, Layer-1 Ngram conv history, and attention tail rows live inside ONE
//! contiguous `active_buf` (~64.6 MB on Qwen4) so every `Session::snapshot`, `rollback`, `set_base`, and `restart`
//! executes as a single async D2D `cudaMemcpyAsync` (~36 us on H200) without ever changing active GPU pointers.

use super::{alloc_slice, memcpy_d2d_async, set_device, slice_mut_ptr, storage_const_ptr, stream_ptr};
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
}

impl CudaState {
    pub fn new(dev: &CudaDevice, layout: Arc<CudaStateLayout>) -> Result<Self> {
        set_device(dev)?;
        let active_buf = dev.alloc_zeros::<u8>(layout.total_fixed_bytes)?;
        let kv_total_bytes = (layout.num_attn * layout.kv_layer_bytes).max(ALIGN_BYTES);
        let idx_total_elems = (layout.num_attn * layout.index_layer_elems).max(1);
        let (mtp_k_slab, mtp_v_slab, mtp_index_slab) = if layout.has_mtp {
            (
                Some(dev.alloc_zeros::<u8>(layout.kv_layer_bytes.max(ALIGN_BYTES))?),
                Some(dev.alloc_zeros::<u8>(layout.kv_layer_bytes.max(ALIGN_BYTES))?),
                Some(dev.alloc_zeros::<f32>(layout.index_layer_elems.max(1))?),
            )
        } else {
            (None, None, None)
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
        })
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
}

fn copy_d2d(dev: &CudaDevice, src: &CudaSlice<u8>, dst: &mut CudaSlice<u8>, bytes: usize) -> Result<()> {
    set_device(dev)?;
    let stream = dev.cuda_stream();
    let (s, _gs) = src.device_ptr(&stream);
    let (d, _gd) = dst.device_ptr_mut(&stream);
    memcpy_d2d_async(d as *mut c_void, s as *const c_void, bytes, stream_ptr(&stream))
}
