//! Zero-bounce pipelined CUDA slab loader (Stage B3):
//!
//! 1. Pre-allocates one contiguous 1D `Tensor` slab per `.lvlm` shard on the target CUDA device.
//! 2. Allocates a `4 x slot_bytes` pinned host ring buffer (`cudaHostAlloc`, capped at `4 x 256 MiB`
//!    and scaled down for small checkpoints like `assets/tiny`).
//! 3. Spawns `N` reader threads (default `16`) filling `16 MiB` sub-stripes in parallel from any
//!    `ChunkSource` (`PosixPreadSource` or `HttpRangeSource`), while a dedicated H2D thread streams
//!    completed slots over a non-blocking `CudaRawStream` via `cudaMemcpyAsync` + `CudaEvent` fences.
//! 4. Drops the 1 GiB pinned ring immediately after `cuStreamSynchronize` so zero pinned host RAM
//!    is held at steady state.

use super::graph::{CudaRawStream, PinnedHostBuf};
use super::{alloc_slice, check_cuda, cuda_tensor, memcpy_h2d_async, set_device, slice_mut_ptr};
use crate::health::BootProgress;
use crate::lvlm::{ChunkSource, LvlmManifest, parse_dtype};
use anyhow::{Result, ensure};
use candle_core::{CudaDevice, Tensor};
use sha2::{Digest, Sha256};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};

const RING_SLOTS: usize = 4;
const MAX_SLOT_BYTES: usize = 256 * 1024 * 1024;
const SUB_STRIPE_BYTES: usize = 16 * 1024 * 1024;

unsafe extern "C" {
    fn qwen4_cuda_event_create_notiming(out_event: *mut *mut c_void) -> std::ffi::c_int;
    fn qwen4_cuda_event_record(event: *mut c_void, stream: *mut c_void) -> std::ffi::c_int;
    fn qwen4_cuda_event_sync(event: *mut c_void) -> std::ffi::c_int;
    fn qwen4_cuda_event_destroy(event: *mut c_void) -> std::ffi::c_int;
    fn qwen4_cuda_stream_sync(stream: *mut c_void) -> std::ffi::c_int;
}

struct LoaderEvent(*mut c_void);
unsafe impl Send for LoaderEvent {}

impl LoaderEvent {
    fn new() -> Result<Self> {
        let mut ev: *mut c_void = std::ptr::null_mut();
        check_cuda(unsafe { qwen4_cuda_event_create_notiming(&mut ev) }, "loader event create")?;
        Ok(Self(ev))
    }

    fn record(&self, stream: *mut c_void) -> Result<()> {
        check_cuda(unsafe { qwen4_cuda_event_record(self.0, stream) }, "loader event record")
    }

    fn sync(&self) -> Result<()> {
        check_cuda(unsafe { qwen4_cuda_event_sync(self.0) }, "loader event sync")
    }
}

impl Drop for LoaderEvent {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = unsafe { qwen4_cuda_event_destroy(self.0) };
        }
    }
}

struct FilledSlot {
    slot_id: usize,
    slab_idx: usize,
    dst_offset: usize,
    len: usize,
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

pub fn load_slabs_cuda(
    dev: &CudaDevice,
    manifest: &LvlmManifest,
    source: &Arc<dyn ChunkSource>,
    progress: Option<&Arc<BootProgress>>,
    verify_sha256: bool,
) -> Result<Vec<Tensor>> {
    set_device(dev)?;
    let threads = std::env::var("ENGINE_LOADER_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(16)
        .clamp(1, 32);

    // 1. Pre-allocate every contiguous GPU slab upfront (<150 ms on H200) and collect raw device base pointers.
    let mut slices = Vec::with_capacity(manifest.gpu_slabs.len());
    let mut slab_ptrs = Vec::with_capacity(manifest.gpu_slabs.len());
    let mut slab_elems = Vec::with_capacity(manifest.gpu_slabs.len());
    let default_stream = dev.cuda_stream();
    let max_slab_bytes = manifest.gpu_slabs.iter().map(|s| s.byte_len as usize).max().unwrap_or(0);
    for slab in &manifest.gpu_slabs {
        let dt = parse_dtype(&slab.dtype)?;
        let byte_len = slab.byte_len as usize;
        ensure!(byte_len.is_multiple_of(dt.size_in_bytes()), "slab {} byte_len not aligned to {:?}", slab.file, dt);
        let elems = byte_len / dt.size_in_bytes();
        let mut slice = alloc_slice(dev, dt, elems)?;
        let ptr = {
            let (p, _guard) = slice_mut_ptr(&mut slice, &default_stream);
            p as usize
        };
        slab_ptrs.push(ptr);
        slab_elems.push(elems);
        slices.push(slice);
    }
    // Synchronize default stream once so allocations are visible to our dedicated non-blocking H2D copy stream.
    default_stream.synchronize()?;

    // 2. Allocate 4-slot pinned host staging ring (256 MiB/slot for Qwen4; scaled to slab size for tiny fixtures).
    let slot_bytes = max_slab_bytes.clamp(64 * 1024, MAX_SLOT_BYTES);
    let ring_bufs: Vec<PinnedHostBuf> = (0..RING_SLOTS)
        .map(|_| PinnedHostBuf::new(slot_bytes, "loader cudaMallocHost"))
        .collect::<Result<_>>()?;
    let ring_ptrs: Vec<usize> = ring_bufs.iter().map(|b| b.as_ptr() as usize).collect();

    let (free_tx, free_rx) = mpsc::channel::<(usize, Option<LoaderEvent>)>();
    let (filled_tx, filled_rx) = mpsc::channel::<FilledSlot>();
    for slot_id in 0..RING_SLOTS {
        free_tx.send((slot_id, None)).expect("ring init send");
    }

    let copy_dev = dev.clone();
    let copy_progress = progress.cloned();
    let copy_ring_ptrs = ring_ptrs.clone();
    let copy_slab_ptrs = slab_ptrs.clone();
    // Move `free_tx` into `h2d_thread` so if it exits on error, `free_rx.recv()` unblocks immediately.
    let free_tx_copy = free_tx;

    let h2d_thread = std::thread::Builder::new().name("lvlm-h2d-copy".into()).spawn(move || -> Result<()> {
        set_device(&copy_dev)?;
        let h2d_stream = CudaRawStream::new_nonblocking()?;
        let raw_stream = h2d_stream.raw();
        while let Ok(job) = filled_rx.recv() {
            let src = copy_ring_ptrs[job.slot_id] as *const c_void;
            let dst = (copy_slab_ptrs[job.slab_idx] + job.dst_offset) as *mut c_void;
            memcpy_h2d_async(dst, src, job.len, raw_stream, "lvlm h2d slab chunk")?;
            let ev = LoaderEvent::new()?;
            ev.record(raw_stream)?;
            if let Some(p) = &copy_progress {
                p.add_bytes_loaded(job.len as u64);
            }
            let _ = free_tx_copy.send((job.slot_id, Some(ev)));
        }
        check_cuda(unsafe { qwen4_cuda_stream_sync(raw_stream) }, "lvlm h2d stream sync")?;
        Ok(())
    })?;

    // 3. Producer loop: read every slab in `slot_bytes` chunks using `threads` parallel `ChunkSource` workers.
    let mut producer_err: Option<anyhow::Error> = None;
    'slabs: for (slab_idx, slab) in manifest.gpu_slabs.iter().enumerate() {
        let byte_len = slab.byte_len as usize;
        let mut hasher = verify_sha256.then(Sha256::new);
        let mut off = 0usize;
        while off < byte_len {
            let chunk_len = (byte_len - off).min(slot_bytes);
            let Ok((slot_id, prev_ev)) = free_rx.recv() else {
                producer_err = Some(anyhow::anyhow!("H2D copy thread exited unexpectedly"));
                break 'slabs;
            };
            if let Some(ev) = prev_ev
                && let Err(e) = ev.sync()
            {
                producer_err = Some(e);
                break 'slabs;
            }
            let slot_base = ring_ptrs[slot_id];
            let num_stripes = chunk_len.div_ceil(SUB_STRIPE_BYTES).max(1);
            let next_stripe = AtomicUsize::new(0);
            let stripe_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
            let worker_count = threads.min(num_stripes);

            std::thread::scope(|s| {
                for _ in 0..worker_count {
                    let source = source.clone();
                    let file = slab.file.as_str();
                    let next_stripe = &next_stripe;
                    let stripe_err = &stripe_err;
                    s.spawn(move || {
                        loop {
                            if stripe_err.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                                break;
                            }
                            let idx = next_stripe.fetch_add(1, Ordering::Relaxed);
                            if idx >= num_stripes {
                                break;
                            }
                            let rel = idx * SUB_STRIPE_BYTES;
                            let len = (chunk_len - rel).min(SUB_STRIPE_BYTES);
                            // SAFETY: disjoint sub-slices within pinned slot owned exclusively until `filled_tx.send`.
                            let dst = unsafe { std::slice::from_raw_parts_mut((slot_base + rel) as *mut u8, len) };
                            if let Err(e) = source.read_range(file, (off + rel) as u64, dst) {
                                let mut g = stripe_err.lock().unwrap_or_else(|e| e.into_inner());
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                break;
                            }
                        }
                    });
                }
            });
            if let Some(e) = stripe_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
                producer_err = Some(e);
                break 'slabs;
            }
            if let Some(h) = &mut hasher {
                let slice = unsafe { std::slice::from_raw_parts(slot_base as *const u8, chunk_len) };
                h.update(slice);
            }
            if filled_tx.send(FilledSlot { slot_id, slab_idx, dst_offset: off, len: chunk_len }).is_err() {
                producer_err = Some(anyhow::anyhow!("H2D channel closed prematurely"));
                break 'slabs;
            }
            off += chunk_len;
        }
        source.advise_done(&slab.file);
        if let Some(h) = hasher {
            let got = hex_encode(&h.finalize());
            if got != slab.sha256 {
                producer_err = Some(anyhow::anyhow!("SHA-256 mismatch for {}: got {got}, expected {}", slab.file, slab.sha256));
                break 'slabs;
            }
        }
    }

    drop(filled_tx);
    let h2d_res = h2d_thread
        .join()
        .map_err(|_| anyhow::anyhow!("H2D copy thread panicked"))?;
    // Drain any remaining events before dropping pinned buffers.
    while let Ok((_, ev)) = free_rx.recv() {
        if let Some(ev) = ev {
            let _ = ev.sync();
        }
    }
    drop(ring_bufs);

    if let Some(e) = producer_err {
        return Err(e);
    }
    h2d_res?;

    // 4. Wrap each pre-allocated GPU slice in a 1D Candle Tensor for O(1) zero-copy `narrow().reshape()` views.
    let out = slices
        .into_iter()
        .zip(slab_elems)
        .map(|(slice, elems)| cuda_tensor(dev, slice, (elems,)))
        .collect();
    Ok(out)
}
