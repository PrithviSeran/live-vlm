//! Zero-bounce pipelined CUDA slab loader (Stages B3 & B5):
//!
//! 1. Pre-allocates one contiguous 1D `Tensor` slab per `.lvlm` shard on the target CUDA device.
//! 2. Fast-boot mode (`verify_sha256 == false`): allocates `64 x 16 MiB` (`1.0 GiB` total, scaled
//!    down for small fixtures) independent pinned host sub-slots and spawns ONE persistent pool of
//!    `N` reader threads pulling from a flat cross-slab `StripeJob` queue across all slabs (zero
//!    per-slab barrier, zero per-chunk thread-spawn overhead), while a dedicated H2D thread fires
//!    `cudaMemcpyAsync` on a non-blocking stream the moment each `16 MiB` stripe completes.
//! 3. Verified mode (`verify_sha256 == true`): uses slab-ordered `4 x 256 MiB` chunks so streaming
//!    SHA-256 verification stays exact with zero extra RAM.
//! 4. Also exposes `upload_ngram_chunked_cuda` to stream the `40.96 GB` PLE N-gram table into H200
//!    HBM in `64 MiB` pinned chunks over a dedicated non-blocking stream (zero 41 GB CPU heap copy!).

use super::graph::{CudaRawStream, PinnedHostBuf};
use super::{alloc_slice, check_cuda, cuda_tensor, memcpy_h2d_async, set_device, slice_mut_ptr};
use crate::health::BootProgress;
use crate::lvlm::{ChunkSource, LvlmManifest, RemoteNgram, parse_dtype};
use crate::weights::MappedTensor;
use anyhow::{Result, ensure};
use candle_core::{CudaDevice, DType, Tensor};
use sha2::{Digest, Sha256};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

const RING_SLOTS_VERIFIED: usize = 4;
const MAX_SLOT_BYTES_VERIFIED: usize = 256 * 1024 * 1024;
const SUB_STRIPE_BYTES: usize = 16 * 1024 * 1024;
const FLAT_RING_SLOTS: usize = 64; // 64 x 16 MiB = 1.0 GiB total pinned host RAM
const NGRAM_CHUNK_BYTES: usize = 64 * 1024 * 1024;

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

#[derive(Clone, Copy)]
struct StripeJob {
    slab_idx: usize,
    offset: usize,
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
        .unwrap_or(24)
        .clamp(1, 64);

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

    if verify_sha256 {
        load_slabs_verified(dev, manifest, source, progress, threads, max_slab_bytes, &slab_ptrs)?;
    } else {
        load_slabs_flat_pool(dev, manifest, source, progress, threads, max_slab_bytes, &slab_ptrs)?;
    }

    // Wrap each pre-allocated GPU slice in a 1D Candle Tensor for O(1) zero-copy `narrow().reshape()` views.
    let out = slices
        .into_iter()
        .zip(slab_elems)
        .map(|(slice, elems)| cuda_tensor(dev, slice, (elems,)))
        .collect();
    Ok(out)
}

/// Fast-boot flat cross-slab worker pool: `64 x 16 MiB` independent pinned slots + persistent `N`
/// reader threads streaming across all slabs with zero slab-boundary barriers.
fn load_slabs_flat_pool(
    dev: &CudaDevice,
    manifest: &LvlmManifest,
    source: &Arc<dyn ChunkSource>,
    progress: Option<&Arc<BootProgress>>,
    threads: usize,
    max_slab_bytes: usize,
    slab_ptrs: &[usize],
) -> Result<()> {
    let mut jobs = Vec::new();
    let mut slab_remaining = Vec::with_capacity(manifest.gpu_slabs.len());
    for (slab_idx, slab) in manifest.gpu_slabs.iter().enumerate() {
        let byte_len = slab.byte_len as usize;
        let mut count = 0usize;
        let mut off = 0usize;
        while off < byte_len {
            let len = (byte_len - off).min(SUB_STRIPE_BYTES);
            jobs.push(StripeJob { slab_idx, offset: off, len });
            off += len;
            count += 1;
        }
        slab_remaining.push(AtomicUsize::new(count));
    }
    if jobs.is_empty() {
        return Ok(());
    }

    let stripe_bytes = max_slab_bytes.clamp(64 * 1024, SUB_STRIPE_BYTES);
    let num_slots = jobs.len().min(FLAT_RING_SLOTS.max(threads * 2)).clamp(2, FLAT_RING_SLOTS);
    let ring_bufs: Vec<PinnedHostBuf> = (0..num_slots)
        .map(|_| PinnedHostBuf::new(stripe_bytes, "loader flat cudaMallocHost"))
        .collect::<Result<_>>()?;
    let ring_ptrs: Vec<usize> = ring_bufs.iter().map(|b| b.as_ptr() as usize).collect();

    let (free_tx, free_rx) = mpsc::channel::<(usize, Option<LoaderEvent>)>();
    let (filled_tx, filled_rx) = mpsc::channel::<FilledSlot>();
    for slot_id in 0..num_slots {
        free_tx.send((slot_id, None)).expect("flat ring init send");
    }

    let copy_dev = dev.clone();
    let copy_progress = progress.cloned();
    let copy_ring_ptrs = ring_ptrs.clone();
    let copy_slab_ptrs = slab_ptrs.to_vec();
    let free_tx_copy = free_tx;

    let h2d_thread = std::thread::Builder::new().name("lvlm-h2d-copy".into()).spawn(move || -> Result<()> {
        set_device(&copy_dev)?;
        let h2d_stream = CudaRawStream::new_nonblocking()?;
        let raw_stream = h2d_stream.raw();
        while let Ok(job) = filled_rx.recv() {
            let src = copy_ring_ptrs[job.slot_id] as *const c_void;
            let dst = (copy_slab_ptrs[job.slab_idx] + job.dst_offset) as *mut c_void;
            memcpy_h2d_async(dst, src, job.len, raw_stream, "lvlm h2d flat stripe")?;
            let ev = LoaderEvent::new()?;
            ev.record(raw_stream)?;
            if let Some(p) = &copy_progress {
                p.add_bytes_loaded(job.len as u64);
            }
            let _ = free_tx_copy.send((job.slot_id, Some(ev)));
        }
        check_cuda(unsafe { qwen4_cuda_stream_sync(raw_stream) }, "lvlm h2d flat stream sync")?;
        Ok(())
    })?;

    let free_rx = Mutex::new(free_rx);
    let next_job = AtomicUsize::new(0);
    let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let worker_count = threads.min(jobs.len());

    std::thread::scope(|s| {
        for _ in 0..worker_count {
            let jobs = &jobs;
            let slab_remaining = &slab_remaining;
            let free_rx = &free_rx;
            let next_job = &next_job;
            let first_err = &first_err;
            let ring_ptrs = &ring_ptrs;
            let filled_tx = filled_tx.clone();
            let source = source.clone();
            let slabs = &manifest.gpu_slabs;
            s.spawn(move || {
                loop {
                    if first_err.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                        break;
                    }
                    let job_idx = next_job.fetch_add(1, Ordering::Relaxed);
                    if job_idx >= jobs.len() {
                        break;
                    }
                    let job = jobs[job_idx];
                    let slot = {
                        let rx = free_rx.lock().unwrap_or_else(|e| e.into_inner());
                        rx.recv().ok()
                    };
                    let Some((slot_id, prev_ev)) = slot else {
                        let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                        if g.is_none() {
                            *g = Some(anyhow::anyhow!("H2D copy thread exited unexpectedly"));
                        }
                        break;
                    };
                    if let Some(ev) = prev_ev
                        && let Err(e) = ev.sync()
                    {
                        let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                        if g.is_none() {
                            *g = Some(e);
                        }
                        break;
                    }
                    let slot_base = ring_ptrs[slot_id];
                    // SAFETY: `slot_id` is uniquely owned by this worker until sent to `filled_tx`.
                    let dst = unsafe { std::slice::from_raw_parts_mut(slot_base as *mut u8, job.len) };
                    let slab_file = slabs[job.slab_idx].file.as_str();
                    if let Err(e) = source.read_range(slab_file, job.offset as u64, dst) {
                        let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                        if g.is_none() {
                            *g = Some(e);
                        }
                        break;
                    }
                    if slab_remaining[job.slab_idx].fetch_sub(1, Ordering::AcqRel) == 1 {
                        source.advise_done(slab_file);
                    }
                    if filled_tx
                        .send(FilledSlot { slot_id, slab_idx: job.slab_idx, dst_offset: job.offset, len: job.len })
                        .is_err()
                    {
                        let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                        if g.is_none() {
                            *g = Some(anyhow::anyhow!("H2D channel closed prematurely"));
                        }
                        break;
                    }
                }
            });
        }
    });

    drop(filled_tx);
    let h2d_res = h2d_thread
        .join()
        .map_err(|_| anyhow::anyhow!("H2D copy thread panicked"))?;
    let rx = free_rx.into_inner().unwrap_or_else(|e| e.into_inner());
    while let Ok((_, ev)) = rx.recv() {
        if let Some(ev) = ev {
            let _ = ev.sync();
        }
    }
    drop(ring_bufs);

    if let Some(e) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(e);
    }
    h2d_res?;
    Ok(())
}

/// Slab-ordered verified path (`ENGINE_VERIFY_SHA256=1`): computes exact sequential SHA-256 per slab
/// while streaming `4 x 256 MiB` pinned chunks over async H2D.
fn load_slabs_verified(
    dev: &CudaDevice,
    manifest: &LvlmManifest,
    source: &Arc<dyn ChunkSource>,
    progress: Option<&Arc<BootProgress>>,
    threads: usize,
    max_slab_bytes: usize,
    slab_ptrs: &[usize],
) -> Result<()> {
    let slot_bytes = max_slab_bytes.clamp(64 * 1024, MAX_SLOT_BYTES_VERIFIED);
    let ring_bufs: Vec<PinnedHostBuf> = (0..RING_SLOTS_VERIFIED)
        .map(|_| PinnedHostBuf::new(slot_bytes, "loader verified cudaMallocHost"))
        .collect::<Result<_>>()?;
    let ring_ptrs: Vec<usize> = ring_bufs.iter().map(|b| b.as_ptr() as usize).collect();

    let (free_tx, free_rx) = mpsc::channel::<(usize, Option<LoaderEvent>)>();
    let (filled_tx, filled_rx) = mpsc::channel::<FilledSlot>();
    for slot_id in 0..RING_SLOTS_VERIFIED {
        free_tx.send((slot_id, None)).expect("ring init send");
    }

    let copy_dev = dev.clone();
    let copy_progress = progress.cloned();
    let copy_ring_ptrs = ring_ptrs.clone();
    let copy_slab_ptrs = slab_ptrs.to_vec();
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

    let mut producer_err: Option<anyhow::Error> = None;
    'slabs: for (slab_idx, slab) in manifest.gpu_slabs.iter().enumerate() {
        let byte_len = slab.byte_len as usize;
        let mut hasher = Sha256::new();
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
            let slice = unsafe { std::slice::from_raw_parts(slot_base as *const u8, chunk_len) };
            hasher.update(slice);
            if filled_tx.send(FilledSlot { slot_id, slab_idx, dst_offset: off, len: chunk_len }).is_err() {
                producer_err = Some(anyhow::anyhow!("H2D channel closed prematurely"));
                break 'slabs;
            }
            off += chunk_len;
        }
        source.advise_done(&slab.file);
        let got = hex_encode(&hasher.finalize());
        if got != slab.sha256 {
            producer_err = Some(anyhow::anyhow!("SHA-256 mismatch for {}: got {got}, expected {}", slab.file, slab.sha256));
            break 'slabs;
        }
    }

    drop(filled_tx);
    let h2d_res = h2d_thread
        .join()
        .map_err(|_| anyhow::anyhow!("H2D copy thread panicked"))?;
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
    Ok(())
}

/// Streams a mapped N-gram shard into a newly allocated CUDA `Tensor` in `64 MiB` pinned chunks over
/// a dedicated non-blocking stream (zero 41 GB CPU heap spike, yields briefly when active decoding).
pub fn upload_mapped_ngram_shard_cuda(
    dev: &CudaDevice,
    shard: &MappedTensor,
    target_dtype: DType,
    progress: Option<&Arc<BootProgress>>,
) -> Result<Tensor> {
    set_device(dev)?;
    let elems: usize = shard.shape.iter().product();
    let dst_elem_bytes = target_dtype.size_in_bytes();
    let default_stream = dev.cuda_stream();
    let mut slice = alloc_slice(dev, target_dtype, elems)?;
    let dst_base = {
        let (p, _guard) = slice_mut_ptr(&mut slice, &default_stream);
        p as usize
    };
    default_stream.synchronize()?;

    let h2d_stream = CudaRawStream::new_nonblocking()?;
    let raw_stream = h2d_stream.raw();
    let src_bytes = shard.as_bytes();
    let src_elem_bytes = shard.dtype.size_in_bytes();
    let chunk_elems = (NGRAM_CHUNK_BYTES / dst_elem_bytes).max(1).min(elems.max(1));
    let pinned = PinnedHostBuf::new(chunk_elems * dst_elem_bytes, "ngram chunk cudaMallocHost")?;
    let ev = LoaderEvent::new()?;

    let mut elem_off = 0usize;
    while elem_off < elems {
        let take_elems = (elems - elem_off).min(chunk_elems);
        let dst_len = take_elems * dst_elem_bytes;
        let src_off = elem_off * src_elem_bytes;
        let src_len = take_elems * src_elem_bytes;
        let pinned_dst = unsafe { std::slice::from_raw_parts_mut(pinned.as_ptr() as *mut u8, dst_len) };
        if shard.dtype == target_dtype {
            pinned_dst.copy_from_slice(&src_bytes[src_off..src_off + src_len]);
        } else {
            convert_slice_into(&src_bytes[src_off..src_off + src_len], shard.dtype, target_dtype, pinned_dst)?;
        }
        let dst_ptr = (dst_base + elem_off * dst_elem_bytes) as *mut c_void;
        memcpy_h2d_async(dst_ptr, pinned.as_ptr() as *const c_void, dst_len, raw_stream, "ngram chunk h2d")?;
        ev.record(raw_stream)?;
        ev.sync()?;
        if progress.is_some_and(|p| p.active_decoding_count() > 0) {
            std::thread::sleep(Duration::from_millis(1));
        }
        elem_off += take_elems;
    }
    check_cuda(unsafe { qwen4_cuda_stream_sync(raw_stream) }, "ngram h2d sync")?;
    Ok(cuda_tensor(dev, slice, shard.shape.as_slice()))
}

/// Streams remote `ngram.lvlm` straight from a `ChunkSource` (Cloudflare R2/S3) into a pre-allocated
/// contiguous H200 HBM `Tensor` in `64 MiB` pinned chunks using parallel Range workers (0 bytes of disk).
pub fn upload_remote_ngram_cuda(
    dev: &CudaDevice,
    remote: &RemoteNgram,
    target_dtype: DType,
    progress: Option<&Arc<BootProgress>>,
) -> Result<Tensor> {
    set_device(dev)?;
    let total_rows = remote.total_rows();
    let width = remote.meta().width;
    let elems = total_rows * width;
    let src_dt = remote.dtype();
    let src_elem_bytes = src_dt.size_in_bytes();
    let dst_elem_bytes = target_dtype.size_in_bytes();
    let default_stream = dev.cuda_stream();
    let mut slice = alloc_slice(dev, target_dtype, elems)?;
    let dst_base = {
        let (p, _guard) = slice_mut_ptr(&mut slice, &default_stream);
        p as usize
    };
    default_stream.synchronize()?;

    let threads = std::env::var("ENGINE_LOADER_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(16)
        .clamp(1, 32);
    let h2d_stream = CudaRawStream::new_nonblocking()?;
    let raw_stream = h2d_stream.raw();
    let chunk_elems = (NGRAM_CHUNK_BYTES / dst_elem_bytes.max(src_elem_bytes)).max(1).min(elems.max(1));
    let pinned = PinnedHostBuf::new(chunk_elems * dst_elem_bytes, "remote ngram cudaMallocHost")?;
    let mut scratch = if src_dt == target_dtype { Vec::new() } else { vec![0u8; chunk_elems * src_elem_bytes] };
    let ev = LoaderEvent::new()?;
    let file = remote.meta().file.as_str();
    let source = remote.source();

    let mut elem_off = 0usize;
    while elem_off < elems {
        let take_elems = (elems - elem_off).min(chunk_elems);
        let src_off = (elem_off * src_elem_bytes) as u64;
        let src_len = take_elems * src_elem_bytes;
        let dst_len = take_elems * dst_elem_bytes;

        let read_base: usize = if src_dt == target_dtype {
            pinned.as_ptr() as usize
        } else {
            scratch.as_mut_ptr() as usize
        };
        let sub_bytes = SUB_STRIPE_BYTES.min(src_len).max(64 * 1024);
        let num_stripes = src_len.div_ceil(sub_bytes).max(1);
        let next_stripe = AtomicUsize::new(0);
        let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        let workers = threads.min(num_stripes);

        std::thread::scope(|s| {
            for _ in 0..workers {
                let next_stripe = &next_stripe;
                let first_err = &first_err;
                s.spawn(move || {
                    loop {
                        if first_err.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                            break;
                        }
                        let idx = next_stripe.fetch_add(1, Ordering::Relaxed);
                        if idx >= num_stripes {
                            break;
                        }
                        let rel = idx * sub_bytes;
                        let len = (src_len - rel).min(sub_bytes);
                        let dst = unsafe { std::slice::from_raw_parts_mut((read_base + rel) as *mut u8, len) };
                        if let Err(e) = source.read_range(file, src_off + rel as u64, dst) {
                            let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                            if g.is_none() {
                                *g = Some(e);
                            }
                            break;
                        }
                    }
                });
            }
        });
        if let Some(e) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(e);
        }
        if src_dt != target_dtype {
            let pinned_dst = unsafe { std::slice::from_raw_parts_mut(pinned.as_ptr() as *mut u8, dst_len) };
            convert_slice_into(&scratch[..src_len], src_dt, target_dtype, pinned_dst)?;
        }
        let dst_ptr = (dst_base + elem_off * dst_elem_bytes) as *mut c_void;
        memcpy_h2d_async(dst_ptr, pinned.as_ptr() as *const c_void, dst_len, raw_stream, "remote ngram h2d")?;
        ev.record(raw_stream)?;
        ev.sync()?;
        if progress.is_some_and(|p| p.active_decoding_count() > 0) {
            std::thread::sleep(Duration::from_millis(1));
        }
        elem_off += take_elems;
    }
    check_cuda(unsafe { qwen4_cuda_stream_sync(raw_stream) }, "remote ngram h2d sync")?;
    Ok(cuda_tensor(dev, slice, &[total_rows, width]))
}

fn convert_slice_into(raw: &[u8], src: DType, dst_dt: DType, dst: &mut [u8]) -> Result<()> {
    let mut out = Vec::with_capacity(dst.len());
    match (src, dst_dt) {
        (DType::BF16, DType::F32) => {
            for &c in raw.as_chunks::<2>().0 {
                out.extend_from_slice(&half::bf16::from_le_bytes(c).to_f32().to_le_bytes());
            }
        }
        (DType::F32, DType::BF16) => {
            for &c in raw.as_chunks::<4>().0 {
                out.extend_from_slice(&half::bf16::from_f32(f32::from_le_bytes(c)).to_le_bytes());
            }
        }
        (DType::F16, DType::F32) => {
            for &c in raw.as_chunks::<2>().0 {
                out.extend_from_slice(&half::f16::from_le_bytes(c).to_f32().to_le_bytes());
            }
        }
        (DType::F32, DType::F16) => {
            for &c in raw.as_chunks::<4>().0 {
                out.extend_from_slice(&half::f16::from_f32(f32::from_le_bytes(c)).to_le_bytes());
            }
        }
        _ => anyhow::bail!("unsupported ngram upload conversion {src:?} -> {dst_dt:?}"),
    }
    ensure!(out.len() == dst.len(), "converted ngram chunk size mismatch");
    dst.copy_from_slice(&out);
    Ok(())
}
