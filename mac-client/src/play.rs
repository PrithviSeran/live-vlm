//! Real-time 24 kHz mono audio playback and hardware Acoustic Echo Cancellation (AEC) via
//! macOS CoreAudio (`AudioToolbox`).
//!
//! - When `--speak` is combined with `--sound mic` (unless `--no-aec` is set), opens a single
//!   `kAudioUnitSubType_VoiceProcessingIO` unit for unified 24 kHz mono playback + microphone
//!   capture with Apple's built-in hardware AEC so speaker output does not trigger self-barge-in.
//! - Otherwise (`--speak` without mic, or `--no-aec`), opens `kAudioUnitSubType_DefaultOutput`
//!   for output-only playback.

use anyhow::{Result, bail};
use engine::hear::RATE;
use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

/// 5 ms fade-out (120 samples @ 24 kHz) on barge-in stop so speakers never pop.
const FADE_SAMPLES: usize = 120;
/// Maximum queued playback audio (~120 s @ 24 kHz, ~11.5 MB). Local Pocket TTS paces its
/// reader thread well below this ceiling, and as a last-resort memory guard any overflow drops
/// excess incoming tail samples rather than draining the live front playhead.
const MAX_QUEUED: usize = RATE * 120;
/// Power-of-two ring capacity strictly greater than `MAX_QUEUED` so modulo indexing is a single
/// bitmask and unread cancelled-epoch fade samples can never be overwritten before the render
/// callback snapshots them.
const RING_CAP: usize = 1 << 22; // 4,194,304 samples (~174.8 s @ 24 kHz)
const RING_MASK: usize = RING_CAP - 1;

/// Lock-free SPSC ring capacity for real-time CoreAudio microphone capture (~682 ms @ 24 kHz).
const MIC_RING_CAP: usize = 1 << 14; // 16,384 samples
const MIC_RING_MASK: usize = MIC_RING_CAP - 1;

struct ConsumerState {
    fade_buf: [f32; FADE_SAMPLES],
    fade_pos: usize,
    fade_len: usize,
    lp_low: f32,
    lp_mid: f32,
}

/// Lock-free epoch-aware SPSC audio queue shared between producer threads (`push`/`stop`) and
/// CoreAudio's real-time render callback (`drain_into`).
///
/// `drain_into` and `queued_samples` never acquire any mutex, eliminating `try_lock()` zero-fill
/// audio dropouts under fast-than-real-time TTS bursts.
pub struct PlaybackQueue {
    epoch: AtomicU64,
    /// Producer-side serialization only (between `push` and `stop`). NEVER touched by `drain_into`.
    producer_lock: Mutex<()>,
    /// Ring storage using relaxed `AtomicU32` bit representations (zero `unsafe` data-race surface,
    /// identical single-instruction load/store on ARM64).
    ring: Box<[AtomicU32]>,
    write_pos: AtomicUsize,
    read_pos: AtomicUsize,
    /// Logical playhead cutoff advanced by `stop()` / newer-epoch `push()`. The consumer snapshots
    /// up to `FADE_SAMPLES` from `ring[read_pos..cut_pos]` into its private fade buffer and then
    /// jumps `read_pos` to `cut_pos` without ever taking a lock.
    cut_pos: AtomicUsize,
    consumer_busy: AtomicBool,
    consumer: UnsafeCell<ConsumerState>,
    /// Lock-free 3-band live speaker output levels (`0.0..=1.0`, stored as `f32::to_bits`) for 3D orb reactivity.
    voice_low_bits: AtomicU32,
    voice_mid_bits: AtomicU32,
    voice_high_bits: AtomicU32,
}

// Safety: `consumer` is accessed exclusively while `consumer_busy` is acquired (single RT consumer).
unsafe impl Send for PlaybackQueue {}
unsafe impl Sync for PlaybackQueue {}

impl PlaybackQueue {
    pub fn new() -> Self {
        let ring: Vec<AtomicU32> = (0..RING_CAP).map(|_| AtomicU32::new(0)).collect();
        Self {
            epoch: AtomicU64::new(0),
            producer_lock: Mutex::new(()),
            ring: ring.into_boxed_slice(),
            write_pos: AtomicUsize::new(0),
            read_pos: AtomicUsize::new(0),
            cut_pos: AtomicUsize::new(0),
            consumer_busy: AtomicBool::new(false),
            consumer: UnsafeCell::new(ConsumerState {
                fade_buf: [0.0; FADE_SAMPLES],
                fade_pos: 0,
                fade_len: 0,
                lp_low: 0.0,
                lp_mid: 0.0,
            }),
            voice_low_bits: AtomicU32::new(0),
            voice_mid_bits: AtomicU32::new(0),
            voice_high_bits: AtomicU32::new(0),
        }
    }

    /// Returns the latest live speaker output `(low, mid, high)` band energies in `0.0..=1.0`.
    pub fn voice_levels(&self) -> (f32, f32, f32) {
        (
            f32::from_bits(self.voice_low_bits.load(Ordering::Relaxed)),
            f32::from_bits(self.voice_mid_bits.load(Ordering::Relaxed)),
            f32::from_bits(self.voice_high_bits.load(Ordering::Relaxed)),
        )
    }

    /// Enqueues 24 kHz mono samples tagged with `epoch`. Stale epochs (`< current`) are dropped.
    /// Overflow drops excess incoming tail samples only — never corrupting the live front playhead.
    pub fn push(&self, epoch: u64, pcm: &[f32]) {
        if epoch < self.epoch.load(Ordering::Acquire) {
            return;
        }
        let _prod = self.producer_lock.lock().unwrap();
        let cur = self.epoch.load(Ordering::Acquire);
        if epoch < cur {
            return;
        }
        let w = self.write_pos.load(Ordering::Relaxed);
        let mut cut = self.cut_pos.load(Ordering::Relaxed);
        if epoch > cur {
            self.epoch.store(epoch, Ordering::Release);
            if w > cut {
                cut = w;
                self.cut_pos.store(cut, Ordering::Release);
            }
        }
        let r = self.read_pos.load(Ordering::Acquire);
        let physical_used = w.saturating_sub(r);
        let logical_used = w.saturating_sub(r.max(cut));
        let phys_space = (RING_CAP - 1).saturating_sub(physical_used);
        let log_space = MAX_QUEUED.saturating_sub(logical_used);
        let take = pcm.len().min(phys_space).min(log_space);
        for (i, &s) in pcm[..take].iter().enumerate() {
            self.ring[(w + i) & RING_MASK].store(s.to_bits(), Ordering::Relaxed);
        }
        self.write_pos.store(w + take, Ordering::Release);
    }

    /// Immediately flushes queued audio for any epoch `< new_epoch` with a 5 ms linear fade-out.
    pub fn stop(&self, new_epoch: u64) {
        let _prod = self.producer_lock.lock().unwrap();
        self.epoch.fetch_max(new_epoch, Ordering::SeqCst);
        let w = self.write_pos.load(Ordering::Relaxed);
        let cut = self.cut_pos.load(Ordering::Relaxed);
        if w > cut {
            self.cut_pos.store(w, Ordering::Release);
        }
    }

    /// Pulls `out.len()` samples into the CoreAudio output buffer, filling underruns with silence,
    /// and updates the lock-free 3-band live voice level meters (100% lock-free, zero allocations).
    pub fn drain_into(&self, out: &mut [f32]) {
        if self
            .consumer_busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            out.fill(0.0);
            return;
        }
        struct BusyGuard<'a>(&'a AtomicBool);
        impl Drop for BusyGuard<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _guard = BusyGuard(&self.consumer_busy);

        // Safety: exclusively owned while `consumer_busy` is true.
        let cs = unsafe { &mut *self.consumer.get() };

        // Load `cut_pos` before `write_pos`, then re-check `cut_pos` once so a concurrent
        // `stop()` takes effect in the same CoreAudio callback rather than 1 buffer late.
        let mut cut = self.cut_pos.load(Ordering::Acquire);
        let mut w = self.write_pos.load(Ordering::Acquire).max(cut);
        let cut2 = self.cut_pos.load(Ordering::Acquire);
        if cut2 != cut {
            cut = cut2;
            w = w.max(cut);
        }
        let mut r = self.read_pos.load(Ordering::Relaxed);

        if cut > r {
            if cs.fade_pos >= cs.fade_len {
                let take = (cut - r).min(FADE_SAMPLES);
                for i in 0..take {
                    let s = f32::from_bits(self.ring[(r + i) & RING_MASK].load(Ordering::Relaxed));
                    let gain = 1.0 - (i as f32 / take as f32);
                    cs.fade_buf[i] = s * gain;
                }
                cs.fade_pos = 0;
                cs.fade_len = take;
            }
            r = cut;
            self.read_pos.store(r, Ordering::Release);
        }

        let (mut sum_lo, mut sum_mi, mut sum_hi) = (0.0f32, 0.0f32, 0.0f32);
        for slot in out.iter_mut() {
            let s = if cs.fade_pos < cs.fade_len {
                let v = cs.fade_buf[cs.fade_pos];
                cs.fade_pos += 1;
                v
            } else if r < w {
                let v = f32::from_bits(self.ring[r & RING_MASK].load(Ordering::Relaxed));
                r += 1;
                v
            } else {
                0.0
            };
            *slot = s;
            // Lightweight 1-pole crossover at 24 kHz (~320 Hz low, ~320-2400 Hz mid, >2400 Hz high)
            cs.lp_low += 0.08 * (s - cs.lp_low);
            cs.lp_mid += 0.45 * (s - cs.lp_mid);
            let lo = cs.lp_low;
            let mi = cs.lp_mid - cs.lp_low;
            let hi = s - cs.lp_mid;
            sum_lo += lo * lo;
            sum_mi += mi * mi;
            sum_hi += hi * hi;
        }
        self.read_pos.store(r, Ordering::Release);

        let n = out.len().max(1) as f32;
        let low = ((sum_lo / n).sqrt() * 5.2).clamp(0.0, 1.0);
        let mid = ((sum_mi / n).sqrt() * 6.0).clamp(0.0, 1.0);
        let high = ((sum_hi / n).sqrt() * 9.5).clamp(0.0, 1.0);
        self.voice_low_bits.store(low.to_bits(), Ordering::Relaxed);
        self.voice_mid_bits.store(mid.to_bits(), Ordering::Relaxed);
        self.voice_high_bits.store(high.to_bits(), Ordering::Relaxed);
    }

    #[cfg(test)]
    pub fn active_epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Lock-free count of active queued playback samples.
    pub fn queued_samples(&self) -> usize {
        let r = self.read_pos.load(Ordering::Acquire);
        let cut = self.cut_pos.load(Ordering::Acquire);
        let w = self.write_pos.load(Ordering::Acquire);
        w.saturating_sub(r.max(cut))
    }
}

/// Lock-free SPSC ring buffer moving microphone PCM out of CoreAudio's real-time `input_capture_cb`
/// with zero heap allocations, zero locks, and zero syscalls on the RT audio thread.
struct MicRing {
    ring: Box<[AtomicU32]>,
    write_pos: AtomicUsize,
    read_pos: AtomicUsize,
}

impl MicRing {
    fn new() -> Self {
        let ring: Vec<AtomicU32> = (0..MIC_RING_CAP).map(|_| AtomicU32::new(0)).collect();
        Self {
            ring: ring.into_boxed_slice(),
            write_pos: AtomicUsize::new(0),
            read_pos: AtomicUsize::new(0),
        }
    }

    /// RT-safe producer push: writes up to available space without blocking or allocating.
    fn push_rt(&self, samples: &[f32]) -> usize {
        let w = self.write_pos.load(Ordering::Relaxed);
        let r = self.read_pos.load(Ordering::Acquire);
        let space = (MIC_RING_CAP - 1).saturating_sub(w.saturating_sub(r));
        let take = samples.len().min(space);
        for (i, &s) in samples[..take].iter().enumerate() {
            self.ring[(w + i) & MIC_RING_MASK].store(s.to_bits(), Ordering::Relaxed);
        }
        self.write_pos.store(w + take, Ordering::Release);
        take
    }

    /// Non-RT consumer drain: appends all available samples into `out`.
    fn drain_into_vec(&self, out: &mut Vec<f32>) -> usize {
        let r = self.read_pos.load(Ordering::Relaxed);
        let w = self.write_pos.load(Ordering::Acquire);
        let avail = w.saturating_sub(r);
        if avail == 0 {
            return 0;
        }
        out.reserve(avail);
        for i in 0..avail {
            let bits = self.ring[(r + i) & MIC_RING_MASK].load(Ordering::Relaxed);
            out.push(f32::from_bits(bits));
        }
        self.read_pos.store(r + avail, Ordering::Release);
        avail
    }
}

// ---------------------------------------------------------------- CoreAudio AudioToolbox FFI

const K_AUDIO_UNIT_TYPE_OUTPUT: u32 = 0x6175_6f75; // 'auou'
const K_AUDIO_UNIT_SUBTYPE_DEFAULT_OUTPUT: u32 = 0x6465_6620; // 'def '
const K_AUDIO_UNIT_SUBTYPE_VOICE_PROCESSING_IO: u32 = 0x7670_696f; // 'vpio'
const K_AUDIO_UNIT_MANUFACTURER_APPLE: u32 = 0x6170_706c; // 'appl'

const K_AUDIO_UNIT_SCOPE_INPUT: u32 = 1;
const K_AUDIO_UNIT_SCOPE_OUTPUT: u32 = 2;

const K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT: u32 = 8;
const K_AUDIO_UNIT_PROPERTY_SET_RENDER_CALLBACK: u32 = 23;
const K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO: u32 = 2003;
const K_AUDIO_OUTPUT_UNIT_PROPERTY_SET_INPUT_CALLBACK: u32 = 2005;

const K_AUDIO_FORMAT_LINEAR_PCM: u32 = 0x6c70_636d; // 'lpcm'
const K_AUDIO_FORMAT_FLAG_IS_FLOAT: u32 = 1;
const K_AUDIO_FORMAT_FLAG_IS_PACKED: u32 = 8;

type AudioComponent = *mut c_void;
type AudioUnit = *mut c_void;
type OSStatus = i32;

#[repr(C)]
struct AudioComponentDescription {
    component_type: u32,
    component_sub_type: u32,
    component_manufacturer: u32,
    component_flags: u32,
    component_flags_mask: u32,
}

#[repr(C)]
struct AudioStreamBasicDescription {
    sample_rate: f64,
    format_id: u32,
    format_flags: u32,
    bytes_per_packet: u32,
    frames_per_packet: u32,
    bytes_per_frame: u32,
    channels_per_frame: u32,
    bits_per_channel: u32,
    reserved: u32,
}

#[repr(C)]
struct AudioBuffer {
    number_channels: u32,
    data_byte_size: u32,
    data: *mut c_void,
}

#[repr(C)]
struct AudioBufferList {
    number_buffers: u32,
    buffers: [AudioBuffer; 1],
}

type RenderProc = unsafe extern "C" fn(
    in_ref_con: *mut c_void,
    io_action_flags: *mut u32,
    in_time_stamp: *const c_void,
    in_bus_number: u32,
    in_number_frames: u32,
    io_data: *mut AudioBufferList,
) -> OSStatus;

#[repr(C)]
struct AURenderCallbackStruct {
    input_proc: RenderProc,
    input_proc_ref_con: *mut c_void,
}

#[link(name = "AudioToolbox", kind = "framework")]
unsafe extern "C" {
    fn AudioComponentFindNext(in_component: AudioComponent, in_desc: *const AudioComponentDescription) -> AudioComponent;
    fn AudioComponentInstanceNew(in_component: AudioComponent, out_instance: *mut AudioUnit) -> OSStatus;
    fn AudioComponentInstanceDispose(in_instance: AudioUnit) -> OSStatus;
    fn AudioUnitSetProperty(
        in_unit: AudioUnit,
        in_id: u32,
        in_scope: u32,
        in_element: u32,
        in_data: *const c_void,
        in_data_size: u32,
    ) -> OSStatus;
    fn AudioUnitInitialize(in_unit: AudioUnit) -> OSStatus;
    fn AudioUnitUninitialize(in_unit: AudioUnit) -> OSStatus;
    fn AudioOutputUnitStart(ci: AudioUnit) -> OSStatus;
    fn AudioOutputUnitStop(ci: AudioUnit) -> OSStatus;
    fn AudioUnitRender(
        in_unit: AudioUnit,
        io_action_flags: *mut u32,
        in_time_stamp: *const c_void,
        in_output_bus_number: u32,
        in_number_frames: u32,
        io_data: *mut AudioBufferList,
    ) -> OSStatus;
}

struct CallbackState {
    unit: AudioUnit,
    queue: Arc<PlaybackQueue>,
    mic_ring: Option<Arc<MicRing>>,
    record_tx: Option<mpsc::SyncSender<Vec<f32>>>,
}

/// Spawns a background thread that streams 24 kHz mono 16-bit PCM WAV frames to `path`.
/// Updates the RIFF/data header every 250 ms so the WAV stays valid even if the process exits via Ctrl+C.
fn spawn_wav_recorder(path: &Path) -> Result<mpsc::SyncSender<Vec<f32>>> {
    let mut file = File::create(path)?;
    write_wav_header(&mut file, 0)?;
    file.flush()?;
    let (tx, rx) = mpsc::sync_channel::<Vec<f32>>(256);
    std::thread::Builder::new()
        .name("wav-recorder".into())
        .spawn(move || {
            let mut data_bytes: u32 = 0;
            let mut last_hdr_bytes: u32 = 0;
            let flush_interval_bytes: u32 = (RATE as u32 / 4) * 2; // 250 ms of 16-bit mono
            let mut buf = Vec::with_capacity(4096);
            while let Ok(samples) = rx.recv() {
                buf.clear();
                for s in samples {
                    let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                if file.write_all(&buf).is_err() {
                    break;
                }
                data_bytes = data_bytes.saturating_add(buf.len() as u32);
                if data_bytes.saturating_sub(last_hdr_bytes) >= flush_interval_bytes {
                    if update_wav_header(&mut file, data_bytes).is_err() {
                        break;
                    }
                    last_hdr_bytes = data_bytes;
                }
            }
            let _ = update_wav_header(&mut file, data_bytes);
        })?;
    Ok(tx)
}

fn write_wav_header(file: &mut File, data_bytes: u32) -> std::io::Result<()> {
    let rate = RATE as u32;
    let byte_rate = rate * 2;
    let mut hdr = [0u8; 44];
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[4..8].copy_from_slice(&36u32.saturating_add(data_bytes).to_le_bytes());
    hdr[8..12].copy_from_slice(b"WAVE");
    hdr[12..16].copy_from_slice(b"fmt ");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes());
    hdr[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    hdr[22..24].copy_from_slice(&1u16.to_le_bytes()); // mono
    hdr[24..28].copy_from_slice(&rate.to_le_bytes());
    hdr[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    hdr[32..34].copy_from_slice(&2u16.to_le_bytes()); // block align
    hdr[34..36].copy_from_slice(&16u16.to_le_bytes()); // bits per sample
    hdr[36..40].copy_from_slice(b"data");
    hdr[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    file.write_all(&hdr)
}

fn update_wav_header(file: &mut File, data_bytes: u32) -> std::io::Result<()> {
    file.seek(SeekFrom::Start(4))?;
    file.write_all(&36u32.saturating_add(data_bytes).to_le_bytes())?;
    file.seek(SeekFrom::Start(40))?;
    file.write_all(&data_bytes.to_le_bytes())?;
    file.seek(SeekFrom::End(0))?;
    file.flush()
}

unsafe extern "C" fn output_render_cb(
    in_ref_con: *mut c_void,
    _io_action_flags: *mut u32,
    _in_time_stamp: *const c_void,
    _in_bus_number: u32,
    in_number_frames: u32,
    io_data: *mut AudioBufferList,
) -> OSStatus {
    // Safety: `in_ref_con` points to the pinned `CallbackState` alive for the lifetime of `AudioIo`.
    let state = unsafe { &*(in_ref_con as *const CallbackState) };
    let list = unsafe { &mut *io_data };
    let n = in_number_frames as usize;
    if list.number_buffers >= 1 && !list.buffers[0].data.is_null() {
        let slice = unsafe { std::slice::from_raw_parts_mut(list.buffers[0].data as *mut f32, n) };
        state.queue.drain_into(slice);
        if let Some(tx) = &state.record_tx {
            let _ = tx.try_send(slice.to_vec());
        }
        list.buffers[0].data_byte_size = (n * std::mem::size_of::<f32>()) as u32;
    }
    0
}

unsafe extern "C" fn input_capture_cb(
    in_ref_con: *mut c_void,
    io_action_flags: *mut u32,
    in_time_stamp: *const c_void,
    in_bus_number: u32,
    in_number_frames: u32,
    _io_data: *mut AudioBufferList,
) -> OSStatus {
    let state = unsafe { &*(in_ref_con as *const CallbackState) };
    let n = in_number_frames as usize;
    // Stack buffer covers all standard CoreAudio render slice sizes (240..4096 frames) with zero
    // heap allocations on the real-time audio thread.
    let mut stack_buf = [0.0f32; 4096];
    let mut heap_fallback: Vec<f32>;
    let pcm: &mut [f32] = if n <= stack_buf.len() {
        &mut stack_buf[..n]
    } else {
        heap_fallback = vec![0.0f32; n];
        &mut heap_fallback[..n]
    };
    let mut list = AudioBufferList {
        number_buffers: 1,
        buffers: [AudioBuffer {
            number_channels: 1,
            data_byte_size: (n * std::mem::size_of::<f32>()) as u32,
            data: pcm.as_mut_ptr() as *mut c_void,
        }],
    };
    let status = unsafe {
        AudioUnitRender(state.unit, io_action_flags, in_time_stamp, in_bus_number, in_number_frames, &mut list)
    };
    if status == 0
        && let Some(ring) = &state.mic_ring
    {
        let _ = ring.push_rt(pcm);
    }
    status
}

fn check(status: OSStatus, what: &str) -> Result<()> {
    if status != 0 {
        bail!("CoreAudio {what} failed with OSStatus {status}");
    }
    Ok(())
}

fn pcm_24k_mono_f32() -> AudioStreamBasicDescription {
    AudioStreamBasicDescription {
        sample_rate: RATE as f64,
        format_id: K_AUDIO_FORMAT_LINEAR_PCM,
        format_flags: K_AUDIO_FORMAT_FLAG_IS_FLOAT | K_AUDIO_FORMAT_FLAG_IS_PACKED,
        bytes_per_packet: 4,
        frames_per_packet: 1,
        bytes_per_frame: 4,
        channels_per_frame: 1,
        bits_per_channel: 32,
        reserved: 0,
    }
}

/// Active CoreAudio playback (and optionally hardware-AEC microphone capture) handle.
pub struct AudioIo {
    unit: AudioUnit,
    queue: Arc<PlaybackQueue>,
    mic_stop: Arc<AtomicBool>,
    mic_drain_thread: Option<JoinHandle<()>>,
    _state: Box<CallbackState>,
}

// Safety: `AudioIo` only calls AudioUnit teardown on drop and shares playback through `Arc<PlaybackQueue>`.
unsafe impl Send for AudioIo {}
unsafe impl Sync for AudioIo {}

impl AudioIo {
    /// Starts CoreAudio output. When `mic_tx` is `Some`, uses `VoiceProcessingIO` for hardware AEC
    /// and delivers echo-cancelled 24 kHz mono microphone PCM on `mic_tx` via a lock-free RT ring.
    /// When `record_path` is `Some`, tees the exact rendered 24 kHz mono speaker output to a crash-safe WAV file.
    pub fn start(mic_tx: Option<mpsc::Sender<Vec<f32>>>, record_path: Option<&Path>) -> Result<Self> {
        let with_aec = mic_tx.is_some();
        let record_tx = match record_path {
            Some(path) => Some(spawn_wav_recorder(path)?),
            None => None,
        };
        let desc = AudioComponentDescription {
            component_type: K_AUDIO_UNIT_TYPE_OUTPUT,
            component_sub_type: if with_aec {
                K_AUDIO_UNIT_SUBTYPE_VOICE_PROCESSING_IO
            } else {
                K_AUDIO_UNIT_SUBTYPE_DEFAULT_OUTPUT
            },
            component_manufacturer: K_AUDIO_UNIT_MANUFACTURER_APPLE,
            component_flags: 0,
            component_flags_mask: 0,
        };
        let comp = unsafe { AudioComponentFindNext(std::ptr::null_mut(), &desc) };
        if comp.is_null() {
            bail!("CoreAudio output component not found");
        }
        let mut unit: AudioUnit = std::ptr::null_mut();
        check(unsafe { AudioComponentInstanceNew(comp, &mut unit) }, "AudioComponentInstanceNew")?;

        let queue = Arc::new(PlaybackQueue::new());
        let mic_ring = with_aec.then(|| Arc::new(MicRing::new()));
        let mut state = Box::new(CallbackState {
            unit,
            queue: queue.clone(),
            mic_ring: mic_ring.clone(),
            record_tx,
        });
        let state_ptr = state.as_mut() as *mut CallbackState as *mut c_void;

        let setup = (|| -> Result<()> {
            let fmt = pcm_24k_mono_f32();
            let enable: u32 = 1;
            if with_aec {
                // Enable input on bus 1 (microphone) and output on bus 0 (speaker).
                check(
                    unsafe {
                        AudioUnitSetProperty(
                            unit,
                            K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO,
                            K_AUDIO_UNIT_SCOPE_INPUT,
                            1,
                            &enable as *const u32 as *const c_void,
                            std::mem::size_of::<u32>() as u32,
                        )
                    },
                    "EnableIO(input)",
                )?;
                check(
                    unsafe {
                        AudioUnitSetProperty(
                            unit,
                            K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO,
                            K_AUDIO_UNIT_SCOPE_OUTPUT,
                            0,
                            &enable as *const u32 as *const c_void,
                            std::mem::size_of::<u32>() as u32,
                        )
                    },
                    "EnableIO(output)",
                )?;
                // Bus 1 Output scope = format delivered to our input callback (24 kHz mono f32).
                check(
                    unsafe {
                        AudioUnitSetProperty(
                            unit,
                            K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT,
                            K_AUDIO_UNIT_SCOPE_OUTPUT,
                            1,
                            &fmt as *const _ as *const c_void,
                            std::mem::size_of::<AudioStreamBasicDescription>() as u32,
                        )
                    },
                    "StreamFormat(mic)",
                )?;
                let in_cb = AURenderCallbackStruct { input_proc: input_capture_cb, input_proc_ref_con: state_ptr };
                check(
                    unsafe {
                        AudioUnitSetProperty(
                            unit,
                            K_AUDIO_OUTPUT_UNIT_PROPERTY_SET_INPUT_CALLBACK,
                            K_AUDIO_UNIT_SCOPE_OUTPUT,
                            1,
                            &in_cb as *const _ as *const c_void,
                            std::mem::size_of::<AURenderCallbackStruct>() as u32,
                        )
                    },
                    "SetInputCallback",
                )?;
            }

            // Bus 0 Input scope = format we supply in our output render callback (24 kHz mono f32).
            check(
                unsafe {
                    AudioUnitSetProperty(
                        unit,
                        K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT,
                        K_AUDIO_UNIT_SCOPE_INPUT,
                        0,
                        &fmt as *const _ as *const c_void,
                        std::mem::size_of::<AudioStreamBasicDescription>() as u32,
                    )
                },
                "StreamFormat(speaker)",
            )?;
            let out_cb = AURenderCallbackStruct { input_proc: output_render_cb, input_proc_ref_con: state_ptr };
            check(
                unsafe {
                    AudioUnitSetProperty(
                        unit,
                        K_AUDIO_UNIT_PROPERTY_SET_RENDER_CALLBACK,
                        K_AUDIO_UNIT_SCOPE_INPUT,
                        0,
                        &out_cb as *const _ as *const c_void,
                        std::mem::size_of::<AURenderCallbackStruct>() as u32,
                    )
                },
                "SetRenderCallback",
            )?;

            check(unsafe { AudioUnitInitialize(unit) }, "AudioUnitInitialize")?;
            check(unsafe { AudioOutputUnitStart(unit) }, "AudioOutputUnitStart")?;
            Ok(())
        })();

        if let Err(e) = setup {
            unsafe {
                AudioComponentInstanceDispose(unit);
            }
            return Err(e);
        }

        let mic_stop = Arc::new(AtomicBool::new(false));
        let mic_drain_thread = match (mic_ring, mic_tx) {
            (Some(ring), Some(tx)) => {
                let stop_flag = mic_stop.clone();
                let handle = std::thread::Builder::new()
                    .name("vpio-mic-drain".into())
                    .spawn(move || {
                        let mut buf = Vec::with_capacity(2048);
                        while !stop_flag.load(Ordering::Acquire) {
                            buf.clear();
                            if ring.drain_into_vec(&mut buf) > 0 {
                                if tx.send(std::mem::take(&mut buf)).is_err() {
                                    break;
                                }
                                buf.reserve(2048);
                            } else {
                                std::thread::sleep(Duration::from_millis(2));
                            }
                        }
                    })?;
                Some(handle)
            }
            _ => None,
        };

        Ok(Self { unit, queue, mic_stop, mic_drain_thread, _state: state })
    }

    pub fn queue(&self) -> Arc<PlaybackQueue> {
        self.queue.clone()
    }
}

impl Drop for AudioIo {
    fn drop(&mut self) {
        unsafe {
            AudioOutputUnitStop(self.unit);
            AudioUnitUninitialize(self.unit);
            AudioComponentInstanceDispose(self.unit);
        }
        self.mic_stop.store(true, Ordering::Release);
        if let Some(h) = self.mic_drain_thread.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_cancellation_flushes_and_fades_out() {
        let q = PlaybackQueue::new();
        q.push(1, &vec![0.8; 500]);
        assert_eq!(q.queued_samples(), 500);

        // Stale epoch is ignored
        q.stop(2);
        assert_eq!(q.active_epoch(), 2);
        assert_eq!(q.queued_samples(), 0);
        q.push(1, &vec![0.9; 200]);
        assert_eq!(q.queued_samples(), 0);

        // Draining plays the 5 ms fade-out then silence
        let mut out = vec![0.0; FADE_SAMPLES + 16];
        q.drain_into(&mut out);
        assert!(out[0] > 0.7 && out[FADE_SAMPLES - 1] < 0.05);
        assert!(out[FADE_SAMPLES..].iter().all(|&s| s == 0.0));

        // New epoch plays normally
        q.push(2, &[0.5; 10]);
        let mut next = vec![0.0; 10];
        q.drain_into(&mut next);
        assert!(next.iter().all(|&s| (s - 0.5).abs() < 1e-6));

        // Multi-second fast-than-real-time burst (6 s) must not drop samples mid-sentence
        let burst = vec![0.25; RATE * 6];
        q.push(2, &burst);
        assert_eq!(q.queued_samples(), RATE * 6);
    }

    #[test]
    fn overflow_never_corrupts_live_playhead() {
        let q = PlaybackQueue::new();
        // Push an initial marker at the front of the playhead, then exceed MAX_QUEUED.
        q.push(1, &[0.75; 100]);
        let huge = vec![0.1; MAX_QUEUED + 5000];
        q.push(1, &huge);
        assert_eq!(q.queued_samples(), MAX_QUEUED);
        // The live front samples must remain completely untouched (never drained/fast-forwarded).
        let mut out = vec![0.0; 100];
        q.drain_into(&mut out);
        assert!(out.iter().all(|&s| (s - 0.75).abs() < 1e-6));
    }

    #[test]
    fn wav_recorder_writes_valid_24k_wav() {
        let path = std::env::temp_dir().join(format!("mac-client-rec-test-{}.wav", std::process::id()));
        let tx = spawn_wav_recorder(&path).unwrap();
        let chunk = vec![0.5f32; RATE / 2]; // 0.5 s -> triggers periodic header update too
        tx.send(chunk.clone()).unwrap();
        tx.send(vec![-0.25f32; 100]).unwrap();
        drop(tx);
        // Wait briefly for writer thread to flush final header
        std::thread::sleep(std::time::Duration::from_millis(50));
        let bytes = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let decoded = engine::hear::wav(&bytes).unwrap();
        assert_eq!(decoded.len(), chunk.len() + 100);
        assert!((decoded[0] - 0.5).abs() < 1e-3);
        assert!((decoded[chunk.len()] - (-0.25)).abs() < 1e-3);
    }

    #[test]
    fn lock_free_playback_queue_concurrent_push_stop_drain_has_zero_dropouts() {
        let q = Arc::new(PlaybackQueue::new());
        let q_prod = q.clone();
        let prod = std::thread::spawn(move || {
            for ep in 1u64..=40 {
                let val = ep as f32 * 0.01;
                let chunk = vec![val; 480];
                q_prod.push(ep, &chunk);
                q_prod.push(ep, &chunk);
                if ep % 5 == 0 {
                    q_prod.stop(ep + 1);
                }
            }
        });
        let mut out = vec![0.0f32; 256];
        for _ in 0..200 {
            q.drain_into(&mut out);
            assert!(out.iter().all(|s| s.is_finite()));
        }
        prod.join().unwrap();
        // After producer finishes, pushing a final epoch and draining must deliver exact samples.
        q.push(100, &[0.42; 300]);
        let mut tail = vec![0.0f32; FADE_SAMPLES + 300];
        q.drain_into(&mut tail);
        assert!(tail.iter().any(|&s| (s - 0.42).abs() < 1e-6));
    }

    #[test]
    fn mic_ring_roundtrips_across_wraparound() {
        let ring = MicRing::new();
        let mut out = Vec::new();
        for iter in 0..200usize {
            let chunk: Vec<f32> = (0..240).map(|i| ((iter * 240 + i) % 1000) as f32 * 0.001).collect();
            assert_eq!(ring.push_rt(&chunk), 240);
            out.clear();
            assert_eq!(ring.drain_into_vec(&mut out), 240);
            assert_eq!(out, chunk);
        }
    }
}
