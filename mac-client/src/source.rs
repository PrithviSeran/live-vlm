//! Where the pictures come from: the real screen, or a made-up one for testing.

use anyhow::{Context, Result, bail};
use engine::patches::UNIT;
use engine::vision::{Image, fit};
use screencapturekit::cg::CGRect;
use screencapturekit::cm::{CMSampleBufferExt, SCFrameStatus};
use screencapturekit::cv::CVPixelBufferLockFlags;
use screencapturekit::error::SCError;
use screencapturekit::prelude::*;
use screencapturekit::screenshot_manager::SCScreenshotManager;
use screencapturekit::stream::delegate_trait::SCStreamDelegateTrait;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

/// `(timestamp_s, padded_image, active_capture_dims)` kept together so readers never see torn dimensions.
pub type Captured = (f64, Image, (usize, usize));

pub trait Source {
    /// Logical display size in points, the units CoreGraphics mouse events use.
    fn size(&self) -> (usize, usize);
    /// Initial active captured pixel dimensions before `UNIT` black padding (equals `size()` unless downscaled).
    fn capture_size(&self) -> (usize, usize) {
        self.size()
    }
    /// The newest picture not yet taken, with the time it was on screen and its exact active `(cap_w, cap_h)`.
    fn newest(&self, wait: Duration) -> Option<Captured>;
    /// Optional on-demand native Retina crop capture for `Out::Zoom { box_1000 }` (in padded Region 0 `0..=1000` space).
    /// Returns `(unit_aligned_rgb_image, exact_box_1000_in_padded_region0)`.
    fn capture_native_zoom(&self, _box_1000: [u16; 4], _picture: (usize, usize), _capture: (usize, usize)) -> Option<Result<(Image, [u16; 4])>> {
        None
    }
    /// Captures an immediate full-screen snapshot for Frame 0 when the push stream has not delivered a frame yet
    /// (e.g., on a completely static desktop at session connect).
    fn capture_initial_frame(&self) -> Option<Captured> {
        None
    }
    /// Captures an on-demand full-screen snapshot via `SCScreenshotManager` (used for Frame 0 and
    /// `SCStream` liveness fallback if macOS silently stalls stream delivery).
    fn capture_snapshot(&self) -> Option<Captured> {
        self.capture_initial_frame()
    }
}

/// Holds one picture and its active capture dimensions together so readers never observe torn dimensions.
#[derive(Default)]
struct Slot {
    newest: Mutex<Option<Captured>>,
    arrived: Condvar,
}

impl Slot {
    fn put(&self, at: f64, image: Image, capture: (usize, usize)) {
        *self.newest.lock().unwrap() = Some((at, image, capture));
        self.arrived.notify_one();
    }

    fn take(&self, wait: Duration) -> Option<Captured> {
        self.arrived.wait_timeout_while(self.newest.lock().unwrap(), wait, |n| n.is_none()).unwrap().0.take()
    }
}

/// Holds at most one latest raw `CMSampleBuffer` from `SCStream` so BGRA->RGB swizzle & 2.83 MB
/// allocation run lazily only when `Screen::newest` consumes a frame (e.g. 5 fps instead of 30 fps).
/// Any superseded `CMSampleBuffer` is dropped immediately so ScreenCaptureKit's IOSurface pool never stalls.
#[derive(Default)]
struct SampleSlot {
    newest: Mutex<Option<(f64, CMSampleBuffer)>>,
    arrived: Condvar,
}

impl SampleSlot {
    fn put(&self, at: f64, sample: CMSampleBuffer) {
        let prev = self.newest.lock().unwrap().replace((at, sample));
        self.arrived.notify_one();
        // Drop any superseded IOSurface outside the mutex.
        drop(prev);
    }

    fn take(&self, wait: Duration) -> Option<(f64, CMSampleBuffer)> {
        self.arrived
            .wait_timeout_while(self.newest.lock().unwrap(), wait, |n| n.is_none())
            .unwrap()
            .0
            .take()
    }
}

// ---------------------------------------------------------------- the real screen

struct ScreenDelegate {
    stopped: Arc<AtomicBool>,
}

impl SCStreamDelegateTrait for ScreenDelegate {
    fn did_stop_with_error(&self, error: SCError) {
        eprintln!("[screen] SCStream stopped with error: {error}");
        self.stopped.store(true, Ordering::Release);
    }
}

pub struct Screen {
    slot: Arc<SampleSlot>,
    start: Instant,
    size: (usize, usize),
    capture: (usize, usize),
    capture_fps: u32,
    display_index: usize,
    sound: Option<mpsc::Sender<Vec<f32>>>,
    excluded_app_pids: Vec<i32>,
    excluded_ids: Mutex<Vec<u32>>,
    filter: Mutex<Arc<SCContentFilter>>,
    stream: Mutex<Option<(SCStream, Arc<AtomicBool>)>>,
    last_stream_frame_ms: Arc<AtomicU64>,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct DisplayInfo {
    pub index: usize,
    pub display_id: u32,
    pub name: String,
    pub w: usize,
    pub h: usize,
    pub scale: f32,
}

/// Non-prompting check for macOS Screen Recording permission.
pub fn has_screen_permission() -> bool {
    // Safety: read-only TCC preflight query; does not trigger a system dialog.
    unsafe { CGPreflightScreenCaptureAccess() }
}

/// Lists available displays via ScreenCaptureKit (returns empty vec if Screen Recording is not granted).
pub fn list_displays() -> Vec<DisplayInfo> {
    if !has_screen_permission() {
        return Vec::new();
    }
    let Ok(content) = SCShareableContent::get() else {
        return Vec::new();
    };
    content
        .displays()
        .into_iter()
        .enumerate()
        .map(|(index, d)| {
            let w = d.width() as usize;
            let h = d.height() as usize;
            let scale = SCContentFilter::create()
                .with_display(&d)
                .with_excluding_windows(&[])
                .build()
                .ok()
                .and_then(|f| screencapturekit::shareable_content::SCShareableContentInfo::for_filter(&f))
                .map_or(2.0, |info| info.point_pixel_scale());
            DisplayInfo {
                index,
                display_id: d.display_id(),
                name: if index == 0 {
                    format!("Primary Display ({w}×{h})")
                } else {
                    format!("Display {} ({w}×{h})", index + 1)
                },
                w,
                h,
                scale,
            }
        })
        .collect()
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGPreflightScreenCaptureAccess() -> bool;
}

unsafe extern "C" {
    fn mach_absolute_time() -> u64;
    fn mach_timebase_info(info: *mut [u32; 2]) -> i32;
}

/// Seconds since a moment given in the system's own clock ticks.
fn seconds_since(ticks: u64) -> f64 {
    let mut base = [1u32, 1];
    // Safety: both calls only read the system clock, and `base` has the layout the second one fills in.
    let now = unsafe {
        mach_timebase_info(&mut base);
        mach_absolute_time()
    };
    now.saturating_sub(ticks) as f64 * base[0] as f64 / base[1] as f64 / 1e9
}

struct Receiver {
    slot: Arc<SampleSlot>,
    start: Instant,
    last_frame_ms: Arc<AtomicU64>,
}

fn bgra_sample_to_padded_image(sample: &CMSampleBuffer) -> Option<(Image, (usize, usize))> {
    let buffer = sample.pixel_buffer()?;
    let pixels = buffer.lock(CVPixelBufferLockFlags::READ_ONLY).ok()?;
    let (w, h, stride) = (pixels.width(), pixels.height(), pixels.bytes_per_row());
    if w == 0 || h == 0 {
        return None;
    }
    // Safety: the buffer stays locked for reading for as long as `pixels` lives.
    let data = unsafe { pixels.as_slice() }?;
    // A screen is seldom a whole number of squares. The picture is filled out with black at the right and the
    // bottom, never stretched: stretching blurs text and makes what scrolled differ from what it was.
    let (wide, high) = (w.next_multiple_of(UNIT), h.next_multiple_of(UNIT));
    let mut rgb = Vec::with_capacity(wide * high * 3);
    for row in data.chunks(stride).take(h) {
        rgb.extend(row[..w * 4].as_chunks::<4>().0.iter().flat_map(|p| [p[2], p[1], p[0]]));
        rgb.resize(rgb.len() + (wide - w) * 3, 0);
    }
    rgb.resize(wide * high * 3, 0);
    Image::new(wide, high, rgb).ok().map(|image| (image, (w, h)))
}

impl SCStreamOutputTrait for Receiver {
    fn did_output_sample_buffer(&self, sample: CMSampleBuffer, _: SCStreamOutputType) {
        // macOS marks frames in which nothing changed. Those carry no picture.
        if !matches!(sample.frame_status(), Some(SCFrameStatus::Complete | SCFrameStatus::Started)) {
            return;
        }
        // Only accept sample buffers that carry an actual IOSurface pixel buffer; defer the 2.83 MB
        // BGRA->RGB allocation & swizzle until `Screen::newest()` consumes the frame.
        if sample.pixel_buffer().is_none() {
            return;
        }
        let elapsed = self.start.elapsed();
        self.last_frame_ms.store(elapsed.as_millis().max(1) as u64, Ordering::Release);
        let age = sample.display_time().map_or(0.0, seconds_since);
        self.slot.put(elapsed.as_secs_f64() - age, sample);
    }
}

/// Resamples mono audio from `from` Hz to `to` Hz (supports both downsampling, e.g. 48->24 kHz, and upsampling,
/// e.g. 16 kHz Bluetooth HFP -> 24 kHz).
pub struct Slower {
    from: usize,
    to: usize,
    owed: usize,
    sum: f32,
    count: usize,
}

impl Slower {
    pub fn new(from: usize, to: usize) -> Self {
        Self { from: from.max(1), to, owed: 0, sum: 0.0, count: 0 }
    }

    pub fn take(&mut self, samples: impl Iterator<Item = f32>) -> Vec<f32> {
        let mut out = vec![];
        for s in samples {
            (self.sum, self.count, self.owed) = (self.sum + s, self.count + 1, self.owed + self.to);
            if self.owed >= self.from {
                let value = self.sum / self.count as f32;
                while self.owed >= self.from {
                    out.push(value);
                    self.owed -= self.from;
                }
                (self.sum, self.count) = (0.0, 0);
            }
        }
        out
    }
}

/// The microphone, on the same capture as the screen. Sound is passed on as it comes, one channel, at the engine's
/// rate. Nothing of it is kept here.
struct Microphone {
    to: Mutex<(mpsc::Sender<Vec<f32>>, Option<Slower>)>,
}

impl SCStreamOutputTrait for Microphone {
    fn did_output_sample_buffer(&self, sample: CMSampleBuffer, _: SCStreamOutputType) {
        let Some(format) = sample.format_description() else { return };
        let (Some(rate), Some(channels)) = (format.audio_sample_rate(), format.audio_channel_count()) else { return };
        let Ok(list) = sample.audio_buffer_list() else { return };
        let Some(first) = list.get(0) else { return };
        // Several channels come either each in a buffer of its own, or taking turns in one. The first is enough.
        let step = if list.num_buffers() > 1 { 1 } else { channels.max(1) as usize };
        let bytes = first.data();
        let samples: Vec<f32> = match (format.audio_is_float(), format.audio_bits_per_channel()) {
            (true, Some(32)) => bytes.as_chunks::<4>().0.iter().step_by(step).map(|b| f32::from_le_bytes(*b)).collect(),
            (false, Some(16)) => bytes.as_chunks::<2>().0.iter().step_by(step).map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0).collect(),
            _ => return,
        };
        let mut to = self.to.lock().unwrap();
        let rate = rate as usize;
        if to.1.as_ref().is_none_or(|s| s.from != rate) {
            to.1 = Some(Slower::new(rate, engine::hear::RATE));
        }
        let sound = to.1.as_mut().unwrap().take(samples.into_iter());
        let _ = to.0.send(sound);
    }
}

fn settings((w, h): (usize, usize)) -> Result<SCStreamConfiguration> {
    // The cursor is left out: it would count as a change of whatever is under it.
    Ok(SCStreamConfiguration::new()
        .with_width(w as u32)
        .with_height(h as u32)
        .with_scales_to_fit(true)
        .with_preserves_aspect_ratio(false)?
        .with_pixel_format(PixelFormat::BGRA)
        .with_shows_cursor(false))
}

impl Screen {
    /// `index` picks one of several displays, in the order the system lists them. With `sound`, the microphone is
    /// captured too, and what it picks up is sent there. When `max_width > 0`, ScreenCaptureKit downscales frames on
    /// the Apple GPU while preserving aspect ratio.
    #[allow(dead_code)]
    pub fn start(start: Instant, index: usize, max_width: usize, sound: Option<mpsc::Sender<Vec<f32>>>) -> Result<Self> {
        Self::start_with_excluded_fps(start, index, max_width, 15.0, sound, &[], &[])
    }

    pub fn start_with_fps(
        start: Instant,
        index: usize,
        max_width: usize,
        fps: f64,
        sound: Option<mpsc::Sender<Vec<f32>>>,
    ) -> Result<Self> {
        Self::start_with_excluded_fps(start, index, max_width, fps, sound, &[], &[])
    }

    /// Starts screen capture while excluding `excluded_app_pids` (preferred on macOS 15+: excludes all
    /// current and future windows of `LiveVLM.app` cleanly without live `update_content_filter` calls,
    /// while leaving the separate `canvas-overlay` helper process visible) or `excluded_window_ids`.
    #[allow(dead_code)]
    pub fn start_with_excluded(
        start: Instant,
        index: usize,
        max_width: usize,
        sound: Option<mpsc::Sender<Vec<f32>>>,
        excluded_app_pids: &[i32],
        excluded_window_ids: &[u32],
    ) -> Result<Self> {
        Self::start_with_excluded_fps(start, index, max_width, 15.0, sound, excluded_app_pids, excluded_window_ids)
    }

    /// Like `start_with_excluded`, honoring requested `fps` (clamped to `>= 15` so capture always
    /// beats the 5 fps poll and 450 ms liveness watchdog while never capping `--fps > 15`).
    pub fn start_with_excluded_fps(
        start: Instant,
        index: usize,
        max_width: usize,
        fps: f64,
        sound: Option<mpsc::Sender<Vec<f32>>>,
        excluded_app_pids: &[i32],
        excluded_window_ids: &[u32],
    ) -> Result<Self> {
        if !has_screen_permission() {
            bail!("no Screen Recording permission. Allow it in System Settings > Privacy & Security > Screen & System Audio Recording, for the app this was started from");
        }
        let content = SCShareableContent::get()?;
        let displays = content.displays();
        let sizes: Vec<String> = displays.iter().map(|d| format!("{} x {}", d.width(), d.height())).collect();
        let display = displays.into_iter().nth(index).with_context(|| format!("no display {index}; found {sizes:?}"))?;
        let size = (display.width() as usize, display.height() as usize);
        let cap = if max_width > 0 && size.0 > max_width {
            let h = ((size.1 as f64 * max_width as f64 / size.0 as f64).round() as usize).max(1);
            (max_width, h)
        } else {
            size
        };
        let mut canonical_pids = excluded_app_pids.to_vec();
        canonical_pids.sort_unstable();
        canonical_pids.dedup();
        let mut canonical_excl = excluded_window_ids.to_vec();
        canonical_excl.sort_unstable();
        canonical_excl.dedup();
        let filter = Arc::new(Self::build_filter(&content, &display, &canonical_pids, &canonical_excl)?);
        let slot = Arc::new(SampleSlot::default());
        let last_stream_frame_ms = Arc::new(AtomicU64::new(0));
        let capture_fps = if fps.is_finite() && fps > 0.0 {
            (fps.ceil() as u32).max(15)
        } else {
            15
        };
        let (stream, stopped) = Self::create_and_start_stream(
            &filter,
            cap,
            capture_fps,
            slot.clone(),
            start,
            sound.clone(),
            last_stream_frame_ms.clone(),
        )?;
        Ok(Self {
            slot,
            start,
            size,
            capture: cap,
            capture_fps,
            display_index: index,
            sound,
            excluded_app_pids: canonical_pids,
            excluded_ids: Mutex::new(canonical_excl),
            filter: Mutex::new(filter),
            stream: Mutex::new(Some((stream, stopped))),
            last_stream_frame_ms,
        })
    }

    fn build_filter(
        content: &SCShareableContent,
        display: &SCDisplay,
        excluded_app_pids: &[i32],
        excluded_window_ids: &[u32],
    ) -> Result<SCContentFilter> {
        if !excluded_app_pids.is_empty() {
            let all_apps = content.applications();
            let excl_apps: Vec<_> = all_apps
                .iter()
                .filter(|a| excluded_app_pids.contains(&a.process_id()))
                .collect();
            if !excl_apps.is_empty() {
                return Ok(SCContentFilter::create()
                    .with_display(display)
                    .with_excluding_applications(&excl_apps, &[])
                    .build()?);
            }
        }
        let all_windows = content.windows();
        let excl_refs: Vec<_> = all_windows
            .iter()
            .filter(|w| excluded_window_ids.contains(&w.window_id()))
            .collect();
        Ok(SCContentFilter::create()
            .with_display(display)
            .with_excluding_windows(&excl_refs)
            .build()?)
    }

    fn create_and_start_stream(
        filter: &SCContentFilter,
        cap: (usize, usize),
        capture_fps: u32,
        slot: Arc<SampleSlot>,
        start: Instant,
        sound: Option<mpsc::Sender<Vec<f32>>>,
        last_frame_ms: Arc<AtomicU64>,
    ) -> Result<(SCStream, Arc<AtomicBool>)> {
        // Default 15 fps cap halves WindowServer GPU compositor work while beating our 5 fps poll
        // and 450 ms post-action liveness watchdog (never capping `--fps > 15`); `queue_depth = 5`
        // keeps IOSurface pool headroom while `SampleSlot` defers BGRA->RGB to reads.
        let cfg = settings(cap)?
            .with_fps(capture_fps.max(15))
            .with_queue_depth(5)
            .with_captures_microphone(sound.is_some())?;
        let stopped = Arc::new(AtomicBool::new(false));
        let delegate = ScreenDelegate { stopped: stopped.clone() };
        let mut stream = SCStream::new_with_delegate(filter, &cfg, delegate)?;
        stream.add_output_handler(Receiver { slot, start, last_frame_ms }, SCStreamOutputType::Screen)?;
        if let Some(to) = sound {
            stream.add_output_handler(Microphone { to: Mutex::new((to, None)) }, SCStreamOutputType::Microphone)?;
        }
        stream.start_capture()?;
        Ok((stream, stopped))
    }

    /// Returns true if no active `SCStream` is installed or macOS reported `didStopWithError` on it.
    pub fn stream_stopped(&self) -> bool {
        match self.stream.lock().unwrap().as_ref() {
            Some((_, stopped)) => stopped.load(Ordering::Acquire),
            None => true,
        }
    }

    /// Elapsed milliseconds (since session start) of the most recent frame pushed by `SCStream` (`0` if none yet).
    pub fn last_stream_frame_ms(&self) -> u64 {
        self.last_stream_frame_ms.load(Ordering::Acquire)
    }

    /// Tears down and drops the old `SCStream` completely before recreating a fresh `SCStream` with its own
    /// isolated delegate flag (preventing overlapping `Microphone` taps or stale late `didStopWithError` callbacks).
    pub fn restart_stream(&self) -> Result<()> {
        let content = SCShareableContent::get()?;
        let displays = content.displays();
        let display = displays
            .into_iter()
            .nth(self.display_index)
            .with_context(|| format!("display {} disappeared during stream restart", self.display_index))?;
        let excl = self.excluded_ids.lock().unwrap().clone();
        let new_filter = Arc::new(Self::build_filter(&content, &display, &self.excluded_app_pids, &excl)?);

        let mut stream_guard = self.stream.lock().unwrap();
        // Stop and drop the old stream completely before starting a replacement so two streams never overlap.
        if let Some((old_stream, _)) = stream_guard.take() {
            let _ = old_stream.stop_capture();
            drop(old_stream);
        }
        let (new_stream, new_stopped) = Self::create_and_start_stream(
            &new_filter,
            self.capture,
            self.capture_fps,
            self.slot.clone(),
            self.start,
            self.sound.clone(),
            self.last_stream_frame_ms.clone(),
        )?;
        *stream_guard = Some((new_stream, new_stopped));
        *self.filter.lock().unwrap() = new_filter;
        Ok(())
    }

    /// Dynamically updates excluded window IDs when app-level PID exclusion is not active.
    /// Commits `excluded_ids` only after `update_content_filter` succeeds and holds the `stream` lock
    /// across updating `filter` to stay race-free with `restart_stream`.
    pub fn update_excluded_windows(&self, excluded_window_ids: &[u32]) -> Result<()> {
        if !self.excluded_app_pids.is_empty() {
            return Ok(());
        }
        let mut canonical = excluded_window_ids.to_vec();
        canonical.sort_unstable();
        canonical.dedup();
        if *self.excluded_ids.lock().unwrap() == canonical {
            return Ok(());
        }
        let content = SCShareableContent::get()?;
        let displays = content.displays();
        let Some(display) = displays.into_iter().nth(self.display_index) else {
            return Ok(());
        };
        let new_filter = Arc::new(Self::build_filter(&content, &display, &self.excluded_app_pids, &canonical)?);
        let stream_guard = self.stream.lock().unwrap();
        if let Some((stream, _)) = stream_guard.as_ref() {
            stream.update_content_filter(&new_filter)?;
        }
        *self.filter.lock().unwrap() = new_filter;
        *self.excluded_ids.lock().unwrap() = canonical;
        Ok(())
    }

    /// Captures a sharp native Retina sub-rectangle via `SCScreenshotManager::capture_sample_buffer` for an
    /// on-demand `Out::Zoom` request, returning a `UNIT`-aligned RGB image (zero black padding) and its exact
    /// `[x0, y0, x1, y1]` bounds in padded Region 0 `0..=1000` coordinates.
    pub fn capture_zoom_rect(&self, box_1000: [u16; 4], picture: (usize, usize), capture: (usize, usize)) -> Result<(Image, [u16; 4])> {
        let (pic_w, pic_h) = (picture.0.max(1) as f64, picture.1.max(1) as f64);
        let (cap_w, cap_h) = (capture.0.max(1) as f64, capture.1.max(1) as f64);
        let (disp_w, disp_h) = (self.size.0.max(1) as f64, self.size.1.max(1) as f64);

        let active_max_x = (cap_w / pic_w) * 1000.0;
        let active_max_y = (cap_h / pic_h) * 1000.0;
        // Symmetrically pad narrow boxes to >= 160 normalized units within the active area so bottom/right edges don't shrink.
        let pad_active = |a: u16, b: u16, limit: f64| -> (f64, f64) {
            let mut lo = (a as f64).clamp(0.0, (limit - 1.0).max(0.0));
            let mut hi = (b as f64).clamp((lo + 1.0).min(limit), limit);
            let min_span = 160.0f64.min(limit);
            if hi - lo < min_span {
                let c = (lo + hi) * 0.5;
                lo = c - min_span * 0.5;
                hi = lo + min_span;
                if lo < 0.0 {
                    hi -= lo;
                    lo = 0.0;
                }
                if hi > limit {
                    lo -= hi - limit;
                    hi = limit;
                }
            }
            (lo.clamp(0.0, (limit - 1.0).max(0.0)), hi.clamp(1.0, limit))
        };
        let (x0_n, x1_n) = pad_active(box_1000[0], box_1000[2], active_max_x);
        let (y0_n, y1_n) = pad_active(box_1000[1], box_1000[3], active_max_y);

        // Convert padded Region 0 `0..=1000` into logical display points (`CGRect`).
        let rx0_pt = (x0_n / 1000.0 * pic_w / cap_w * disp_w).floor().clamp(0.0, (disp_w - 1.0).max(0.0));
        let ry0_pt = (y0_n / 1000.0 * pic_h / cap_h * disp_h).floor().clamp(0.0, (disp_h - 1.0).max(0.0));
        let rx1_pt = (x1_n / 1000.0 * pic_w / cap_w * disp_w).ceil().clamp(rx0_pt + 1.0, disp_w);
        let ry1_pt = (y1_n / 1000.0 * pic_h / cap_h * disp_h).ceil().clamp(ry0_pt + 1.0, disp_h);
        let (rw_pt, rh_pt) = (rx1_pt - rx0_pt, ry1_pt - ry0_pt);

        // Target 2x Retina backing pixel density, capped to <= 1280px max side and <= 256 ViT squares.
        let (nat_w, nat_h) = (rw_pt * 2.0, rh_pt * 2.0);
        const MAX_SIDE: f64 = 1280.0;
        const MAX_SQUARES: usize = 256;
        let mut scale = (MAX_SIDE / nat_w.max(nat_h)).min(1.5);
        let sq_est = (nat_w * scale / UNIT as f64) * (nat_h * scale / UNIT as f64);
        if sq_est > MAX_SQUARES as f64 {
            scale *= (MAX_SQUARES as f64 / sq_est).sqrt();
        }
        let max_side_u = (MAX_SIDE as usize / UNIT) * UNIT;
        let mut dst_w = (((nat_w * scale / UNIT as f64).round() as usize).max(2) * UNIT).min(max_side_u);
        let mut dst_h = (((nat_h * scale / UNIT as f64).round() as usize).max(2) * UNIT).min(max_side_u);
        while (dst_w / UNIT) * (dst_h / UNIT) > MAX_SQUARES {
            if dst_w >= dst_h && dst_w > UNIT * 2 {
                dst_w -= UNIT;
            } else if dst_h > UNIT * 2 {
                dst_h -= UNIT;
            } else {
                break;
            }
        }

        let cfg = SCStreamConfiguration::new()
            .with_source_rect(CGRect::new(rx0_pt, ry0_pt, rw_pt, rh_pt))
            .with_width(dst_w as u32)
            .with_height(dst_h as u32)
            .with_scales_to_fit(true)
            .with_preserves_aspect_ratio(false)?
            .with_pixel_format(PixelFormat::BGRA)
            .with_shows_cursor(false);

        let filter = self.filter.lock().unwrap().clone();
        let sample = SCScreenshotManager::capture_sample_buffer(&filter, &cfg)
            .map_err(|e| anyhow::anyhow!("SCScreenshotManager zoom capture failed: {e}"))?;
        let buffer = sample.pixel_buffer().context("zoom capture returned no pixel buffer")?;
        let pixels = buffer.lock(CVPixelBufferLockFlags::READ_ONLY).map_err(|e| anyhow::anyhow!("lock zoom buffer: {e:?}"))?;
        let (w, h, stride) = (pixels.width(), pixels.height(), pixels.bytes_per_row());
        if w != dst_w || h != dst_h {
            bail!("zoom capture returned {w}x{h}, expected {dst_w}x{dst_h}");
        }
        // Safety: buffer stays locked while reading slice.
        let data = unsafe { pixels.as_slice() }.context("zoom pixel slice unavailable")?;
        let mut rgb = Vec::with_capacity(w * h * 3);
        for row in data.chunks(stride).take(h) {
            rgb.extend(row[..w * 4].as_chunks::<4>().0.iter().flat_map(|p| [p[2], p[1], p[0]]));
        }
        let img = Image::new(w, h, rgb)?;

        // Project exact captured display-point rect back into padded Region 0 `0..=1000` space (zero drift).
        let inv_x = 1000.0 * (cap_w / pic_w) / disp_w;
        let inv_y = 1000.0 * (cap_h / pic_h) / disp_h;
        let ex0 = (rx0_pt * inv_x).round().clamp(0.0, 999.0) as u16;
        let ey0 = (ry0_pt * inv_y).round().clamp(0.0, 999.0) as u16;
        let ex1 = (rx1_pt * inv_x).round().clamp((ex0 + 1) as f64, 1000.0) as u16;
        let ey1 = (ry1_pt * inv_y).round().clamp((ey0 + 1) as f64, 1000.0) as u16;
        Ok((img, [ex0, ey0, ex1, ey1]))
    }
}

impl Drop for Screen {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.stream.lock()
            && let Some((stream, _)) = guard.take()
        {
            let _ = stream.stop_capture();
        }
    }
}

impl Source for Screen {
    fn size(&self) -> (usize, usize) {
        self.size
    }

    fn capture_size(&self) -> (usize, usize) {
        self.capture
    }

    fn newest(&self, wait: Duration) -> Option<(f64, Image, (usize, usize))> {
        let (at, sample) = self.slot.take(wait)?;
        let (image, cap) = bgra_sample_to_padded_image(&sample)?;
        Some((at, image, cap))
    }

    fn capture_native_zoom(&self, box_1000: [u16; 4], picture: (usize, usize), capture: (usize, usize)) -> Option<Result<(Image, [u16; 4])>> {
        Some(self.capture_zoom_rect(box_1000, picture, capture))
    }

    fn capture_initial_frame(&self) -> Option<Captured> {
        let cfg = settings(self.capture).ok()?;
        let filter = self.filter.lock().unwrap().clone();
        let sample = SCScreenshotManager::capture_sample_buffer(&filter, &cfg).ok()?;
        let (image, cap) = bgra_sample_to_padded_image(&sample)?;
        Some((self.start.elapsed().as_secs_f64(), image, cap))
    }
}

// ---------------------------------------------------------------- a made-up screen

/// A desktop with text-like detail: a window moves across it for six seconds, then everything holds still for two.
pub struct TestScreen {
    slot: Arc<Slot>,
}

/// What else happens on the made-up screen.
#[derive(Clone, Copy, PartialEq)]
pub enum Made {
    Quiet,
    /// A small mark in the top right corner changes in every frame, like a spinner or a video.
    Busy,
    /// No moving window. A page of text in the middle, under a header that stays, scrolls 260 pixels every 0.65
    /// seconds, taking 0.3 seconds over each step.
    Scroll,
}

const SIZE: (usize, usize) = (1920, 1200);

fn draw(now: f64, (w, h): (usize, usize), kind: Made) -> Image {
    if kind == Made::Scroll {
        return draw_scroll(now, (w, h));
    }
    let busy = kind == Made::Busy;
    let t = now;
    let t = (t / 8.0).floor() * 6.0 + (t % 8.0).min(6.0);
    let (left, top) = ((t * 0.07 % 0.6 * w as f64) as usize, h / 4);
    let mut rgb = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let window = (left..left + w / 3).contains(&x) && (top..top + h / 2).contains(&y);
            let (u, v) = if window { (x - left, y - top) } else { (x, y) };
            // Rows of short dark strokes, about as busy as text.
            let ink = v / 6 % 3 == 1 && ((u / 3 * 2654435761) ^ (v / 18 * 40503)) % 5 < 2;
            let paper = if window { [250, 250, 250] } else { [(x * 60 / w) as u8 + 30, 60, (y * 60 / h) as u8 + 90] };
            let mark = busy && x >= w - w / 24 && y < h / 15;
            let shade = ((now * 30.0) as usize * 37 % 200) as u8 + 40;
            rgb.extend(if mark { [shade, 255 - shade, 90] } else if ink { [30, 30, 30] } else { paper });
        }
    }
    Image::new(w, h, rgb).expect("sizes match")
}

/// The page is not lined up with the squares, as a real one would not be.
fn draw_scroll(now: f64, (w, h): (usize, usize)) -> Image {
    let (step, part) = ((now / 0.65).floor(), (now % 0.65 / 0.3).min(1.0));
    let scrolled = ((step + part * part * (3.0 - 2.0 * part)) * 260.0 * w as f64 / SIZE.0 as f64) as usize;
    let (left, right, top, header) = (w * 36 / 100, w * 78 / 100, h / 10, h / 10 + h / 25);
    let mut rgb = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let page = (left..right).contains(&x) && y >= top;
            let (u, v) = if page && y >= header { (x - left, y - header + scrolled) } else { (x, y) };
            let ink = if page { v % 22 > 7 && ((u / 3 * 2654435761) ^ (v / 2 * 40503)) % 5 < 2 } else { v / 6 % 3 == 1 && ((u / 3 * 2654435761) ^ (v / 18 * 40503)) % 5 < 2 };
            let paper = if !page { [(x * 60 / w) as u8 + 30, 60, (y * 60 / h) as u8 + 90] } else if y < header { [225, 228, 235] } else { [252, 252, 252] };
            rgb.extend(if ink { [30, 30, 30] } else { paper });
        }
    }
    Image::new(w, h, rgb).expect("sizes match")
}

impl TestScreen {
    pub fn start(start: Instant, kind: Made) -> Self {
        let slot = Arc::new(Slot::default());
        let s = slot.clone();
        std::thread::spawn(move || {
            let dim = fit(SIZE.0, SIZE.1, 1.0, UNIT);
            while Arc::strong_count(&s) > 1 {
                let at = start.elapsed().as_secs_f64();
                s.put(at, draw(at, dim, kind), dim);
                std::thread::sleep(Duration::from_millis(33));
            }
        });
        Self { slot }
    }
}

impl Source for TestScreen {
    fn size(&self) -> (usize, usize) {
        SIZE
    }

    fn newest(&self, wait: Duration) -> Option<(f64, Image, (usize, usize))> {
        self.slot.take(wait)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slower_handles_both_downsampling_and_bluetooth_upsampling() {
        let mut down = Slower::new(48_000, 24_000);
        let out = down.take((0..480).map(|i| if i % 2 == 0 { 0.2 } else { 0.6 }));
        assert_eq!(out.len(), 240);
        assert!(out.iter().all(|&v| (v - 0.4).abs() < 1e-6));

        let mut up = Slower::new(16_000, 24_000);
        let out = up.take((0..160).map(|_| 0.5));
        assert_eq!(out.len(), 240);
        assert!(out.iter().all(|&v| (v - 0.5).abs() < 1e-6));
    }
}
