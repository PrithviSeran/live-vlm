//! Executes `engine::action::Action` on macOS via CoreGraphics `CGEvent`s.
//! Requires Accessibility permission in System Settings > Privacy & Security > Accessibility.

use anyhow::{Result, bail};
use engine::action::Action;
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::sleep;
use std::time::{Duration, Instant};

#[repr(C)]
#[derive(Clone, Copy)]
struct CGPoint {
    x: f64,
    y: f64,
}

type CGEventRef = *mut c_void;
type CGEventSourceRef = *mut c_void;

const HID_TAP: u32 = 0;
const HEAD_INSERT_TAP: u32 = 0;
const TAP_OPTION_LISTEN_ONLY: u32 = 1;
const LEFT_DOWN: u32 = 1;
const LEFT_UP: u32 = 2;
const RIGHT_DOWN: u32 = 3;
const RIGHT_UP: u32 = 4;
const MOUSE_MOVED: u32 = 5;
const LEFT_DRAGGED: u32 = 6;
const KEY_DOWN: u32 = 10;
const FLAGS_CHANGED: u32 = 12;
const SCROLL_WHEEL: u32 = 22;
const TAP_DISABLED_BY_TIMEOUT: u32 = 0xFFFF_FFFE;
const TAP_DISABLED_BY_USER_INPUT: u32 = 0xFFFF_FFFF;
const BTN_LEFT: u32 = 0;
const BTN_RIGHT: u32 = 1;
const FIELD_MOUSE_EVENT_NUMBER: u32 = 0;
const FIELD_CLICK_STATE: u32 = 1;
const FIELD_MOUSE_DELTA_X: u32 = 4;
const FIELD_MOUSE_DELTA_Y: u32 = 5;
const FIELD_SOURCE_USER_DATA: u32 = 42;
const SCROLL_UNIT_LINE: u32 = 1;

/// Unique tag placed in `kCGEventSourceUserData` on all synthetic events we post so the passive user-takeover
/// monitor ignores our own clicks, drags, scrolls, and keystrokes.
const SYNTHETIC_TAG: i64 = 0x5157_454E_4143_5401;

const FLAG_SHIFT: u64 = 1 << 17;
const FLAG_CTRL: u64 = 1 << 18;
const FLAG_ALT: u64 = 1 << 19;
const FLAG_CMD: u64 = 1 << 20;

const KEY_CMD: u16 = 0x37;
const KEY_SHIFT: u16 = 0x38;
const KEY_ALT: u16 = 0x3A;
const KEY_CTRL: u16 = 0x3B;

static DRAG_EVENT_NUM: AtomicI64 = AtomicI64::new(1);
static ACTING: AtomicBool = AtomicBool::new(false);
static EMERGENCY_ABORT: AtomicBool = AtomicBool::new(false);
static LAST_ACT_END_MS: AtomicU64 = AtomicU64::new(0);
static EPOCH: OnceLock<Instant> = OnceLock::new();

/// Sets or clears the process-wide emergency-stop abort flag checked inside `apply_set_keys`
/// (under `HELD_KEYS`) and inside multi-step `perform` loops (`Drag`, `Type`, `HoldKey`).
pub fn set_emergency_abort(aborted: bool) {
    EMERGENCY_ABORT.store(aborted, Ordering::SeqCst);
    if aborted {
        release_all_held_keys();
    }
}

pub fn is_emergency_aborted() -> bool {
    EMERGENCY_ABORT.load(Ordering::SeqCst)
}

#[derive(Default)]
struct HeldKeyState {
    /// Currently held non-modifier virtual keycodes (in press order).
    main: Vec<u16>,
    /// Currently held modifier `(keycode, flag_bit)` pairs (in press order).
    modifiers: Vec<(u16, u64)>,
    flags: u64,
    last_updated: Option<Instant>,
}

static HELD_KEYS: OnceLock<Mutex<HeldKeyState>> = OnceLock::new();

fn held_keys_lock() -> &'static Mutex<HeldKeyState> {
    HELD_KEYS.get_or_init(|| Mutex::new(HeldKeyState::default()))
}

/// Pure diff helper: returns `(to_release, to_press)` preserving order.
fn diff_keycodes(current: &[u16], desired: &[u16]) -> (Vec<u16>, Vec<u16>) {
    let to_release = current.iter().copied().filter(|k| !desired.contains(k)).collect();
    let to_press = desired.iter().copied().filter(|k| !current.contains(k)).collect();
    (to_release, to_press)
}

/// Immediately releases any keys currently held by `Action::SetKeys`. Safe and fast no-op if none are held.
pub fn release_all_held_keys() {
    let _ = apply_set_keys(&[]);
}

/// Returns the number of currently held non-modifier + modifier keys (for UI telemetry).
pub fn held_key_count() -> usize {
    let st = held_keys_lock().lock().unwrap();
    st.main.len() + st.modifiers.len()
}

/// Auto-releases held keys if no `set_keys` update has arrived within `max_idle` (prevents stuck keys on stalls).
pub fn maybe_release_stale_held_keys(max_idle: Duration) -> bool {
    let stale = {
        let st = held_keys_lock().lock().unwrap();
        let any_held = !st.main.is_empty() || !st.modifiers.is_empty();
        any_held && st.last_updated.is_some_and(|t| t.elapsed() >= max_idle)
    };
    if stale {
        release_all_held_keys();
    }
    stale
}

/// Updates the OS held-key state to match `keys` without sleeping (zero-block real-time control).
fn apply_set_keys(keys: &[String]) -> Result<()> {
    let mut target_flags = 0u64;
    let mut target_mods: Vec<(u16, u64)> = vec![];
    let mut target_main: Vec<u16> = vec![];
    for k in keys {
        match k.as_str() {
            "cmd" | "command" | "meta" | "super" if target_flags & FLAG_CMD == 0 => {
                target_flags |= FLAG_CMD;
                target_mods.push((KEY_CMD, FLAG_CMD));
            }
            "ctrl" | "control" if target_flags & FLAG_CTRL == 0 => {
                target_flags |= FLAG_CTRL;
                target_mods.push((KEY_CTRL, FLAG_CTRL));
            }
            "alt" | "opt" | "option" if target_flags & FLAG_ALT == 0 => {
                target_flags |= FLAG_ALT;
                target_mods.push((KEY_ALT, FLAG_ALT));
            }
            "shift" if target_flags & FLAG_SHIFT == 0 => {
                target_flags |= FLAG_SHIFT;
                target_mods.push((KEY_SHIFT, FLAG_SHIFT));
            }
            "cmd" | "command" | "meta" | "super"
            | "ctrl" | "control"
            | "alt" | "opt" | "option"
            | "shift" => {}
            other => {
                let code = keycode(other)?;
                if !target_main.contains(&code) {
                    target_main.push(code);
                }
            }
        }
    }

    let mut st = held_keys_lock().lock().unwrap();
    if !keys.is_empty() && is_emergency_aborted() {
        bail!("paused by user (emergency stop)");
    }
    if st.main == target_main && st.flags == target_flags {
        if !st.main.is_empty() || !st.modifiers.is_empty() {
            st.last_updated = Some(Instant::now());
        }
        return Ok(());
    }

    let (release_main, press_main) = diff_keycodes(&st.main, &target_main);
    let cur_flags = st.flags;
    for code in release_main.into_iter().rev() {
        post_key(code, false, cur_flags)?;
    }

    // Update modifiers if changed.
    let mut active_flags = st.flags;
    for &(mod_code, bit) in st.modifiers.iter().rev() {
        if target_flags & bit == 0 {
            active_flags &= !bit;
            post_flags(mod_code, active_flags)?;
        }
    }
    for &(mod_code, bit) in &target_mods {
        if st.flags & bit == 0 {
            active_flags |= bit;
            post_flags(mod_code, active_flags)?;
        }
    }

    for code in press_main {
        post_key(code, true, target_flags)?;
    }

    st.main = target_main;
    st.modifiers = target_mods;
    st.flags = target_flags;
    st.last_updated = if st.main.is_empty() && st.modifiers.is_empty() { None } else { Some(Instant::now()) };
    Ok(())
}

fn epoch_ms() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

struct ActingGuard;

impl ActingGuard {
    fn enter() -> Self {
        let _ = EPOCH.get_or_init(Instant::now);
        ACTING.store(true, Ordering::SeqCst);
        Self
    }
}

impl Drop for ActingGuard {
    fn drop(&mut self) {
        LAST_ACT_END_MS.store(epoch_ms(), Ordering::SeqCst);
        ACTING.store(false, Ordering::SeqCst);
    }
}

type CGEventTapCallBack = unsafe extern "C" fn(*mut c_void, u32, CGEventRef, *mut c_void) -> CGEventRef;

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGEventCreateMouseEvent(source: CGEventSourceRef, kind: u32, pos: CGPoint, button: u32) -> CGEventRef;
    fn CGEventCreateKeyboardEvent(source: CGEventSourceRef, keycode: u16, down: bool) -> CGEventRef;
    fn CGEventKeyboardSetUnicodeString(event: CGEventRef, len: usize, chars: *const u16);
    fn CGEventCreateScrollWheelEvent(source: CGEventSourceRef, units: u32, wheel_count: u32, wheel1: i32) -> CGEventRef;
    fn CGEventSetType(event: CGEventRef, kind: u32);
    fn CGEventSetIntegerValueField(event: CGEventRef, field: u32, value: i64);
    fn CGEventGetIntegerValueField(event: CGEventRef, field: u32) -> i64;
    fn CGEventGetLocation(event: CGEventRef) -> CGPoint;
    fn CGEventSetFlags(event: CGEventRef, flags: u64);
    fn CGEventPost(tap: u32, event: CGEventRef);
    fn CGWarpMouseCursorPosition(pos: CGPoint) -> i32;
    fn CGWindowListCopyWindowInfo(option: u32, relative_to_window: u32) -> *const c_void;
    fn CGEventTapCreate(
        tap: u32,
        place: u32,
        options: u32,
        events_of_interest: u64,
        callback: CGEventTapCallBack,
        user_info: *mut c_void,
    ) -> *mut c_void;
    fn CGEventTapEnable(tap: *mut c_void, enable: bool);
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFRunLoopCommonModes: *const c_void;
    fn CFRelease(cf: *const c_void);
    fn CFMachPortCreateRunLoopSource(allocator: *const c_void, port: *mut c_void, order: isize) -> *mut c_void;
    fn CFRunLoopGetCurrent() -> *mut c_void;
    fn CFRunLoopAddSource(rl: *mut c_void, source: *mut c_void, mode: *const c_void);
    fn CFRunLoopRun();
    fn CFArrayGetCount(array: *const c_void) -> isize;
    fn CFArrayGetValueAtIndex(array: *const c_void, idx: isize) -> *const c_void;
    fn CFDictionaryGetValue(dict: *const c_void, key: *const c_void) -> *const c_void;
    fn CFStringCreateWithCString(alloc: *const c_void, c_str: *const std::ffi::c_char, encoding: u32) -> *const c_void;
    fn CFStringGetCString(the_string: *const c_void, buffer: *mut std::ffi::c_char, buffer_size: isize, encoding: u32) -> bool;
    fn CFNumberGetValue(number: *const c_void, the_type: isize, value_ptr: *mut c_void) -> bool;
}

/// Returns the frontmost macOS application and window title (e.g. `"Safari — Coolmath Games"`) via
/// `CGWindowListCopyWindowInfo` (< 0.3 ms, zero subprocesses).
pub fn active_app() -> Option<String> {
    const K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY: u32 = 1;
    const K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS: u32 = 1 << 4;
    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const K_CF_NUMBER_SINT32_TYPE: isize = 3;

    unsafe fn cf_str(s: &std::ffi::CStr) -> *const c_void {
        unsafe { CFStringCreateWithCString(null(), s.as_ptr(), K_CF_STRING_ENCODING_UTF8) }
    }
    unsafe fn read_cf_string(ptr: *const c_void) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        let mut buf = [0u8; 512];
        let ok = unsafe { CFStringGetCString(ptr, buf.as_mut_ptr() as *mut std::ffi::c_char, buf.len() as isize, K_CF_STRING_ENCODING_UTF8) };
        if !ok {
            return None;
        }
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8(buf[..len].to_vec()).ok()
    }

    // Safety: standard CoreGraphics/CoreFoundation read-only window-list query; all CF objects are released.
    unsafe {
        let list = CGWindowListCopyWindowInfo(
            K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
            0,
        );
        if list.is_null() {
            return None;
        }
        let k_layer = cf_str(c"kCGWindowLayer");
        let k_owner = cf_str(c"kCGWindowOwnerName");
        let k_name = cf_str(c"kCGWindowName");
        let mut result = None;
        let count = CFArrayGetCount(list);
        for i in 0..count {
            let dict = CFArrayGetValueAtIndex(list, i);
            if dict.is_null() {
                continue;
            }
            let layer_ptr = CFDictionaryGetValue(dict, k_layer);
            let mut layer: i32 = -1;
            if layer_ptr.is_null()
                || !CFNumberGetValue(layer_ptr, K_CF_NUMBER_SINT32_TYPE, (&mut layer as *mut i32).cast())
                || layer != 0
            {
                continue;
            }
            let Some(owner) = read_cf_string(CFDictionaryGetValue(dict, k_owner)) else { continue };
            let owner = owner.trim();
            if owner.is_empty()
                || matches!(owner, "Window Server" | "Control Center" | "Dock" | "SystemUIServer" | "Notification Center")
            {
                continue;
            }
            let title = read_cf_string(CFDictionaryGetValue(dict, k_name)).unwrap_or_default();
            let title = title.trim();
            let label = if title.is_empty() {
                owner.to_string()
            } else {
                let clipped: String = title.chars().take(80).collect();
                format!("{owner} — {clipped}")
            };
            result = Some(label);
            break;
        }
        if !k_layer.is_null() { CFRelease(k_layer); }
        if !k_owner.is_null() { CFRelease(k_owner); }
        if !k_name.is_null() { CFRelease(k_name); }
        CFRelease(list);
        result
    }
}

#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    fn AXIsProcessTrusted() -> bool;
}

/// Non-prompting check for macOS Accessibility permission.
pub fn has_access() -> bool {
    // Safety: read-only system trust query.
    unsafe { AXIsProcessTrusted() }
}

/// Verifies macOS Accessibility permission so `CGEventPost` is allowed to drive mouse & keyboard.
pub fn check_access() -> Result<()> {
    if !has_access() {
        bail!("no Accessibility permission. Allow it in System Settings > Privacy & Security > Accessibility, for the app/terminal this was started from");
    }
    Ok(())
}

fn post_mouse(kind: u32, pos: CGPoint, button: u32, clicks: Option<i64>) -> Result<()> {
    post_mouse_ext(kind, pos, button, clicks, None, None)
}

fn post_mouse_ext(
    kind: u32,
    pos: CGPoint,
    button: u32,
    clicks: Option<i64>,
    event_num: Option<i64>,
    delta: Option<(i64, i64)>,
) -> Result<()> {
    // Safety: creates, configures, posts, and releases a standalone CoreGraphics mouse event.
    unsafe {
        let ev = CGEventCreateMouseEvent(null_mut(), kind, pos, button);
        if ev.is_null() {
            bail!("CGEventCreateMouseEvent returned null");
        }
        if let Some(c) = clicks {
            CGEventSetIntegerValueField(ev, FIELD_CLICK_STATE, c);
        }
        if let Some(n) = event_num {
            CGEventSetIntegerValueField(ev, FIELD_MOUSE_EVENT_NUMBER, n);
        }
        if let Some((dx, dy)) = delta {
            CGEventSetIntegerValueField(ev, FIELD_MOUSE_DELTA_X, dx);
            CGEventSetIntegerValueField(ev, FIELD_MOUSE_DELTA_Y, dy);
        }
        CGEventSetIntegerValueField(ev, FIELD_SOURCE_USER_DATA, SYNTHETIC_TAG);
        CGEventPost(HID_TAP, ev);
        CFRelease(ev);
    }
    Ok(())
}

fn post_flags(mod_keycode: u16, flags: u64) -> Result<()> {
    // Safety: creates a keyboard event, converts it to `kCGEventFlagsChanged`, posts, and releases it.
    unsafe {
        let ev = CGEventCreateKeyboardEvent(null_mut(), mod_keycode, flags != 0);
        if ev.is_null() {
            bail!("CGEventCreateKeyboardEvent returned null");
        }
        CGEventSetType(ev, FLAGS_CHANGED);
        CGEventSetFlags(ev, flags);
        CGEventSetIntegerValueField(ev, FIELD_SOURCE_USER_DATA, SYNTHETIC_TAG);
        CGEventPost(HID_TAP, ev);
        CFRelease(ev);
    }
    Ok(())
}

fn post_key(keycode: u16, down: bool, flags: u64) -> Result<()> {
    // Safety: creates, posts, and releases a standalone CoreGraphics keyboard event.
    unsafe {
        let ev = CGEventCreateKeyboardEvent(null_mut(), keycode, down);
        if ev.is_null() {
            bail!("CGEventCreateKeyboardEvent returned null");
        }
        CGEventSetFlags(ev, flags);
        CGEventSetIntegerValueField(ev, FIELD_SOURCE_USER_DATA, SYNTHETIC_TAG);
        CGEventPost(HID_TAP, ev);
        CFRelease(ev);
    }
    Ok(())
}

fn post_unicode(chunk: &[u16]) -> Result<()> {
    // Safety: creates, attaches valid UTF-16 slice (<=16 units), posts, and releases keyboard events.
    unsafe {
        for down in [true, false] {
            let ev = CGEventCreateKeyboardEvent(null_mut(), 0, down);
            if ev.is_null() {
                bail!("CGEventCreateKeyboardEvent returned null");
            }
            CGEventKeyboardSetUnicodeString(ev, chunk.len(), chunk.as_ptr());
            CGEventSetIntegerValueField(ev, FIELD_SOURCE_USER_DATA, SYNTHETIC_TAG);
            CGEventPost(HID_TAP, ev);
            CFRelease(ev);
        }
    }
    Ok(())
}

fn post_scroll(lines: i32) -> Result<()> {
    // Safety: creates, posts, and releases a vertical scroll wheel event.
    unsafe {
        let ev = CGEventCreateScrollWheelEvent(null_mut(), SCROLL_UNIT_LINE, 1, lines);
        if ev.is_null() {
            bail!("CGEventCreateScrollWheelEvent returned null");
        }
        CGEventSetIntegerValueField(ev, FIELD_SOURCE_USER_DATA, SYNTHETIC_TAG);
        CGEventPost(HID_TAP, ev);
        CFRelease(ev);
    }
    Ok(())
}

struct TapState {
    tap: *mut c_void,
    start: Instant,
    last_emit: Option<(f64, &'static str)>,
    last_move_pos: Option<CGPoint>,
    on_input: Box<dyn Fn(f64, &'static str) + Send>,
}

/// Passive CoreGraphics event-tap callback that ignores synthetic events from `act::perform` and emits rate-limited
/// `(timestamp_s, kind)` notifications whenever the human physically clicks, drags, scrolls, types, or deliberately
/// moves the mouse (>40 pt).
unsafe extern "C" fn takeover_callback(_proxy: *mut c_void, kind: u32, event: CGEventRef, user_info: *mut c_void) -> CGEventRef {
    if user_info.is_null() {
        return event;
    }
    // Safety: `user_info` points to the heap-allocated `TapState` owned exclusively by this run-loop thread.
    let state = unsafe { &mut *(user_info as *mut TapState) };
    if kind == TAP_DISABLED_BY_TIMEOUT || kind == TAP_DISABLED_BY_USER_INPUT {
        if !state.tap.is_null() {
            unsafe { CGEventTapEnable(state.tap, true) };
        }
        return event;
    }
    if event.is_null() {
        return event;
    }
    let tag = unsafe { CGEventGetIntegerValueField(event, FIELD_SOURCE_USER_DATA) };
    if tag == SYNTHETIC_TAG || ACTING.load(Ordering::SeqCst) {
        return event;
    }
    // Ignore macOS cursor-warp follow-up moves immediately after `act::perform` finishes.
    let since_act_ms = epoch_ms().saturating_sub(LAST_ACT_END_MS.load(Ordering::SeqCst));
    let label = match kind {
        LEFT_DOWN | RIGHT_DOWN | LEFT_DRAGGED => "mouse",
        SCROLL_WHEEL => "scroll",
        KEY_DOWN => "key",
        MOUSE_MOVED => {
            if since_act_ms < 250 {
                return event;
            }
            let pos = unsafe { CGEventGetLocation(event) };
            let moved_far = match state.last_move_pos {
                Some(prev) => (pos.x - prev.x).hypot(pos.y - prev.y) >= 40.0,
                None => {
                    state.last_move_pos = Some(pos);
                    false
                }
            };
            if !moved_far {
                return event;
            }
            state.last_move_pos = Some(pos);
            "move"
        }
        _ => return event,
    };
    let at = state.start.elapsed().as_secs_f64();
    // Rate-limit to at most once per second unless escalating from a mere move to an explicit click/key/scroll.
    let should_emit = match state.last_emit {
        None => true,
        Some((prev_t, prev_kind)) => (at - prev_t) >= 1.0 || (prev_kind == "move" && label != "move"),
    };
    if should_emit {
        if label == "key" || label == "mouse" {
            release_all_held_keys();
        }
        state.last_emit = Some((at, label));
        (state.on_input)(at, label);
    }
    event
}

type TakeoverHandler = Box<dyn Fn(f64, &'static str) + Send + 'static>;
static TAKEOVER_HANDLER: OnceLock<Mutex<Option<(Instant, TakeoverHandler)>>> = OnceLock::new();
static TAKEOVER_STARTED: OnceLock<()> = OnceLock::new();

/// Registers (or clears when `None`) the active passive human-takeover callback on a single shared
/// background `CGEventTap` thread (avoids spawning duplicate `CFRunLoop` threads across reconnects).
pub fn set_takeover_handler(handler: Option<(Instant, TakeoverHandler)>) {
    let slot = TAKEOVER_HANDLER.get_or_init(|| Mutex::new(None));
    *slot.lock().unwrap() = handler;
    if slot.lock().unwrap().is_some() {
        TAKEOVER_STARTED.get_or_init(|| {
            spawn_takeover_monitor(Instant::now(), |_at, label| {
                if let Some(m) = TAKEOVER_HANDLER.get()
                    && let Ok(guard) = m.lock()
                    && let Some((start, cb)) = guard.as_ref()
                {
                    cb(start.elapsed().as_secs_f64(), label);
                }
            });
        });
    }
}

/// Starts a best-effort passive `CGEventTap` thread that reports physical user mouse/keyboard input for trace
/// debugging. Silently no-ops if Accessibility permission is not granted.
pub fn spawn_takeover_monitor(start: Instant, on_input: impl Fn(f64, &'static str) + Send + 'static) {
    let _ = EPOCH.get_or_init(Instant::now);
    std::thread::spawn(move || {
        let mask: u64 = (1 << LEFT_DOWN)
            | (1 << RIGHT_DOWN)
            | (1 << MOUSE_MOVED)
            | (1 << LEFT_DRAGGED)
            | (1 << KEY_DOWN)
            | (1 << SCROLL_WHEEL);
        let state = Box::into_raw(Box::new(TapState {
            tap: null_mut(),
            start,
            last_emit: None,
            last_move_pos: None,
            on_input: Box::new(on_input),
        }));
        // Safety: listen-only HID event tap attached to this dedicated thread's CFRunLoop.
        unsafe {
            let tap = CGEventTapCreate(
                HID_TAP,
                HEAD_INSERT_TAP,
                TAP_OPTION_LISTEN_ONLY,
                mask,
                takeover_callback,
                state as *mut c_void,
            );
            if tap.is_null() {
                drop(Box::from_raw(state));
                return;
            }
            (*state).tap = tap;
            let source = CFMachPortCreateRunLoopSource(null(), tap, 0);
            if source.is_null() {
                CFRelease(tap);
                drop(Box::from_raw(state));
                return;
            }
            let rl = CFRunLoopGetCurrent();
            CFRunLoopAddSource(rl, source, kCFRunLoopCommonModes);
            CGEventTapEnable(tap, true);
            CFRunLoopRun();
        }
    });
}

/// Maps one normalized `0..=1000` coordinate from the `UNIT`-padded picture (`0..pic`) through the active captured
/// region (`0..cap`) onto logical macOS screen points (`0..log`).
pub fn map_axis(p: u16, pic: usize, cap: usize, log: usize) -> f64 {
    if log == 0 {
        return 0.0;
    }
    let px = (p as f64 / 1000.0) * pic.max(1).saturating_sub(1) as f64;
    let pt = px * (log as f64 / cap.max(1) as f64);
    pt.clamp(0.0, log.saturating_sub(1) as f64)
}

/// Maps normalized `0..=1000` `(x, y)` coordinates onto logical macOS screen points `(x, y)`.
pub fn map_point(p: (u16, u16), picture: (usize, usize), capture: (usize, usize), logical: (usize, usize)) -> (f64, f64) {
    (map_axis(p.0, picture.0, capture.0, logical.0), map_axis(p.1, picture.1, capture.1, logical.1))
}

/// Executes `action` on the live macOS desktop, mapping normalized `0..1000` coordinates through the padded picture
/// and active capture dimensions to logical screen points.
pub fn perform(action: &Action, picture: (usize, usize), capture: (usize, usize), logical: (usize, usize)) -> Result<()> {
    let _guard = ActingGuard::enter();
    let coord = |p: (u16, u16)| {
        let (x, y) = map_point(p, picture, capture, logical);
        CGPoint { x, y }
    };
    match action {
        Action::Click(p) => {
            let pt = coord(*p);
            post_mouse(MOUSE_MOVED, pt, BTN_LEFT, None)?;
            sleep(Duration::from_millis(50));
            post_mouse(LEFT_DOWN, pt, BTN_LEFT, Some(1))?;
            sleep(Duration::from_millis(20));
            post_mouse(LEFT_UP, pt, BTN_LEFT, Some(1))?;
            sleep(Duration::from_millis(120));
        }
        Action::Double(p) => {
            let pt = coord(*p);
            post_mouse(MOUSE_MOVED, pt, BTN_LEFT, None)?;
            sleep(Duration::from_millis(50));
            for n in [1i64, 2] {
                post_mouse(LEFT_DOWN, pt, BTN_LEFT, Some(n))?;
                sleep(Duration::from_millis(15));
                post_mouse(LEFT_UP, pt, BTN_LEFT, Some(n))?;
                sleep(Duration::from_millis(30));
            }
            sleep(Duration::from_millis(120));
        }
        Action::Right(p) => {
            let pt = coord(*p);
            post_mouse(MOUSE_MOVED, pt, BTN_RIGHT, None)?;
            sleep(Duration::from_millis(50));
            post_mouse(RIGHT_DOWN, pt, BTN_RIGHT, Some(1))?;
            sleep(Duration::from_millis(20));
            post_mouse(RIGHT_UP, pt, BTN_RIGHT, Some(1))?;
            sleep(Duration::from_millis(120));
        }
        Action::Drag(a, b) => {
            let (pa, pb) = (coord(*a), coord(*b));
            let ev_num = DRAG_EVENT_NUM.fetch_add(1, Ordering::Relaxed);
            // Safety: moves the cursor to the drag start point on the active display.
            unsafe {
                CGWarpMouseCursorPosition(pa);
            }
            post_mouse_ext(MOUSE_MOVED, pa, BTN_LEFT, None, None, None)?;
            sleep(Duration::from_millis(60));
            post_mouse_ext(LEFT_DOWN, pa, BTN_LEFT, Some(1), Some(ev_num), None)?;
            // WindowServer needs a short hold on title bars before dragging so it latches the window move.
            sleep(Duration::from_millis(90));
            let steps = 20;
            let mut prev = pa;
            for i in 1..=steps {
                if is_emergency_aborted() {
                    let _ = post_mouse_ext(LEFT_UP, prev, BTN_LEFT, Some(1), Some(ev_num), None);
                    bail!("drag aborted by emergency stop");
                }
                let t = i as f64 / steps as f64;
                let pt = CGPoint { x: pa.x + (pb.x - pa.x) * t, y: pa.y + (pb.y - pa.y) * t };
                let dx = (pt.x - prev.x).round() as i64;
                let dy = (pt.y - prev.y).round() as i64;
                post_mouse_ext(LEFT_DRAGGED, pt, BTN_LEFT, None, Some(ev_num), Some((dx, dy)))?;
                prev = pt;
                sleep(Duration::from_millis(15));
            }
            sleep(Duration::from_millis(40));
            post_mouse_ext(LEFT_UP, pb, BTN_LEFT, Some(1), Some(ev_num), None)?;
            sleep(Duration::from_millis(150));
        }
        Action::Scroll(p, amount) => {
            let pt = coord(*p);
            post_mouse(MOUSE_MOVED, pt, BTN_LEFT, None)?;
            sleep(Duration::from_millis(50));
            // Action::Scroll positive = scroll down; macOS wheel positive = scroll up.
            post_scroll(amount.saturating_mul(-3))?;
            sleep(Duration::from_millis(80));
        }
        Action::Type(text) => {
            release_all_held_keys();
            for ch in text.chars() {
                if is_emergency_aborted() {
                    bail!("typing aborted by emergency stop");
                }
                if let Some((code, flags)) = ascii_key(ch) {
                    post_key(code, true, flags)?;
                    sleep(Duration::from_millis(8));
                    post_key(code, false, flags)?;
                    sleep(Duration::from_millis(8));
                } else {
                    let mut enc = [0u16; 2];
                    let s = ch.encode_utf16(&mut enc);
                    post_unicode(s)?;
                    sleep(Duration::from_millis(10));
                }
            }
            sleep(Duration::from_millis(150));
        }
        Action::SetKeys(keys) => {
            apply_set_keys(keys)?;
        }
        Action::Wait(_) | Action::Zoom(_) | Action::CanvasDraw(_) | Action::Canvas(_) => {}
        Action::Key(keys) | Action::HoldKey(keys, _) => {
            release_all_held_keys();
            let hold_ms = match action {
                Action::HoldKey(_, ms) => Some((*ms).clamp(50, 3000) as u64),
                _ => None,
            };
            let mut flags = 0u64;
            let mut modifiers: Vec<(u16, u64)> = vec![];
            let mut main_keys = vec![];
            for k in keys {
                match k.as_str() {
                    "cmd" | "command" | "meta" | "super" if flags & FLAG_CMD == 0 => {
                        flags |= FLAG_CMD;
                        modifiers.push((KEY_CMD, FLAG_CMD));
                    }
                    "ctrl" | "control" if flags & FLAG_CTRL == 0 => {
                        flags |= FLAG_CTRL;
                        modifiers.push((KEY_CTRL, FLAG_CTRL));
                    }
                    "alt" | "opt" | "option" if flags & FLAG_ALT == 0 => {
                        flags |= FLAG_ALT;
                        modifiers.push((KEY_ALT, FLAG_ALT));
                    }
                    "shift" if flags & FLAG_SHIFT == 0 => {
                        flags |= FLAG_SHIFT;
                        modifiers.push((KEY_SHIFT, FLAG_SHIFT));
                    }
                    "cmd" | "command" | "meta" | "super"
                    | "ctrl" | "control"
                    | "alt" | "opt" | "option"
                    | "shift" => {}
                    other => main_keys.push(keycode(other)?),
                }
            }
            if main_keys.is_empty() {
                bail!("key combo {keys:?} has only modifiers");
            }
            // Send explicit FlagsChanged down/up around combos so macOS system shortcuts (e.g. Cmd+Tab App Switcher)
            // properly commit and release instead of leaving modifier HUDs stuck open.
            let mut active = 0u64;
            for &(mod_code, bit) in &modifiers {
                active |= bit;
                post_flags(mod_code, active)?;
                sleep(Duration::from_millis(15));
            }
            // Press all main keys down together (supports simultaneous movement like `["w", "d"]` in games),
            // hold for `duration_ms` (or 35 ms for a crisp tap) in 20 ms chunks so Emergency Stop aborts immediately.
            for &code in &main_keys {
                post_key(code, true, flags)?;
            }
            let total_ms = hold_ms.unwrap_or(35);
            let mut waited = 0u64;
            while waited < total_ms {
                if is_emergency_aborted() {
                    break;
                }
                let step = (total_ms - waited).min(20);
                sleep(Duration::from_millis(step));
                waited += step;
            }
            for &code in main_keys.iter().rev() {
                let _ = post_key(code, false, flags);
            }
            sleep(Duration::from_millis(15));
            for &(mod_code, bit) in modifiers.iter().rev() {
                active &= !bit;
                let _ = post_flags(mod_code, active);
                sleep(Duration::from_millis(15));
            }
            if is_emergency_aborted() {
                bail!("key hold aborted by emergency stop");
            }
            // Spotlight (Cmd+Space) and App Switcher (Cmd+Tab) need extra settle time before next capture.
            let settle_ms = if hold_ms.is_some() {
                50
            } else if flags == FLAG_CMD && (main_keys == [0x31] || main_keys == [0x30]) {
                250
            } else {
                120
            };
            sleep(Duration::from_millis(settle_ms));
        }
    }
    Ok(())
}

/// Maps printable US ANSI ASCII characters (plus `\n` and `\t`) to `(virtual_keycode, modifier_flags)`.
/// Using real virtual keycodes avoids macOS Spotlight and AppKit search fields dropping bulk Unicode events.
fn ascii_key(ch: char) -> Option<(u16, u64)> {
    let (code, shift) = match ch {
        'a' => (0x00, false), 'A' => (0x00, true),
        's' => (0x01, false), 'S' => (0x01, true),
        'd' => (0x02, false), 'D' => (0x02, true),
        'f' => (0x03, false), 'F' => (0x03, true),
        'h' => (0x04, false), 'H' => (0x04, true),
        'g' => (0x05, false), 'G' => (0x05, true),
        'z' => (0x06, false), 'Z' => (0x06, true),
        'x' => (0x07, false), 'X' => (0x07, true),
        'c' => (0x08, false), 'C' => (0x08, true),
        'v' => (0x09, false), 'V' => (0x09, true),
        'b' => (0x0B, false), 'B' => (0x0B, true),
        'q' => (0x0C, false), 'Q' => (0x0C, true),
        'w' => (0x0D, false), 'W' => (0x0D, true),
        'e' => (0x0E, false), 'E' => (0x0E, true),
        'r' => (0x0F, false), 'R' => (0x0F, true),
        'y' => (0x10, false), 'Y' => (0x10, true),
        't' => (0x11, false), 'T' => (0x11, true),
        '1' => (0x12, false), '!' => (0x12, true),
        '2' => (0x13, false), '@' => (0x13, true),
        '3' => (0x14, false), '#' => (0x14, true),
        '4' => (0x15, false), '$' => (0x15, true),
        '6' => (0x16, false), '^' => (0x16, true),
        '5' => (0x17, false), '%' => (0x17, true),
        '=' => (0x18, false), '+' => (0x18, true),
        '9' => (0x19, false), '(' => (0x19, true),
        '7' => (0x1A, false), '&' => (0x1A, true),
        '-' => (0x1B, false), '_' => (0x1B, true),
        '8' => (0x1C, false), '*' => (0x1C, true),
        '0' => (0x1D, false), ')' => (0x1D, true),
        ']' => (0x1E, false), '}' => (0x1E, true),
        'o' => (0x1F, false), 'O' => (0x1F, true),
        'u' => (0x20, false), 'U' => (0x20, true),
        '[' => (0x21, false), '{' => (0x21, true),
        'i' => (0x22, false), 'I' => (0x22, true),
        'p' => (0x23, false), 'P' => (0x23, true),
        '\n' | '\r' => (0x24, false),
        'l' => (0x25, false), 'L' => (0x25, true),
        'j' => (0x26, false), 'J' => (0x26, true),
        '\'' => (0x27, false), '"' => (0x27, true),
        'k' => (0x28, false), 'K' => (0x28, true),
        ';' => (0x29, false), ':' => (0x29, true),
        '\\' => (0x2A, false), '|' => (0x2A, true),
        ',' => (0x2B, false), '<' => (0x2B, true),
        '/' => (0x2C, false), '?' => (0x2C, true),
        'n' => (0x2D, false), 'N' => (0x2D, true),
        'm' => (0x2E, false), 'M' => (0x2E, true),
        '.' => (0x2F, false), '>' => (0x2F, true),
        '\t' => (0x30, false),
        ' ' => (0x31, false),
        '`' => (0x32, false), '~' => (0x32, true),
        _ => return None,
    };
    Some((code, if shift { FLAG_SHIFT } else { 0 }))
}

/// US ANSI macOS virtual keycodes (`<HIToolbox/Events.h>`).
fn keycode(name: &str) -> Result<u16> {
    Ok(match name {
        "a" => 0x00, "s" => 0x01, "d" => 0x02, "f" => 0x03, "h" => 0x04, "g" => 0x05, "z" => 0x06,
        "x" => 0x07, "c" => 0x08, "v" => 0x09, "b" => 0x0B, "q" => 0x0C, "w" => 0x0D, "e" => 0x0E,
        "r" => 0x0F, "y" => 0x10, "t" => 0x11, "1" => 0x12, "2" => 0x13, "3" => 0x14, "4" => 0x15,
        "6" => 0x16, "5" => 0x17, "=" | "equal" => 0x18, "9" => 0x19, "7" => 0x1A, "-" | "minus" => 0x1B,
        "8" => 0x1C, "0" => 0x1D, "]" => 0x1E, "o" => 0x1F, "u" => 0x20, "[" => 0x21, "i" => 0x22,
        "p" => 0x23, "return" | "enter" => 0x24, "l" => 0x25, "j" => 0x26, "'" => 0x27, "k" => 0x28,
        ";" => 0x29, "\\" => 0x2A, "," | "comma" => 0x2B, "/" | "slash" => 0x2C, "n" => 0x2D,
        "m" => 0x2E, "." | "period" => 0x2F, "tab" => 0x30, "space" | " " => 0x31, "`" => 0x32,
        "backspace" | "delete" => 0x33, "escape" | "esc" => 0x35,
        "f1" => 0x7A, "f2" => 0x78, "f3" => 0x63, "f4" => 0x76, "f5" => 0x60, "f6" => 0x61,
        "f7" => 0x62, "f8" => 0x64, "f9" => 0x65, "f10" => 0x6D, "f11" => 0x67, "f12" => 0x6F,
        "forwarddelete" | "del" => 0x75, "home" => 0x73, "end" => 0x77,
        "pageup" | "pgup" => 0x74, "pagedown" | "pgdn" => 0x79,
        "left" | "arrowleft" => 0x7B, "right" | "arrowright" => 0x7C,
        "down" | "arrowdown" => 0x7D, "up" | "arrowup" => 0x7E,
        other => bail!("unknown key name {other:?}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_point_handles_native_and_downscaled_padded_displays() {
        // Native 1920x1080 padded to 1920x1088.
        let (x, y) = map_point((500, 500), (1920, 1088), (1920, 1080), (1920, 1080));
        assert!((x - 959.5).abs() < 0.5 && (y - 543.5).abs() < 0.5, "{x}, {y}");

        // Downscaled 1280x720 padded to 1280x736 on 1920x1080 logical display.
        let (x, y) = map_point((500, 500), (1280, 736), (1280, 720), (1920, 1080));
        assert!((x - 959.25).abs() < 1.0, "center x off: {x}");
        // Bottom Dock item at logical y = 1050 -> capture y = 700 -> norm = 700 / 735 * 1000 = 952.
        let (_, dock_y) = map_point((500, 952), (1280, 736), (1280, 720), (1920, 1080));
        assert!((dock_y - 1050.0).abs() < 1.5, "dock y off: {dock_y}");
        assert!((y - 551.25).abs() < 1.0, "mid y off: {y}");

        // Boundaries & padding clamp.
        assert_eq!(map_point((0, 0), (1280, 736), (1280, 720), (1920, 1080)), (0.0, 0.0));
        assert_eq!(map_point((1000, 1000), (1280, 736), (1280, 720), (1920, 1080)), (1918.5, 1079.0));
        assert_eq!(map_point((1000, 995), (1280, 736), (1280, 720), (1920, 1080)).1, 1079.0);
    }

    #[test]
    fn ascii_key_maps_printable_ascii_and_falls_back_for_unicode() {
        assert_eq!(ascii_key('a'), Some((0x00, 0)));
        assert_eq!(ascii_key('A'), Some((0x00, FLAG_SHIFT)));
        assert_eq!(ascii_key(' '), Some((0x31, 0)));
        assert_eq!(ascii_key('\n'), Some((0x24, 0)));
        assert_eq!(ascii_key('\t'), Some((0x30, 0)));
        assert_eq!(ascii_key('!'), Some((0x12, FLAG_SHIFT)));
        assert_eq!(ascii_key('?'), Some((0x2C, FLAG_SHIFT)));
        // Every printable ASCII character (0x20..=0x7E) must map to a real virtual keycode.
        for b in 0x20u8..=0x7Eu8 {
            assert!(ascii_key(b as char).is_some(), "missing ascii_key for {:?}", b as char);
        }
        // Non-ASCII falls back to single-character Unicode posting.
        assert_eq!(ascii_key('é'), None);
        assert_eq!(ascii_key('🚀'), None);
    }

    #[test]
    fn diff_keycodes_releases_removed_and_presses_added_without_retapping_held() {
        let (rel, press) = diff_keycodes(&[], &[0x02]);
        assert_eq!((rel, press), (vec![], vec![0x02]));
        let (rel, press) = diff_keycodes(&[0x02], &[0x0D, 0x02]);
        assert_eq!((rel, press), (vec![], vec![0x0D]));
        let (rel, press) = diff_keycodes(&[0x0D, 0x02], &[0x02]);
        assert_eq!((rel, press), (vec![0x0D], vec![]));
        let (rel, press) = diff_keycodes(&[0x02], &[]);
        assert_eq!((rel, press), (vec![0x02], vec![]));
    }
}
