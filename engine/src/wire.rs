//! What travels between the client and the engine: a length, a line of JSON, a length, and pixels if there are any.
//!
//! The screen is never sent twice. The client sends what differs from the picture the engine already has, as
//! `patches::Diff` finds it with nothing left out, and the engine applies that to its copy. So the engine always holds
//! the screen exactly as it was captured, and what the model is then shown is worked out from that copy: see `stream`.
//!
//! An area that only moved is sent as a move here, and the engine carries it out on its copy to the pixel. That saves
//! sending pixels the engine already has. The model never hears of it: it is given squares only.
//!
//! Phase 1 connects over this Mac's own loopback address only. Phase 2 needs an encrypted connection in between.

use crate::patches::{Diff, Move, UNIT, Update, apply, cut};
use crate::recorder::{decode_png, encode_png};
use crate::stream::{Event, Frame};
use crate::vision::Image;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::io::{Read, Write};
use std::sync::Arc;

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToEngine {
    /// The client's clock, sent once on connecting. Every other time the client sends is on that clock, and the engine
    /// brings it onto its own.
    Clock { at: f64 },
    Typed(String),
    /// A whole phrase as text, as if it had been said. For trying things without a microphone.
    Heard(String),
    /// Sound from the microphone, as it is captured: one channel of 16-bit samples, `hear::RATE` of them a second. The
    /// samples follow. The engine turns them into words itself, and gives the model each word as it is made out.
    Sound,
    /// What changed on a screen of this size since the frame before: an area that only moved, if there is one, and
    /// then the squares that are new, counted row by row. Their pixels follow, packed in that order, as PNG, which
    /// keeps every pixel as captured.
    Frame {
        at: f64,
        width: usize,
        height: usize,
        #[serde(default)]
        moved: Option<Move>,
        squares: Vec<usize>,
        /// When true, the engine ingests this frame passively into context without triggering an assistant opening.
        #[serde(default)]
        passive: bool,
        /// Optional frontmost OS app / window title (e.g. `"Safari — Coolmath Games"`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_app: Option<String>,
    },
    Performed {
        id: u32,
        at: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_app: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output: Option<String>,
    },
    Refused { id: u32, why: String },
    Held { id: u32 },
    /// Physical user mouse/keyboard input observed on the client (debug trace only; ignored by the model loop).
    UserInput { at: f64, kind: String },
    /// Tells the engine the client is running local voice TTS (so engine enables voice-style prompt + VAD StopSound).
    VoiceMode { enabled: bool },
    /// Tells the engine the client has a live on-screen canvas overlay attached.
    CanvasMode { enabled: bool },
    /// Tells the engine the client can capture native-resolution Retina zoom crops on demand for `Out::Zoom`.
    NativeZoom { enabled: bool },
    /// Native-resolution zoomed crop PNG returned in response to `Out::Zoom { id, box_1000 }`.
    ZoomImage { id: u32, width: usize, height: usize, box_1000: [u16; 4] },
    /// Structured user interaction emitted from an interactive canvas widget (`window.canvas.emit(...)`).
    CanvasEvent { at: f64, id: String, event: String, data: String },
}

const MOST: u32 = 64 << 20;
/// The largest screen taken, in pixels each way.
const WIDEST: usize = 16384;

/// Encodes `(message, picture)` into the exact length-prefixed binary format used by [`send`],
/// suitable for sending as a single WebSocket binary frame over `/v1/stream`.
pub fn encode_frame(message: &impl Serialize, picture: &[u8]) -> Result<Vec<u8>> {
    let text = serde_json::to_vec(message)?;
    ensure!(text.len() <= MOST as usize && picture.len() <= MOST as usize, "message payload exceeds {MOST} bytes");
    let mut all = Vec::with_capacity(text.len() + picture.len() + 8);
    all.extend((text.len() as u32).to_le_bytes());
    all.extend(text);
    all.extend((picture.len() as u32).to_le_bytes());
    all.extend(picture);
    Ok(all)
}

/// Decodes one binary frame produced by [`encode_frame`] (or [`send`]) into `(T, payload)`.
pub fn decode_frame<T: DeserializeOwned>(bytes: &[u8]) -> Result<(T, Vec<u8>)> {
    let mut slice = bytes;
    let res = receive::<T>(&mut slice)?;
    ensure!(slice.is_empty(), "trailing {} bytes in binary wire frame", slice.len());
    Ok(res)
}

pub fn send(w: &mut impl Write, message: &impl Serialize, picture: &[u8]) -> Result<()> {
    let all = encode_frame(message, picture)?;
    w.write_all(&all)?;
    Ok(w.flush()?)
}

pub fn receive<T: DeserializeOwned>(r: &mut impl Read) -> Result<(T, Vec<u8>)> {
    let mut part = || -> Result<Vec<u8>> {
        let mut n = [0; 4];
        r.read_exact(&mut n)?;
        let n = u32::from_le_bytes(n);
        ensure!(n <= MOST, "message of {n} bytes is too large");
        let mut b = vec![0; n as usize];
        r.read_exact(&mut b)?;
        Ok(b)
    };
    let (text, picture) = (part()?, part()?);
    Ok((serde_json::from_slice(&text)?, picture))
}

/// The client's end: remembers the screen as the engine has it, and sends only what differs.
pub struct Sender {
    has: Diff,
}

impl Default for Sender {
    fn default() -> Self {
        Self { has: Diff::new(UNIT, 0.0, usize::MAX) }
    }
}

impl Sender {
    /// Sends what this picture shows that the engine does not have. Returns what that was and its size in bytes, or
    /// nothing if the engine has this picture already. The first picture, or one of a new size, goes whole.
    pub fn frame(&mut self, w: &mut impl Write, at: f64, image: &Image) -> Result<Option<(Update, usize)>> {
        self.send_frame(w, at, image, false, None)
    }

    /// Like [`Sender::frame`], attaching the current OS frontmost app/window label for model context.
    pub fn frame_with_app(&mut self, w: &mut impl Write, at: f64, image: &Image, active_app: Option<String>) -> Result<Option<(Update, usize)>> {
        self.send_frame(w, at, image, false, active_app)
    }

    /// Sends a passive video/gameplay frame that the engine ingests into context without triggering an opening.
    pub fn passive_frame(&mut self, w: &mut impl Write, at: f64, image: &Image) -> Result<Option<(Update, usize)>> {
        self.send_frame(w, at, image, true, None)
    }

    /// Computes the screen diff and encodes changed squares as PNG without holding any socket lock.
    /// Pair with [`send`] so microphone audio on a shared `Mutex<TcpStream>` never stalls behind
    /// motion search or PNG compression.
    ///
    /// **Ordering invariant:** `prepare_frame` immediately advances `Sender`'s internal screen copy,
    /// so callers must write each returned `(ToEngine, Vec<u8>)` to the wire in the exact order
    /// `prepare_frame` was called (single producer) without dropping or reordering frames.
    pub fn prepare_frame(
        &mut self,
        at: f64,
        image: &Image,
        passive: bool,
        active_app: Option<String>,
    ) -> Result<Option<(ToEngine, Vec<u8>, Update)>> {
        let update = self.has.frame(image);
        if update.is_empty() {
            return Ok(None);
        }
        let pixels = if update.squares.is_empty() { vec![] } else { encode_png(&cut(image, &update.squares, UNIT))? };
        let message = ToEngine::Frame {
            at,
            width: image.width,
            height: image.height,
            moved: update.moved.clone(),
            squares: update.squares.clone(),
            passive,
            active_app,
        };
        Ok(Some((message, pixels, update)))
    }

    fn send_frame(&mut self, w: &mut impl Write, at: f64, image: &Image, passive: bool, active_app: Option<String>) -> Result<Option<(Update, usize)>> {
        let Some((message, pixels, update)) = self.prepare_frame(at, image, passive, active_app)? else {
            return Ok(None);
        };
        send(w, &message, &pixels)?;
        Ok(Some((update, pixels.len())))
    }
}

/// What came from the client: something for the scheduler, a passive video frame, sound for the ears, or a debug takeover marker.
pub enum Arrived {
    Event(Event),
    PassiveFrame(Frame),
    Sound(Vec<f32>),
    /// What the client's clock showed when it sent this.
    Clock(f64),
    /// Physical user mouse/keyboard input detected on the client (for trace debugging).
    UserInput { at: f64, kind: String },
    /// Frame + optional OS frontmost app/window context.
    FrameWithApp { frame: Frame, active_app: Option<String> },
    /// Action performed + optional post-action OS frontmost app/window context and optional tool output text.
    PerformedWithApp { id: u32, at: f64, active_app: Option<String>, output: Option<String> },
    /// Client requested voice-mode prompt / VAD StopSound signaling (for local Mac TTS).
    VoiceMode(bool),
    /// Client announced a live on-screen canvas overlay.
    CanvasMode(bool),
    /// Client advertised native-resolution zoom crop support.
    NativeZoom(bool),
    /// Structured user interaction event emitted by an interactive canvas widget.
    CanvasEvent { at: f64, id: String, event: String, data: String },
}

/// The engine's end: the screen as it is now, kept up to date from what the client sends.
#[derive(Default)]
pub struct Receiver {
    screen: Option<Image>,
}

impl Receiver {
    pub fn arrived(&mut self, r: &mut impl Read) -> Result<Arrived> {
        let (message, picture) = receive::<ToEngine>(r)?;
        self.decode(message, picture)
    }

    /// Applies an already-framed `(ToEngine, payload)` packet (including PNG decoding for frames and
    /// zoom crops). Callers can read raw packets on the TCP thread, route `ToEngine::Sound` directly
    /// to STT without waiting, and decode PNG-bearing packets on a worker thread in FIFO order.
    pub fn decode(&mut self, message: ToEngine, picture: Vec<u8>) -> Result<Arrived> {
        Ok(Arrived::Event(match message {
            ToEngine::Sound => return Ok(Arrived::Sound(crate::hear::from_bytes(&picture))),
            ToEngine::Clock { at } => return Ok(Arrived::Clock(at)),
            ToEngine::Typed(w) => Event::Typed(w),
            ToEngine::Heard(w) => Event::Heard(w),
            ToEngine::Frame { at, width, height, moved, squares, passive, active_app } => {
                ensure!(width > 0 && height > 0 && width <= WIDEST && height <= WIDEST && width.is_multiple_of(UNIT) && height.is_multiple_of(UNIT), "a screen of {width} x {height} is not taken");
                let all = (width / UNIT) * (height / UNIT);
                if self.screen.as_ref().is_none_or(|s| (s.width, s.height) != (width, height)) {
                    ensure!(squares.len() == all && moved.is_none(), "the first picture of a screen has to be whole");
                    self.screen = Some(Image::new(width, height, vec![0; width * height * 3])?);
                }
                let screen = self.screen.as_mut().expect("just set");
                let pixels = if squares.is_empty() { Image::new(width, 0, vec![])? } else { decode_png(&picture)? };
                apply(screen, &Update { moved, squares }, &pixels, UNIT)?;
                let frame = Frame { at, image: Arc::new(screen.clone()) };
                if passive {
                    return Ok(Arrived::PassiveFrame(frame));
                }
                if active_app.is_some() {
                    return Ok(Arrived::FrameWithApp { frame, active_app });
                }
                Event::Frame(frame)
            }
            ToEngine::Performed { id, at, active_app, output } => {
                if active_app.is_some() || output.is_some() {
                    return Ok(Arrived::PerformedWithApp { id, at, active_app, output });
                }
                Event::Performed { id, at }
            }
            ToEngine::Refused { id, why } => Event::Refused { id, why },
            ToEngine::Held { id } => Event::Held { id },
            ToEngine::UserInput { at, kind } => return Ok(Arrived::UserInput { at, kind }),
            ToEngine::VoiceMode { enabled } => return Ok(Arrived::VoiceMode(enabled)),
            ToEngine::CanvasMode { enabled } => return Ok(Arrived::CanvasMode(enabled)),
            ToEngine::NativeZoom { enabled } => return Ok(Arrived::NativeZoom(enabled)),
            ToEngine::ZoomImage { id, width, height, box_1000 } => {
                ensure!(
                    width > 0 && height > 0 && width <= WIDEST && height <= WIDEST && width.is_multiple_of(UNIT) && height.is_multiple_of(UNIT),
                    "zoom image of {width} x {height} is not taken"
                );
                ensure!(
                    box_1000[0] < box_1000[2] && box_1000[1] < box_1000[3] && box_1000[2] <= 1000 && box_1000[3] <= 1000,
                    "invalid zoom rect {:?}",
                    box_1000
                );
                let img = decode_png(&picture)?;
                ensure!(img.width == width && img.height == height, "zoom PNG {}x{} does not match {width}x{height}", img.width, img.height);
                Event::ZoomImage { id, rect: crate::patches::Rect { box_1000, zoomed: true }, image: Arc::new(img) }
            }
            ToEngine::CanvasEvent { at, id, event, data } => return Ok(Arrived::CanvasEvent { at, id, event, data }),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Receiver {
        fn event(&mut self, r: &mut impl Read) -> Result<Event> {
            match self.arrived(r)? {
                Arrived::Event(e) => Ok(e),
                _ => anyhow::bail!("not an event"),
            }
        }
    }

    #[test]
    fn sound_arrives_as_it_was_sent() {
        let sound: Vec<f32> = (0..crate::hear::CHUNK).map(|i| (i as f32 / 30.0).sin() * 0.5).collect();
        let mut b = vec![];
        send(&mut b, &ToEngine::Sound, &crate::hear::to_bytes(&sound)).unwrap();
        let Arrived::Sound(got) = Receiver::default().arrived(&mut &b[..]).unwrap() else { panic!("not sound") };
        assert_eq!(got.len(), sound.len());
        assert!(got.iter().zip(&sound).all(|(a, b)| (a - b).abs() < 1.0 / 16000.0));
    }

    /// A screen of 256 x 256 with detail everywhere, and a window of text-like marks whose corner is at `left`, `top`.
    fn screen(left: usize, top: usize, shade: u8) -> Image {
        let mut rgb: Vec<u8> = (0..256 * 256).flat_map(|i| [60 + ((i % 256 * 7 + i / 256 * 13) % 97) as u8, shade, 90]).collect();
        for y in top..top + 128 {
            for x in left..left + 128 {
                let ink = (y - top) % 11 > 3 && (((x - left) / 2 * 2654435761) ^ ((y - top) / 2 * 40503)) % 5 < 2;
                rgb[(y * 256 + x) * 3..][..3].fill(if ink { 20 } else { 250 });
            }
        }
        Image::new(256, 256, rgb).unwrap()
    }

    fn frame(r: &mut Receiver, from: &mut &[u8]) -> Frame {
        match r.event(from).unwrap() {
            Event::Frame(f) => f,
            _ => panic!("expected a frame"),
        }
    }

    #[test]
    fn the_engine_has_the_screen_exactly_and_is_sent_only_what_changed() {
        let (mut s, mut r, mut b) = (Sender::default(), Receiver::default(), vec![]);
        let first = screen(40, 50, 60);
        let (update, whole) = s.frame(&mut b, 1.25, &first).unwrap().unwrap();
        assert_eq!(update.squares, (0..64).collect::<Vec<_>>(), "the first picture goes whole");
        send(&mut b, &ToEngine::Typed("hi\n\"there\"".into()), &[]).unwrap();
        assert!(s.frame(&mut b, 1.3, &first).unwrap().is_none(), "the same picture again is not sent");
        // One value of one pixel changes, then the window moves, then it moves again and the background changes too.
        let mut dot = first.clone();
        dot.rgb[(200 * 256 + 220) * 3] ^= 1;
        let (update, small) = s.frame(&mut b, 1.4, &dot).unwrap().unwrap();
        assert!(update == Update { moved: None, squares: vec![6 * 8 + 6] } && small * 10 < whole, "{update:?}, {small} bytes against {whole}");
        let mut there = screen(64, 62, 60);
        there.rgb[(200 * 256 + 220) * 3] ^= 1;
        let moved = s.frame(&mut b, 1.5, &there).unwrap().unwrap().0;
        assert_eq!(moved.moved.as_ref().map(|m| (m.dx, m.dy)), Some((-24, -12)));
        s.frame(&mut b, 1.6, &screen(70, 40, 61)).unwrap().unwrap();

        let mut from = &b[..];
        let f = frame(&mut r, &mut from);
        assert!(f.at == 1.25 && *f.image == first);
        assert!(matches!(r.event(&mut from).unwrap(), Event::Typed(s) if s == "hi\n\"there\""));
        assert!(*frame(&mut r, &mut from).image == dot);
        assert!(*frame(&mut r, &mut from).image == there);
        assert!(*frame(&mut r, &mut from).image == screen(70, 40, 61));
        assert!(r.event(&mut from).is_err() && receive::<ToEngine>(&mut &[255u8; 8][..]).is_err());
    }

    /// A screen of another size starts over, and what does not fit the screen is refused.
    #[test]
    fn frames_that_do_not_fit_are_refused() {
        let (mut s, mut r, mut b) = (Sender::default(), Receiver::default(), vec![]);
        let small = Image::new(64, 64, (0..64 * 64 * 3).map(|i| (i * 31 % 251) as u8).collect()).unwrap();
        s.frame(&mut b, 0.0, &screen(40, 50, 60)).unwrap();
        s.frame(&mut b, 0.1, &small).unwrap();
        let mut from = &b[..];
        frame(&mut r, &mut from);
        assert!(*frame(&mut r, &mut from).image == small);

        let bad = |message: ToEngine, pixels: &Image| {
            let mut b = vec![];
            send(&mut b, &message, &encode_png(pixels).unwrap()).unwrap();
            let mut r = Receiver::default();
            let mut start = vec![];
            Sender::default().frame(&mut start, 0.0, &small).unwrap();
            r.event(&mut &start[..]).unwrap();
            assert!(r.event(&mut &b[..]).is_err(), "{message:?}");
        };
        let one = cut(&small, &[0], UNIT);
        // A receiver that has no picture yet cannot make one from a part.
        let mut part = vec![];
        send(&mut part, &ToEngine::Frame { at: 0.0, width: 64, height: 64, moved: None, squares: vec![0], passive: false, active_app: None }, &encode_png(&one).unwrap()).unwrap();
        assert!(Receiver::default().event(&mut &part[..]).is_err());
        bad(ToEngine::Frame { at: 1.0, width: 64, height: 64, moved: None, squares: vec![4], passive: false, active_app: None }, &one);
        bad(ToEngine::Frame { at: 1.0, width: 64, height: 64, moved: None, squares: vec![0, 1, 2], passive: false, active_app: None }, &one);
        bad(ToEngine::Frame { at: 1.0, width: 64, height: 64, moved: Some(Move { x: 0..64, y: 0..64, dx: 0, dy: 1 }), squares: vec![0], passive: false, active_app: None }, &one);
        bad(ToEngine::Frame { at: 1.0, width: 96, height: 64, moved: None, squares: vec![0], passive: false, active_app: None }, &one);
        bad(ToEngine::Frame { at: 1.0, width: 70, height: 64, moved: None, squares: vec![0], passive: false, active_app: None }, &one);
        bad(ToEngine::Frame { at: 1.0, width: 1 << 40, height: 64, moved: None, squares: vec![], passive: false, active_app: None }, &one);
    }

    #[test]
    fn active_app_and_voice_mode_roundtrip() {
        let (mut s, mut r, mut b) = (Sender::default(), Receiver::default(), vec![]);
        let f0 = screen(40, 50, 60);
        s.frame_with_app(&mut b, 0.5, &f0, Some("Safari — Coolmath Games".into())).unwrap().unwrap();
        send(&mut b, &ToEngine::Performed { id: 3, at: 1.2, active_app: Some("Antigravity".into()), output: Some("mounted #math".into()) }, &[]).unwrap();
        send(&mut b, &ToEngine::VoiceMode { enabled: true }, &[]).unwrap();
        send(&mut b, &ToEngine::CanvasMode { enabled: true }, &[]).unwrap();
        send(&mut b, &ToEngine::CanvasEvent { at: 2.5, id: "math".into(), event: "submit".into(), data: "{\"x\":3}".into() }, &[]).unwrap();
        let mut from = &b[..];
        let Arrived::FrameWithApp { frame, active_app } = r.arrived(&mut from).unwrap() else { panic!("expected FrameWithApp") };
        assert_eq!(frame.at, 0.5);
        assert_eq!(active_app.as_deref(), Some("Safari — Coolmath Games"));
        let Arrived::PerformedWithApp { id, at, active_app, output } = r.arrived(&mut from).unwrap() else { panic!("expected PerformedWithApp") };
        assert_eq!((id, at, active_app.as_deref(), output.as_deref()), (3, 1.2, Some("Antigravity"), Some("mounted #math")));
        let Arrived::VoiceMode(true) = r.arrived(&mut from).unwrap() else { panic!("expected VoiceMode(true)") };
        let Arrived::CanvasMode(true) = r.arrived(&mut from).unwrap() else { panic!("expected CanvasMode(true)") };
        let Arrived::CanvasEvent { at, id, event, data } = r.arrived(&mut from).unwrap() else { panic!("expected CanvasEvent") };
        assert_eq!((at, id.as_str(), event.as_str(), data.as_str()), (2.5, "math", "submit", "{\"x\":3}"));
    }

    #[test]
    fn passive_frame_roundtrips_distinctly_from_active_frame() {
        let (mut s, mut r, mut b) = (Sender::default(), Receiver::default(), vec![]);
        let f0 = screen(40, 50, 60);
        let f1 = screen(70, 50, 60);
        s.passive_frame(&mut b, 0.5, &f0).unwrap().unwrap();
        s.frame(&mut b, 1.0, &f1).unwrap().unwrap();
        let mut from = &b[..];
        let Arrived::PassiveFrame(got0) = r.arrived(&mut from).unwrap() else { panic!("expected PassiveFrame") };
        assert!(got0.at == 0.5 && *got0.image == f0);
        let Arrived::Event(Event::Frame(got1)) = r.arrived(&mut from).unwrap() else { panic!("expected active Frame") };
        assert!(got1.at == 1.0 && *got1.image == f1);
    }

    #[test]
    fn user_input_marker_roundtrips_for_trace_debugging() {
        let mut b = vec![];
        send(&mut b, &ToEngine::UserInput { at: 42.5, kind: "mouse".into() }, &[]).unwrap();
        let Arrived::UserInput { at, kind } = Receiver::default().arrived(&mut &b[..]).unwrap() else { panic!("expected UserInput") };
        assert_eq!(at, 42.5);
        assert_eq!(kind, "mouse");
    }

    #[test]
    fn native_zoom_and_zoom_image_roundtrip() {
        let mut b = vec![];
        let crop = Image::new(64, 64, vec![180; 64 * 64 * 3]).unwrap();
        let png = encode_png(&crop).unwrap();
        send(&mut b, &ToEngine::NativeZoom { enabled: true }, &[]).unwrap();
        send(&mut b, &ToEngine::ZoomImage { id: 7, width: 64, height: 64, box_1000: [100, 200, 400, 500] }, &png).unwrap();
        let mut from = &b[..];
        let mut r = Receiver::default();
        let Arrived::NativeZoom(true) = r.arrived(&mut from).unwrap() else { panic!("expected NativeZoom(true)") };
        let Arrived::Event(Event::ZoomImage { id, rect, image }) = r.arrived(&mut from).unwrap() else {
            panic!("expected Event::ZoomImage");
        };
        assert_eq!(id, 7);
        assert_eq!(rect.box_1000, [100, 200, 400, 500]);
        assert!(rect.zoomed);
        assert!(*image == crop);
    }

    #[test]
    fn prepare_frame_and_decoupled_decode_preserve_exact_screen() {
        let (mut s, mut r, mut b) = (Sender::default(), Receiver::default(), vec![]);
        let f0 = screen(40, 50, 60);
        let f1 = screen(64, 62, 60);
        let (m0, p0, u0) = s.prepare_frame(0.5, &f0, false, Some("Safari".into())).unwrap().unwrap();
        assert_eq!(u0.squares.len(), 64);
        send(&mut b, &m0, &p0).unwrap();
        assert!(s.prepare_frame(0.6, &f0, false, Some("Safari".into())).unwrap().is_none());
        let (m1, p1, _) = s.prepare_frame(1.0, &f1, true, None).unwrap().unwrap();
        send(&mut b, &m1, &p1).unwrap();

        let mut from = &b[..];
        let (raw0, pix0) = receive::<ToEngine>(&mut from).unwrap();
        let Arrived::FrameWithApp { frame: got0, active_app } = r.decode(raw0, pix0).unwrap() else {
            panic!("expected FrameWithApp");
        };
        assert!(got0.at == 0.5 && *got0.image == f0 && active_app.as_deref() == Some("Safari"));
        let (raw1, pix1) = receive::<ToEngine>(&mut from).unwrap();
        let Arrived::PassiveFrame(got1) = r.decode(raw1, pix1).unwrap() else {
            panic!("expected PassiveFrame");
        };
        assert!(got1.at == 1.0 && *got1.image == f1);
    }
}
