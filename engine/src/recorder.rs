//! Writes down everything that happened, so a run can be replayed exactly and a bug can be repeated.
//!
//! Off unless asked for: frames show the user's screen, and everything said near the computer is in it, whether or not
//! it was meant for the model. Spoken words stay in the model's conversation, so a run cannot be replayed without them.

use crate::stream::{Event, Frame, Mind, Out, Part, Settings, Stream};
use crate::tokenizer::Tokenizer;
use crate::vision::Image;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub struct Recorder {
    to: To,
    frames: usize,
}

enum To {
    Folder { path: PathBuf, log: BufWriter<File> },
    Memory { lines: Arc<Mutex<Vec<String>>> },
}

impl Recorder {
    pub fn folder(path: &Path) -> Result<Self> {
        std::fs::create_dir_all(path.join("frames"))?;
        let log = BufWriter::new(File::create_new(path.join("log.jsonl")).context("a recording already exists here")?);
        Ok(Self { to: To::Folder { path: path.into(), log }, frames: 0 })
    }

    /// Keeps the log in memory and no pictures, for comparing runs.
    pub fn memory() -> (Self, Arc<Mutex<Vec<String>>>) {
        let lines = Arc::new(Mutex::new(vec![]));
        (Self { to: To::Memory { lines: lines.clone() }, frames: 0 }, lines)
    }

    pub fn line(&mut self, v: Value) -> Result<()> {
        self.put(v.to_string())
    }

    fn put(&mut self, s: String) -> Result<()> {
        match &mut self.to {
            To::Folder { log, .. } => writeln!(log, "{s}")?,
            To::Memory { lines } => lines.lock().unwrap().push(s),
        }
        Ok(())
    }

    pub(crate) fn event(&mut self, e: &Event, now: f64) -> Result<()> {
        let v = match e {
            Event::Typed(words) => json!({ "typed": words }),
            Event::Heard(words) => json!({ "heard": words }),
            Event::Word(word) => json!({ "word": word }),
            Event::Pause => json!({ "pause": true }),
            Event::Performed { id, at } => json!({ "performed": id, "at": at }),
            Event::PerformedOutput { id, at, output } => json!({ "performed": id, "at": at, "output": output }),
            Event::Refused { id, why } => json!({ "refused": id, "why": why }),
            Event::Held { id } => json!({ "held": id }),
            Event::ZoomImage { id, rect, image } => {
                self.frames += 1;
                if let To::Folder { path, .. } = &self.to {
                    save_png(&path.join(format!("frames/{:06}.png", self.frames)), image)?;
                }
                json!({ "zoom_image": id, "frame": self.frames, "box_1000": rect.box_1000 })
            }
            Event::CanvasEvent { id, event, data } => json!({ "canvas_event": { "id": id, "event": event, "data": data } }),
            Event::Frame(f) => {
                self.frames += 1;
                if let To::Folder { path, .. } = &self.to {
                    save_png(&path.join(format!("frames/{:06}.png", self.frames)), &f.image)?;
                }
                json!({ "frame": self.frames, "at": f.at })
            }
        };
        self.put(json!({ "arrived": v, "now": now }).to_string())
    }

    pub(crate) fn out(&mut self, o: &Out) -> Result<()> {
        self.line(json!({ "out": o }))
    }

    pub fn flush(&mut self) -> Result<()> {
        if let To::Folder { log, .. } = &mut self.to {
            log.flush()?;
        }
        Ok(())
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

pub fn save_png(path: &Path, img: &Image) -> Result<()> {
    std::fs::write(path, encode_png(img)?)?;
    Ok(())
}

/// Lossless, so the model sees exactly the pixels that were captured.
pub fn encode_png(img: &Image) -> Result<Vec<u8>> {
    let mut out = vec![];
    let mut e = png::Encoder::new(&mut out, img.width as u32, img.height as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_compression(png::Compression::Fast);
    e.write_header()?.write_image_data(&img.rgb)?;
    Ok(out)
}

pub fn decode_png(bytes: &[u8]) -> Result<Image> {
    let mut r = png::Decoder::new(std::io::Cursor::new(bytes)).read_info()?;
    let mut rgb = vec![0; r.output_buffer_size().context("picture is too large")?];
    let info = r.next_frame(&mut rgb)?;
    ensure!(info.color_type == png::ColorType::Rgb && info.bit_depth == png::BitDepth::Eight, "expected 8-bit RGB");
    rgb.truncate(info.buffer_size());
    Image::new(info.width as usize, info.height as usize, rgb)
}

// ---------------------------------------------------------------- replay

/// Stands in for the model during a replay: writes the recorded tokens and tracks token count for compaction replay.
struct Playback {
    wrote: VecDeque<u32>,
    chances: VecDeque<f32>,
    tokens: usize,
    base: usize,
    episode: usize,
}

impl Mind for Playback {
    type Mark = usize;
    type Picture = usize;
    fn encode(&mut self, _: &Image, squares: &[usize]) -> Result<usize> {
        Ok(squares.len())
    }
    fn encode_full(&mut self, image: &Image) -> Result<usize> {
        Ok((image.width / crate::patches::UNIT) * (image.height / crate::patches::UNIT))
    }
    fn read(&mut self, parts: &[Part<usize>]) -> Result<()> {
        for p in parts {
            match p {
                Part::Text(t) => self.tokens += t.len(),
                Part::Picture(n) => self.tokens += **n,
            }
        }
        Ok(())
    }
    fn write(&mut self) -> Result<u32> {
        let t = self.wrote.pop_front().context("the replay wrote more than the recording")?;
        self.tokens += 1;
        Ok(t)
    }
    fn chance(&mut self, _: u32) -> Result<f32> {
        self.chances.pop_front().context("the replay asked for more chances than the recording")
    }
    fn mark(&mut self) -> usize {
        self.tokens
    }
    fn back(&mut self, to: usize) -> Result<()> {
        self.tokens = to;
        Ok(())
    }
    fn context_tokens(&self) -> usize {
        self.tokens
    }
    fn episode_tokens(&self) -> usize {
        self.episode
    }
    fn set_base(&mut self) -> Result<()> {
        self.base = self.tokens;
        self.episode = self.tokens;
        Ok(())
    }
    fn restart(&mut self) -> Result<()> {
        self.tokens = self.base;
        self.episode = self.base;
        Ok(())
    }
    fn set_episode(&mut self) -> Result<()> {
        self.episode = self.tokens;
        Ok(())
    }
    fn restart_episode(&mut self) -> Result<()> {
        self.tokens = self.episode;
        Ok(())
    }
}

/// Runs a recording again through the current code and checks that every decision comes out the same. Returns the
/// number of log lines compared.
pub fn replay(folder: &Path, tok: Arc<Tokenizer>, system: &[u32], set: Settings) -> Result<usize> {
    let text = std::fs::read_to_string(folder.join("log.jsonl"))?;
    let lines: Vec<&str> = text.lines().collect();
    let values: Vec<Value> = lines.iter().map(|l| Ok(serde_json::from_str(l)?)).collect::<Result<_>>()?;
    let wrote = values.iter().filter_map(|v| Some(v.get("wrote")?.as_u64()? as u32)).collect();
    let chances = values.iter().filter_map(|v| Some(v.get("chance")?.as_f64()? as f32)).collect();
    let (recorder, log) = Recorder::memory();
    let mut s = Stream::new(Playback { wrote, chances, tokens: 0, base: 0, episode: 0 }, tok, system, set, Some(recorder))?;
    for v in &values {
        if let Some(now) = v.get("step").and_then(Value::as_f64) {
            s.step(now)?;
        } else if let Some(e) = v.get("arrived") {
            s.deliver(event(e, folder)?, v["now"].as_f64().context("bad time")?)?;
        }
    }
    let log = log.lock().unwrap();
    for (i, (a, b)) in lines.iter().zip(log.iter()).enumerate() {
        ensure!(a == b, "line {} differs\nrecorded: {a}\nreplayed: {b}", i + 1);
    }
    ensure!(lines.len() == log.len(), "recorded {} lines, replayed {}", lines.len(), log.len());
    Ok(log.len())
}

fn event(e: &Value, folder: &Path) -> Result<Event> {
    let id = |k: &str| e[k].as_u64().map(|x| x as u32);
    let at = || e["at"].as_f64().context("bad time");
    Ok(if let Some(w) = e["typed"].as_str() {
        Event::Typed(w.into())
    } else if let Some(w) = e["heard"].as_str() {
        Event::Heard(w.into())
    } else if let Some(w) = e["word"].as_str() {
        Event::Word(w.into())
    } else if e["pause"].as_bool() == Some(true) {
        Event::Pause
    } else if let Some(id) = id("zoom_image") {
        let n = e["frame"].as_u64().context("zoom_image missing frame")?;
        let arr = e["box_1000"].as_array().context("zoom_image missing box_1000")?;
        ensure!(arr.len() == 4, "zoom_image box_1000 must have 4 elements");
        let box_1000 = [
            arr[0].as_u64().context("bad box_1000[0]")? as u16,
            arr[1].as_u64().context("bad box_1000[1]")? as u16,
            arr[2].as_u64().context("bad box_1000[2]")? as u16,
            arr[3].as_u64().context("bad box_1000[3]")? as u16,
        ];
        let mut bytes = vec![];
        std::io::Read::read_to_end(&mut BufReader::new(File::open(folder.join(format!("frames/{n:06}.png")))?), &mut bytes)?;
        Event::ZoomImage {
            id,
            rect: crate::patches::Rect { box_1000, zoomed: true },
            image: Arc::new(decode_png(&bytes)?),
        }
    } else if let Some(n) = e["frame"].as_u64() {
        let mut bytes = vec![];
        std::io::Read::read_to_end(&mut BufReader::new(File::open(folder.join(format!("frames/{n:06}.png")))?), &mut bytes)?;
        Event::Frame(Frame { at: at()?, image: Arc::new(decode_png(&bytes)?) })
    } else if let Some(id) = id("performed") {
        if let Some(output) = e["output"].as_str() {
            Event::PerformedOutput { id, at: at()?, output: output.into() }
        } else {
            Event::Performed { id, at: at()? }
        }
    } else if let Some(id) = id("refused") {
        Event::Refused { id, why: e["why"].as_str().unwrap_or("").into() }
    } else if let Some(id) = id("held") {
        Event::Held { id }
    } else if let Some(ce) = e.get("canvas_event").and_then(Value::as_object) {
        Event::CanvasEvent {
            id: ce.get("id").and_then(Value::as_str).unwrap_or("main").into(),
            event: ce.get("event").and_then(Value::as_str).unwrap_or("").into(),
            data: ce.get("data").and_then(Value::as_str).unwrap_or("").into(),
        }
    } else {
        bail!("the recording has something in it that this version does not know: {e}")
    })
}
