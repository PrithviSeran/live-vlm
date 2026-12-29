//! Runs a sound file through the engine's ears, as if it were being spoken now, and prints each word with the moment
//! in the sound at which it came out. `hear --ears assets/stt --wav FILE [--device cpu|metal|cuda]`
//!
//! `say -o x.wav --data-format=LEI16@24000 "Open the settings and turn on dark mode."` makes a file to try.

use anyhow::{Context, Result, bail};
use engine::hear::{CHUNK, Ears, RATE, wav};
use engine::stream::Event;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut ears, mut file, mut device, mut repeat_after, mut pause_frames) =
        (PathBuf::from("assets/stt"), None, "cpu".to_string(), 0usize, None::<usize>);
    while let Some(a) = args.next() {
        let value = args.next().with_context(|| format!("{a} needs a value"))?;
        match a.as_str() {
            "--ears" => ears = value.into(),
            "--wav" => file = Some(value),
            "--device" => device = value,
            "--repeat-after" => repeat_after = value.parse()?,
            "--pause-frames" => pause_frames = Some(value.parse()?),
            _ => bail!("unknown option {a}"),
        }
    }
    let file = file.context("--wav FILE is needed")?;
    let clip = wav(&std::fs::read(&file).with_context(|| format!("reading {file}"))?)?;
    let spoken = clip.len() as f64 / RATE as f64;
    let mut sound = clip.clone();
    if repeat_after > 0 {
        sound.resize(sound.len() + repeat_after * RATE, 0.0);
        sound.extend_from_slice(&clip);
    }
    // Quiet afterwards, as a microphone would go on giving.
    sound.resize(sound.len() + 3 * RATE, 0.0);
    let start = Instant::now();
    let mut ears = Ears::load(&ears, &device)?;
    if let Some(n) = pause_frames {
        ears.set_pause_frames(n);
    }
    println!(
        "loaded in {:.1} s on {device}; words come out {:.1} s after they are said (pause_frames={} = {} ms)",
        start.elapsed().as_secs_f64(),
        ears.delay,
        ears.pause_frames(),
        ears.pause_frames() * 80
    );
    let (mut worst, mut total) = (0.0f64, 0.0);
    for (n, chunk) in sound.chunks(CHUNK).enumerate() {
        let before = Instant::now();
        let events = ears.hear(chunk)?;
        let took = before.elapsed().as_secs_f64();
        (worst, total) = (worst.max(took), total + took);
        let at = (n + 1) as f64 * CHUNK as f64 / RATE as f64;
        for e in events {
            match e {
                Event::Word(w) => println!("{at:6.2} s  {w}"),
                Event::Pause => println!("{at:6.2} s  (pause)"),
                _ => {}
            }
        }
    }
    let chunks = sound.len().div_ceil(CHUNK) as f64;
    println!("{spoken:.1} s of speech and 3 s of quiet: {:.0} ms of work for each 80 ms of sound on average, {:.0} ms at worst", 1000.0 * total / chunks, 1000.0 * worst);
    Ok(())
}
