//! Standalone CLI for Qwen3-TTS-12Hz: synthesizes text (streaming word-by-word or offline) to a
//! 24 kHz WAV file and reports TTFA and RTF.
//!
//!     speak --voice DIR --text "Got it, opening Settings now." --out out.wav
//!           [--speaker ryan] [--language english] [--instruct "..."]
//!           [--device cpu|metal|cuda] [--dtype f32|bf16] [--greedy] [--stream]

use anyhow::{Context, Result, bail};
use engine::speak::{RATE, Voice, write_wav};
use engine::tts::{Qwen3Tts, Sampling};
use engine::weights::place;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut voice_dir, mut text, mut out_wav) = (None, None, PathBuf::from("out.wav"));
    let (mut speaker, mut language, mut instruct) = ("aiden".to_string(), "english".to_string(), None);
    let (mut device, mut dtype) = ("cpu".to_string(), "f32".to_string());
    let (mut greedy, mut stream, mut dual_track, mut min_words) = (false, false, false, 3usize);

    while let Some(a) = args.next() {
        match a.as_str() {
            "--greedy" => { greedy = true; continue; }
            "--stream" => { stream = true; continue; }
            "--dual-track" => { dual_track = true; continue; }
            _ => {}
        }
        let value = args.next().with_context(|| format!("{a} needs a value"))?;
        match a.as_str() {
            "--voice" => voice_dir = Some(PathBuf::from(value)),
            "--text" => text = Some(value),
            "--out" => out_wav = PathBuf::from(value),
            "--speaker" => speaker = value,
            "--language" => language = value,
            "--instruct" => instruct = Some(value),
            "--device" => device = value,
            "--dtype" => dtype = value,
            "--min-words" => min_words = value.parse()?,
            _ => bail!("unknown option {a}"),
        }
    }
    let voice_dir = voice_dir.context("--voice DIR is required")?;
    let text = text.context("--text TEXT is required")?;

    let t_load = Instant::now();
    let (dev, dt) = place(&device, &dtype)?;
    let mut tts = Qwen3Tts::load(&voice_dir, &dev, dt)?
        .with_language(language)
        .with_min_words(min_words)
        .with_non_streaming_text(!dual_track);
    if greedy {
        tts = tts.with_sampling(Sampling::greedy());
    }
    println!(
        "loaded Qwen3-TTS-12Hz ({}, {}) in {:.2} s on {device} ({dtype})",
        tts.cfg.tts_model_size,
        tts.cfg.tts_model_type,
        t_load.elapsed().as_secs_f64()
    );

    let t0 = Instant::now();
    let mut ttfa_ms = None;
    let wav = if stream {
        tts.begin(&speaker, instruct.as_deref())?;
        let mut all = Vec::new();
        let never = || false;
        for word in text.split_inclusive(char::is_whitespace) {
            let chunks = tts.push_text(word, &never)?;
            for c in chunks {
                ttfa_ms.get_or_insert_with(|| t0.elapsed().as_secs_f64() * 1000.0);
                all.extend_from_slice(&c);
            }
        }
        for c in tts.finish(&never)? {
            ttfa_ms.get_or_insert_with(|| t0.elapsed().as_secs_f64() * 1000.0);
            all.extend_from_slice(&c);
        }
        all
    } else {
        let (codes, pcm) = tts.synthesize(&text, &speaker, instruct.as_deref())?;
        println!("generated {} codec frames ({} codebooks)", codes.len(), tts.cfg.talker_config.num_code_groups);
        pcm
    };

    let elapsed = t0.elapsed().as_secs_f64();
    let audio_s = wav.len() as f64 / RATE as f64;
    let rtf = if audio_s > 0.0 { elapsed / audio_s } else { 0.0 };
    std::fs::write(&out_wav, write_wav(&wav, RATE as u32))?;
    if let Some(ttfa) = ttfa_ms {
        println!("wrote {} ({audio_s:.2} s @ {RATE} Hz) — ttfa {ttfa:.0} ms, total {elapsed:.2} s, rtf {rtf:.2}", out_wav.display());
    } else {
        println!("wrote {} ({audio_s:.2} s @ {RATE} Hz) — total {elapsed:.2} s, rtf {rtf:.2}", out_wav.display());
    }
    let s = &tts.stats;
    if s.frames > 0 {
        let f = s.frames as f64;
        println!(
            "breakdown ({} frames): prefill {:.0} ms | per-frame: talker {:.1} ms, predictor {:.1} ms, decoder {:.1} ms (total {:.1} ms / 80 ms budget)",
            s.frames,
            s.prefill_s * 1000.0,
            s.talker_s * 1000.0 / f,
            s.predictor_s * 1000.0 / f,
            s.decoder_s * 1000.0 / f,
            (s.talker_s + s.predictor_s + s.decoder_s) * 1000.0 / f,
        );
    }
    Ok(())
}
