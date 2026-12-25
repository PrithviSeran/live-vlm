//! Standalone CLI for Caramel-2 and Qwen3-TTS-12Hz (auto-detected from `--voice DIR`): synthesizes
//! text (streaming or offline) to a 24 kHz WAV file and reports TTFA, RTF, and per-stage timings.
//!
//!     speak --voice DIR --text "Got it, opening Settings now." --out out.wav
//!           [--speaker caramel-2-female|caramel-2-male|aiden|ryan] [--language english]
//!           [--instruct "..."] [--steps 7] [--seed 697]
//!           [--device cpu|metal|cuda] [--dtype f32|bf16] [--greedy] [--stream]

use anyhow::{Context, Result, bail};
use engine::speak::{RATE, Voice, write_wav};
use engine::tts::caramel::{Caramel2, CaramelConfig};
use engine::tts::{Qwen3Tts, Sampling};
use engine::weights::place;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut voice_dir, mut text, mut out_wav) = (None, None, PathBuf::from("out.wav"));
    let (mut speaker, mut language, mut instruct) = (None, "english".to_string(), None);
    let (mut device, mut dtype) = ("cpu".to_string(), "f32".to_string());
    let (mut greedy, mut stream, mut dual_track, mut min_words) = (false, false, false, 3usize);
    let (mut steps, mut seed) = (10usize, 697u64);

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
            "--speaker" => speaker = Some(value),
            "--language" => language = value,
            "--instruct" | "--tone" => instruct = Some(value),
            "--device" => device = value,
            "--dtype" => dtype = value,
            "--min-words" => min_words = value.parse()?,
            "--steps" => steps = value.parse()?,
            "--seed" => seed = value.parse()?,
            _ => bail!("unknown option {a}"),
        }
    }
    let voice_dir = voice_dir.context("--voice DIR is required")?;
    let text = text.context("--text TEXT is required")?;

    let t_load = Instant::now();
    let (dev, dt) = place(&device, &dtype)?;

    if CaramelConfig::is_caramel_dir(&voice_dir) {
        let spk = speaker.unwrap_or_else(|| "caramel-2-female".to_string());
        let mut tts = Caramel2::load(&voice_dir, &dev, dt)?
            .with_min_words(min_words)
            .with_steps(steps)?
            .with_seed(seed);
        println!(
            "loaded Caramel-2 ({}, steps={steps}) in {:.2} s on {device} ({dtype})",
            tts.cfg.model,
            t_load.elapsed().as_secs_f64()
        );
        let t0 = Instant::now();
        let mut ttfa_ms = None;
        let mut wav = Vec::new();
        let never = || false;
        let mut on_chunk = |c: Vec<f32>| -> Result<()> {
            ttfa_ms.get_or_insert_with(|| t0.elapsed().as_secs_f64() * 1000.0);
            wav.extend_from_slice(&c);
            Ok(())
        };
        if stream {
            tts.begin(&spk, instruct.as_deref())?;
            for word in text.split_inclusive(char::is_whitespace) {
                tts.push_text(word, &never, &mut on_chunk)?;
            }
            tts.finish(&never, &mut on_chunk)?;
        } else {
            tts.synthesize_stream(&text, &spk, instruct.as_deref(), &never, &mut on_chunk)?;
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let audio_s = wav.len() as f64 / RATE as f64;
        let rtf = if audio_s > 0.0 { elapsed / audio_s } else { 0.0 };
        std::fs::write(&out_wav, write_wav(&wav, RATE as u32))?;
        println!(
            "wrote {} ({audio_s:.2} s @ {RATE} Hz) — ttfa {:.0} ms, total {elapsed:.2} s, rtf {rtf:.2}",
            out_wav.display(),
            ttfa_ms.unwrap_or(0.0)
        );
        let s = &tts.stats;
        if s.patches > 0 {
            let p = s.patches as f64;
            println!(
                "breakdown ({} patches, 160 ms each): prefill {:.0} ms | per-patch: flow {:.1} ms, ar {:.1} ms, vocoder {:.1} ms (total {:.1} ms / 160 ms budget)",
                s.patches,
                s.prefill_s * 1000.0,
                s.flow_s * 1000.0 / p,
                s.ar_s * 1000.0 / p,
                s.voc_s * 1000.0 / p,
                (s.flow_s + s.ar_s + s.voc_s) * 1000.0 / p,
            );
        }
        return Ok(());
    }

    let spk = speaker.unwrap_or_else(|| "aiden".to_string());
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
        tts.begin(&spk, instruct.as_deref())?;
        let mut all = Vec::new();
        let never = || false;
        let mut on_chunk = |c: Vec<f32>| -> Result<()> {
            ttfa_ms.get_or_insert_with(|| t0.elapsed().as_secs_f64() * 1000.0);
            all.extend_from_slice(&c);
            Ok(())
        };
        for word in text.split_inclusive(char::is_whitespace) {
            tts.push_text(word, &never, &mut on_chunk)?;
        }
        tts.finish(&never, &mut on_chunk)?;
        all
    } else {
        let (codes, pcm) = tts.synthesize(&text, &spk, instruct.as_deref())?;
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
