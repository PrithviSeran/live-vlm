//! The engine with a real model loaded: the checks to run before anything is believed about it.
//!
//!     real inputs --model DIR --screen PNG --out FILE
//!     real match  --model DIR --inputs FILE --gold FILE [--device cuda] [--dtype bf16]
//!     real speed  --model DIR [--device cuda] [--dtype bf16] [--tokens 64]
//!     real behave --model DIR --cases FOLDER --out FOLDER [--device cuda] [--dtype bf16] [--only NAME] [--max-thought 2048]
//!     real around --model DIR [--vision DIR] --frames FOLDER [--rings 0,1,2,4] [--device cpu] [--dtype f32]
//!     real where  --model DIR --cases FOLDER --moments NAME.WAY.STEP,... --gold FOLDER [--device cuda] [--dtype bf16]
//!
//! `inputs` writes down exactly what the model is to be given: a prompt as token ids, and a screen cut into patches.
//! `reference/make_real.py` gives the same to the official Qwen4 code and saves what that computes. `match` then
//! compares the engine with it, and with how far the official code is from itself when it reads in pieces.
//!
//! `behave` runs the behaviour check: every case three times, with the whole screen each time, with only the squares
//! that changed, and with those squares as the encoder sees them inside the whole screen. See `engine::behave`.
//!
//! `around` asks what the vision encoder loses when it is given only the squares that changed. `--frames` is a folder
//! of pictures of one screen, in the order of their names. For each picture after the first, the squares that differ
//! from the picture before are encoded three ways: alone, as the engine does it; with rings of unchanged neighbours
//! round them; and inside the whole picture, which is what Qwen4 was trained on. It needs only the encoder, so it
//! runs on the Mac: `--model assets/qwen4 --vision assets/vision`.
//!
//! `where` asks where the engine and the official code part on a moment of a case, when they are given the same and
//! do not pick the same next token: in the pictures' values, in reading in pieces, or in a layer. The official code's
//! side of it is written by `reference/where.py`.
//!
//! `speed` says where the time for one written token goes: part by part, and how much of it is paid for each call
//! whatever the call holds. It is what the plan for making the engine fast starts from.
//!
//! `--model` is a folder with `config.json` and `model*.safetensors`: the real Qwen4, or `assets/tiny` to try the
//! plumbing. The tiny model knows 1,000 tokens, so ids are folded into that range for it and its answers mean nothing.

use anyhow::{Context, Result, bail, ensure};
use candle_core::{D, DType, Device, IndexOp, Tensor};
use engine::behave::{self, Item, Shown};
use engine::config::Config;
use engine::model::{LoadOptions, Model, Positions, Trace, text_positions};
use engine::ops::default_ops;
use engine::prompt::{self, PromptMode, PromptOptions};
use engine::session::{Encoded, Pick, Piece, Session};
use engine::standin::{Scripted, Speeds};
use engine::stream::{Settings, ThinkMode};
use engine::tokenizer::Tokenizer;
use engine::vision::{Image, Patches, Vision, image_positions};
use engine::weights::{Weights, place};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

struct Loaded {
    config: Config,
    model: Arc<Model>,
    vision: Arc<Vision>,
    tok: Arc<Tokenizer>,
    device: Device,
}

/// Loads the checkpoint's tokenizer, falling back to `assets/qwen4` for the tiny test model.
fn load_tokenizer(dir: &Path) -> Result<Tokenizer> {
    let from = if dir.join("tiktoken.model").exists() { dir } else { Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/qwen4")) };
    Tokenizer::load(from)
}

fn load(dir: &Path, adapter: Option<&Path>, device: &str, dtype: &str, opts: LoadOptions) -> Result<Loaded> {
    let start = Instant::now();
    let (device, dtype) = place(device, dtype)?;
    let config = Config::load(dir)?;
    let mut weights = Weights::open(dir, &device, dtype)?;
    if let Some(ap) = adapter {
        weights = weights.with_adapter(ap)?;
    }
    let model = Arc::new(Model::load_with_options(&config, &weights, default_ops(&device), opts)?);
    weights.verify_adapter_applied()?;
    let vision = Arc::new(Vision::load(&config, &weights)?);
    let tok = Arc::new(load_tokenizer(dir)?);
    let tag = adapter.map(|p| format!(" + adapter {}", p.display())).unwrap_or_default();
    println!("loaded {}{tag} in {:.0} s: {} layers, {:?} on {:?}", dir.display(), start.elapsed().as_secs_f64(), config.text_config.num_hidden_layers, dtype, device);
    Ok(Loaded { config, model, vision, tok, device })
}

/// A model with fewer tokens than the tokenizer cannot look up every id: fold them into its range. Only the tiny model
/// needs this.
fn fold(ids: Vec<u32>, config: &Config) -> Vec<u32> {
    let vocab = config.text_config.vocab_size as u32;
    ids.into_iter().map(|t| if t < vocab { t } else { 2 + t % (vocab - 100) }).collect()
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let what = args.next().context("say what to do: inputs, match, behave, regions, compact-test, export, rollout, judge, around, where, speed or bench-kernels")?;
    let mut o: HashMap<String, String> = HashMap::new();
    let mut load_opts = LoadOptions::from_env();
    while let Some(a) = args.next() {
        if a == "--ngram-gpu" {
            load_opts.ngram_gpu = true;
            continue;
        }
        let name = a.strip_prefix("--").with_context(|| format!("unknown option {a}"))?.to_string();
        o.insert(name, args.next().with_context(|| format!("{a} needs a value"))?);
    }
    let get = |name: &str| o.get(name).cloned().with_context(|| format!("--{name} is needed"));
    let or = |name: &str, other: &str| o.get(name).cloned().unwrap_or(other.into());
    if what == "bench-kernels" {
        return bench_kernels(&or("device", "cuda"), &or("dtype", "bf16"), or("iters", "200").parse()?);
    }
    let model = PathBuf::from(get("model")?);
    let adapter = o.get("adapter").map(PathBuf::from);
    match what.as_str() {
        "inputs" => inputs(&model, Path::new(&get("screen")?), Path::new(&get("out")?)),
        "match" => matches(&load(&model, adapter.as_deref(), &or("device", "cpu"), &or("dtype", "f32"), load_opts)?, Path::new(&get("inputs")?), Path::new(&get("gold")?)),
        "behave" => {
            let set = Settings { max_thought: or("max-thought", "2048").parse()?, ..Settings::default() };
            behaviour(&load(&model, adapter.as_deref(), &or("device", "cpu"), &or("dtype", "f32"), load_opts)?, Path::new(&get("cases")?), Path::new(&get("out")?), o.get("only").map(String::as_str), set)
        }
        "regions" => {
            let set = Settings { max_thought: or("max-thought", "512").parse()?, ..Settings::default() };
            let pages_limit: usize = or("pages-limit", "20").parse()?;
            regions_bench(
                &load(&model, adapter.as_deref(), &or("device", "cpu"), &or("dtype", "f32"), load_opts)?,
                Path::new(&get("cases")?),
                o.get("extra-cases").map(|p| Path::new(p.as_str())),
                o.get("pages").map(|p| (Path::new(p.as_str()), pages_limit)),
                &or("modes", "local,abs"),
                &or("max-widths", "0"),
                &or("think-modes", "auto"),
                &or("prompt-variants", "stock"),
                o.get("arms").map(String::as_str),
                Path::new(&get("out")?),
                o.get("only").map(String::as_str),
                set,
            )
        }
        "compact-test" => {
            compact_stress(
                &load(&model, adapter.as_deref(), &or("device", "cpu"), &or("dtype", "f32"), load_opts)?,
                Path::new(&get("cases")?),
                or("max-width", "1280").parse()?,
                or("compact-idle", "3500").parse()?,
                or("compact-hard", "5000").parse()?,
                parse_think_mode(&or("think", "auto"))?.1,
                Path::new(&get("out")?),
            )
        }
        "around" => around(&model, Path::new(&or("vision", &get("model")?)), Path::new(&get("frames")?), &or("rings", "0,1,2,4"), &or("device", "cpu"), &or("dtype", "f32")),
        "export" => export(
            &model,
            adapter.as_deref(),
            Path::new(&get("cases")?),
            Path::new(&get("out")?),
            or("values", "0").parse()?,
            &or("device", "cpu"),
            &or("dtype", "f32"),
            load_opts,
            &or("mode", "squares"),
            or("max-width", "0").parse()?,
            &or("think", "auto"),
            &or("prompt-variant", "stock"),
        ),
        "judge" => judge(&model, Path::new(&get("samples")?), Path::new(&get("answers")?), o.get("out").map(Path::new)),
        "rollout" => rollout(
            &load(&model, adapter.as_deref(), &or("device", "cpu"), &or("dtype", "f32"), load_opts)?,
            adapter.as_deref(),
            Path::new(&get("samples")?),
            Path::new(&get("screens")?),
            Path::new(&get("out")?),
            or("group", "4").parse()?,
            or("temperature", "0.7").parse()?,
            or("top-p", "0.95").parse()?,
            or("max-tokens", "192").parse()?,
            or("max-thought", "112").parse()?,
            or("seed", "1").parse()?,
            or("offset", "0").parse()?,
            o.get("limit").map(|v| v.parse()).transpose()?,
            or("only-last", "0") == "1",
        ),
        "speed" => {
            let dev = or("device", "cpu");
            let dt = or("dtype", "f32");
            let toks: usize = or("tokens", "64").parse()?;
            if dev == "mlx" {
                speed_mlx(&model, &dt, toks)
            } else {
                speed(&load(&model, adapter.as_deref(), &dev, &dt, load_opts)?, toks)
            }
        }
        "where" => parted(&load(&model, adapter.as_deref(), &or("device", "cpu"), &or("dtype", "f32"), load_opts)?, Path::new(&get("cases")?), Path::new(&get("gold")?), &get("moments")?),
        other => bail!("unknown command {other}: inputs, match, behave, regions, compact-test, export, rollout, judge, around, where, speed or bench-kernels"),
    }
}

// ---------------------------------------------------------------- inputs

/// What `match` and the official code are both given. Token ids and patches, so that only the model itself is compared:
/// the tokenizer and the cutting of pictures were matched against the official code in Phase 1.
fn inputs(dir: &Path, screen: &Path, out: &Path) -> Result<()> {
    let config = Config::load(dir)?;
    let tok = load_tokenizer(dir)?;
    let task = "<|im_start|>user\nTurn on Dark Mode.<|im_end|>\n";
    let opener = "<|im_start|>assistant\n<think></think>";
    let system = prompt::tokens(&tok);
    let text = fold([system.clone(), tok.scaffold(&format!("{task}{opener}"))].concat(), &config);

    // The picture is cut into patches by the engine's own code. Only the vision encoder's weights are read for that.
    let vision = Vision::load(&config, &Weights::open(dir, &Device::Cpu, DType::F32)?)?;
    let img = engine::recorder::decode_png(&std::fs::read(screen)?)?;
    ensure!(img.width.is_multiple_of(vision.unit()) && img.height.is_multiple_of(vision.unit()), "the screen has to be whole squares");
    let patches = vision.prepare(&img)?;
    let n = (patches.rows / 2) * (patches.cols / 2);
    let mut image = fold([system, tok.scaffold(&format!("{task}<|im_start|>user\n"))].concat(), &config);
    image.push(config.vision_start_token_id);
    image.extend(std::iter::repeat_n(config.image_token_id, n));
    image.push(config.vision_end_token_id);
    image.extend(fold(tok.scaffold(&format!("<|im_end|>\n{opener}")), &config));

    let cpu = Device::Cpu;
    let ints = |v: &[u32]| Tensor::from_vec(v.iter().map(|&t| t as i64).collect::<Vec<_>>(), v.len(), &cpu);
    let width = patches.values.len() / (patches.rows * patches.cols);
    let save: HashMap<String, Tensor> = HashMap::from([
        ("text_ids".to_string(), ints(&text)?),
        ("image_ids".to_string(), ints(&image)?),
        ("grid".to_string(), Tensor::from_vec(vec![1i64, patches.rows as i64, patches.cols as i64], (1, 3), &cpu)?),
        ("patches".to_string(), Tensor::from_vec(patches.values, (patches.rows * patches.cols, width), &cpu)?),
    ]);
    candle_core::safetensors::save(&save, out)?;
    println!("{}: a prompt of {} tokens, and one with a {} x {} screen as {n} image tokens, {} in all", out.display(), text.len(), img.width, img.height, image.len());
    Ok(())
}

// ---------------------------------------------------------------- around

/// For each picture after the first: the squares that changed, encoded alone, with rings of neighbours, and inside the
/// whole picture. The last is the reference. A square's values encoded the other ways are compared with it.
fn around(config: &Path, weights: &Path, frames: &Path, rings: &str, device: &str, dtype: &str) -> Result<()> {
    let (device, dtype) = place(device, dtype)?;
    let vision = Vision::load(&Config::load(config)?, &Weights::open(weights, &device, dtype)?)?;
    let unit = vision.unit();
    let rings: Vec<usize> = rings.split(',').map(|r| r.trim().parse()).collect::<Result<_, _>>().context("--rings is a list of whole numbers")?;
    let mut names: Vec<PathBuf> = std::fs::read_dir(frames)?.filter_map(|e| Some(e.ok()?.path())).filter(|p| p.extension().is_some_and(|e| e == "png")).collect();
    names.sort();
    ensure!(names.len() >= 2, "{} needs at least two pictures", frames.display());
    let read = |p: &Path| -> Result<engine::vision::Image> { engine::recorder::decode_png(&std::fs::read(p)?) };
    // Rows of values on the processor in 32-bit, each divided by its own length.
    let plain = |t: &Tensor| -> Result<Tensor> { Ok(t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?) };
    let length = |t: &Tensor| -> Result<Tensor> { Ok(t.sqr()?.sum_keepdim(1)?.sqrt()?) };
    let list = |t: &Tensor| -> Result<Vec<f32>> { Ok(t.flatten_all()?.to_vec1::<f32>()?) };
    let spread = |mut v: Vec<f32>| {
        v.sort_by(f32::total_cmp);
        (v[(v.len() - 1) / 2], v[(v.len() - 1) * 9 / 10], v[v.len() - 1])
    };

    println!("how far a changed square's values are from what they are inside the whole picture, as a share of their size");
    println!("'itself' is how many of them are still closer to their own square of the whole picture than to any other square of it\n");
    let mut before = read(&names[0])?;
    for name in &names[1..] {
        let image = read(name)?;
        ensure!((image.width, image.height) == (before.width, before.height), "{} is another size", name.display());
        let (cols, rows) = (image.width / unit, image.height / unit);
        let changed: Vec<usize> = engine::patches::distance(&before, &image, unit).iter().enumerate().filter(|(_, d)| **d > 0.0).map(|(i, _)| i).collect();
        before = image.clone();
        println!("{}: {} of {} squares changed", name.file_name().unwrap().to_string_lossy(), changed.len(), rows * cols);
        if changed.is_empty() {
            continue;
        }
        let start = Instant::now();
        let all = plain(&vision.encode(&vision.prepare(&image)?)?)?;
        let whole_s = start.elapsed().as_secs_f64();
        let index = Tensor::from_vec(changed.iter().map(|&i| i as u32).collect::<Vec<_>>(), changed.len(), &Device::Cpu)?;
        let within = all.index_select(&index, 0)?;
        let directions = all.broadcast_div(&length(&all)?)?;
        // For scale: how far apart two different changed squares are, inside the whole picture.
        let other = within.index_select(&Tensor::from_vec((0..changed.len()).map(|i| ((i + changed.len() / 2) % changed.len()) as u32).collect::<Vec<_>>(), changed.len(), &Device::Cpu)?, 0)?;
        let apart = spread(list(&length(&(&other - &within)?)?.broadcast_div(&length(&within)?)?)?);
        println!("  {:<28} {:>8} {:>8} {:>8} {:>8} {:>9} {:>8}", "the encoder is given", "squares", "median", "90%", "worst", "itself", "seconds");
        let is_changed: std::collections::HashSet<usize> = changed.iter().copied().collect();
        for &ring in &rings {
            let mut extra = std::collections::BTreeSet::new();
            if ring > 0 {
                for &j in &changed {
                    let (r0, c0) = (j / cols, j % cols);
                    for r in r0.saturating_sub(ring)..=(r0 + ring).min(rows - 1) {
                        for c in c0.saturating_sub(ring)..=(c0 + ring).min(cols - 1) {
                            let idx = r * cols + c;
                            if !is_changed.contains(&idx) {
                                extra.insert(idx);
                            }
                        }
                    }
                }
            }
            let given: Vec<usize> = changed.iter().copied().chain(extra).collect();
            let start = Instant::now();
            let alone = plain(&vision.encode(&vision.prepare_only(&image, &given)?)?)?.narrow(0, 0, changed.len())?;
            let took = start.elapsed().as_secs_f64();
            let off = spread(list(&length(&(&alone - &within)?)?.broadcast_div(&length(&within)?)?)?);
            let nearest = alone.broadcast_div(&length(&alone)?)?.matmul(&directions.t()?)?.argmax(1)?.to_vec1::<u32>()?;
            let itself = nearest.iter().zip(&changed).filter(|(n, c)| **n as usize == **c).count();
            let what = if ring == 0 { "the changed squares alone".to_string() } else { format!("and {ring} ring{} of neighbours", if ring == 1 { "" } else { "s" }) };
            println!("  {:<28} {:>8} {:>8.3} {:>8.3} {:>8.3} {:>8.0}% {:>8.1}", what, given.len(), off.0, off.1, off.2, 100.0 * itself as f64 / changed.len() as f64, took);
        }
        println!("  {:<28} {:>8} {:>8.3} {:>8.3} {:>8.3} {:>9} {:>8.1}", "the whole picture", rows * cols, 0.0, 0.0, 0.0, "100%", whole_s);
        println!("  for scale, two different changed squares inside the whole picture: median {:.3}, 90% {:.3}\n", apart.0, apart.1);
    }
    Ok(())
}

// ---------------------------------------------------------------- speed

/// Per-component token latency breakdown on Apple Silicon MLX (`--device mlx`).
fn speed_mlx(dir: &Path, dtype_str: &str, tokens: usize) -> Result<()> {
    #[cfg(not(feature = "mlx"))]
    {
        let _ = (dir, dtype_str, tokens);
        bail!("--device mlx requires compiling with `--features mlx`");
    }
    #[cfg(feature = "mlx")]
    {
        use engine::mlx::MlxMind;
        use engine::mlx::ffi::{self, DType as MlxDType};

        let start = Instant::now();
        let dtype = MlxDType::parse(dtype_str)?;
        let (config, model, _vision) = MlxMind::load_shared(dir, dtype)?;
        let tok = load_tokenizer(dir)?;
        println!(
            "loaded {} in {:.1} s: {} layers, {dtype:?} on MLX",
            dir.display(),
            start.elapsed().as_secs_f64(),
            config.text_config.num_hidden_layers
        );

        let ms = |seconds: f64| seconds * 1000.0 / tokens as f64;
        let pick = |scores: &ffi::Array| -> Result<u32> {
            scores.squeeze(0)?.astype(MlxDType::Float32)?.argmax_axis(0, false)?.item_u32()
        };
        let text = fold(
            [
                prompt::tokens(&tok),
                tok.scaffold("<|im_start|>user\nTell me about the history of the bicycle.<|im_end|>\n<|im_start|>assistant\n<think>"),
            ]
            .concat(),
            &config,
        );

        let (t0, mut state) = (Instant::now(), model.start()?);
        let h = model.read(&model.embed(&text)?, &text, &text_positions(0, text.len()), &mut state, None)?;
        let mut next = pick(&model.logits(&h.narrow(0, (text.len() - 1) as i32, 1)?)?)?;
        let mut at = text.len() as u32;
        println!(
            "\nthe prompt, {} tokens, read in {:.2} s (including MLX first-use warmup).",
            text.len(),
            t0.elapsed().as_secs_f64()
        );

        let one = |state: &mut _, next: &mut u32, at: &mut u32| -> Result<()> {
            let h = model.read(&model.embed(&[*next])?, &[*next], &text_positions(*at, 1), state, None)?;
            (*next, *at) = (pick(&model.logits(&h)?)?, *at + 1);
            Ok(())
        };
        for _ in 0..4 {
            one(&mut state, &mut next, &mut at)?;
        }

        let t1 = Instant::now();
        for _ in 0..tokens {
            one(&mut state, &mut next, &mut at)?;
        }
        let plain = t1.elapsed().as_secs_f64();
        println!(
            "writing, {tokens} tokens one at a time: {:.1} ms a token, {:.1} tokens a second",
            ms(plain),
            tokens as f64 / plain
        );

        let (mut spent, mut embed, mut head, mut choose) = (BTreeMap::new(), 0.0, 0.0, 0.0);
        let t2 = Instant::now();
        for _ in 0..tokens {
            let t = Instant::now();
            let x = model.embed(&[next])?;
            x.eval()?;
            ffi::synchronize()?;
            embed += t.elapsed().as_secs_f64();

            let h = model.read_timed(&x, &[next], &text_positions(at, 1), &mut state, &mut spent)?;

            let t = Instant::now();
            let scores = model.logits(&h)?;
            scores.eval()?;
            ffi::synchronize()?;
            head += t.elapsed().as_secs_f64();

            let t = Instant::now();
            (next, at) = (pick(&scores)?, at + 1);
            choose += t.elapsed().as_secs_f64();
        }
        let waited = t2.elapsed().as_secs_f64();
        println!("waiting after every part: {:.1} ms a token\n", ms(waited));
        let [rec, att, ple] = model.kinds();
        let rows = [
            (format!("{rec} recurrent layers"), *spent.get("recurrent").unwrap_or(&0.0)),
            (format!("{att} attention layers"), *spent.get("attention").unwrap_or(&0.0)),
            (format!("{} mlp (MoE)", rec + att), *spent.get("mlp").unwrap_or(&0.0)),
            ("mix in (attn)".into(), *spent.get("attn_mix").unwrap_or(&0.0)),
            ("mix in (moe)".into(), *spent.get("moe_in").unwrap_or(&0.0)),
            ("add back".into(), *spent.get("add_back").unwrap_or(&0.0)),
            (format!("{ple} n-gram layer"), *spent.get("ple").unwrap_or(&0.0)),
            ("final mix".into(), *spent.get("final").unwrap_or(&0.0)),
            ("embed".into(), embed),
            ("lm_head".into(), head),
            ("argmax".into(), choose),
        ];
        for (label, s) in rows {
            println!("  {label:<24} {:>7.2} ms  ({:>4.1}%)", ms(s), 100.0 * s / waited.max(1e-9));
        }
        let peak_mb = ffi::peak_memory().unwrap_or(0) as f64 / (1024.0 * 1024.0);
        let active_mb = ffi::active_memory().unwrap_or(0) as f64 / (1024.0 * 1024.0);
        println!("\nMLX memory: active {:.1} MB, peak {:.1} MB", active_mb, peak_mb);
        Ok(())
    }
}

/// Where the time for one written token goes.
fn speed(l: &Loaded, tokens: usize) -> Result<()> {
    let m = &l.model;
    let ms = |seconds: f64| seconds * 1000.0 / tokens as f64;
    // Work handed to a GPU is only known to be finished once something is read back from it.
    let wait = |t: &Tensor| -> Result<()> { Ok(t.flatten_all()?.narrow(0, 0, 1)?.to_dtype(DType::F32)?.to_vec1::<f32>().map(|_| ())?) };
    let pick = |scores: &Tensor| -> Result<u32> {
        #[cfg(feature = "cuda")]
        if scores.device().is_cuda() && matches!(scores.dtype(), DType::F32 | DType::BF16) {
            return engine::cuda::argmax_u32(scores);
        }
        Ok(scores.squeeze(0)?.argmax(D::Minus1)?.to_scalar::<u32>()?)
    };
    let text = fold([prompt::tokens(&l.tok), l.tok.scaffold("<|im_start|>user\nTell me about the history of the bicycle.<|im_end|>\n<|im_start|>assistant\n<think>")].concat(), &l.config);

    let (start, mut state) = (Instant::now(), m.start()?);
    let h = m.read(&m.embed(&text)?, &text, &text_positions(0, text.len()), &mut state, None)?;
    let mut next = pick(&m.logits(&h.narrow(0, text.len() - 1, 1)?)?)?;
    let mut at = text.len() as u32;
    println!("\nthe prompt, {} tokens, read in {:.2} s. That includes whatever the first use of the GPU costs.", text.len(), start.elapsed().as_secs_f64());
    let one = |state: &mut _, next: &mut u32, at: &mut u32| -> Result<()> {
        let h = m.read(&m.embed(&[*next])?, &[*next], &text_positions(*at, 1), state, None)?;
        (*next, *at) = (pick(&m.logits(&h)?)?, *at + 1);
        Ok(())
    };
    // The first few are slower than the rest on a GPU, and are not counted.
    for _ in 0..4 {
        one(&mut state, &mut next, &mut at)?;
    }

    // 1. As the model writes: one token at a time, and nothing waited for but the choice of the next one.
    let start = Instant::now();
    for _ in 0..tokens {
        one(&mut state, &mut next, &mut at)?;
    }
    let plain = start.elapsed().as_secs_f64();
    println!("writing, {tokens} tokens one at a time: {:.1} ms a token, {:.1} tokens a second", ms(plain), tokens as f64 / plain);

    // 2. The same, waiting for each part before the next is started.
    let (mut spent, mut embed, mut head, mut choose) = (BTreeMap::new(), 0.0, 0.0, 0.0);
    let start = Instant::now();
    for _ in 0..tokens {
        let t = Instant::now();
        let x = m.embed(&[next])?;
        wait(&x)?;
        embed += t.elapsed().as_secs_f64();
        let h = m.read_timed(&x, &[next], &text_positions(at, 1), &mut state, &mut spent)?;
        let t = Instant::now();
        let scores = m.logits(&h)?;
        wait(&scores)?;
        head += t.elapsed().as_secs_f64();
        let t = Instant::now();
        (next, at) = (pick(&scores)?, at + 1);
        choose += t.elapsed().as_secs_f64();
    }
    let timed = start.elapsed().as_secs_f64();
    let [recurrent, attention, ngram] = m.kinds();
    let layers = recurrent + attention;
    println!("\nthe same, each part waited for, which itself costs: {:.1} ms a token. Part by part:", ms(timed));
    println!("  {:<58} {:>9} {:>6} {:>12}", "", "ms", "share", "ms a layer");
    let get = |name: &str| spent.get(name).copied().unwrap_or(0.0);
    let rows = [
        ("looking the token up", embed, 0),
        ("setting up: positions, and the copies the layers mix", get("start"), 0),
        ("the n-gram embedding", get("ple"), ngram),
        ("mixing the copies, before the mixer", get("attn_mix"), layers),
        ("the recurrent mixer", get("recurrent"), recurrent),
        ("attention", get("attention"), attention),
        ("mixing the copies, before the experts", get("moe_in"), layers),
        ("the experts", get("mlp"), layers),
        ("adding back", get("add_back"), 2 * layers),
        ("the last mix", get("final"), 0),
        ("scores for every token there is", head, 0),
        ("choosing the next token", choose, 0),
    ];
    for (name, seconds, over) in rows {
        let each = if over > 0 { format!("{:.3} x {over}", ms(seconds) / over as f64) } else { String::new() };
        println!("  {name:<58} {:>9.2} {:>5.0}% {each:>12}", ms(seconds), 100.0 * seconds / timed);
    }

    // 3. Many tokens in one call. What a call costs however little it holds is what writing pays for every token.
    println!("\nreading, many tokens in one call:");
    println!("  {:>8} {:>12} {:>14} {:>16}", "tokens", "ms a call", "ms a token", "tokens a second");
    for size in [1usize, 4, 16, 64, 256, 1024] {
        let ids: Vec<u32> = text.iter().cycle().take(size).copied().collect();
        let (calls, start) = ((64 / size).max(2), Instant::now());
        for _ in 0..calls {
            let h = m.read(&m.embed(&ids)?, &ids, &text_positions(at, size), &mut state, None)?;
            wait(&h)?;
            at += size as u32;
        }
        let call = start.elapsed().as_secs_f64() / calls as f64;
        println!("  {size:>8} {:>12.1} {:>14.2} {:>16.0}", call * 1000.0, call * 1000.0 / size as f64, size as f64 / call);
    }

    // 4. As the loop writes: through a session, with a mark before every token.
    let run = run_session_decode(l, &text, tokens, true, true)?;
    let (looped, (cycles, drafted, accepted)) = (run.took, run.mtp);
    println!("\nwriting as the loop does, through a session with a mark before each token: {:.1} ms a token, {:.1} tokens a second", ms(looped), tokens as f64 / looped);
    if cycles > 0 {
        println!(
            "  MTP stats (prose, K={}): {cycles} cycles, {accepted}/{drafted} drafts accepted ({:.2} avg accepted/cycle, {:.2} tok/cycle)",
            l.model.mtp_k(),
            accepted as f64 / cycles as f64,
            (accepted + cycles) as f64 / cycles as f64
        );
    }

    // 5. XML tool-call decode through a session (measures MTP acceptance on structured computer-use tool calls).
    if l.model.has_mtp() && l.model.mtp_k() > 0 {
        let tool_prompt = fold(
            [
                prompt::tokens(&l.tok),
                l.tok.scaffold(
                    "<|im_start|>user\nClick the Settings icon at (50, 50) right now.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
                ),
            ]
            .concat(),
            &l.config,
        );
        let run = run_session_decode(l, &tool_prompt, tokens, true, false)?;
        let (dc, dd, da) = run.mtp;
        println!(
            "writing XML tool call through a session (with per-token mark): {:.1} ms a token, {:.1} tokens a second",
            run.took * 1000.0 / tokens as f64,
            tokens as f64 / run.took
        );
        if dc > 0 {
            println!(
                "  MTP stats (XML tool call, K={}): {dc} cycles, {da}/{dd} drafts accepted ({:.2} avg accepted/cycle, {:.2} tok/cycle)",
                l.model.mtp_k(),
                da as f64 / dc as f64,
                (da + dc) as f64 / dc as f64
            );
        }
        println!("  sample: {:?}", l.tok.decode(&run.tokens));
    }
    println!("the context was {} tokens long at the end. Others report 96 tokens a second for Qwen4-35B-A3B on one H200.", at);
    Ok(())
}

struct SessionDecodeRun {
    tokens: Vec<u32>,
    took: f64,
    mtp: (usize, usize, usize),
}

/// Runs steady-state greedy decode through a `Session` (warming up MTP/CUDA graphs when enabled).
fn run_session_decode(
    l: &Loaded,
    prompt_ids: &[u32],
    tokens: usize,
    snapshot_each: bool,
    finish_logits: bool,
) -> Result<SessionDecodeRun> {
    let mut session = Session::new(l.model.clone(), Some(l.vision.clone()), l.config.image_token_id, 1)?;
    session.add_text(prompt_ids)?;
    if l.model.has_mtp() && l.model.mtp_k() > 0 {
        session.set_base()?;
        for _ in 0..8 {
            session.write(Pick::Best)?;
        }
        session.restart()?;
    }
    l.device.synchronize()?;
    let (c0, d0, a0) = session.mtp_stats();
    let start = Instant::now();
    let mut out = Vec::with_capacity(tokens);
    for _ in 0..tokens {
        if snapshot_each {
            session.snapshot();
        }
        out.push(session.write(Pick::Best)?);
    }
    if finish_logits {
        session.logits()?;
    } else {
        l.device.synchronize()?;
    }
    let took = start.elapsed().as_secs_f64();
    let (c1, d1, a1) = session.mtp_stats();
    Ok(SessionDecodeRun { tokens: out, took, mtp: (c1 - c0, d1 - d0, a1 - a0) })
}

// ---------------------------------------------------------------- match

fn ids(t: &Tensor) -> Result<Vec<u32>> {
    Ok(t.to_dtype(DType::U32)?.to_vec1()?)
}

/// How far `got` is from `want`, as a share of the size of `want`.
fn off(got: &Tensor, want: &Tensor) -> Result<f64> {
    let (got, want) = (got.to_device(&Device::Cpu)?.to_dtype(DType::F64)?, want.to_device(&Device::Cpu)?.to_dtype(DType::F64)?);
    ensure!(got.dims() == want.dims(), "sizes differ: {:?} and {:?}", got.dims(), want.dims());
    let size = |t: &Tensor| -> Result<f64> { Ok(t.sqr()?.sum_all()?.to_scalar::<f64>()?.sqrt()) };
    Ok(size(&(got - &want)?)? / size(&want)?.max(1e-30))
}

/// The most likely next token at each place, and how many of them agree with `want`. Where they do not, the smallest
/// lead the official code's own choice had: a tiny lead is a coin toss that rounding can turn.
fn agree(top: &[u32], want: &[u32], lead: &[f32]) -> String {
    let wrong: Vec<usize> = (0..want.len()).filter(|&i| top[i] != want[i]).collect();
    let widest = wrong.iter().map(|&i| lead[i]).fold(0.0, f32::max);
    match wrong.len() {
        0 => format!("{} of {}", want.len(), want.len()),
        n => format!("{} of {} (the official choice led by at most {widest:.3} where they differ)", want.len() - n, want.len()),
    }
}

/// Layer by layer, at the last places of what was read: where a difference first shows, if there is one. `got` is the
/// engine's value or the official code's own in pieces, and what it is held against is the official code's all at
/// once, under `part.` in `gold`. Gives the largest distance in each layer, and the largest of all with its name.
fn by_layer(gold: &HashMap<String, Tensor>, got: &dyn Fn(&str) -> Option<Tensor>) -> Result<Option<(String, String)>> {
    let mut parts: Vec<(usize, String, f64)> = vec![];
    for (name, want) in gold.iter().filter_map(|(k, v)| Some((k.strip_prefix("part.")?, v))) {
        let Some(got) = got(name) else { continue };
        let rows = got.dim(0)?.min(want.dim(0)?);
        let last = |t: &Tensor| -> Result<Tensor> { Ok(t.narrow(0, t.dim(0)? - rows, rows)?.reshape((rows, ()))?) };
        let layer: usize = name.split('.').nth(1).and_then(|n| n.parse().ok()).unwrap_or(0);
        parts.push((layer, name.to_string(), off(&last(&got)?, &last(want)?)?));
    }
    let Some(worst) = parts.iter().max_by(|a, b| a.2.total_cmp(&b.2)) else { return Ok(None) };
    let layers = parts.iter().map(|p| p.0).max().unwrap_or(0) + 1;
    let each: Vec<String> = (0..layers).map(|i| format!("{:.0e}", parts.iter().filter(|p| p.0 == i).map(|p| p.2).fold(0.0, f64::max))).collect();
    Ok(Some((each.join(" "), format!("{} at {:.1e}", worst.1, worst.2))))
}

fn show(what: &str, found: Option<(String, String)>) {
    if let Some((each, worst)) = found {
        println!("{what:<44} {each}\n{:<44} {worst}", "  the largest of all");
    }
}

fn matches(l: &Loaded, inputs: &Path, gold: &Path) -> Result<()> {
    let cpu = Device::Cpu;
    let (inp, gold) = (candle_core::safetensors::load(inputs, &cpu)?, candle_core::safetensors::load(gold, &cpu)?);
    let want = |name: &str| gold.get(name).with_context(|| format!("the answer key has no {name}"));
    let floats = |name: &str| -> Result<Vec<f32>> { Ok(want(name)?.to_dtype(DType::F32)?.to_vec1()?) };
    let tops = |logits: &Tensor| -> Result<Vec<u32>> { Ok(logits.argmax(D::Minus1)?.to_device(&cpu)?.to_vec1()?) };
    let m = &l.model;
    println!("\n{:<44} {:>14} {:>22}", "", "the engine", "official, in pieces");
    let line = |name: &str, ours: String, theirs: String| println!("{name:<44} {ours:>14} {theirs:>22}");

    // 1. Text, all at once.
    let text = ids(&inp["text_ids"])?;
    let (start, mut state, mut trace) = (Instant::now(), m.start()?, Trace::new());
    let h = m.read(&m.embed(&text)?, &text, &text_positions(0, text.len()), &mut state, Some(&mut trace))?;
    let logits = m.logits(&h)?;
    l.device.synchronize()?;
    let took = start.elapsed().as_secs_f64();
    let last = logits.i(text.len() - 1)?;
    line("text: final values, distance", format!("{:.1e}", off(&h, want("text.final")?)?), format!("{:.1e}", off(want("text.pieces_final")?, want("text.final")?)?));
    line("text: scores for the next token, distance", format!("{:.1e}", off(&last, want("text.last")?)?), format!("{:.1e}", off(want("text.pieces_last")?, want("text.last")?)?));
    let (top, lead) = (ids(want("text.top")?)?, floats("text.lead")?);
    println!("{:<44} {}", "text: most likely token at each place", agree(&tops(&logits)?, &top, &lead));
    println!("{:<44} {}", "  the official code, in pieces", agree(&ids(want("text.pieces_top")?)?, &top, &lead));
    println!("{:<44} {:.0} tokens a second", "text: read", text.len() as f64 / took);
    drop((logits, h));
    let by_layer = |got: &dyn Fn(&str) -> Option<Tensor>| by_layer(&gold, got);
    println!("\nThe largest distance in each layer, at the last places of the text:");
    show("the engine", by_layer(&|name| trace.get(name).cloned())?);
    show("the official code, in pieces", by_layer(&|name| gold.get(&format!("pieces.{name}")).cloned())?);
    drop(trace);
    // Each layer by itself: given what the official layer before it made, so that no difference is carried along.
    let given: Trace = gold.iter().filter_map(|(k, v)| Some((k.strip_prefix("whole.")?.to_string(), v.clone()))).collect();
    if !given.is_empty() {
        let (mut state, mut alone) = (m.start()?, Trace::new());
        m.read_alone(&m.embed(&text)?, &text, &text_positions(0, text.len()), &mut state, &given, &mut alone)?;
        show("the engine, each layer on official inputs", by_layer(&|name| alone.get(name).cloned())?);
        println!("A layer that is a mistake stands out in the last line. Rounding shows as the first line growing from layer to\nlayer while the last stays small, and as the official code in pieces being about as far off.");
    }
    println!();

    // 2. Writing, one token at a time, always the most likely.
    let (wrote, lead) = (ids(want("greedy.ids")?)?, floats("greedy.lead")?);
    let (start, mut got, mut input, mut at) = (Instant::now(), vec![], vec![*text.last().unwrap()], text.len() as u32 - 1);
    // The state already holds the whole prompt, so the first token comes from the scores above.
    got.push(last.argmax(D::Minus1)?.to_scalar::<u32>()?);
    while got.len() < wrote.len() {
        input[0] = *got.last().unwrap();
        at += 1;
        let h = m.read(&m.embed(&input)?, &input, &text_positions(at, 1), &mut state, None)?;
        got.push(m.logits(&h)?.squeeze(0)?.argmax(D::Minus1)?.to_scalar::<u32>()?);
    }
    let same = got.iter().zip(&wrote).take_while(|(a, b)| a == b).count();
    let note = if same == wrote.len() { String::new() } else { format!(" (at the first difference the official choice led by {:.3})", lead[same]) };
    println!("{:<44} the first {same} of {} are the same{note}", "writing: tokens", wrote.len());
    println!("{:<44} {:.1} tokens a second", "writing", (wrote.len() - 1) as f64 / start.elapsed().as_secs_f64());
    println!("{:<44} {:?}", "  the engine wrote", l.tok.decode(&got));
    println!("{:<44} {:?}", "  the official code wrote", l.tok.decode(&wrote));

    // 2B. Writing through Session with native MTP speculative decoding (if present in checkpoint).
    if l.model.has_mtp() && l.model.mtp_k() > 0 {
        let run = run_session_decode(l, &text, wrote.len(), false, false)?;
        let (dc, dd, da) = run.mtp;
        let msame = run.tokens.iter().zip(&wrote).take_while(|(a, b)| a == b).count();
        let mnote = if msame == wrote.len() { String::new() } else { format!(" (at first diff official led by {:.3})", lead[msame]) };
        println!("{:<44} the first {msame} of {} are the same{mnote}", "writing (MTP): tokens", wrote.len());
        println!(
            "{:<44} {:.1} tokens a second ({dc} cycles, {da}/{dd} accepted = {:.2}/cycle)",
            "writing (MTP)",
            (wrote.len() - 1) as f64 / run.took,
            if dc > 0 { da as f64 / dc as f64 } else { 0.0 }
        );
        println!("{:<44} {:?}", "  MTP wrote", l.tok.decode(&run.tokens));
    }

    // 3. A screen inside text.
    let seq = ids(&inp["image_ids"])?;
    let grid: Vec<Vec<i64>> = inp["grid"].to_vec2()?;
    let (rows, cols) = (grid[0][1] as usize, grid[0][2] as usize);
    let values: Vec<f32> = inp["patches"].flatten_all()?.to_vec1()?;
    let start = Instant::now();
    let features = l.vision.encode(&Patches { values, rows, cols, only: None })?;
    l.device.synchronize()?;
    let encoded = start.elapsed().as_secs_f64();
    println!("{:<44} {:.1e}", "screen: what the vision encoder makes, distance", off(&features, want("image.features")?)?);
    let n = features.dim(0)?;
    let first = seq.iter().position(|&t| t == l.config.image_token_id).context("no image in the prompt")?;
    let (before, after) = (&seq[..first], &seq[first + n..]);
    let (place, next) = image_positions(first as u32, rows / 2, cols / 2);
    let mut pos: Positions = text_positions(0, first);
    (0..3).for_each(|a| pos[a].extend(&place[a]));
    let tail = text_positions(next, after.len());
    (0..3).for_each(|a| pos[a].extend(&tail[a]));
    let parts = Tensor::cat(&[m.embed(before)?, features.to_device(&l.device)?, m.embed(after)?], 0)?;
    let (start, mut state) = (Instant::now(), m.start()?);
    let h = m.read(&parts, &seq, &pos, &mut state, None)?;
    let logits = m.logits(&h)?;
    l.device.synchronize()?;
    let took = start.elapsed().as_secs_f64();
    println!("{:<44} {:.1e}", "screen: final values, distance", off(&h, want("image.final")?)?);
    println!("{:<44} {:.1e}", "screen: scores for the next token, distance", off(&logits.i(seq.len() - 1)?, want("image.last")?)?);
    println!("{:<44} {}", "screen: most likely token at each place", agree(&tops(&logits)?, &ids(want("image.top")?)?, &floats("image.lead")?));
    println!("{:<44} {n} squares in {encoded:.2} s to encode, {:.2} s to read with {} tokens of text", "screen", took, seq.len() - n);
    println!("\nThe pass mark: the engine is about as far from the official code as the official code is from itself in pieces,");
    println!("and the tokens agree except where the official choice led by a hair.");
    Ok(())
}

// ---------------------------------------------------------------- behave

fn behaviour(l: &Loaded, cases: &Path, out: &Path, only: Option<&str>, set: Settings) -> Result<()> {
    std::fs::create_dir_all(out)?;
    let (system, told) = (prompt::tokens(&l.tok), prompt::system().len());
    ensure!(l.config.text_config.vocab_size > 200_000, "the behaviour check needs the real model: the tiny one cannot read the tokenizer's ids");
    let (mut report, mut in_whole) = (vec![], vec![]);
    for (case, screens) in behave::load(cases)?.into_iter().filter(|(c, _)| only.is_none_or(|o| c.name == o)) {
        let start = Instant::now();
        let go = |shown: Shown| behave::run(behave::real(&l.model, &l.vision, l.config.image_token_id)?, l.tok.clone(), &system, set.clone(), &case, &screens, shown);
        let (whole, squares, placed) = (go(Shown::Whole)?, go(Shown::Squares)?, go(Shown::Placed)?);
        for (name, o) in [("whole", &whole), ("squares", &squares), ("placed", &placed)] {
            std::fs::write(out.join(format!("{}.{name}.txt", case.name)), &o.transcript[told.min(o.transcript.len())..])?;
            if let Some(why) = &o.stopped {
                println!("{} ({name}) stopped early: {why}", case.name);
            }
        }
        let steps = behave::compare(&case, &screens, &whole, &squares);
        println!("{} ({:.0} s)\n{}", case.name, start.elapsed().as_secs_f64(), behave::summary(&steps).lines().skip(1).take(steps.len()).collect::<Vec<_>>().join("\n"));
        report.extend(steps);
        in_whole.extend(behave::compare(&case, &screens, &whole, &placed));
        std::fs::write(out.join("placed.json"), serde_json::to_string_pretty(&in_whole)?)?;
        std::fs::write(out.join("three-ways.txt"), behave::three_ways(&report, &in_whole))?;
        // Written after every case, so a run that is cut short still leaves what it found.
        std::fs::write(out.join("results.json"), serde_json::to_string_pretty(&report)?)?;
        std::fs::write(out.join("summary.txt"), behave::summary(&report))?;
    }
    println!("\n{}", behave::summary(&report));
    println!("\n{}", behave::three_ways(&report, &in_whole));
    Ok(())
}

fn parse_think_mode(s: &str) -> Result<(String, ThinkMode)> {
    match s {
        "auto" => Ok(("auto".into(), ThinkMode::Auto)),
        "off" => Ok(("off".into(), ThinkMode::Off)),
        other => {
            if let Some(n) = other.strip_prefix("adaptive:") {
                let cap: usize = n.parse().with_context(|| format!("bad --think-modes entry {s:?}"))?;
                Ok((format!("adapt{cap}"), ThinkMode::Adaptive { followup_max: cap }))
            } else {
                bail!("unknown --think-modes entry {s:?} (use auto, off, adaptive:N)")
            }
        }
    }
}

fn parse_prompt_variant(s: &str) -> Result<(&'static str, PromptOptions)> {
    match s {
        "stock" => Ok(("stock", PromptOptions::default())),
        "macos" => Ok(("macos", PromptOptions { voice: false, canvas: false, macos: true, zoom: false })),
        "voice" => Ok(("voice", PromptOptions { voice: true, canvas: false, macos: false, zoom: false })),
        "macos-voice" => Ok(("macos-voice", PromptOptions { voice: true, canvas: false, macos: true, zoom: false })),
        "stock-zoom" => Ok(("stock-zoom", PromptOptions { voice: false, canvas: false, macos: false, zoom: true })),
        "macos-zoom" => Ok(("macos-zoom", PromptOptions { voice: false, canvas: false, macos: true, zoom: true })),
        "voice-zoom" => Ok(("voice-zoom", PromptOptions { voice: true, canvas: false, macos: false, zoom: true })),
        "macos-voice-zoom" => Ok(("macos-voice-zoom", PromptOptions { voice: true, canvas: false, macos: true, zoom: true })),
        other => bail!("unknown --prompt-variants entry {other:?} (use stock, macos, voice, macos-voice, or *-zoom)"),
    }
}

/// Zero-shot A/B benchmark of bbox-headed rectangular changed-region crops, resolution scaling, thinking modes,
/// and prompt variants on a single model load. Emits per-case `CaseTrace` JSONs for `eval_report.py`.
#[allow(clippy::too_many_arguments)]
fn regions_bench(
    l: &Loaded,
    cases_dir: &Path,
    extra_cases_dir: Option<&Path>,
    pages: Option<(&Path, usize)>,
    modes_csv: &str,
    max_widths_csv: &str,
    think_modes_csv: &str,
    prompt_variants_csv: &str,
    arms_csv: Option<&str>,
    out: &Path,
    only: Option<&str>,
    base_set: Settings,
) -> Result<()> {
    ensure!(l.config.text_config.vocab_size > 200_000, "regions benchmark needs the real model: the tiny one cannot read the tokenizer's ids");
    std::fs::create_dir_all(out)?;
    let parse_mode = |m: &str| -> Result<(&'static str, Shown, PromptMode)> {
        match m {
            "local" => Ok(("local", Shown::Regions, PromptMode::RegionsLocal)),
            "abs" => Ok(("abs", Shown::RegionsAbsolute, PromptMode::RegionsAbsolute)),
            other => bail!("unknown mode {other:?} (use local, abs)"),
        }
    };
    let prompt_variants: Vec<(&'static str, PromptOptions)> = prompt_variants_csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(parse_prompt_variant)
        .collect::<Result<_>>()?;
    ensure!(!prompt_variants.is_empty(), "--prompt-variants must list at least one variant");
    let mut base_arms: Vec<(&'static str, Shown, PromptMode, usize, String, ThinkMode)> = vec![];
    if let Some(csv) = arms_csv {
        for entry in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let parts: Vec<&str> = entry.splitn(3, ':').collect();
            ensure!(parts.len() == 3, "bad --arms entry {entry:?} (use mode:max_width:think, e.g. local:1280:auto)");
            let (label, shown, pmode) = parse_mode(parts[0])?;
            let max_width: usize = parts[1].parse().with_context(|| format!("bad width in {entry:?}"))?;
            let (think_tag, think_mode) = parse_think_mode(parts[2])?;
            base_arms.push((label, shown, pmode, max_width, think_tag, think_mode));
        }
    } else {
        let mut modes = vec![];
        for m in modes_csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            modes.push(parse_mode(m)?);
        }
        let max_widths: Vec<usize> = max_widths_csv
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().with_context(|| format!("bad --max-widths entry {s:?}")))
            .collect::<Result<_>>()?;
        let think_modes: Vec<(String, ThinkMode)> = think_modes_csv
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(parse_think_mode)
            .collect::<Result<_>>()?;
        for &max_width in &max_widths {
            for (think_tag, think_mode) in &think_modes {
                for &(label, shown, pmode) in &modes {
                    base_arms.push((label, shown, pmode, max_width, think_tag.clone(), *think_mode));
                }
            }
        }
    }
    #[allow(clippy::type_complexity)]
    let mut arms: Vec<(&'static str, Shown, PromptMode, usize, String, ThinkMode, &'static str, PromptOptions)> = vec![];
    for (pv_tag, pv_opts) in &prompt_variants {
        for (label, shown, pmode, max_width, think_tag, think_mode) in &base_arms {
            arms.push((*label, *shown, *pmode, *max_width, think_tag.clone(), *think_mode, *pv_tag, *pv_opts));
        }
    }
    let cases_loaded: Vec<behave::LoadedCase> = behave::load_suite(cases_dir)?.into_iter().filter(|c| only.is_none_or(|o| c.case.name == o)).collect();
    let extra_loaded: Option<Vec<behave::LoadedCase>> = match extra_cases_dir {
        Some(edir) => Some(behave::load_suite(edir)?.into_iter().filter(|c| only.is_none_or(|o| c.case.name == o)).collect()),
        None => None,
    };
    let pages_loaded: Option<Vec<behave::LoadedCase>> = match pages {
        Some((pdir, pages_limit)) => {
            let mut v: Vec<behave::LoadedCase> = behave::load_suite(pdir)?.into_iter().filter(|c| only.is_none_or(|o| c.case.name == o)).collect();
            v.truncate(pages_limit);
            Some(v)
        }
        None => None,
    };
    let multi_prompt = prompt_variants.len() > 1 || prompt_variants[0].0 != "stock";
    let multi_arm = arms.len() > 1 || arms.first().is_some_and(|a| a.3 != 0 || a.5 != ThinkMode::Auto || multi_prompt);
    let run_one = |tag: &str, loaded: &[behave::LoadedCase], label: &str, shown: Shown, pmode: PromptMode, max_width: usize, think_tag: &str, think_mode: ThinkMode, pv_tag: &str, pv_opts: PromptOptions| -> Result<()> {
        let arm = if multi_arm {
            if multi_prompt {
                format!("{label}.w{max_width}.{think_tag}.{pv_tag}")
            } else {
                format!("{label}.w{max_width}.{think_tag}")
            }
        } else {
            label.to_string()
        };
        let trace_dir = out.join(format!("traces-{tag}-{arm}"));
        std::fs::create_dir_all(&trace_dir)?;
        println!("\n=== regions benchmark: {tag}/{arm} ({} cases, max_width={max_width}, think={think_mode:?}, prompt={pv_tag}) ===", loaded.len());
        let effort = if think_mode == ThinkMode::Off { prompt::EFFORT_OFF } else { prompt::EFFORT };
        let (system, told) = (
            prompt::tokens_with_options(&l.tok, pmode, effort, pv_opts),
            prompt::system_with_options(pmode, effort, pv_opts).len(),
        );
        let set = Settings {
            think_mode,
            silent_sentinel: base_set.silent_sentinel || pv_opts.voice,
            allow_zoom: (base_set.allow_zoom || pv_opts.zoom) && shown == Shown::Regions,
            ..base_set.clone()
        };
        let (mut rows, mut total_ok, mut total_n, mut inside_ok, mut inside_n, mut outside_ok, mut outside_n) = (vec![], 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        let (mut quiet_ok, mut quiet_n, mut quiet_chances, mut active_chances, mut still_chances) = (0usize, 0usize, vec![], vec![], vec![]);
        let (mut vit_f0_ms, mut thought_toks) = (vec![], vec![]);
        let (mut later_toks, mut later_whole, mut later_frames, mut total_s) = (0usize, 0usize, 0usize, 0.0f64);
        for raw in loaded {
            let scaled = behave::scale_case(raw, max_width)?;
            let (raw_case, raw_screens) = (&raw.case, &raw.screens);
            let (case, screens) = (&scaled.case, &scaled.screens);
            let start = Instant::now();
            let o = behave::run_loaded(behave::real(&l.model, &l.vision, l.config.image_token_id)?, l.tok.clone(), &system, set.clone(), &scaled, shown)?;
            let secs = start.elapsed().as_secs_f64();
            total_s += secs;
            let trace = behave::build_trace(&scaled, &o, &format!("{tag}/{arm}"), max_width);
            std::fs::write(trace_dir.join(format!("{}.json", case.name)), serde_json::to_string_pretty(&trace)?)?;
            std::fs::write(out.join(format!("{tag}.{}.{arm}.txt", case.name)), &o.transcript[told.min(o.transcript.len())..])?;
            let (w, h) = (screens[0].width, screens[0].height);
            let (cols, rows_g) = (w / engine::patches::UNIT, h / engine::patches::UNIT);
            let (raw_w, raw_h) = (raw_screens[0].width, raw_screens[0].height);
            let (raw_cols, raw_rows) = (raw_w / engine::patches::UNIT, raw_h / engine::patches::UNIT);
            let mut prev = &screens[0];
            let mut raw_prev = &raw_screens[0];
            let mut case_ok = 0usize;
            for (k, step) in case.steps.iter().enumerate() {
                let ans = o.answers.get(k);
                let grade = &trace.steps[k].grade;
                let right = grade.right;
                if k == 0
                    && let Some(a) = ans
                    && a.encode_s > 0.0
                    && a.zoom_calls == 0
                {
                    vit_f0_ms.push(a.encode_s * 1000.0);
                }
                if let Some(a) = ans {
                    thought_toks.push(a.thought_tokens);
                    if let Some(q) = a.quiet {
                        match step.expect {
                            behave::Expect::Quiet => quiet_chances.push(q),
                            behave::Expect::Still => still_chances.push(q),
                            _ => active_chances.push(q),
                        }
                    }
                }
                if matches!(step.expect, behave::Expect::Quiet) {
                    quiet_n += 1;
                    quiet_ok += right as usize;
                }
                // Classify inside/outside on the canonical native-resolution screens & boxes so denominators stay
                // apples-to-apples across `max_width` arms (and exclude full-screen refreshes).
                let raw_changed: Vec<usize> = if k == 0 || &raw_screens[k] == raw_prev {
                    vec![]
                } else {
                    engine::patches::distance(raw_prev, &raw_screens[k], engine::patches::UNIT)
                        .iter()
                        .enumerate()
                        .filter(|(_, d)| **d > 0.0)
                        .map(|(i, _)| i)
                        .collect()
                };
                let is_partial = matches!(
                    engine::patches::cluster_regions(&raw_changed, raw_cols, raw_rows, set.region_cfg),
                    engine::patches::RegionPlan::Crops(_)
                );
                let inside = match &raw_case.steps[k].expect {
                    behave::Expect::Click([x0, y0, x1, y1]) if is_partial => {
                        let sq = (y0 + y1) / 2 / engine::patches::UNIT * raw_cols + (x0 + x1) / 2 / engine::patches::UNIT;
                        Some(raw_changed.contains(&sq))
                    }
                    _ => None,
                };
                if k > 0 && &raw_screens[k] != raw_prev {
                    raw_prev = &raw_screens[k];
                }
                if k > 0 && &screens[k] != prev {
                    prev = &screens[k];
                    if let Some(a) = ans {
                        later_toks += a.squares;
                        later_whole += cols * rows_g;
                        later_frames += 1;
                    }
                }
                total_ok += right as usize;
                total_n += 1;
                case_ok += right as usize;
                match inside {
                    Some(true) => { inside_ok += right as usize; inside_n += 1; }
                    Some(false) => { outside_ok += right as usize; outside_n += 1; }
                    None => {}
                }
                let says = ans.map(|a| behave::brief_in(&a.text, &a.regions)).unwrap_or_default();
                let raw_ans = ans.map(|a| a.text.clone()).unwrap_or_default();
                rows.push(serde_json::json!({
                    "case": case.name, "axis": case.axis, "step": k, "expect": step.expect.line(w, h), "kind": step.expect.kind(),
                    "inside": inside, "right": right, "failure_tag": grade.failure_tag, "pixel_error": grade.pixel_error,
                    "says": says, "raw": raw_ans,
                    "squares": ans.map(|a| a.squares).unwrap_or(0),
                    "thought_tokens": ans.map(|a| a.thought_tokens).unwrap_or(0),
                    "quiet_chance": ans.and_then(|a| a.quiet),
                    "encode_s": ans.map(|a| a.encode_s).unwrap_or(0.0),
                    "read_s": ans.map(|a| a.read_s).unwrap_or(0.0),
                    "think_s": ans.map(|a| a.think_s).unwrap_or(0.0),
                    "write_s": ans.map(|a| a.write_s).unwrap_or(0.0),
                    "stopped": o.stopped,
                }));
            }
            println!("  [{tag}/{arm}] {:<32} {case_ok}/{} right ({secs:.1}s){}", case.name, case.steps.len(), o.stopped.as_ref().map(|s| format!(" STOPPED: {s}")).unwrap_or_default());
            let _ = std::io::Write::flush(&mut std::io::stdout());
            std::fs::write(out.join(format!("{tag}.{arm}.json")), serde_json::to_string_pretty(&rows)?)?;
        }
        let pct = |a: usize, b: usize| if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 };
        let tok_pct = if later_whole == 0 { 0.0 } else { 100.0 * later_toks as f64 / later_whole as f64 };
        vit_f0_ms.sort_by(f64::total_cmp);
        thought_toks.sort_unstable();
        let med_f = |v: &[f64], p: f64| if v.is_empty() { 0.0 } else { v[((v.len() - 1) as f64 * p) as usize] };
        let med_u = |v: &[usize], p: f64| if v.is_empty() { 0 } else { v[((v.len() - 1) as f64 * p) as usize] };
        let mean_f32 = |v: &[f32]| if v.is_empty() { 0.0 } else { v.iter().sum::<f32>() / v.len() as f32 };
        println!(
            "SUMMARY [{tag}/{arm}]: all {total_ok}/{total_n} ({:.1}%), inside {inside_ok}/{inside_n} ({:.1}%), outside {outside_ok}/{outside_n} ({:.1}%), quiet {quiet_ok}/{quiet_n} (p_end quiet={:.3} still={:.3} active={:.3}), vit_f0 med={:.0}ms p90={:.0}ms, think med={} p90={}, later vision {tok_pct:.1}% ({later_frames} updates), {total_s:.0}s | traces: {}",
            pct(total_ok, total_n),
            pct(inside_ok, inside_n),
            pct(outside_ok, outside_n),
            mean_f32(&quiet_chances),
            mean_f32(&still_chances),
            mean_f32(&active_chances),
            med_f(&vit_f0_ms, 0.5),
            med_f(&vit_f0_ms, 0.9),
            med_u(&thought_toks, 0.5),
            med_u(&thought_toks, 0.9),
            trace_dir.display(),
        );
        Ok(())
    };
    for (label, shown, pmode, max_width, think_tag, think_mode, pv_tag, pv_opts) in arms {
        if let Some(ref p) = pages_loaded {
            run_one("pages", p, label, shown, pmode, max_width, &think_tag, think_mode, pv_tag, pv_opts)?;
        }
        run_one("cases", &cases_loaded, label, shown, pmode, max_width, &think_tag, think_mode, pv_tag, pv_opts)?;
        if let Some(ref e) = extra_loaded {
            run_one("legacy", e, label, shown, pmode, max_width, &think_tag, think_mode, pv_tag, pv_opts)?;
        }
    }
    Ok(())
}

/// Milestone 2 live-stream stress test on the real model: feeds multi-app desktop frames + turns through `Stream<Real>`
/// with two-tier compaction enabled, verifying >= 3 compactions, flat context/latency, and cross-compaction recall.
fn compact_stress(
    l: &Loaded,
    cases_dir: &Path,
    max_width: usize,
    compact_idle: usize,
    compact_hard: usize,
    think_mode: ThinkMode,
    out: &Path,
) -> Result<()> {
    use engine::stream::{Event, Frame, FrameMode, Mind, Out, Stream};
    ensure!(l.config.text_config.vocab_size > 200_000, "compact-test needs the real model");
    std::fs::create_dir_all(out)?;
    let loaded = behave::load(cases_dir)?;
    let mut frames: Vec<Arc<Image>> = vec![];
    for (_, screens) in loaded.iter().take(8) {
        let (img, _) = screens[0].downscale_max_width(max_width, engine::patches::UNIT)?;
        frames.push(Arc::new(img));
    }
    let effort = if think_mode == ThinkMode::Off { prompt::EFFORT_OFF } else { prompt::EFFORT };
    let system = prompt::tokens_with_effort(&l.tok, PromptMode::RegionsLocal, effort);
    let mut set = Settings { frame_mode: FrameMode::Regions, max_thought: 128, think_mode, ..Settings::default() }.with_live();
    set.compact_idle_tokens = compact_idle;
    set.compact_hard_tokens = compact_hard;

    let mut stream = Stream::new(behave::real(&l.model, &l.vision, l.config.image_token_id)?, l.tok.clone(), &system, set, None)?;
    let prompts = [
        "Remember the secret project codename is FALCON-7. Briefly acknowledge and do not click anything.",
        "Describe in one short sentence what app or window is shown on the screen now. Do not click anything.",
        "Describe in one short sentence what changed on this new screen. Do not click anything.",
        "Describe in one short sentence what is shown now. Do not click anything.",
        "Describe in one short sentence what is shown now. Do not click anything.",
        "Without clicking anything, what was the secret project codename I told you at the start?",
    ];
    let mut report = vec![];
    let mut now = 0.0f64;
    for (i, prompt_text) in prompts.iter().enumerate() {
        let frame = frames[i % frames.len()].clone();
        stream.deliver(Event::Frame(Frame { at: now, image: frame }), now)?;
        now += 0.1;
        stream.deliver(Event::Typed((*prompt_text).into()), now)?;
        let t0 = Instant::now();
        let comp_before = stream.compactions;
        let tok_before = stream.mind.context_tokens();
        let mut said = String::new();
        let mut acts = 0usize;
        for _ in 0..4000 {
            let (worked, outs) = stream.step(now)?;
            for o in outs {
                match o {
                    Out::Say(s) => said.push_str(&s),
                    Out::Act { id, .. } => {
                        acts += 1;
                        stream.deliver(Event::Performed { id, at: now + 0.05 }, now + 0.05)?;
                    }
                    _ => {}
                }
            }
            if !worked {
                break;
            }
            now += 0.05;
        }
        let secs = t0.elapsed().as_secs_f64();
        let tok_after = stream.mind.context_tokens();
        let comp_after = stream.compactions;
        println!(
            "  [compact-test turn {i}] {secs:.2}s | tokens {tok_before} -> {tok_after} | compactions {comp_before} -> {comp_after} | acts={acts} | says: {:?}",
            said.trim()
        );
        report.push(serde_json::json!({
            "turn": i, "secs": secs, "tokens_before": tok_before, "tokens_after": tok_after,
            "compactions_before": comp_before, "compactions_after": comp_after, "acts": acts, "said": said.trim(),
        }));
    }
    let final_said = report.last().and_then(|r| r["said"].as_str()).unwrap_or("");
    let recalled = final_said.to_ascii_uppercase().contains("FALCON-7");
    println!(
        "SUMMARY [compact-test]: compactions={}, final_tokens={}, recalled_FALCON-7={}",
        stream.compactions,
        stream.mind.context_tokens(),
        recalled
    );
    std::fs::write(out.join("compact-stress.json"), serde_json::to_string_pretty(&report)?)?;
    Ok(())
}

// ---------------------------------------------------------------- pieces

/// A case played through with a stand-in that answers as the case expects: what the engine gives the model at each
/// moment is in the outcome's answers.
fn played(tok: &Arc<Tokenizer>, system: &[u32], case: &behave::Case, screens: &[Arc<Image>], shown: Shown) -> Result<behave::Outcome> {
    let mind = Scripted::new(tok.clone(), behave::knows(case, screens), Speeds::TARGET, Box::new(|_| {}))?;
    let o = behave::run(mind, tok.clone(), system, Settings::default(), case, screens, shown)?;
    ensure!(o.stopped.is_none(), "{} ({shown:?}) stopped early: {}", case.name, o.stopped.clone().unwrap_or_default());
    Ok(o)
}

/// What the model is given, in the pieces the engine reads it in: a run of text, or a picture after the encoder.
enum Own {
    Text(Vec<u32>),
    Image(Encoded),
}

impl Own {
    fn piece(&self) -> Piece<'_> {
        match self {
            Own::Text(t) => Piece::Text(t),
            Own::Image(e) => Piece::Image(e),
        }
    }
}

/// A moment's items as the engine's own pieces: each picture encoded as the loop encodes it, the text between as one
/// run.
fn pieces_of(l: &Loaded, session: &Session, items: &[Item], screens: &[Arc<Image>]) -> Result<Vec<Own>> {
    let (mut out, mut ids) = (vec![], vec![]);
    for item in items {
        match item {
            Item::Token(t) => ids.push(*t),
            Item::Picture { screen, squares } => {
                if !ids.is_empty() {
                    out.push(Own::Text(fold(std::mem::take(&mut ids), &l.config)));
                }
                out.push(Own::Image(session.encode_image(&screens[*screen], Some(squares))?));
            }
            Item::Crop { screen, cols, rows } => {
                if !ids.is_empty() {
                    out.push(Own::Text(fold(std::mem::take(&mut ids), &l.config)));
                }
                let crop = screens[*screen].crop(cols.clone(), rows.clone(), engine::patches::UNIT)?;
                out.push(Own::Image(session.encode_image(&crop, None)?));
            }
            Item::Zoom { image, .. } => {
                if !ids.is_empty() {
                    out.push(Own::Text(fold(std::mem::take(&mut ids), &l.config)));
                }
                out.push(Own::Image(session.encode_image(image, None)?));
            }
        }
    }
    if !ids.is_empty() {
        out.push(Own::Text(fold(ids, &l.config)));
    }
    Ok(out)
}

// ---------------------------------------------------------------- where

/// The three most likely next tokens with their chances.
fn likeliest(tok: &Tokenizer, scores: &Tensor) -> Result<String> {
    let s: Vec<f32> = scores.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let best = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total: f32 = s.iter().map(|v| (v - best).exp()).sum();
    let mut order: Vec<usize> = (0..s.len()).collect();
    order.sort_by(|a, b| s[*b].total_cmp(&s[*a]));
    Ok(order[..3].iter().map(|&i| format!("{:?} {:.3}", tok.decode(&[i as u32]), (s[i] - best).exp() / total)).collect::<Vec<_>>().join(", "))
}

/// Only the last places of everything in a trace: what the layers are compared at, and a tenth of the memory.
fn ends(trace: Trace, places: usize) -> Result<Trace> {
    trace.into_iter().map(|(name, v)| { let n = v.dim(0)?.min(places); Ok((name, v.narrow(0, v.dim(0)? - n, n)?.copy()?)) }).collect()
}

/// For each named moment of the cases: the engine and the official code given the same, compared four ways, to find
/// where they part.
///
/// 1. What they are given: the pictures' values are each code's own, from its own encoder.
/// 2. The next token: the engine reading at once and in pieces, and reading the official code's values in place of
///    its own, beside the official code at once, in pieces, and given the engine's pictures.
/// 3. Layer by layer, at the last places.
/// 4. Each of the engine's layers by itself, on what the official layer before it made.
///
/// `gold` is the folder `reference/where.py` wrote: one file for each moment.
fn parted(l: &Loaded, cases: &Path, gold: &Path, moments: &str) -> Result<()> {
    let (cpu, system, image_token) = (Device::Cpu, prompt::tokens(&l.tok), l.config.image_token_id);
    let all = behave::load(cases)?;
    let m = &l.model;
    for name in moments.split(',').filter(|n| !n.is_empty()) {
        let mut ends_of = name.rsplitn(3, '.');
        let (step, way, case) = (ends_of.next().context("a moment is NAME.WAY.STEP")?, ends_of.next().context("a moment is NAME.WAY.STEP")?, ends_of.next().context("a moment is NAME.WAY.STEP")?);
        let (case, screens) = all.iter().find(|(c, _)| c.name == case).with_context(|| format!("there is no case {case}"))?;
        let shown = match way {
            "whole" => Shown::Whole,
            "squares" => Shown::Squares,
            other => bail!("a moment is NAME.WAY.STEP, and the way is whole or squares, not {other}"),
        };
        let played = played(&l.tok, &system, case, screens, shown)?;
        let before = &played.answers.get(step.parse::<usize>()?).with_context(|| format!("{name}: the case has no such moment"))?.before;
        let gold = candle_core::safetensors::load(gold.join(format!("{name}.safetensors")), &cpu)?;
        let want = |key: &str| gold.get(key).with_context(|| format!("the answer key has no {key}"));
        let fresh = || Session::new(l.model.clone(), Some(l.vision.clone()), image_token, 0);
        let own = pieces_of(l, &fresh()?, before, screens)?;
        let pieces: Vec<Piece> = own.iter().map(Own::piece).collect();
        let laid = fresh()?.laid(&pieces)?.context("the moment is empty")?;
        let (x, ids, pos) = (laid.x, laid.ids, laid.pos);
        let t = ids.len();
        println!("\n=== {name}: {t} tokens in {} pieces", own.len());

        // 1. What they are given.
        let theirs = want("x")?.to_device(&l.device)?.to_dtype(x.dtype())?;
        ensure!(theirs.dims() == x.dims(), "{name}: the official code was given {:?} and the engine {:?}", theirs.dims(), x.dims());
        let rows = |t: &Tensor, which: &[u32]| -> Result<Tensor> { Ok(t.index_select(&Tensor::new(which, &l.device)?, 0)?) };
        let text: Vec<u32> = (0..t as u32).filter(|&i| ids[i as usize] != image_token).collect();
        println!("{:<44} {:.1e}", "given: the text's values, distance", off(&rows(&x, &text)?, &rows(&theirs, &text)?)?);
        let (mut at, mut picture) = (0, 0);
        while at < t {
            let run = ids[at..].iter().take_while(|&&i| i == image_token).count();
            if run > 0 {
                println!("{:<44} {:.1e}", format!("given: picture {picture}, {run} squares, distance"), off(&x.narrow(0, at, run)?, &theirs.narrow(0, at, run)?)?);
                picture += 1;
            }
            at += run.max(1);
        }

        // 2. The next token, and 3. the layers, for each way of reading.
        let last = |h: &Tensor| -> Result<Tensor> { Ok(m.logits(&h.narrow(0, t - 1, 1)?)?.squeeze(0)?.to_dtype(DType::F32)?) };
        let mut once = Trace::new();
        let mut session = fresh()?;
        session.add_traced(&pieces, Some(&mut once))?;
        let (once, once_scores) = (ends(once, 8)?, session.logits()?);
        let (mut session, mut in_pieces) = (fresh()?, Trace::new());
        for (n, piece) in pieces.iter().enumerate() {
            let piece = match piece {
                Piece::Text(t) => Piece::Text(t),
                Piece::Image(e) => Piece::Image(e),
            };
            session.add_traced(&[piece], if n + 1 == pieces.len() { Some(&mut in_pieces) } else { None })?;
        }
        let (in_pieces, pieces_scores) = (ends(in_pieces, 8)?, session.logits()?);
        drop(session);
        let mut given_x = Trace::new();
        let given_scores = last(&m.read(&theirs, &ids, &pos, &mut m.start()?, Some(&mut given_x))?)?;
        let given_x = ends(given_x, 8)?;
        let whole: Trace = gold.iter().filter_map(|(k, v)| Some((k.strip_prefix("whole.")?.to_string(), v.clone()))).collect();
        let mut alone = Trace::new();
        m.read_alone(&theirs, &ids, &pos, &mut m.start()?, &whole, &mut alone)?;
        let alone = ends(alone, 8)?;

        let official = want("last")?;
        println!("\n{:<44} {:<62} scores, distance from the official code at once", "the next token", "the three most likely, with their chances");
        let line = |who: &str, scores: &Tensor| -> Result<()> {
            println!("{who:<44} {:<62} {:.1e}", likeliest(&l.tok, scores)?, off(scores, official)?);
            Ok(())
        };
        line("the official code, at once", official)?;
        line("the official code, in pieces", want("pieces_last")?)?;
        line("the official code, the engine's pictures", want("pictures_last")?)?;
        line("the engine, at once", &once_scores)?;
        line("the engine, in pieces", &pieces_scores)?;
        line("the engine, at once, official values given", &given_scores)?;

        println!("\nThe largest distance in each layer from the official code at once, at the last places:");
        show("the engine, at once", by_layer(&gold, &|k| once.get(k).cloned())?);
        show("the engine, in pieces", by_layer(&gold, &|k| in_pieces.get(k).cloned())?);
        show("the engine, at once, official values given", by_layer(&gold, &|k| given_x.get(k).cloned())?);
        show("the official code, in pieces", by_layer(&gold, &|k| gold.get(&format!("pieces.{k}")).cloned())?);
        show("the engine, each layer on official inputs", by_layer(&gold, &|k| alone.get(k).cloned())?);
    }
    println!("\nHow to read it. One moment's next token is one draw: which reading agrees with which is decided over all the");
    println!("moments, in the table `reference/where.py` printed. Here the layers count. A layer that is a mistake stands out in");
    println!("the last line, each layer on official inputs. Rounding shows as the lines above it growing from layer to layer");
    println!("while the last stays small and flat. The official code in pieces is how far that code is from itself, but it is");
    println!("the same code twice, so another correct code may be a few times further off than that without a mistake.");
    Ok(())
}

// ---------------------------------------------------------------- export

/// Writes what the model is given at every moment of every case, for training and scoring outside the engine: the
/// stream exactly as the loop makes it, with the right answer standing at every earlier moment. Each moment is a list
/// of pieces in order, each with the position it starts at:
///
///   {"t": [ids], "at": 12}                  text
///   {"p": 1, "s": [40, 41], "at": 300}      squares of the case's screen 1, counted row by row; null for all of them
///   {"thought": 0}                          where the model's own thought at moment 0 stood, and still stands
///
/// A thought is the model's own, so none is written here: whoever uses the file puts the thought in and moves
/// everything after it along by its length. Nothing here needs the model. With `--values N` the model is loaded too,
/// and for the first N cases the engine's own picture values and next-token scores at each moment are written beside
/// the file, as the answer key for other code that reads the same pieces.
#[allow(clippy::too_many_arguments)]
fn export(
    model: &Path,
    adapter: Option<&Path>,
    cases: &Path,
    out: &Path,
    values: usize,
    device: &str,
    dtype: &str,
    load_opts: LoadOptions,
    mode: &str,
    max_width: usize,
    think_str: &str,
    prompt_variant: &str,
) -> Result<()> {
    use serde_json::json;
    let config = Config::load(model)?;
    let tok = Arc::new(load_tokenizer(model)?);
    let loaded = if values > 0 { Some(load(model, adapter, device, dtype, load_opts)?) } else { None };
    let image_token = config.image_token_id;
    let close_id = tok.control("</think>")?;
    let end_id = tok.control("<|im_end|>")?;
    let (_, think_mode) = parse_think_mode(think_str)?;
    let (_, pv_opts) = parse_prompt_variant(prompt_variant)?;
    let effort = if think_mode == ThinkMode::Off { prompt::EFFORT_OFF } else { prompt::EFFORT };
    let is_regions = match mode {
        "squares" => false,
        "regions" => true,
        other => bail!("unknown export --mode {other:?} (use squares or regions)"),
    };
    let system = if is_regions {
        prompt::tokens_with_options(&tok, PromptMode::RegionsLocal, effort, pv_opts)
    } else {
        prompt::tokens_with_options(&tok, PromptMode::Squares, effort, pv_opts)
    };
    let set = Settings { think_mode, allow_zoom: pv_opts.zoom && is_regions, ..Settings::default() };
    let zoom_dir = out.parent().unwrap_or_else(|| Path::new(".")).join("zoom_crops");
    if zoom_dir.exists() {
        let _ = std::fs::remove_dir_all(&zoom_dir);
    }

    let (mut all, mut key, mut moments) = (vec![], HashMap::new(), 0usize);
    for (n, raw) in behave::load_suite(cases)?.into_iter().enumerate() {
        let scaled = behave::scale_case(&raw, max_width)?;
        let (case, screens) = (&scaled.case, &scaled.screens);
        let (width, height) = (screens[0].width, screens[0].height);
        let (rows, cols) = (height / engine::patches::UNIT, width / engine::patches::UNIT);
        // Match `behave::run_inner`'s screen indexing: step screens first, then `pre_frames` groups in order.
        let mut screen_names: Vec<String> = case.steps.iter().map(|s| s.screen.clone()).collect();
        let mut all_screens: Vec<Arc<Image>> = screens.clone();
        for (step, group) in case.steps.iter().zip(&scaled.pre_frames) {
            screen_names.extend(step.pre_frames.iter().cloned());
            all_screens.extend(group.iter().cloned());
        }
        let mut one = json!({
            "name": case.name,
            "axis": case.axis,
            "tags": case.tags,
            "task": case.task,
            "width": width,
            "height": height,
            "max_width": max_width,
            "screens": screen_names,
        });
        let ways: Vec<(&str, behave::Outcome)> = if is_regions {
            let instant_close: engine::standin::Script = Box::new(|ctx: &str| {
                if ctx.ends_with("<|im_start|>assistant\n<think></think>") {
                    "<|im_end|>".into()
                } else {
                    "</think><|im_end|>".into()
                }
            });
            let mind = Scripted::new(tok.clone(), instant_close, Speeds::TARGET, Box::new(|_| {}))?;
            let o = behave::run_loaded(mind, tok.clone(), &system, set.clone(), &scaled, Shown::Regions)?;
            ensure!(o.stopped.is_none(), "{} (regions) stopped early: {}", case.name, o.stopped.clone().unwrap_or_default());
            vec![("regions", o)]
        } else {
            vec![
                ("whole", played(&tok, &system, case, screens, Shown::Whole)?),
                ("squares", played(&tok, &system, case, screens, Shown::Squares)?),
            ]
        };
        // Whether the place to click is in the squares/crops the engine gave last, where those were not a whole screen.
        let inside_src = if is_regions { &ways[0].1 } else { &ways[1].1 };
        let inside: Vec<Option<bool>> = inside_src.answers.iter().zip(&case.steps).map(|(answer, step)| {
            let newest = answer.before.iter().rev().find_map(|i| match i {
                Item::Picture { squares, .. } => Some((squares.clone(), squares.len() < rows * cols)),
                Item::Crop { cols: c, rows: r, .. } => {
                    let sq: Vec<usize> = r.clone().flat_map(|ry| c.clone().map(move |cx| ry * cols + cx)).collect();
                    Some((sq, true))
                }
                _ => None,
            });
            match (&step.expect, newest) {
                (behave::Expect::Click([x0, y0, x1, y1]), Some((squares, true))) => {
                    Some(squares.contains(&((y0 + y1) / 2 / engine::patches::UNIT * cols + (x0 + x1) / 2 / engine::patches::UNIT)))
                }
                _ => None,
            }
        }).collect();
        for (way, o) in &ways {
            let mut list = vec![];
            for (k, (answer, step)) in o.answers.iter().zip(&case.steps).enumerate() {
                let (before, laid) = (&answer.before, behave::lay(&answer.before, image_token, rows, cols));
                let already_closed = before.last() == Some(&Item::Token(close_id));
                // An earlier turn that is still there: what the model had then is how this begins.
                let thoughts: Vec<(usize, usize)> = if is_regions {
                    vec![]
                } else {
                    (0..k).filter(|&j| before.starts_with(&o.answers[j].before)).map(|j| (o.answers[j].before.len(), j)).collect()
                };
                let (mut pieces, mut text) = (vec![], (vec![], 0));
                for (i, item) in before.iter().enumerate() {
                    let thought = thoughts.iter().find(|t| t.0 == i);
                    if (thought.is_some() || matches!(item, Item::Picture { .. } | Item::Crop { .. } | Item::Zoom { .. })) && !text.0.is_empty() {
                        pieces.push(json!({ "t": std::mem::take(&mut text.0), "at": text.1 }));
                    }
                    if let Some((_, j)) = thought {
                        pieces.push(json!({ "thought": j }));
                    }
                    match item {
                        Item::Token(t) => {
                            if text.0.is_empty() {
                                text.1 = laid.starts[i];
                            }
                            text.0.push(*t);
                        }
                        Item::Picture { screen, squares } => {
                            let some = if squares.len() == rows * cols { json!(null) } else { json!(squares) };
                            pieces.push(json!({ "p": screen, "s": some, "at": laid.starts[i] }));
                        }
                        Item::Crop { screen, cols: c, rows: r } => {
                            let u = engine::patches::UNIT;
                            pieces.push(json!({
                                "p": screen,
                                "rect": [c.start * u, r.start * u, c.end * u, r.end * u],
                                "at": laid.starts[i],
                            }));
                        }
                        Item::Zoom { image, cols: cc, rows: cr } => {
                            std::fs::create_dir_all(&zoom_dir)?;
                            let rel = format!("zoom_crops/{}_{}_{}.png", case.name, k, i);
                            let full_p = out.parent().unwrap_or_else(|| Path::new(".")).join(&rel);
                            engine::recorder::save_png(&full_p, image)?;
                            pieces.push(json!({
                                "zoom_png": rel,
                                "cols": cc,
                                "rows": cr,
                                "at": laid.starts[i],
                            }));
                        }
                    }
                }
                if !text.0.is_empty() {
                    pieces.push(json!({ "t": text.0, "at": text.1 }));
                }
                let right_tokens = step.expect.tokens_in(&tok, width, height, &answer.regions, is_regions);
                let regions_json: Vec<Option<[u16; 4]>> = answer.regions.iter().map(|r| r.map(|x| x.box_1000)).collect();
                list.push(json!({
                    "step": k,
                    "expect": step.expect,
                    "kind": step.expect.kind(),
                    "inside": inside[k],
                    "already_closed": already_closed,
                    "regions": regions_json,
                    "refuse_action": step.refuse_action,
                    "right": right_tokens,
                    "pieces": pieces,
                    "next": laid.next,
                }));
                moments += 1;
                if let Some(l) = loaded.as_ref().filter(|_| n < values) {
                    let mut session = Session::new(l.model.clone(), Some(l.vision.clone()), image_token, 0)?;
                    let (own, mut pictures) = (pieces_of(l, &session, before, &all_screens)?, 0);
                    for piece in &own {
                        if let Own::Image(picture) = piece {
                            key.insert(format!("{}.{way}.{k}.picture.{pictures}", case.name), picture.tokens.to_dtype(DType::F32)?.to_device(&Device::Cpu)?);
                            pictures += 1;
                        }
                        session.add(&[piece.piece()])?;
                    }
                    key.insert(format!("{}.{way}.{k}.scores", case.name), session.logits()?.to_device(&Device::Cpu)?);
                    let mut session = Session::new(l.model.clone(), Some(l.vision.clone()), image_token, 0)?;
                    session.add(&own.iter().map(Own::piece).collect::<Vec<_>>())?;
                    key.insert(format!("{}.{way}.{k}.once", case.name), session.logits()?.to_device(&Device::Cpu)?);
                }
            }
            one[*way] = json!(list);
        }
        all.push(one);
    }
    let marks = json!({
        "image": image_token,
        "close": close_id,
        "end": end_id,
        "unit": engine::patches::UNIT,
        "longest": behave::LONGEST,
        "max_thought": Settings::default().max_thought,
        "mode": mode,
        "max_width": max_width,
        "think": think_str,
        "prompt_variant": prompt_variant,
    });
    std::fs::write(out, serde_json::to_string(&json!({ "marks": marks, "cases": all }))?)?;
    println!("{} cases, {} moments ({mode}) -> {}", all.len(), if is_regions { moments } else { moments / 2 }, out.display());
    if !key.is_empty() {
        let beside = out.with_extension("values.safetensors");
        candle_core::safetensors::save(&key, &beside)?;
        println!("the engine's values for the first {values} cases -> {}", beside.display());
    }
    Ok(())
}

// ---------------------------------------------------------------- rollout (GRPO group sampler)

/// Fast KV-prefix-cached group rollout sampler for Verifiable GRPO (`real rollout`).
///
/// Prefills each exported `regions` moment ONCE into a `Session`, saves it via `set_base()`, and samples
/// `group` independent completions (`Pick::Random`) via `restart()` + `reseed()`, reusing the encoded ViT
/// features and prefilled KV/DeltaNet state across all `group` rollouts. Writes crash-safe atomic JSON.
#[allow(clippy::too_many_arguments)]
fn rollout(
    l: &Loaded,
    adapter_path: Option<&Path>,
    samples_path: &Path,
    screens_dir: &Path,
    out_path: &Path,
    group: usize,
    temperature: f32,
    top_p: f32,
    max_tokens: usize,
    max_thought: usize,
    seed: u64,
    offset: usize,
    limit: Option<usize>,
    only_last: bool,
) -> Result<()> {
    use serde_json::Value;
    ensure!(group >= 1, "--group must be >= 1");
    ensure!(temperature > 0.0, "--temperature must be > 0");
    ensure!(max_tokens >= 8, "--max-tokens must be >= 8");

    let doc: Value = serde_json::from_str(&std::fs::read_to_string(samples_path)?)?;
    let unit = doc["marks"]["unit"].as_u64().context("missing marks.unit")? as usize;
    let max_width = doc["marks"]["max_width"].as_u64().unwrap_or(0) as usize;
    let image_token = l.config.image_token_id;
    let close_id = l.tok.control("</think>")?;
    let end_id = l.tok.control("<|im_end|>")?;
    let vocab = l.config.text_config.vocab_size as u32;
    let fold_id = |t: u32| if t < vocab { t } else { 2 + t % (vocab - 100) };
    let close_folded = fold_id(close_id);
    let end_folded = fold_id(end_id);
    let adapter_str = adapter_path.map(|p| p.display().to_string()).unwrap_or_default();
    let samples_str = samples_path.display().to_string();

    let cases = doc["cases"].as_array().context("missing cases array")?;
    let slice_end = limit.map_or(cases.len(), |lim| (offset + lim).min(cases.len()));
    ensure!(offset <= cases.len(), "--offset {offset} > cases {}", cases.len());

    // Resume from any existing partial rollout file after verifying header/config compatibility.
    let mut rows: Vec<Value> = vec![];
    let mut done: std::collections::HashSet<(String, usize)> = std::collections::HashSet::new();
    if out_path.exists() {
        let prev: Value = serde_json::from_str(&std::fs::read_to_string(out_path)?)
            .with_context(|| format!("failed to parse existing rollout file {}; remove or rename it to start fresh", out_path.display()))?;
        ensure!(
            prev["samples"].as_str() == Some(samples_str.as_str())
                && prev["adapter"].as_str().unwrap_or("") == adapter_str
                && prev["group"].as_u64() == Some(group as u64)
                && prev["max_tokens"].as_u64() == Some(max_tokens as u64)
                && prev["max_thought"].as_u64() == Some(max_thought as u64)
                && prev["seed"].as_u64() == Some(seed)
                && prev["temperature"].as_f64().is_some_and(|v| (v - temperature as f64).abs() < 1e-4)
                && prev["top_p"].as_f64().is_some_and(|v| (v - top_p as f64).abs() < 1e-4),
            "existing rollout file {} was created with a different adapter or sampling config; delete or rename it first",
            out_path.display()
        );
        if let Some(arr) = prev["rollouts"].as_array() {
            for item in arr {
                if let (Some(cn), Some(st)) = (item["case"].as_str(), item["step"].as_u64()) {
                    done.insert((cn.to_string(), st as usize));
                    rows.push(item.clone());
                }
            }
        }
    }

    let write_atomic = |rows: &[Value]| -> Result<()> {
        let payload = serde_json::json!({
            "samples": samples_str,
            "adapter": adapter_str,
            "group": group,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "max_thought": max_thought,
            "seed": seed,
            "rollouts": rows,
        });
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = out_path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string(&payload)?)?;
        std::fs::rename(&tmp, out_path)?;
        Ok(())
    };

    // Allocate ONE reusable Session with an 8,192-token KV slab (saves ~3 GB cudaMalloc per moment
    // and preserves CudaDecodePlan across every moment): `base` holds the clean empty state,
    // and each moment's prefilled prefix is cached in a snapshot slot for all `group` rollouts.
    let rollout_cap = if l.config.text_config.vocab_size > 10_000 { 8_192 } else { 4_096 };
    let mut session = Session::new_with_cap(l.model.clone(), Some(l.vision.clone()), image_token, 1, rollout_cap)?;
    session.set_base()?;

    let start = Instant::now();
    let mut generated_tokens = 0usize;
    let mut moments_done = 0usize;
    let pick = Pick::Random { temperature, top_p };

    for (c_idx, case) in cases[offset..slice_end].iter().enumerate() {
        let cname = case["name"].as_str().context("missing case.name")?;
        let way = if case.get("regions").is_some() { "regions" } else { "squares" };
        let moments = case[way].as_array().context("missing moments array")?;
        let screen_names: Vec<&str> = case["screens"]
            .as_array()
            .context("missing case.screens")?
            .iter()
            .map(|v| v.as_str().context("screen name must be string"))
            .collect::<Result<_>>()?;

        // Lazily load & scale screens only if at least one moment in this case is pending.
        let mut target_indices: Vec<usize> = if only_last {
            vec![moments.len().saturating_sub(1)]
        } else {
            (0..moments.len()).collect()
        };
        target_indices.retain(|&m_idx| {
            let st = moments[m_idx]["step"].as_u64().unwrap_or(m_idx as u64) as usize;
            let kind = moments[m_idx]["kind"].as_str().unwrap_or("");
            kind != "keep quiet" && kind != "no action" && !done.contains(&(cname.to_string(), st))
        });
        if target_indices.is_empty() {
            continue;
        }

        let mut loaded_screens: Vec<Image> = Vec::with_capacity(screen_names.len());
        for sn in &screen_names {
            let raw = engine::recorder::decode_png(&std::fs::read(screens_dir.join(sn))?)?;
            let cap_w = if max_width > 0 { max_width } else { raw.width };
            let (scaled, _) = raw.downscale_max_width(cap_w, unit)?;
            loaded_screens.push(scaled);
        }

        for m_idx in target_indices {
            let moment = &moments[m_idx];
            let step_id = moment["step"].as_u64().unwrap_or(m_idx as u64) as usize;
            let already_closed = moment["already_closed"].as_bool().unwrap_or(false);
            let pieces = moment["pieces"].as_array().context("missing moment.pieces")?;

            // Reset to empty base state (preserving CudaDecodePlan) and prefill this moment ONCE.
            session.restart()?;
            for p in pieces {
                if let Some(toks) = p.get("t").and_then(Value::as_array) {
                    let ids: Vec<u32> = toks.iter().map(|v| fold_id(v.as_u64().unwrap_or(0) as u32)).collect();
                    session.add_text(&ids)?;
                } else if let Some(s_idx) = p.get("p").and_then(Value::as_u64) {
                    let img = &loaded_screens[s_idx as usize];
                    let enc = if let Some(rect) = p.get("rect").and_then(Value::as_array) {
                        let x0 = rect[0].as_u64().unwrap_or(0) as usize / unit;
                        let y0 = rect[1].as_u64().unwrap_or(0) as usize / unit;
                        let x1 = rect[2].as_u64().unwrap_or(0) as usize / unit;
                        let y1 = rect[3].as_u64().unwrap_or(0) as usize / unit;
                        let crop = img.crop(x0..x1, y0..y1, unit)?;
                        session.encode_image(&crop, None)?
                    } else if let Some(sq) = p.get("s").and_then(Value::as_array) {
                        let squares: Vec<usize> = sq.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
                        session.encode_image(img, Some(&squares))?
                    } else {
                        session.encode_image(img, None)?
                    };
                    session.add(&[Piece::Image(&enc)])?;
                }
            }
            // Snapshot prefilled KV + Gated DeltaNet state once for all `group` rollouts.
            let prefix_snap = session.snapshot();

            let mut completions: Vec<Value> = Vec::with_capacity(group);
            for g in 0..group {
                if g > 0 {
                    session.rollback(prefix_snap)?;
                }
                let r_seed = seed
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (((offset + c_idx) as u64) << 24)
                    ^ ((step_id as u64) << 8)
                    ^ (g as u64).wrapping_add(1);
                session.reseed(r_seed);

                let mut toks: Vec<u32> = Vec::with_capacity(max_tokens);
                let mut old_logprobs: Vec<f32> = Vec::with_capacity(max_tokens);
                let mut forced_close_idx: Option<usize> = None;
                let mut in_thought = !already_closed;
                let mut thought_toks = 0usize;
                let mut hit_end = false;

                for _ in 0..max_tokens {
                    if in_thought && thought_toks >= max_thought {
                        // Force-close runaway `<think>` so the model still emits its tool call within budget.
                        forced_close_idx = Some(toks.len());
                        session.add_text(&[close_folded])?;
                        toks.push(close_folded);
                        old_logprobs.push(0.0);
                        in_thought = false;
                        continue;
                    }
                    let (t, lp) = session.write_with_logprob(pick)?;
                    toks.push(t);
                    old_logprobs.push(lp);
                    generated_tokens += 1;
                    if t == end_folded {
                        hit_end = true;
                        break;
                    }
                    if in_thought {
                        if t == close_folded {
                            in_thought = false;
                        } else {
                            thought_toks += 1;
                        }
                    }
                }
                let decoded = l.tok.decode(&toks);
                completions.push(serde_json::json!({
                    "tokens": toks,
                    "old_logprobs": old_logprobs,
                    "forced_close_idx": forced_close_idx,
                    "text": decoded,
                    "thought_tokens": thought_toks,
                    "finished": hit_end,
                }));
            }

            rows.push(serde_json::json!({
                "case": cname,
                "step": step_id,
                "completions": completions,
            }));
            done.insert((cname.to_string(), step_id));
            moments_done += 1;
            if moments_done.is_multiple_of(20) {
                write_atomic(&rows)?;
                let dt = start.elapsed().as_secs_f64().max(0.001);
                println!(
                    "rollout: {moments_done} moments ({} completions), {generated_tokens} tok in {dt:.0}s ({:.1} tok/s)",
                    moments_done * group,
                    generated_tokens as f64 / dt,
                );
            }
        }
    }
    write_atomic(&rows)?;
    let dt = start.elapsed().as_secs_f64().max(0.001);
    println!(
        "rollout done: {moments_done} new moments (total {}), {generated_tokens} tok in {dt:.1}s ({:.1} tok/s) -> {}",
        rows.len(),
        generated_tokens as f64 / dt,
        out_path.display(),
    );
    Ok(())
}

// ---------------------------------------------------------------- judge

/// Says which answers written outside the engine are right, by the same rule as the behaviour check. The answers are
/// token ids, one thought and one answer for a moment of the exported cases. With `--out`, the same answers are
/// written again with what each says and whether it is right.
fn judge(model: &Path, samples: &Path, answers: &Path, out: Option<&Path>) -> Result<()> {
    let tok = load_tokenizer(model)?;
    let read = |path: &Path| -> Result<serde_json::Value> { Ok(serde_json::from_str(&std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?)?) };
    let (samples, mut answers) = (read(samples)?, read(answers)?);
    let ids = |v: &serde_json::Value| -> Vec<u32> { v.as_array().map(|a| a.iter().filter_map(|t| t.as_u64()).map(|t| t as u32).collect()).unwrap_or_default() };
    // What is right at each moment, by case and step.
    let mut moments = HashMap::new();
    for case in samples["cases"].as_array().context("the samples have no cases")? {
        for m in case["squares"].as_array().context("a case has no moments")? {
            let expect: behave::Expect = serde_json::from_value(m["expect"].clone())?;
            moments.insert((case["name"].as_str().unwrap_or("").to_string(), m["step"].as_u64().unwrap_or(0)), (expect, m["inside"].as_bool(), case["width"].as_u64().unwrap_or(0) as usize, case["height"].as_u64().unwrap_or(0) as usize));
        }
    }
    // Rows of the summary: right and asked, in the order first met.
    let mut rows: Vec<(String, usize, usize)> = vec![];
    let mut count = |row: &str, right: bool| match rows.iter_mut().find(|r| r.0 == row) {
        Some(r) => (r.1, r.2) = (r.1 + right as usize, r.2 + 1),
        None => rows.push((row.to_string(), right as usize, 1)),
    };
    let name = answers["name"].as_str().unwrap_or("answers").to_string();
    for a in answers["answers"].as_array_mut().context("no answers")? {
        if a["answer"].is_null() {
            continue;
        }
        let key = (a["case"].as_str().unwrap_or("").to_string(), a["step"].as_u64().unwrap_or(0));
        let (expect, inside, width, height) = moments.get(&key).with_context(|| format!("{} step {} is not in the samples", key.0, key.1))?;
        let text = tok.decode(&ids(&a["answer"]));
        let right = expect.met(&text, *width, *height);
        count("every moment", right);
        count(if key.1 == 0 { "the first screen" } else { "after the first screen" }, right);
        match inside {
            Some(true) => count("clicks in the squares given last", right),
            Some(false) => count("clicks outside the squares given last", right),
            None => {}
        }
        count(&format!("{}{}", expect.kind(), if key.1 == 0 { ", first screen" } else { "" }), right);
        (a["right"], a["inside"], a["kind"]) = (right.into(), (*inside).into(), expect.kind().into());
        (a["says"], a["thinks"], a["wanted"]) = (behave::brief(&text).into(), tok.decode(&ids(&a["thought"])).into(), expect.line(*width, *height).into());
    }
    println!("{name}");
    for (row, right, asked) in &rows {
        println!("  {row:<40} {right:>4} of {asked:<4} {:>3.0}%", 100.0 * *right as f64 / *asked as f64);
    }
    if let Some(out) = out {
        std::fs::write(out, serde_json::to_string(&answers)?)?;
    }
    Ok(())
}

// ---------------------------------------------------------------- bench-kernels

/// Standalone L2-flushed synthetic-weight kernel microbenchmarks (no 70 GB checkpoint needed).
#[cfg(feature = "cuda")]
fn bench_kernels(device: &str, dtype: &str, iters: usize) -> Result<()> {
    use engine::cuda::{CudaTimer, DeviceInfo, L2Flusher};

    let (dev, dt) = place(device, dtype)?;
    let Device::Cuda(ref cuda_dev) = dev else {
        bail!("bench-kernels requires --device cuda");
    };
    ensure!(matches!(dt, DType::F32 | DType::BF16), "bench-kernels supports f32 or bf16, got {dt:?}");
    ensure!(iters > 0, "--iters must be > 0");
    let info = DeviceInfo::query(cuda_dev)?;
    let h200_bw = 4800.0_f64;
    println!(
        "GPU: {} (sm_{}{}, {} SMs, peak {:.1} GB/s) | dtype={dt:?} | iters={iters} (128 MB L2 flush between calls)",
        info.name, info.cc_major, info.cc_minor, info.sm_count, info.peak_bw_gb_s
    );
    println!(
        "  {:<36} {:>9} {:>9} {:>9} {:>10} {:>12}",
        "kernel", "us/call", "GB/s", "% peak", "H200 proj", "vs Candle"
    );

    let timer = CudaTimer::new(cuda_dev)?;
    let mut flusher = L2Flusher::new(cuda_dev, 128 * 1024 * 1024)?;
    let bw_scale = info.peak_bw_gb_s / h200_bw;
    let vit_iters = (iters / 10).clamp(5, 25);

    fn bench_median_us<T>(
        dev: &Device,
        timer: &CudaTimer,
        flusher: &mut L2Flusher,
        warmup: usize,
        n_iters: usize,
        mut f: impl FnMut() -> Result<T>,
    ) -> Result<f64> {
        for _ in 0..warmup {
            let _ = f()?;
        }
        dev.synchronize()?;
        let mut times = Vec::with_capacity(n_iters);
        for _ in 0..n_iters {
            flusher.flush()?;
            timer.record_start()?;
            let _ = f()?;
            times.push(timer.record_stop_and_ms()? * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        Ok(times[times.len() / 2])
    }

    let print_row = |label: &str, us: f64, bytes: f64, vs_candle: Option<f64>| {
        let gb_s = bytes / (us * 1e-6) / 1e9;
        let pct = 100.0 * gb_s / info.peak_bw_gb_s.max(1.0);
        let h200_us = us * bw_scale;
        match vs_candle {
            Some(x) => println!("  {:<36} {:>7.2}us {:>8.1} {:>8.1}% {:>8.2}us {:>10.2}x", label, us, gb_s, pct, h200_us, x),
            None => println!("  {:<36} {:>7.2}us {:>8.1} {:>8.1}% {:>8.2}us {:>12}", label, us, gb_s, pct, h200_us, "-"),
        }
    };

    let time_op = |flusher: &mut L2Flusher, label: &str, bytes: f64, f: &dyn Fn() -> Result<Vec<Tensor>>| -> Result<f64> {
        let us = bench_median_us(&dev, &timer, flusher, 3, vit_iters, || f())?;
        print_row(label, us, bytes, None);
        Ok(us)
    };

    for (label, rows, groups, size) in [
        ("rmsnorm StreamMix [1, 4x2048]", 1, 4, 2048),
        ("rmsnorm StreamMix [1024, 4x2048]", 1024, 4, 2048),
        ("rmsnorm Attn Q [16, 1x256]", 16, 1, 256),
        ("rmsnorm Prefill Q [16384, 1x256]", 16384, 1, 256),
    ] {
        let wide = groups * size;
        let x = Tensor::randn(0f32, 1f32, (rows, wide), &dev)?.to_dtype(dt)?;
        let scale = Tensor::ones((wide,), DType::F32, &dev)?;
        let bytes = (2 * rows * wide * dt.size_in_bytes() + wide * 4) as f64;
        let cuda_us = bench_median_us(&dev, &timer, &mut flusher, 10, iters, || engine::cuda::rmsnorm(&x, &scale, groups, 1e-6))?;
        let candle_us = bench_median_us(&dev, &timer, &mut flusher, 10, iters, || engine::nn::rmsnorm_candle(&x, &scale, groups, 1e-6))?;
        print_row(label, cuda_us, bytes, Some(candle_us / cuda_us.max(1e-6)));
    }

    // Stage P2.1: Synthetic Qwen4 ViT (1280 full screen = 3,680 patches, 27 blocks, H=16, D=72, C=1152, MLP=4304).
    let (n, heads, dim, hidden, inter) = (3680usize, 16usize, 72usize, 1152usize, 4304usize);
    let vit_x = Tensor::randn(0f32, 0.2f32, (n, hidden), &dev)?.to_dtype(dt)?;
    let ln_w = Tensor::ones((hidden,), DType::F32, &dev)?;
    let ln_b = Tensor::zeros((hidden,), DType::F32, &dev)?;
    let cos = Tensor::ones((n, 1, dim), DType::F32, &dev)?;
    let sin = Tensor::zeros((n, 1, dim), DType::F32, &dev)?;
    let qkv_w = Tensor::randn(0f32, 0.02f32, (hidden, 3 * hidden), &dev)?.to_dtype(dt)?;
    let proj_w = Tensor::randn(0f32, 0.02f32, (hidden, hidden), &dev)?.to_dtype(dt)?;
    let fc1_w = Tensor::randn(0f32, 0.02f32, (hidden, inter), &dev)?.to_dtype(dt)?;
    let fc2_w = Tensor::randn(0f32, 0.02f32, (inter, hidden), &dev)?.to_dtype(dt)?;
    let scale = (dim as f64).powf(-0.5);

    let qkv_sample = vit_x.matmul(&qkv_w)?;
    let (q_s, k_s, v_s) = engine::cuda::vit_qkv_rope_split(&qkv_sample, &cos, &sin, heads, dim)?;
    let w_sample = q_s.matmul(&k_s.transpose(1, 2)?)?;
    time_op(
        &mut flusher,
        "vit layernorm [3680, 1152]",
        (2 * n * hidden * dt.size_in_bytes() + 2 * hidden * 4) as f64,
        &|| Ok(vec![engine::cuda::layernorm(&vit_x, &ln_w, &ln_b, 1e-6)?]),
    )?;
    time_op(
        &mut flusher,
        "vit qkv_rope_split [3680, 3x16x72]",
        (2 * n * 3 * hidden * dt.size_in_bytes() + 2 * n * dim * 4) as f64,
        &|| {
            let (q, k, v) = engine::cuda::vit_qkv_rope_split(&qkv_sample, &cos, &sin, heads, dim)?;
            Ok(vec![q, k, v])
        },
    )?;
    if dt == DType::BF16 {
        time_op(
            &mut flusher,
            "vit flash_attn_bf16 [16, 3680, 72]",
            (4 * heads * n * dim * dt.size_in_bytes()) as f64,
            &|| Ok(vec![engine::cuda::vit_flash_attn_bf16(&q_s, &k_s, &v_s, scale)?]),
        )?;
    }
    time_op(
        &mut flusher,
        "vit softmax_scale [16x3680, 3680]",
        (2 * heads * n * n * dt.size_in_bytes()) as f64,
        &|| {
            engine::cuda::softmax_scale_inplace(&w_sample, scale)?;
            Ok(vec![])
        },
    )?;
    time_op(
        &mut flusher,
        "vit heads_to_tokens [16, 3680, 72]",
        (2 * heads * n * dim * dt.size_in_bytes()) as f64,
        &|| Ok(vec![engine::cuda::vit_heads_to_tokens(&q_s)?]),
    )?;

    // Compare 1 full ViT block (scaled x27 for full 1280 encode): CUDA FlashAttn/batched path vs Candle 1-head loop.
    let run_vit_block_cuda = || -> Result<Tensor> {
        let h = engine::cuda::layernorm(&vit_x, &ln_w, &ln_b, 1e-6)?;
        let qkv = h.matmul(&qkv_w)?;
        let (q, k, v) = engine::cuda::vit_qkv_rope_split(&qkv, &cos, &sin, heads, dim)?;
        let attn = if dt == DType::BF16 {
            engine::cuda::vit_flash_attn_bf16(&q, &k, &v, scale)?
        } else {
            let w = q.matmul(&k.transpose(1, 2)?)?;
            engine::cuda::softmax_scale_inplace(&w, scale)?;
            let y = w.matmul(&v)?;
            engine::cuda::vit_heads_to_tokens(&y)?
        };
        let x1 = (&vit_x + attn.matmul(&proj_w)?)?;
        let n2 = engine::cuda::layernorm(&x1, &ln_w, &ln_b, 1e-6)?;
        let mlp = n2.matmul(&fc1_w)?.gelu()?.matmul(&fc2_w)?;
        Ok((x1 + mlp)?)
    };
    let run_vit_block_candle = || -> Result<Tensor> {
        let n1 = engine::nn::layernorm_candle(&vit_x, &ln_w, &ln_b, 1e-6)?;
        let qkv = n1.matmul(&qkv_w)?.reshape((n, 3, heads, dim))?;
        let part = |i: usize| -> Result<Tensor> { Ok(qkv.narrow(1, i, 1)?.squeeze(1)?.contiguous()?) };
        let turn = |t: Tensor| -> Result<Tensor> {
            let t = t.to_dtype(DType::F32)?;
            let t = (t.broadcast_mul(&cos)? + engine::nn::rotate_half(&t)?.broadcast_mul(&sin)?)?.to_dtype(dt)?;
            Ok(t.transpose(0, 1)?.contiguous()?)
        };
        let (q, k, v) = (turn(part(0)?)?, turn(part(1)?)?, part(2)?.transpose(0, 1)?.contiguous()?);
        let ys = (0..heads)
            .map(|h| {
                let w = (q.get(h)?.matmul(&k.get(h)?.t()?.contiguous()?)? * scale)?;
                Ok(engine::nn::softmax_last(&w)?.matmul(&v.get(h)?)?)
            })
            .collect::<Result<Vec<_>>>()?;
        let x1 = (&vit_x + Tensor::cat(&ys, 1)?.matmul(&proj_w)?)?;
        let n2 = engine::nn::layernorm_candle(&x1, &ln_w, &ln_b, 1e-6)?;
        let mlp = n2.matmul(&fc1_w)?.gelu()?.matmul(&fc2_w)?;
        Ok((x1 + mlp)?)
    };

    let block_cuda_ms = bench_median_us(&dev, &timer, &mut flusher, 2, vit_iters, run_vit_block_cuda)? / 1000.0;
    let block_candle_ms = bench_median_us(&dev, &timer, &mut flusher, 2, vit_iters, run_vit_block_candle)? / 1000.0;
    println!(
        "\nViT 1280 (3,680 patches, 27 blocks): CUDA {:.1} ms ({:.2} ms/blk) vs Candle {:.1} ms ({:.2} ms/blk) -> {:.2}x faster",
        block_cuda_ms * 27.0,
        block_cuda_ms,
        block_candle_ms * 27.0,
        block_candle_ms,
        block_candle_ms / block_cuda_ms.max(1e-6),
    );

    // Stage P2.2: Synthetic Qwen4 MoE (E=256, top_k=8, H=2048, inner=512 + shared 512, 1.61 GB weights).
    let (m_e, m_k, m_h, m_i) = (256usize, 8usize, 2048usize, 512usize);
    let m_gu = Tensor::randn(0f32, 0.02f32, (m_e, 2 * m_i, m_h), &dev)?.to_dtype(dt)?;
    let m_dn = Tensor::randn(0f32, 0.02f32, (m_e, m_h, m_i), &dev)?.to_dtype(dt)?;
    let m_sgu = Tensor::randn(0f32, 0.02f32, (2 * m_i, m_h), &dev)?.to_dtype(dt)?;
    let m_sdn = Tensor::randn(0f32, 0.02f32, (m_h, m_i), &dev)?.to_dtype(dt)?;
    let m_router = Tensor::randn(0f32, 0.02f32, (m_h, m_e + 1), &dev)?.to_dtype(dt)?;
    let x1 = Tensor::randn(0f32, 0.5f32, (1, m_h), &dev)?.to_dtype(dt)?;
    let logits1 = x1.matmul(&m_router)?;

    let moe_dec_bytes = ((m_k + 1) * 3 * m_i * m_h * dt.size_in_bytes()) as f64;
    let moe_dec_us = time_op(&mut flusher, "moe decode fused [1, 8+1 exp]", moe_dec_bytes, &|| {
        let l = x1.matmul(&m_router)?;
        let out = engine::cuda::moe_decode_fused(&x1, &l, &m_gu, &m_dn, &m_sgu, &m_sdn, m_k)?;
        Ok(vec![l, out])
    })?;
    let moe_kern_us = time_op(&mut flusher, "moe decode kernels only [1, 8+1]", moe_dec_bytes, &|| {
        Ok(vec![engine::cuda::moe_decode_fused(&x1, &logits1, &m_gu, &m_dn, &m_sgu, &m_sdn, m_k)?])
    })?;
    let moe_prefill_bytes = (m_e * 3 * m_i * m_h * dt.size_in_bytes()) as f64;
    let mut moe_pf_us = [0.0f64; 2];
    for (slot, t) in [120usize, 1024].into_iter().enumerate() {
        let xt = Tensor::randn(0f32, 0.5f32, (t, m_h), &dev)?.to_dtype(dt)?;
        let pt = engine::nn::softmax_last(&Tensor::randn(0f32, 1f32, (t, m_e), &dev)?)?;
        moe_pf_us[slot] = time_op(&mut flusher, &format!("moe prefill [{t} tok, 256 exp]"), moe_prefill_bytes, &|| {
            Ok(vec![engine::cuda::moe_experts(&xt, &pt, &m_gu, &m_dn, m_k)?])
        })?;
    }
    println!(
        "\nMoE 40-layer H200 projection: decode {:.2} ms/tok (kernels {:.2} ms), prefill 120 tok {:.1} ms, prefill 1024 tok {:.1} ms",
        moe_dec_us * bw_scale * 40.0 / 1000.0,
        moe_kern_us * bw_scale * 40.0 / 1000.0,
        moe_pf_us[0] * bw_scale * 40.0 / 1000.0,
        moe_pf_us[1] * bw_scale * 40.0 / 1000.0,
    );

    // Stage P2.3: StreamMix, add_back, Layer-1 Ngram, and GPU argmax.
    let (sm_s, sm_h, sm_l) = (4usize, 2048usize, 256usize);
    let sm_w = sm_s * sm_h;
    let sm_x = Tensor::randn(0f32, 0.5f32, (1, sm_w), &dev)?.to_dtype(dt)?;
    let sm_scale = Tensor::ones((sm_w,), DType::F32, &dev)?;
    let sm_db = Tensor::randn(0f32, 0.02f32, (sm_l + sm_s, sm_w), &dev)?.to_dtype(dt)?;
    let sm_up = Tensor::randn(0f32, 0.02f32, (sm_w, sm_l), &dev)?.to_dtype(dt)?;
    let sm_out = Tensor::randn(0f32, 0.5f32, (1, sm_h), &dev)?.to_dtype(dt)?;
    let sm_back = Tensor::ones((1, sm_s), dt, &dev)?;

    let sm_bytes = (((sm_l + sm_s + sm_l) * sm_w + sm_w + sm_h + sm_s) * dt.size_in_bytes() + sm_w * 4) as f64;
    let sm_us = time_op(&mut flusher, "stream_mix decode [1, 4x2048]", sm_bytes, &|| {
        let (m, b) = engine::cuda::stream_mix_decode(&sm_x, &sm_scale, &sm_db, &sm_up, sm_s, sm_l, true, 1e-6)?;
        let mut out = vec![m];
        out.extend(b);
        Ok(out)
    })?;

    let ab_bytes = ((2 * sm_w + sm_h + sm_s) * dt.size_in_bytes()) as f64;
    let ab_us = time_op(&mut flusher, "add_back decode [1, 4x2048]", ab_bytes, &|| {
        Ok(vec![engine::cuda::add_back(&sm_x, &sm_out, &sm_back)?])
    })?;

    let abn_bytes = ((3 * sm_w + sm_h + sm_s) * dt.size_in_bytes() + sm_w * 4) as f64;
    let abn_us = time_op(&mut flusher, "add_back+hc_norm [1, 4x2048]", abn_bytes, &|| {
        let (h, n) = engine::cuda::add_back_hc_norm(&sm_x, &sm_out, &sm_back, &sm_scale, 1e-6)?;
        Ok(vec![h, n])
    })?;

    let sm_x4 = Tensor::randn(0f32, 0.5f32, (4, sm_w), &dev)?.to_dtype(dt)?;
    let sm4_bytes = (((sm_l + sm_s + sm_l) * sm_w + 4 * (sm_w + sm_h + sm_s)) * dt.size_in_bytes() + sm_w * 4) as f64;
    let _sm4_us = time_op(&mut flusher, "stream_mix verify [4, 4x2048]", sm4_bytes, &|| {
        let (m, b) = engine::cuda::stream_mix_verify_v(&sm_x4, &sm_scale, &sm_db, &sm_up, sm_h, sm_l, sm_s, true, 1e-6)?;
        let mut out = vec![m];
        out.extend(b);
        Ok(out)
    })?;

    if dt == DType::BF16 {
        for &(label, m, n, k) in &[
            ("gemv_bf16 in_proj [1, 12352x2048]", 1usize, 12352usize, 2048usize),
            ("gemv_bf16 in_proj [4, 12352x2048]", 4, 12352, 2048),
            ("gemv_bf16 out_w   [1, 2048x4096]", 1, 2048, 4096),
            ("gemv_bf16 router  [1, 257x2048]", 1, 257, 2048),
        ] {
            let gx = Tensor::randn(0f32, 0.5f32, (m, k), &dev)?.to_dtype(dt)?;
            let gw = Tensor::randn(0f32, 0.02f32, (n, k), &dev)?.to_dtype(dt)?;
            let gbytes = ((n * k + m * (k + n)) * 2) as f64;
            let _ = time_op(&mut flusher, label, gbytes, &|| Ok(vec![engine::cuda::gemv_bf16(&gx, &gw)?]))?;
        }
    }

    let ng_k = Tensor::randn(0f32, 0.5f32, (1, sm_w), &dev)?.to_dtype(dt)?;
    let ng_v = Tensor::randn(0f32, 0.5f32, (1, sm_h), &dev)?.to_dtype(dt)?;
    let ng_past = Tensor::randn(0f32, 0.5f32, (9, sm_w), &dev)?.to_dtype(dt)?;
    let ng_cw = Tensor::randn(0f32, 0.1f32, (4, sm_w), &dev)?.to_dtype(dt)?;
    let ng_bytes = (((3 + 9 + 9 + 4) * sm_w + sm_h) * dt.size_in_bytes() + 3 * sm_w * 4) as f64;
    let ng_us = time_op(&mut flusher, "ngram fused [1, 4x2048]", ng_bytes, &|| {
        let (o, p) = engine::cuda::ngram_fused(&sm_x, &ng_k, &ng_v, &sm_scale, &sm_scale, &sm_scale, &ng_past, &ng_cw, sm_s, 3, 1e-6)?;
        Ok(vec![o, p])
    })?;

    let vocab = 248_320usize;
    let logits_v = Tensor::randn(0f32, 1.0f32, (1, vocab), &dev)?.to_dtype(dt)?;
    let am_us = time_op(&mut flusher, "argmax_u32+D2H [248320]", (vocab * dt.size_in_bytes()) as f64, &|| {
        let _id = engine::cuda::argmax_u32(&logits_v)?;
        Ok(vec![])
    })?;

    println!(
        "\nP2.3/P2.7C H200 projection: 81x StreamMix {:.2} ms + 80x add_back {:.2} ms (fused ab+norm {:.2} ms) + 1x Ngram {:.2} ms + 1x argmax {:.2} ms",
        sm_us * bw_scale * 81.0 / 1000.0,
        ab_us * bw_scale * 80.0 / 1000.0,
        abn_us * bw_scale * 80.0 / 1000.0,
        ng_us * bw_scale / 1000.0,
        am_us * bw_scale / 1000.0,
    );

    // Stage P2.4: Synthetic Qwen4 Gated DeltaNet (key_heads=16, heads=32, kd=128, vd=128, hidden=2048, kernel=4).
    let (g_kh, g_h, g_kd, g_vd, g_hid, g_kern) = (16usize, 32usize, 128usize, 128usize, 2048usize, 4usize);
    let g_qkv = 2 * g_kh * g_kd + g_h * g_vd;
    let g_z = g_h * g_vd;
    let g_proj_cols = g_qkv + g_z + 2 * g_h;
    let g_in_w = Tensor::randn(0f32, 0.02f32, (g_proj_cols, g_hid), &dev)?.to_dtype(dt)?;
    let g_out_w = Tensor::randn(0f32, 0.02f32, (g_z, g_hid), &dev)?.to_dtype(dt)?;
    let g_conv_w = Tensor::randn(0f32, 0.1f32, (g_kern, g_qkv), &dev)?.to_dtype(dt)?;
    let g_past = Tensor::randn(0f32, 0.2f32, (g_kern - 1, g_qkv), &dev)?.to_dtype(dt)?;
    let g_state = Tensor::randn(0f32, 0.1f32, (g_h, g_kd, g_vd), &dev)?;
    let g_decay = Tensor::ones((g_h,), DType::F32, &dev)?;
    let g_dt_bias = Tensor::zeros((g_h,), DType::F32, &dev)?;
    let g_norm = Tensor::ones((g_vd,), DType::F32, &dev)?;
    let g_x1 = Tensor::randn(0f32, 0.5f32, (1, g_hid), &dev)?.to_dtype(dt)?;
    let g_proj1 = g_x1.matmul(&g_in_w.t()?)?;

    let gdn_kern_bytes = (2 * g_h * g_kd * g_vd * 4 + (g_proj_cols + g_z + (g_kern + 2 * (g_kern - 1)) * g_qkv) * dt.size_in_bytes()) as f64;
    let gdn_kern_us = time_op(&mut flusher, "gdn decode kernels [1, 32x128x128]", gdn_kern_bytes, &|| {
        let (o, s, p) = engine::cuda::gdn_decode_step(&g_proj1, &g_past, &g_conv_w, &g_state, &g_decay, &g_dt_bias, &g_norm, g_kh, g_h, g_kd, g_vd, 1e-6)?;
        Ok(vec![o, s, p])
    })?;

    let gdn_full_bytes = gdn_kern_bytes + ((g_proj_cols * g_hid + g_z * g_hid) * dt.size_in_bytes()) as f64;
    let gdn_full_us = time_op(&mut flusher, "gdn decode full layer [1, in+out]", gdn_full_bytes, &|| {
        let p = g_x1.matmul(&g_in_w.t()?)?;
        let (gated, s, cp) = engine::cuda::gdn_decode_step(&p, &g_past, &g_conv_w, &g_state, &g_decay, &g_dt_bias, &g_norm, g_kh, g_h, g_kd, g_vd, 1e-6)?;
        let out = gated.matmul(&g_out_w)?;
        Ok(vec![p, gated, s, cp, out])
    })?;

    let mut gdn_pf_us = [0.0f64; 2];
    for (slot, t) in [120usize, 1024].into_iter().enumerate() {
        let g_xt = Tensor::randn(0f32, 0.5f32, (t, g_hid), &dev)?.to_dtype(dt)?;
        let bytes = gdn_full_bytes + ((t * (g_hid + g_proj_cols + g_z + g_hid)) * dt.size_in_bytes()) as f64;
        gdn_pf_us[slot] = time_op(&mut flusher, &format!("gdn prefill full layer [{t} tok]"), bytes, &|| {
            let p = g_xt.matmul(&g_in_w.t()?)?;
            let (q, k, v, dec, beta, cp) = engine::cuda::gdn_prefill_prep(&p, &g_past, &g_conv_w, &g_decay, &g_dt_bias, g_kh, g_h, g_kd, g_vd)?;
            let (y, s) = engine::cuda::gdn_delta_rule(&q, &k, &v, &dec, &beta, &g_state)?;
            let gated = engine::cuda::gdn_gated_rmsnorm(&y, &p, &g_norm, g_qkv, 1e-6)?;
            let out = gated.matmul(&g_out_w)?;
            Ok(vec![p, q, k, v, dec, beta, cp, y, s, gated, out])
        })?;
    }

    println!(
        "\nGDN 30-layer H200 projection: decode {:.2} ms/tok (kernels {:.2} ms), prefill 120 tok {:.1} ms, prefill 1024 tok {:.1} ms",
        gdn_full_us * bw_scale * 30.0 / 1000.0,
        gdn_kern_us * bw_scale * 30.0 / 1000.0,
        gdn_pf_us[0] * bw_scale * 30.0 / 1000.0,
        gdn_pf_us[1] * bw_scale * 30.0 / 1000.0,
    );

    // Stage P2.5: Synthetic Qwen4 Sparse Attention (10 layers, H=16, KV=2, D=256, SH=4, SD=128, R=64, limit=2048, group=4)
    // + 64.6 MB single-D2D snapshot latency.
    {
        use engine::cuda::state::{CudaSnapshotPool, CudaState, CudaStateLayout, LayerKind};
        let (a_h, a_kv, a_d, a_sh, a_sd, a_rot, a_lim, a_grp, a_hid) = (16usize, 2usize, 256usize, 4usize, 128usize, 64usize, 2048usize, 4usize, 2048usize);
        let a_proj_cols = a_h * 2 * a_d + 2 * a_kv * a_d + (a_sh + 1) * a_sd;
        let a_in_w = Tensor::randn(0f32, 0.02f32, (a_proj_cols, a_hid), &dev)?.to_dtype(dt)?;
        let a_out_w = Tensor::randn(0f32, 0.02f32, (a_h * a_d, a_hid), &dev)?.to_dtype(dt)?;
        let a_qn = Tensor::ones((a_d,), DType::F32, &dev)?;
        let a_kn = Tensor::ones((a_d,), DType::F32, &dev)?;
        let a_sqn = Tensor::ones((a_sd,), DType::F32, &dev)?;
        let a_skn = Tensor::ones((a_sd,), DType::F32, &dev)?;

        // 1-layer synthetic CudaState with 10,000-token KV slab for fast setup + 8192-context sparse benchmark.
        let layout_1 = std::sync::Arc::new(CudaStateLayout::new(
            vec![LayerKind::Attention(0)],
            dt,
            10_000,
            a_hid,
            4,
            1, 1, 1, 1, 0,
            a_kv, a_d, a_sd, a_rot, a_grp,
            None,
            false,
        )?);
        let mut cs = CudaState::new(cuda_dev, layout_1)?;
        let kv_2k_bytes = ((a_proj_cols * a_hid + a_h * a_d * a_hid + 2 * 2048 * a_kv * a_d) * dt.size_in_bytes()) as f64;
        let kv_8k_bytes = kv_2k_bytes + (2048 * a_sd * 4) as f64;

        let mut attn_us = [0.0f64; 4];
        for (slot, (label, t, kv_len, bytes)) in [
            ("attn decode full [1, kv=2048]", 1usize, 2047usize, kv_2k_bytes),
            ("attn decode sparse [1, kv=8192]", 1, 8191, kv_8k_bytes),
            ("attn prefill [120 tok, kv=2048]", 120, 2048, kv_2k_bytes),
            ("attn prefill [1024 tok, kv=3072]", 1024, 2048, kv_8k_bytes),
        ]
        .into_iter()
        .enumerate()
        {
            let x_in = Tensor::randn(0f32, 0.5f32, (t, a_hid), &dev)?.to_dtype(dt)?;
            let cos_in = Tensor::ones((t, a_rot), dt, &dev)?;
            let sin_in = Tensor::zeros((t, a_rot), dt, &dev)?;
            let us = bench_median_us(&dev, &timer, &mut flusher, 3, vit_iters, || {
                cs.kv_len = kv_len;
                let p = x_in.matmul(&a_in_w.t()?)?;
                let y = engine::cuda::attn_forward_state(
                    &p, &cos_in, &sin_in, &a_qn, &a_kn, &a_sqn, &a_skn,
                    &mut cs, 0, a_h, a_kv, a_d, a_sh, a_sd, a_lim, a_grp, 1e-6,
                )?;
                Ok(y.matmul(&a_out_w)?)
            })?;
            print_row(label, us, bytes, None);
            attn_us[slot] = us;
        }

        // Measure 64.6 MB full Qwen4 active_buf D2D snapshot copy.
        let full_kinds: Vec<LayerKind> = (0..30).map(LayerKind::Recurrent).chain((0..10).map(LayerKind::Attention)).collect();
        let full_layout = std::sync::Arc::new(CudaStateLayout::new(
            full_kinds, dt, 64, a_hid, 4, 32, 128, 128, 8192, 3, 2, 256, 128, 64, 4, Some((9, 8192)), false,
        )?);
        let full_cs = CudaState::new(cuda_dev, full_layout)?;
        let mut pool = CudaSnapshotPool::new(&full_cs, 1)?;
        let snap_bytes = (2 * full_cs.fixed_bytes()) as f64;
        let snap_us = bench_median_us(&dev, &timer, &mut flusher, 3, vit_iters, || pool.save_slot(&full_cs, 0))?;
        print_row(&format!("snapshot D2D [{:.1} MB]", full_cs.fixed_bytes() as f64 / 1e6), snap_us, snap_bytes, None);
        println!(
            "\nAttn 10-layer H200 projection: decode kv=2k {:.2} ms, kv=8k sparse {:.2} ms, prefill 120 tok {:.1} ms, prefill 1024 tok {:.1} ms | snapshot {:.2} ms",
            attn_us[0] * bw_scale * 10.0 / 1000.0,
            attn_us[1] * bw_scale * 10.0 / 1000.0,
            attn_us[2] * bw_scale * 10.0 / 1000.0,
            attn_us[3] * bw_scale * 10.0 / 1000.0,
            snap_us * bw_scale / 1000.0,
        );
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn bench_kernels(_device: &str, _dtype: &str, _iters: usize) -> Result<()> {
    bail!("bench-kernels requires building with --features cuda")
}
