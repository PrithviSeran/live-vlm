#![cfg(feature = "mlx")]

use candle_core::{Device, Tensor};
use engine::behave::Given;
use engine::config::Config;
use engine::mlx::MlxMind;
use engine::mlx::ffi::{self, Array, DType};
use engine::mlx::model::{MlxModel, MlxSnapshotRing, MlxTrace};
use engine::mlx::vision::MlxVision;
use engine::mlx::weights::MlxWeights;
use engine::model::{Model, Positions, text_positions};
use engine::ops::CandleOps;
use engine::prompt;
use engine::session::{Pick, Session};
use engine::standin::Real;
use engine::stream::{Event, Frame, Mind, Settings, Stream};
use engine::tokenizer::Tokenizer;
use engine::vision::{Image, Patches, Vision, image_positions};
use engine::weights::Weights;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn assets(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets").join(name)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let num: f64 = got.iter().zip(want).map(|(&g, &w)| ((g - w) as f64).powi(2)).sum();
    let den: f64 = want.iter().map(|&w| (w as f64).powi(2)).sum();
    num.sqrt() / den.sqrt().max(1e-12)
}

fn picture(t: &Tensor) -> Image {
    let (h, w, _) = t.dims3().unwrap();
    Image::new(w, h, t.flatten_all().unwrap().to_vec1().unwrap()).unwrap()
}

#[test]
fn m0_matmul_and_quantized_matmul() {
    ffi::init_runtime();
    // Exact matmul check
    let a = Array::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let b = Array::from_slice_f32(&[5.0, 6.0, 7.0, 8.0], &[2, 2]).unwrap();
    let c = a.matmul(&b).unwrap().to_vec_f32().unwrap();
    assert_eq!(c, vec![19.0, 22.0, 43.0, 50.0]);

    // 4-bit affine quantize + quantized_matmul check
    let (m, k, n) = (4i32, 64i32, 32i32);
    let x_data: Vec<f32> = (0..(m * k) as usize).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let w_data: Vec<f32> = (0..(n * k) as usize).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let x = Array::from_slice_f32(&x_data, &[m, k]).unwrap();
    let w = Array::from_slice_f32(&w_data, &[n, k]).unwrap();

    let ref_y = x.matmul(&w.transpose().unwrap()).unwrap().to_vec_f32().unwrap();
    let (wq, scales, biases) = w.quantize_affine(64, 4).unwrap();
    let q_y = x.quantized_matmul(&wq, &scales, Some(&biases), true, 64, 4).unwrap().to_vec_f32().unwrap();
    let diff = max_abs_diff(&ref_y, &q_y);
    assert!(diff < 0.08, "4-bit quantized_matmul drift too high: {diff}");
}

#[test]
fn m0_gather_mm_and_gather_qmm() {
    ffi::init_runtime();
    // E=4 experts, hidden=64, out=32, T=2 tokens, top_k=2
    let (e, n, k) = (4i32, 32i32, 64i32);
    let x_data: Vec<f32> = (0..(2 * k) as usize).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let w_data: Vec<f32> = (0..(e * n * k) as usize).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
    let x = Array::from_slice_f32(&x_data, &[2, 1, 1, k]).unwrap();
    let w = Array::from_slice_f32(&w_data, &[e, n, k]).unwrap();
    let idx = Array::from_slice_u32(&[0, 2, 1, 3], &[2, 2]).unwrap();

    // Dense gather_mm expects RHS [E, K, N]
    let w_t = w.swapaxes(1, 2).unwrap();
    let dense = x.gather_mm(&w_t, None, Some(&idx), false).unwrap().reshape(&[2, 2, n]).unwrap();
    let dense_v = dense.to_vec_f32().unwrap();

    // Quantized gather_qmm with transpose=true expects packed [E, N, K_packed]
    let (wq, scales, biases) = w.quantize_affine(64, 4).unwrap();
    let quant = x
        .gather_qmm(&wq, &scales, Some(&biases), None, Some(&idx), true, 64, 4, false)
        .unwrap()
        .reshape(&[2, 2, n])
        .unwrap();
    let quant_v = quant.to_vec_f32().unwrap();
    let diff = max_abs_diff(&dense_v, &quant_v);
    assert!(diff < 0.08, "4-bit gather_qmm vs gather_mm drift too high: {diff}");
}

#[test]
fn m0_fast_kernels_rms_layer_sdpa_and_gdn() {
    ffi::init_runtime();
    let x = Array::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]).unwrap();
    let w = Array::ones(&[4], DType::Float32).unwrap();
    let b = Array::zeros(&[4], DType::Float32).unwrap();

    let rn = x.fast_rms_norm(Some(&w), 1e-6).unwrap().to_vec_f32().unwrap();
    let rms = ((1.0 + 4.0 + 9.0 + 16.0) / 4.0f32 + 1e-6).sqrt();
    let expected_rn: Vec<f32> = [1.0, 2.0, 3.0, 4.0].iter().map(|v| v / rms).collect();
    assert!(max_abs_diff(&rn, &expected_rn) < 1e-5);

    let ln = x.fast_layer_norm(Some(&w), Some(&b), 1e-6).unwrap().to_vec_f32().unwrap();
    assert!(ln.iter().sum::<f32>().abs() < 1e-5);

    // Fast SDPA with GQA (4 Q heads, 2 KV heads, L=3, D=8)
    let q = Array::ones(&[1, 4, 3, 8], DType::Float32).unwrap();
    let k = Array::ones(&[1, 2, 3, 8], DType::Float32).unwrap();
    let v_data: Vec<f32> = (0..(2 * 3 * 8)).map(|i| i as f32 * 0.01).collect();
    let v = Array::from_slice_f32(&v_data, &[1, 2, 3, 8]).unwrap();
    let out = Array::fast_sdpa(&q, &k, &v, (8.0f32).powf(-0.5), "causal", None).unwrap();
    assert_eq!(out.shape(), vec![1, 4, 3, 8]);
    let _ = out.to_vec_f32().unwrap();
}

#[test]
fn m0_cow_slice_update_and_zero_leak() {
    ffi::init_runtime();
    // Preallocate a 16 MB slab; updating in-place with refcount == 1 must not double active memory.
    let mut slab = Array::zeros(&[2048, 2, 1024], DType::Float32).unwrap();
    slab.eval().unwrap();
    ffi::synchronize().unwrap();
    ffi::clear_cache().unwrap();
    let base_mem = ffi::active_memory().unwrap();
    assert!(base_mem >= 16 * 1024 * 1024);

    let row = Array::ones(&[1, 2, 1024], DType::Float32).unwrap();
    row.eval().unwrap();
    for i in 0..20i32 {
        slab = slab.slice_update(&row, &[i, 0, 0], &[i + 1, 2, 1024]).unwrap();
        slab.eval().unwrap();
    }
    ffi::synchronize().unwrap();
    let after_mem = ffi::active_memory().unwrap();
    let delta = after_mem.saturating_sub(base_mem);
    assert!(delta < 1024 * 1024, "CoW slice_update unexpectedly allocated {} bytes (base={base_mem}, after={after_mem})", delta);

    // Verify dropping slab releases memory cleanly.
    drop(slab);
    drop(row);
    ffi::synchronize().unwrap();
    ffi::clear_cache().unwrap();
    let freed_mem = ffi::active_memory().unwrap();
    assert!(freed_mem < base_mem, "memory did not drop after free: before={base_mem}, after={freed_mem}");
}

#[test]
fn m1_tiny_vision_and_ple_disk_lookup_match_gold() {
    let dir = assets("tiny");
    let config = Config::load(&dir).unwrap();
    let mlx_w = MlxWeights::open(&dir, DType::Float32).unwrap();
    let mlx_vis = MlxVision::load(&config, &mlx_w).unwrap();

    // 1. Compare against official PyTorch gold image features.
    let gold = candle_core::safetensors::load(dir.join("gold.safetensors"), &Device::Cpu).unwrap();
    let grids: Vec<Vec<i64>> = gold["image.grids"].to_vec2().unwrap();
    let all: Vec<Vec<f32>> = gold["image.patches"].to_vec2().unwrap();
    let mut at = 0;
    let mut got_all = Vec::new();
    for g in &grids {
        let (rows, cols) = (g[1] as usize, g[2] as usize);
        let values = all[at..at + rows * cols].concat();
        at += rows * cols;
        let enc = mlx_vis.encode(&Patches { values, rows, cols, only: None }).unwrap();
        got_all.extend(enc.to_vec_f32().unwrap());
    }
    let want: Vec<f32> = gold["image.features"].flatten_all().unwrap().to_vec1().unwrap();
    let err = rel_l2(&got_all, &want);
    eprintln!("M1 tiny vision vs PyTorch gold rel_l2 = {err:.2e}");
    assert!(err < 1e-4, "MlxVision tiny features off by {err}");

    // 2. Compare prepare_only subset against Candle Vision.
    let candle_w = Weights::open(&dir, &Device::Cpu, candle_core::DType::F32).unwrap();
    let candle_vis = Vision::load(&config, &candle_w).unwrap();
    let imgs = candle_core::safetensors::load(dir.join("images.safetensors"), &Device::Cpu).unwrap();
    let img = picture(&imgs["rgb0"]);
    let some = [3usize, 1, 0];
    let c_out: Vec<f32> = candle_vis
        .encode(&candle_vis.prepare_only(&img, &some).unwrap())
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    let m_out = mlx_vis.encode_image(&img, Some(&some)).unwrap().tokens.to_vec_f32().unwrap();
    let sub_err = rel_l2(&m_out, &c_out);
    eprintln!("M1 tiny vision prepare_only vs Candle rel_l2 = {sub_err:.2e}");
    assert!(sub_err < 1e-4, "MlxVision prepare_only off by {sub_err}");

    // 3. Verify zero-GPU-RAM disk-backed PLE lookup matches Candle CPU shard reads bit-for-bit.
    let ple = mlx_w.open_ple_table("model.language_model.layers.1.ple.ple_embedding", config.text_config.split_ngram_parts).unwrap();
    assert!(!mlx_w.has("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"));
    let rows = vec![0usize, 17, ple.part_rows + 5, 17, 2 * ple.part_rows + 3, 0];
    let mlx_rows = ple.lookup(&rows, 2, DType::Float32).unwrap().to_vec_f32().unwrap();
    let mut candle_rows = Vec::new();
    for &r in &rows {
        let shard = r / ple.part_rows;
        let local = r % ple.part_rows;
        let t = candle_w
            .raw(&format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"), &Device::Cpu)
            .unwrap();
        let row: Vec<f32> = t.get(local).unwrap().to_vec1().unwrap();
        candle_rows.extend(row);
    }
    assert_eq!(max_abs_diff(&mlx_rows, &candle_rows), 0.0, "PLE pread lookup mismatch");
}

#[test]
fn m1_real_vision_encoder_matches_official_gold() {
    let vis_dir = assets("vision");
    if !vis_dir.join("model.safetensors").exists() {
        eprintln!("skipping real vision test (assets/vision not present)");
        return;
    }
    let config = Config::load(&assets("qwen4")).unwrap();
    let mlx_w = MlxWeights::open(&vis_dir, DType::Float32).unwrap();
    let mlx_vis = MlxVision::load(&config, &mlx_w).unwrap();
    let gold = candle_core::safetensors::load(vis_dir.join("gold.safetensors"), &Device::Cpu).unwrap();

    // Check first 3 real screens in F32 for exactness and timing.
    for i in 0..3 {
        let img = picture(&gold[&format!("{i:02}.rgb")]);
        let patches = mlx_vis.prepare(&img).unwrap();
        let t0 = Instant::now();
        let got = mlx_vis.encode(&patches).unwrap();
        got.eval().unwrap();
        let elapsed = t0.elapsed();
        let got_v = got.to_vec_f32().unwrap();
        let want_v: Vec<f32> = gold[&format!("{i:02}.tokens")].flatten_all().unwrap().to_vec1().unwrap();
        let err = rel_l2(&got_v, &want_v);
        eprintln!(
            "M1 real ViT screen {i:02} ({}x{}, {} patches): rel_l2={err:.2e}, time={:.1} ms",
            img.width,
            img.height,
            patches.rows * patches.cols,
            elapsed.as_secs_f64() * 1000.0
        );
        assert!(err < 1e-4, "real ViT screen {i:02} off by {err}");
    }

    // Also benchmark a 1280-width screen in BF16 (the Mac mini production path).
    let mlx_w_bf16 = MlxWeights::open(&vis_dir, DType::Bfloat16).unwrap();
    let mlx_vis_bf16 = MlxVision::load(&config, &mlx_w_bf16).unwrap();
    let img0 = picture(&gold["00.rgb"]);
    let (scaled, _) = img0.downscale_max_width(1280, 32).unwrap();
    let p_full = mlx_vis_bf16.prepare(&scaled).unwrap();
    // Warmup
    let w = mlx_vis_bf16.encode(&p_full).unwrap();
    w.eval().unwrap();
    let t_full = Instant::now();
    let out_full = mlx_vis_bf16.encode(&p_full).unwrap();
    out_full.eval().unwrap();
    let full_ms = t_full.elapsed().as_secs_f64() * 1000.0;

    let crop_squares: Vec<usize> = (0..120.min((scaled.width / 32) * (scaled.height / 32))).collect();
    let p_crop = mlx_vis_bf16.prepare_only(&scaled, &crop_squares).unwrap();
    let t_crop = Instant::now();
    let out_crop = mlx_vis_bf16.encode(&p_crop).unwrap();
    out_crop.eval().unwrap();
    let crop_ms = t_crop.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "M1 real ViT BF16 timing: 1280 full ({} tok) = {:.1} ms, 120-sq crop = {:.1} ms",
        out_full.dim(0),
        full_ms,
        crop_ms
    );
}

fn ids_of(t: &Tensor) -> Vec<u32> {
    t.to_vec1::<i64>().unwrap().into_iter().map(|x| x as u32).collect()
}

fn tensor_f32(t: &Tensor) -> Vec<f32> {
    t.to_dtype(candle_core::DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap()
}

#[test]
fn m2_every_layer_matches_official_gold() {
    let dir = assets("tiny");
    let config = Config::load(&dir).unwrap();
    let w = MlxWeights::open(&dir, DType::Float32).unwrap();
    let model = MlxModel::load(&config, &w).unwrap();
    let gold = candle_core::safetensors::load(dir.join("gold.safetensors"), &Device::Cpu).unwrap();

    let ids = ids_of(&gold["text.ids"]);
    let mut trace = MlxTrace::new();
    let mut state = model.start().unwrap();
    let x = model.embed(&ids).unwrap();
    let h = model.read(&x, &ids, &text_positions(0, ids.len()), &mut state, Some(&mut trace)).unwrap();
    trace.insert("logits".into(), model.logits(&h).unwrap());

    let mut checked = 0;
    let mut worst_rel = 0.0f64;
    for (name, want) in gold
        .iter()
        .filter_map(|(k, v)| Some((k.strip_prefix("text.")?, v)))
        .filter(|(k, _)| *k != "ids")
    {
        let got_v = trace.get(name).unwrap_or_else(|| panic!("missing trace for {name}")).to_vec_f32().unwrap();
        let want_v = tensor_f32(want);
        let rel = rel_l2(&got_v, &want_v);
        worst_rel = worst_rel.max(rel);
        assert!(rel < 1e-4, "M2 text.{name} off by {rel:.2e}");
        checked += 1;
    }
    eprintln!("M2 every_layer_matches: {checked} tensors checked, worst rel_l2 = {worst_rel:.2e}");
    assert!(checked > 30);
}

#[test]
fn m2_text_with_images_matches_official_gold() {
    let dir = assets("tiny");
    let config = Config::load(&dir).unwrap();
    let w = MlxWeights::open(&dir, DType::Float32).unwrap();
    let model = MlxModel::load(&config, &w).unwrap();
    let vision = MlxVision::load(&config, &w).unwrap();
    let gold = candle_core::safetensors::load(dir.join("gold.safetensors"), &Device::Cpu).unwrap();

    let ids = ids_of(&gold["image.ids"]);
    let grids: Vec<Vec<i64>> = gold["image.grids"].to_vec2().unwrap();
    let all: Vec<Vec<f32>> = gold["image.patches"].to_vec2().unwrap();
    let mut at = 0;
    let features: Vec<Array> = grids
        .iter()
        .map(|g| {
            let (rows, cols) = (g[1] as usize, g[2] as usize);
            let values = all[at..at + rows * cols].concat();
            at += rows * cols;
            vision.encode(&Patches { values, rows, cols, only: None }).unwrap()
        })
        .collect();

    let (mut parts, mut pos, mut next): (Vec<Array>, Positions, u32) = (vec![], Default::default(), 0);
    let (mut i, mut image) = (0, 0);
    while i < ids.len() {
        let (p, n) = if ids[i] == config.image_token_id {
            let (rows, cols) = (grids[image][1] as usize / 2, grids[image][2] as usize / 2);
            parts.push(features[image].clone());
            image += 1;
            let (p, after) = image_positions(next, rows, cols);
            next = after;
            (p, rows * cols)
        } else {
            parts.push(model.embed(&ids[i..i + 1]).unwrap());
            next += 1;
            ([vec![next - 1], vec![next - 1], vec![next - 1]], 1)
        };
        (0..3).for_each(|a| pos[a].extend(&p[a]));
        i += n;
    }

    let refs: Vec<&Array> = parts.iter().collect();
    let x = Array::concat(&refs, 0).unwrap();
    let mut trace = MlxTrace::new();
    let mut state = model.start().unwrap();
    let h = model.read(&x, &ids, &pos, &mut state, Some(&mut trace)).unwrap();
    trace.insert("logits".into(), model.logits(&h).unwrap());

    let mut worst_rel = 0.0f64;
    for (name, got) in &trace {
        let got_v = got.to_vec_f32().unwrap();
        let want_v = tensor_f32(&gold[&format!("image.{name}")]);
        let rel = rel_l2(&got_v, &want_v);
        worst_rel = worst_rel.max(rel);
        assert!(rel < 1e-4, "M2 image.{name} off by {rel:.2e}");
    }
    eprintln!("M2 text_with_images: {} tensors checked, worst rel_l2 = {worst_rel:.2e}", trace.len());
}

#[test]
fn m2_writes_same_500_greedy_tokens() {
    let dir = assets("tiny");
    let config = Config::load(&dir).unwrap();
    let w = MlxWeights::open(&dir, DType::Float32).unwrap();
    let model = MlxModel::load(&config, &w).unwrap();
    let gold = candle_core::safetensors::load(dir.join("gold.safetensors"), &Device::Cpu).unwrap();

    let prompt = ids_of(&gold["greedy.prompt"]);
    let want = ids_of(&gold["greedy.ids"]);
    let mut state = model.start().unwrap();
    let (mut input, mut got, mut at) = (prompt, Vec::with_capacity(want.len()), 0u32);
    let t0 = Instant::now();
    while got.len() < want.len() {
        let x = model.embed(&input).unwrap();
        let h = model.read(&x, &input, &text_positions(at, input.len()), &mut state, None).unwrap();
        at += input.len() as u32;
        let last = h.narrow(0, (input.len() - 1) as i32, 1).unwrap();
        let next = model.logits(&last).unwrap().squeeze(0).unwrap().argmax_axis(0, false).unwrap().item_u32().unwrap();
        got.push(next);
        input = vec![next];
    }
    assert_eq!(got, want, "500 greedy tokens diverged from official PyTorch gold");
    eprintln!(
        "M2 500/500 greedy tokens exact match in {:.1} ms ({:.0} tok/s on assets/tiny)",
        t0.elapsed().as_secs_f64() * 1000.0,
        500.0 / t0.elapsed().as_secs_f64()
    );
}

struct Dice(u64);
impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize % n
    }
}

#[test]
fn m2_60_random_splits_rollback_base_and_eviction() {
    let dir = assets("tiny");
    let config = Config::load(&dir).unwrap();
    let w = MlxWeights::open(&dir, DType::Float32).unwrap();
    let model = MlxModel::load(&config, &w).unwrap();
    let gold = candle_core::safetensors::load(dir.join("gold.safetensors"), &Device::Cpu).unwrap();
    let ids = ids_of(&gold["text.ids"]);

    // 1. Whole pass reference.
    let mut whole_state = model.start().unwrap();
    let whole_h = model.read(&model.embed(&ids).unwrap(), &ids, &text_positions(0, ids.len()), &mut whole_state, None).unwrap();
    let want_logits = model.logits(&whole_h.narrow(0, (ids.len() - 1) as i32, 1).unwrap()).unwrap().to_vec_f32().unwrap();
    let want_state = whole_state.values_f32().unwrap();

    // 2. 60 random incremental splits must match whole pass < 1e-4.
    let mut dice = Dice(1);
    let mut worst = 0.0f64;
    for round in 0..60 {
        let most = [1, 2, 3, 4, 5, 9, 33, 64, 65, 130][round % 10];
        let mut st = model.start().unwrap();
        let mut at = 0usize;
        let mut last_h = None;
        while at < ids.len() {
            let n = (1 + dice.below(most)).min(ids.len() - at);
            let chunk = &ids[at..at + n];
            let h = model.read(&model.embed(chunk).unwrap(), chunk, &text_positions(at as u32, n), &mut st, None).unwrap();
            last_h = Some(h.narrow(0, (n - 1) as i32, 1).unwrap());
            at += n;
        }
        let got_logits = model.logits(last_h.as_ref().unwrap()).unwrap().to_vec_f32().unwrap();
        let err = rel_l2(&got_logits, &want_logits);
        worst = worst.max(err);
        assert!(err < 1e-4, "round {round} logits off by {err:.2e}");
        let got_state = st.values_f32().unwrap();
        assert_eq!(got_state.len(), want_state.len());
        for (idx, (a, b)) in got_state.iter().zip(&want_state).enumerate() {
            let serr = rel_l2(a, b);
            assert!(serr < 1e-4, "round {round} state[{idx}] off by {serr:.2e}");
        }
    }
    eprintln!("M2 60 random splits: worst rel_l2 = {worst:.2e}");

    // 3. Bit-exact snapshot/rollback, save_base/restore_base, and evicted-mark Err (never panic!).
    let mut st = model.start().unwrap();
    let prefix = &ids[..40];
    let _ = model.read(&model.embed(prefix).unwrap(), prefix, &text_positions(0, prefix.len()), &mut st, None).unwrap();
    let base = st.save_base().unwrap();
    let base_vals = st.values_f32().unwrap();

    let mut ring = MlxSnapshotRing::new(8);
    let m0 = ring.push(&st, 40usize).unwrap();
    let next1 = &ids[40..90];
    let _ = model.read(&model.embed(next1).unwrap(), next1, &text_positions(40, next1.len()), &mut st, None).unwrap();
    let mid_vals = st.values_f32().unwrap();
    let m1 = ring.push(&st, 90usize).unwrap();

    // Wander further, then rollback to m1 -> must match mid_vals bit-for-bit.
    let next2 = &ids[90..150];
    let _ = model.read(&model.embed(next2).unwrap(), next2, &text_positions(90, next2.len()), &mut st, None).unwrap();
    assert_eq!(ring.restore(m1, &mut st).unwrap(), 90);
    assert_eq!(st.values_f32().unwrap(), mid_vals, "rollback to m1 not bit-exact");

    // Push 9 more snapshots to evict m0 from the 8-slot ring -> restoring m0 must return Err, never panic!
    for step in 0..9 {
        let tok = &ids[90 + step..91 + step];
        let _ = model.read(&model.embed(tok).unwrap(), tok, &text_positions((90 + step) as u32, 1), &mut st, None).unwrap();
        let _ = ring.push(&st, 91 + step).unwrap();
    }
    assert!(ring.restore(m0, &mut st).is_err(), "evicted mark should return Err");

    // Restore base -> must match base_vals bit-for-bit.
    st.restore_base(&base).unwrap();
    assert_eq!(st.values_f32().unwrap(), base_vals, "restore_base not bit-exact");
}

#[test]
fn m3_mlx_mind_matches_candle_real_through_stream_and_given() {
    let dir = assets("tiny");
    let config = Config::load(&dir).unwrap();
    let tok = Arc::new(Tokenizer::load(&assets("qwen4")).unwrap());

    // Build Candle Real oracle and MlxMind side-by-side.
    let cw = Weights::open(&dir, &Device::Cpu, candle_core::DType::F32).unwrap();
    let c_model = Arc::new(Model::load(&config, &cw, Arc::new(CandleOps)).unwrap());
    let c_vis = Arc::new(Vision::load(&config, &cw).unwrap());
    let mut c_mind = Real {
        session: Session::new(c_model, Some(c_vis.clone()), config.image_token_id, 42).unwrap(),
        vision: c_vis,
        pick: Pick::Best,
    };

    let (_, m_model, m_vis) = MlxMind::load_shared(&dir, DType::Float32).unwrap();
    let mut m_mind = MlxMind::from_loaded(m_model, m_vis, config.image_token_id, Pick::Best, 42).unwrap();

    // Folded system prompt + image + text through Mind + Given.
    let vocab = config.text_config.vocab_size as u32;
    let fold = |ids: &[u32]| -> Vec<u32> { ids.iter().map(|&t| if t < vocab { t } else { 2 + t % (vocab - 100) }).collect() };
    let sys = fold(&prompt::tokens(&tok)[..32]);
    let imgs = candle_core::safetensors::load(dir.join("images.safetensors"), &Device::Cpu).unwrap();
    let img = picture(&imgs["rgb0"]);

    // 1. Read system prompt and set_base on both.
    c_mind.read(&[engine::stream::Part::Text(sys.clone())]).unwrap();
    m_mind.read(&[engine::stream::Part::Text(sys.clone())]).unwrap();
    c_mind.set_base().unwrap();
    m_mind.set_base().unwrap();

    // 2. Encode whole image, slice subset via Given::keep, read, check chance + write parity.
    let c_whole = c_mind.encode_full(&img).unwrap();
    let m_whole = m_mind.encode_full(&img).unwrap();
    let some = [0usize, 2, 3];
    let c_kept = c_mind.keep(c_whole, &some).unwrap();
    let m_kept = m_mind.keep(m_whole, &some).unwrap();
    c_mind.read(&[engine::stream::Part::Picture(&c_kept)]).unwrap();
    m_mind.read(&[engine::stream::Part::Picture(&m_kept)]).unwrap();
    assert_eq!(c_mind.context_tokens(), m_mind.context_tokens());

    let c_p = c_mind.chance(config.text_config.eos_token_id).unwrap();
    let m_p = m_mind.chance(config.text_config.eos_token_id).unwrap();
    assert!((c_p - m_p).abs() < 1e-4, "chance mismatch: candle={c_p} mlx={m_p}");

    let c_mark = c_mind.mark();
    let m_mark = m_mind.mark();
    for _ in 0..10 {
        assert_eq!(c_mind.write().unwrap(), m_mind.write().unwrap());
    }
    // Rollback + Given::given + continue writing.
    c_mind.back(c_mark).unwrap();
    m_mind.back(m_mark).unwrap();
    c_mind.given(17).unwrap();
    m_mind.given(17).unwrap();
    for _ in 0..8 {
        assert_eq!(c_mind.write().unwrap(), m_mind.write().unwrap());
    }

    // 3. Sawtooth episode checkpoint parity: advance episode, add Lower Sash tokens, rewind to episode, verify identical next 8 tokens.
    c_mind.restart_episode().unwrap();
    m_mind.restart_episode().unwrap();
    c_mind.read(&[engine::stream::Part::Text(vec![11, 22, 33, 44])]).unwrap();
    m_mind.read(&[engine::stream::Part::Text(vec![11, 22, 33, 44])]).unwrap();
    c_mind.set_episode().unwrap();
    m_mind.set_episode().unwrap();
    assert_eq!(c_mind.episode_tokens(), m_mind.episode_tokens());
    c_mind.read(&[engine::stream::Part::Text(vec![55, 66, 77, 88, 99])]).unwrap();
    m_mind.read(&[engine::stream::Part::Text(vec![55, 66, 77, 88, 99])]).unwrap();
    c_mind.restart_episode().unwrap();
    m_mind.restart_episode().unwrap();
    assert_eq!(c_mind.context_tokens(), m_mind.context_tokens());
    assert_eq!(c_mind.context_tokens(), c_mind.episode_tokens());
    for _ in 0..8 {
        assert_eq!(c_mind.write().unwrap(), m_mind.write().unwrap());
    }

    // 3b. Restart compaction back to base, verify identical next 8 tokens and episode reset.
    c_mind.restart().unwrap();
    m_mind.restart().unwrap();
    assert_eq!(c_mind.context_tokens(), m_mind.context_tokens());
    assert_eq!(c_mind.episode_tokens(), m_mind.episode_tokens());
    for _ in 0..8 {
        assert_eq!(c_mind.write().unwrap(), m_mind.write().unwrap());
    }

    // 4. Drive MlxMind inside the real Stream<M> loop (frames, speech/text, turns, rollback).
    struct FoldMind {
        inner: MlxMind,
        vocab: u32,
    }
    impl Mind for FoldMind {
        type Mark = <MlxMind as Mind>::Mark;
        type Picture = <MlxMind as Mind>::Picture;
        fn encode(&mut self, image: &Image, squares: &[usize]) -> anyhow::Result<Self::Picture> {
            self.inner.encode(image, squares)
        }
        fn encode_full(&mut self, image: &Image) -> anyhow::Result<Self::Picture> {
            self.inner.encode_full(image)
        }
        fn sync_picture(&self, picture: &Self::Picture) -> anyhow::Result<()> {
            self.inner.sync_picture(picture)
        }
        fn read(&mut self, parts: &[engine::stream::Part<Self::Picture>]) -> anyhow::Result<()> {
            let v = self.vocab;
            let folded: Vec<engine::stream::Part<Self::Picture>> = parts
                .iter()
                .map(|p| match p {
                    engine::stream::Part::Text(ids) => {
                        engine::stream::Part::Text(ids.iter().map(|&t| if t < v { t } else { 2 + t % (v - 100) }).collect())
                    }
                    engine::stream::Part::Picture(e) => engine::stream::Part::Picture(*e),
                })
                .collect();
            self.inner.read(&folded)
        }
        fn write(&mut self) -> anyhow::Result<u32> { self.inner.write() }
        fn chance(&mut self, token: u32) -> anyhow::Result<f32> {
            let t = if token < self.vocab { token } else { 2 + token % (self.vocab - 100) };
            self.inner.chance(t)
        }
        fn mark(&mut self) -> Self::Mark { self.inner.mark() }
        fn unmark(&mut self, mark: Self::Mark) { self.inner.unmark(mark) }
        fn back(&mut self, to: Self::Mark) -> anyhow::Result<()> { self.inner.back(to) }
        fn context_tokens(&self) -> usize { self.inner.context_tokens() }
        fn episode_tokens(&self) -> usize { self.inner.episode_tokens() }
        fn set_base(&mut self) -> anyhow::Result<()> { self.inner.set_base() }
        fn restart(&mut self) -> anyhow::Result<()> { self.inner.restart() }
        fn set_episode(&mut self) -> anyhow::Result<()> { self.inner.set_episode() }
        fn restart_episode(&mut self) -> anyhow::Result<()> { self.inner.restart_episode() }
    }

    let mut stream = Stream::new(FoldMind { inner: m_mind, vocab }, tok.clone(), &sys, Settings::default(), None).unwrap();
    stream.deliver(Event::Frame(Frame { at: 0.0, image: Arc::new(img) }), 0.0).unwrap();
    stream.deliver(Event::Typed("Check wifi".into()), 0.01).unwrap();
    let mut steps = 0;
    while steps < 40 {
        let (worked, _out) = stream.step(0.05 + steps as f64 * 0.05).unwrap();
        steps += 1;
        if !worked && steps > 10 {
            break;
        }
    }
    assert!(stream.mind.context_tokens() > sys.len());
    eprintln!("M3 Stream<MlxMind> ran {steps} steps cleanly (context = {} tok)", stream.mind.context_tokens());
}
