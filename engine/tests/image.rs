//! Step 3: images, positions and the vision encoder against the official Qwen4 code.

mod common;
use candle_core::{DType, Device, Tensor};
use common::*;
use engine::config::Config;
use engine::model::{Positions, Trace};
use engine::vision::{Image, Patches, Vision, image_positions, some_positions};
use engine::weights::Weights;

fn picture(t: &Tensor) -> Image {
    let (h, w, _) = t.dims3().unwrap();
    Image::new(w, h, t.flatten_all().unwrap().to_vec1().unwrap()).unwrap()
}

#[test]
fn preparation_matches() {
    let t = tiny();
    let vision = Vision::load(&t.config, &t.weights).unwrap();
    let gold = candle_core::safetensors::load(assets("tiny").join("images.safetensors"), &Device::Cpu).unwrap();
    for i in 0..2 {
        let want = &gold[&format!("patches{i}")];
        let p = vision.prepare(&picture(&gold[&format!("rgb{i}")])).unwrap();
        let got = Tensor::from_vec(p.values, want.dims(), &Device::Cpu).unwrap();
        let (worst, _) = gap(&got, want);
        assert!(worst < 1e-6, "image {i} is off by {worst}");
    }
}

#[test]
fn text_with_images_matches() {
    let t = tiny();
    let vision = Vision::load(&t.config, &t.weights).unwrap();
    let ids = ids(&t.gold["image.ids"]);
    let grids: Vec<Vec<i64>> = t.gold["image.grids"].to_vec2().unwrap();
    let all: Vec<Vec<f32>> = t.gold["image.patches"].to_vec2().unwrap();
    let mut at = 0;
    let features: Vec<Tensor> = grids
        .iter()
        .map(|g| {
            let (rows, cols) = (g[1] as usize, g[2] as usize);
            let values = all[at..at + rows * cols].concat();
            at += rows * cols;
            vision.encode(&Patches { values, rows, cols, only: None }).unwrap()
        })
        .collect();
    let (_, off) = gap(&Tensor::cat(&features, 0).unwrap(), &t.gold["image.features"]);
    assert!(off < 1e-4, "image features are off by {off}");

    // Text around the images, with each image's tokens in place of its placeholders.
    let (mut parts, mut pos, mut next): (Vec<Tensor>, Positions, u32) = (vec![], Default::default(), 0);
    let (mut i, mut image) = (0, 0);
    while i < ids.len() {
        let (p, n) = if ids[i] == t.config.image_token_id {
            let (rows, cols) = (grids[image][1] as usize / 2, grids[image][2] as usize / 2);
            parts.push(features[image].clone());
            image += 1;
            let (p, after) = image_positions(next, rows, cols);
            next = after;
            (p, rows * cols)
        } else {
            parts.push(t.model.embed(&ids[i..i + 1]).unwrap());
            next += 1;
            ([vec![next - 1], vec![next - 1], vec![next - 1]], 1)
        };
        (0..3).for_each(|a| pos[a].extend(&p[a]));
        i += n;
    }
    let want: Vec<Vec<i64>> = t.gold["image.positions"].to_vec2().unwrap();
    for a in 0..3 {
        assert_eq!(pos[a].iter().map(|&x| x as i64).collect::<Vec<_>>(), want[a], "positions, axis {a}");
    }
    let (mut trace, mut state) = (Trace::new(), t.model.start().unwrap());
    let h = t.model.read(&Tensor::cat(&parts, 0).unwrap(), &ids, &pos, &mut state, Some(&mut trace)).unwrap();
    trace.insert("logits".into(), t.model.logits(&h).unwrap());
    for (name, got) in &trace {
        let (_, off) = gap(got, &t.gold[&format!("image.{name}")]);
        assert!(off < 1e-4, "{name} is off by {off}");
    }
}

/// The engine shows the model some squares of the screen and not the rest. Given every square, that is the whole
/// picture, value for value. Given a few, each still has the place and the position it has on the whole screen.
#[test]
fn some_squares_of_a_picture_keep_their_places() {
    let t = tiny();
    let vision = Vision::load(&t.config, &t.weights).unwrap();
    let gold = candle_core::safetensors::load(assets("tiny").join("images.safetensors"), &Device::Cpu).unwrap();
    let img = picture(&gold["rgb0"]);
    let (cols, rows) = (img.width / vision.unit(), img.height / vision.unit());
    let whole = vision.prepare(&img).unwrap();
    let all = vision.prepare_only(&img, &(0..rows * cols).collect::<Vec<_>>()).unwrap();
    assert!(all.values == whole.values && (all.rows, all.cols) == (whole.rows, whole.cols));
    assert_eq!(gap(&vision.encode(&all).unwrap(), &vision.encode(&whole).unwrap()).0, 0.0);

    // The last square and the second, in that order.
    let some = [rows * cols - 1, 1];
    let part = vision.prepare_only(&img, &some).unwrap();
    let each = whole.values.len() / (rows * cols);
    for (n, token) in some.iter().enumerate() {
        assert!(part.values[n * each..(n + 1) * each] == whole.values[token * each..(token + 1) * each], "square {token} holds other pixels");
    }
    assert_eq!(vision.encode(&part).unwrap().dims()[0], 2);
    let ((all_at, after), (some_at, some_after)) = (image_positions(7, rows, cols), some_positions(7, rows, cols, &some));
    for axis in 0..3 {
        assert_eq!(some_at[axis], some.map(|token| all_at[axis][token]));
    }
    assert_eq!(some_after, after, "the text after it goes on where it would after the whole picture");
    assert!(vision.prepare_only(&img, &[rows * cols]).is_err());
    // Alone, a square is encoded without its surroundings, so its values are not those it has in the whole picture.
    // This is what the real model has to be tried on.
    let alone = vision.encode(&vision.prepare_only(&img, &[1]).unwrap()).unwrap();
    let within = vision.encode(&whole).unwrap().narrow(0, 1, 1).unwrap();
    println!("one square encoded alone differs from itself in the whole picture by {:.1e}", gap(&alone, &within).1);
}

/// Size of the whole difference, relative to the size of the whole answer.
fn overall(got: &Tensor, want: &Tensor) -> f64 {
    let f = |t: &Tensor| t.to_dtype(DType::F64).unwrap().sqr().unwrap().sum_all().unwrap().to_scalar::<f64>().unwrap().sqrt();
    f(&(got - want).unwrap()) / f(want)
}

/// The real encoder, on 20 drawn screens. Slow, so it runs only when asked for:
/// `cargo test --release --features accelerate --test image -- --ignored --nocapture`.
///
/// Single values can be off by up to 0.5% through rounding alone: the official code differs that much from itself in
/// 64-bit (`reference/check_rounding.py`). So the whole answer has to be within 0.01%, and where the 64-bit answer is
/// known, ours must be about as close to it as the official 32-bit one.
#[test]
#[ignore]
fn real_encoder_matches() {
    let config = Config::load(&assets("qwen4")).unwrap();
    let weights = Weights::open(&assets("vision"), &Device::Cpu, DType::F32).unwrap();
    let vision = Vision::load(&config, &weights).unwrap();
    let load = |name: &str| candle_core::safetensors::load(assets("vision").join(name), &Device::Cpu).unwrap();
    let (gold, exact) = (load("gold.safetensors"), load("exact.safetensors"));
    for i in 0..20 {
        let img = picture(&gold[&format!("{i:02}.rgb")]);
        let start = std::time::Instant::now();
        let got = vision.encode(&vision.prepare(&img).unwrap()).unwrap();
        let took = start.elapsed();
        let name = format!("{i:02}.tokens");
        let off = overall(&got, &gold[&name]);
        print!("{i:02} {:4} x {:4}  overall {off:.1e}  ({took:.1?})", img.width, img.height);
        assert!(off < 1e-4, "screen {i} is off by {off}");
        if let Some(exact) = exact.get(&name) {
            let (ours, official) = (overall(&got, exact), overall(&gold[&name], exact));
            print!("  from the 64-bit answer: ours {ours:.1e}, official {official:.1e}");
            assert!(ours < 3.0 * official, "screen {i}: ours is off by {ours}, the official code by {official}");
        }
        println!();
    }
}
