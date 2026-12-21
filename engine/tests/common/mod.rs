#![allow(dead_code)]
use candle_core::{DType, Device, Tensor};
use engine::{config::Config, model::Model, ops::CandleOps, weights::Weights};
use std::{collections::HashMap, path::PathBuf, sync::Arc};

pub fn assets(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets").join(name)
}

pub struct Tiny {
    pub config: Config,
    pub weights: Weights,
    pub model: Model,
    pub gold: HashMap<String, Tensor>,
}

pub fn tiny() -> Tiny {
    let dir = assets("tiny");
    let config = Config::load(&dir).unwrap();
    // ENGINE_DEVICE and ENGINE_DTYPE run the same tests where and how the real model runs. The answer key is 32-bit.
    let var = |name: &str, or: &str| std::env::var(name).unwrap_or(or.into());
    let (device, dtype) = engine::weights::place(&var("ENGINE_DEVICE", "cpu"), &var("ENGINE_DTYPE", "f32")).unwrap();
    let weights = Weights::open(&dir, &device, dtype).unwrap();
    let model = Model::load(&config, &weights, Arc::new(CandleOps)).unwrap();
    let gold = candle_core::safetensors::load(dir.join("gold.safetensors"), &Device::Cpu).unwrap();
    Tiny { config, weights, model, gold }
}

pub fn ids(t: &Tensor) -> Vec<u32> {
    t.to_dtype(DType::U32).unwrap().to_vec1().unwrap()
}

/// Largest difference, and the same relative to the typical size of `want`.
pub fn gap(got: &Tensor, want: &Tensor) -> (f32, f32) {
    assert_eq!(got.dims(), want.dims());
    if want.elem_count() == 0 {
        return (0.0, 0.0);
    }
    let f = |t: &Tensor| t.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let (a, b) = (f(got), f(want));
    let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
    assert!(a.iter().all(|x| x.is_finite()), "result is not finite");
    let size = (b.iter().map(|x| x * x).sum::<f32>() / b.len() as f32).sqrt();
    (worst, worst / size.max(1e-12))
}
