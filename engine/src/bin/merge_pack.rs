//! Offline LoRA merger and `.lvlm` v1 aligned BF16/F32 checkpoint packer (Stage B2).
//!
//! Usage:
//!   merge-pack --model /workspace/qwen4 \
//!              [--adapter /workspace/e8-clean-sft/adapter-e8-clean.safetensors] \
//!              --out /workspace/qwen4-e8-packed \
//!              [--device cuda --dtype bf16] [--verify]

use anyhow::{Context, Result, bail, ensure};
use candle_core::DType;
use engine::config::Config;
use engine::lvlm::{DEFAULT_TARGET_SLAB_BYTES, PackOptions, SLAB_ALIGN, pack_checkpoint, sha256_file};
use engine::model::Model;
use engine::ops::default_ops;
use engine::vision::Vision;
use engine::weights::{Weights, place};
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut model_dir: Option<PathBuf> = None;
    let mut adapter_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut device = "cpu".to_string();
    let mut dtype = "bf16".to_string();
    let mut revision: Option<String> = None;
    let mut slab_bytes = DEFAULT_TARGET_SLAB_BYTES;
    let mut slab_align = SLAB_ALIGN;
    let mut verify = false;

    while let Some(a) = args.next() {
        if a == "--verify" {
            verify = true;
            continue;
        }
        let val = args.next().with_context(|| format!("{a} needs a value"))?;
        match a.as_str() {
            "--model" => model_dir = Some(PathBuf::from(val)),
            "--adapter" => adapter_path = Some(PathBuf::from(val)),
            "--out" => out_dir = Some(PathBuf::from(val)),
            "--device" => device = val,
            "--dtype" => dtype = val,
            "--revision" => revision = Some(val),
            "--slab-mb" => slab_bytes = val.parse::<usize>()? * 1024 * 1024,
            "--slab-align" => slab_align = val.parse::<usize>()?,
            _ => bail!("unknown option {a}"),
        }
    }

    let model_dir = model_dir.context("--model DIR is required")?;
    let out_dir = out_dir.context("--out DIR is required")?;

    let t0 = Instant::now();
    let (dev, dt) = place(&device, &dtype)?;
    let config = Config::load(&model_dir)?;
    let mut weights = Weights::open(&model_dir, &dev, dt)?;
    let adapter_sha256 = if let Some(ap) = adapter_path.as_deref() {
        let sha = sha256_file(ap)?;
        weights = weights.with_adapter(ap)?;
        Some(sha)
    } else {
        None
    };

    let opts = PackOptions {
        target_slab_bytes: slab_bytes,
        revision,
        adapter_sha256,
        slab_align,
    };
    let manifest = pack_checkpoint(&model_dir, &config, &weights, &out_dir, &opts)?;
    let total_gpu: u64 = manifest.gpu_slabs.iter().map(|s| s.byte_len).sum();
    let total_ng = manifest.ngram_file.as_ref().map_or(0, |n| n.byte_len);
    println!(
        "packed {} tensors into {} GPU slabs ({:.2} GiB) + ngram ({:.2} GiB) at {} in {:.1} s",
        manifest.tensors.len(),
        manifest.gpu_slabs.len(),
        total_gpu as f64 / (1024.0 * 1024.0 * 1024.0),
        total_ng as f64 / (1024.0 * 1024.0 * 1024.0),
        out_dir.display(),
        t0.elapsed().as_secs_f64()
    );

    if verify {
        let tv = Instant::now();
        let ids: Vec<u32> = (1..=8).map(|i| i % (config.text_config.vocab_size as u32)).collect();
        let pos: [Vec<u32>; 3] = [(0..ids.len() as u32).collect(), (0..ids.len() as u32).collect(), (0..ids.len() as u32).collect()];
        let img = {
            let unit = config.vision_config.patch_size * config.vision_config.spatial_merge_size;
            engine::vision::Image::new(
                unit * 2,
                unit * 2,
                (0..unit * 2 * unit * 2 * 3).map(|i| ((i * 29 + 17) % 251) as u8).collect(),
            )?
        };
        // Evaluate reference model & vision first, move outputs to CPU, and drop reference weights BEFORE
        // loading packed weights so verification never requires 2x GPU VRAM (> 141 GB H200).
        let (h_ref, p_ref) = {
            let m_ref = Model::load(&config, &weights, default_ops(&dev))?;
            let v_ref = Vision::load(&config, &weights)?;
            let mut s_ref = m_ref.start()?;
            let h = m_ref
                .read(&m_ref.embed(&ids)?, &ids, &pos, &mut s_ref, None)?
                .to_dtype(DType::F32)?
                .to_device(&candle_core::Device::Cpu)?;
            let p = v_ref
                .encode(&v_ref.prepare(&img)?)?
                .to_dtype(DType::F32)?
                .to_device(&candle_core::Device::Cpu)?;
            (h, p)
        };
        drop(weights);

        let packed_w = Weights::open_with_progress(&out_dir, &dev, dt, None, true)?;
        let m_pk = Model::load(&config, &packed_w, default_ops(&dev))?;
        let v_pk = Vision::load(&config, &packed_w)?;
        let mut s_pk = m_pk.start()?;
        let h_pk = m_pk
            .read(&m_pk.embed(&ids)?, &ids, &pos, &mut s_pk, None)?
            .to_dtype(DType::F32)?
            .to_device(&candle_core::Device::Cpu)?;
        let max_diff = (h_ref - h_pk)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        ensure!(max_diff == 0.0, "packed model hidden-state mismatch: max_diff={max_diff}");

        let p_pk = v_pk
            .encode(&v_pk.prepare(&img)?)?
            .to_dtype(DType::F32)?
            .to_device(&candle_core::Device::Cpu)?;
        let v_diff = (p_ref - p_pk)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        ensure!(v_diff == 0.0, "packed vision mismatch: max_diff={v_diff}");
        println!("verified bit-exact parity (text max_diff=0.0, vision max_diff=0.0) in {:.2} s", tv.elapsed().as_secs_f64());
    }
    Ok(())
}
