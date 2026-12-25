//! Parity, causal-streaming, and epoch barge-in tests for `Qwen3-TTS-12Hz`.
//!
//! Builds tiny deterministic F32 checkpoints in pure Rust matching exact official Hugging Face
//! `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` and `1.7B-CustomVoice` (`small_to_mtp_projection`)
//! safetensors layouts—zero Python or network required.

use anyhow::Result;
use candle_core::{DType, Device, Tensor, safetensors::save};
use engine::hear::{from_bytes, wav};
use engine::speak::{RATE, Voice, VoiceCmd, VoiceConfig, run_worker, write_wav};
use engine::stream::Out;
use engine::tts::caramel::{Caramel2, CaramelConfig};
use engine::tts::{Qwen3Tts, Sampling, sanitize_for_tts};
use engine::wire::receive;
use std::collections::HashMap;
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

/// Deterministic pseudo-random F32 tensor for reproducible tiny checkpoints.
fn det_tensor(shape: &[usize], seed: &mut u64, scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u = ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64);
        vals.push(((u * 2.0 - 1.0) as f32) * scale);
    }
    Tensor::from_vec(vals, shape, &Device::Cpu).unwrap()
}

fn ones(shape: &[usize]) -> Tensor {
    Tensor::ones(shape, DType::F32, &Device::Cpu).unwrap()
}

fn zeros(shape: &[usize]) -> Tensor {
    Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap()
}

fn build_tiny_checkpoint(tag: &str, with_mtp_proj: bool) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("live_vlm_qwen3_tts_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("speech_tokenizer"))?;

    let talker_hidden = if with_mtp_proj { 32 } else { 16 };
    let talker_inter = talker_hidden * 2;
    let cp_hidden = 16;
    let cp_inter = 32;
    let text_hidden = 32;
    let text_vocab = 64;
    let codec_vocab = 48;
    let cp_vocab = 32;
    let n_q = 4;
    let num_heads = 4;
    let num_kv_heads = 2;
    let head_dim = 8;

    let cfg = serde_json::json!({
        "architectures": ["Qwen3TTSForConditionalGeneration"],
        "assistant_token_id": 60,
        "im_start_token_id": 61,
        "im_end_token_id": 62,
        "tts_pad_token_id": 57,
        "tts_bos_token_id": 58,
        "tts_eos_token_id": 59,
        "model_type": "qwen3_tts",
        "tokenizer_type": "qwen3_tts_tokenizer_12hz",
        "tts_model_size": if with_mtp_proj { "1b7" } else { "0b6" },
        "tts_model_type": "custom_voice",
        "talker_config": {
            "attention_bias": false,
            "code_predictor_config": {
                "attention_bias": false,
                "head_dim": head_dim,
                "hidden_size": cp_hidden,
                "intermediate_size": cp_inter,
                "num_attention_heads": num_heads,
                "num_code_groups": n_q,
                "num_hidden_layers": 2,
                "num_key_value_heads": num_kv_heads,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "vocab_size": cp_vocab
            },
            "codec_pad_id": 32,
            "codec_bos_id": 33,
            "codec_eos_token_id": 34,
            "codec_think_id": 35,
            "codec_nothink_id": 36,
            "codec_think_bos_id": 37,
            "codec_think_eos_id": 38,
            "codec_language_id": { "english": 39 },
            "spk_id": { "ryan": 40 },
            "spk_is_dialect": { "ryan": false },
            "head_dim": head_dim,
            "hidden_size": talker_hidden,
            "intermediate_size": talker_inter,
            "num_attention_heads": num_heads,
            "num_code_groups": n_q,
            "num_hidden_layers": 2,
            "num_key_value_heads": num_kv_heads,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "text_hidden_size": text_hidden,
            "text_vocab_size": text_vocab,
            "vocab_size": codec_vocab
        }
    });
    std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;

    // Minimal byte-level BPE vocab matching GPT-2 byte encoding.
    let mut vocab = serde_json::Map::new();
    for (idx, b) in (b'!'..b'U').enumerate() {
        vocab.insert((b as char).to_string(), serde_json::json!(idx));
    }
    vocab.insert("Ġ".into(), serde_json::json!(52));
    vocab.insert("Ċ".into(), serde_json::json!(53));
    vocab.insert("user".into(), serde_json::json!(54));
    vocab.insert("hi".into(), serde_json::json!(55));
    vocab.insert("ok".into(), serde_json::json!(56));
    vocab.insert("<|tts_pad|>".into(), serde_json::json!(57));
    vocab.insert("<|tts_bos|>".into(), serde_json::json!(58));
    vocab.insert("<|tts_eos|>".into(), serde_json::json!(59));
    vocab.insert("assistant".into(), serde_json::json!(60));
    vocab.insert("<|im_start|>".into(), serde_json::json!(61));
    vocab.insert("<|im_end|>".into(), serde_json::json!(62));
    vocab.insert("<|endoftext|>".into(), serde_json::json!(63));
    std::fs::write(dir.join("vocab.json"), serde_json::to_string(&vocab)?)?;
    std::fs::write(dir.join("merges.txt"), "#version: 0.2\nh i\no k\n")?;
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"added_tokens_decoder":{}}"#)?;

    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut t: HashMap<String, Tensor> = HashMap::new();
    t.insert("talker.model.text_embedding.weight".into(), det_tensor(&[text_vocab, text_hidden], &mut seed, 0.05));
    t.insert("talker.model.codec_embedding.weight".into(), det_tensor(&[codec_vocab, talker_hidden], &mut seed, 0.05));
    t.insert("talker.text_projection.linear_fc1.weight".into(), det_tensor(&[text_hidden, text_hidden], &mut seed, 0.05));
    t.insert("talker.text_projection.linear_fc1.bias".into(), zeros(&[text_hidden]));
    t.insert("talker.text_projection.linear_fc2.weight".into(), det_tensor(&[talker_hidden, text_hidden], &mut seed, 0.05));
    t.insert("talker.text_projection.linear_fc2.bias".into(), zeros(&[talker_hidden]));
    t.insert("talker.codec_head.weight".into(), det_tensor(&[codec_vocab, talker_hidden], &mut seed, 0.05));
    t.insert("talker.model.norm.weight".into(), ones(&[talker_hidden]));
    for i in 0..2 {
        let p = format!("talker.model.layers.{i}");
        t.insert(format!("{p}.input_layernorm.weight"), ones(&[talker_hidden]));
        t.insert(format!("{p}.post_attention_layernorm.weight"), ones(&[talker_hidden]));
        t.insert(format!("{p}.self_attn.q_proj.weight"), det_tensor(&[num_heads * head_dim, talker_hidden], &mut seed, 0.05));
        t.insert(format!("{p}.self_attn.k_proj.weight"), det_tensor(&[num_kv_heads * head_dim, talker_hidden], &mut seed, 0.05));
        t.insert(format!("{p}.self_attn.v_proj.weight"), det_tensor(&[num_kv_heads * head_dim, talker_hidden], &mut seed, 0.05));
        t.insert(format!("{p}.self_attn.o_proj.weight"), det_tensor(&[talker_hidden, num_heads * head_dim], &mut seed, 0.05));
        t.insert(format!("{p}.self_attn.q_norm.weight"), ones(&[head_dim]));
        t.insert(format!("{p}.self_attn.k_norm.weight"), ones(&[head_dim]));
        t.insert(format!("{p}.mlp.gate_proj.weight"), det_tensor(&[talker_inter, talker_hidden], &mut seed, 0.05));
        t.insert(format!("{p}.mlp.up_proj.weight"), det_tensor(&[talker_inter, talker_hidden], &mut seed, 0.05));
        t.insert(format!("{p}.mlp.down_proj.weight"), det_tensor(&[talker_hidden, talker_inter], &mut seed, 0.05));
    }

    if with_mtp_proj {
        t.insert("talker.code_predictor.small_to_mtp_projection.weight".into(), det_tensor(&[cp_hidden, talker_hidden], &mut seed, 0.05));
        t.insert("talker.code_predictor.small_to_mtp_projection.bias".into(), zeros(&[cp_hidden]));
    }
    t.insert("talker.code_predictor.model.norm.weight".into(), ones(&[cp_hidden]));
    for q in 0..(n_q - 1) {
        t.insert(format!("talker.code_predictor.model.codec_embedding.{q}.weight"), det_tensor(&[cp_vocab, talker_hidden], &mut seed, 0.05));
        t.insert(format!("talker.code_predictor.lm_head.{q}.weight"), det_tensor(&[cp_vocab, cp_hidden], &mut seed, 0.05));
    }
    for i in 0..2 {
        let p = format!("talker.code_predictor.model.layers.{i}");
        t.insert(format!("{p}.input_layernorm.weight"), ones(&[cp_hidden]));
        t.insert(format!("{p}.post_attention_layernorm.weight"), ones(&[cp_hidden]));
        t.insert(format!("{p}.self_attn.q_proj.weight"), det_tensor(&[num_heads * head_dim, cp_hidden], &mut seed, 0.05));
        t.insert(format!("{p}.self_attn.k_proj.weight"), det_tensor(&[num_kv_heads * head_dim, cp_hidden], &mut seed, 0.05));
        t.insert(format!("{p}.self_attn.v_proj.weight"), det_tensor(&[num_kv_heads * head_dim, cp_hidden], &mut seed, 0.05));
        t.insert(format!("{p}.self_attn.o_proj.weight"), det_tensor(&[cp_hidden, num_heads * head_dim], &mut seed, 0.05));
        t.insert(format!("{p}.self_attn.q_norm.weight"), ones(&[head_dim]));
        t.insert(format!("{p}.self_attn.k_norm.weight"), ones(&[head_dim]));
        t.insert(format!("{p}.mlp.gate_proj.weight"), det_tensor(&[cp_inter, cp_hidden], &mut seed, 0.05));
        t.insert(format!("{p}.mlp.up_proj.weight"), det_tensor(&[cp_inter, cp_hidden], &mut seed, 0.05));
        t.insert(format!("{p}.mlp.down_proj.weight"), det_tensor(&[cp_hidden, cp_inter], &mut seed, 0.05));
    }
    save(&t, dir.join("model.safetensors"))?;

    let dec_cfg = serde_json::json!({
        "output_sample_rate": RATE,
        "decode_upsample_rate": 8,
        "decoder_config": {
            "latent_dim": 24,
            "codebook_dim": 16,
            "codebook_size": cp_vocab,
            "decoder_dim": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "head_dim": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_hidden_layers": 2,
            "num_quantizers": n_q,
            "num_semantic_quantizers": 1,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "sliding_window": 4,
            "upsample_rates": [2, 2],
            "upsampling_ratios": [2]
        }
    });
    std::fs::write(dir.join("speech_tokenizer").join("config.json"), serde_json::to_string_pretty(&dec_cfg)?)?;

    let mut d: HashMap<String, Tensor> = HashMap::new();
    d.insert("decoder.quantizer.rvq_first.output_proj.weight".into(), det_tensor(&[16, 8, 1], &mut seed, 0.1));
    d.insert("decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage".into(), ones(&[cp_vocab]));
    d.insert("decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum".into(), det_tensor(&[cp_vocab, 8], &mut seed, 0.2));
    d.insert("decoder.quantizer.rvq_rest.output_proj.weight".into(), det_tensor(&[16, 8, 1], &mut seed, 0.1));
    for q in 0..(n_q - 1) {
        d.insert(format!("decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.cluster_usage"), ones(&[cp_vocab]));
        d.insert(format!("decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.embedding_sum"), det_tensor(&[cp_vocab, 8], &mut seed, 0.2));
    }
    d.insert("decoder.pre_conv.conv.weight".into(), det_tensor(&[24, 16, 3], &mut seed, 0.05));
    d.insert("decoder.pre_conv.conv.bias".into(), det_tensor(&[24], &mut seed, 0.02));
    d.insert("decoder.pre_transformer.input_proj.weight".into(), det_tensor(&[16, 24], &mut seed, 0.05));
    d.insert("decoder.pre_transformer.input_proj.bias".into(), det_tensor(&[16], &mut seed, 0.02));
    d.insert("decoder.pre_transformer.output_proj.weight".into(), det_tensor(&[24, 16], &mut seed, 0.05));
    d.insert("decoder.pre_transformer.output_proj.bias".into(), det_tensor(&[24], &mut seed, 0.02));
    d.insert("decoder.pre_transformer.norm.weight".into(), ones(&[16]));
    for i in 0..2 {
        let p = format!("decoder.pre_transformer.layers.{i}");
        d.insert(format!("{p}.input_layernorm.weight"), ones(&[16]));
        d.insert(format!("{p}.post_attention_layernorm.weight"), ones(&[16]));
        d.insert(format!("{p}.self_attn.q_proj.weight"), det_tensor(&[16, 16], &mut seed, 0.05));
        d.insert(format!("{p}.self_attn.k_proj.weight"), det_tensor(&[16, 16], &mut seed, 0.05));
        d.insert(format!("{p}.self_attn.v_proj.weight"), det_tensor(&[16, 16], &mut seed, 0.05));
        d.insert(format!("{p}.self_attn.o_proj.weight"), det_tensor(&[16, 16], &mut seed, 0.05));
        d.insert(format!("{p}.self_attn_layer_scale.scale"), det_tensor(&[16], &mut seed, 0.1));
        d.insert(format!("{p}.mlp.gate_proj.weight"), det_tensor(&[32, 16], &mut seed, 0.05));
        d.insert(format!("{p}.mlp.up_proj.weight"), det_tensor(&[32, 16], &mut seed, 0.05));
        d.insert(format!("{p}.mlp.down_proj.weight"), det_tensor(&[16, 32], &mut seed, 0.05));
        d.insert(format!("{p}.mlp_layer_scale.scale"), det_tensor(&[16], &mut seed, 0.1));
    }
    d.insert("decoder.upsample.0.0.conv.weight".into(), det_tensor(&[24, 24, 2], &mut seed, 0.05));
    d.insert("decoder.upsample.0.0.conv.bias".into(), det_tensor(&[24], &mut seed, 0.02));
    d.insert("decoder.upsample.0.1.dwconv.conv.weight".into(), det_tensor(&[24, 1, 7], &mut seed, 0.05));
    d.insert("decoder.upsample.0.1.dwconv.conv.bias".into(), det_tensor(&[24], &mut seed, 0.02));
    d.insert("decoder.upsample.0.1.norm.weight".into(), ones(&[24]));
    d.insert("decoder.upsample.0.1.norm.bias".into(), det_tensor(&[24], &mut seed, 0.02));
    d.insert("decoder.upsample.0.1.pwconv1.weight".into(), det_tensor(&[96, 24], &mut seed, 0.05));
    d.insert("decoder.upsample.0.1.pwconv1.bias".into(), det_tensor(&[96], &mut seed, 0.02));
    d.insert("decoder.upsample.0.1.pwconv2.weight".into(), det_tensor(&[24, 96], &mut seed, 0.05));
    d.insert("decoder.upsample.0.1.pwconv2.bias".into(), det_tensor(&[24], &mut seed, 0.02));
    d.insert("decoder.upsample.0.1.gamma".into(), det_tensor(&[24], &mut seed, 0.1));

    d.insert("decoder.decoder.0.conv.weight".into(), det_tensor(&[32, 24, 7], &mut seed, 0.05));
    d.insert("decoder.decoder.0.conv.bias".into(), det_tensor(&[32], &mut seed, 0.02));
    for (idx, rate) in [2usize, 2].iter().enumerate() {
        let in_d = 32 >> idx;
        let out_d = 32 >> (idx + 1);
        let p = format!("decoder.decoder.{}.block", idx + 1);
        d.insert(format!("{p}.0.alpha"), det_tensor(&[in_d], &mut seed, 0.1));
        d.insert(format!("{p}.0.beta"), det_tensor(&[in_d], &mut seed, 0.1));
        d.insert(format!("{p}.1.conv.weight"), det_tensor(&[in_d, out_d, 2 * rate], &mut seed, 0.05));
        d.insert(format!("{p}.1.conv.bias"), det_tensor(&[out_d], &mut seed, 0.02));
        for r in 0..3 {
            let rp = format!("{p}.{}", r + 2);
            d.insert(format!("{rp}.act1.alpha"), det_tensor(&[out_d], &mut seed, 0.1));
            d.insert(format!("{rp}.act1.beta"), det_tensor(&[out_d], &mut seed, 0.1));
            d.insert(format!("{rp}.conv1.conv.weight"), det_tensor(&[out_d, out_d, 7], &mut seed, 0.05));
            d.insert(format!("{rp}.conv1.conv.bias"), det_tensor(&[out_d], &mut seed, 0.02));
            d.insert(format!("{rp}.act2.alpha"), det_tensor(&[out_d], &mut seed, 0.1));
            d.insert(format!("{rp}.act2.beta"), det_tensor(&[out_d], &mut seed, 0.1));
            d.insert(format!("{rp}.conv2.conv.weight"), det_tensor(&[out_d, out_d, 1], &mut seed, 0.05));
            d.insert(format!("{rp}.conv2.conv.bias"), det_tensor(&[out_d], &mut seed, 0.02));
        }
    }
    d.insert("decoder.decoder.3.alpha".into(), det_tensor(&[8], &mut seed, 0.1));
    d.insert("decoder.decoder.3.beta".into(), det_tensor(&[8], &mut seed, 0.1));
    d.insert("decoder.decoder.4.conv.weight".into(), det_tensor(&[1, 8, 7], &mut seed, 0.05));
    d.insert("decoder.decoder.4.conv.bias".into(), det_tensor(&[1], &mut seed, 0.02));
    save(&d, dir.join("speech_tokenizer").join("model.safetensors"))?;

    Ok(dir)
}

#[test]
fn causal_streaming_decoder_matches_batch_exact() -> Result<()> {
    let dir = build_tiny_checkpoint("dec_parity", false)?;
    let mut tts = Qwen3Tts::load(&dir, &Device::Cpu, DType::F32)?;

    // 12 frames exceeds `sliding_window = 4` AND the largest dilated residual receptive field,
    // exercising every causal buffer, overlap-add TransConv, and KV window eviction.
    let frames: Vec<Vec<u32>> = (0..12)
        .map(|t| vec![(t * 3 + 1) % 32, (t * 5 + 2) % 32, (t * 7 + 3) % 32, (t * 11 + 4) % 32])
        .collect();

    let batch_wav = tts.decoder.decode_batch(&frames)?;
    let mut state = tts.decoder.new_state();
    let mut stream_wav = Vec::new();
    for frame in &frames {
        let chunk = tts.decoder.decode_frame(frame, &mut state)?;
        assert_eq!(chunk.len(), tts.samples_per_frame());
        stream_wav.extend_from_slice(&chunk);
    }
    assert_eq!(batch_wav.len(), stream_wav.len());

    let max_diff = batch_wav
        .iter()
        .zip(&stream_wav)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "streaming vs batch decoder max abs diff {max_diff} >= 1e-4");

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn talker_and_code_predictor_work_for_0b6_and_1b7_layouts() -> Result<()> {
    for (tag, with_mtp_proj) in [("0b6", false), ("1b7", true)] {
        let dir = build_tiny_checkpoint(tag, with_mtp_proj)?;
        let mut tts = Qwen3Tts::load(&dir, &Device::Cpu, DType::F32)?
            .with_sampling(Sampling::greedy())
            .with_min_words(1);
        tts.max_frames_override = Some(6);

        // Offline synthesis + prefix cache reuse on second call
        let (codes_a, wav_a) = tts.synthesize("hi ok!", "ryan", Some("calm"))?;
        assert!(!codes_a.is_empty() && codes_a.len() <= 6);
        assert_eq!(wav_a.len(), codes_a.len() * tts.samples_per_frame());
        assert!(wav_a.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));

        let (codes_b, wav_b) = tts.synthesize("hi ok!", "ryan", Some("calm"))?;
        assert_eq!(codes_a, codes_b, "{tag}: cached prefix must produce identical greedy codes");
        assert_eq!(wav_a, wav_b, "{tag}: cached prefix must produce identical waveform");

        // Token-by-token streaming API (`Voice`)
        tts.begin("ryan", Some("calm"))?;
        let never = || false;
        let mut streamed = Vec::new();
        let mut on_chunk = |c: Vec<f32>| -> Result<()> {
            streamed.extend_from_slice(&c);
            Ok(())
        };
        for piece in ["hi ", "ok!"] {
            tts.push_text(piece, &never, &mut on_chunk)?;
        }
        tts.finish(&never, &mut on_chunk)?;
        assert!(!streamed.is_empty());
        assert_eq!(streamed.len() % tts.samples_per_frame(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
    Ok(())
}

struct MockVoice {
    chunks_per_push: usize,
    resets: Arc<AtomicU64>,
}

impl Voice for MockVoice {
    fn begin(&mut self, _speaker: &str, _instruct: Option<&str>) -> Result<()> {
        Ok(())
    }

    fn push_text(
        &mut self,
        _text: &str,
        cancelled: &dyn Fn() -> bool,
        on_chunk: &mut dyn FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()> {
        for i in 0..self.chunks_per_push {
            if cancelled() {
                break;
            }
            on_chunk(vec![0.25 * (i + 1) as f32; 64])?;
        }
        Ok(())
    }

    fn finish(
        &mut self,
        cancelled: &dyn Fn() -> bool,
        on_chunk: &mut dyn FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()> {
        if cancelled() {
            return Ok(());
        }
        on_chunk(vec![0.1; 64])?;
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.resets.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[test]
fn voice_worker_streams_and_respects_epoch_barge_in() -> Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let addr = listener.local_addr()?;
    let client = TcpStream::connect(addr)?;
    client.set_read_timeout(Some(Duration::from_secs(2)))?;
    let (server, _) = listener.accept()?;

    let back = Arc::new(Mutex::new(server));
    let epoch = Arc::new(AtomicU64::new(1));
    let speaking_until_ms = Arc::new(AtomicU64::new(0));
    let resets = Arc::new(AtomicU64::new(0));
    let (tx, rx) = mpsc::channel();

    let mut mock = MockVoice { chunks_per_push: 2, resets: resets.clone() };
    let cfg = VoiceConfig::default();
    let worker = std::thread::spawn(move || run_worker(&mut mock, &cfg, rx));

    tx.send(VoiceCmd::Client { back, epoch: epoch.clone(), speaking_until_ms: speaking_until_ms.clone(), start: Instant::now() })?;
    // Epoch 1 emits 2 chunks on Text + 1 on Flush
    tx.send(VoiceCmd::Text { epoch: 1, text: "Hello ".into() })?;
    tx.send(VoiceCmd::Flush { epoch: 1 })?;

    // Bump epoch to 2 (simulating instant barge-in) and enqueue stale epoch-1 text that must be dropped
    epoch.store(2, Ordering::SeqCst);
    tx.send(VoiceCmd::Cancel { new_epoch: 2 })?;
    tx.send(VoiceCmd::Text { epoch: 1, text: "stale ".into() })?;
    tx.send(VoiceCmd::Text { epoch: 2, text: "fresh ".into() })?;
    tx.send(VoiceCmd::Flush { epoch: 2 })?;
    drop(tx);
    worker.join().unwrap();

    let mut reader = std::io::BufReader::new(client);
    let mut got_epochs = Vec::new();
    while let Ok((out, payload)) = receive::<Out>(&mut reader) {
        if let Out::Sound { epoch: ep } = out {
            let pcm = from_bytes(&payload);
            assert_eq!(pcm.len(), 64);
            got_epochs.push(ep);
        }
    }
    // Epoch 2 must have emitted 3 chunks (2 from push_text + 1 from finish), and no epoch-1 chunk may follow epoch-2.
    assert_eq!(got_epochs.iter().filter(|&&e| e == 2).count(), 3);
    let first_two = got_epochs.iter().position(|&e| e == 2).unwrap();
    assert!(got_epochs[first_two..].iter().all(|&e| e == 2), "stale epoch-1 chunk leaked after epoch 2: {got_epochs:?}");
    assert!(resets.load(Ordering::SeqCst) >= 1);
    Ok(())
}

#[test]
fn sanitize_and_wav_roundtrip() -> Result<()> {
    assert_eq!(sanitize_for_tts("## **Done**\nOpened `Settings`."), "Done Opened Settings.");
    assert_eq!(sanitize_for_tts("Done — that’s closed…  now!"), "Done, that's closed... now!");
    let samples: Vec<f32> = (0..480).map(|i| (i as f32 * 0.05).sin() * 0.7).collect();
    let bytes = write_wav(&samples, RATE as u32);
    let decoded = wav(&bytes)?;
    assert_eq!(decoded.len(), samples.len());
    assert!(decoded.iter().zip(&samples).all(|(a, b)| (a - b).abs() < 1e-3));
    Ok(())
}

fn build_tiny_caramel_checkpoint(tag: &str) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("live_vlm_caramel2_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;

    let h = 16usize;
    let inter = 32usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 4usize;
    let local_h = 8usize;
    let local_inter = 16usize;
    let local_heads = 2usize;
    let local_hd = 4usize;
    let feat_dim = 8usize;
    let patch_size = 4usize;
    let fsq_dim = 4usize;
    let vocab_size = 128usize;
    let ref_len = 6usize;

    let cfg = serde_json::json!({
        "model": "caramel-2",
        "sample_rate": 48000,
        "patch_size": patch_size,
        "feat_dim": feat_dim,
        "max_length": 256,
        "fsq_dim": fsq_dim,
        "fsq_scale": 9,
        "backbone": {
            "vocab_size": vocab_size,
            "hidden_size": h,
            "intermediate_size": inter,
            "num_layers": 2,
            "num_heads": heads,
            "num_kv_heads": kv_heads,
            "head_dim": head_dim,
            "rms_eps": 1e-5,
            "rope_theta": 10000.0,
            "max_pos": 256,
            "rope_orig_max_pos": 256,
            "rope_short_factor": [1.0, 1.0],
            "rope_long_factor": [1.0, 1.0],
            "residual_layers": 1,
            "residual_no_rope": true
        },
        "encoder": {
            "hidden_size": local_h,
            "intermediate_size": local_inter,
            "num_layers": 1,
            "num_heads": local_heads,
            "head_dim": local_hd
        },
        "flow": {
            "hidden_size": local_h,
            "intermediate_size": local_inter,
            "num_layers": 1,
            "num_heads": local_heads,
            "head_dim": local_hd
        },
        "vocoder_rates": [2, 2]
    });
    std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;

    let tok = serde_json::json!({
        "model": {
            "type": "BPE",
            "vocab": {
                "<unk>": 0, "<s>": 1, "▁": 2, "h": 3, "i": 4, "o": 5, "k": 6,
                "▁hi": 7, "▁ok": 8, "!": 9, ".": 10
            },
            "merges": ["▁ h", "▁h i", "▁ o", "▁o k"]
        }
    });
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_string(&tok)?)?;

    let mut seed = 0xCAFE_BABE_1234_5678u64;
    let mut m: HashMap<String, Tensor> = HashMap::new();
    m.insert("base_lm.embed_tokens.weight".into(), det_tensor(&[vocab_size, h], &mut seed, 0.05));
    m.insert("base_lm.norm.weight".into(), ones(&[h]));
    for i in 0..2 {
        let p = format!("base_lm.layers.{i}");
        m.insert(format!("{p}.input_layernorm.weight"), ones(&[h]));
        m.insert(format!("{p}.post_attention_layernorm.weight"), ones(&[h]));
        m.insert(format!("{p}.self_attn.q_proj.weight"), det_tensor(&[heads * head_dim, h], &mut seed, 0.05));
        m.insert(format!("{p}.self_attn.k_proj.weight"), det_tensor(&[kv_heads * head_dim, h], &mut seed, 0.05));
        m.insert(format!("{p}.self_attn.v_proj.weight"), det_tensor(&[kv_heads * head_dim, h], &mut seed, 0.05));
        m.insert(format!("{p}.self_attn.o_proj.weight"), det_tensor(&[h, heads * head_dim], &mut seed, 0.05));
        m.insert(format!("{p}.mlp.gate_proj.weight"), det_tensor(&[inter, h], &mut seed, 0.05));
        m.insert(format!("{p}.mlp.up_proj.weight"), det_tensor(&[inter, h], &mut seed, 0.05));
        m.insert(format!("{p}.mlp.down_proj.weight"), det_tensor(&[h, inter], &mut seed, 0.05));
    }
    m.insert("residual_lm.norm.weight".into(), ones(&[h]));
    {
        let p = "residual_lm.layers.0";
        m.insert(format!("{p}.input_layernorm.weight"), ones(&[h]));
        m.insert(format!("{p}.post_attention_layernorm.weight"), ones(&[h]));
        m.insert(format!("{p}.self_attn.q_proj.weight"), det_tensor(&[heads * head_dim, h], &mut seed, 0.05));
        m.insert(format!("{p}.self_attn.k_proj.weight"), det_tensor(&[kv_heads * head_dim, h], &mut seed, 0.05));
        m.insert(format!("{p}.self_attn.v_proj.weight"), det_tensor(&[kv_heads * head_dim, h], &mut seed, 0.05));
        m.insert(format!("{p}.self_attn.o_proj.weight"), det_tensor(&[h, heads * head_dim], &mut seed, 0.05));
        m.insert(format!("{p}.mlp.gate_proj.weight"), det_tensor(&[inter, h], &mut seed, 0.05));
        m.insert(format!("{p}.mlp.up_proj.weight"), det_tensor(&[inter, h], &mut seed, 0.05));
        m.insert(format!("{p}.mlp.down_proj.weight"), det_tensor(&[h, inter], &mut seed, 0.05));
    }
    m.insert("feat_encoder.special_token".into(), det_tensor(&[1, 1, 1, local_h], &mut seed, 0.05));
    m.insert("feat_encoder.in_proj.weight".into(), det_tensor(&[local_h, feat_dim], &mut seed, 0.05));
    m.insert("feat_encoder.in_proj.bias".into(), zeros(&[local_h]));
    m.insert("feat_encoder.encoder.norm.weight".into(), ones(&[local_h]));
    {
        let p = "feat_encoder.encoder.layers.0";
        m.insert(format!("{p}.input_layernorm.weight"), ones(&[local_h]));
        m.insert(format!("{p}.post_attention_layernorm.weight"), ones(&[local_h]));
        m.insert(format!("{p}.self_attn.q_proj.weight"), det_tensor(&[local_heads * local_hd, local_h], &mut seed, 0.05));
        m.insert(format!("{p}.self_attn.k_proj.weight"), det_tensor(&[kv_heads * local_hd, local_h], &mut seed, 0.05));
        m.insert(format!("{p}.self_attn.v_proj.weight"), det_tensor(&[kv_heads * local_hd, local_h], &mut seed, 0.05));
        m.insert(format!("{p}.self_attn.o_proj.weight"), det_tensor(&[local_h, local_heads * local_hd], &mut seed, 0.05));
        m.insert(format!("{p}.mlp.gate_proj.weight"), det_tensor(&[local_inter, local_h], &mut seed, 0.05));
        m.insert(format!("{p}.mlp.up_proj.weight"), det_tensor(&[local_inter, local_h], &mut seed, 0.05));
        m.insert(format!("{p}.mlp.down_proj.weight"), det_tensor(&[local_h, local_inter], &mut seed, 0.05));
    }
    let ep = "feat_decoder.estimator";
    m.insert(format!("{ep}.in_proj.weight"), det_tensor(&[local_h, feat_dim], &mut seed, 0.05));
    m.insert(format!("{ep}.in_proj.bias"), zeros(&[local_h]));
    m.insert(format!("{ep}.cond_proj.weight"), det_tensor(&[local_h, feat_dim], &mut seed, 0.05));
    m.insert(format!("{ep}.cond_proj.bias"), zeros(&[local_h]));
    m.insert(format!("{ep}.out_proj.weight"), det_tensor(&[feat_dim, local_h], &mut seed, 0.05));
    m.insert(format!("{ep}.out_proj.bias"), zeros(&[feat_dim]));
    for mlp in ["time_mlp", "delta_time_mlp"] {
        m.insert(format!("{ep}.{mlp}.linear_1.weight"), det_tensor(&[local_h, local_h], &mut seed, 0.05));
        m.insert(format!("{ep}.{mlp}.linear_1.bias"), zeros(&[local_h]));
        m.insert(format!("{ep}.{mlp}.linear_2.weight"), det_tensor(&[local_h, local_h], &mut seed, 0.05));
        m.insert(format!("{ep}.{mlp}.linear_2.bias"), zeros(&[local_h]));
    }
    m.insert(format!("{ep}.decoder.norm.weight"), ones(&[local_h]));
    {
        let p = format!("{ep}.decoder.layers.0");
        m.insert(format!("{p}.input_layernorm.weight"), ones(&[local_h]));
        m.insert(format!("{p}.post_attention_layernorm.weight"), ones(&[local_h]));
        m.insert(format!("{p}.self_attn.q_proj.weight"), det_tensor(&[local_heads * local_hd, local_h], &mut seed, 0.05));
        m.insert(format!("{p}.self_attn.k_proj.weight"), det_tensor(&[kv_heads * local_hd, local_h], &mut seed, 0.05));
        m.insert(format!("{p}.self_attn.v_proj.weight"), det_tensor(&[kv_heads * local_hd, local_h], &mut seed, 0.05));
        m.insert(format!("{p}.self_attn.o_proj.weight"), det_tensor(&[local_h, local_heads * local_hd], &mut seed, 0.05));
        m.insert(format!("{p}.mlp.gate_proj.weight"), det_tensor(&[local_inter, local_h], &mut seed, 0.05));
        m.insert(format!("{p}.mlp.up_proj.weight"), det_tensor(&[local_inter, local_h], &mut seed, 0.05));
        m.insert(format!("{p}.mlp.down_proj.weight"), det_tensor(&[local_h, local_inter], &mut seed, 0.05));
    }
    m.insert("fsq_layer.in_proj.weight".into(), det_tensor(&[fsq_dim, h], &mut seed, 0.05));
    m.insert("fsq_layer.in_proj.bias".into(), zeros(&[fsq_dim]));
    m.insert("fsq_layer.out_proj.weight".into(), det_tensor(&[h, fsq_dim], &mut seed, 0.05));
    m.insert("fsq_layer.out_proj.bias".into(), zeros(&[h]));
    m.insert("enc_to_lm_proj.weight".into(), det_tensor(&[h, local_h], &mut seed, 0.05));
    m.insert("enc_to_lm_proj.bias".into(), zeros(&[h]));
    m.insert("lm_to_dit_proj.weight".into(), det_tensor(&[local_h, h], &mut seed, 0.05));
    m.insert("lm_to_dit_proj.bias".into(), zeros(&[local_h]));
    m.insert("res_to_dit_proj.weight".into(), det_tensor(&[local_h, h], &mut seed, 0.05));
    m.insert("res_to_dit_proj.bias".into(), zeros(&[local_h]));
    m.insert("fusion_concat_proj.weight".into(), det_tensor(&[h, h * 2], &mut seed, 0.05));
    m.insert("fusion_concat_proj.bias".into(), zeros(&[h]));
    m.insert("stop_proj.weight".into(), det_tensor(&[h, h], &mut seed, 0.05));
    m.insert("stop_proj.bias".into(), zeros(&[h]));
    // Bias stop_head so step i>2 stops cleanly instead of running to cap.
    m.insert("stop_head.weight".into(), Tensor::from_vec(vec![-1.0f32; h].into_iter().chain(vec![1.0f32; h]).collect(), (2, h), &Device::Cpu)?);
    save(&m, dir.join("model.safetensors"))?;

    // voices.safetensors (caramel-2-female + caramel-2-male)
    let mut v: HashMap<String, Tensor> = HashMap::new();
    for name in ["caramel-2-female", "caramel-2-male"] {
        v.insert(format!("{name}.bk"), det_tensor(&[2, 1, kv_heads, ref_len, head_dim], &mut seed, 0.05));
        v.insert(format!("{name}.bv"), det_tensor(&[2, 1, kv_heads, ref_len, head_dim], &mut seed, 0.05));
        v.insert(format!("{name}.rk"), det_tensor(&[1, 1, kv_heads, ref_len, head_dim], &mut seed, 0.05));
        v.insert(format!("{name}.rv"), det_tensor(&[1, 1, kv_heads, ref_len, head_dim], &mut seed, 0.05));
    }
    save(&v, dir.join("voices.safetensors"))?;

    // vocoder.safetensors (MLX NLC layout: Conv1d [out, k, in/g], ConvTranspose1d [out, k, in])
    let mut vc: HashMap<String, Tensor> = HashMap::new();
    vc.insert("in0.w".into(), det_tensor(&[feat_dim, 7, 1], &mut seed, 0.05));
    vc.insert("in0.b".into(), zeros(&[feat_dim]));
    vc.insert("in1.w".into(), det_tensor(&[16, 1, feat_dim], &mut seed, 0.05));
    vc.insert("in1.b".into(), zeros(&[16]));
    let dims = [(16usize, 8usize, 2usize), (8, 4, 2)];
    for (bi, &(in_c, out_c, stride)) in dims.iter().enumerate() {
        let bp = format!("b{bi}");
        vc.insert(format!("{bp}.sr_scale"), ones(&[in_c]));
        vc.insert(format!("{bp}.sr_bias"), zeros(&[in_c]));
        vc.insert(format!("{bp}.up_a"), ones(&[in_c]));
        vc.insert(format!("{bp}.up_w"), det_tensor(&[out_c, stride * 2, in_c], &mut seed, 0.05));
        vc.insert(format!("{bp}.up_b"), zeros(&[out_c]));
        for ri in 0..3 {
            let rp = format!("{bp}.r{ri}");
            vc.insert(format!("{rp}.a0"), ones(&[out_c]));
            vc.insert(format!("{rp}.w1"), det_tensor(&[out_c, 7, 1], &mut seed, 0.05));
            vc.insert(format!("{rp}.b1"), zeros(&[out_c]));
            vc.insert(format!("{rp}.a2"), ones(&[out_c]));
            vc.insert(format!("{rp}.w3"), det_tensor(&[out_c, 1, out_c], &mut seed, 0.05));
            vc.insert(format!("{rp}.b3"), zeros(&[out_c]));
        }
    }
    vc.insert("out.a".into(), ones(&[4]));
    vc.insert("out.w".into(), det_tensor(&[1, 7, 4], &mut seed, 0.05));
    vc.insert("out.b".into(), zeros(&[1]));
    save(&vc, dir.join("vocoder.safetensors"))?;

    Ok(dir)
}

#[test]
fn caramel2_streaming_and_cancellation() -> Result<()> {
    let dir = build_tiny_caramel_checkpoint("stream")?;
    assert!(CaramelConfig::is_caramel_dir(&dir));
    let mut tts = Caramel2::load(&dir, &Device::Cpu, DType::F32)?
        .with_min_words(2)
        .with_steps(4)?;
    tts.warmup("caramel-2-female", None)?;

    // Sentence-boundary streaming across two sentences
    tts.begin("caramel-2-female", Some("happy"))?;
    let mut chunks = Vec::new();
    let never = || false;
    tts.push_text("hi ", &never, &mut |c| {
        chunks.push(c);
        Ok(())
    })?;
    assert!(chunks.is_empty(), "should buffer until sentence punctuation");
    tts.push_text("ok!", &never, &mut |c| {
        chunks.push(c);
        Ok(())
    })?;
    let after_first = chunks.len();
    assert!(after_first > 0, "sentence punctuation should stream immediately");
    tts.push_text(" hi", &never, &mut |c| {
        chunks.push(c);
        Ok(())
    })?;
    tts.finish(&never, &mut |c| {
        chunks.push(c);
        Ok(())
    })?;
    assert!(chunks.len() > after_first, "finish should flush trailing clause");

    // Each patch: 4 latents * (2 * 2) = 16 @ 48k -> 8 @ 24k
    for c in &chunks {
        assert_eq!(c.len(), 8);
        assert!(c.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
    }

    // Immediate cancellation after first chunk
    tts.begin("caramel-2-male", None)?;
    let count = std::cell::Cell::new(0usize);
    tts.push_text("hi ok.", &|| count.get() >= 1, &mut |_| {
        count.set(count.get() + 1);
        Ok(())
    })?;
    assert_eq!(count.get(), 1, "barge-in cancel must halt immediately after first patch");

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
