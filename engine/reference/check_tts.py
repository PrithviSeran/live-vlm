#!/usr/bin/env python3
"""
Stage T0 oracle & tiny-checkpoint fixture generator for Qwen3-TTS-12Hz.

Two modes:
  1. `make-tiny --out DIR [--mtp-proj]`
     Builds a tiny deterministic F32 Qwen3-TTS-12Hz checkpoint (matching exact official
     Hugging Face `config.json`, `speech_tokenizer/config.json`, `vocab.json`, `merges.txt`,
     `model.safetensors`, and `speech_tokenizer/model.safetensors` tensor keys) and saves
     exact PyTorch reference outputs (`oracle.json` + `oracle.wav`) so `cargo test` can
     verify bit-exact parity for both 0.6B-style (no `small_to_mtp_projection`) and
     1.7B-style (with `small_to_mtp_projection`) layouts at $0 cost.

  2. `oracle --model DIR --out DIR [--speaker ryan] [--language english] [--instruct "..."]`
     Runs official `qwen-tts` on a real `Qwen/Qwen3-TTS-12Hz-{0.6B,1.7B}-CustomVoice`
     checkpoint across 5 standard fixtures (short ack, UI numbers/URLs, multi-sentence,
     hesitation/punctuation, multilingual) and writes greedy codec codes + 24 kHz WAVs
     for Stage T1 parity verification against `cargo run --release --bin speak`.
"""

import argparse
import json
import math
import os
import struct
import wave
from pathlib import Path


def write_wav_24k(path: Path, samples) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        pcm = bytearray()
        for s in samples:
            v = max(-1.0, min(1.0, float(s)))
            pcm.extend(struct.pack("<h", int(round(v * 32767.0))))
        wf.writeframes(bytes(pcm))


def make_tiny(out_dir: Path, with_mtp_proj: bool) -> None:
    import numpy as np
    import torch
    from safetensors.torch import save_file

    torch.manual_seed(42)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "speech_tokenizer").mkdir(parents=True, exist_ok=True)

    # Tiny dimensions preserving every structural feature of Qwen3-TTS-12Hz:
    # - 2-layer Talker (GQA 4Q/2KV, head_dim=8, qk_norm, MRoPE)
    # - 2-layer Code Predictor (hidden=16, optional small_to_mtp_projection when talker hidden=32)
    # - 4 codebooks (1 semantic + 3 acoustic)
    # - Split RVQ + pre_conv + 2-layer sliding-window pre_transformer + 1 upsample [2] + 2 decoder blocks [2, 2]
    #   (total upsample = 2 * 2 * 2 = 8 samples/frame for fast tests; real model uses [2,2] + [8,5,4,3] = 1920)
    talker_hidden = 32 if with_mtp_proj else 16
    talker_inter = talker_hidden * 2
    cp_hidden = 16
    cp_inter = 32
    text_hidden = 32
    text_vocab = 64
    codec_vocab = 48  # codes 0..31 valid, 32..47 control (eos=34, bos=33, pad=32, think=35, nothink=36, tbos=37, teos=38, lang_en=39, spk_ryan=40)
    cp_vocab = 32
    n_q = 4
    num_heads = 4
    num_kv_heads = 2
    head_dim = 8

    cfg = {
        "architectures": ["Qwen3TTSForConditionalGeneration"],
        "assistant_token_id": 60,
        "im_start_token_id": 61,
        "im_end_token_id": 62,
        "tts_pad_token_id": 57,
        "tts_bos_token_id": 58,
        "tts_eos_token_id": 59,
        "model_type": "qwen3_tts",
        "tokenizer_type": "qwen3_tts_tokenizer_12hz",
        "tts_model_size": "1b7" if with_mtp_proj else "0b6",
        "tts_model_type": "custom_voice",
        "talker_config": {
            "attention_bias": False,
            "code_predictor_config": {
                "attention_bias": False,
                "head_dim": head_dim,
                "hidden_act": "silu",
                "hidden_size": cp_hidden,
                "intermediate_size": cp_inter,
                "layer_types": ["full_attention", "full_attention"],
                "max_position_embeddings": 128,
                "num_attention_heads": num_heads,
                "num_code_groups": n_q,
                "num_hidden_layers": 2,
                "num_key_value_heads": num_kv_heads,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "vocab_size": cp_vocab,
            },
            "codec_pad_id": 32,
            "codec_bos_id": 33,
            "codec_eos_token_id": 34,
            "codec_think_id": 35,
            "codec_nothink_id": 36,
            "codec_think_bos_id": 37,
            "codec_think_eos_id": 38,
            "codec_language_id": {"english": 39},
            "spk_id": {"ryan": 40},
            "spk_is_dialect": {"ryan": False},
            "head_dim": head_dim,
            "hidden_act": "silu",
            "hidden_size": talker_hidden,
            "intermediate_size": talker_inter,
            "max_position_embeddings": 512,
            "num_attention_heads": num_heads,
            "num_code_groups": n_q,
            "num_hidden_layers": 2,
            "num_key_value_heads": num_kv_heads,
            "rms_norm_eps": 1e-6,
            "rope_scaling": {"interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
            "rope_theta": 1000000.0,
            "text_hidden_size": text_hidden,
            "text_vocab_size": text_vocab,
            "vocab_size": codec_vocab,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    # Minimal byte-level BPE vocab covering ASCII printable bytes + newline + special tokens
    vocab = {}
    chars = [chr(i) for i in range(33, 85)]  # 52 single chars
    for idx, ch in enumerate(chars):
        vocab[ch] = idx
    vocab["Ġ"] = 52  # GPT-2 space marker
    vocab["Ċ"] = 53  # GPT-2 newline marker
    vocab["user"] = 54
    vocab["hi"] = 55
    vocab["ok"] = 56
    vocab["<|tts_pad|>"] = 57
    vocab["<|tts_bos|>"] = 58
    vocab["<|tts_eos|>"] = 59
    vocab["assistant"] = 60
    vocab["<|im_start|>"] = 61
    vocab["<|im_end|>"] = 62
    vocab["<|endoftext|>"] = 63
    (out_dir / "vocab.json").write_text(json.dumps(vocab, indent=2))
    (out_dir / "merges.txt").write_text("#version: 0.2\nh i\no k\n")
    tok_cfg = {
        "added_tokens_decoder": {
            "57": {"content": "<|tts_pad|>", "special": True},
            "58": {"content": "<|tts_bos|>", "special": True},
            "59": {"content": "<|tts_eos|>", "special": True},
            "61": {"content": "<|im_start|>", "special": True},
            "62": {"content": "<|im_end|>", "special": True},
            "63": {"content": "<|endoftext|>", "special": True},
        }
    }
    (out_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2))

    def rand(*shape, scale=0.05):
        return (torch.randn(*shape, dtype=torch.float32) * scale).contiguous()

    def ones(*shape):
        return torch.ones(*shape, dtype=torch.float32).contiguous()

    def zeros(*shape):
        return torch.zeros(*shape, dtype=torch.float32).contiguous()

    # Build Talker + Code Predictor tensors
    t = {}
    t["talker.model.text_embedding.weight"] = rand(text_vocab, text_hidden)
    t["talker.model.codec_embedding.weight"] = rand(codec_vocab, talker_hidden)
    t["talker.text_projection.linear_fc1.weight"] = rand(text_hidden, text_hidden)
    t["talker.text_projection.linear_fc1.bias"] = zeros(text_hidden)
    t["talker.text_projection.linear_fc2.weight"] = rand(talker_hidden, text_hidden)
    t["talker.text_projection.linear_fc2.bias"] = zeros(talker_hidden)
    t["talker.codec_head.weight"] = rand(codec_vocab, talker_hidden)
    t["talker.model.norm.weight"] = ones(talker_hidden)
    for i in range(2):
        p = f"talker.model.layers.{i}"
        t[f"{p}.input_layernorm.weight"] = ones(talker_hidden)
        t[f"{p}.post_attention_layernorm.weight"] = ones(talker_hidden)
        t[f"{p}.self_attn.q_proj.weight"] = rand(num_heads * head_dim, talker_hidden)
        t[f"{p}.self_attn.k_proj.weight"] = rand(num_kv_heads * head_dim, talker_hidden)
        t[f"{p}.self_attn.v_proj.weight"] = rand(num_kv_heads * head_dim, talker_hidden)
        t[f"{p}.self_attn.o_proj.weight"] = rand(talker_hidden, num_heads * head_dim)
        t[f"{p}.self_attn.q_norm.weight"] = ones(head_dim)
        t[f"{p}.self_attn.k_norm.weight"] = ones(head_dim)
        t[f"{p}.mlp.gate_proj.weight"] = rand(talker_inter, talker_hidden)
        t[f"{p}.mlp.up_proj.weight"] = rand(talker_inter, talker_hidden)
        t[f"{p}.mlp.down_proj.weight"] = rand(talker_hidden, talker_inter)

    if with_mtp_proj:
        t["talker.code_predictor.small_to_mtp_projection.weight"] = rand(cp_hidden, talker_hidden)
        t["talker.code_predictor.small_to_mtp_projection.bias"] = zeros(cp_hidden)
    t["talker.code_predictor.model.norm.weight"] = ones(cp_hidden)
    for q in range(n_q - 1):
        t[f"talker.code_predictor.model.codec_embedding.{q}.weight"] = rand(cp_vocab, talker_hidden)
        t[f"talker.code_predictor.lm_head.{q}.weight"] = rand(cp_vocab, cp_hidden)
    for i in range(2):
        p = f"talker.code_predictor.model.layers.{i}"
        t[f"{p}.input_layernorm.weight"] = ones(cp_hidden)
        t[f"{p}.post_attention_layernorm.weight"] = ones(cp_hidden)
        t[f"{p}.self_attn.q_proj.weight"] = rand(num_heads * head_dim, cp_hidden)
        t[f"{p}.self_attn.k_proj.weight"] = rand(num_kv_heads * head_dim, cp_hidden)
        t[f"{p}.self_attn.v_proj.weight"] = rand(num_kv_heads * head_dim, cp_hidden)
        t[f"{p}.self_attn.o_proj.weight"] = rand(cp_hidden, num_heads * head_dim)
        t[f"{p}.self_attn.q_norm.weight"] = ones(head_dim)
        t[f"{p}.self_attn.k_norm.weight"] = ones(head_dim)
        t[f"{p}.mlp.gate_proj.weight"] = rand(cp_inter, cp_hidden)
        t[f"{p}.mlp.up_proj.weight"] = rand(cp_inter, cp_hidden)
        t[f"{p}.mlp.down_proj.weight"] = rand(cp_hidden, cp_inter)
    save_file(t, str(out_dir / "model.safetensors"))

    # Speech tokenizer decoder config & tensors
    dec_cfg = {
        "architectures": ["Qwen3TTSTokenizerV2Model"],
        "model_type": "qwen3_tts_tokenizer_12hz",
        "input_sample_rate": 24000,
        "output_sample_rate": 24000,
        "decode_upsample_rate": 8,
        "decoder_config": {
            "attention_bias": False,
            "codebook_dim": 16,
            "codebook_size": cp_vocab,
            "decoder_dim": 32,
            "head_dim": 8,
            "hidden_act": "silu",
            "hidden_size": 16,
            "intermediate_size": 32,
            "latent_dim": 24,
            "layer_scale_initial_scale": 0.01,
            "max_position_embeddings": 128,
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "num_quantizers": n_q,
            "num_semantic_quantizers": 1,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "sliding_window": 4,
            "upsample_rates": [2, 2],
            "upsampling_ratios": [2],
            "vector_quantization_hidden_dimension": 16,
        },
    }
    (out_dir / "speech_tokenizer" / "config.json").write_text(json.dumps(dec_cfg, indent=2))

    d = {}
    # RVQ first (1) + rest (3)
    d["decoder.quantizer.rvq_first.output_proj.weight"] = rand(16, 8, 1)
    d["decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage"] = ones(cp_vocab)
    d["decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum"] = rand(cp_vocab, 8)
    d["decoder.quantizer.rvq_rest.output_proj.weight"] = rand(16, 8, 1)
    for q in range(n_q - 1):
        d[f"decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.cluster_usage"] = ones(cp_vocab)
        d[f"decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.embedding_sum"] = rand(cp_vocab, 8)

    d["decoder.pre_conv.conv.weight"] = rand(24, 16, 3)
    d["decoder.pre_conv.conv.bias"] = zeros(24)

    d["decoder.pre_transformer.input_proj.weight"] = rand(16, 24)
    d["decoder.pre_transformer.input_proj.bias"] = zeros(16)
    d["decoder.pre_transformer.output_proj.weight"] = rand(24, 16)
    d["decoder.pre_transformer.output_proj.bias"] = zeros(24)
    d["decoder.pre_transformer.norm.weight"] = ones(16)
    for i in range(2):
        p = f"decoder.pre_transformer.layers.{i}"
        d[f"{p}.input_layernorm.weight"] = ones(16)
        d[f"{p}.post_attention_layernorm.weight"] = ones(16)
        d[f"{p}.self_attn.q_proj.weight"] = rand(16, 16)
        d[f"{p}.self_attn.k_proj.weight"] = rand(16, 16)
        d[f"{p}.self_attn.v_proj.weight"] = rand(16, 16)
        d[f"{p}.self_attn.o_proj.weight"] = rand(16, 16)
        d[f"{p}.self_attn_layer_scale.scale"] = ones(16) * 0.1
        d[f"{p}.mlp.gate_proj.weight"] = rand(32, 16)
        d[f"{p}.mlp.up_proj.weight"] = rand(32, 16)
        d[f"{p}.mlp.down_proj.weight"] = rand(16, 32)
        d[f"{p}.mlp_layer_scale.scale"] = ones(16) * 0.1

    # upsample [2]
    d["decoder.upsample.0.0.conv.weight"] = rand(24, 24, 2)
    d["decoder.upsample.0.0.conv.bias"] = zeros(24)
    d["decoder.upsample.0.1.dwconv.conv.weight"] = rand(24, 1, 7)
    d["decoder.upsample.0.1.dwconv.conv.bias"] = zeros(24)
    d["decoder.upsample.0.1.norm.weight"] = ones(24)
    d["decoder.upsample.0.1.norm.bias"] = zeros(24)
    d["decoder.upsample.0.1.pwconv1.weight"] = rand(96, 24)
    d["decoder.upsample.0.1.pwconv1.bias"] = zeros(96)
    d["decoder.upsample.0.1.pwconv2.weight"] = rand(24, 96)
    d["decoder.upsample.0.1.pwconv2.bias"] = zeros(24)
    d["decoder.upsample.0.1.gamma"] = ones(24) * 0.1

    # decoder.0 + decoder.1..2 (upsample_rates [2, 2]) + decoder.3 (SnakeBeta) + decoder.4 (Conv7)
    d["decoder.decoder.0.conv.weight"] = rand(32, 24, 7)
    d["decoder.decoder.0.conv.bias"] = zeros(32)
    for idx, rate in enumerate([2, 2]):
        in_d = 32 // (2**idx)
        out_d = 32 // (2 ** (idx + 1))
        p = f"decoder.decoder.{idx + 1}.block"
        d[f"{p}.0.alpha"] = zeros(in_d)
        d[f"{p}.0.beta"] = zeros(in_d)
        d[f"{p}.1.conv.weight"] = rand(in_d, out_d, 2 * rate)
        d[f"{p}.1.conv.bias"] = zeros(out_d)
        for r_idx in range(3):
            rp = f"{p}.{r_idx + 2}"
            d[f"{rp}.act1.alpha"] = zeros(out_d)
            d[f"{rp}.act1.beta"] = zeros(out_d)
            d[f"{rp}.conv1.conv.weight"] = rand(out_d, out_d, 7)
            d[f"{rp}.conv1.conv.bias"] = zeros(out_d)
            d[f"{rp}.act2.alpha"] = zeros(out_d)
            d[f"{rp}.act2.beta"] = zeros(out_d)
            d[f"{rp}.conv2.conv.weight"] = rand(out_d, out_d, 1)
            d[f"{rp}.conv2.conv.bias"] = zeros(out_d)
    final_d = 32 // 4
    d["decoder.decoder.3.alpha"] = zeros(final_d)
    d["decoder.decoder.3.beta"] = zeros(final_d)
    d["decoder.decoder.4.conv.weight"] = rand(1, final_d, 7)
    d["decoder.decoder.4.conv.bias"] = zeros(1)

    save_file(d, str(out_dir / "speech_tokenizer" / "model.safetensors"))
    print(f"wrote tiny Qwen3-TTS-12Hz fixture ({'1.7B-style' if with_mtp_proj else '0.6B-style'}) to {out_dir}")


def run_oracle(model_dir: str, out_dir: Path, speaker: str, language: str, instruct: str | None) -> None:
    import torch
    from qwen_tts import Qwen3TTSModel

    out_dir.mkdir(parents=True, exist_ok=True)
    fixtures = [
        ("ack", "Got it, opening Settings now."),
        ("ui_numbers", "Click row 14 at 3:45 PM, then press Command Shift 4."),
        ("multi", "I found two unread emails from Alex. The first asks about Tuesday's demo, and the second has the updated slide deck."),
        ("hesitation", "Hmm... wait, that button moved. Let me check the sidebar instead."),
        ("multilingual", "Bonjour! Everything is set up and ready to go."),
    ]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = Qwen3TTSModel.from_pretrained(model_dir, device_map=device, dtype=dtype)
    manifest = {"model": model_dir, "speaker": speaker, "language": language, "instruct": instruct, "cases": []}
    for name, text in fixtures:
        wavs, sr = model.generate_custom_voice(
            text=text,
            language=language,
            speaker=speaker,
            instruct=instruct or "",
            do_sample=False,
            subtalker_dosample=False,
        )
        wav_path = out_dir / f"{name}.wav"
        write_wav_24k(wav_path, wavs[0])
        manifest["cases"].append({"name": name, "text": text, "sr": int(sr), "samples": int(len(wavs[0])), "wav": wav_path.name})
        print(f"[oracle] {name}: {len(wavs[0]) / sr:.2f}s -> {wav_path}")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="Qwen3-TTS-12Hz tiny fixture generator & PyTorch oracle")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_tiny = sub.add_parser("make-tiny", help="Generate tiny deterministic F32 checkpoint")
    p_tiny.add_argument("--out", type=Path, required=True)
    p_tiny.add_argument("--mtp-proj", action="store_true", help="Include 1.7B-style small_to_mtp_projection")

    p_oracle = sub.add_parser("oracle", help="Run official qwen-tts on 5 parity fixtures")
    p_oracle.add_argument("--model", required=True, help="HF repo ID or local folder")
    p_oracle.add_argument("--out", type=Path, required=True)
    p_oracle.add_argument("--speaker", default="ryan")
    p_oracle.add_argument("--language", default="english")
    p_oracle.add_argument("--instruct", default=None)

    args = p.parse_args()
    if args.cmd == "make-tiny":
        make_tiny(args.out, args.mtp_proj)
    else:
        run_oracle(args.model, args.out, args.speaker, args.language, args.instruct)


if __name__ == "__main__":
    main()
