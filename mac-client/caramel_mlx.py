#!/usr/bin/env python3
"""Persistent Apple Silicon MLX Caramel-2 streaming TTS worker for `mac-client`.

Uses only `mlx`, `numpy`, and `tokenizers` (zero scipy/soundfile/pyloudnorm deps).
Loads in ~0.3 s on M2 Pro and streams 24 kHz mono f32 PCM at RTF ~0.65 directly into
mac-client's CoreAudio PlaybackQueue with zero H200 GPU contention and instant barge-in.

Protocol:
  - Prints `READY` on stderr once weights are loaded and 1 warmup patch completes.
  - Reads JSON lines on stdin:
      {"cmd": "say", "epoch": 5, "text": "Yes, I can hear you."}
      {"cmd": "cancel", "epoch": 6}
  - Writes binary frames on stdout:
      <epoch: u64 LE><n_samples: u32 LE><f32 LE samples...>
    (n_samples == 0 signals end-of-utterance).
"""

import json
import math
import queue
import re
import struct
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

BOS_ID = 1
AUDIO_START_ID = 101
PAUSE_TOKENS = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
PAUSE_RE = re.compile("(" + "|".join(map(re.escape, PAUSE_TOKENS)) + ")")
VOICES = ("caramel-2-female", "caramel-2-male")


def sanitize_text(text: str) -> str:
    text = text.replace("`", "").replace("*", "")
    text = re.sub(r"\s*[—–]\s*", ", ", text)
    text = text.replace("’", "'").replace("‘", "'").replace("“", "").replace("”", "").replace('"', "").replace("…", "...")
    text = re.sub(r"\s+", " ", text).strip()
    return text


class CaramelTokenizer:
    def __init__(self, path: Path):
        self._tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            return []
        ids = [BOS_ID]
        for chunk in PAUSE_RE.split(text):
            if chunk in PAUSE_TOKENS:
                ids.append(PAUSE_TOKENS[chunk])
            elif chunk.strip():
                ids.extend(self._tok.encode(chunk.strip(), add_special_tokens=False).ids)
        return ids


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_rope(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array) -> Tuple[mx.array, mx.array]:
    dtype = q.dtype
    qf, kf = q.astype(mx.float32), k.astype(mx.float32)
    return ((qf * cos) + (_rotate_half(qf) * sin)).astype(dtype), ((kf * cos) + (_rotate_half(kf) * sin)).astype(dtype)


class RotaryTable:
    def __init__(self, head_dim: int, theta: float, max_pos: int, orig_max_pos: int,
                 short_factor: List[float], long_factor: List[float], cache_len: int):
        scale = max_pos / orig_max_pos
        factor = math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
        inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        ext = np.array(long_factor if max_pos > orig_max_pos else short_factor, dtype=np.float32)
        freqs = np.outer(np.arange(cache_len, dtype=np.float32), 1.0 / ext) * inv_freq
        angles = np.concatenate([freqs, freqs], axis=-1)
        self.cos = mx.array(np.cos(angles) * factor, dtype=mx.float32)
        self.sin = mx.array(np.sin(angles) * factor, dtype=mx.float32)

    def slice(self, length: int, offset: int = 0) -> Tuple[mx.array, mx.array]:
        return self.cos[offset:offset + length], self.sin[offset:offset + length]

    def at(self, pos: mx.array) -> Tuple[mx.array, mx.array]:
        return self.cos[pos][None, None, None, :], self.sin[pos][None, None, None, :]


class Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_dim = heads * head_dim
        self.kv_dim = kv_heads * head_dim
        self.scale = head_dim ** -0.5
        self.qkv_proj = nn.Linear(hidden, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, hidden, bias=False)

    def __call__(self, x: mx.array, rope, causal: bool, past_kv=None):
        B, L, _ = x.shape
        q, k, v = mx.split(self.qkv_proj(x), [self.q_dim, self.q_dim + self.kv_dim], axis=-1)
        q = q.reshape(B, L, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, L, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        if past_kv is not None:
            k = mx.concatenate([past_kv[0], k], axis=2)
            v = mx.concatenate([past_kv[1], v], axis=2)
        mask = "causal" if (causal and (L > 1 or past_kv is not None)) else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, self.q_dim)), (k, v)

    def step(self, x: mx.array, rope, kc: mx.array, vc: mx.array, pos: mx.array, mask: mx.array):
        B = x.shape[0]
        q, k, v = mx.split(self.qkv_proj(x), [self.q_dim, self.q_dim + self.kv_dim], axis=-1)
        q = q.reshape(B, 1, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, 1, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, 1, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        idx = mx.arange(kc.shape[2], dtype=mx.int32)[None, None, :, None]
        w = idx == pos
        kc = mx.where(w, k, kc)
        vc = mx.where(w, v, vc)
        out = mx.fast.scaled_dot_product_attention(q, kc, vc, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, 1, self.q_dim)), kc, vc


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.intermediate = intermediate
        self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        g, u = mx.split(self.gate_up_proj(x), [self.intermediate], axis=-1)
        return self.down_proj(nn.silu(g) * u)


class TransformerBlock(nn.Module):
    def __init__(self, hidden: int, intermediate: int, heads: int, kv_heads: int, head_dim: int, eps: float):
        super().__init__()
        self.self_attn = Attention(hidden, heads, kv_heads, head_dim)
        self.mlp = SwiGLU(hidden, intermediate)
        self.input_layernorm = nn.RMSNorm(hidden, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden, eps=eps)

    def __call__(self, x: mx.array, rope, causal: bool, past_kv=None):
        h, kv = self.self_attn(self.input_layernorm(x), rope, causal, past_kv)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kv

    def step(self, x: mx.array, rope, kc: mx.array, vc: mx.array, pos: mx.array, mask: mx.array):
        h, kc, vc = self.self_attn.step(self.input_layernorm(x), rope, kc, vc, pos, mask)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kc, vc


class TransformerStack(nn.Module):
    def __init__(self, hidden: int, intermediate: int, layers: int, heads: int, kv_heads: int,
                 head_dim: int, eps: float, vocab_size: int = 0, rope: Optional[RotaryTable] = None):
        super().__init__()
        if vocab_size > 0:
            self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = [TransformerBlock(hidden, intermediate, heads, kv_heads, head_dim, eps) for _ in range(layers)]
        self.norm = nn.RMSNorm(hidden, eps=eps)
        self._rope = rope

    def __call__(self, x: mx.array, causal: bool = True, past_kvs=None, pos_offset: int = 0):
        rope = self._rope.slice(x.shape[1], pos_offset) if self._rope is not None else None
        kvs = []
        for i, layer in enumerate(self.layers):
            past = (past_kvs[0][i], past_kvs[1][i]) if past_kvs is not None else None
            x, kv = layer(x, rope, causal, past)
            kvs.append(kv)
        return self.norm(x), kvs

    def step(self, x: mx.array, kcs: List[mx.array], vcs: List[mx.array], pos: mx.array, mask: mx.array):
        rope = self._rope.at(pos) if self._rope is not None else None
        nks, nvs = [], []
        for i, layer in enumerate(self.layers):
            x, kc, vc = layer.step(x, rope, kcs[i], vcs[i], pos, mask)
            nks.append(kc)
            nvs.append(vc)
        return self.norm(x), nks, nvs


class BottleneckQuantizer(nn.Module):
    def __init__(self, dim: int, latent_dim: int, scale: int):
        super().__init__()
        self.scale = float(scale)
        self.in_proj = nn.Linear(dim, latent_dim, bias=True)
        self.out_proj = nn.Linear(latent_dim, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        h = mx.tanh(self.in_proj(x))
        return self.out_proj(mx.round(h * self.scale) / self.scale)


class PatchEncoder(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.special_token = mx.zeros((1, 1, 1, h), dtype=mx.bfloat16)
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.encoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def __call__(self, x: mx.array) -> mx.array:
        B, T, P, _ = x.shape
        h = self.in_proj(x)
        cls = mx.broadcast_to(self.special_token.astype(h.dtype), (B, T, 1, h.shape[-1]))
        out, _ = self.encoder(mx.concatenate([cls, h], axis=2).reshape(B * T, P + 1, h.shape[-1]), causal=False)
        return out[:, 0, :].reshape(B, T, -1)


class TimeMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=True)
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_2(nn.silu(self.linear_1(x)))


class FlowEstimator(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.hidden = h
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.cond_proj = nn.Linear(feat_dim, h, bias=True)
        self.out_proj = nn.Linear(h, feat_dim, bias=True)
        self.time_mlp = TimeMLP(h)
        self.delta_time_mlp = TimeMLP(h)
        self.decoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def _sin_emb(self, val: float) -> mx.array:
        half = self.hidden // 2
        freq = np.exp(np.arange(half, dtype=np.float32) * -(math.log(10000.0) / (half - 1)))
        ang = 1000.0 * float(val) * freq
        return mx.array(np.concatenate([np.sin(ang), np.cos(ang)])[None, :], dtype=mx.bfloat16)

    def time_table(self, t_span: np.ndarray) -> mx.array:
        dt0 = self.delta_time_mlp(self._sin_emb(0.0))
        table = mx.stack([self.time_mlp(self._sin_emb(float(t))) + dt0 for t in t_span[:-1]], axis=0)[:, :, None, :]
        mx.eval(table)
        return table

    def velocity(self, x: mx.array, both_mu: mx.array, t_emb: mx.array, both_cond: mx.array) -> mx.array:
        xp = self.in_proj(x)
        seq = mx.concatenate([both_mu, mx.broadcast_to(t_emb, (both_mu.shape[0], 1, self.hidden)), both_cond,
                              mx.concatenate([xp, xp], axis=0)], axis=1)
        hidden, _ = self.decoder(seq, causal=False)
        return self.out_proj(hidden[:, both_cond.shape[1] + both_mu.shape[1] + 1:, :])


class CaramelAcousticModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        b = cfg["backbone"]
        lm_rope = RotaryTable(b["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                              b["rope_short_factor"], b["rope_long_factor"], cfg["max_length"])
        local_rope = RotaryTable(cfg["flow"]["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                                 b["rope_short_factor"], b["rope_long_factor"], 64)
        self.base_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["num_layers"],
                                        b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                        vocab_size=b["vocab_size"], rope=lm_rope)
        self.residual_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["residual_layers"],
                                            b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                            rope=None if b["residual_no_rope"] else lm_rope)
        self.feat_encoder = PatchEncoder(cfg["encoder"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.estimator = FlowEstimator(cfg["flow"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.fsq_layer = BottleneckQuantizer(b["hidden_size"], cfg["fsq_dim"], cfg["fsq_scale"])
        self.enc_to_lm_proj = nn.Linear(cfg["encoder"]["hidden_size"], b["hidden_size"], bias=True)
        self.lm_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.res_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.fusion_concat_proj = nn.Linear(b["hidden_size"] * 2, b["hidden_size"], bias=True)
        self.stop_proj = nn.Linear(b["hidden_size"], b["hidden_size"], bias=True)
        self.stop_head = nn.Linear(b["hidden_size"], 2, bias=False)

    def load_checkpoint(self, path: Path) -> None:
        raw = mx.load(str(path))
        renamed = {(k[len("feat_decoder."):] if k.startswith("feat_decoder.estimator.") else k): v.astype(mx.bfloat16)
                   for k, v in raw.items()}
        fused = {}
        consumed = set()
        for k in list(renamed.keys()):
            if k in consumed:
                continue
            if k.endswith(".self_attn.q_proj.weight"):
                pre = k[:-len("q_proj.weight")]
                qk, kk, vk = pre + "q_proj.weight", pre + "k_proj.weight", pre + "v_proj.weight"
                fused[pre + "qkv_proj.weight"] = mx.concatenate([renamed[qk], renamed[kk], renamed[vk]], axis=0)
                consumed.update((qk, kk, vk))
            elif k.endswith(".mlp.gate_proj.weight"):
                pre = k[:-len("gate_proj.weight")]
                gk, uk = pre + "gate_proj.weight", pre + "up_proj.weight"
                fused[pre + "gate_up_proj.weight"] = mx.concatenate([renamed[gk], renamed[uk]], axis=0)
                consumed.update((gk, uk))
            elif not k.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".mlp.up_proj.weight")):
                fused[k] = renamed[k]
        self.load_weights(list(fused.items()), strict=True)
        mx.eval(self.parameters())


def _snake(x: mx.array, a: mx.array) -> mx.array:
    s = mx.sin(a * x)
    return x + (1.0 / (a + 1e-9)) * (s * s)


def _cconv(x: mx.array, w: mx.array, b: mx.array, pad: int, dil: int = 1, groups: int = 1) -> mx.array:
    if pad > 0:
        x = mx.pad(x, [(0, 0), (pad, 0), (0, 0)])
    return mx.conv1d(x, w, stride=1, padding=0, dilation=dil, groups=groups) + b


class CaramelVocoder:
    def __init__(self, path: Path, rates: List[int]):
        sd = {k: v.astype(mx.float32) for k, v in mx.load(str(path)).items()}
        self.in0_w, self.in0_b, self.in0_g = sd["in0.w"], sd["in0.b"], int(sd["in0.w"].shape[0])
        self.in1_w, self.in1_b = sd["in1.w"], sd["in1.b"]
        self.blocks = []
        for bi, stride in enumerate(rates):
            bp = f"b{bi}"
            pad = math.ceil(stride / 2)
            rus = []
            for ri, dil in enumerate((1, 3, 9)):
                rp = f"{bp}.r{ri}"
                rus.append((sd[f"{rp}.a0"], sd[f"{rp}.w1"], sd[f"{rp}.b1"], int(sd[f"{rp}.w1"].shape[0]),
                            dil, 6 * dil, sd[f"{rp}.a2"], sd[f"{rp}.w3"], sd[f"{rp}.b3"]))
            self.blocks.append((sd[f"{bp}.sr_scale"], sd[f"{bp}.sr_bias"], sd[f"{bp}.up_a"],
                                sd[f"{bp}.up_w"], sd[f"{bp}.up_b"], stride, pad * 2 - (stride % 2), rus))
        self.out_a, self.out_w, self.out_b = sd["out.a"], sd["out.w"], sd["out.b"]
        mx.eval(*sd.values())

    def decode(self, latents: mx.array, state: dict) -> np.ndarray:
        def causal(key, x, w, b, pad, groups=1, dil=1):
            if key in state:
                x = mx.concatenate([state[key], x], axis=1)
            else:
                x = mx.pad(x, [(0, 0), (pad, 0), (0, 0)])
            state[key] = x[:, -pad:, :]
            return _cconv(x, w, b, pad=0, dil=dil, groups=groups)

        x = causal("in", latents.astype(mx.float32), self.in0_w, self.in0_b, 6, self.in0_g)
        x = _cconv(x, self.in1_w, self.in1_b, pad=0)
        for i, (sr_s, sr_b, up_a, up_w, up_b, stride, trim, rus) in enumerate(self.blocks):
            x = _snake(x * sr_s + sr_b, up_a)
            x = mx.conv_transpose1d(x, up_w, stride=stride, padding=0)
            if trim:
                tail = x[:, -trim:, :]
                x = x[:, :-trim, :]
                if i in state:
                    x = mx.concatenate([x[:, :trim, :] + state[i], x[:, trim:, :]], axis=1)
                state[i] = tail
            x = x + up_b
            for j, (a0, w1, b1, g1, dil, pad, a2, w3, b3) in enumerate(rus):
                y = causal((i, j), _snake(x, a0), w1, b1, pad, g1, dil)
                x = x + _cconv(_snake(y, a2), w3, b3, pad=0)
        x = mx.tanh(causal("out", _snake(x, self.out_a), self.out_w, self.out_b, 6))
        mx.eval(x, state)
        return np.array(x[0, :, 0], dtype=np.float32)


def _guidance_schedule(n_steps: int) -> Tuple[np.ndarray, np.ndarray, int]:
    t = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float32)
    t = t + (np.cos(math.pi / 2.0 * t) - 1.0 + t)
    zero = max(1, int((n_steps + 1) * 0.04))
    w = [0.0] * zero
    rem = n_steps - zero
    for i in range(rem):
        u = i / max(1, rem - 1)
        u = (1.0 - math.cos(math.pi * u)) / 2.0
        w.append(1.25 + (1.80 - 1.25) * u)
    return t, np.array(w, dtype=np.float32), zero


class Downsampler24k:
    """Anti-aliased 5-tap FIR 48->24 kHz decimation + 72 Hz HPF + soft ceiling."""
    def __init__(self):
        self.tail = np.zeros(4, dtype=np.float32)
        self.hp_x = 0.0
        self.hp_y = 0.0

    def process(self, wav48: np.ndarray) -> np.ndarray:
        if len(wav48) < 2:
            return np.zeros(0, dtype=np.float32)
        padded = np.concatenate([self.tail, wav48])
        if len(wav48) >= 4:
            self.tail = wav48[-4:].copy()
        n2 = len(wav48) // 2
        idx = np.arange(n2) * 2 + 2
        s = (
            0.0625 * padded[idx - 2]
            + 0.25 * padded[idx - 1]
            + 0.375 * padded[idx]
            + 0.25 * padded[idx + 1]
            + 0.0625 * padded[idx + 2]
        )
        # 1-pole 72 Hz high-pass at 24 kHz
        out = np.empty(n2, dtype=np.float32)
        alpha = 0.9815
        hx, hy = self.hp_x, self.hp_y
        for i in range(n2):
            xi = float(s[i])
            hy = alpha * (hy + xi - hx)
            hx = xi
            out[i] = math.tanh((hy * 1.8) / 0.92) * 0.92
        self.hp_x, self.hp_y = hx, hy
        return out


class LocalCaramel:
    def __init__(self, weights_dir: Path, steps: int = 10):
        import os
        mem_gb = float(os.environ.get("CARAMEL_MLX_MEM_LIMIT_GB", "6"))
        mx.set_memory_limit(int(mem_gb * (1024 ** 3)))
        mx.set_cache_limit(256 * 1024**2)
        self.cfg = json.loads((weights_dir / "config.json").read_text())
        self.patch_size = int(self.cfg["patch_size"])
        self.feat_dim = int(self.cfg["feat_dim"])
        self.max_length = int(self.cfg["max_length"])
        self.steps = max(2, steps)

        self.tokenizer = CaramelTokenizer(weights_dir / "tokenizer.json")
        raw_voices = mx.load(str(weights_dir / "voices.safetensors"))
        self.voices: Dict[str, Dict[str, mx.array]] = {
            v: {
                "bk": raw_voices[f"{v}.bk"].astype(mx.bfloat16),
                "bv": raw_voices[f"{v}.bv"].astype(mx.bfloat16),
                "rk": raw_voices[f"{v}.rk"].astype(mx.bfloat16),
                "rv": raw_voices[f"{v}.rv"].astype(mx.bfloat16),
            }
            for v in VOICES
            if f"{v}.bk" in raw_voices
        }
        self.model = CaramelAcousticModel(self.cfg)
        self.model.load_checkpoint(weights_dir / "model.safetensors")
        self.vocoder = CaramelVocoder(weights_dir / "vocoder.safetensors", self.cfg["vocoder_rates"])

        t_span, w_np, zero = _guidance_schedule(self.steps)
        self.dts = mx.array(t_span[:-1] - t_span[1:], dtype=mx.float32)
        self.ws = mx.array(w_np, dtype=mx.float32)
        self.t_embs = self.model.estimator.time_table(t_span)
        self.zero = zero
        mx.eval(self.dts, self.ws, self.t_embs)

        est = self.model.estimator

        def flow_step(x, both_mu, t_emb, both_cond, w_s, dt_s):
            vel = est.velocity(x, both_mu, t_emb, both_cond)
            pos_v, neg_v = vel[:1], vel[1:]
            pf, nf = pos_v.astype(mx.float32).reshape(1, -1), neg_v.astype(mx.float32).reshape(1, -1)
            st = mx.sum(pf * nf, axis=1, keepdims=True) / (mx.sum(nf * nf, axis=1, keepdims=True) + 1e-8)
            base = neg_v * st.reshape(1, 1, 1).astype(pos_v.dtype)
            guided = base + (w_s * (pos_v - base).astype(mx.float32)).astype(pos_v.dtype)
            return x - dt_s.astype(x.dtype) * guided

        self._flow_step = mx.compile(flow_step)
        self._ar_steps: Dict[int, object] = {}

    def _get_ar_step(self, cache_len: int):
        if cache_len not in self._ar_steps:
            m = self.model
            nb, nr = len(m.base_lm.layers), len(m.residual_lm.layers)

            def step(lm_h, pred_feat, pos, *caches):
                bk, bv = list(caches[:nb]), list(caches[nb:2 * nb])
                rk, rv = list(caches[2 * nb:2 * nb + nr]), list(caches[2 * nb + nr:])
                stop = mx.argmax(m.stop_head(nn.silu(m.stop_proj(lm_h))), axis=-1)
                emb = m.enc_to_lm_proj(m.feat_encoder(pred_feat[:, None, :, :]))
                idx = mx.arange(cache_len, dtype=mx.int32)
                mask = mx.where(idx <= pos, mx.array(0.0, dtype=mx.bfloat16),
                                mx.array(-1e9, dtype=mx.bfloat16))[None, None, None, :]
                nlm, nbk, nbv = m.base_lm.step(emb, bk, bv, pos, mask)
                nlm_q = m.fsq_layer(nlm)
                rin = m.fusion_concat_proj(mx.concatenate([nlm_q, emb], axis=-1))
                nres, nrk, nrv = m.residual_lm.step(rin, rk, rv, pos, mask)
                return (stop, nlm_q[:, 0, :], nres[:, 0, :], *nbk, *nbv, *nrk, *nrv)

            self._ar_steps[cache_len] = mx.compile(step)
        return self._ar_steps[cache_len]

    def resolve_voice(self, speaker: str) -> str:
        s = speaker.strip().lower()
        if s in ("male", "caramel-2-male", "aiden", "ryan"):
            return "caramel-2-male"
        return "caramel-2-female"

    def stream_24k(self, text: str, speaker: str, cancelled):
        cleaned = sanitize_text(text)
        if not cleaned or not any(c.isalnum() for c in cleaned) or cancelled():
            return
        text_ids = self.tokenizer.encode(cleaned)
        if not text_ids:
            return
        text_ids.append(AUDIO_START_ID)
        v = self.voices[self.resolve_voice(speaker)]
        ref_len = int(v["bk"].shape[3])
        prefix_len = ref_len + len(text_ids)
        cap = min(200, 6 * (len(text_ids) - 1) + 10)
        cache_len = 512
        while cache_len < prefix_len + cap + 4:
            cache_len *= 2
        cache_len = min(cache_len, self.max_length)
        cap = min(cap, max(1, cache_len - prefix_len - 1))

        m = self.model
        tok_mx = mx.array(np.array(text_ids, dtype=np.int32)[None, :], dtype=mx.int32)
        text_emb = m.base_lm.embed_tokens(tok_mx)
        enc_out, base_kvs = m.base_lm(text_emb, causal=True, past_kvs=(v["bk"], v["bv"]), pos_offset=ref_len)
        lm_h = enc_out[:, -1, :]
        res_in = m.fusion_concat_proj(mx.concatenate([enc_out, mx.zeros_like(enc_out)], axis=-1))
        res_out, res_kvs = m.residual_lm(res_in, causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=ref_len)
        res_h = res_out[:, -1, :]

        pad = cache_len - prefix_len
        caches = (
            *[mx.pad(kv[0], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in base_kvs],
            *[mx.pad(kv[1], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in base_kvs],
            *[mx.pad(kv[0], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in res_kvs],
            *[mx.pad(kv[1], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in res_kvs],
        )
        prefix_cond = mx.zeros((1, self.patch_size, self.feat_dim), dtype=mx.bfloat16)
        mx.random.seed(123)
        noise = mx.random.normal((cap, 1, self.patch_size, self.feat_dim), dtype=mx.bfloat16)
        ar_step = self._get_ar_step(cache_len)
        mx.eval(lm_h, res_h, prefix_cond, noise, *caches)

        voc_state = {}
        ds = Downsampler24k()
        last_sample = 0.0
        for i in range(cap):
            if cancelled():
                break
            mu = mx.concatenate([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], axis=-1).reshape(1, 2, -1)
            both_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
            cp = m.estimator.cond_proj(prefix_cond)
            both_cond = mx.concatenate([cp, cp], axis=0)

            x = noise[i]
            for j in range(self.zero, self.steps):
                x = self._flow_step(x, both_mu, self.t_embs[j], both_cond, self.ws[j], self.dts[j])
            pred = x

            wav48 = self.vocoder.decode(pred, voc_state)
            pcm24 = ds.process(wav48)
            # Patch-0 whisper/silence retry guard: regenerate the entire utterance noise tensor
            # with a clean alternate MLX seed if patch 0 rolls dead-silent or non-finite.
            if i == 0 and not cancelled():
                rms = float(np.sqrt(np.mean(pcm24 * pcm24))) if len(pcm24) else 0.0
                if not math.isfinite(rms) or rms < 0.004:
                    mx.random.seed(42)
                    alt_noise = mx.random.normal((cap, 1, self.patch_size, self.feat_dim), dtype=mx.bfloat16)
                    mx.eval(alt_noise)
                    alt_x = alt_noise[0]
                    for j in range(self.zero, self.steps):
                        alt_x = self._flow_step(alt_x, both_mu, self.t_embs[j], both_cond, self.ws[j], self.dts[j])
                    alt_state = {}
                    alt_ds = Downsampler24k()
                    alt_pcm = alt_ds.process(self.vocoder.decode(alt_x, alt_state))
                    alt_rms = float(np.sqrt(np.mean(alt_pcm * alt_pcm))) if len(alt_pcm) else 0.0
                    if math.isfinite(alt_rms) and alt_rms >= rms:
                        noise, pred, pcm24, voc_state, ds = alt_noise, alt_x, alt_pcm, alt_state, alt_ds

            if cancelled():
                break
            if len(pcm24):
                last_sample = float(pcm24[-1])
            yield pcm24

            out = ar_step(lm_h, pred, mx.array(prefix_len + i, dtype=mx.int32), *caches)
            stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
            prefix_cond = pred
            mx.eval(stop, lm_h, res_h, *caches)
            if i > 2 and int(stop[0].item()) == 1:
                break
        if not cancelled():
            # Smooth 5 ms tail ramp from `last_sample` to 0 + 75 ms trailing silence so CoreAudio
            # drains the final consonant cleanly without a click/pop even on abrupt single-word clips.
            tail = np.zeros(1920, dtype=np.float32)
            if abs(last_sample) > 1e-5:
                tail[:120] = last_sample * np.linspace(1.0, 0.0, 120, dtype=np.float32)
            yield tail


def main():
    if len(sys.argv) < 2:
        print("usage: caramel_mlx.py WEIGHTS_DIR [SPEAKER] [STEPS]", file=sys.stderr)
        sys.exit(1)
    weights_dir = Path(sys.argv[1])
    speaker = sys.argv[2] if len(sys.argv) >= 3 else "caramel-2-female"
    steps = int(sys.argv[3]) if len(sys.argv) >= 4 else 10

    eng = LocalCaramel(weights_dir, steps=steps)
    # Warm up compiled MLX graphs once before signalling READY
    for _ in eng.stream_24k("ok", speaker, lambda: False):
        break
    print("READY", file=sys.stderr, flush=True)

    lock = threading.Lock()
    latest_epoch = [0]
    work_q: "queue.Queue[Optional[Tuple[int, str]]]" = queue.Queue()

    def reader():
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception:
                continue
            cmd = msg.get("cmd")
            ep = int(msg.get("epoch", 0))
            if cmd == "cancel":
                with lock:
                    if ep > latest_epoch[0]:
                        latest_epoch[0] = ep
            elif cmd == "say":
                text = msg.get("text", "")
                with lock:
                    if ep >= latest_epoch[0]:
                        latest_epoch[0] = ep
                        work_q.put((ep, text))
        work_q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    out = sys.stdout.buffer

    while True:
        item = work_q.get()
        if item is None:
            break
        ep, text = item
        with lock:
            if ep < latest_epoch[0]:
                continue
        cancelled = lambda: ep < latest_epoch[0]
        for pcm in eng.stream_24k(text, speaker, cancelled):
            if cancelled():
                break
            raw = pcm.astype("<f4", copy=False).tobytes()
            out.write(struct.pack("<QI", ep, len(pcm)))
            out.write(raw)
            out.flush()
        out.write(struct.pack("<QI", ep, 0))
        out.flush()


if __name__ == "__main__":
    main()
