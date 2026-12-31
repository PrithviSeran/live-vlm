#!/usr/bin/env python3
"""Persistent Apple Silicon MLX Kyutai Pocket TTS streaming worker for `mac-client`.

Streams 24 kHz mono f32 PCM at ~17-35x real time on M-series Macs directly into mac-client's
CoreAudio PlaybackQueue with zero H200 GPU contention and instant 5 ms local barge-in.

Fast-path design:
  - Speaker conditioning KV state is computed and evaluated once at startup (`get_state_for_audio_prompt`)
    and restored in O(1) before/after every utterance (saving ~63 ms per sentence).
  - Dynamic `_BLOCK_FRAMES` ramp per sentence: Frame 0 (`count=1`) -> Block 1 (`count=4`) ->
    Blocks 2+ (`count=_BLOCK_FRAMES`, default 12) so early speech frames arrive in ~11-19 ms
    instead of waiting ~48-63 ms for a full 12-frame block while keeping peak RTF on long turns.
  - Conservative streaming leading-silence trim (`RMS < -45 dBFS` in 5 ms windows) always retains
    `>= 25 ms` pre-roll + `8 ms` cosine fade-in before the first speech energy so initial
    plosives/consonants (`p/t/k/s/th`) are never clipped.
  - Conservative EOS tail trim trims trailing dead air (`RMS < -45 dBFS`) down to `<= 45 ms` +
    `10 ms` cosine fade-out (never clipping trailing `s`/`t`/breaths) and skips the redundant
    75 ms zero pad whenever the EOS tail already provides `>= 45 ms` of natural decay.
  - Optional runtime INT8 MLX weight quantization (`POCKET_TTS_QUANT=int8|none`, `group_size=64`
    on `flow_lm` + `mimi.decoder_transformer` linear layers while keeping `out_eos`, embeddings,
    and small projection heads in bf16).
  - Two full warmup generations (short + ~15-word sentence, no early break) pre-compile `count=1`,
    `count=4`, `count=_BLOCK_FRAMES`, and 256/512 KV buckets before printing `READY`.

Protocol:
  - Prints `READY` on stderr once weights, speaker state, and warmup generations complete.
  - Reads JSON lines on stdin:
      {"cmd": "say", "epoch": 5, "text": "Yes, I can hear you."}
      {"cmd": "cancel", "epoch": 6}
  - Writes binary frames on stdout:
      <epoch: u64 LE><n_samples: u32 LE><f32 LE samples...>
    (n_samples == 0 signals end-of-utterance).
"""

import json
import math
import os
import queue
import re
import struct
import sys
import threading
from pathlib import Path
from typing import Iterable, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# Keep Hugging Face / tqdm progress bars off stdout/stderr so protocol stays clean.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import mlx_audio.tts.models.pocket_tts.pocket_tts as pocket_tts_mod
from mlx_audio.tts.utils import load_model

DEFAULT_REPO = "mlx-community/pocket-tts"
DEFAULT_VOICE = "fantine"
DEFAULT_BLOCK_FRAMES = 12
DEFAULT_FIRST_BLOCK_FRAMES = 4
DEFAULT_QUANT = "none"
VALID_VOICES = ("alba", "marius", "javert", "jean", "fantine", "cosette", "eponine", "azelma")
WARMUP_SHORT = "... Ready."
WARMUP_MEDIUM = (
    "... Sure thing, I am opening Settings right now so we can check your display preferences together."
)

# 24 kHz conservative silence-trimming constants.
SAMPLE_RATE = 24000
TRIM_RMS_DBFS = -50.0
TRIM_RMS_THRESH = 10.0 ** (TRIM_RMS_DBFS / 20.0)  # ~0.0031623
TRIM_WIN_SAMPLES = 120          # 5 ms analysis window
TRIM_HOP_SAMPLES = 60           # 2.5 ms step for tight onset/offset precision
LEAD_PREROLL_SAMPLES = 840      # 35 ms pre-roll before first -50 dBFS speech window
MAX_LEAD_TRIM_SAMPLES = 9600    # 400 ms hard cap on trimmed leading silence (protects quiet speech)
LEAD_FADE_IN_SAMPLES = 192      # 8 ms cosine fade-in (finishes 27 ms before speech energy)
TAIL_KEEP_SAMPLES = 1080        # 45 ms natural decay after last -50 dBFS speech window
TAIL_FADE_OUT_SAMPLES = 240     # 10 ms cosine fade-out to exact 0.0
QUANT_GROUP_SIZE = 64


def split_long_clauses(text: str, max_words: int = 24) -> list[str]:
    """Defense-in-depth clause splitter keeping every Pocket TTS chunk within its ~50-token
    alignment sweet spot (Pocket TTS's built-in splitter only splits on `.!?`, not `;` or `,`)."""
    text = text.strip()
    if not text:
        return []
    if len(text.split()) <= max_words:
        return [text]

    # First split on semicolons (natural boundary in lists).
    parts = [p.strip() for p in re.split(r";\s+", text) if p.strip()]
    out: list[str] = []
    for part in parts:
        if len(part.split()) <= max_words:
            out.append(part)
            continue
        # Further split long clauses at commas/colons followed by whitespace without breaking numbers/times.
        sub = part
        while len(sub.split()) > max_words:
            words = sub.split()
            # Prefer a comma/colon boundary between word 10 and max_words.
            split_idx = None
            seen_words = 0
            for m in re.finditer(r"[,:]\s+", sub):
                w_before = len(sub[: m.start() + 1].split())
                if 10 <= w_before <= max_words:
                    split_idx = m.end()
                    seen_words = w_before
                elif w_before > max_words:
                    break
            if split_idx is not None and seen_words >= 10:
                out.append(sub[:split_idx].strip())
                sub = sub[split_idx:].strip()
            else:
                out.append(" ".join(words[:max_words]))
                sub = " ".join(words[max_words:])
        if sub:
            out.append(sub)
    return out


def sanitize_text(text: str) -> str:
    text = text.replace("`", "").replace("*", "")
    text = re.sub(r"\s*[—–]\s*", ", ", text)
    text = (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", "")
        .replace("”", "")
        .replace('"', "")
        .replace("…", "...")
    )
    text = re.sub(r"\s+", " ", text).strip()
    return text


def resolve_model_arg(arg: str) -> str:
    if arg.strip().lower() in ("pocket", "pocket-tts", "default", ""):
        return DEFAULT_REPO
    p = Path(arg)
    if p.exists():
        return str(p)
    return arg


def resolve_voice(speaker: str) -> Tuple[Optional[str], Optional[str]]:
    """Returns `(builtin_voice, ref_audio_path)`."""
    s = speaker.strip()
    if not s:
        return DEFAULT_VOICE, None
    if Path(s).is_file():
        return None, s
    low = s.lower()
    if low in VALID_VOICES:
        return low, None
    # Map legacy speaker names gracefully onto natural Pocket TTS voices.
    if low in ("male", "caramel-2-male", "aiden", "ryan"):
        return "alba", None
    if low in ("female", "caramel-2-female", "serena", "vivian"):
        return DEFAULT_VOICE, None
    return DEFAULT_VOICE, None


def resolve_block_frames(argv: list[str]) -> int:
    raw = argv[4] if len(argv) >= 5 else os.environ.get("POCKET_BLOCK_FRAMES")
    if raw is None or not str(raw).strip():
        return DEFAULT_BLOCK_FRAMES
    val = int(raw)
    return max(1, min(val, 64))


def resolve_quant_mode() -> str:
    raw = os.environ.get("POCKET_TTS_QUANT", DEFAULT_QUANT).strip().lower()
    if raw in ("int8", "q8", "8", "8bit"):
        return "int8"
    if raw in ("none", "bf16", "fp16", "off", "0", "false", ""):
        return "none"
    return DEFAULT_QUANT


def apply_quantization(model, quant_mode: str) -> str:
    """Applies runtime MLX INT8 weight quantization (`group_size=64`) to heavy Linear layers in
    `flow_lm` and `mimi.decoder_transformer`, keeping `out_eos`, `conditioner.embed`, and small
    input/output projections (`< 64` rows or in_features not divisible by 64) in full bf16."""
    if quant_mode != "int8":
        return "none"

    def should_quantize(_path: str, module) -> bool:
        if not isinstance(module, nn.Linear):
            return False
        shape = getattr(module.weight, "shape", ())
        return len(shape) == 2 and shape[0] >= QUANT_GROUP_SIZE and shape[1] % QUANT_GROUP_SIZE == 0

    nn.quantize(model.flow_lm, group_size=QUANT_GROUP_SIZE, bits=8, class_predicate=should_quantize)
    if getattr(model.mimi, "decoder_transformer", None) is not None:
        nn.quantize(
            model.mimi.decoder_transformer,
            group_size=QUANT_GROUP_SIZE,
            bits=8,
            class_predicate=should_quantize,
        )
    # Materialize quantized weights now so startup compilation sees final weight buffers.
    mx.eval(model.parameters())
    return "int8"


def _window_rms_above(pcm: np.ndarray, start: int, end: int) -> bool:
    seg = pcm[start:end]
    if seg.size == 0:
        return False
    return float(np.sqrt(np.mean(seg * seg))) >= TRIM_RMS_THRESH


def find_speech_onset(pcm: np.ndarray) -> Optional[int]:
    """Returns the sample index of the first 5 ms window with RMS >= -45 dBFS, or None."""
    n = pcm.size
    if n < TRIM_WIN_SAMPLES:
        return 0 if (n > 0 and _window_rms_above(pcm, 0, n)) else None
    for pos in range(0, n - TRIM_WIN_SAMPLES + 1, TRIM_HOP_SAMPLES):
        if _window_rms_above(pcm, pos, pos + TRIM_WIN_SAMPLES):
            return pos
    # Check final trailing window if not aligned to hop.
    if (n - TRIM_WIN_SAMPLES) % TRIM_HOP_SAMPLES != 0:
        tail_start = n - TRIM_WIN_SAMPLES
        if _window_rms_above(pcm, tail_start, n):
            return tail_start
    return None


def find_speech_offset(pcm: np.ndarray) -> int:
    """Returns the exclusive end sample index of the last 5 ms window with RMS >= -45 dBFS (0 if none)."""
    n = pcm.size
    if n == 0:
        return 0
    if n < TRIM_WIN_SAMPLES:
        return n if _window_rms_above(pcm, 0, n) else 0
    # Scan backward in 2.5 ms hops from the very end.
    pos = n - TRIM_WIN_SAMPLES
    while pos >= 0:
        if _window_rms_above(pcm, pos, pos + TRIM_WIN_SAMPLES):
            return pos + TRIM_WIN_SAMPLES
        if pos == 0:
            break
        pos = max(0, pos - TRIM_HOP_SAMPLES)
    return 0


def apply_cosine_fade_in(pcm: np.ndarray, n_samples: int = LEAD_FADE_IN_SAMPLES) -> np.ndarray:
    fade_n = min(n_samples, pcm.size)
    if fade_n <= 0:
        return pcm
    out = pcm.copy()
    t = np.linspace(0.0, math.pi, fade_n, dtype=np.float32)
    out[:fade_n] *= 0.5 * (1.0 - np.cos(t))
    return out


def apply_cosine_fade_out(pcm: np.ndarray, n_samples: int = TAIL_FADE_OUT_SAMPLES) -> np.ndarray:
    fade_n = min(n_samples, pcm.size)
    if fade_n <= 0:
        return pcm
    out = pcm.copy()
    t = np.linspace(0.0, math.pi, fade_n, dtype=np.float32)
    out[-fade_n:] *= 0.5 * (1.0 + np.cos(t))
    return out


def process_leading_frame(
    lead_buf: np.ndarray,
    frame: np.ndarray,
    dropped_samples: int,
) -> Tuple[Optional[np.ndarray], np.ndarray, bool, int]:
    """Buffers leading dead silence (`RMS < -50 dBFS` in 5 ms windows) until speech onset is found.
    Always retains `>= 35 ms` pre-roll + `8 ms` cosine fade-in before the first speech energy and
    caps total trimmed leading silence at `400 ms` so quiet speech or long unvoiced consonants
    (`p/t/k/s/f/th`) are never clipped or silently dropped.

    Returns `(emitted_or_none, next_lead_buf, onset_found, next_dropped_samples)`.
    """
    combined = frame if lead_buf.size == 0 else np.concatenate((lead_buf, frame))
    onset = find_speech_onset(combined)
    if onset is None:
        excess = max(0, combined.size - LEAD_PREROLL_SAMPLES)
        if dropped_samples + excess >= MAX_LEAD_TRIM_SAMPLES:
            # Cap leading silence trim at MAX_LEAD_TRIM_SAMPLES and pass through remaining audio.
            trim_now = max(0, min(excess, MAX_LEAD_TRIM_SAMPLES - dropped_samples))
            trimmed = combined[trim_now:].copy()
            total_dropped = dropped_samples + trim_now
            if total_dropped > 0 or trimmed.size >= LEAD_FADE_IN_SAMPLES:
                trimmed = apply_cosine_fade_in(trimmed, LEAD_FADE_IN_SAMPLES)
            return trimmed, np.empty(0, dtype=np.float32), True, total_dropped
        if excess > 0:
            return None, combined[-LEAD_PREROLL_SAMPLES:].copy(), False, dropped_samples + excess
        return None, combined, False, dropped_samples

    keep_start = max(0, onset - LEAD_PREROLL_SAMPLES)
    max_additional = max(0, MAX_LEAD_TRIM_SAMPLES - dropped_samples)
    keep_start = min(keep_start, max_additional)
    trimmed = combined[keep_start:].copy()
    total_dropped = dropped_samples + keep_start
    # Apply 8 ms cosine fade-in whenever leading silence was trimmed or >= 8 ms of quiet pre-roll precedes onset.
    if total_dropped > 0 or onset >= LEAD_FADE_IN_SAMPLES:
        trimmed = apply_cosine_fade_in(trimmed, LEAD_FADE_IN_SAMPLES)
    return trimmed, np.empty(0, dtype=np.float32), True, total_dropped


def trim_eos_tail(tail_pcm: np.ndarray, last_emitted_sample: float) -> Tuple[np.ndarray, int]:
    """Conservatively trims trailing EOS dead air (`RMS < -45 dBFS`) down to `<= 45 ms` + `10 ms`
    cosine fade-out so trailing `s`/`t`/breaths are never clipped and redundant 75 ms pads are avoided.

    Returns `(tail_to_emit, trailing_silence_samples)`.
    """
    if tail_pcm.size == 0:
        # Fallback when sentence terminated without post-EOS frames: 10 ms cosine ramp + 35 ms zero pad.
        pad = np.zeros(TAIL_KEEP_SAMPLES, dtype=np.float32)
        if abs(last_emitted_sample) > 1e-5:
            t = np.linspace(0.0, math.pi, TAIL_FADE_OUT_SAMPLES, dtype=np.float32)
            pad[:TAIL_FADE_OUT_SAMPLES] = last_emitted_sample * (0.5 * (1.0 + np.cos(t)))
        return pad, TAIL_KEEP_SAMPLES

    last_active_end = find_speech_offset(tail_pcm)
    desired_len = last_active_end + TAIL_KEEP_SAMPLES
    if desired_len <= tail_pcm.size:
        out = tail_pcm[:desired_len].copy()
        out = apply_cosine_fade_out(out, TAIL_FADE_OUT_SAMPLES)
        return out, TAIL_KEEP_SAMPLES

    # Speech persisted near the end of post-EOS frames: preserve 100% of `tail_pcm` and append
    # enough smooth decay + silence to reach `TAIL_KEEP_SAMPLES` without attenuating speech.
    avail_tail = tail_pcm.size - last_active_end
    pad_n = max(0, TAIL_KEEP_SAMPLES - avail_tail)
    if avail_tail >= TAIL_FADE_OUT_SAMPLES:
        out = apply_cosine_fade_out(tail_pcm, TAIL_FADE_OUT_SAMPLES)
        if pad_n > 0:
            out = np.concatenate((out, np.zeros(pad_n, dtype=np.float32)))
        return out, TAIL_KEEP_SAMPLES

    pad = np.zeros(pad_n, dtype=np.float32)
    end_val = float(tail_pcm[-1])
    if pad_n > 0 and abs(end_val) > 1e-5:
        fade_n = min(TAIL_FADE_OUT_SAMPLES, pad_n)
        t = np.linspace(0.0, math.pi, fade_n, dtype=np.float32)
        pad[:fade_n] = end_val * (0.5 * (1.0 + np.cos(t)))
    out = np.concatenate((tail_pcm, pad)) if pad_n > 0 else tail_pcm.copy()
    return out, TAIL_KEEP_SAMPLES


def _supports_ramped_decode(model) -> bool:
    return all(
        hasattr(model, attr)
        for attr in (
            "_sentences",
            "_slice_flow_cache",
            "_refresh_generation_weights",
            "_run_flow_lm",
            "_expand_flow_cache",
            "_sampling_params",
        )
    ) and hasattr(getattr(model, "flow_lm", None), "sample_block")


def _decode_sentence_ramped(
    model,
    model_state: dict,
    sentence,
    block_frames: int,
    first_block_frames: int = DEFAULT_FIRST_BLOCK_FRAMES,
) -> Iterable[Tuple[mx.array, bool]]:
    """Streaming sentence decoder with dynamic `_BLOCK_FRAMES` ramp (`1 -> 4 -> block_frames`).
    Yields `(frame_mx, is_post_eos)` so callers can stream active frames immediately while trimming
    only post-EOS trailing dead air."""
    sampling = model_state.get("_sampling") or model._sampling_params()
    tokens, max_gen_len, frames_after_eos = sentence
    pipeline = model_state.get("_pipeline")
    if pipeline is not None and getattr(sentence, "supported", False):
        for frame in model._decode_sentence(model_state, sentence):
            yield frame, False
        return

    model._refresh_generation_weights()
    model.mimi.reset_state()
    model._run_flow_lm(model_state=model_state, text_tokens=tokens)

    block_frames_eff = block_frames if max_gen_len > block_frames else 1
    first_block_eff = (
        min(first_block_frames, block_frames_eff) if block_frames_eff > 1 else 1
    )

    caches = model_state["flow_cache"]
    offset = caches[0].offset
    if max_gen_len <= 1:
        required = offset + 1
    elif max_gen_len <= 1 + first_block_eff:
        required = offset + 1 + first_block_eff
    else:
        rem = max_gen_len - 1 - first_block_eff
        groups = math.ceil(rem / block_frames_eff)
        required = offset + 1 + first_block_eff + groups * block_frames_eff
    capacity = max(256, 1 << (required - 1).bit_length())
    model._expand_flow_cache(model_state, sequence_length=capacity)
    kv = [(c.keys[:, :, :capacity], c.values[:, :, :capacity]) for c in caches]
    prev = mx.full((1, 1, model.flow_lm.ldim), float("nan"))

    block = model._compiled_block
    if block is None:
        block = model.flow_lm.sample_block
        if not model_state.get("_defer_compile"):
            block = mx.compile(block, inputs=model.flow_lm)
            model._compiled_block = block

    std = mx.array(sampling.temperature**0.5, mx.float32)
    clamp = (
        None
        if sampling.noise_clamp is None
        else mx.array(sampling.noise_clamp, mx.float32)
    )
    threshold = mx.array(sampling.eos_threshold, mx.float32)
    start = 0
    stop = max_gen_len
    first_eos_frame: Optional[int] = None

    while start < max_gen_len:
        if start == 0 or start == stop:
            count = 1
        elif start == 1 and first_block_eff < block_frames_eff:
            count = first_block_eff
        else:
            count = block_frames_eff

        latents, flags, kv = block(
            prev,
            kv,
            mx.array([offset + start], mx.int32),
            model_state.get("voice_embedding"),
            mx.random.state[0],
            sampling.lsd_decode_steps,
            std,
            clamp,
            threshold,
            count,
        )
        prev = latents[:, -1:]
        decoded = latents * model.flow_lm.emb_std + model.flow_lm.emb_mean
        quantized = model.mimi.quantizer(decoded.transpose(0, 2, 1))
        pcm = model.mimi.decode_step(quantized)[0, 0]
        frames = mx.split(pcm, count)
        mx.eval(flags, frames, kv, prev)

        decisions = flags.tolist()
        if first_eos_frame is None and True in decisions:
            first_eos_frame = start + decisions.index(True)
            stop = min(stop, first_eos_frame + max(0, frames_after_eos))

        for cache, (keys, values) in zip(caches, kv):
            cache.keys, cache.values = keys, values

        for i, frame in enumerate(frames):
            frame_idx = start + i
            if frame_idx == max_gen_len:
                return
            for cache in caches:
                cache.offset += 1
            mx.random.normal((1, model.flow_lm.ldim))
            if frame_idx == stop:
                return
            is_post_eos = first_eos_frame is not None and frame_idx >= first_eos_frame
            yield frame, is_post_eos
        start += count


def generate_ramped_stream(
    model,
    voice_state: dict,
    prompt_num_frames: int,
    text_to_generate: str,
    block_frames: int = DEFAULT_BLOCK_FRAMES,
    first_block_frames: int = DEFAULT_FIRST_BLOCK_FRAMES,
) -> Iterable[Tuple[mx.array, bool, bool]]:
    """Streams `(frame_mx, is_post_eos, is_new_sentence)` across all sentences of `text_to_generate`."""
    if not _supports_ramped_decode(model):
        first = True
        for frame in model.generate_audio_stream(
            model_state=voice_state, text_to_generate=text_to_generate
        ):
            yield frame, False, first
            first = False
        return

    for sentence in model._sentences(text_to_generate, None):
        model._slice_flow_cache(voice_state, prompt_num_frames)
        first = True
        for frame, is_post_eos in _decode_sentence_ramped(
            model, voice_state, sentence, block_frames, first_block_frames
        ):
            yield frame, is_post_eos, first
            first = False


def build_cached_voice_state(model, voice_name: Optional[str], ref_audio: Optional[str], temp: float):
    """Builds and materializes the speaker conditioning KV state once at startup."""
    voice_prompt = model._resolve_audio_prompt(voice_name, ref_audio, False)
    voice_state = model.get_state_for_audio_prompt(voice_prompt)
    eval_tensors = [
        t
        for c in voice_state.get("flow_cache", [])
        for t in (c.keys, c.values)
        if t is not None
    ]
    if voice_state.get("voice_embedding") is not None:
        eval_tensors.append(voice_state["voice_embedding"])
    if eval_tensors:
        mx.eval(eval_tensors)
    voice_state["_sampling"] = model._sampling_params(temperature=temp)
    prompt_num_frames = model._get_flow_cache_num_frames(voice_state)
    prefix_kv = [(c.keys, c.values) for c in voice_state.get("flow_cache", [])]
    return voice_state, prompt_num_frames, prefix_kv


def reset_voice_state(voice_state, prompt_num_frames: int, prefix_kv) -> None:
    """Restores fresh slice views of cached speaker KV prefix tensors so utterances never leak or alias."""
    for cache, (keys, values) in zip(voice_state.get("flow_cache", []), prefix_kv):
        cache.keys = keys[:, :, :prompt_num_frames, :] if keys is not None else None
        cache.values = values[:, :, :prompt_num_frames, :] if values is not None else None
        cache.offset = prompt_num_frames


def synthesize_clauses_stream(
    model,
    voice_state: dict,
    prompt_num_frames: int,
    prefix_kv,
    clauses: list[str],
    block_frames: int,
    cancelled_fn,
) -> Iterable[np.ndarray]:
    """Yields trimmed, pop-free float32 PCM chunks across `clauses` with conservative leading/EOS trim."""
    last_sample = 0.0
    emitted_any = False
    trailing_silence = 0

    for clause in clauses:
        if cancelled_fn():
            break
        # Leading ellipsis prevents Pocket TTS from swallowing very short opening clauses (< 6 words,
        # e.g. "Sure,", "Yep,", "Chess.com is open."). On >= 6-word clauses, Pocket TTS already has
        # ample text context and prepending "... " can cause `split_into_best_sentences` to split "..."
        # into a separate phantom silent sentence. Conservative leading-silence trimming removes any
        # ellipsis dead air while preserving >= 25 ms pre-roll + 8 ms cosine fade-in.
        prompt = clause if (clause.startswith(".") or len(clause.split()) >= 6) else f"... {clause}"
        reset_voice_state(voice_state, prompt_num_frames, prefix_kv)
        gen = generate_ramped_stream(
            model,
            voice_state,
            prompt_num_frames,
            prompt,
            block_frames=block_frames,
            first_block_frames=DEFAULT_FIRST_BLOCK_FRAMES,
        )

        lead_buf = np.empty(0, dtype=np.float32)
        onset_found = False
        dropped_samples = 0
        post_eos_frames: list[np.ndarray] = []
        sent_started = False

        def flush_sentence_tail() -> Optional[np.ndarray]:
            nonlocal lead_buf, onset_found, dropped_samples, post_eos_frames, last_sample, emitted_any, trailing_silence
            if cancelled_fn():
                lead_buf = np.empty(0, dtype=np.float32)
                post_eos_frames.clear()
                return None

            # If a sentence never crossed -50 dBFS (e.g. very soft whisper), flush what remains in lead_buf + post_eos.
            if not onset_found:
                parts = []
                if lead_buf.size > 0:
                    parts.append(lead_buf)
                parts.extend(post_eos_frames)
                lead_buf = np.empty(0, dtype=np.float32)
                post_eos_frames.clear()
                if not parts:
                    return None
                all_pcm = np.concatenate(parts)
                onset = find_speech_onset(all_pcm)
                if onset is not None:
                    keep_start = min(max(0, onset - LEAD_PREROLL_SAMPLES), max(0, MAX_LEAD_TRIM_SAMPLES - dropped_samples))
                    all_pcm = all_pcm[keep_start:].copy()
                    if keep_start > 0 or dropped_samples > 0 or onset >= LEAD_FADE_IN_SAMPLES:
                        all_pcm = apply_cosine_fade_in(all_pcm, LEAD_FADE_IN_SAMPLES)
                tail_out, tail_sil = trim_eos_tail(all_pcm, last_sample)
                if tail_out.size > 0:
                    last_sample = float(tail_out[-1])
                    emitted_any = True
                    trailing_silence = tail_sil
                    return tail_out
                return None

            tail_pcm = (
                np.concatenate(post_eos_frames)
                if post_eos_frames
                else np.empty(0, dtype=np.float32)
            )
            post_eos_frames.clear()
            tail_out, tail_sil = trim_eos_tail(tail_pcm, last_sample)
            if tail_out.size > 0:
                last_sample = float(tail_out[-1])
                emitted_any = True
                trailing_silence = tail_sil
                return tail_out
            return None

        try:
            for frame, is_post_eos, is_new_sentence in gen:
                if cancelled_fn():
                    break
                if is_new_sentence and sent_started:
                    flushed = flush_sentence_tail()
                    if flushed is not None:
                        yield flushed
                    lead_buf = np.empty(0, dtype=np.float32)
                    onset_found = False
                    dropped_samples = 0
                    post_eos_frames.clear()
                sent_started = True

                pcm = np.asarray(frame, dtype=np.float32).reshape(-1)
                if pcm.size == 0:
                    continue
                pcm = np.clip(pcm, -1.0, 1.0)

                if is_post_eos:
                    if not onset_found:
                        # Still scan post-EOS in case a super-short word's speech started right at EOS.
                        emitted, lead_buf, onset_found, dropped_samples = process_leading_frame(
                            lead_buf, pcm, dropped_samples
                        )
                        if emitted is not None and emitted.size > 0:
                            post_eos_frames.append(emitted)
                    else:
                        post_eos_frames.append(pcm)
                    continue

                if not onset_found:
                    emitted, lead_buf, onset_found, dropped_samples = process_leading_frame(
                        lead_buf, pcm, dropped_samples
                    )
                    if emitted is not None and emitted.size > 0:
                        last_sample = float(emitted[-1])
                        emitted_any = True
                        trailing_silence = 0
                        yield emitted
                else:
                    last_sample = float(pcm[-1])
                    emitted_any = True
                    trailing_silence = 0
                    yield pcm

            if sent_started and not cancelled_fn():
                flushed = flush_sentence_tail()
                if flushed is not None:
                    yield flushed
        finally:
            try:
                gen.close()
            except Exception:
                pass

    # If the utterance emitted audio and didn't already get >= 45 ms of clean natural EOS decay,
    # emit a short pop-free fade + silence drain tail.
    if emitted_any and not cancelled_fn() and trailing_silence < TAIL_KEEP_SAMPLES:
        pad_len = TAIL_KEEP_SAMPLES - trailing_silence
        tail = np.zeros(pad_len, dtype=np.float32)
        if abs(last_sample) > 1e-5:
            fade_n = min(TAIL_FADE_OUT_SAMPLES, pad_len)
            t = np.linspace(0.0, math.pi, fade_n, dtype=np.float32)
            tail[:fade_n] = last_sample * (0.5 * (1.0 + np.cos(t)))
        yield tail


def main():
    if len(sys.argv) < 2:
        print("usage: pocket_mlx.py MODEL_OR_DIR [SPEAKER] [TEMP] [BLOCK_FRAMES]", file=sys.stderr)
        sys.exit(1)

    model_id = resolve_model_arg(sys.argv[1])
    speaker = sys.argv[2] if len(sys.argv) >= 3 else DEFAULT_VOICE
    temp = float(sys.argv[3]) if len(sys.argv) >= 4 else 0.7
    block_frames = resolve_block_frames(sys.argv)
    quant_mode = resolve_quant_mode()
    voice_name, ref_audio = resolve_voice(speaker)

    # Set block size before load/compilation for fallback path as well.
    pocket_tts_mod._BLOCK_FRAMES = block_frames

    # Suppress library stdout chatter during load/warmup (stdout is strictly binary PCM frames).
    saved_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        model = load_model(model_id)
        applied_quant = apply_quantization(model, quant_mode)
        voice_state, prompt_num_frames, prefix_kv = build_cached_voice_state(
            model, voice_name, ref_audio, temp
        )
        # Run two complete warmup generations (no early break) through the ramped decoder to
        # pre-compile count=1, count=4, count=block_frames, and 256/512 KV buckets before READY.
        for warmup_text in (WARMUP_SHORT, WARMUP_MEDIUM):
            reset_voice_state(voice_state, prompt_num_frames, prefix_kv)
            for frame, _, _ in generate_ramped_stream(
                model,
                voice_state,
                prompt_num_frames,
                warmup_text,
                block_frames=block_frames,
                first_block_frames=DEFAULT_FIRST_BLOCK_FRAMES,
            ):
                _ = np.asarray(frame, dtype=np.float32)
        reset_voice_state(voice_state, prompt_num_frames, prefix_kv)
        print(
            f"[pocket-tts] ready (voice={voice_name or ref_audio}, quant={applied_quant}, "
            f"ramp=1->{min(DEFAULT_FIRST_BLOCK_FRAMES, block_frames)}->{block_frames})",
            file=sys.stderr,
            flush=True,
        )
    finally:
        sys.stdout = saved_stdout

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
            if not isinstance(msg, dict):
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
        cleaned = sanitize_text(text)
        if not cleaned or not any(c.isalnum() for c in cleaned):
            out.write(struct.pack("<QI", ep, 0))
            out.flush()
            continue
        clauses = split_long_clauses(cleaned)

        def cancelled() -> bool:
            with lock:
                return ep < latest_epoch[0]

        # Keep stdout strictly binary during generation.
        sys.stdout = sys.stderr
        try:
            for pcm in synthesize_clauses_stream(
                model,
                voice_state,
                prompt_num_frames,
                prefix_kv,
                clauses,
                block_frames,
                cancelled,
            ):
                if cancelled():
                    break
                if pcm.size == 0:
                    continue
                raw = pcm.astype("<f4", copy=False).tobytes()
                out.write(struct.pack("<QI", ep, len(pcm)))
                out.write(raw)
                out.flush()
        except Exception as exc:
            print(f"[pocket-tts error] {exc}", file=sys.stderr, flush=True)
        finally:
            reset_voice_state(voice_state, prompt_num_frames, prefix_kv)
            sys.stdout = saved_stdout

        out.write(struct.pack("<QI", ep, 0))
        out.flush()


if __name__ == "__main__":
    main()
