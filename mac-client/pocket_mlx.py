#!/usr/bin/env python3
"""Persistent Apple Silicon MLX Kyutai Pocket TTS streaming worker for `mac-client`.

Streams 24 kHz mono f32 PCM at ~13-14x real time (~15 ms TTFA, 0 ms CoreAudio underrun) on M-series
Macs directly into mac-client's CoreAudio PlaybackQueue with zero H200 GPU contention and instant
5 ms local barge-in.

Fast-path design:
  - Speaker conditioning KV state is computed and evaluated once at startup (`get_state_for_audio_prompt`)
    and restored in O(1) before/after every utterance (saving ~63 ms per sentence).
  - Frames stream directly from `model.generate_audio_stream` with no 240 ms chunk holdback so
    Frame 0 (80 ms = 1,920 samples) flushes immediately (~15 ms).
  - `_BLOCK_FRAMES` defaults to 12 (configurable via `POCKET_BLOCK_FRAMES` or 4th CLI arg) so
    Block 1 finishes (~48 ms) well inside Frame 0's 80 ms playback window (0 ms underrun).
  - Two full warmup generations (short + ~15-word sentence, no early break) pre-compile both
    `count=1` and `count=_BLOCK_FRAMES` graphs and 256/512 KV buckets before printing `READY`.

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
import os
import queue
import re
import struct
import sys
import threading
from pathlib import Path
from typing import Optional, Tuple

import mlx.core as mx
import numpy as np

# Keep Hugging Face / tqdm progress bars off stdout/stderr so protocol stays clean.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import mlx_audio.tts.models.pocket_tts.pocket_tts as pocket_tts_mod
from mlx_audio.tts.utils import load_model

DEFAULT_REPO = "mlx-community/pocket-tts"
DEFAULT_VOICE = "fantine"
DEFAULT_BLOCK_FRAMES = 12
VALID_VOICES = ("alba", "marius", "javert", "jean", "fantine", "cosette", "eponine", "azelma")
WARMUP_SHORT = "... Ready."
WARMUP_MEDIUM = (
    "... Sure thing, I am opening Settings right now so we can check your display preferences together."
)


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


def main():
    if len(sys.argv) < 2:
        print("usage: pocket_mlx.py MODEL_OR_DIR [SPEAKER] [TEMP] [BLOCK_FRAMES]", file=sys.stderr)
        sys.exit(1)

    model_id = resolve_model_arg(sys.argv[1])
    speaker = sys.argv[2] if len(sys.argv) >= 3 else DEFAULT_VOICE
    temp = float(sys.argv[3]) if len(sys.argv) >= 4 else 0.7
    block_frames = resolve_block_frames(sys.argv)
    voice_name, ref_audio = resolve_voice(speaker)

    # Set block size before load/compilation so Frame 1 completes within Frame 0's 80 ms window.
    pocket_tts_mod._BLOCK_FRAMES = block_frames

    # Suppress library stdout chatter during load/warmup (stdout is strictly binary PCM frames).
    saved_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        model = load_model(model_id)
        voice_state, prompt_num_frames, prefix_kv = build_cached_voice_state(
            model, voice_name, ref_audio, temp
        )
        # Run two complete warmup generations (no early break) to pre-compile count=1,
        # count=block_frames, and 256/512 KV capacity buckets before serving real turns.
        for warmup_text in (WARMUP_SHORT, WARMUP_MEDIUM):
            reset_voice_state(voice_state, prompt_num_frames, prefix_kv)
            for frame in model.generate_audio_stream(
                model_state=voice_state, text_to_generate=warmup_text
            ):
                _ = np.asarray(frame, dtype=np.float32)
        reset_voice_state(voice_state, prompt_num_frames, prefix_kv)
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

        last_sample = 0.0
        emitted_any = False

        # Keep stdout strictly binary during generation.
        sys.stdout = sys.stderr
        gen = None
        try:
            for clause_idx, clause in enumerate(clauses):
                if cancelled():
                    break
                # Leading ellipsis prevents Pocket TTS from swallowing short opening words (e.g. "Sure,", "Yep,").
                prompt = clause if clause.startswith(".") else f"... {clause}"
                reset_voice_state(voice_state, prompt_num_frames, prefix_kv)
                gen = model.generate_audio_stream(
                    model_state=voice_state, text_to_generate=prompt
                )
                clause_emitted = False
                for frame in gen:
                    if cancelled():
                        break
                    pcm = np.asarray(frame, dtype=np.float32).reshape(-1)
                    if pcm.size == 0:
                        continue
                    pcm = np.clip(pcm, -1.0, 1.0)
                    last_sample = float(pcm[-1])
                    emitted_any = True
                    clause_emitted = True
                    raw = pcm.astype("<f4", copy=False).tobytes()
                    out.write(struct.pack("<QI", ep, len(pcm)))
                    out.write(raw)
                    out.flush()
                    if cancelled():
                        break
                if gen is not None:
                    try:
                        gen.close()
                    except Exception:
                        pass
                    gen = None
                if clause_emitted and clause_idx + 1 < len(clauses) and not cancelled():
                    # Smooth 5 ms fade + 35 ms breath gap between split clauses (zero DC pop).
                    gap = np.zeros(960, dtype=np.float32)
                    if abs(last_sample) > 1e-5:
                        gap[:120] = last_sample * np.linspace(1.0, 0.0, 120, dtype=np.float32)
                    last_sample = 0.0
                    out.write(struct.pack("<QI", ep, len(gap)))
                    out.write(gap.astype("<f4", copy=False).tobytes())
                    out.flush()
        except Exception as exc:
            print(f"[pocket-tts error] {exc}", file=sys.stderr, flush=True)
        finally:
            if gen is not None:
                try:
                    gen.close()
                except Exception:
                    pass
            reset_voice_state(voice_state, prompt_num_frames, prefix_kv)
            sys.stdout = saved_stdout

        if emitted_any and not cancelled():
            # Smooth 5 ms tail ramp to zero + 75 ms silence so CoreAudio drains cleanly with zero pop.
            tail = np.zeros(1920, dtype=np.float32)
            if abs(last_sample) > 1e-5:
                tail[:120] = last_sample * np.linspace(1.0, 0.0, 120, dtype=np.float32)
            out.write(struct.pack("<QI", ep, len(tail)))
            out.write(tail.astype("<f4", copy=False).tobytes())

        out.write(struct.pack("<QI", ep, 0))
        out.flush()


if __name__ == "__main__":
    main()
