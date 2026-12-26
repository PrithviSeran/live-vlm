#!/usr/bin/env python3
"""Persistent Apple Silicon MLX Kyutai Pocket TTS streaming worker for `mac-client`.

Streams 24 kHz mono f32 PCM at ~11-12x real time (RTF ~0.08, ~130-200 ms TTFA) on M-series Macs
directly into mac-client's CoreAudio PlaybackQueue with zero H200 GPU contention and instant barge-in.

Protocol (identical to `caramel_mlx.py`):
  - Prints `READY` on stderr once weights are loaded and 1 warmup synthesis completes.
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

import numpy as np

# Keep Hugging Face / tqdm progress bars off stdout/stderr so protocol stays clean.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from mlx_audio.tts.utils import load_model

DEFAULT_REPO = "mlx-community/pocket-tts"
DEFAULT_VOICE = "fantine"
STREAM_INTERVAL_S = 0.24
VALID_VOICES = ("alba", "marius", "javert", "jean", "fantine", "cosette", "eponine", "azelma")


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
    # Map legacy Caramel/Qwen speaker names gracefully onto natural Pocket TTS voices.
    if low in ("male", "caramel-2-male", "aiden", "ryan"):
        return "alba", None
    if low in ("female", "caramel-2-female", "serena", "vivian"):
        return DEFAULT_VOICE, None
    return DEFAULT_VOICE, None


def main():
    if len(sys.argv) < 2:
        print("usage: pocket_mlx.py MODEL_OR_DIR [SPEAKER] [TEMP]", file=sys.stderr)
        sys.exit(1)

    model_id = resolve_model_arg(sys.argv[1])
    speaker = sys.argv[2] if len(sys.argv) >= 3 else DEFAULT_VOICE
    temp = float(sys.argv[3]) if len(sys.argv) >= 4 else 0.7
    voice_name, ref_audio = resolve_voice(speaker)

    # Suppress library stdout chatter during load (stdout is reserved strictly for binary PCM frames).
    saved_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        model = load_model(model_id)
        gen_kwargs = {"stream": True, "streaming_interval": STREAM_INTERVAL_S, "temperature": temp}
        if ref_audio is not None:
            gen_kwargs["ref_audio"] = ref_audio
        else:
            gen_kwargs["voice"] = voice_name
        # Warm up MLX graph + voice embedding once before signalling READY.
        for _ in model.generate(text="Ready.", **gen_kwargs):
            break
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
        # Leading ellipsis prevents Pocket TTS from swallowing short opening words (e.g. "Sure,", "Yep,").
        prompt = cleaned if cleaned.startswith(".") else f"... {cleaned}"

        cancelled = lambda: ep < latest_epoch[0]
        last_sample = 0.0
        emitted_any = False

        # Keep stdout strictly binary during generation.
        sys.stdout = sys.stderr
        try:
            for res in model.generate(text=prompt, **gen_kwargs):
                if cancelled():
                    break
                pcm = np.asarray(res.audio, dtype=np.float32).reshape(-1)
                if pcm.size == 0:
                    continue
                pcm = np.clip(pcm, -1.0, 1.0)
                last_sample = float(pcm[-1])
                emitted_any = True
                raw = pcm.astype("<f4", copy=False).tobytes()
                out.write(struct.pack("<QI", ep, len(pcm)))
                out.write(raw)
                out.flush()
        except Exception as exc:
            print(f"[pocket-tts error] {exc}", file=sys.stderr, flush=True)
        finally:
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
