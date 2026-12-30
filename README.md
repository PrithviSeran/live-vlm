<p align="center">
  <img src="assets/logo.png" alt="live-vlm" width="128" height="128" />
</p>

<h1 align="center">live-vlm</h1>

An open-source, standalone Rust inference engine and streaming runtime for **local, live, full-duplex multimodal AI** — watching continuous video/screen streams, listening continuously to speech, speaking back locally with hardware AEC barge-in, and acting or drawing directly on screen in real time.

Built from first principles in Rust + custom CUDA kernels (and an Apple Silicon MLX backend) for hybrid recurrent/attention Vision-Language Models (starting with Apache-2.0 **Qwen4-35B-A3B**).

> **Status:** Active engineering. Always-live macOS computer-use (`RegionsLocal` crops, Native Retina `2×` Foveated Zoom, Advancing Sawtooth compaction, See-Through Canvas, E8 LoRA adapter, and full-duplex Kyutai STT + local Apple Silicon Kyutai Pocket TTS MLX + CoreAudio hardware AEC) is running live on H200 BF16 at **233–287 tok/s**. See [`DECISION_LOG.md`](DECISION_LOG.md) for the complete architecture and measured progression.

---

## Why `live-vlm`?

Standard inference engines (`vLLM`, `SGLang`, `Ollama`) and open VLMs are **turn-based**: they wait for a complete prompt, ingest a full frame from scratch, generate a reply, and stop. Live environments — driving a desktop alongside a human, monitoring continuous video feeds, or acting as an on-device edge/robotics System-2 runtime — are not turn-based:

1. **Pixels change while the model is thinking.** Re-reading full frames on every update creates a massive vision-token tax outside datacenter GPUs.
2. **Humans speak and interrupt mid-action.** A live agent needs token-level barge-in rollback, hardware AEC, sub-second local TTS, and stale-target action cancellation — not a blocking request/response queue.
3. **Most of the time, the right output is silence.** Stock turn-based VLMs have a `0.000` probability of ending a turn silently on a live stream.

`live-vlm` solves the runtime, vision-streaming, and audio stack under Apache-2.0:

- **Standalone Rust streaming engine** implementing Qwen4-35B-A3B's full hybrid architecture: 30 Gated DeltaNet recurrent layers, 10 sparse-attention layers, 256-expert MoE (8 active + shared), 4-wide hyper-connection residual streams, host-resident 41 GB n-gram PLE table, and 27-layer ViT, with both a **custom CUDA Graph + native MTP K=3** backend and an **Apple Silicon MLX** backend.
- **Changed-region crops + Native Retina `2×` Foveated Zoom:** Cuts vision tokens to **15–19%** of full frames via `RegionsLocal` connected-component crops, and lets the model call `zoom(box)` on demand to inspect tiny pro-app buttons at full `2×` Retina clarity (`53.6%` on frozen `eval-real-v1` ScreenSpot-Pro / dense pro apps; `91.7%` on `eval-v2` live macOS suite).
- **Advancing Sawtooth Compaction + Always-Live `[silent]` Loop:** Sustained multi-minute sessions inside static 32K KV slabs (`16K` passive / `26K` active / `12K` text-only Upper Sash) with `[silent]` sentinel rewinding and duplicate-speech attractor protection.
- **Full-duplex Kyutai audio stack:**
  - **STT (Engine):** Kyutai Streaming STT (`kyutai/stt-1b-en_fr-candle`) with VAD speech-onset barge-in (`Out::StopSound`).
  - **TTS (Local Mac):** Apple Silicon **Kyutai Pocket TTS MLX** (`mlx-community/pocket-tts` via `mac-client/pocket_mlx.py`) streaming into CoreAudio `VoiceProcessingIO` (24 kHz mono + hardware AEC + 5 ms fade-out barge-in), leaving the H200 100% dedicated to Qwen4 + STT.
- **See-Through Interactive Canvas:** Floating transparent overlay (`canvas_draw` shapes/annotations + malleable HTML/CSS/SVG/Canvas2D/JS widgets with bidirectional `emit` events) that stays click-through outside interactive cards.

---

## Measured Results (H200 BF16 & Live macOS)

### Phase 2 Custom CUDA Engine Progression (`Qwen4-35B-A3B`, single H200, BF16)

Every stage is verified against official PyTorch Qwen4 (`real match`) and audited with `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`: `0` errors). Raw logs live under [`engine/results/`](engine/results/).

| Stage | What Changed | Decode Latency | Throughput | Result Dir |
|---|---|---:|---:|---|
| Phase 1 (Candle BF16) | Reference exact Rust backend | 67.5 ms/tok | 14.8 tok/s | [`pod-evening`](engine/results/pod-evening/) |
| P2.0 – P2.1 | CUDA harness, RMSNorm, Fast ViT (`9.25×` ViT) | 44.5 ms/tok | 22.5 tok/s | [`p2-0-1-vit`](engine/results/p2-0-1-vit/) |
| P2.2 | Fused MoE decode & deterministic prefill | 27.9 ms/tok | 35.9 tok/s | [`p2-2-moe`](engine/results/p2-2-moe/) |
| P2.3 | Fused StreamMix, `add_back`, Layer-1 N-gram, GPU argmax | 19.3 ms/tok | 51.8 tok/s | [`p2-3-mix-ngram`](engine/results/p2-3-mix-ngram/) |
| P2.4 | Fused Gated DeltaNet decode & IEEE-FP32 chunkwise prefill | 8.8 ms/tok | 113.5 tok/s | [`p2-4-gdn`](engine/results/p2-4-gdn/) |
| P2.5 | Static 32k KV slab, 8+1 snapshot pool, fused Sparse Attention | 5.9 ms/tok | 169.2 tok/s | [`p2-5-sparse-attn`](engine/results/p2-5-sparse-attn/) |
| P2.6 | Zero-allocation single-graph CUDA decode | 5.0 ms/tok | 198.8 tok/s | [`p2-6-cuda-graph`](engine/results/p2-6-cuda-graph/) |
| **P2.6B** | **Native Qwen4 MTP K=3 speculative decode & single-pass verify** | **3.5 – 3.9 ms/tok** | **259.5 – 287.3 tok/s** | [`p2-6b-mtp`](engine/results/p2-6b-mtp/) |

### E8 Post-Training & Live Session Benchmarks

- **Frozen Real-World Grounding (`eval-real-v1`, 220 ScreenSpot-Pro / crop / recovery steps at `1280`):** **`53.6%`** (`118/220`, `+13.1 pp` over Stock `40.5%`), **`50.0%`** on dense pro apps (Blender, Photoshop, DaVinci Resolve, Illustrator, VSCode), with **`87.3%`** zoom target-in-box recall and **`56.4%`** post-zoom pass rate.
- **Frozen 8-Axis Live macOS Suite (`eval-v2`, 169 steps):** **`91.7%`** (`155/169`) overall — **`94.0%`** active (`96.4%` grounding, `96.6%` actions, `100.0%` visual QA) and **`92.3%`** (`12/13`) visual-only screen-change silence, with `0` malformed tool calls and `0` TTS issues.
- **6-Minute Always-Live macOS Session ([`e8-always-live-v2`](engine/results/e8-always-live-v2/)):** **`233.7 tok/s`** decode, **`10,007 squares/s`** ViT encode, **`290 ms`** median capture-to-read latency, **`448 ms`** median TTFT, `77/155` turns cleanly rewound as `[silent]`, `4` seamless Sawtooth episode compactions (`16K → 4.2K–5.3K`), `2` Native Retina `2×` Zooms, and `0` duplicate spoken loops.

---

## Architecture

```text
mac-client (macOS / Apple Silicon)            live-vlm Engine (H200 CUDA / Local MLX)
----------------------------------            ---------------------------------------
ScreenCaptureKit (5 FPS, 1280w) -> Diff/PNG -> Receiver -> RegionsLocal Crops -> ViT -+
Native Retina 2x Zoom (SCScreenshotManager) -> ToEngine::ZoomImage -------------------+
CoreAudio VoiceProcessingIO (Mic + HW AEC) --> Kyutai Streaming STT -> words, pauses -+
typed / canvas widget emit events ----------->                                        v
                                                                              Stream (full-duplex loop +
                                                                                      Sawtooth compaction)
                                                                                      |
                                                                              Session (Qwen4 + GDN/KV slabs
                                                                                      + 8+1 rollback + MTP)
                                                                                      |
Kyutai Pocket TTS MLX -> CoreAudio Playback <- Out::Say / Out::StopSound (VAD) <------+
See-Through Canvas Overlay (HTML/SVG/JS)    <- Out::Act (canvas / canvas_draw) <------+
CGEvent OS Executor (--act)                 <- stale-target check <- Out::Act  <------+
                                                                                      |
                                              Recorder (deterministic JSONL + PNG) <--+
```

---

## Repository Layout

| Path | Description |
|---|---|
| [`engine/`](engine/) | Standalone Rust streaming inference engine (`src/`), custom CUDA kernels (`cuda/`), Apple Silicon MLX backend (`src/mlx/`), parity/invariant/CUDA tests (`tests/`), GPU pod scripts (`pod/`), PyTorch parity & LoRA training scripts (`reference/`), and archived H200 measurements (`results/`). See [`engine/README.md`](engine/README.md). |
| [`mac-client/`](mac-client/) | Native macOS ScreenCaptureKit + CoreAudio `VoiceProcessingIO` AEC + local Kyutai Pocket TTS MLX + See-Through Canvas + CGEvent executor client. See [`mac-client/README.md`](mac-client/README.md). |
| [`DECISION_LOG.md`](DECISION_LOG.md) | Chronological architecture, evaluation, and post-training decision record with measured numbers. |

---

## Quick Start (Runs Locally Without a GPU)

The engine ships with a timing-accurate scripted stand-in and tiny-model parity fixtures so you can build, test, and run end-to-end streaming loops locally on macOS or Linux.

### 1. Run the Test Suites

```bash
cd engine && cargo test --release
cd ../mac-client && cargo test --release
```

### 2. Start the Engine (Stand-in Mode) & Connect the Mac Client

```bash
# Terminal 1: start engine at target Phase 2 speeds (add --record /tmp/rec for deterministic replay)
cd engine
cargo run --release --bin engine
```

```bash
# Terminal 2 (macOS): stream test frames or your live screen
cd mac-client
cargo run --release -- --source test --seconds 60 --say "Turn on Dark Mode."
```

### 3. Live Always-On Session (H200 CUDA Engine + Local Mac Client)

On the H200 pod:
```bash
cd engine
cargo build --release --features cuda
target/release/engine --model /workspace/qwen4 --adapter /workspace/adapter-e8-clean.safetensors \
  --ears assets/stt --device cuda --dtype bf16 --live --regions --macos-prompt --voice-mode --canvas --zoom
```

On the Mac (after `ssh -N -L 7878:127.0.0.1:7878 root@HOST -p PORT`):
```bash
cd mac-client
cargo build --release
target/release/mac-client --source screen --sound mic --act --canvas --voice pocket --speaker fantine --max-width 1280
```

See [`engine/README.md`](engine/README.md) for GPU pod packaging (`pod/pack.sh`, `pod/run.sh`), PyTorch parity checks (`real match`, `real speed`, `real behave`), and deterministic session replay.

---

## Roadmap

- [x] **Phase 1:** Exact standalone Rust inference engine for Qwen4-35B-A3B (Candle), streaming loop, Kyutai STT, deterministic replay, and live macOS client.
- [x] **Vision Efficiency & Foveated Zoom:** `RegionsLocal` changed-region crops (`15–19%` vision tokens) + on-demand Native Retina `2×` Zoom + E8 clean LoRA (`53.6%` `eval-real-v1`, `91.7%` `eval-v2`).
- [x] **Phase 2.0 – 2.6B (CUDA + MTP):** Fused ViT, MoE, StreamMix, N-gram, Gated DeltaNet, Sparse Attention, static 32k KV slab + 8+1 snapshot pool, zero-allocation single-graph CUDA decode (**198.8 tok/s**), and native Qwen4 MTP K=3 speculative verification (**259.5–287.3 tok/s** on H200).
- [x] **Always-Live Runtime, Canvas & Local Pocket TTS:** Advancing Sawtooth compaction, `[silent]` sentinel + duplicate-speech rewind, interactive see-through Canvas overlay, Apple Silicon MLX backend, and local Kyutai Pocket TTS MLX + CoreAudio hardware AEC.
- [ ] **Kyutai Audio Optimization & Native Candle-0.11 STT:** Sub-25 ms Pocket TTS TTFA, faster STT turn-end pause & non-blocking audio transport, and encoder-only native Rust Kyutai STT replacing `moshi 0.6.4`.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
