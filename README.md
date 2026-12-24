# live-vlm

An open-source, standalone Rust inference engine and streaming runtime for **local, live, full-duplex multimodal AI** — watching continuous video/screen streams, listening continuously to speech, and deciding in real time when to act, speak, or stay silent.

Built from first principles in Rust + custom CUDA kernels for hybrid recurrent/attention Vision-Language Models (starting with Apache-2.0 **Qwen4-35B-A3B**).

> **Status:** Active engineering. Phase 2.6B (zero-allocation single-graph CUDA decode + native Qwen4 MTP K=3 speculative verification) is complete and verified on a single H200 in BF16 at **198.8 tok/s** raw decode (**259.5 tok/s** on XML tool calls with per-token rollback snapshots, **287.3 tok/s** greedy MTP match) — **13.4×–19.4×** faster than Phase 1 Candle (`14.8 tok/s`) and **2×–3×** reported `96 tok/s` baselines, matching official PyTorch Qwen4 (`48/48` greedy tokens identical, `0` errors under `compute-sanitizer`).

---

## Why `live-vlm`?

Standard inference engines (`vLLM`, `SGLang`, `Ollama`) and open VLMs are **turn-based**: they wait for a complete prompt, ingest a full frame from scratch, generate a reply, and stop. Live environments — driving a desktop alongside a human, monitoring continuous video feeds, or acting as an on-device edge/robotics System-2 runtime — are not turn-based:

1. **Pixels change while the model is thinking.** Re-reading full frames on every update creates a massive vision-token tax outside datacenter GPUs.
2. **Humans speak and interrupt mid-action.** A live agent needs token-level barge-in rollback and stale-target action cancellation, not a blocking request/response queue.
3. **Most of the time, the right output is silence.** Stock turn-based VLMs have a `0.000` probability of ending a turn silently on a live stream.

`live-vlm` solves the runtime and vision-streaming stack from scratch under Apache-2.0:

- **Zero-Python standalone Rust streaming engine** implementing Qwen4-35B-A3B's full hybrid architecture: 30 Gated DeltaNet recurrent layers, 10 sparse-attention layers, 256-expert MoE (8 active + shared), 4-wide hyper-connection residual streams, host-resident 41 GB n-gram PLE table, and 27-layer ViT.
- **Custom CUDA Graph + Native MTP Engine (`198.8 → 287.3 tok/s` on H200 BF16):** Static 32k KV slab, 8+1 free-list rollback snapshot pool, fused ViT / MoE / Gated DeltaNet / StreamMix / Sparse Attention kernels, zero-allocation single-graph decode, and native Qwen4 MTP K=3 speculative verification with single-pass verify.
- **Zero-shot `region=N` changed-region vision compression:** Cuts vision tokens to **15–19%** of full frames (**5–7× reduction**) while reaching **95.0%** (`38/40`) on unseen synthetic UI pages and **84.8%** (`78/92`; **91.7%** inside changed regions) on real-time screen cases — beating whole-screen control (`77/92`) with zero fine-tuning.
- **Full-duplex real-time loop:** Continuous Kyutai streaming ASR (`kyutai/stt-1b-en_fr-candle`), token-level barge-in interruption (**248 ms** median voice stop on live macOS), stale-target click cancellation, bounded two-tier context compaction (`≤ 32k` tokens), lossless diff + 2D motion transport, and deterministic JSONL + PNG session replay.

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
| **P2.6B (Current `HEAD`)** | **Native Qwen4 MTP K=3 speculative decode & single-pass verify** | **3.5 – 3.9 ms/tok** | **259.5 – 287.3 tok/s** | [`p2-6b-mtp`](engine/results/p2-6b-mtp/) |

- **MTP throughput & exactness (`p2-6b-mtp`):** `287.3 tok/s` greedy match (`48/48` tokens identical to official PyTorch Qwen4; `2.36` avg accepted drafts/cycle), and `259.5 tok/s` (`3.9 ms/tok`) on XML tool calls with per-token rollback snapshots enabled (`2.86 tok/cycle`).
- **Vision efficiency (`1280` + `adaptive:0` + `region=N`):** `38/40` (**95.0%**) unseen synthetic UI pages, `78/92` (**84.8%**, `11/12` = **91.7%** inside changed regions) real-time screen cases at **15–19%** of full-frame vision tokens (vs `77/92` whole-screen control).
- **Live macOS desktop session (`237 s`, Safari / Apple Mail / Gmail):** **248 ms** median voice barge-in stop, `0` unreadable tool calls, `0` repeat loops.

---

## Architecture

```text
Client (macOS / Linux / Camera / API)         live-vlm Engine (Rust + CUDA / Candle)
-------------------------------------         --------------------------------------
video/screen -> Diff(moves, t=0) -> PNG  ---> Receiver (pixel-exact state) -> Region Crops -> ViT -+
typed/API events ---------------------------------------------------------------------------------+ |
microphone -----------------------------> Kyutai Streaming ASR (moshi) -> words, pauses ---------+ |
                                                                                                  v v
                                                                                         Stream (full-duplex loop)
                                                                                                  |
                                                                                         Session (Qwen4 + GDN/KV slabs
                                                                                                  + 8+1 rollback pool + MTP)
                                                                                                  |
shown to user  <------------- streamed text / think tokens <--------------------------------------+
action executor <----------- stale-target check <----- completed <tool_call> <--------------------+
action result  -------------> tool turn ----------------------------------------------------------^
                                                                                                  |
                                              Recorder (deterministic JSONL + PNG replay) <-------+
```

---

## Repository Layout

| Path | Description |
|---|---|
| [`engine/`](engine/) | Standalone Rust streaming inference engine (`src/`), custom CUDA kernels (`cuda/`), parity/invariant/CUDA tests (`tests/`), GPU pod scripts (`pod/`), PyTorch parity & LoRA/JEPA training scripts (`reference/`), and archived H200 measurements (`results/`). See [`engine/README.md`](engine/README.md). |
| [`mac-client/`](mac-client/) | Native macOS ScreenCaptureKit + microphone streaming client with lossless 2D motion/square diff transport and standalone diff profiler. See [`mac-client/README.md`](mac-client/README.md). |

---

## Quick Start (Runs Locally Without a GPU)

The engine ships with a timing-accurate scripted stand-in and tiny-model parity fixtures so you can build, test, and run end-to-end streaming loops locally on macOS or Linux.

### 1. Run the Test Suite

```bash
cd engine
cargo test --release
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

### 3. Run Against Real `Qwen4-35B-A3B` on CUDA

```bash
cd engine
cargo build --release --features cuda
target/release/engine --model /path/to/qwen4 --ears /path/to/stt --device cuda --dtype bf16 --live --regions
```

See [`engine/README.md`](engine/README.md) for GPU pod packaging (`pod/pack.sh`, `pod/run.sh`), PyTorch parity checks (`real match`, `real speed`, `real behave`), and deterministic session replay.

---

## Roadmap

- [x] **Phase 1:** Exact standalone Rust inference engine for Qwen4-35B-A3B (Candle), streaming loop, Kyutai ASR, deterministic replay, and live macOS client.
- [x] **Vision Efficiency:** Zero-shot `region=N` crops cutting vision tokens to 15–19% while beating whole-screen control (`95.0%` pages / `84.8%` cases).
- [x] **Phase 2.0 – 2.6B (CUDA + MTP):** Fused ViT, MoE, StreamMix, N-gram, Gated DeltaNet, Sparse Attention, static 32k KV slab + 8+1 snapshot pool, zero-allocation single-graph CUDA decode (**198.8 tok/s**), and native Qwen4 MTP K=3 speculative verification (**259.5–287.3 tok/s** on H200).
- [ ] **Full-Duplex Timing & Silence Post-Training:** Teacher-derived earliest-answer timing labels + window loss + on-policy rollouts so the model learns when to stay silent on a live stream without collapsing.
- [ ] **Local Consumer Hardware:** Quantized Apple Silicon (MLX / Metal) and single-GPU / Jetson Thor paths targeting <300 ms live local execution.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
