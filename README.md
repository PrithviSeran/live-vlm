# live-vlm

An open-source, standalone Rust inference runtime and post-training framework for **local, live, full-duplex multimodal AI** — watching continuous video/screen streams, listening continuously to speech, and deciding in real time when to act, speak, or stay silent.

Built from first principles in Rust + custom CUDA kernels for hybrid recurrent/attention Vision-Language Models (starting with Apache-2.0 **Qwen4-35B-A3B**), with **real-time computer use** as its first flagship application and benchmark.

> **Status:** Active research & engineering. Phase 2 single-graph CUDA decode is complete and verified at **198.8 tok/s** on an H200 (**13.4×** faster than Phase 1 Candle and **>2×** reported 96 tok/s baselines for Qwen4-35B-A3B on H200), matching official PyTorch Qwen4 (`48/48` greedy tokens identical, `0` errors under `compute-sanitizer`). Full-duplex timing/silence post-training and Apple Silicon local quantized backends are next.

---

## Why `live-vlm`?

Standard inference engines (`vLLM`, `SGLang`, `Ollama`) and open VLMs are **turn-based**: they wait for a complete prompt, ingest a full frame from scratch, generate a reply, and stop. Live environments — driving a desktop alongside a human, monitoring continuous video feeds, or acting as an on-device robotics/edge System-2 brain — are not turn-based:

1. **Pixels change while the model is thinking.** Re-reading full frames on every update creates a massive vision-token tax outside datacenter GPUs.
2. **Humans speak and interrupt mid-action.** A live agent needs token-level barge-in rollback and stale-target action cancellation, not a blocking request/response queue.
3. **Most of the time, the right output is silence.** Stock turn-based VLMs have a `0.000` probability of ending a turn silently on a live stream.

`live-vlm` addresses both the **runtime** and **model** layers under Apache-2.0:

- **Zero-Python standalone Rust streaming engine** implementing Qwen4-35B-A3B's full hybrid architecture: 30 Gated DeltaNet recurrent layers, 10 sparse-attention layers, 256-expert MoE (8 active + shared), 4-wide hyper-connection residual streams, host-resident 41 GB n-gram PLE table, and 27-layer ViT.
- **Zero-allocation single-graph CUDA decode (`198.8 tok/s` on H200 BF16)** with a static 32k KV slab, 8+1 free-list rollback snapshot pool (`198.4 tok/s` with per-token snapshots), fused MoE / Gated DeltaNet / StreamMix / Sparse Attention / ViT kernels, and bit-exact deterministic replay.
- **Zero-shot `region=N` changed-region vision compression:** Cuts vision tokens to **15–19%** of full frames (**5–7× reduction**) while hitting **95.0%** (`38/40`) on unseen synthetic UI pages and **84.8%** (`78/92`; **91.7%** inside changed regions) on real-time screen cases — beating whole-screen control (`77/92`) with zero fine-tuning.
- **Full-duplex real-time loop:** Continuous Kyutai streaming ASR (`kyutai/stt-1b-en_fr-candle`), token-level barge-in interruption (**248 ms** median voice stop on live macOS), stale-target click cancellation, bounded two-tier context compaction (`≤ 32k` tokens), and lossless diff + 2D motion transport.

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
| **P2.6 (Current `HEAD`)** | **Zero-allocation single-graph CUDA decode** | **5.0 ms/tok** | **198.8 tok/s** | [`p2-6-cuda-graph`](engine/results/p2-6-cuda-graph/) |

- **Per-token rollback snapshots enabled:** `5.0 ms/tok` (**198.4 tok/s**) at 3,920 context tokens.
- **Numerical parity (`p2-6-cuda-graph/real_match.txt`):** Matches official PyTorch Qwen4 BF16 (`48/48` greedy output tokens identical; logit relative distance `0.43` vs official PyTorch incremental self-distance `0.51`).
- **Vision efficiency (`1280` + `adaptive:0` + `region=N`):** `38/40` (**95.0%**) unseen synthetic UI pages, `78/92` (**84.8%**, `11/12` = **91.7%** inside changed regions) real-time screen cases at **15–19%** of full-frame vision tokens (vs `77/92` whole-screen control).
- **Live macOS desktop session (`237 s`, Safari / Apple Mail / Gmail):** **248 ms** median voice barge-in stop, `0` unreadable tool calls, `0` repeat loops.
- **Key empirical finding (`learn-v2`):** Controlled LoRA + LLM-JEPA state-alignment study (`21.2M` params) diagnosed why sparse changed-square diffs fail on Qwen4 — 30 of 40 layers are recurrent Gated DeltaNet without 2D mRoPE, breaking implicit grid counting — leading directly to the zero-shot bbox-headed rectangular crop solution (`region=N`).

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
                                                                                                  + 8+1 rollback pool)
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
| [`engine/`](engine/) | Standalone Rust streaming inference engine, custom CUDA kernels (`engine/cuda/`), parity/invariant tests, GPU pod scripts (`engine/pod/`), PyTorch reference & LoRA/JEPA training scripts (`engine/reference/`), and archived measurements (`engine/results/`). See [`engine/README.md`](engine/README.md). |
| [`mac-client/`](mac-client/) | Native macOS ScreenCaptureKit + microphone streaming client with lossless diff/motion transport and standalone diff profiler. See [`mac-client/README.md`](mac-client/README.md). |
| [`skydive-bench/`](skydive-bench/) | Live clock-driven real-time computer-use evaluation harness comparing open-source real-time agents on 10 continuous desktop tasks. See [`skydive-bench/README.md`](skydive-bench/README.md). |
| [`Engine design.md`](Engine%20design.md) | Core engine architecture, streaming invariants, and Phase 1 parity measurements. |
| [`Region crop design.md`](Region%20crop%20design.md) | `learn-v2` DeltaNet root-cause analysis and zero-shot `region=N` crop design. |
| [`Pre-CUDA optimization design.md`](Pre-CUDA%20optimization%20design.md) | Milestones M1–M3: resolution scaling, two-tier ≤32k compaction, and adaptive thinking. |
| [`Phase 2 CUDA kernel design.md`](Phase%202%20CUDA%20kernel%20design.md) | Detailed custom CUDA kernel, static slab, and single-graph decode specification. |
| [`reports/`](reports/) | Post-training research plans for Qwen4 real-time duplex conversion and overview report. |
| [`Local streaming computer use.md`](Local%20streaming%20computer%20use.md) | Chronological decision log with epistemic provenance (`Decided` / `Measured` / `Checked` / `Reported`). |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Engineering, adversarial review, verification ladder, and git standards. |

---

## Quick Start (Runs Locally Without a GPU)

The engine ships with a timing-accurate scripted stand-in and tiny-model parity fixtures so you can build, test, and run end-to-end streaming loops locally on macOS or Linux in minutes.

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
- [x] **Vision Efficiency:** Diagnosed DeltaNet sparse-patch failure (`learn-v2`); solved zero-shot with `region=N` crops (15–19% vision tokens, `95.0%` pages / `84.8%` cases).
- [x] **Phase 2.0 – 2.6 (CUDA):** Fused ViT, MoE, StreamMix, N-gram, Gated DeltaNet, Sparse Attention, static 32k KV slab + 8+1 snapshot pool, and zero-allocation single-graph CUDA decode (**198.8 tok/s** on H200).
- [ ] **Phase 2.7 (MTP + Compact Actions):** Native Qwen4 multi-token prediction speculative verification + compact action syntax gate (targeting ~75–155 ms live actions).
- [ ] **Full-Duplex Timing & Silence Post-Training:** Teacher-derived earliest-answer timing labels + window loss + on-policy rollouts so the model learns when to stay silent on a live stream without collapsing.
- [ ] **Local Consumer Hardware:** Quantized Apple Silicon (MLX / Metal) and single-GPU / Jetson Thor paths targeting <300 ms live local execution.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
