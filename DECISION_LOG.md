# Architecture & Engineering Decision Log

> **Purpose:** Durable record of the architectural, inference, evaluation, and post-training decisions that brought this project from an initial streaming VLM prototype to an always-live, foveated-zoom, full-duplex macOS computer-use engine (**HEAD: `954d1fc`**). Every claim below is anchored to measured evals, live traces, or code commits in this repository.

---

## 1. Current System Snapshot (`954d1fc`)

```mermaid
flowchart LR
    subgraph Mac["macOS Client (mac-client)"]
        SC["ScreenCaptureKit (5 FPS, max_width=1280)"]
        RZ["Native Retina 2x Zoom (SCScreenshotManager)"]
        MIC["CoreAudio VoiceProcessingIO (Hardware AEC + Mic)"]
        TTS["Kyutai Pocket TTS MLX (Local 5ms Barge-in)"]
        CV["See-Through Canvas Overlay (HTML/CSS/SVG/JS)"]
        ACT["CGEvent Mouse/Keyboard Executor"]
    end

    subgraph H200["Inference Engine (H200 CUDA / Local MLX)"]
        STT["Kyutai Streaming STT (0.5s word latency)"]
        DIFF["RegionsLocal Diff + Always-Live Pacing"]
        QWEN["Qwen4-35B-A3B BF16 + adapter-e8-clean (LoRA r=16)"]
        SAW["Advancing Sawtooth Compaction (16K/26K/12K)"]
        GUARD["Silent Sentinel + Dup-Speech Rewind + Sliding Repeat Guard"]
    end

    SC -->|"Diff squares / regions"| DIFF
    RZ -->|"ToEngine::ZoomImage (2x Retina PNG)"| DIFF
    MIC -->|"24kHz PCM"| STT
    STT -->|"Heard: words"| QWEN
    DIFF --> QWEN
    QWEN <--> SAW
    QWEN --> GUARD
    GUARD -->|"Out::Say"| TTS
    GUARD -->|"Out::Zoom"| RZ
    GUARD -->|"Out::Act (Canvas)"| CV
    GUARD -->|"Out::Act (OS)"| ACT
```

### Headline Measured Performance
- **Frozen Real-World Grounding (`eval-real-v1`, 220 real ScreenSpot-Pro / crop / recovery steps at `1280`):**
  - **`53.6%` (`118/220`)** overall (`+13.1 pp` over Stock `40.5%`), **`50.0%` (`20/40`)** on dense pro apps (Blender, Photoshop, DaVinci Resolve, Illustrator, VSCode — exceeding published UI-TARS-1.5-7B `49.6%` and matching GTA1-7B `50.1%` with a rank-16 LoRA).
  - **Foveated Zoom:** `87.3%` (`55/63`) target-in-box recall, **`56.4%` (`31/55`)** post-zoom pass rate, **`3`** zoom-cap stalls (down from `13`).
- **Frozen 8-Axis Live macOS Suite (`eval-v2`, 169 steps):**
  - **`91.7%` (`155/169`)** overall — **`94.0%` (`142/151`)** active (`96.4%` grounding, `96.6%` actions, `94.1%` macOS apps, `100.0%` visual QA, `94.1%` recovery) and **`72.2%` (`13/18`)** quiet (`92.3%` / `12/13` on visual-only screen-change silence).
  - **Hygiene across all `389` eval steps:** `0` malformed tool calls, `0` stale-region calls, `0` TTS issues, `p_end = 0.0000`, `Think Med = 48`.
- **Live End-to-End 6-Minute Always-Live Session (`engine/results/e8-always-live-v2/`):**
  - **`233.7 tok/s`** decode, **`10,007 squares/s`** ViT encode (`182` median squares per diff frame vs `920` full screen).
  - **`290 ms`** median capture-to-read latency (`118 ms` in final tenth), **`448 ms`** median TTFT (`713 ms` P90).
  - `54` actions (`0` unreadable), `77/155` turns cleanly rewound via `[silent]`/`Out::Quiet`, **`0`** duplicate passive spoken loops, `4` seamless Sawtooth episode compactions (`16K → 4.2K–5.3K`), `2` Native Retina `2×` Zooms.
- **Test Suite:** `138` `engine` tests (`62/62` stream tests) + `9` `mac-client` tests passing with zero warnings.

---

## 2. Core Engine & Architecture Decisions

### D1. Rectangular Region Crops (`RegionsLocal`) over Raw Changed Squares & Whole-Frame Streaming
- **Problem:** Sending full `1280×800` frames every tick costs `~920–2,040` visual tokens and `~4.3 s` prep+read latency, filling KV cache rapidly. However, naively sending only disconnected changed `32×32` squares severely hurt accuracy.
- **Measured Evidence (`engine/results/pod-late/behave.txt`, `engine/results/regions/cases.local.json`):**
  | Mode | 92-Step Suite | After Frame 0 (61 steps) | Prep + Read Latency |
  |---|---|---|---|
  | Whole screen every frame | `74/92 (80.4%)` | `52/61 (85.2%)` | `4.29s` |
  | Raw changed squares alone | `61/92 (66.3%)` | `39/61 (63.9%)` | `0.97s` |
  | **Rectangular Region Crops (`RegionsLocal`)** | **`77/92 (83.7%)`** | **`50/61 (82.0%)`** | **`~0.4–1.0s`** |
- **Decision:** Replace raw changed squares with padded connected-component rectangular crops (`cluster_regions`), assigning monotonic region IDs (`Changed region N [x0, y0, x1, y1]`) and local `0..1000` coordinates inside `region = N` (with `region = 0` for full screen). Pair with periodic full-screen refreshes (`full_refresh_every = 12` and on user turns after crops) so spatial context never drifts.
- **Key Sanity Check:** On `eval-real-v1`, `160/220` (`73%`) of steps are pure whole-screen (`Region 0`) frames where Stock Qwen4 gets `36.3%` and E8 gets `50.6%` — proving the `53.6%` ScreenSpot-Pro ceiling is a base-VLM / 1280-resolution limit, **not** a diff-streaming penalty.

### D2. On-Demand Foveated Zoom + Native Retina `2×` Transport (`cbf4e07`, `8c11bf8`)
- **Problem:** After Phase E6 real-data SFT (`44.5%` no-zoom), forensic inspection of `eval-real-v1` exposed the physical root bottleneck: at `1280` width, **`95.3%` (`181/190`) of real desktop hitboxes have `min(w, h) < 32 px`** (Qwen4's ViT patch `UNIT = 32`), with median height `9–11 px` (up to 3 stacked buttons per single ViT token). No amount of LoRA tuning can resolve sub-token icons from blurry downscaled pixels.
- **Decision:**
  1. Add an internal `zoom(box=[x0, y0, x1, y1])` tool (`engine/src/action.rs`, `engine/src/vision.rs`, `engine/src/stream.rs`) that crops and scales the requested area to `<= 256` ViT squares (zero black padding, exact padded↔native coordinate mapping) and injects `Zoomed region N` immediately without touching OS input.
  2. Cap consecutive zooms at `2` with an explicit limit cue on zoom #2 (`"Zoom limit reached — now act directly on region N or reply to the user; do not call zoom again."`).
  3. Add `Rect::zoomed` (`engine/src/patches.rs`) to exempt corner/bezel clicks inside zoomed crops from the double-map false-rejection guard.
  4. On live macOS (`mac-client/src/source.rs`, `mac-client/src/main.rs`), negotiate `ToEngine::NativeZoom { enabled: true }` and capture true **`2×` Retina pixels** via `SCScreenshotManager::capture_sample_buffer` off the TCP reader thread (so barge-in `Out::StopSound` never stalls), falling back seamlessly to local `shown` crops on `Event::Refused`.
- **Measured Outcome:** Zero-shot Foveated Zoom (zero zoom training!) immediately jumped `eval-real-v1` by **`+5.4 pp`** on Stock (`40.5% → 45.9%`) and **`+7.3 pp`** on E6 (`44.5% → 51.8%`), and E8 lifted post-zoom in-box pass to **`56.4%`** while cutting zoom-cap stalls from `13 → 3`. In live testing (`e8-always-live-v2`), the model autonomously triggered Native Retina `2×` Zoom on tiny Bluetooth popovers and Calendar events.

### D3. Local Apple Silicon Kyutai Pocket TTS MLX + Native `candle-core 0.11.1` Kyutai STT (`ac7b2ba`, `936641a`, `8a20faa`, Kyutai A0–A3)
- **Problem:** Running TTS on the remote H200 alongside Qwen4 + STT introduced GPU contention, SSH audio buffering latency, and sluggish barge-in; earlier Caramel-2 / Qwen3-TTS (`6,517` lines) was superseded. On the STT side, `moshi 0.6.4` pulled a second incompatible `candle-core 0.9.1` dependency tree and ran with 560 ms silence pause and non-stream-isolated CUDA execution.
- **Decision:**
  1. Delete legacy Caramel-2 / Qwen3-TTS (`engine/src/tts/*`, `speak.rs`, `bin/speak.rs`, `tests/tts.rs`, `reference/check_tts.py`, `mac-client/caramel_mlx.py`) and `Out::Sound` (**Stage A0**).
  2. Optimize local Mac **Kyutai Pocket TTS MLX** (`mac-client/pocket_mlx.py`, `mac-client/src/local_tts.rs`) with cached speaker KV prefix restore (O(1) zero-copy slice views), `_BLOCK_FRAMES=12`, direct `generate_audio_stream`, 2 full warmups, fast pre-first-dispatch splitting, and duplicate-guard fixes (**Stage A1**).
  3. Cut STT end-of-utterance pause from `7 → 3` frames (`560 ms → 240 ms`, `--stt-pause-frames`), batch silence flush, isolate CUDA STT on `Device::new_cuda_with_stream(0)`, parallelize `spawn_ears()` + `Model::load()`, decouple `ToEngine::Sound` from `decode_png`, and unlock `Sender::prepare_frame` (**Stage A2**).
  4. Replace `moshi` / `candle-old` / `candle-nn` completely with native `candle-core 0.11.1` encoder-only Mimi + 16-layer Kyutai STT LM (`engine/src/stt/{mod,mimi,lm,cuda}.rs` + `engine/cuda/stt.cu`) (**Stage A3**).
- **Measured Outcome (`engine/results/kyutai-audio-opt/`):**
  - **Pocket TTS (Mac):** **14.3–17.6 ms TTFA** (down from `204.4 ms`, **12× faster**), **0.0 ms underrun**, **16.7–17.5× RT**.
  - **Native Kyutai STT:** `0/1600` RVQ code mismatches & `0/50` token mismatches (`max_logit_diff = 1.86e-4`) vs `moshi 0.6.4`; `12/12` `assets/cases/sound/*.wav` 100% identical; **H200 CUDA** `1.6 s` warm load, **`8 ms` avg / `21 ms` worst** per 80 ms chunk (10× RT, 1.9× avg / 2.5× worst faster than `ENGINE_OPS=candle`), `0` `compute-sanitizer memcheck` errors; **Mac Metal** `1.0 s → 0.5 s` load, `34–37 ms → 24–26 ms` avg.

### D4. Interactive See-Through Canvas Engine (`936641a`, `d7a6f8b`, `388fddb`, `8a20faa`)
- **Problem:** A live assistant needs a visual channel back to the user (pointing, labeling live video/camera feeds, whiteboards, floating widgets) without blocking underlying desktop clicks.
- **Decision:**
  1. Ship two complementary tools: fast click-through `canvas_draw` (shapes, arrows, freehand paths, labels in any CSS color/style) and malleable `canvas` (arbitrary HTML/CSS/SVG/Canvas2D/WebGL/JS with bidirectional `emit` events).
  2. Apply an editorial monochrome aesthetic to floating UI card chrome (`#0A0A0A` ink, off-white paper, hairline borders, inspired by Thinking Machines) while keeping shapes, sketches, and diagrams unrestricted in full color (`388fddb`).
  3. Raise non-blocking canvas verification settle from `0.12s → 0.25s` (`8a20faa`) so macOS finishes compositing overlays before the next frame is read (eliminating phantom double-draws).

### D5. Advancing Sawtooth Episodic Compaction ("Upper Sash" + "Lower Sash") (`6a7d328`, `d3e7b71`, `0abd403`)
- **Problem:** In live streaming, continuous visual frames exhaust the 32K static CUDA/MLX KV slab within minutes. Naive full-reset compaction erased conversational history and made the model forget what it had already done or tried.
- **Decision:** Maintain two KV checkpoints in `Session`: a fixed post-system-prompt `base` and a moving `episode` ("Upper Sash"). On compaction (`16K` passive / `26K` active / `12K` Upper Sash ceiling):
  - Rewind to `episode`, append a compact **text-only** structured summary of the completed Lower Sash (user turns, tool outputs, run-length collapsed actions, assistant replies — **zero screenshots**), advance `episode`, and seed a fresh `Region 0` screen.
  - Roll up back to `base` only when the text-only Upper Sash itself hits `12K` tokens, carrying forward goal, active app, recent dialogue, and `failed_approaches`.
- **Measured Outcome:** Sustained `5m 56s` live session across `1,101` received frames (`162` read) with `4` smooth episode compactions (`16K → 4.2K–5.3K`), `0` full resets, and continuous task memory across apps.

### D6. Always-Live Engine by Default via `[silent]` Sentinel & Duplicate-Speech Rewind (`32c874a`, `954d1fc`)
- **Problem:** Originally `Settings::with_live()` set `quiet_when_idle = true` (ignoring all frames whenever `calls == 0` set `self.active = false`). In live Photo Booth testing, this caused finger tracking to die on the very first unchanged frame until the user spoke again. Our first attempt added keyword-triggered Live Watch (`8a20faa`), which was brittle and special-cased. Once we removed `quiet_when_idle` completely (`32c874a`), live webcam frames exposed a second issue: greedy decoding (`temp=0`) entered an `8×` verbatim speech-copying attractor (*"The canvas is cleared..."*) whenever webcam frames ticked after a spoken turn.
- **Why Always-Live Works Now:** E8's `[silent]`-sentinel SFT achieved **`92.3%` (`12/13`)** silence accuracy on visual-only screen changes in `eval-v2` (`100%` on benign progress/logs and `100%` on proactive alerts).
- **Decision:**
  1. Delete all keyword heuristics and set **`quiet_when_idle = false`** by default in `Settings::with_live()` (`32c874a`; optional `--quiet-idle` kept only for legacy pre-E7 models). Warm Frame 0 silently on connect, then let **every meaningful screen change wake the model live**, paced cleanly when passive (`passive_frame_cooldown_s = 0.65`, `passive_min_squares = 10` to ignore blinking cursors/webcam grain without losing accumulated motion).
  2. Extend `silent_buf` on passive turns (`!self.asked`) to detect verbatim repeats of `last_passive_said` (`954d1fc`): buffer without emitting `Out::Say`, treat completed repeats identically to `[silent]` (`Out::Quiet` + `self.back(turn.opened)` KV rewind), and if a long `<think>` (>8 tokens) evicted `turn.opened` from `Session`'s 8-slot snapshot ring buffer, trigger an automatic silent Sawtooth compaction after `2` consecutive suppressed repeats to shatter the KV attractor.
- **Measured Outcome:** In `e8-always-live-v2`, Photo Booth finger counting updated autonomously across `7+` live changes with zero voice prompts, `77/155` passive turns stayed cleanly `[silent]`, and consecutive duplicate passive spoken replies dropped from **`8× → 0`**.

### D7. Sliding-Window Repeat Guard + Native `wait` Tool + Spoken Stuck-Handoff (`0abd403`, `8a20faa`)
- **Problem:** In earlier traces, the model either (a) drew dummy canvas shapes to wait for pages to load, (b) looped silently when stuck clicking a missed button, or (c) defeated the consecutive-only repeat guard via `click A → click A → click B → click A` (interleaved click/wait resetting the counter).
- **Decision:**
  1. Add a native internal `wait(duration_ms)` tool (`0abd403`) that pauses without touching OS or canvas.
  2. When a repeat loop hard-stops, open a single tool-free `stuck_handoff` turn so the assistant briefly tells the user what blocked it instead of going mute (`0abd403`).
  3. Add a 6-action sliding-window pointer repeat check (run *after* periodic 2–5 step cycle detection so multi-step oscillations keep their full cycle blocked), keep `repeat_cycle` intact across `wait`, and explicitly nudge calling `zoom` or a menu/shortcut when `--zoom` is enabled (`8a20faa`).
- **Measured Outcome:** In `e8-always-live-v2` (`t=227.0s`), the repeat guard caught a 2nd missed single-click on a Calendar event and the model immediately pivoted to `double-click` on the very next turn.

### D8. Apple Silicon MLX Backend (`574b1b0`, `936641a`)
- **Decision:** Implement an Apple Silicon MLX backend behind the exact same `Mind`/`Given` traits so the streaming loop, region crops, canvas, and Pocket TTS run identically on local Macs or remote H200 CUDA GPUs.

### D9. Phase 2.7 CUDA & Engine Throughput Optimizations (`P2.7A–G`, `engine/results/p2-7-cuda-opt/`)
- **Problem:** After Stage P2.6B (`f680f26`), H200 `T=1` decode sat at `5.0 ms` (`199 tok/s`, 28% HBM peak), `MTP K=3` cycle time at `11.6 ms`, `commit+catchup` at `0.62–0.85 ms`, and 1,024-token prefill at `585 ms` (`425 ms` = 73% scalar MoE prefill).
- **Decision (Group A Exact Math — IEEE FP32 accumulation, no `--use_fast_math`, zero atomics):**
  1. **P2.7A (Host/Graph):** `Settings::measure_quiet` (`false` in `with_live()`), graph-backed `t=1 && sync_mtp`, KV-only `catchup_exec` & `MtpHead::forward_cuda`, `Mind::unmark()` LIFO snapshot release, fused `draft_exec` StreamMix, 2-stage `verify_argmax_v`, in-place dilated Ngram conv, `choose()` `20*temp` pre-filter.
  2. **P2.7B–E (High-Occupancy Zero-Spill Decode & Verify Kernels):** Eliminated `STACK:192`/`STACK:128` local-memory register spills and SMEM-copy occupancy bottlenecks in `moe.cu`, `mtp.cu`, `stream_mix.cu`, and `gemv.cu` (`Fast64` 31 warps/SM `moe_decode_down_reduce`, zero-spill `verify_moe_{gate_up_silu,down_reduce}_v4_bf16`, fused `add_back_hc_norm`, `V>1` `stream_mix_verify_v`, vectorized `float4`/`uint4` Sparse Attention verify, native `[N,K]` `qwen4_gemv_bf16`, `float2` coalesced GDN).
  3. **P2.7F (Opt-in `--ngram-gpu`):** GPU-resident 41 GB Ngram table with post-load VRAM headroom guard (`table + 5 GiB`) and single-graph fused `draft_and_verify_exec` (`draft -> ngram_gather_gpu -> verify`).
  4. **P2.7G (BF16 WMMA Tensor-Core Prefill & ViT `u8` Patchify):** `nvcuda::wmma` `16×16×16` BF16 Tensor-Core MoE prefill (`moe.cu`) and Q-tiled dense causal Sparse Attention prefill (`sparse_attn.cu`), plus `qwen4_vit_patchify_u8` (8× smaller RGB H2D). Kept `Vision::block_attn` on Hopper cuBLAS + `softmax_scale_inplace` (`2,853 GB/s`) for `N <= 8192` after H200 measurement showed custom WMMA ViT attention was slower at `N=3680`, gating `vit_flash_attn_bf16` to `N > 8192` for O(N) memory safety.
- **Measured Outcome on H200 SXM (`engine/results/p2-7-cuda-opt/`, ~$2.87 total GPU spend, `0` `memcheck` errors, `0` `racecheck` hazards, `20/20` `cuda_p2`, `50/50` CUDA lib tests):**
  | Metric (Qwen4-35B-A3B BF16, H200 SXM) | Baseline (P2.6B) | Phase 2.7 Measured | Speedup |
  |---|---:|---:|---:|
  | Raw 1-token forward (`T=1`) | `4.79 ms` (`209 tok/s`) | **`3.61 ms` (`277 tok/s`)** | **1.33× (+32.5%)** |
  | `T=1` decode (`writing 64 tok`) | `5.0 ms` (`198.8 tok/s`) | **`3.9 ms` (`258.9 tok/s`)** | **1.30× (+30.2%)** |
  | `T=1` marked session (`K=0`) | `5.1 ms` (`198.0 tok/s`) | **`3.9 ms` (`255.9 tok/s`)** | **1.29× (+29.2%)** |
  | `MTP K=3` cycle (`verify` / total) | `9.84 ms` / `11.64 ms` | **`7.54 ms` / `8.9–9.1 ms`** (`8.5–8.9 ms` `--ngram-gpu`) | **1.28× faster cycle** (`449 tok/s` at `acc=3/3`) |
  | `commit + catchup` | `0.62–0.85 ms` | **`0.13–0.19 ms`** | **3.5–4.5×** |
  | Prefill `256` tokens | `161.5 ms` (`1,585 tok/s`) | **`78.4 ms` (`3,265 tok/s`)** | **2.06×** |
  | Prefill `1,024` tokens | `584.8 ms` (`1,751 tok/s`) | **`221.0 ms` (`4,634 tok/s`)** | **2.65×** |
  | MoE prefill `[1024 tok, 256 exp]` (40L) | `~425 ms` | **`81.2 ms`** | **5.23×** |
  | MoE decode kernels `[1, 8+1]` (40L) | `~2.59 ms` | **`1.61 ms`** (`40.2 us/L`, `1,409 GB/s`) | **1.61×** |

---

## 3. Evaluation & Post-Training Progression (Phases E2 → E8)

### Evaluation Methodology
- **`eval-v2` (Frozen, 169 steps across 8 axes, `a211147`):** Grounding, pointer/keyboard actions, multi-step macOS apps, visual QA, live streaming/silence/proactive alerts, safety/confirmations, error recovery, and video/games.
- **`eval-real-v1` (Frozen, 220 real steps across 5 axes, `ca96cd1`):** Built after discovering `eval-v2` saturated at `94%` while live desktop clicking still missed tiny hitboxes. Composed of real ScreenSpot-Pro macOS/pro/OOD screenshots (`r1`, `r2`, `r3`), real `Changed region 1` crops (`r4`), and real miss-recovery (`r5`). Enforces an airtight **0-PNG / 0-RGB-pixel / 0-prompt overlap firewall** against every training set.
- **Bit-exact Parity Gate:** Before every SFT run, `real export --values 3` + `tune.py check` verifies Rust engine vs PyTorch forward-pass picture embeddings (`<= 0.10` in BF16 on Retina PNGs, `0d5515c`) and next-token logits — including exported `zoom_crops/*.png` for both 1-zoom and 2-zoom trajectories.

### Complete Measured Progression Table

| Phase / Checkpoint | Recipe & Key Change | H200 Cost | `eval-real-v1` (220) | `r2` Pro Apps (40) | `r4` Crop Inside (30) | Post-Zoom Pass (in-box) | Zoom Stalls | `eval-v2` Active (151) | `eval-v2` Quiet (18) | `eval-v2` Total (169) | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Stock Qwen4** | Base BF16, `macos-voice`, no zoom | — | `40.5%` (`89`) | `27.5%` | `16.7%` (`5`) | — | — | `~85%` | — | — | Baseline |
| **Stock + Zoom** | Zero-shot Foveated Zoom (`cbf4e07`) | `$1.40` | `45.9%` (`101`) | `37.5%` | `20.0%` (`6`) | `32.4%` | — | — | — | — | Proved zoom |
| **E4 / E4.5 LoRA** | Included empty-EOS `keep quiet` SFT | — | — | — | — | — | — | Collapsed live | — | `93.5%` offline | **FAIL** (live mute) |
| **E5 Surgical** (`391e11b`) | `--no-quiet --preserve-think --think-kl 0.5` | — | `46.8%` (`103`) | `35.0%` | `16.7%` (`5`) | — | — | **`94.7%`** | `0.0%` (`0`) | `84.6%` (`143`) | Fixed collapse |
| **E6 Real-Data** (`a76a3ce`) | `1,532` real OS-Atlas/WaveUI + `694` real crops | `$5.08` | `44.5%` (`98`) | `27.5%` | `30.0%` (`9`) | — | — | `94.0%` (`142`) | `5.6%` (`1`) | `84.6%` (`143`) | 2× crop precision |
| **E6 + Zoom** (`cbf4e07`) | E6 weights + zero-shot Foveated Zoom | `$1.45` | `51.8%` (`114`) | `40.0%` | **`33.3%` (`10`)** | `50.0%` (`32/64`) | `13` | `94.0%` (`142`) | `5.6%` (`1`) | `84.6%` (`143`) | Big jump (`+7.3 pp`) |
| **E7 Zoom+`[silent]`** (`3840aa2`) | `450` random zoom-box SFT + `50` `[silent]` | `$4.51` | `48.2%` (`106`) | `40.0%` | `16.7%` (`5`) | `45.7%` (`32/70`) | `8` | `90.1%` (`136`) | `61.1%` (`11`) | `87.0%` (`147`) | **FAIL** grounding; proved `[silent]` |
| **E8 Clean-Zoom** (`d509fb4`) | Full E6 backbone + `--only-last-axes` zoom (160 1-zoom + 40 2-zoom) + `50` `[silent]` | `$4.60` | **`53.6%` (`118`)** | **`50.0%` (`20`)** | `26.7%` (`8`) | **`56.4%` (`31/55`)** | **`3`** | **`94.0%` (`142`)** | **`72.2%` (`13`)** | **`91.7%` (`155`)** | **Promoted (Pareto Best)** |

### Hard-Won Post-Training Lessons
1. **Never supervise empty-EOS `<|im_end|>` immediately after `</think>` (E4 → E5):**
   - E4 scored `93.5%` on offline teacher-forced evals yet went completely silent live because empty-EOS `keep quiet` supervision collapsed `<think>` and spiked active `p_end`.
   - **Fix:** `--no-quiet --preserve-think --think-kl 0.5` keeps `p_end = 0.0000` and preserves `<think>` reasoning; silence is instead taught cleanly via an explicit text token (**`[silent]`**), which the engine rewinds cleanly.
2. **Never backprop cross-entropy through randomly sampled bounding boxes (E7 → E8):**
   - In E7, `27%` (`450/1,676`) of gradient steps supervised randomly jittered Step-0 `zoom` boxes (`ce: 0.623 → 0.502`, irreducible noise) while starving E6's clean crop/full/recovery data by `2.1×–3.8×`. That noisy gradient corrupted `region=1` calibration (`r4 inside` dropped `33.3% → 16.7%`).
   - **Fix (E8):** Keep ~100% of E6's clean grounding backbone (`694` crop, `450` full, `214` recovery, `150` `train-v2`), put `e8_real_zoom` in `--only-last-axes` so SFT **only** trains deterministic final clicks inside `Zoomed region 1/2` (`ce = 0.165–0.193`) while leaving zero-shot `85%+` zoom-box recall untouched, and include `40` 2-zoom limit cases (cutting `zoom_cap_stall` from `13 → 3`). SFT CE dropped nearly in half (`0.308 → 0.177`).
3. **Why Online OS GRPO RL Was Deferred (`ffeb3d4`, `Phase 3 Verifiable GRPO design.md`):**
   - We built the prefix-cached `real rollout` sampler and GRPO trainer, then paused before running online macOS VM RL because our failure audit showed the dominant bottleneck was **sub-32px visual resolution + missing real-data grounding**, not multi-step RL credit assignment. Foveated Zoom + E8 SFT delivered `+13.1 pp` on ScreenSpot-Pro and `91.7%` on `eval-v2` for `<$15` total H200 spend, whereas full-parameter SFT + online OS RL requires an 8×H200 node (`$4k–$12k`).

---

## 4. Known Ceilings, Cost Tiers & Operational Runbook

### Understanding the Remaining Ceiling
- Of E8's `102` misses on frozen `eval-real-v1`, **`69` (`68%`)** are base-model semantic/pro-app UI knowledge errors (e.g., not recognizing a DaVinci Resolve icon), and only `22` (`10%`) are `<= 15 px` near-misses (most of which resolve live via Native Retina `2×` Zoom).
- **Post-Training Cost Tiers Beyond E8 (`$5.32/hr` 1× H200 baseline, `126 GB` VRAM used even with frozen ViT):**
  1. **Current (Rank-16 LoRA, Frozen ViT, `1.8k` moments):** `$4.60` → **`53.6%`** ScreenSpot-Pro, **`91.7%`** everyday macOS (`eval-v2`).
  2. **Tier 1 (Unfreeze ~600M ViT + Rank-32/64 LoRA, `30k–50k` real trajectories, 4× H200 `12–24h`):** `$250–$600` → est. `~60–68%` ScreenSpot-Pro.
  3. **Tier 2 (Full 35B MoE SFT + Online OS GRPO RL on 8× H200 + VM fleet):** `$4,000–$12,000` → est. `~68–78%` ScreenSpot-Pro + strong 15–30 step autonomy.
  4. **Highest-ROI Path:** Keep the engine model-agnostic (`RegionsLocal` + Native Retina Zoom + Sawtooth Compaction + Always-Live `[silent]`) and re-apply the `$5` E8 LoRA recipe whenever a stronger open-weight base VLM ships.

### Operational Runbook & Gotchas
- **Runpod Volume:** Persistent volume `qs2mtdp4bu` (`US-NC-1`) holds `/workspace/qwen4`, `/workspace/e8-clean-sft/adapter-e8-clean.safetensors`, `/workspace/engine`, `/workspace/cargo`, and `/workspace/rustup`. Always use Runpod GraphQL (`https://api.runpod.io/graphql?api_key=...`) and `rsync -az --no-owner --no-group` against `/workspace`.
- **Fresh Container Python Stack (for SFT only):** Uninstall mismatched `torchvision`/`torchaudio` and install `torch==2.16.0 transformers==5.27.1 accelerate safetensors pillow` with `--break-system-packages`.
- **Live Server Command (H200):**
  ```bash
  /workspace/engine/target/release/engine \
    --model /workspace/qwen4 \
    --adapter /workspace/e8-clean-sft/adapter-e8-clean.safetensors \
    --ears /workspace/engine/assets/stt \
    --device cuda --dtype bf16 \
    --ngram-gpu \
    --live --regions --macos-prompt --voice-mode --canvas --zoom \
    --think adaptive:96 --max-thought 512 \
    --trace-dir /workspace/e8-live-traces --port 7878
  ```
- **Live Client Command (Mac, over `ssh -fN -L 7878:127.0.0.1:7878`):**
  ```bash
  ./mac-client/target/release/mac-client \
    --source screen --sound mic --act --canvas \
    --voice pocket --max-width 1280 --port 7878
  ```
- **Minor Known Polish Item:** On rare quiet webcam frames, E8 emits `<think>[silent]<|im_end|>` without `</think>`. `Stream` closes it silently with zero audio/actions, leaving 3 tokens in KV (bounded by Sawtooth compaction); rewinding `[silent]` emitted inside `<think>` is an optional 2-line cleanup if desired later.
