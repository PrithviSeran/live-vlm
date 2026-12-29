# Engine

A streaming inference engine for Qwen4-35B-A3B in Rust (Candle reference backend, Phase 2 custom CUDA Graph & MTP kernels, and Apple Silicon MLX backend, verified against official PyTorch Qwen4). Overview and measured results are in [../README.md](../README.md) and [../DECISION_LOG.md](../DECISION_LOG.md).

## Layout

| Path | Responsibility |
|---|---|
| `src/config.rs`, `src/weights.rs` | Checkpoint `config.json`, mmap safetensors loading, and LoRA adapter injection |
| `src/model.rs`, `src/nn.rs` | Qwen4 hybrid text layers (30 Gated DeltaNet + 10 sparse attention + MoE + n-gram PLE) and session state |
| `src/ops.rs`, `src/cuda/` | `Ops` trait, Candle backend, and Phase 2 fused CUDA kernels / CUDA Graph decode / native MTP K=3 |
| `src/mlx/` | Apple Silicon MLX backend behind the same `Mind` + `Given` traits (`--features mlx`) |
| `src/vision.rs` | Patch extraction, 27-layer vision encoder, 3D mRoPE image positions, and foveated zoom cropping |
| `src/patches.rs` | 32×32 square diffing with motion detection (`Diff`), connected-component `RegionsLocal` clustering, and lossless reconstruction (`cut`, `apply`) |
| `src/tokenizer.rs`, `src/chat.rs`, `src/prompt.rs` | Tiktoken BPE tokenizer (isolated control tokens), chat formatting, and modular system instructions (`voice`, `canvas`, `macos`, `zoom`) |
| `src/session.rs` | Open incremental session: append text/images, sample, 8+1 rollback snapshot ring, and base/episode checkpoints |
| `src/stream.rs` | Real-time loop: unified input stream, openings, barge-in interruption, `[silent]` sentinel, Advancing Sawtooth compaction, repeat guard, and foveated zoom |
| `src/action.rs` | Qwen4 tool schemas and parser (`click`, `double_click`, `right_click`, `drag`, `scroll`, `type`, `key`, `set_keys`, `wait`, `zoom`, `canvas_draw`, `canvas`) |
| `src/hear.rs`, `src/stt/` | Native `candle-core 0.11.1` Kyutai Streaming STT (`kyutai/stt-1b-en_fr-candle`): encoder-only Mimi, 16-layer LM, fused CUDA kernels (`cuda/stt.cu`), and VAD speech-onset barge-in |
| `src/wire.rs` | Length-prefixed JSON + PNG binary protocol (lossless screen diffing, Native Retina zoom, voice/canvas negotiation) |
| `src/meter.rs`, `src/recorder.rs` | Real-time latency telemetry and deterministic session recording/replay |
| `src/standin.rs` | Scripted timing stand-in (`Scripted`) and real-model adapter (`Real`) |
| `src/behave.rs`, `src/bin/real.rs` | Real-model verification (`inputs`, `match`, `speed`, `behave`, `regions`, `compact-test`, `around`, `where`, `export`, `judge`) |
| `src/bin/engine.rs`, `src/bin/play.rs`, `src/bin/hear.rs` | Server binary, end-to-end scripted client, standalone STT CLI |
| `reference/` | Official PyTorch reference generators, LoRA fine-tuning (`tune.py`), eval/dataset builders, and verification scripts |
| `pod/` | GPU pod packaging, setup, and staged run scripts (`pack.sh`, `setup.sh`, `run.sh`, `learn.sh`) |
| `assets/` | Model weights, test fixtures, behaviour cases (`assets/cases/`), and STT weights (untracked) |
| `../mac-client/` | Native macOS client (ScreenCaptureKit, CoreAudio `VoiceProcessingIO` AEC, local Kyutai Pocket TTS MLX, Canvas overlay, CGEvent executor) |

## Audio Architecture

- **STT (Engine):** `src/hear.rs` + `src/stt/` run Kyutai Streaming STT (`kyutai/stt-1b-en_fr-candle`) natively on `candle-core 0.11.1` (encoder-only Mimi, stacked audio embeddings, static rotating KV cache, single `extra_heads[2]` D2H readback, and fused CUDA helpers in `cuda/stt.cu`) alongside Qwen4, streaming `Out::Word` / `Out::Pause` and firing instant VAD barge-in `Out::StopSound` signals to the client.
- **TTS (Local Mac Client):** All speech synthesis runs locally on the Mac in `../mac-client` via **Kyutai Pocket TTS MLX** (`pocket_mlx.py`) → CoreAudio `VoiceProcessingIO` hardware AEC. The engine only negotiates `--voice-mode` / `ToEngine::VoiceMode` for conversational prompt formatting and barge-in signaling.

## Tests

```bash
cargo test --release
```

Covers numerical parity on the tiny model (`tests/text.rs`, `tests/image.rs`), incremental split/rollback invariance (`tests/session.rs`), 300-run randomized stream invariants, Sawtooth compaction, foveated zoom, and exact official-encoder token parity (`tests/stream.rs`), and end-to-end behaviour plumbing (`tests/behave.rs`). Use `ENGINE_DEVICE` (`cpu|metal|cuda`) and `ENGINE_DTYPE` (`f32|f16|bf16`) to target other backends.

Real vision encoder check on 20 screens (~7 min on CPU):

```bash
cargo test --release --features accelerate --test image -- --ignored --nocapture
```

## Running Locally (Stand-in or Tiny Model)

Start the engine (defaults to scripted stand-in at Phase 2 target speeds; `--speed 0.5` halves them; `--model assets/tiny` loads a real checkpoint):

```bash
cargo run --release --bin engine
```

Connect the client from `../mac-client/` (`--source test|busy|scroll|screen`; `screen` requires Screen Recording permission; type lines to send text, prefix with `heard ` to simulate speech):

```bash
cargo run --release -- --source test --seconds 60 --say "Turn on Dark Mode."
```

Record and replay a session deterministically:

```bash
cargo run --release --bin engine -- --record /tmp/rec
cargo run --release --bin engine -- replay /tmp/rec
```

Benchmark the diff/motion function standalone (no engine required):

```bash
../mac-client/target/release/mac-client --measure counts.txt --source screen --seconds 120
```

## Live Server Invocation (H200 CUDA / Local MLX)

```bash
# H200 CUDA (BF16 + E8 LoRA adapter + always-live + RegionsLocal + macOS prompt + voice/canvas/zoom)
cargo build --release --features cuda
target/release/engine \
  --model /workspace/qwen4 \
  --adapter /workspace/adapter-e8-clean.safetensors \
  --ears assets/stt \
  --device cuda --dtype bf16 \
  --live --regions --macos-prompt --voice-mode --canvas --zoom

# Apple Silicon MLX (local Mac)
cargo build --release --features mlx,metal
target/release/engine --model /path/to/qwen4-mlx --ears assets/stt --device mlx --dtype bf16 --live --regions --voice-mode --canvas --zoom
```

Drive from the Mac over SSH tunnel:

```bash
ssh -N -L 7878:127.0.0.1:7878 root@HOST -p PORT
../mac-client/target/release/mac-client --source screen --sound mic --act --canvas --voice pocket --speaker fantine --max-width 1280
```

## End-to-End Case Suite (`play`)

`play` connects over TCP like `mac-client`, streams screens and WAV speech, acknowledges actions, and grades every moment (without rollback). On macOS, Kyutai STT needs `--features metal` to run faster than real time:

```bash
cargo build --release --features metal
target/release/engine --ears assets/stt --device metal --answers assets/cases
target/release/play --strict          # add --speech text if engine has no --ears; --only NAME for one case
```

## Real-Model Checks (`real` & GPU Pod)

All `real` subcommands run on `assets/tiny` locally to verify plumbing before renting GPU time:

```bash
# 1. Layer-by-layer parity against official PyTorch Qwen4
target/release/real inputs --model assets/tiny --screen assets/cases/wifi-off-1.png --out /tmp/inputs.safetensors
reference/.venv/bin/python reference/make_real.py assets/tiny /tmp/inputs.safetensors /tmp/gold.safetensors
target/release/real match --model assets/tiny --inputs /tmp/inputs.safetensors --gold /tmp/gold.safetensors

# 2. Per-component token latency breakdown
target/release/real speed --model assets/tiny

# 3. Three-way behaviour check (whole screen vs changed squares alone vs changed squares encoded in whole screen)
target/release/real behave --model /workspace/qwen4 --cases assets/cases --out results/behave --device cuda --dtype bf16

# 4. Vision encoder context-loss check (runs locally on Mac)
target/release/real around --model assets/qwen4 --vision assets/vision --frames FOLDER --device metal
```

On a rented GPU pod: pack locally with `bash pod/pack.sh`, then on the pod run `bash pod/setup.sh` once followed by `bash pod/run.sh <tiny|match|speed|behave|play|serve|where|learn|learn-v2>`.
