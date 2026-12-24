# Engine

A streaming inference engine for Qwen4-35B-A3B in Rust (Candle reference backend + Phase 2 custom CUDA Graph & MTP kernels, verified against official PyTorch Qwen4). Overview and measured H200 results are in [../README.md](../README.md).

## Layout

| Path | Responsibility |
|---|---|
| `src/config.rs`, `src/weights.rs` | Checkpoint `config.json` and mmap safetensors loading |
| `src/model.rs`, `src/nn.rs` | Qwen4 hybrid text layers (30 Gated DeltaNet + 10 sparse attention + MoE + n-gram PLE) and session state |
| `src/ops.rs` | `Ops` trait (`delta_rule`, `sparse_attention`, `experts`) and Phase 1 `CandleOps` backend |
| `src/vision.rs` | Patch extraction, 27-layer vision encoder, 3D mRoPE image positions |
| `src/patches.rs` | 32×32 square diffing with motion detection (`Diff`) and lossless reconstruction (`cut`, `apply`) |
| `src/tokenizer.rs`, `src/chat.rs`, `src/prompt.rs` | Tiktoken BPE tokenizer (isolated control tokens), chat formatting, system instructions |
| `src/session.rs` | Open incremental session: append text/images, sample, snapshot, rollback |
| `src/stream.rs` | Real-time loop: unified input stream, openings, user interruption, stale-target cancellation |
| `src/action.rs` | Qwen4 tool schemas and parser (`click`, `double_click`, `right_click`, `drag`, `scroll`, `type`, `key`) |
| `src/hear.rs` | Streaming speech-to-text via Kyutai `moshi` (`kyutai/stt-1b-en_fr-candle`) |
| `src/wire.rs` | Length-prefixed JSON + PNG binary protocol (lossless screen diffing with moves) |
| `src/meter.rs`, `src/recorder.rs` | Real-time latency telemetry and deterministic session recording/replay |
| `src/standin.rs` | Scripted timing stand-in (`Scripted`) and real-model adapter (`Real`) |
| `src/behave.rs`, `src/bin/real.rs` | Real-model verification (`inputs`, `match`, `speed`, `behave`, `around`, `where`, `export`, `judge`) |
| `src/bin/engine.rs`, `src/bin/play.rs`, `src/bin/hear.rs` | Server binary, end-to-end scripted client, standalone ASR CLI |
| `reference/` | Official PyTorch reference generators, fine-tuning (`tune.py`), lesson builders, and verification scripts |
| `pod/` | GPU pod packaging, setup, and staged run scripts (`pack.sh`, `setup.sh`, `run.sh`, `learn.sh`) |
| `assets/` | Model weights, test fixtures, 31 behaviour cases (`assets/cases/`), and training lessons (untracked) |
| `../mac-client/` | macOS ScreenCaptureKit client (captures logical pixels losslessly; logs actions without executing them) |

## Tests

```bash
cargo test --release
```

Covers numerical parity on the tiny model (`tests/text.rs`, `tests/image.rs`), incremental split/rollback invariance (`tests/session.rs`), 300-run randomized stream invariants and exact official-encoder token parity (`tests/stream.rs`), and end-to-end behaviour plumbing (`tests/behave.rs`). Use `ENGINE_DEVICE` (`cpu|metal|cuda`) and `ENGINE_DTYPE` (`f32|f16|bf16`) to target other backends.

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

## End-to-End Case Suite (`play`)

`play` connects over TCP like `mac-client`, streams screens and WAV speech, acknowledges actions, and grades every moment (without rollback). On macOS, Kyutai ASR needs `--features metal` to run faster than real time:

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

On a rented GPU pod: pack locally with `bash pod/pack.sh`, then on the pod run `bash pod/setup.sh` once followed by `bash pod/run.sh <tiny|match|speed|behave|play|serve|where|learn>`. To drive `serve` from this Mac over SSH:

```bash
ssh -N -L 7878:127.0.0.1:7878 root@HOST -p PORT
../mac-client/target/release/mac-client --source screen --sound mic --say "Turn on Dark Mode"
```

## Changed-Square Fine-Tuning (`tune.py`)

Trains rank-1 adapters on every MoE expert table and rank-16 adapters on Q/K/V of the 10 attention layers (base weights frozen) so Qwen4 given changed squares matches stock Qwen4 given whole frames. Trains on non-screen data (`assets/changes/`, 400 train / 170 held-out from COCO, MagicBrush, and open films) and evaluates zero-shot transfer to screens (`assets/cases/`, `assets/tune/unseen/`). Two arms run from the same seed and order: **words** (teacher distillation) and **words + states** (`--states`, LLM-JEPA-style per-layer per-stream cosine alignment weighted by gradient norm ratio over the first 20 lessons).

```bash
# Build datasets locally
python3 -I reference/make_changes.py assets/sources assets/changes --seed 1
python3 reference/pick_pages.py assets/tune/test assets/tune/unseen

# Export engine streams and verify locally on tiny model
target/release/real export --model assets/qwen4 --cases assets/changes/test --out /tmp/test.json
python3 -I reference/check_changes.py assets/changes/test /tmp/test.json
reference/.venv/bin/python reference/check_tune.py --model assets/tiny --samples /tmp/test.json --screens assets/changes/test

# Summarize completed run
python3 reference/learn_table.py results/learn --about assets/changes/test/about.json --order results/order
```

## Regenerating Answer Keys & Assets

From `engine/reference/` with Transformers 5.27.1 and PyTorch 2.16.0 in `.venv`:

```bash
for f in make_tiny make_tokens fetch_vision make_screens check_rounding make_live; do .venv/bin/python $f.py; done
.venv/bin/python make_cases.py ../assets/cases
python3 make_sounds.py ../assets/cases
```
