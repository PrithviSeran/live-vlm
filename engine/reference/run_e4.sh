#!/usr/bin/env bash
# Self-contained Phase E4 Unified LoRA Training + Merge + Frozen Eval Gate runner.
# Designed to run unattended inside nohup/tmux on the H200 pod.
#
# Usage (from repo root on H200 pod):
#   MODEL_DIR=/workspace/qwen4 TRAIN_DIR=/workspace/engine/assets/train-v2 \
#   EVAL_DIR=/workspace/engine/assets/eval-v2 OUT_DIR=/workspace/e4-results \
#     bash engine/reference/run_e4.sh
#
# Optional env vars:
#   MODEL_DIR       Base Qwen4 BF16 checkpoint (default: /workspace/qwen4)
#   MERGED_DIR      Output dir for merged BF16 checkpoint (default: /workspace/qwen4-e4)
#   TRAIN_DIR       Disjoint train-v2 dataset (default: engine/assets/train-v2)
#   EVAL_DIR        Frozen eval-v2 suite (default: engine/assets/eval-v2)
#   LEGACY_DIR      Legacy cases no-harm gate (default: engine/assets/cases if present)
#   STT_DIR         Kyutai STT checkpoint (default: /workspace/stt or engine/assets/stt)
#   E3_DIR          Optional Phase E3 results dir for automatic A/B comparison (default: /workspace/e3-results)
#   OUT_DIR         Output directory for adapters, traces, and reports (default: /workspace/e4-results)
#   RANK            LoRA rank (default: 16)
#   PASSES          Number of SFT epochs (default: 2)
#   ACCUM           Gradient accumulation steps (default: 8)
#   LR              Peak AdamW learning rate (default: 1e-4)
#   WARM            Warmup lessons (default: 40)
#   QUIET_WEIGHT    Optional loss multiplier on keep-quiet turns (default: 1.0)
#   PLAY_PORT       TCP port for Stage 5 unforced play (default: 7880)
#   SKIP_PLAY       Set to 1 to skip Stage 5 TCP play

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

MODEL_DIR="${MODEL_DIR:-/workspace/qwen4}"
MERGED_DIR="${MERGED_DIR:-/workspace/qwen4-e4}"
TRAIN_DIR="${TRAIN_DIR:-$ROOT/engine/assets/train-v2}"
EVAL_DIR="${EVAL_DIR:-$ROOT/engine/assets/eval-v2}"
MANIFEST="${MANIFEST:-$ROOT/engine/reference/eval-v2-manifest.json}"
E3_DIR="${E3_DIR:-/workspace/e3-results}"
OUT_DIR="${OUT_DIR:-/workspace/e4-results}"

if [[ -z "${LEGACY_DIR:-}" ]]; then
  if [[ -f "$ROOT/engine/assets/cases/cases.json" ]]; then
    LEGACY_DIR="$ROOT/engine/assets/cases"
  else
    LEGACY_DIR=""
  fi
fi
if [[ -z "${STT_DIR:-}" ]]; then
  if [[ -f "/workspace/stt/model.safetensors" ]]; then
    STT_DIR="/workspace/stt"
  elif [[ -f "$ROOT/engine/assets/stt/model.safetensors" ]]; then
    STT_DIR="$ROOT/engine/assets/stt"
  else
    STT_DIR=""
  fi
fi

DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-bf16}"
RANK="${RANK:-16}"
PASSES="${PASSES:-2}"
ACCUM="${ACCUM:-8}"
LR="${LR:-7e-5}"
WARM="${WARM:-40}"
QUIET_WEIGHT="${QUIET_WEIGHT:-1.0}"
MOST_TOKENS="${MOST_TOKENS:-2400}"
PLAY_PORT="${PLAY_PORT:-7880}"
SKIP_PLAY="${SKIP_PLAY:-0}"

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  if [[ -x "$ROOT/engine/reference/.venv/bin/python" ]]; then
    PYTHON="$ROOT/engine/reference/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

mkdir -p "$OUT_DIR" "$OUT_DIR/gate"
rm -f "$OUT_DIR/E4_DONE" "$OUT_DIR/E4_FAILED"

ENGINE_PID=""
cleanup() {
  local rc=$?
  if [[ -n "$ENGINE_PID" ]]; then
    kill "$ENGINE_PID" 2>/dev/null || true
    wait "$ENGINE_PID" 2>/dev/null || true
  fi
  if [[ $rc -ne 0 ]]; then
    date -u +"%Y-%m-%dT%H:%M:%SZ rc=$rc" > "$OUT_DIR/E4_FAILED"
  fi
}
trap cleanup EXIT

echo "================================================================"
echo "Phase E4 Unified LoRA Post-Training — $(date -u +"%Y-%m-%d %H:%M:%SZ")"
echo "  MODEL_DIR:    $MODEL_DIR"
echo "  MERGED_DIR:   $MERGED_DIR"
echo "  TRAIN_DIR:    $TRAIN_DIR"
echo "  EVAL_DIR:     $EVAL_DIR"
echo "  LEGACY_DIR:   ${LEGACY_DIR:-<none>}"
echo "  STT_DIR:      ${STT_DIR:-<none>}"
echo "  OUT_DIR:      $OUT_DIR"
echo "  HYPERPARAMS:  rank=$RANK passes=$PASSES accum=$ACCUM lr=$LR warm=$WARM quiet_w=$QUIET_WEIGHT"
echo "================================================================"

echo ""
echo "[0/5] Validating train-v2 & enforcing eval-v2 SHA-256 firewall..."
"$PYTHON" "$ROOT/engine/reference/check_eval.py" "$TRAIN_DIR"
"$PYTHON" "$ROOT/engine/reference/check_eval.py" --verify-firewall "$TRAIN_DIR" --manifest "$MANIFEST"
"$PYTHON" "$ROOT/engine/reference/check_eval.py" "$EVAL_DIR" --require-wav

echo ""
echo "[1/5] Building release binaries (real, engine, play)..."
CARGO_FEATURES=()
if [[ "$DEVICE" == "cuda" ]]; then
  CARGO_FEATURES=(--features cuda)
fi
cargo build --release --manifest-path "$ROOT/engine/Cargo.toml" "${CARGO_FEATURES[@]}" --bin real --bin engine --bin play

REAL_BIN="$ROOT/engine/target/release/real"
ENGINE_BIN="$ROOT/engine/target/release/engine"
PLAY_BIN="$ROOT/engine/target/release/play"

echo ""
echo "[2/5] Exporting exact RegionsLocal training trajectories..."
SAMPLES="$OUT_DIR/train-v2-regions.json"
VALUES="$OUT_DIR/train-v2-regions.values.safetensors"
if [[ -f "$SAMPLES" && -f "$VALUES" ]]; then
  echo "Reusing existing export: $SAMPLES"
else
  "$REAL_BIN" export \
    --model "$MODEL_DIR" \
    --device "$DEVICE" \
    --dtype "$DTYPE" \
    --cases "$TRAIN_DIR" \
    --out "$SAMPLES" \
    --mode regions \
    --max-width 1280 \
    --think adaptive:0 \
    --prompt-variant macos \
    --values 3
fi

echo ""
echo "[3/5] Single-load bit-exact parity gate + FP32 rank-$RANK LoRA SFT..."
ADAPTER="$OUT_DIR/adapter-e4.safetensors"
JOBS_JSON="$OUT_DIR/e4-jobs.json"
cat > "$JOBS_JSON" <<EOF
[
  {
    "what": "check",
    "samples": "$SAMPLES",
    "screens": "$TRAIN_DIR",
    "values": "$VALUES",
    "pictures": 0.08
  },
  {
    "what": "sft",
    "samples": "$SAMPLES",
    "screens": "$TRAIN_DIR",
    "passes": $PASSES,
    "accum": $ACCUM,
    "rate": $LR,
    "warm": $WARM,
    "quiet_weight": $QUIET_WEIGHT,
    "most_tokens": $MOST_TOKENS,
    "every": 50,
    "out": "$ADAPTER"
  }
]
EOF
"$PYTHON" "$ROOT/engine/reference/tune.py" many \
  --model "$MODEL_DIR" \
  --device "$DEVICE" \
  --dtype "$DTYPE" \
  --rank "$RANK" \
  --jobs "$JOBS_JSON"

echo ""
echo "[4/5] Running full frozen promotion gates (eval-v2 + eval-v2-heard active voice + legacy) with --adapter..."
# Build a zero-copy symlinked `eval-v2-heard` view converting active `task` prompts into `steps[0].heard`
# so any `Heard: -> Quiet` over-silencing regression is caught immediately on the same single model load!
HEARD_EVAL_DIR="$OUT_DIR/eval-v2-heard"
"$PYTHON" - "$EVAL_DIR" "$HEARD_EVAL_DIR" <<'PY'
import json, os, sys
from pathlib import Path
src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
dst.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.name == "cases.json":
        continue
    link = dst / f.name
    if link.exists() or link.is_symlink():
        link.unlink()
    os.symlink(f, link)
cases = json.loads((src / "cases.json").read_text())
conv = 0
for c in cases:
    if c.get("task") and c.get("steps") and not c["steps"][0].get("heard") and c["steps"][0].get("expect") != "quiet":
        c["steps"][0]["heard"] = c["task"]
        c["task"] = ""
        conv += 1
(dst / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
print(f"Prepared eval-v2-heard ({len(cases)} cases, {conv} active tasks converted to steps[0].heard) -> {dst}")
PY

# Fold adapter in-memory at load time via `Weights::with_adapter` (0 ms runtime overhead, 0 GB extra disk!).
REAL_ARGS=(
  regions
  --model "$MODEL_DIR"
  --adapter "$ADAPTER"
  --device "$DEVICE"
  --dtype "$DTYPE"
  --cases "$EVAL_DIR"
  --pages "$HEARD_EVAL_DIR"
  --pages-limit 999
  --arms local:1280:adaptive:0
  --prompt-variants macos
  --max-thought 512
  --out "$OUT_DIR/gate"
)
if [[ -n "$LEGACY_DIR" ]]; then
  REAL_ARGS+=(--extra-cases "$LEGACY_DIR")
fi
"$REAL_BIN" "${REAL_ARGS[@]}"

if [[ "$SKIP_PLAY" != "1" ]]; then
  echo ""
  echo "[5/5] Running unforced autonomous TCP play + Kyutai STT with folded LoRA (--adapter)..."
  ENGINE_ARGS=(
    --model "$MODEL_DIR"
    --adapter "$ADAPTER"
    --device "$DEVICE"
    --dtype "$DTYPE"
    --regions
    --think adaptive:0
    --macos-prompt
    --port "$PLAY_PORT"
  )
  SPEECH_MODE="text"
  if [[ -n "$STT_DIR" ]]; then
    ENGINE_ARGS+=(--ears "$STT_DIR")
    SPEECH_MODE="sound"
  fi
  "$ENGINE_BIN" "${ENGINE_ARGS[@]}" > "$OUT_DIR/gate/play-engine.log" 2>&1 &
  ENGINE_PID=$!

  READY=0
  for i in $(seq 1 240); do
    if ! kill -0 "$ENGINE_PID" 2>/dev/null; then
      echo "ERROR: merged engine exited early:" >&2
      tail -n 40 "$OUT_DIR/gate/play-engine.log" >&2 || true
      exit 1
    fi
    if grep -q "waiting on port $PLAY_PORT" "$OUT_DIR/gate/play-engine.log" 2>/dev/null; then
      READY=1
      echo "Merged engine ready after ${i}s."
      break
    fi
    sleep 1
  done
  if [[ "$READY" != "1" ]]; then
    echo "ERROR: timed out waiting for merged engine on port $PLAY_PORT" >&2
    exit 1
  fi

  "$PLAY_BIN" \
    --cases "$EVAL_DIR" \
    --max-width 1280 \
    --speech "$SPEECH_MODE" \
    --port "$PLAY_PORT" \
    --limit 45 \
    --out "$OUT_DIR/gate/play-e4.json" \
    --trace-dir "$OUT_DIR/gate/traces-play-e4" \
    | tee "$OUT_DIR/gate/play-e4.txt"

  kill "$ENGINE_PID" 2>/dev/null || true
  wait "$ENGINE_PID" 2>/dev/null || true
  ENGINE_PID=""
fi

echo ""
echo "=== Generating Phase E4 Diagnostic Scorecards & E3->E4 Diffs ==="
E4_TRACES=$(ls -d "$OUT_DIR"/gate/traces-cases-*.macos 2>/dev/null | head -n 1 || true)
E4_HEARD=$(ls -d "$OUT_DIR"/gate/traces-pages-*.macos 2>/dev/null | head -n 1 || true)
E4_LEGACY=$(ls -d "$OUT_DIR"/gate/traces-legacy-*.macos 2>/dev/null | head -n 1 || true)

if [[ -n "$E4_TRACES" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$E4_TRACES" \
    --render-failures "$OUT_DIR/gate/failures-e4" --assets "$EVAL_DIR" \
    | tee "$OUT_DIR/report-e4-eval-v2.txt"
fi
if [[ -n "$E4_HEARD" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$E4_HEARD" \
    | tee "$OUT_DIR/report-e4-eval-v2-heard.txt"
fi
if [[ -d "$OUT_DIR/gate/traces-play-e4" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$OUT_DIR/gate/traces-play-e4" \
    | tee "$OUT_DIR/report-e4-play.txt"
fi
if [[ -n "$E4_LEGACY" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$E4_LEGACY" \
    | tee "$OUT_DIR/report-e4-legacy.txt"
fi

E3_RUN1=$(ls -d "$E3_DIR"/traces-cases-*.macos 2>/dev/null | head -n 1 || true)
E3_LEGACY=$(ls -d "$E3_DIR"/traces-legacy-*.stock 2>/dev/null | head -n 1 || true)
if [[ -n "$E3_RUN1" && -n "$E4_TRACES" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" --compare "$E3_RUN1" "$E4_TRACES" \
    | tee "$OUT_DIR/report-compare-e3-vs-e4.txt"
fi
if [[ -n "$E3_LEGACY" && -n "$E4_LEGACY" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" --compare "$E3_LEGACY" "$E4_LEGACY" \
    | tee "$OUT_DIR/report-compare-legacy-stock-vs-e4.txt"
fi

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$OUT_DIR/E4_DONE"
echo ""
echo "=== PHASE E4 COMPLETE ($(cat "$OUT_DIR/E4_DONE")) ==="
