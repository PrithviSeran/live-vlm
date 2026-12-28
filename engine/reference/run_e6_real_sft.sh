#!/usr/bin/env bash
# Phase E6: Real-Data `<think>`-Preserving KL-Anchored SFT (`train-e6-real`)
#
# Uses the proven E5 Surgical recipe (`--no-quiet --preserve-think --think-kl 0.5`) on ~2,000 cases
# (`90%` 100%-real OS-Atlas macOS + WaveUI screenshots with 900 real `Changed region 1` crops,
#  `10%` curated train-v2 anchors), skipping `refuse_action` miss-setup steps and `e6_real_crop` step 0.
#
# Pre-registered gates on frozen `eval-real-v1` (220 real ScreenSpot-Pro steps, `macos-voice`, `adaptive:96`):
#   Floor: E5 Surgical = 103/220 (46.8%), inside real crops = 5/30 (16.7%)
#   Pass:  >= 58.0% (>= 128/220) overall AND inside >= 43.3% (>= 13/30)
#          AND p_end active <= 0.02 AND Think Med >= 15 AND eval-v2 active >= 88%
#   Fail:  < 50.0% overall OR inside < 25.0% OR p_end active > 0.05 OR Think Med == 0

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

MODEL_DIR="${MODEL_DIR:-/workspace/qwen4}"
TRAIN_DIR="${TRAIN_DIR:-$ROOT/engine/assets/train-e6-real}"
EVAL_REAL_DIR="${EVAL_REAL_DIR:-$ROOT/engine/assets/eval-real-v1}"
EVAL_V2_DIR="${EVAL_V2_DIR:-$ROOT/engine/assets/eval-v2}"
OUT_DIR="${OUT_DIR:-/workspace/e6-real-sft}"

DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-bf16}"
RANK="${RANK:-16}"
PASSES="${PASSES:-1}"
ACCUM="${ACCUM:-4}"
LR="${LR:-6e-5}"
WARM="${WARM:-40}"
THINK_KL="${THINK_KL:-0.5}"
MOST_TOKENS="${MOST_TOKENS:-2400}"
PROMPT_VARIANT="${PROMPT_VARIANT:-macos-voice}"
THINK_MODE="${THINK_MODE:-adaptive:96}"
MAX_RUNTIME_SEC="${MAX_RUNTIME_SEC:-5400}"

PYTHON="${PYTHON:-python3}"

mkdir -p "$OUT_DIR" "$OUT_DIR/gate"
rm -f "$OUT_DIR/E6_DONE" "$OUT_DIR/E6_FAILED"

WATCHDOG_PID=""
if [[ "${MAX_RUNTIME_SEC:-0}" -gt 0 ]]; then
  (
    exec </dev/null >>"$OUT_DIR/watchdog.log" 2>&1
    sleep "$MAX_RUNTIME_SEC" &
    SLEEP_PID=$!
    trap 'kill "$SLEEP_PID" 2>/dev/null || true; exit 0' TERM INT
    wait "$SLEEP_PID"
    echo "WATCHDOG: exceeded MAX_RUNTIME_SEC=${MAX_RUNTIME_SEC}s; stopping pod to protect budget."
    date -u +"%Y-%m-%dT%H:%M:%SZ watchdog_timeout=${MAX_RUNTIME_SEC}s" > "$OUT_DIR/E6_FAILED"
    if [[ -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
      runpodctl stop pod "$RUNPOD_POD_ID" || true
    fi
    kill -TERM $$ 2>/dev/null || true
  ) &
  WATCHDOG_PID=$!
fi

cleanup() {
  local rc=$?
  if [[ -n "$WATCHDOG_PID" ]]; then
    kill "$WATCHDOG_PID" 2>/dev/null || true
  fi
  if [[ $rc -ne 0 ]]; then
    date -u +"%Y-%m-%dT%H:%M:%SZ rc=$rc" > "$OUT_DIR/E6_FAILED"
  fi
}
trap cleanup EXIT

echo "================================================================"
echo "Phase E6 Real-Data <think>-Preserving SFT"
echo "  MODEL_DIR:      $MODEL_DIR"
echo "  TRAIN_DIR:      $TRAIN_DIR"
echo "  EVAL_REAL_DIR:  $EVAL_REAL_DIR"
echo "  OUT_DIR:        $OUT_DIR"
echo "  PROMPT_VARIANT: $PROMPT_VARIANT  THINK: $THINK_MODE"
echo "  HYPERPARAMS:    rank=$RANK passes=$PASSES accum=$ACCUM lr=$LR warm=$WARM think_kl=$THINK_KL"
echo "================================================================"

echo ""
echo "[1/4] Building release binaries (real, engine)..."
CARGO_FEATURES=()
if [[ "$DEVICE" == "cuda" ]]; then
  CARGO_FEATURES=(--features cuda)
fi
cargo build --release --manifest-path "$ROOT/engine/Cargo.toml" "${CARGO_FEATURES[@]}" --bin real --bin engine
REAL_BIN="$ROOT/engine/target/release/real"

echo ""
echo "[2/4] Exporting exact RegionsLocal trajectories ($PROMPT_VARIANT, $THINK_MODE)..."
SAMPLES="$OUT_DIR/train-e6-real-regions.json"
VALUES="$OUT_DIR/train-e6-real-regions.values.safetensors"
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
    --think "$THINK_MODE" \
    --prompt-variant "$PROMPT_VARIANT" \
    --values 3
fi

echo ""
echo "[3/4] Parity check + E6 Real-Data SFT (single model load via tune.py many)..."
ADAPTER="$OUT_DIR/adapter-e6-real.safetensors"
JOBS_JSON="$OUT_DIR/e6-jobs.json"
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
    "no_quiet": true,
    "preserve_think": true,
    "think_kl": $THINK_KL,
    "only_last_axes": "e6_real_crop",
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
echo "[4/4] Running pre-registered gates on eval-real-v1 + eval-v2 ($PROMPT_VARIANT, $THINK_MODE)..."
REAL_GATE_ARGS=(
  regions
  --model "$MODEL_DIR"
  --adapter "$ADAPTER"
  --device "$DEVICE"
  --dtype "$DTYPE"
  --cases "$EVAL_REAL_DIR"
  --arms "local:1280:$THINK_MODE"
  --prompt-variants "$PROMPT_VARIANT"
  --max-thought 512
  --out "$OUT_DIR/gate"
)
if [[ -f "$EVAL_V2_DIR/cases.json" ]]; then
  REAL_GATE_ARGS+=(--extra-cases "$EVAL_V2_DIR")
fi
"$REAL_BIN" "${REAL_GATE_ARGS[@]}"

echo ""
echo "=== Generating Phase E6 Real-Data SFT Scorecards ==="
PV_SUFFIX=""
if [[ "$PROMPT_VARIANT" != "stock" ]]; then
  PV_SUFFIX=".$PROMPT_VARIANT"
fi
REAL_TRACES=$(ls -d "$OUT_DIR"/gate/traces-cases-*"$PV_SUFFIX" 2>/dev/null | head -n 1 || true)
V2_TRACES=$(ls -d "$OUT_DIR"/gate/traces-legacy-*"$PV_SUFFIX" 2>/dev/null | head -n 1 || true)

if [[ -n "$REAL_TRACES" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$REAL_TRACES" \
    --render-failures "$OUT_DIR/gate/failures-real" --assets "$EVAL_REAL_DIR" \
    | tee "$OUT_DIR/report-e6-eval-real-v1.txt"
fi
if [[ -n "$V2_TRACES" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$V2_TRACES" \
    | tee "$OUT_DIR/report-e6-eval-v2.txt"
fi

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$OUT_DIR/E6_DONE"
echo ""
echo "=== PHASE E6 REAL-DATA SFT COMPLETE ($(cat "$OUT_DIR/E6_DONE")) ==="
