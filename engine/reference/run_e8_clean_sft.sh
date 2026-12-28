#!/usr/bin/env bash
# Phase E8: Clean-Zoom (`--only-last-axes`) + Full E6 Backbone + [silent] SFT (`train-e8-clean`)
#
# Pre-registered gates on frozen `eval-real-v1` + `eval-v2` (`local:1280:adaptive:96`, `macos-voice-zoom`):
#   Floor: E6 + Zoom = 114/220 (51.8%), r4 inside = 10/30 (33.3%), zoom_cap_stall = 13,
#          eval-v2 active = 94.0%, quiet = 1/18
#   Pass:  eval-real-v1 >= 55.0% (>= 121/220) AND r4 inside >= 30.0% (>= 9/30) AND zoom_cap_stall <= 5
#          AND p_end active <= 0.02 AND Think Med >= 15 AND malformed == 0 AND stale_region <= 1
#          AND eval-v2 active >= 90.0% AND eval-v2 quiet >= 50.0% (>= 9/18)
#   Fail:  eval-real-v1 < 52.0% (< 115/220) OR p_end active > 0.05 OR Think Med == 0 OR eval-v2 active < 88.0%

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

MODEL_DIR="${MODEL_DIR:-/workspace/qwen4}"
TRAIN_DIR="${TRAIN_DIR:-$ROOT/engine/assets/train-e8-clean}"
EVAL_REAL_DIR="${EVAL_REAL_DIR:-$ROOT/engine/assets/eval-real-v1}"
EVAL_V2_DIR="${EVAL_V2_DIR:-$ROOT/engine/assets/eval-v2}"
OUT_DIR="${OUT_DIR:-/workspace/e8-clean-sft}"

DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-bf16}"
RANK="${RANK:-16}"
PASSES="${PASSES:-1}"
ACCUM="${ACCUM:-4}"
LR="${LR:-6e-5}"
WARM="${WARM:-50}"
THINK_KL="${THINK_KL:-0.5}"
MOST_TOKENS="${MOST_TOKENS:-2800}"
PROMPT_VARIANT="${PROMPT_VARIANT:-macos-voice-zoom}"
THINK_MODE="${THINK_MODE:-adaptive:96}"
MAX_RUNTIME_SEC="${MAX_RUNTIME_SEC:-4200}"

PYTHON="${PYTHON:-python3}"

mkdir -p "$OUT_DIR" "$OUT_DIR/gate"
rm -f "$OUT_DIR/E8_DONE" "$OUT_DIR/E8_FAILED"

WATCHDOG_PID=""
if [[ "${MAX_RUNTIME_SEC:-0}" -gt 0 ]]; then
  (
    exec </dev/null >>"$OUT_DIR/watchdog.log" 2>&1
    sleep "$MAX_RUNTIME_SEC" &
    SLEEP_PID=$!
    trap 'kill "$SLEEP_PID" 2>/dev/null || true; exit 0' TERM INT
    wait "$SLEEP_PID"
    echo "WATCHDOG: exceeded MAX_RUNTIME_SEC=${MAX_RUNTIME_SEC}s; stopping pod to protect budget."
    date -u +"%Y-%m-%dT%H:%M:%SZ watchdog_timeout=${MAX_RUNTIME_SEC}s" > "$OUT_DIR/E8_FAILED"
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
    date -u +"%Y-%m-%dT%H:%M:%SZ rc=$rc" > "$OUT_DIR/E8_FAILED"
  fi
}
trap cleanup EXIT

echo "================================================================"
echo "Phase E8 Clean-Zoom + Full E6 Backbone + [silent] SFT"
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
echo "[2/4] Exporting exact RegionsLocal + Zoomed-Crop trajectories ($PROMPT_VARIANT, $THINK_MODE)..."
SAMPLES="$OUT_DIR/train-e8-clean-regions.json"
VALUES="$OUT_DIR/train-e8-clean-regions.values.safetensors"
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
echo "[3/4] Parity check (1-zoom + 2-zoom) + E8 Clean-Zoom SFT (single model load)..."
ADAPTER="$OUT_DIR/adapter-e8-clean.safetensors"
JOBS_JSON="$OUT_DIR/e8-jobs.json"
cat > "$JOBS_JSON" <<EOF
[
  {
    "what": "check",
    "samples": "$SAMPLES",
    "screens": "$TRAIN_DIR",
    "values": "$VALUES",
    "pictures": 0.10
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
    "only_last_axes": "e8_real_zoom,e8_real_crop",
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
echo "=== Generating Phase E8 Clean-Zoom SFT Scorecards ==="
PV_SUFFIX=""
if [[ "$PROMPT_VARIANT" != "stock" ]]; then
  PV_SUFFIX=".$PROMPT_VARIANT"
fi
REAL_TRACES=$(ls -d "$OUT_DIR"/gate/traces-cases-*"$PV_SUFFIX" 2>/dev/null | head -n 1 || true)
V2_TRACES=$(ls -d "$OUT_DIR"/gate/traces-legacy-*"$PV_SUFFIX" 2>/dev/null | head -n 1 || true)

if [[ -n "$REAL_TRACES" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$REAL_TRACES" \
    --render-failures "$OUT_DIR/gate/failures-real" --assets "$EVAL_REAL_DIR" \
    | tee "$OUT_DIR/report-e8-eval-real-v1.txt"
fi
if [[ -n "$V2_TRACES" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$V2_TRACES" \
    | tee "$OUT_DIR/report-e8-eval-v2.txt"
fi

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$OUT_DIR/E8_DONE"
echo ""
echo "=== PHASE E8 CLEAN-ZOOM SFT COMPLETE ($(cat "$OUT_DIR/E8_DONE")) ==="
