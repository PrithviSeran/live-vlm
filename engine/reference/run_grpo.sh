#!/usr/bin/env bash
# Phase 3: Iterative On-Policy Verifiable GRPO (`GUI-G2` + `UI-R1` + `InfiGUI-R1`)
#
# Trains LoRA strips directly on real high-res desktop/macOS screenshots (`train-real-grpo-v1`)
# using exact engine `real rollout` (KV-prefix cached CUDA sampling + `old_logprobs`) and
# `tune.py grpo` (clipped GRPO surrogate + Schulman k3 KL anchor to frozen stock Qwen4).
#
# Pre-registered gates on frozen `eval-real-v1` (220 real ScreenSpot-Pro steps, `macos-voice`):
#   Floor: E5 Surgical = 103/220 (46.8%), inside real crops = 5/30 (16.7%)
#   Pass:  >= 58.0% (>= 128/220) overall AND inside >= 43.3% (>= 13/30)
#          AND p_end active <= 0.02 AND Think Med >= 15 AND eval-v2 active >= 85%
#   Fail:  < 50.0% overall OR inside < 25.0% OR p_end active > 0.05 OR Think Med == 0

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

MODEL_DIR="${MODEL_DIR:-/workspace/qwen4}"
TRAIN_DIR="${TRAIN_DIR:-$ROOT/engine/assets/train-real-grpo-v1}"
EVAL_REAL_DIR="${EVAL_REAL_DIR:-$ROOT/engine/assets/eval-real-v1}"
EVAL_V2_DIR="${EVAL_V2_DIR:-$ROOT/engine/assets/eval-v2}"
INIT_ADAPTER="${INIT_ADAPTER:-/workspace/e5-surgical/adapter-e5-surgical.safetensors}"
OUT_DIR="${OUT_DIR:-/workspace/grpo-v1}"

DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-bf16}"
RANK="${RANK:-16}"
PROMPT_VARIANT="${PROMPT_VARIANT:-macos-voice}"
THINK_MODE="${THINK_MODE:-adaptive:96}"

# Iterative on-policy GRPO schedule (2 x 325 = all 650 real cases; ~45-60 min on H200 -> ~$4.00-$5.00).
ROUNDS="${ROUNDS:-2}"
CASES_PER_ROUND="${CASES_PER_ROUND:-325}"
GROUP_SIZE="${GROUP_SIZE:-4}"
TEMP="${TEMP:-0.7}"
TOP_P="${TOP_P:-0.95}"
MAX_THOUGHT="${MAX_THOUGHT:-112}"
MAX_TOKENS="${MAX_TOKENS:-192}"
LR="${LR:-3e-5}"
ACCUM="${ACCUM:-4}"
WARM="${WARM:-16}"
KL_BETA="${KL_BETA:-0.04}"
CLIP_EPS="${CLIP_EPS:-0.2}"
MOST_TOKENS="${MOST_TOKENS:-2400}"
MAX_RUNTIME_SEC="${MAX_RUNTIME_SEC:-5400}"

PYTHON="${PYTHON:-python3}"

mkdir -p "$OUT_DIR" "$OUT_DIR/gate"
rm -f "$OUT_DIR/GRPO_DONE" "$OUT_DIR/GRPO_FAILED"

WATCHDOG_PID=""
if [[ "${MAX_RUNTIME_SEC:-0}" -gt 0 ]]; then
  (
    sleep "$MAX_RUNTIME_SEC"
    echo "WATCHDOG: exceeded MAX_RUNTIME_SEC=${MAX_RUNTIME_SEC}s; stopping pod to protect budget." >&2
    date -u +"%Y-%m-%dT%H:%M:%SZ watchdog_timeout=${MAX_RUNTIME_SEC}s" > "$OUT_DIR/GRPO_FAILED"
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
    date -u +"%Y-%m-%dT%H:%M:%SZ rc=$rc" > "$OUT_DIR/GRPO_FAILED"
  fi
}
trap cleanup EXIT

echo "================================================================"
echo "Phase 3: Verifiable GRPO (GUI-G2 + InfiGUI-R1)"
echo "  MODEL_DIR:       $MODEL_DIR"
echo "  TRAIN_DIR:       $TRAIN_DIR"
echo "  EVAL_REAL_DIR:   $EVAL_REAL_DIR"
echo "  INIT_ADAPTER:    $INIT_ADAPTER"
echo "  OUT_DIR:         $OUT_DIR"
echo "  PROMPT_VARIANT:  $PROMPT_VARIANT  THINK: $THINK_MODE"
echo "  SCHEDULE:        rounds=$ROUNDS x cases=$CASES_PER_ROUND x group=$GROUP_SIZE"
echo "  OPTIM:           lr=$LR accum=$ACCUM warm=$WARM kl_beta=$KL_BETA clip=$CLIP_EPS"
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
echo "[2/4] Exporting exact RegionsLocal GRPO trajectories ($PROMPT_VARIANT, $THINK_MODE)..."
SAMPLES="$OUT_DIR/train-real-grpo-v1.json"
VALUES="$OUT_DIR/train-real-grpo-v1.values.safetensors"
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
echo "[2.5/4] Verifying Rust <-> PyTorch parity on exported GRPO samples..."
"$PYTHON" "$ROOT/engine/reference/tune.py" check \
  --model "$MODEL_DIR" \
  --device "$DEVICE" \
  --dtype "$DTYPE" \
  --rank "$RANK" \
  --samples "$SAMPLES" \
  --screens "$TRAIN_DIR" \
  --values "$VALUES" \
  --pictures 0.08

echo ""
echo "[3/4] Running $ROUNDS on-policy GRPO rounds (rollout -> verifiable update)..."
CUR_ADAPTER=""
if [[ -n "$INIT_ADAPTER" ]]; then
  if [[ ! -f "$INIT_ADAPTER" ]]; then
    echo "ERROR: INIT_ADAPTER=$INIT_ADAPTER does not exist (pass INIT_ADAPTER='' explicitly to start from stock Qwen4)." >&2
    exit 1
  fi
  CUR_ADAPTER="$INIT_ADAPTER"
  echo "Warm-starting round 1 from adapter: $CUR_ADAPTER"
else
  echo "Starting round 1 from stock Qwen4 (INIT_ADAPTER='')"
fi

for ROUND in $(seq 1 "$ROUNDS"); do
  OFFSET=$(( (ROUND - 1) * CASES_PER_ROUND ))
  ROLLOUT_FILE="$OUT_DIR/rollouts-r${ROUND}.json"
  ROUND_ADAPTER="$OUT_DIR/adapter-grpo-r${ROUND}.safetensors"

  if [[ -f "$ROUND_ADAPTER" ]]; then
    echo "--- Round $ROUND/$ROUNDS: reusing completed adapter $ROUND_ADAPTER ---"
    CUR_ADAPTER="$ROUND_ADAPTER"
    continue
  fi

  echo ""
  echo "--- Round $ROUND/$ROUNDS: sampling rollouts (offset=$OFFSET, limit=$CASES_PER_ROUND, group=$GROUP_SIZE) ---"
  ROLL_ARGS=(
    rollout
    --model "$MODEL_DIR"
    --device "$DEVICE"
    --dtype "$DTYPE"
    --samples "$SAMPLES"
    --screens "$TRAIN_DIR"
    --out "$ROLLOUT_FILE"
    --group "$GROUP_SIZE"
    --temperature "$TEMP"
    --top-p "$TOP_P"
    --max-thought "$MAX_THOUGHT"
    --max-tokens "$MAX_TOKENS"
    --seed "$((100 * ROUND + 7))"
    --offset "$OFFSET"
    --limit "$CASES_PER_ROUND"
    --only-last 1
  )
  if [[ -n "$CUR_ADAPTER" ]]; then
    ROLL_ARGS+=(--adapter "$CUR_ADAPTER")
  fi
  # Disable MTP speculative head during sampling so CudaDecodePlan runs at full native CUDA Graph speed.
  ENGINE_MTP_K=0 "$REAL_BIN" "${ROLL_ARGS[@]}"

  echo ""
  echo "--- Round $ROUND/$ROUNDS: optimizing GRPO strips -> $ROUND_ADAPTER ---"
  GRPO_ARGS=(
    grpo
    --model "$MODEL_DIR"
    --device "$DEVICE"
    --dtype "$DTYPE"
    --rank "$RANK"
    --samples "$SAMPLES"
    --screens "$TRAIN_DIR"
    --rollouts "$ROLLOUT_FILE"
    --rate "$LR"
    --accum "$ACCUM"
    --warm "$WARM"
    --kl-beta "$KL_BETA"
    --clip-eps "$CLIP_EPS"
    --most-tokens "$MOST_TOKENS"
    --seed "$((200 * ROUND + 13))"
    --every 25
    --out "$ROUND_ADAPTER"
  )
  if [[ -n "$CUR_ADAPTER" ]]; then
    GRPO_ARGS+=(--init-adapter "$CUR_ADAPTER")
  fi
  "$PYTHON" "$ROOT/engine/reference/tune.py" "${GRPO_ARGS[@]}"
  CUR_ADAPTER="$ROUND_ADAPTER"
done

FINAL_ADAPTER="$OUT_DIR/adapter-grpo-final.safetensors"
cp -f "$CUR_ADAPTER" "$FINAL_ADAPTER"

echo ""
echo "[4/4] Running pre-registered gates on eval-real-v1 + eval-v2 ($PROMPT_VARIANT, $THINK_MODE)..."
REAL_GATE_ARGS=(
  regions
  --model "$MODEL_DIR"
  --adapter "$FINAL_ADAPTER"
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
echo "=== Generating Phase 3 GRPO Scorecards ==="
PV_SUFFIX=""
if [[ "$PROMPT_VARIANT" != "stock" ]]; then
  PV_SUFFIX=".$PROMPT_VARIANT"
fi
REAL_TRACES=$(ls -d "$OUT_DIR"/gate/traces-cases-*"$PV_SUFFIX" 2>/dev/null | head -n 1 || true)
V2_TRACES=$(ls -d "$OUT_DIR"/gate/traces-legacy-*"$PV_SUFFIX" 2>/dev/null | head -n 1 || true)

if [[ -n "$REAL_TRACES" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$REAL_TRACES" \
    --render-failures "$OUT_DIR/gate/failures-real" --assets "$EVAL_REAL_DIR" \
    | tee "$OUT_DIR/report-grpo-eval-real-v1.txt"
fi
if [[ -n "$V2_TRACES" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$V2_TRACES" \
    | tee "$OUT_DIR/report-grpo-eval-v2.txt"
fi

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$OUT_DIR/GRPO_DONE"
echo ""
echo "=== PHASE 3 GRPO COMPLETE ($(cat "$OUT_DIR/GRPO_DONE")) ==="
