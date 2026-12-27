#!/usr/bin/env bash
# Self-contained Phase E3 Diagnostic Baseline runner (Run 0 Stock vs Run 1 macOS Prompt + Unforced TCP play).
# Designed to run unattended inside nohup/tmux on the H200 pod.
#
# Usage (from repo root on H200 pod):
#   MODEL_DIR=/workspace/qwen4 EVAL_DIR=/workspace/eval-v2 OUT_DIR=/workspace/e3-results \
#     bash engine/reference/run_e3.sh
#
# Optional env vars:
#   MODEL_DIR      Path to Qwen4 BF16 checkpoint (default: /workspace/qwen4)
#   STT_DIR        Path to Kyutai STT checkpoint (default: /workspace/stt or engine/assets/stt)
#   EVAL_DIR       Path to frozen eval-v2 suite (default: engine/assets/eval-v2, fallback /workspace/eval-v2)
#   LEGACY_DIR     Optional legacy cases dir for no-harm baseline (default: engine/assets/cases if present)
#   OUT_DIR        Output directory for traces & reports (default: /workspace/e3-results)
#   DEVICE         candle device (default: cuda)
#   DTYPE          model dtype (default: bf16)
#   ARMS           real regions --arms string (default: local:1280:adaptive:0)
#   PLAY_PORT      TCP port for Stage 2 unforced play (default: 7879)
#   SKIP_PLAY      Set to 1 to skip Stage 2 TCP play
#   ONLY           Optional single case name filter for quick smoke tests

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

MODEL_DIR="${MODEL_DIR:-/workspace/qwen4}"
if [[ -z "${EVAL_DIR:-}" ]]; then
  if [[ -f "$ROOT/engine/assets/eval-v2/cases.json" ]]; then
    EVAL_DIR="$ROOT/engine/assets/eval-v2"
  else
    EVAL_DIR="/workspace/eval-v2"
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
if [[ -z "${LEGACY_DIR:-}" ]]; then
  if [[ -f "$ROOT/engine/assets/cases/cases.json" ]]; then
    LEGACY_DIR="$ROOT/engine/assets/cases"
  elif [[ -f "/workspace/cases/cases.json" ]]; then
    LEGACY_DIR="/workspace/cases"
  else
    LEGACY_DIR=""
  fi
fi

OUT_DIR="${OUT_DIR:-/workspace/e3-results}"
DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-bf16}"
ARMS="${ARMS:-local:1280:adaptive:0}"
PLAY_PORT="${PLAY_PORT:-7879}"
SKIP_PLAY="${SKIP_PLAY:-0}"
ONLY="${ONLY:-}"

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  if [[ -x "$ROOT/engine/reference/.venv/bin/python" ]]; then
    PYTHON="$ROOT/engine/reference/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR/E3_DONE" "$OUT_DIR/E3_FAILED"

ENGINE_PID=""
cleanup() {
  local rc=$?
  if [[ -n "$ENGINE_PID" ]]; then
    kill "$ENGINE_PID" 2>/dev/null || true
    wait "$ENGINE_PID" 2>/dev/null || true
  fi
  if [[ $rc -ne 0 ]]; then
    date -u +"%Y-%m-%dT%H:%M:%SZ rc=$rc" > "$OUT_DIR/E3_FAILED"
  fi
}
trap cleanup EXIT

echo "================================================================"
echo "Phase E3 Diagnostic Baseline — $(date -u +"%Y-%m-%d %H:%M:%SZ")"
echo "  ROOT:       $ROOT"
echo "  MODEL_DIR:  $MODEL_DIR"
echo "  EVAL_DIR:   $EVAL_DIR"
echo "  LEGACY_DIR: ${LEGACY_DIR:-<none>}"
echo "  STT_DIR:    ${STT_DIR:-<none — will use text speech in Stage 2>}"
echo "  OUT_DIR:    $OUT_DIR"
echo "  DEVICE:     $DEVICE ($DTYPE)"
echo "  ARMS:       $ARMS"
echo "================================================================"

if [[ ! -f "$MODEL_DIR/config.json" ]]; then
  echo "ERROR: MODEL_DIR missing config.json: $MODEL_DIR" >&2
  exit 1
fi
if [[ ! -f "$EVAL_DIR/cases.json" ]]; then
  echo "ERROR: EVAL_DIR missing cases.json: $EVAL_DIR" >&2
  exit 1
fi

echo ""
echo "[0/4] Validating eval-v2 suite..."
"$PYTHON" "$ROOT/engine/reference/check_eval.py" "$EVAL_DIR" --require-wav

echo ""
echo "[1/4] Building release binaries (real, engine, play)..."
CARGO_FEATURES=()
if [[ "$DEVICE" == "cuda" ]]; then
  CARGO_FEATURES=(--features cuda)
fi
cargo build --release --manifest-path "$ROOT/engine/Cargo.toml" "${CARGO_FEATURES[@]}" --bin real --bin engine --bin play

REAL_BIN="$ROOT/engine/target/release/real"
ENGINE_BIN="$ROOT/engine/target/release/engine"
PLAY_BIN="$ROOT/engine/target/release/play"

echo ""
echo "[2/4] Stage 1: Single-load Run 0 (stock) vs Run 1 (macos) on eval-v2..."
REAL_ARGS=(
  regions
  --model "$MODEL_DIR"
  --device "$DEVICE"
  --dtype "$DTYPE"
  --cases "$EVAL_DIR"
  --arms "$ARMS"
  --prompt-variants stock,macos
  --max-thought 512
  --out "$OUT_DIR"
)
if [[ -n "$LEGACY_DIR" ]]; then
  REAL_ARGS+=(--extra-cases "$LEGACY_DIR")
fi
if [[ -n "$ONLY" ]]; then
  REAL_ARGS+=(--only "$ONLY")
fi
"$REAL_BIN" "${REAL_ARGS[@]}"

if [[ "$SKIP_PLAY" != "1" ]]; then
  echo ""
  echo "[3/4] Stage 2: Unforced autonomous TCP play (macos prompt)..."
  ENGINE_ARGS=(
    --model "$MODEL_DIR"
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
  "$ENGINE_BIN" "${ENGINE_ARGS[@]}" > "$OUT_DIR/play-engine.log" 2>&1 &
  ENGINE_PID=$!

  echo "Waiting for engine TCP port $PLAY_PORT (PID $ENGINE_PID)..."
  READY=0
  for i in $(seq 1 240); do
    if ! kill -0 "$ENGINE_PID" 2>/dev/null; then
      echo "ERROR: engine exited early. Last 40 lines of play-engine.log:" >&2
      tail -n 40 "$OUT_DIR/play-engine.log" >&2 || true
      exit 1
    fi
    if grep -q "waiting on port $PLAY_PORT" "$OUT_DIR/play-engine.log" 2>/dev/null; then
      READY=1
      echo "Engine ready after ${i}s."
      break
    fi
    sleep 1
  done
  if [[ "$READY" != "1" ]]; then
    echo "ERROR: timed out waiting for engine on port $PLAY_PORT" >&2
    tail -n 40 "$OUT_DIR/play-engine.log" >&2 || true
    exit 1
  fi

  PLAY_ARGS=(
    --cases "$EVAL_DIR"
    --max-width 1280
    --speech "$SPEECH_MODE"
    --port "$PLAY_PORT"
    --limit 45
    --out "$OUT_DIR/play-macos.json"
    --trace-dir "$OUT_DIR/traces-play-macos"
  )
  if [[ -n "$ONLY" ]]; then
    PLAY_ARGS+=(--only "$ONLY")
  fi
  "$PLAY_BIN" "${PLAY_ARGS[@]}" | tee "$OUT_DIR/play-macos.txt"

  kill "$ENGINE_PID" 2>/dev/null || true
  wait "$ENGINE_PID" 2>/dev/null || true
  ENGINE_PID=""
else
  echo ""
  echo "[3/4] Stage 2 skipped (SKIP_PLAY=1)."
fi

echo ""
echo "[4/4] Generating 8-axis diagnostic scorecards & A/B diffs..."
RUN0_TRACES=$(ls -d "$OUT_DIR"/traces-cases-*.stock 2>/dev/null | head -n 1 || true)
RUN1_TRACES=$(ls -d "$OUT_DIR"/traces-cases-*.macos 2>/dev/null | head -n 1 || true)

if [[ -n "$RUN0_TRACES" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$RUN0_TRACES" | tee "$OUT_DIR/report-run0-stock.txt"
fi
if [[ -n "$RUN1_TRACES" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$RUN1_TRACES" \
    --render-failures "$OUT_DIR/failures-run1" --assets "$EVAL_DIR" \
    | tee "$OUT_DIR/report-run1-macos.txt"
fi
if [[ -n "$RUN0_TRACES" && -n "$RUN1_TRACES" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" --compare "$RUN0_TRACES" "$RUN1_TRACES" \
    | tee "$OUT_DIR/report-compare-stock-vs-macos.txt"
fi
if [[ -d "$OUT_DIR/traces-play-macos" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$OUT_DIR/traces-play-macos" \
    | tee "$OUT_DIR/report-play-unforced.txt"
fi

LEGACY0=$(ls -d "$OUT_DIR"/traces-legacy-*.stock 2>/dev/null | head -n 1 || true)
LEGACY1=$(ls -d "$OUT_DIR"/traces-legacy-*.macos 2>/dev/null | head -n 1 || true)
if [[ -n "$LEGACY0" && -n "$LEGACY1" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" --compare "$LEGACY0" "$LEGACY1" \
    | tee "$OUT_DIR/report-legacy-compare.txt"
fi

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$OUT_DIR/E3_DONE"
echo ""
echo "=== PHASE E3 COMPLETE ($(cat "$OUT_DIR/E3_DONE")) ==="
