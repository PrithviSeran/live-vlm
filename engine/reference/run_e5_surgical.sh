#!/usr/bin/env bash
# Surgical Phase E5: Crop-Grounding + `<think>`-Preserving KL-Anchored LoRA.
#
# Fixes the exact three failure modes of E4/E4.5:
#   1. `--no-quiet`: 0 single-token `<|im_end|>` (`Quiet`/`Still`) steps -> 0 silence reflex bias.
#   2. `--preserve-think` + `--think-kl 0.5`: `</think>` is never in CE loss, and the open `<think>`
#      distribution is KL-anchored directly to frozen stock Qwen4 -> preserves full reasoning,
#      garbled-STT recovery, canvas skills, and open-ended multi-app planning.
#   3. Trains & evaluates on `macos-voice` (matching live mode, with `silent_sentinel=true` for `[silent]`).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

MODEL_DIR="${MODEL_DIR:-/workspace/qwen4}"
TRAIN_DIR="${TRAIN_DIR:-$ROOT/engine/assets/train-v2}"
EVAL_DIR="${EVAL_DIR:-$ROOT/engine/assets/eval-v2}"
LEGACY_DIR="${LEGACY_DIR:-$ROOT/engine/assets/cases}"
MANIFEST="${MANIFEST:-$ROOT/engine/reference/eval-v2-manifest.json}"
E3_DIR="${E3_DIR:-/workspace/e3-results}"
OUT_DIR="${OUT_DIR:-/workspace/e5-surgical}"

DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-bf16}"
RANK="${RANK:-16}"
PASSES="${PASSES:-1}"
ACCUM="${ACCUM:-4}"
LR="${LR:-6e-5}"
WARM="${WARM:-30}"
THINK_KL="${THINK_KL:-0.5}"
MOST_TOKENS="${MOST_TOKENS:-2400}"
PROMPT_VARIANT="${PROMPT_VARIANT:-macos-voice}"

PYTHON="${PYTHON:-python3}"

mkdir -p "$OUT_DIR" "$OUT_DIR/gate"
rm -f "$OUT_DIR/E5_DONE" "$OUT_DIR/E5_FAILED"

cleanup() {
  local rc=$?
  if [[ $rc -ne 0 ]]; then
    date -u +"%Y-%m-%dT%H:%M:%SZ rc=$rc" > "$OUT_DIR/E5_FAILED"
  fi
}
trap cleanup EXIT

echo "================================================================"
echo "Phase E5 Surgical Crop-Grounding + <think> KL-Anchored LoRA"
echo "  MODEL_DIR:      $MODEL_DIR"
echo "  TRAIN_DIR:      $TRAIN_DIR"
echo "  EVAL_DIR:       $EVAL_DIR"
echo "  OUT_DIR:        $OUT_DIR"
echo "  PROMPT_VARIANT: $PROMPT_VARIANT"
echo "  HYPERPARAMS:    rank=$RANK passes=$PASSES accum=$ACCUM lr=$LR warm=$WARM think_kl=$THINK_KL"
echo "================================================================"

echo ""
echo "[1/4] Building release binaries (real, engine, play)..."
CARGO_FEATURES=()
if [[ "$DEVICE" == "cuda" ]]; then
  CARGO_FEATURES=(--features cuda)
fi
cargo build --release --manifest-path "$ROOT/engine/Cargo.toml" "${CARGO_FEATURES[@]}" --bin real --bin engine --bin play

REAL_BIN="$ROOT/engine/target/release/real"

echo ""
echo "[2/4] Exporting exact RegionsLocal trajectories ($PROMPT_VARIANT)..."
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
    --prompt-variant "$PROMPT_VARIANT" \
    --values 3
fi

echo ""
echo "[3/4] Parity check + Surgical SFT (--no-quiet --preserve-think --think-kl $THINK_KL)..."
ADAPTER="$OUT_DIR/adapter-e5-surgical.safetensors"
JOBS_JSON="$OUT_DIR/e5-jobs.json"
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
echo "[4/4] Running promotion gates (eval-v2 + eval-v2-heard active voice + legacy) on $PROMPT_VARIANT..."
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
print(f"Prepared eval-v2-heard ({len(cases)} cases, {conv} active tasks -> steps[0].heard) -> {dst}")
PY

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
  --prompt-variants "$PROMPT_VARIANT"
  --max-thought 512
  --out "$OUT_DIR/gate"
)
if [[ -f "$LEGACY_DIR/cases.json" ]]; then
  REAL_ARGS+=(--extra-cases "$LEGACY_DIR")
fi
"$REAL_BIN" "${REAL_ARGS[@]}"

echo ""
echo "=== Generating Phase E5 Surgical Scorecards ==="
E5_TRACES=$(ls -d "$OUT_DIR"/gate/traces-cases-*."$PROMPT_VARIANT" 2>/dev/null | head -n 1 || true)
E5_HEARD=$(ls -d "$OUT_DIR"/gate/traces-pages-*."$PROMPT_VARIANT" 2>/dev/null | head -n 1 || true)
E5_LEGACY=$(ls -d "$OUT_DIR"/gate/traces-legacy-*."$PROMPT_VARIANT" 2>/dev/null | head -n 1 || true)

if [[ -n "$E5_TRACES" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$E5_TRACES" \
    --render-failures "$OUT_DIR/gate/failures-e5" --assets "$EVAL_DIR" \
    | tee "$OUT_DIR/report-e5-eval-v2.txt"
fi
if [[ -n "$E5_HEARD" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$E5_HEARD" \
    | tee "$OUT_DIR/report-e5-eval-v2-heard.txt"
fi
if [[ -n "$E5_LEGACY" ]]; then
  "$PYTHON" "$ROOT/engine/reference/eval_report.py" "$E5_LEGACY" \
    | tee "$OUT_DIR/report-e5-legacy.txt"
fi

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$OUT_DIR/E5_DONE"
echo ""
echo "=== PHASE E5 SURGICAL COMPLETE ($(cat "$OUT_DIR/E5_DONE")) ==="
