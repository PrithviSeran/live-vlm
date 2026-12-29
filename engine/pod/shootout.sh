#!/usr/bin/env bash
# Stage B5: <$2 H200 Storage Pipe Shootout (RunPod Standard NV vs High-Performance NV vs HTTP-Range R2).
# Run inside an H200 pod with a hard 15-minute auto-stop watchdog.
set -euo pipefail

MODEL_HF="${MODEL_HF:-/workspace/qwen4}"
ADAPTER="${ADAPTER:-/workspace/e8-clean-sft/adapter-e8-clean.safetensors}"
MODEL_PACKED="${MODEL_PACKED:-/workspace/qwen4-e8-packed}"
MODEL_URL="${MODEL_URL:-}"
OUT_DIR="${OUT_DIR:-/tmp/fast-boot-shootout}"
ENGINE_BIN="${ENGINE_BIN:-/workspace/engine/target/release/engine}"
PACK_BIN="${PACK_BIN:-/workspace/engine/target/release/merge_pack}"
STT_DIR="${STT_DIR:-/opt/live-vlm/assets/stt}"
mkdir -p "$OUT_DIR"

# Hard 15-minute cost guard (~$1.33 max at $5.32/hr).
if [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null 2>&1; then
  ( sleep 900; echo "[shootout] 15m guard reached: stopping pod"; runpodctl stop pod "$RUNPOD_POD_ID" ) &
fi

drop_caches() {
  sync
  echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || echo "[warn] drop_caches requires root/privileged container"
}

time_boot() {
  local label="$1"; shift
  local port=7879
  local log="$OUT_DIR/${label}.log"
  local t0 t1
  t0=$(date +%s.%N)
  "$ENGINE_BIN" --ears "$STT_DIR" --device cuda --dtype bf16 --live --regions --macos-prompt --voice-mode --canvas --zoom --prewarm --health-port "$port" "$@" > "$log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 600); do
    if curl -sf "http://127.0.0.1:${port}/ping" >/dev/null 2>&1; then
      local code
      code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/ping")
      if [ "$code" = "200" ]; then
        break
      fi
    fi
    sleep 0.5
  done
  t1=$(date +%s.%N)
  local snap
  snap=$(curl -s "http://127.0.0.1:${port}/health" || true)
  kill -TERM "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  python3 -c "print(f'[{label}] time_to_ready={float($t1)-float($t0):.2f}s | {snap}')" 2>/dev/null || echo "[$label] done ($t0 -> $t1) $snap"
}

if [ ! -f "$MODEL_PACKED/manifest.lvlm.json" ]; then
  echo "[shootout] packing .lvlm checkpoint at $MODEL_PACKED..."
  "$PACK_BIN" --model "$MODEL_HF" --adapter "$ADAPTER" --out "$MODEL_PACKED" --device cuda --dtype bf16 --verify
fi

echo "=== 1. Baseline HF safetensors + runtime LoRA (cold) ==="
drop_caches
time_boot "baseline_hf_cold" --model "$MODEL_HF" --adapter "$ADAPTER"

echo "=== 2. Packed .lvlm 16-thread pinned H2D (cold) ==="
drop_caches
time_boot "packed_lvlm_cold" --model "$MODEL_PACKED" --ngram-gpu --ngram-gpu-async

echo "=== 3. Packed .lvlm (warm RAM page cache) ==="
time_boot "packed_lvlm_warm" --model "$MODEL_PACKED" --ngram-gpu --ngram-gpu-async

if [ -n "$MODEL_URL" ]; then
  echo "=== 4. Packed .lvlm via Parallel HTTP-Range ($MODEL_URL) ==="
  drop_caches
  time_boot "packed_http_range" --model "$MODEL_URL"
fi

echo "[shootout] logs saved under $OUT_DIR"
