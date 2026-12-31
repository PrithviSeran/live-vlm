#!/usr/bin/env bash
# RunPod official base images execute `/post_start.sh` automatically AFTER sshd is up.
# Launches `engine` + dead-man's switch watchdog without blocking `/start.sh`.
set -euo pipefail

# Preserve RunPod pod environment variables (RUNPOD_POD_ID, etc.) when present.
if [ -f /etc/rp_environment ]; then
  set -a
  # shellcheck disable=SC1091
  . /etc/rp_environment
  set +a
fi

LOG_FILE="${ENGINE_LOG_FILE:-/tmp/engine.log}"
TRACE_DIR="${ENGINE_TRACE_DIR:-/tmp/traces}"
mkdir -p "$TRACE_DIR"

# Safety guard: never allow multi-pod concurrent writes onto MooseFS /workspace network volumes.
case "$TRACE_DIR" in
  /workspace|/workspace/*|/runpod-volume|/runpod-volume/*)
    echo "[post_start] WARNING: ENGINE_TRACE_DIR=$TRACE_DIR points at shared network storage; redirecting to /tmp/traces" >&2
    TRACE_DIR="/tmp/traces"
    mkdir -p "$TRACE_DIR"
    ;;
esac

MODEL_SRC="${ENGINE_MODEL_SRC:-/workspace/qwen4-e8-packed}"
FALLBACK_ADAPTER=""
if [ -z "${ENGINE_MODEL_URL:-}" ] && [ ! -f "$MODEL_SRC/manifest.lvlm.json" ] && [ -d /workspace/qwen4 ]; then
  MODEL_SRC="/workspace/qwen4"
  if [ -z "${ENGINE_ADAPTER:-}" ] && [ -f /workspace/e8-clean-sft/adapter-e8-clean.safetensors ]; then
    FALLBACK_ADAPTER="/workspace/e8-clean-sft/adapter-e8-clean.safetensors"
  fi
fi

DEFAULT_MAX_SLOTS=1
if [ -n "${ENGINE_WSS_BIND:-}" ]; then
  DEFAULT_MAX_SLOTS=4
fi

ARGS=(
  --model "${ENGINE_MODEL_URL:-$MODEL_SRC}"
  --tokenizer "${ENGINE_TOKENIZER_DIR:-/opt/live-vlm/assets/qwen4}"
  --ears "${ENGINE_STT_DIR:-/opt/live-vlm/assets/stt}"
  --device cuda --dtype bf16
  --port "${ENGINE_PORT:-7878}"
  --health-port "${ENGINE_HEALTH_PORT:-7879}"
  --max-slots "${ENGINE_MAX_SLOTS:-$DEFAULT_MAX_SLOTS}"
  --slot-kv-cap "${ENGINE_SLOT_KV_CAP:-32768}"
  --snapshot-keep "${ENGINE_SNAPSHOT_KEEP:-4}"
  --live --regions --macos-prompt --voice-mode --canvas --zoom
  --think "${ENGINE_THINK:-adaptive:96}"
  --max-thought "${ENGINE_MAX_THOUGHT:-512}"
)

# Cloud mode: authenticated TLS 1.3 WSS on `/v1/stream` (never expose raw unauthenticated TCP publicly).
if [ -n "${ENGINE_WSS_BIND:-}" ]; then
  ARGS+=(--wss-bind "$ENGINE_WSS_BIND")
  if [ -n "${ENGINE_TLS_CERT:-}" ] && [ -n "${ENGINE_TLS_KEY:-}" ]; then
    ARGS+=(--tls-cert "$ENGINE_TLS_CERT" --tls-key "$ENGINE_TLS_KEY")
  else
    ARGS+=(--tls-ephemeral)
  fi
fi
if [ -n "${ENGINE_JWT_PUBKEY:-}" ]; then
  if [ -f "$ENGINE_JWT_PUBKEY" ]; then
    ARGS+=(--jwt-pubkey "$ENGINE_JWT_PUBKEY")
  else
    # Support inline Ed25519 public key (PEM/base64/hex) passed directly via PID-1 env var.
    umask 077
    printf '%s\n' "$ENGINE_JWT_PUBKEY" > /tmp/jwt_pubkey.key
    ARGS+=(--jwt-pubkey /tmp/jwt_pubkey.key)
  fi
fi
if [ -n "${ENGINE_JWT_ISS:-}" ]; then
  ARGS+=(--jwt-iss "$ENGINE_JWT_ISS")
fi
if [ -n "${ENGINE_HEARTBEAT_URL:-}" ]; then
  ARGS+=(--heartbeat-url "$ENGINE_HEARTBEAT_URL")
fi

# Privacy-by-default: only enable trace recording when explicitly requested for dev/debug.
if [ "${ENGINE_ENABLE_TRACES:-0}" = "1" ]; then
  ARGS+=(--trace-dir "$TRACE_DIR")
fi

# Optional runtime LoRA adapter (only when loading un-packed HF safetensors).
ADAPTER_VAL="${ENGINE_ADAPTER:-$FALLBACK_ADAPTER}"
[ -n "$ADAPTER_VAL" ] && ARGS+=(--adapter "$ADAPTER_VAL")
if [ "${ENGINE_NGRAM_GPU:-1}" = "1" ]; then
  ARGS+=(--ngram-gpu)
  [ "${ENGINE_NGRAM_GPU_ASYNC:-1}" = "1" ] && ARGS+=(--ngram-gpu-async)
fi
[ "${ENGINE_NGRAM_REMOTE_SYNC:-0}" = "1" ] && ARGS+=(--ngram-remote-sync)
[ "${ENGINE_PREWARM:-1}" = "1" ] && ARGS+=(--prewarm)
[ "${ENGINE_FULL_FRAMES:-1}" = "1" ] && ARGS+=(--full-frames)

# Prefer freshly built /workspace binary if present during dev, else baked /usr/local/bin/engine.
ENGINE_BIN="/usr/local/bin/engine"
if [ "${ENGINE_PREFER_WORKSPACE_BIN:-0}" = "1" ] && [ -x /workspace/engine/target/release/engine ]; then
  ENGINE_BIN="/workspace/engine/target/release/engine"
fi

# Launch engine and write /tmp/engine.pid BEFORE starting the watchdog so the watchdog never
# inspects a stale PID from a previous run.
rm -f /tmp/engine.pid
nohup "$ENGINE_BIN" "${ARGS[@]}" >> "$LOG_FILE" 2>&1 < /dev/null &
echo $! > /tmp/engine.pid
echo "[post_start] launched engine pid=$(cat /tmp/engine.pid) health=:${ENGINE_HEALTH_PORT:-7879}"

# Start pod-local dead-man's switch watchdog detached from the SSH/init terminal.
nohup /opt/live-vlm/watchdog.sh >> /tmp/watchdog.log 2>&1 < /dev/null &
