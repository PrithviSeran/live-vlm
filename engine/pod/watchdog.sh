#!/usr/bin/env bash
# Pod-local dead-man's switch watchdog (Stage B4).
# Prevents an H200 ($5.32/hr) from leaking overnight if the Control Plane crashes or a dev forgets to stop it.
set -uo pipefail

if [ -f /etc/rp_environment ]; then
  set -a
  # shellcheck disable=SC1091
  . /etc/rp_environment
  set +a
fi

HEALTH_URL="http://127.0.0.1:${ENGINE_HEALTH_PORT:-7879}/health"
BOOT_TIMEOUT="${ENGINE_BOOT_TIMEOUT_SECS:-300}"
IDLE_TIMEOUT="${ENGINE_IDLE_SHUTDOWN_SECS:-900}"
MAX_LIFETIME="${ENGINE_MAX_LIFETIME_SECS:-21600}"
IDLE_ACTION="${ENGINE_IDLE_ACTION:-terminate}" # stop | terminate
POLL_SECS=30

start_ts=$(date +%s)
idle_secs=0
became_ready=0
missed_after_ready=0

stop_pod() {
  local reason="$1"
  echo "[watchdog] $(date -u +%FT%TZ) triggering pod ${IDLE_ACTION} (reason=${reason})"
  if [ -f /tmp/engine.pid ]; then
    local pid
    pid=$(cat /tmp/engine.pid || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
      for _ in $(seq 1 15); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
      done
    fi
  fi
  if [ -n "${RUNPOD_POD_ID:-}" ] && [ -n "${RUNPOD_API_KEY:-}" ]; then
    # Use api.runpod.io/graphql with Bearer header passed via stdin config so the key never appears in /proc/cmdline or logs.
    if [ "$IDLE_ACTION" = "terminate" ]; then
      gql_body="{\"query\":\"mutation { podTerminate(input: { podId: \\\"${RUNPOD_POD_ID}\\\" }) }\"}"
    else
      gql_body="{\"query\":\"mutation { podStop(input: { podId: \\\"${RUNPOD_POD_ID}\\\" }) { id desiredStatus } }\"}"
    fi
    curl -sS --config - -X POST "https://api.runpod.io/graphql" \
      -H "Content-Type: application/json" -H "User-Agent: live-vlm-watchdog/1.0" \
      -d "$gql_body" <<EOF || true
header = "Authorization: Bearer ${RUNPOD_API_KEY}"
EOF
  elif [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null 2>&1; then
    if [ "$IDLE_ACTION" = "terminate" ]; then
      runpodctl remove pod "$RUNPOD_POD_ID" || true
    else
      runpodctl stop pod "$RUNPOD_POD_ID" || true
    fi
  fi
  exit 0
}

while true; do
  sleep "$POLL_SECS"
  now=$(date +%s)
  if [ "$MAX_LIFETIME" -gt 0 ] && [ $((now - start_ts)) -ge "$MAX_LIFETIME" ]; then
    stop_pod "max_lifetime_${MAX_LIFETIME}s"
  fi
  body=$(curl -sS --max-time 5 "$HEALTH_URL" 2>/dev/null || true)

  if [ -z "$body" ]; then
    if [ -f /tmp/engine.pid ]; then
      ep=$(cat /tmp/engine.pid || true)
      if [ -n "$ep" ] && ! kill -0 "$ep" 2>/dev/null; then
        if [ "$became_ready" -eq 1 ]; then
          stop_pod "engine_crashed_post_boot"
        else
          stop_pod "engine_crashed_during_boot"
        fi
      fi
    fi
    if [ "$became_ready" -eq 0 ] && [ $((now - start_ts)) -ge "$BOOT_TIMEOUT" ]; then
      stop_pod "health_unreachable_after_${BOOT_TIMEOUT}s"
    fi
    if [ "$became_ready" -eq 1 ]; then
      missed_after_ready=$((missed_after_ready + 1))
      if [ "$missed_after_ready" -ge 3 ]; then
        stop_pod "health_unreachable_post_boot"
      fi
    fi
    continue
  fi
  missed_after_ready=0

  ready=$(echo "$body" | sed -n 's/.*"ready"[[:space:]]*:[[:space:]]*\(true\|false\).*/\1/p')
  status=$(echo "$body" | sed -n 's/.*"status"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
  used=$(echo "$body" | sed -n 's/.*"used_slots"[[:space:]]*:[[:space:]]*\([0-9]*\).*/\1/p')
  held=$(echo "$body" | sed -n 's/.*"held_slots"[[:space:]]*:[[:space:]]*\([0-9]*\).*/\1/p')
  used="${used:-0}"
  held="${held:-0}"

  if [ "$status" = "error" ]; then
    stop_pod "fatal_engine_error"
  fi

  if [ "$ready" = "true" ]; then
    became_ready=1
    if [ "$IDLE_TIMEOUT" -le 0 ]; then
      continue
    fi
    if [ "$used" -gt 0 ] || [ "$held" -gt 0 ]; then
      idle_secs=0
    else
      idle_secs=$((idle_secs + POLL_SECS))
      if [ "$idle_secs" -ge "$IDLE_TIMEOUT" ]; then
        stop_pod "idle_${idle_secs}s"
      fi
    fi
  else
    if [ "$became_ready" -eq 0 ] && [ $((now - start_ts)) -ge "$BOOT_TIMEOUT" ]; then
      stop_pod "boot_timeout_${BOOT_TIMEOUT}s"
    fi
  fi
done
