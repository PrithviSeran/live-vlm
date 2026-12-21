#!/usr/bin/env bash
# On the pod: the whole training experiment, with limits on what it can cost.
#
#     cd /workspace/engine && nohup bash pod/learn.sh > /workspace/learn.log 2>&1 &
#
# 1. The work is given MINUTES (360) and is ended if it takes longer. /workspace/learn.done then holds 124.
# 2. GRACE minutes (12) after the work ends, however it ended, the pod stops itself: time enough to copy the results
#    off, and a gate that stopped the run early does not go on being paid for.
# 3. HARD minutes (375) after this starts, the pod stops itself whatever is running. At $5.30 an hour that is $33.10
#    from here. Everything written is on the disk that stays.
#
# /workspace/learn.done holds 0 once all of it ran, and anything else if a step failed or a gate stopped it: the
# reason is the last "STOP:" line of results/learn/log.txt. A run that was stopped goes on from what it has with
# RESUME=1, and without it this refuses to start over what is already there.
set -uo pipefail
cd "$(dirname "$0")/.."
# A pod keeps its own id and key here. A shell that was not started by hand does not have them yet.
set -a; . /etc/rp_environment; set +a
: "${RUNPOD_POD_ID:?this is for a RunPod pod, which knows its own id}"
# The pod's own key may stop the pod and may not look it up (found 2026-12-20), so the stop cannot be tried
# beforehand. Whoever starts this keeps a second timer of their own.
# STAGE is which stage of pod/run.sh this runs: `learn`, or `where`, which only compares and trains nothing.
STAGE=${STAGE:-learn}
OUT_DIR=${OUT:-results/learn}
if { [ "$STAGE" = learn ] || [ "$STAGE" = learn-v2 ]; } && [ -e "$OUT_DIR" ] && [ -z "${RESUME:-}" ]; then
  echo "$OUT_DIR is there already. RESUME=1 goes on from it; move it away to start again."; exit 1
fi
rm -f /workspace/learn.done
date +%s > /workspace/learn.start
( sleep $(( ${HARD:-375} * 60 )); echo "out of time: stopping the pod"; runpodctl stop pod "$RUNPOD_POD_ID" ) &
SETUP_CMD=${SKIP_SETUP:+true}
timeout --signal=TERM --kill-after=60 "${MINUTES:-360}m" bash -c "${SETUP_CMD:-SKIP_MODEL=1 bash pod/setup.sh} && bash pod/run.sh $STAGE"
echo $? > /workspace/learn.done
sleep $(( ${GRACE:-12} * 60 ))
echo "the work ended $(( ${GRACE:-12} )) minutes ago: stopping the pod"
runpodctl stop pod "$RUNPOD_POD_ID"
