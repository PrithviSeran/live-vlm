#!/usr/bin/env bash
# On the pod, after setup.sh. One stage at a time, cheapest first. Each stage prints what it found and saves it in
# results/.
#
#     bash pod/run.sh tiny     # no big model: is the GPU build computing what the Mac computed? Any GPU will do.
#     bash pod/run.sh match    # the real model: the engine against the official code, on the same inputs, layer by layer
#     bash pod/run.sh speed    # where the time for one written token goes
#     bash pod/run.sh one      # the behaviour check on one case, to see how long a case takes
#     bash pod/run.sh behave   # the behaviour check: every case three ways, about 50 minutes
#     bash pod/run.sh play     # every case over the real connection: the scripted client, the ears, the loop, the model
#     bash pod/run.sh serve    # keep the model loaded and wait for the Mac client, to try it by hand
#
# The experiment in teaching the model that the squares it is given are what changed in the picture it has:
#     bash pod/run.sh learn    # check, baseline, teacher, training and the answer, with the model loaded once
# It needs the lessons, packed apart from the engine: see pod/pack.sh. Every step of it can be tried on the Mac with
# the tiny model, whose answers mean nothing, on a few lessons made with `make_changes.py --small`:
#     MODEL=assets/tiny DEVICE=cpu DTYPE=f32 MAX_THOUGHT=6 CHANGES=... OUT=... \
#       LANDED=0 ROOM=0 GAP=-100 LEAST=9 AT=5 FALLS_BY=8 WARM=4 MOST_SECONDS=600 RATE=0.003 bash pod/run.sh learn
#
# When the check at the start of `learn` finds the engine and the official code picking another next token:
#     bash pod/run.sh where    # where they part: the pictures' values, reading in pieces, or a layer. No training.
# On the Mac with the tiny model, where they should not part at all:
#     MODEL=assets/tiny DEVICE=cpu DTYPE=f32 CHANGES=... OUT=... MOMENTS=NAME.WAY.STEP,... bash pod/run.sh where
#
# The measuring run is tiny, match, speed, behave and play, in that order: about an hour and a half on one H200.
#
# `serve` listens on the pod itself only. On the Mac, forward the port and start the client:
#     ssh -N -L 7878:127.0.0.1:7878 root@HOST -p PORT
#     mac-client/target/release/mac-client --source screen --say "the task"
# The client sends the screen and never clicks or types: it prints what the model says and would do. With
# `--sound mic` it sends the microphone as well, and the speech model here turns that into words for Qwen.
#
# `play` needs nothing from the Mac: its screens are the made-up ones in assets/cases, and what is said in them is in
# assets/cases/sound, spoken by the Mac's own voice when the cases were made.
#
# `match` runs the official code with the whole model on the GPU, which needs the 141 GB card.
set -euo pipefail
cd "$(dirname "$0")/.."
# On the pod, Rust is on the disk that stays. On the Mac, where `learn` can be tried with the tiny model, it is on
# the path already.
if [ -f /workspace/cargo/env ]; then
  export CARGO_HOME=/workspace/cargo RUSTUP_HOME=/workspace/rustup PATH=/usr/local/cuda/bin:$PATH
  source "$CARGO_HOME/env"
fi
MODEL=${MODEL:-/workspace/qwen4}
DTYPE=${DTYPE:-bf16}
DEVICE=${DEVICE:-cuda}
PY=reference/.venv/bin/python
REAL=target/release/real
mkdir -p results

# The engine and the official code on the same inputs, for the model in folder $1, saved under the name $2.
match() {
  $REAL inputs --model "$1" --screen assets/cases/wifi-off-1.png --out "results/$2-inputs.safetensors"
  $PY reference/make_real.py "$1" "results/$2-inputs.safetensors" "results/$2-gold.safetensors" --device cuda --dtype "$DTYPE"
  $REAL match --model "$1" --inputs "results/$2-inputs.safetensors" --gold "results/$2-gold.safetensors" --device cuda --dtype "$DTYPE" | tee "results/$2-match.txt"
}

case "${1:-}" in
  tiny)
    # 32-bit on the GPU against the 32-bit answer key made on the Mac: the whole test suite.
    ENGINE_DEVICE=cuda cargo test --release --features cuda 2>&1 | grep -E "^test result|FAILED|panicked" | tee results/tiny-tests.txt
    # 16-bit on the GPU, the way the real model runs: every operation has to exist there.
    ENGINE_DEVICE=cuda ENGINE_DTYPE=$DTYPE cargo test --release --features cuda --test behave 2>&1 | grep -E "^test result|FAILED|panicked" | tee -a results/tiny-tests.txt
    match assets/tiny tiny
    # The ears on this GPU: a spoken sample, which should come out as its words, faster than it was said.
    target/release/hear --ears assets/stt --wav assets/stt/try.wav --device cuda | tee results/tiny-ears.txt
    ;;
  match)
    match "$MODEL" real
    ;;
  speed)
    $REAL speed --model "$MODEL" --device cuda --dtype "$DTYPE" | tee results/speed.txt
    ;;
  one)
    $REAL behave --model "$MODEL" --cases assets/cases --out results/one --device cuda --dtype "$DTYPE" --only quantity
    ;;
  behave)
    $REAL behave --model "$MODEL" --cases assets/cases --out results/behave --device cuda --dtype "$DTYPE" | tee results/behave.txt
    ;;
  regions)
    T="${OUT:-results/regions}"; T="${T%/}"
    mkdir -p "$(dirname "$T")" "$T"
    $REAL regions --model "$MODEL" --cases assets/cases --pages assets/tune/unseen --pages-limit "${PAGES_LIMIT:-20}" --modes "${MODES:-local,abs}" --max-widths "${MAX_WIDTHS:-0}" --think-modes "${THINK_MODES:-auto}" ${ARMS:+--arms "$ARMS"} --max-thought "${MAX_THOUGHT:-512}" --out "$T" --device "$DEVICE" --dtype "$DTYPE" ${ONLY:+--only "$ONLY"} | tee "$T.txt"
    ;;
  compact-test)
    T="${OUT:-results/m2-compaction}"; T="${T%/}"
    mkdir -p "$T"
    $REAL compact-test --model "$MODEL" --cases assets/cases --max-width "${MAX_WIDTH:-1280}" --compact-idle "${COMPACT_IDLE:-2500}" --compact-hard "${COMPACT_HARD:-3200}" --think "${THINK:-auto}" --out "$T" --device "$DEVICE" --dtype "$DTYPE" | tee "$T/compact-test.txt"
    ;;
  play)
    # The engine as `serve` starts it, and the scripted client beside it. The client waits while the model loads.
    target/release/engine --model "$MODEL" --ears assets/stt --device cuda --dtype "$DTYPE" --port 7878 ${MAX_THOUGHT:+--max-thought "$MAX_THOUGHT"} > results/play-engine.txt 2>&1 &
    trap "kill $!" EXIT
    target/release/play --cases assets/cases --wait 900 --limit "${LIMIT:-90}" --out results/play.json | tee results/play.txt
    ;;
  serve)
    target/release/engine --model "$MODEL" --ears assets/stt --device cuda --dtype "$DTYPE" --port 7878 ${VOICE:+--voice "$VOICE"} ${VOICE_MODE:+--voice-mode} ${SPEAKER:+--speaker "$SPEAKER"} ${TTS_INSTRUCT:+--tts-instruct "$TTS_INSTRUCT"} ${TTS_STEPS:+--tts-steps "$TTS_STEPS"} ${REGIONS:+--regions} ${LIVE:+--live} ${PEEK_WORDS:+--peek-words "$PEEK_WORDS"} ${MAX_THOUGHT:+--max-thought "$MAX_THOUGHT"} ${THINK:+--think "$THINK"} ${COMPACT_IDLE:+--compact-idle "$COMPACT_IDLE"} ${COMPACT_HARD:+--compact-hard "$COMPACT_HARD"} ${DIFF_THRESHOLD:+--diff-threshold "$DIFF_THRESHOLD"} ${TRACE_DIR:+--trace-dir "$TRACE_DIR"}
    ;;
  where)
    # The check at the start of `learn` found the engine and the official code picking another next token at 11 of
    # 40 moments (2026-12-20), given the same. This asks where they part. The engine writes its scores for the first
    # lessons read in pieces and at once; the official code reads the same both ways, and with the engine's pictures
    # in place of its own; and for a few moments the two are held against each other layer by layer. The model is
    # loaded three times and nothing is trained.
    T=${OUT:-results/where}
    C=${CHANGES:-assets/changes}
    # Three moments where they picked another token and the one before, where they picked the same.
    MOMENTS=${MOMENTS:-test-0076-photo-newest.squares.0,test-0076-photo-newest.squares.1,test-0024-photo-newest.squares.1,test-0051-photo-newest.whole.2}
    # Every layer at every place of four moments is about 8 GB, and is only read back by the last step: GOLD is
    # where it goes, which on the pod should be the pod's own disk and not the one that stays.
    G=${GOLD:-$T}
    rm -rf $T
    mkdir -p $T $G
    {
      $REAL export --model "$MODEL" --cases $C/test --out $T/test.json --values ${VALUES:-6} --device "$DEVICE" --dtype "$DTYPE"
      $PY reference/where.py --model "$MODEL" --samples $T/test.json --screens $C/test --values $T/test.values.safetensors --layers "$MOMENTS" --out $T --gold $G --device "$DEVICE" --dtype "$DTYPE"
      $REAL where --model "$MODEL" --cases $C/test --moments "$MOMENTS" --gold $G --device "$DEVICE" --dtype "$DTYPE"
    } 2>&1 | grep --line-buffered -v "Loading weights" | tee $T/log.txt
    ;;
  learn)
    # The experiment in teaching the model that the squares it is given are what changed in the picture it has.
    # It trains on photographs, edited photographs and film, and never on a screen. One load of the model, and every
    # step that would be money wasted stops the rest: see the gates in reference/tune.py. What matters most is
    # measured first, so that running out of time loses the least.
    #
    # It trains twice from the same start on the same lessons in the same order. The first learns from the teacher's
    # words alone. The second also pulls the pupil's states towards the model's own given whole pictures ("states").
    # If the second cannot be trained, or its states are no further apart than rounding makes them, only it is left
    # out and everything about the first is still measured.
    T=${OUT:-results/learn}
    # Answers are kept by name and not answered twice, so a run that was stopped can go on: RESUME=1. Otherwise
    # nothing of an earlier run is left to be taken for this one's.
    [ -n "${RESUME:-}" ] || rm -rf $T
    mkdir -p $T
    C=${CHANGES:-assets/changes}
    $REAL export --model "$MODEL" --cases $C/test --out $T/test.json --values 6 --device "$DEVICE" --dtype "$DTYPE"
    $REAL export --model "$MODEL" --cases $C/train --out $T/train.json
    $REAL export --model "$MODEL" --cases assets/cases --out $T/cases.json
    $REAL export --model "$MODEL" --cases assets/tune/unseen --out $T/pages.json
    HELD='"samples": "'$T'/test.json", "screens": "'$C'/test"'
    TRAIN='"samples": "'$T'/train.json", "screens": "'$C'/train"'
    CASES='"samples": "'$T'/cases.json", "screens": "assets/cases", "every": 5'
    PAGES='"samples": "'$T'/pages.json", "screens": "assets/tune/unseen"'
    A=$T/${NAME:-adapter}
    B=$A-states
    LESSONS='"teacher": "'$T'/teacher-train.judged.json", "rate": '${RATE:-0.0003}', "least": '${LEAST:-230}', "at": "'${AT:-150}'", "falls_by": '${FALLS_BY:-110}', "warm": '${WARM:-20}', "held": "'$T'/test.json", "held_screens": "'$C'/test", "held_teacher": "'$T'/teacher-test.json", "held_only": "photo-newest", "held_cases": 40'
    cat > $T/jobs.json <<JOBS
[{"what": "check", $HELD, "values": "$T/test.values.safetensors", "least": ${SELF:-0.2}, "pictures": ${PICTURES:-0.15}},
 {"what": "right", "samples": "$T/train.json", "out": "$T/right.json"},
 {"what": "judge", "samples": "$T/train.json", "answers": "$T/right.json", "out": "$T/right.judged.json"},
 {"what": "train", $TRAIN, "teacher": "$T/right.judged.json", "largest_first": true, "limit": 5, "every": 1, "states": true, "most_seconds": ${MOST_SECONDS:-20}, "most_lost": 0, "out": "$T/speed.safetensors"},
 {"what": "score", $HELD, "way": "squares", "last_only": true, "adapter": "$T/speed.safetensors", "limit": 3, "every": 1, "name": "how long an answer takes with strips on", "out": "$T/speed-test.json"},
 {"what": "score", $HELD, "way": "whole", "last_only": true, "only": "photo-newest", "limit": 20, "name": "teacher, held out", "out": "$T/teacher-test.json"},
 {"what": "judge", "samples": "$T/test.json", "answers": "$T/teacher-test.json", "out": "$T/teacher-test.judged.json"},
 {"what": "gate", "rule": "landed", "answers": "$T/teacher-test.judged.json", "only": "photo-newest", "least": ${LANDED:-12}},

 {"what": "score", $HELD, "way": "whole", "last_only": true, "name": "teacher, held out", "out": "$T/teacher-test.json"},
 {"what": "judge", "samples": "$T/test.json", "answers": "$T/teacher-test.json", "out": "$T/teacher-test.judged.json"},
 {"what": "gate", "rule": "landed", "answers": "$T/teacher-test.judged.json", "only": "photo-newest", "least": ${ROOM:-57}},
 {"what": "score", $HELD, "way": "squares", "thoughts": "$T/teacher-test.json", "name": "as it comes, squares, held out", "out": "$T/stock-test.json"},
 {"what": "judge", "samples": "$T/test.json", "answers": "$T/stock-test.json", "out": "$T/stock-test.judged.json"},
 {"what": "gate", "rule": "gap", "answers": "$T/teacher-test.judged.json", "against": "$T/stock-test.judged.json", "only": "photo-newest", "least": ${GAP:-30}},
 {"what": "loss", $HELD, "way": "whole", "states": true, "teacher": "$T/teacher-test.judged.json", "name": "whole pictures", "out": "$T/whole.loss.json"},
 {"what": "loss", $HELD, "way": "squares", "states": true, "teacher": "$T/teacher-test.judged.json", "name": "as it comes, squares", "out": "$T/stock.loss.json"},
 {"what": "gate", "rule": "signal", "answers": "$T/stock.loss.json", "against": "$T/whole.loss.json", "least": ${SIGNAL:-3}, "spares": "$B"},

 {"what": "score", $TRAIN, "way": "whole", "last_only": true, "name": "teacher, lessons", "out": "$T/teacher-train.json"},
 {"what": "judge", "samples": "$T/train.json", "answers": "$T/teacher-train.json", "out": "$T/teacher-train.judged.json"},

 {"what": "train", $TRAIN, $LESSONS, "out": "$A.safetensors"},
 {"what": "judge", "samples": "$T/test.json", "answers": "$A.held-${AT:-150}.json", "out": "$A.held-${AT:-150}.judged.json"},
 {"what": "score", $HELD, "way": "squares", "thoughts": "$T/teacher-test.json", "adapter": "$A.safetensors", "name": "trained on words, squares, held out", "out": "$A.test.json"},
 {"what": "judge", "samples": "$T/test.json", "answers": "$A.test.json", "out": "$A.test.judged.json"},

 {"what": "train", $TRAIN, $LESSONS, "states": true, "spares": "$B", "out": "$B.safetensors"},
 {"what": "judge", "samples": "$T/test.json", "answers": "$B.held-${AT:-150}.json", "out": "$B.held-${AT:-150}.judged.json"},
 {"what": "score", $HELD, "way": "squares", "thoughts": "$T/teacher-test.json", "adapter": "$B.safetensors", "name": "trained on words and states, squares, held out", "out": "$B.test.json"},
 {"what": "judge", "samples": "$T/test.json", "answers": "$B.test.json", "out": "$B.test.judged.json"},

 {"what": "loss", $HELD, "way": "squares", "states": true, "teacher": "$T/teacher-test.judged.json", "adapter": "$A.safetensors", "name": "trained on words, squares", "out": "$A.loss.json"},
 {"what": "loss", $HELD, "way": "squares", "states": true, "teacher": "$T/teacher-test.judged.json", "adapter": "$B.safetensors", "name": "trained on words and states, squares", "out": "$B.loss.json"},
 {"what": "score", $CASES, "way": "whole", "adapter": "$A.safetensors", "name": "trained on words, whole screens, hand-written screens", "out": "$A.cases-whole.json"},
 {"what": "judge", "samples": "$T/cases.json", "answers": "$A.cases-whole.json", "out": "$A.cases-whole.judged.json"},
 {"what": "score", $CASES, "way": "squares", "adapter": "$A.safetensors", "name": "trained on words, squares, hand-written screens", "out": "$A.cases-squares.json"},
 {"what": "judge", "samples": "$T/cases.json", "answers": "$A.cases-squares.json", "out": "$A.cases-squares.judged.json"},
 {"what": "score", $CASES, "way": "squares", "adapter": "$B.safetensors", "name": "trained on words and states, squares, hand-written screens", "out": "$B.cases-squares.json"},
 {"what": "judge", "samples": "$T/cases.json", "answers": "$B.cases-squares.json", "out": "$B.cases-squares.judged.json"},
 {"what": "score", $PAGES, "way": "whole", "last_only": true, "name": "teacher, made-up pages", "out": "$T/teacher-pages.json"},
 {"what": "judge", "samples": "$T/pages.json", "answers": "$T/teacher-pages.json", "out": "$T/teacher-pages.judged.json"},
 {"what": "score", $PAGES, "way": "squares", "thoughts": "$T/teacher-pages.json", "name": "as it comes, squares, made-up pages", "out": "$T/stock-pages.json"},
 {"what": "judge", "samples": "$T/pages.json", "answers": "$T/stock-pages.json", "out": "$T/stock-pages.judged.json"},
 {"what": "score", $PAGES, "way": "squares", "thoughts": "$T/teacher-pages.json", "adapter": "$A.safetensors", "name": "trained on words, squares, made-up pages", "out": "$A.pages.json"},
 {"what": "judge", "samples": "$T/pages.json", "answers": "$A.pages.json", "out": "$A.pages.judged.json"},
 {"what": "score", $TRAIN, "way": "squares", "thoughts": "$T/teacher-train.json", "adapter": "$A.safetensors", "only": "photo-newest", "limit": 40, "name": "trained on words, squares, lessons it trained on", "out": "$A.train.json"},
 {"what": "judge", "samples": "$T/train.json", "answers": "$A.train.json", "out": "$A.train.judged.json"},
 {"what": "score", $CASES, "way": "whole", "adapter": "$B.safetensors", "name": "trained on words and states, whole screens, hand-written screens", "out": "$B.cases-whole.json"},
 {"what": "judge", "samples": "$T/cases.json", "answers": "$B.cases-whole.json", "out": "$B.cases-whole.judged.json"}]
JOBS
    $PY reference/tune.py many --model "$MODEL" --device "$DEVICE" --dtype "$DTYPE" --rank "${RANK:-16}" ${MAX_THOUGHT:+--max-thought "$MAX_THOUGHT"} --jobs $T/jobs.json 2>&1 | grep --line-buffered -v "Loading weights" | tee -a $T/log.txt
    ;;
  learn-v2)
    # Upgraded experiment: dense LoRA across all 310 dense LLM projections (linear_attn + self_attn + shared_expert),
    # exact FP32 strip evaluation (avoiding BF16 merge underflow on small LoRA deltas), free whole-frame logit KL
    # distillation + upper-layer JEPA alignment, and gradient accumulation.
    # Reuses existing baselines and partial teacher-train answers when RESUME=1. Highest-signal evaluations run first.
    T=${OUT:-results/learn}
    [ -n "${RESUME:-}" ] || rm -rf $T
    mkdir -p $T
    C=${CHANGES:-assets/changes}
    [ -f "$T/test.json" ] && [ -f "$T/test.values.safetensors" ] || $REAL export --model "$MODEL" --cases $C/test --out $T/test.json --values 6 --device "$DEVICE" --dtype "$DTYPE"
    [ -f "$T/train.json" ] || $REAL export --model "$MODEL" --cases $C/train --out $T/train.json
    [ -f "$T/cases.json" ] || $REAL export --model "$MODEL" --cases assets/cases --out $T/cases.json
    [ -f "$T/pages.json" ] || $REAL export --model "$MODEL" --cases assets/tune/unseen --out $T/pages.json
    HELD='"samples": "'$T'/test.json", "screens": "'$C'/test"'
    TRAIN='"samples": "'$T'/train.json", "screens": "'$C'/train"'
    CASES='"samples": "'$T'/cases.json", "screens": "assets/cases", "every": 5'
    PAGES='"samples": "'$T'/pages.json", "screens": "assets/tune/unseen"'
    A=$T/${NAME:-adapter-v2}
    cat > $T/jobs-v2.json <<JOBS
[{"what": "check", $HELD, "values": "$T/test.values.safetensors", "least": ${SELF:-0.2}, "pictures": ${PICTURES:-0.20}},
 {"what": "score", $HELD, "way": "whole", "last_only": true, "name": "teacher, held out", "out": "$T/teacher-test.json"},
 {"what": "judge", "samples": "$T/test.json", "answers": "$T/teacher-test.json", "out": "$T/teacher-test.judged.json"},
 {"what": "score", $HELD, "way": "squares", "thoughts": "$T/teacher-test.json", "name": "as it comes, squares, held out", "out": "$T/stock-test.json"},
 {"what": "judge", "samples": "$T/test.json", "answers": "$T/stock-test.json", "out": "$T/stock-test.judged.json"},
 {"what": "loss", $HELD, "way": "whole", "states": true, "teacher": "$T/teacher-test.judged.json", "name": "whole pictures", "out": "$T/whole.loss.json"},
 {"what": "loss", $HELD, "way": "squares", "states": true, "teacher": "$T/teacher-test.judged.json", "name": "as it comes, squares", "out": "$T/stock.loss.json"},

 {"what": "score", $TRAIN, "way": "whole", "last_only": true, "name": "teacher, lessons", "out": "$T/teacher-train.json"},
 {"what": "judge", "samples": "$T/train.json", "answers": "$T/teacher-train.json", "out": "$T/teacher-train.judged.json"},

 {"what": "train", $TRAIN, "teacher": "$T/teacher-train.judged.json", "rate": ${RATE:-0.0003}, "least": ${LEAST:-230}, "passes": ${PASSES:-2}, "accum": ${ACCUM:-4}, "warm": ${WARM:-16}, "kl": ${KL:-0.5}, "states": true, "state_from": ${STATE_FROM:-0.5}, "falls_by": ${FALLS_BY:-200}, "out": "$A.safetensors"},
 {"what": "score", $HELD, "way": "squares", "thoughts": "$T/teacher-test.json", "adapter": "$A.safetensors", "name": "v2 dense lora+kl+jepa, squares, held out", "out": "$A.test.json"},
 {"what": "judge", "samples": "$T/test.json", "answers": "$A.test.json", "out": "$A.test.judged.json"},

 {"what": "score", $CASES, "way": "squares", "adapter": "$A.safetensors", "name": "v2 dense lora+kl+jepa, squares, hand-written screens", "out": "$A.cases-squares.json"},
 {"what": "judge", "samples": "$T/cases.json", "answers": "$A.cases-squares.json", "out": "$A.cases-squares.judged.json"},

 {"what": "score", $CASES, "way": "whole", "adapter": "$A.safetensors", "name": "v2 dense lora+kl+jepa, whole screens, hand-written screens", "out": "$A.cases-whole.json"},
 {"what": "judge", "samples": "$T/cases.json", "answers": "$A.cases-whole.json", "out": "$A.cases-whole.judged.json"},

 {"what": "loss", $HELD, "way": "squares", "states": true, "teacher": "$T/teacher-test.judged.json", "adapter": "$A.safetensors", "name": "v2 dense lora+kl+jepa, squares", "out": "$A.loss.json"},

 {"what": "score", $PAGES, "way": "whole", "last_only": true, "limit": ${PAGES_LIMIT:-20}, "name": "teacher, made-up pages", "out": "$T/teacher-pages.json"},
 {"what": "judge", "samples": "$T/pages.json", "answers": "$T/teacher-pages.json", "out": "$T/teacher-pages.judged.json"},
 {"what": "score", $PAGES, "way": "squares", "thoughts": "$T/teacher-pages.json", "limit": ${PAGES_LIMIT:-20}, "name": "as it comes, squares, made-up pages", "out": "$T/stock-pages.json"},
 {"what": "judge", "samples": "$T/pages.json", "answers": "$T/stock-pages.json", "out": "$T/stock-pages.judged.json"},
 {"what": "score", $PAGES, "way": "squares", "thoughts": "$T/teacher-pages.json", "adapter": "$A.safetensors", "limit": ${PAGES_LIMIT:-20}, "name": "v2 dense lora+kl+jepa, squares, made-up pages", "out": "$A.pages.json"},
 {"what": "judge", "samples": "$T/pages.json", "answers": "$A.pages.json", "out": "$A.pages.judged.json"}]
JOBS
    $PY reference/tune.py many --model "$MODEL" --device "$DEVICE" --dtype "$DTYPE" --rank "${RANK:-16}" ${MAX_THOUGHT:+--max-thought "$MAX_THOUGHT"} --jobs $T/jobs-v2.json 2>&1 | grep --line-buffered -v "Loading weights" | tee -a $T/log-v2.txt
    ;;
  *)
    echo "say which stage: tiny, match, speed, one, behave, regions, play, serve, where, learn or learn-v2"; exit 1
    ;;
esac
