#!/usr/bin/env bash
# On the pod, once: builds the engine for the GPU, sets up the official code beside it, and downloads the model and the
# speech model.
#
#     cd /workspace && tar xzf engine-for-pod.tgz && cd engine && bash pod/setup.sh
#
# Everything is kept under /workspace, the disk that stays when the pod is stopped. The model is 114 GB: give the
# volume 150 GB. SKIP_MODEL=1 leaves the download out, for the first try on a small GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-/workspace/qwen4}
REVISION=$(cat assets/qwen4/REVISION)
# Over SSH the CUDA compiler is installed but not on the path.
export PATH=/usr/local/cuda/bin:$PATH

nvidia-smi --query-gpu=name,memory.total --format=csv
command -v nvcc >/dev/null || { echo "There is no CUDA compiler (nvcc) here. Start the pod from a 'devel' image, such as RunPod's PyTorch one."; exit 1; }

apt-get update -qq && apt-get install -y -qq build-essential pkg-config libssl-dev curl git python3-venv >/dev/null
export CARGO_HOME=/workspace/cargo RUSTUP_HOME=/workspace/rustup
[ -x "$CARGO_HOME/bin/cargo" ] || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
source "$CARGO_HOME/env"
cargo build --release --features cuda

[ -d reference/.venv ] || python3 -m venv reference/.venv
reference/.venv/bin/pip install -q torch==2.16.0 transformers==5.27.1 accelerate safetensors pillow huggingface_hub

# The speech model that turns the microphone's sound into words, 2.2 GB, beside the engine.
read -r STT STT_REVISION < assets/stt/REVISION
reference/.venv/bin/hf download "$STT" model.safetensors "mimi-pytorch-e351c8d8@125.safetensors" --revision "$STT_REVISION" --local-dir assets/stt

if [ -z "${SKIP_MODEL:-}" ]; then
  reference/.venv/bin/hf download Qwen/Qwen4-35B-A3B --revision "$REVISION" --local-dir "$MODEL"
  du -sh "$MODEL"
fi
echo "Ready. Next: bash pod/run.sh tiny"
