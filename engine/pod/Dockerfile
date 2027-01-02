# Auto-booting RunPod H200 (sm_90a) BF16 inference image for `live-vlm`.
#
# Built FROM an official RunPod PyTorch/CUDA base image so host-cached base layers skip
# re-downloading on pod start. Preserves `CMD ["/start.sh"]` (SSH + web terminal) and
# auto-launches `engine` via `/post_start.sh`.
#
# Build (x86_64 Linux, on an H200/Linux builder or via Docker Buildx):
#   docker build --platform=linux/amd64 -f engine/pod/Dockerfile -t <registry>/live-vlm-engine:v1 .

FROM runpod/pytorch:3.1.0-cu1281-torch280-ubuntu2404 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      curl pkg-config libssl-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /src
COPY engine/Cargo.toml engine/Cargo.lock ./engine/
COPY engine/build.rs ./engine/
COPY engine/cuda ./engine/cuda
COPY engine/src ./engine/src
COPY engine/assets/qwen4 ./engine/assets/qwen4

# Target NVIDIA H200 SXM (sm_90a) with exact IEEE BF16 math (no --use_fast_math).
ENV QWEN4_CUDA_ARCH=90a \
    CUDA_COMPUTE_CAP=90
RUN cd engine && cargo build --release --features cuda,server --bin engine --bin merge_pack

# ---------------------------------------------------------------- Runtime image
FROM runpod/pytorch:3.1.0-cu1281-torch280-ubuntu2404

ENV PYTHONUNBUFFERED=1 \
    ENGINE_TOKENIZER_DIR=/opt/live-vlm/assets/qwen4 \
    ENGINE_STT_DIR=/opt/live-vlm/assets/stt \
    ENGINE_MODEL_SRC=/workspace/qwen4-e8-packed \
    ENGINE_HEALTH_PORT=7879 \
    ENGINE_PORT=7878 \
    ENGINE_TRACE_DIR=/tmp/traces \
    ENGINE_IDLE_SHUTDOWN_SECS=900 \
    ENGINE_MAX_LIFETIME_SECS=21600 \
    ENGINE_IDLE_ACTION=terminate \
    ENGINE_BOOT_TIMEOUT_SECS=300 \
    ENGINE_NGRAM_GPU=1 \
    ENGINE_NGRAM_GPU_ASYNC=1 \
    ENGINE_PREWARM=1 \
    ENGINE_FULL_FRAMES=1 \
    ENGINE_MTP_K=3

# Bake static assets (~2.15 GB Kyutai STT + tokenizer) on local container NVMe so STT loads in ~1-2s
# without touching MooseFS network storage. Keep volatile Rust binaries in the final layer (~25 MB).
COPY engine/assets/qwen4 /opt/live-vlm/assets/qwen4
COPY engine/assets/stt /opt/live-vlm/assets/stt
COPY --from=builder /src/engine/target/release/engine /usr/local/bin/engine
COPY --from=builder /src/engine/target/release/merge_pack /usr/local/bin/merge-pack

COPY engine/pod/post_start.sh /post_start.sh
COPY engine/pod/watchdog.sh /opt/live-vlm/watchdog.sh
RUN chmod +x /post_start.sh /opt/live-vlm/watchdog.sh

EXPOSE 7878 7879
# Inherit base image CMD ["/start.sh"] so RunPod SSH + web terminal remain intact.
