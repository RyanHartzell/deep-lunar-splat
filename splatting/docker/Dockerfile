# deep-lunar-splat: labeler + splatting in one CUDA image (torch cu130 wheels, gsplat JIT-compiled on first use).
#
#   docker compose -f splatting/docker/compose.yaml build
#   docker compose -f splatting/docker/compose.yaml run --rm splat prepare <clip> data/splats/<name>
#
# Image size is ~12 GB (CUDA devel toolchain for gsplat's JIT build + torch). The base tag must match the CUDA
# major/minor torch was built for (cu130 -> 13.0.x); see https://hub.docker.com/r/nvidia/cuda/tags.
ARG CUDA_IMAGE=nvidia/cuda:13.0.1-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    # Turing (2070) .. Blackwell; trim to your GPU to shorten the first-run kernel build
    TORCH_CUDA_ARCH_LIST="7.5;8.6;8.9;12.0" \
    MAX_JOBS=4 \
    # gsplat's compiled kernels and HF checkpoints live in mounted volumes, so they survive container restarts
    TORCH_EXTENSIONS_DIR=/cache/torch_extensions \
    HF_HOME=/cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libgl1 libglib2.0-0 git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /workspace
COPY pyproject.toml uv.lock ./
RUN uv python install 3.14 && uv sync --frozen --extra splat --no-install-project

# the repo itself is bind-mounted at /workspace at run time (see compose.yaml), so code edits need no rebuild
ENTRYPOINT ["python", "-m", "splatting"]
CMD ["--help"]
