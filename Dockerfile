ARG CUDA_VERSION=13.2.1
ARG PYTHON_VERSION=3.12.15
ARG MSHIP_VARIANT=cuda
ARG UID=1000
ARG GID=1000

# =============================================================================
# base — runtime OS + uv + non-root user + env vars.
# =============================================================================
FROM ubuntu:24.04 AS base

ARG CUDA_VERSION
ARG PYTHON_VERSION
ARG MSHIP_VARIANT
ARG UID
ARG GID

RUN apt-get update -y && \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        gcc \
        g++ \
        gnupg \
        libc6-dev \
        libgomp1 \
        libnuma1 \
        tini && \
    rm -rf /var/lib/apt/lists/*

# nvcc/cuobjdump stay in the runtime image because torch, triton and flashinfer
# JIT-compile kernels at model-load time. cuda-cudart is separate from torch's
# bundled copy: vLLM's C extensions hard-reference it by RPATH.
RUN if [ "$MSHIP_VARIANT" = "cuda" ]; then \
    CUDA_VERSION_DASH=$(echo $CUDA_VERSION | cut -d. -f1,2 | tr '.' '-') && \
    CUDA_REPO=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/$([ "$(uname -m)" = aarch64 ] && echo sbsa || echo x86_64) && \
    curl -fsSL "${CUDA_REPO}/3bf863cc.pub" \
        | gpg --dearmor -o /usr/share/keyrings/cuda-keyring.gpg && \
    echo "deb [signed-by=/usr/share/keyrings/cuda-keyring.gpg] ${CUDA_REPO}/ /" \
        > /etc/apt/sources.list.d/cuda.list && \
    apt-get update -y && \
    apt-get install -y --no-install-recommends \
        cuda-cudart-${CUDA_VERSION_DASH} \
        cuda-nvcc-${CUDA_VERSION_DASH} \
        cuda-cuobjdump-${CUDA_VERSION_DASH} \
        libcurand-dev-${CUDA_VERSION_DASH} && \
    apt-get purge -y --auto-remove gnupg && \
    rm -f /etc/apt/sources.list.d/cuda.list /usr/share/keyrings/cuda-keyring.gpg && \
    rm -rf /var/lib/apt/lists/*; \
    fi

# llama.cpp's Vulkan backend loads libvulkan.so.1; Mesa provides the AMD and Intel drivers.
RUN if [ "$MSHIP_VARIANT" = "vulkan" ]; then \
    apt-get update -y && \
    apt-get install -y --no-install-recommends \
        libvulkan1 \
        mesa-vulkan-drivers && \
    rm -rf /var/lib/apt/lists/*; \
    fi

RUN if ! getent group $GID >/dev/null; then groupadd -g $GID modelship; fi && \
    if ! getent passwd $UID >/dev/null; then useradd -m -u $UID -g $GID modelship; \
    else existing=$(getent passwd $UID | cut -d: -f1) && usermod -l modelship -d /home/modelship -m "$existing"; fi

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/
ENV UV_LINK_MODE=copy

WORKDIR /modelship

# Absolute, never ~: a different runtime UID would move it off the environment
# bootstrap built.
ENV MSHIP_HOME=/opt/mship
ENV UV_TOOL_DIR=/opt/uv/tools
ENV UV_TOOL_BIN_DIR=/opt/uv/bin
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
ENV UV_CACHE_DIR=/opt/uv/cache

# One volume holds both: cache/ may be shared between nodes, node-cache/ never.
ENV MSHIP_CACHE_DIR=/data/cache
ENV MSHIP_NODE_CACHE_DIR=/data/node-cache
ENV CUDA_DEVICE_ORDER=PCI_BUS_ID
ENV MSHIP_METRICS=true
ENV MSHIP_LOG_LEVEL=INFO
ENV MSHIP_LOG_FORMAT=text

# On PATH, not just in the entrypoint: KubeRay runs `ray` itself (init container, job submitter).
ENV PATH="${MSHIP_HOME}/envs/${MSHIP_VARIANT}/.venv/bin:${UV_TOOL_BIN_DIR}:$PATH"

RUN mkdir -p /data/cache /data/node-cache /opt/mship /opt/uv && \
    chown -R $UID:$GID /modelship /data /opt/mship /opt/uv

# =============================================================================
# builder — the native install, against local wheels instead of PyPI. Build
# toolchain for wheels compiled from source; not inherited by prod.
# =============================================================================
FROM base AS builder

ARG CUDA_VERSION
ARG PYTHON_VERSION
ARG MSHIP_VARIANT
ARG MSHIP_VERSION
ARG UID
ARG GID

# First, so a missing arg fails in seconds rather than as an opaque `mship==`
# resolution error after the apt layers.
RUN [ -n "${MSHIP_VERSION}" ] || { \
    echo "error: this target needs --build-arg MSHIP_VERSION=<version> and"; \
    echo "       --build-context wheels=<dir>. See docs/development.md."; \
    exit 1; }

RUN if [ "$MSHIP_VARIANT" = "cuda" ]; then \
    apt-get update -y && \
    apt-get install -y --no-install-recommends gnupg && \
    CUDA_REPO=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/$([ "$(uname -m)" = aarch64 ] && echo sbsa || echo x86_64) && \
    curl -fsSL "${CUDA_REPO}/3bf863cc.pub" \
        | gpg --dearmor -o /usr/share/keyrings/cuda-keyring.gpg && \
    echo "deb [signed-by=/usr/share/keyrings/cuda-keyring.gpg] ${CUDA_REPO}/ /" \
        > /etc/apt/sources.list.d/cuda.list && \
    rm -rf /var/lib/apt/lists/*; \
    fi

RUN apt-get update -y && \
    apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git && \
    if [ "$MSHIP_VARIANT" = "cuda" ]; then \
    CUDA_VERSION_DASH=$(echo $CUDA_VERSION | cut -d. -f1,2 | tr '.' '-') && \
    apt-get install -y --no-install-recommends \
        cuda-nvcc-${CUDA_VERSION_DASH} \
        cuda-cuobjdump-${CUDA_VERSION_DASH} \
        libcurand-dev-${CUDA_VERSION_DASH}; \
    fi && \
    rm -rf /var/lib/apt/lists/*

USER modelship

# UV_FIND_LINKS resolves the wheels locally without changing the requirement the
# bootstrapper composes, so the pins fingerprint still records a version.
# --python pins the tool env to the engine's interpreter: one managed CPython.
RUN --mount=type=cache,target=/opt/uv/cache,uid=$UID,gid=$GID \
    --mount=from=wheels,target=/wheels \
    UV_FIND_LINKS=/wheels uv tool install --python ${PYTHON_VERSION} "mship==${MSHIP_VERSION}"

# Installs the base engine env + llama.cpp and records the variant, so `mship deploy`
# takes no variant flag at runtime. No optional loader: a container adds those at start.
RUN --mount=type=cache,target=/opt/uv/cache,uid=$UID,gid=$GID \
    --mount=from=wheels,target=/wheels \
    UV_FIND_LINKS=/wheels mship bootstrap --${MSHIP_VARIANT}

# For the loaders a container installs at start: each loader's environment has the engine too.
RUN --mount=from=wheels,target=/wheels \
    mkdir -p /opt/mship/wheels && cp /wheels/mship_engine-*.whl /opt/mship/wheels/

# =============================================================================
# dev — deps from the lockfile into /.venv and a /.venv-<loader> per loader,
# project never installed. Branches off base, so it needs neither the release wheels nor a version.
# =============================================================================
FROM base AS dev

ARG PYTHON_VERSION
ARG MSHIP_VARIANT
ARG UID
ARG GID

RUN apt-get update -y && \
    apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        redis-server && \
    rm -rf /var/lib/apt/lists/*

ENV UV_PROJECT_ENVIRONMENT=/.venv
ENV VIRTUAL_ENV=/.venv
ENV PATH="/.venv/bin:$PATH"
ENV MSHIP_VARIANT=${MSHIP_VARIANT}

RUN mkdir -p /.venv /.venv-vllm /.venv-diffusers && chown $UID:$GID /.venv /.venv-vllm /.venv-diffusers

USER modelship

RUN --mount=type=cache,target=/opt/uv/cache,uid=$UID,gid=$GID \
    uv python install ${PYTHON_VERSION}
RUN --mount=type=cache,target=/opt/uv/cache,uid=$UID,gid=$GID \
    uv venv

ADD --chown=$UID:$GID ./pyproject.toml pyproject.toml
ADD --chown=$UID:$GID ./README.md README.md
ADD --chown=$UID:$GID ./uv.lock uv.lock
ADD --chown=$UID:$GID ./Makefile Makefile

ADD --chown=$UID:$GID ./bootstrap/mship_bootstrap bootstrap/mship_bootstrap
ADD --chown=$UID:$GID ./scripts/sync_venvs.py scripts/sync_venvs.py

RUN --mount=type=cache,target=/opt/uv/cache,uid=$UID,gid=$GID \
    uv run --no-project --python ${PYTHON_VERSION} python scripts/sync_venvs.py $MSHIP_VARIANT --locked --no-install-project

USER root

ENTRYPOINT ["/modelship/scripts/entrypoint.sh"]

# =============================================================================
# prod — the bootstrapped environment, nothing else. No source tree: modelship
# is installed from the release wheel like any other package.
# =============================================================================
FROM base AS prod

ARG UID
ARG GID

COPY --from=builder --chown=$UID:$GID /opt/uv /opt/uv
COPY --from=builder --chown=$UID:$GID /opt/mship /opt/mship

ADD --chown=$UID:$GID ./scripts scripts
# Example configs, for --config.
ADD --chown=$UID:$GID ./config/examples config/examples

USER root

# scripts/bin/mship drops to the image's user, then runs the bootstrapper's mship:
# `docker run` and `docker exec <container> mship …` both get that user.
ENV PATH="/modelship/scripts/bin:$PATH"

# The loaders MSHIP_EXTRA_LOADERS names are installed when a node starts, onto the node-cache volume so a
# recreated container keeps them, with uv's cache on the same filesystem so uv hardlinks what they share.
ENV MSHIP_EXTRA_LOADERS_DIR=/data/node-cache/envs
ENV UV_FIND_LINKS=/opt/mship/wheels
ENV UV_CACHE_DIR=/data/node-cache/uv-cache
ENV UV_LINK_MODE=hardlink

# Prepends the command, so `docker run <image> start --config …` reaches the
# same CLI as a native install. tini is PID 1: it reaps orphaned processes, and forwards signals.
ENTRYPOINT ["/usr/bin/tini", "--", "mship"]
