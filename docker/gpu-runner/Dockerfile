# syntax=docker/dockerfile:1
# SPDX-License-Identifier: GPL-3.0-or-later
# Prebuilt RunPod image for Orrastra GPU jobs.
#
#   --target orrunfx    ghcr.io/arcnytecreations/orrun-fx-gpu-runner   sims, renders, the app's GPU tests
#
# A pod goes from "started" to "running the job" in a minute or two instead of installing
# everything at boot. The image holds only third-party, open-source software; Orrastra itself is checked out by each job.
# Built and pushed by .github/workflows/gpu-image.yml.

ARG CUDA_VERSION=12.8.1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128

# ---- base: CUDA runtime, system packages, GitHub runner, Blender, empty venv (shared)
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04 AS base

ARG BLENDER_SERIES=5.3
ENV DEBIAN_FRONTEND=noninteractive \
    RUNNER_ALLOW_RUNASROOT=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH=/opt/venv/bin:$PATH \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

# System packages: runner, Qt (offscreen), Blender runtime libs, headless GL, compilers for the odd
# small extension a job builds.
RUN apt-get -o Acquire::Retries=5 update -qq && apt-get -o Acquire::Retries=5 install -y -qq --no-install-recommends \
      curl ca-certificates git tar xz-utils jq python3 python3-venv python3-pip python3-dev build-essential \
      libegl1 libgl1 libopengl0 libxkbcommon0 libfontconfig1 libfreetype6 libdbus-1-3 \
      libglib2.0-0t64 libxcb-cursor0 libxi6 libxrender1 libxxf86vm1 libxfixes3 libsm6 libice6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# GitHub Actions runner (latest at build time; the images are rebuilt weekly to stay current). The version comes from
# where the "latest" page leads: api.github.com refuses nameless requests from busy addresses (403, rate limit).
WORKDIR /actions-runner
RUN ver=$(curl -fsSLI --retry 5 -o /dev/null -w '%{url_effective}' https://github.com/actions/runner/releases/latest | sed -n 's|.*/tag/v||p') \
    && { [ -n "$ver" ] || { echo "no version in the latest runner release's address" >&2; exit 1; }; } \
    && curl -fsSL --retry 5 "https://github.com/actions/runner/releases/download/v${ver}/actions-runner-linux-x64-${ver}.tar.gz" | tar xz \
    && ./bin/installdependencies.sh >/dev/null \
    && rm -rf /var/lib/apt/lists/*

# Blender (latest patch of the series) for Cycles renders.
RUN ver=$(curl -fsSL --retry 5 "https://download.blender.org/release/Blender${BLENDER_SERIES}/" \
          | grep -o "blender-${BLENDER_SERIES}\.[0-9]*-linux-x64\.tar\.xz" | sort -uV | tail -n1) \
    && curl -fsSL --retry 5 "https://download.blender.org/release/Blender${BLENDER_SERIES}/${ver}" | tar -xJ -C /opt \
    && ln -s /opt/blender-${BLENDER_SERIES}*/blender /usr/local/bin/blender \
    && blender --version | head -n1

RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install -q -U pip setuptools wheel

WORKDIR /

# ---- orrunfx: Orrastra's runtime and dev dependencies
FROM base AS orrunfx
COPY pyproject.toml /tmp/req/orrunfx.toml
RUN /opt/venv/bin/python - <<'PY' > /tmp/req/req.txt
import tomllib
o = tomllib.load(open("/tmp/req/orrunfx.toml", "rb"))["project"]
print("\n".join(sorted(set(o["dependencies"] + o["optional-dependencies"]["dev"]))))
PY
RUN cat /tmp/req/req.txt \
    && /opt/venv/bin/pip install -q --no-cache-dir -r /tmp/req/req.txt \
    && rm -rf /tmp/req \
    && /opt/venv/bin/python -c "import slangpy, pxr; print('slangpy', slangpy.__version__)"
