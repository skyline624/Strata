# syntax=docker/dockerfile:1.7
FROM ghcr.io/astral-sh/uv:0.12.17 AS uv

# --- Base commune : ffmpeg, compilateur C (Triton compile ses lanceurs à l'exécution), uv et Python 3.12 ------
FROM ubuntu:24.04 AS base
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates ffmpeg gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /uvx /usr/local/bin/
# Python géré par uv, hors du dossier personnel : lisible par l'utilisateur studio, partagé avec TRELLIS.2.
ENV UV_PYTHON=3.12.14 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy
RUN uv python install 3.12.14

# --- TRELLIS.2 : environnement séparé (torch 2.8 cu128, flash-attn), extensions CUDA compilées pour sm_86 -----
# Mêmes révisions épinglées que l'installation Linux : le script d'installation est la seule source.
FROM nvidia/cuda:12.9.1-devel-ubuntu24.04 AS trellis2
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /uvx /usr/local/bin/
COPY --from=base /opt/python /opt/python
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy
ARG TRELLIS2_MAX_JOBS=32
COPY scripts/installer_trellis2.sh /tmp/installer_trellis2.sh
# Sources et roue supprimées une fois les extensions installées ; le code de TRELLIS.2 (et o-voxel) reste.
RUN --mount=type=cache,target=/root/.cache/uv \
    sed -i 's/\r$//' /tmp/installer_trellis2.sh \
    && STUDIO_SEQUENCES_RACINE=/opt/trellis2 TRELLIS2_SANS_PLAFOND=1 TRELLIS2_SANS_GPU=1 \
       TRELLIS2_UV_CACHE=/root/.cache/uv TRELLIS2_MAX_JOBS=${TRELLIS2_MAX_JOBS} \
       bash /tmp/installer_trellis2.sh \
    && rm -rf /opt/trellis2/runtime/moteurs/sources /opt/trellis2/runtime/moteurs/roues /tmp/installer_trellis2.sh

# --- Écoute : environnement séparé (torch 2.8 cu128, demucs, madmom, essentia, transformers), sans compilation CUDA --
# Mêmes versions épinglées que l'installation Linux : le script d'installation et scripts/ecoute/exigences.txt.
FROM base AS ecoute
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
COPY scripts/installer_ecoute.sh /tmp/ecoute/installer_ecoute.sh
COPY scripts/ecoute/exigences.txt /tmp/ecoute/ecoute/exigences.txt
# Sources de madmom supprimées une fois compilé ; le code de MSST (Mel-RoFormer) reste.
RUN --mount=type=cache,target=/root/.cache/uv \
    sed -i 's/\r$//' /tmp/ecoute/installer_ecoute.sh /tmp/ecoute/ecoute/exigences.txt \
    && STUDIO_SEQUENCES_RACINE=/opt/ecoute ECOUTE_SANS_PLAFOND=1 ECOUTE_SANS_GPU=1 ECOUTE_UV_CACHE=/root/.cache/uv \
       bash /tmp/ecoute/installer_ecoute.sh \
    && rm -rf /opt/ecoute/runtime/moteurs/sources /tmp/ecoute

# --- Blender : maquettes rendues sur le processeur (module maquette) ------------------------------------------
# Étage léger, indépendant de `base` : le télécharger ne recompile pas TRELLIS.2.
FROM ubuntu:24.04 AS blender
ARG DEBIAN_FRONTEND=noninteractive
ARG BLENDER_VERSION=5.2.2
ARG BLENDER_SHA256=84098912789dc450e95697c4184fb8a90acbe5111c2ba4aede3fecb57806a168
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl xz-utils \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL -o /tmp/blender.tar.xz \
       "https://download.blender.org/release/Blender${BLENDER_VERSION%.*}/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
    && echo "${BLENDER_SHA256}  /tmp/blender.tar.xz" | sha256sum -c - \
    && mkdir -p /opt/blender \
    && tar -xJf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 \
    && rm /tmp/blender.tar.xz

FROM scratch AS artifacts
COPY --from=base /opt/python /python
COPY --from=trellis2 /opt/trellis2 /trellis2
COPY --from=ecoute /opt/ecoute /ecoute
COPY --from=blender /opt/blender /blender
