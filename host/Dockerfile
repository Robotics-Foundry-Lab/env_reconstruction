# Gaussian splatting pipeline for the PC with the NVIDIA GPU (x86_64). CUDA 12.8 is the first
# release for RTX 50 (Blackwell, sm_120); gsplat is compiled here for RTX 30/40/50.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      colmap python3 python3-venv python3-dev git build-essential ninja-build curl \
      ca-certificates xz-utils libglib2.0-0 \
   && rm -rf /var/lib/apt/lists/*

# PlayCanvas splat-transform: PLY -> SOG (compressed splats for the browser)
ARG NODE_VERSION=22.12.0
RUN curl -fsSL https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.xz \
      | tar -xJ -C /opt && mv /opt/node-v${NODE_VERSION}-linux-x64 /opt/node
ENV PATH=/opt/node/bin:$PATH
RUN npm install -g @playcanvas/splat-transform@3.13.1 && npm cache clean --force

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
 && pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128 \
 && pip install --no-cache-dir numpy scipy opencv-python-headless rosbags pyyaml ninja jaxtyping rich

# Compiled now (takes a while) instead of at the first training run. Should that fail, the PyPI
# package compiles its CUDA code at the first run instead, cached in work/.torch_extensions.
ENV TORCH_CUDA_ARCH_LIST="8.6;8.9;12.0" TORCH_EXTENSIONS_DIR=/work/.torch_extensions
RUN MAX_JOBS=4 pip install --no-cache-dir --no-build-isolation \
      "git+https://github.com/nerfstudio-project/gsplat.git@v1.5.3" \
 || pip install --no-cache-dir gsplat==1.5.3

WORKDIR /work
COPY envrec /app/envrec
ENV PYTHONPATH=/app HOME=/tmp ENVREC_WORK=/work
ENTRYPOINT ["python", "-m", "envrec"]
