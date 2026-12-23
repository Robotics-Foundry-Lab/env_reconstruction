# PC with an NVIDIA GPU (x86_64). CUDA 12.8 is the first release for RTX 50 (Blackwell).
# The CUDA runtime image has the NPP libraries that NVBLOX links to.
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-venv curl ca-certificates xz-utils libglib2.0-0 \
   && rm -rf /var/lib/apt/lists/*

# PlayCanvas splat-transform: PLY -> SOG (compressed for the browser)
ARG NODE_VERSION=22.12.0
RUN curl -fsSL https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.xz \
      | tar -xJ -C /opt && mv /opt/node-v${NODE_VERSION}-linux-x64 /opt/node
ENV PATH=/opt/node/bin:$PATH
RUN npm install -g @playcanvas/splat-transform@3.13.1 && npm cache clean --force

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
# nvblox_torch 0.0.10 needs torch <= 2.9.1 and numpy < 1.27. Installed without its dependencies:
# they include Open3D and others (several GB), used only by its own viewer, see open3d.py below.
RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128 \
 && pip install --no-cache-dir "numpy==1.26.4" scipy "opencv-python-headless<4.12" rosbags pyyaml \
      nvtx matplotlib einops transforms3d imageio \
 && W="nvblox_torch-0.0.10+cu12ubuntu24-py3-none-linux_x86_64.whl" \
 && curl -fsSL -o "/tmp/$W" \
      https://github.com/nvidia-isaac/nvblox/releases/download/v0.0.10/nvblox_torch-0.0.10%2Bcu12ubuntu24-py3-none-linux_x86_64.whl \
 && echo "20a8df1b9412f3d591f39d96998c314fc08fd3e45b4ae5c58e5c1e11c0d6b793  /tmp/$W" | sha256sum -c \
 && pip install --no-cache-dir --no-deps "/tmp/$W" && rm "/tmp/$W"
# nvblox_torch imports open3d at start, but only its viewer uses it: a stand-in is enough
RUN printf '%s\n' 'from types import SimpleNamespace as _N' \
      'geometry = _N(**{k: object for k in ("TriangleMesh", "PointCloud", "LineSet", "VoxelGrid", "Geometry", "AxisAlignedBoundingBox")})' \
      'utility, io, visualization = _N(), _N(), _N(Visualizer=object)' \
      > "$(python -c 'import site; print(site.getsitepackages()[0])')/open3d.py" \
 && python -c "import nvblox_torch.mapper, cv2, scipy, rosbags"

WORKDIR /work
COPY envrec /app/envrec
# GLOG: only errors of NVBLOX, not its hundreds of status lines
ENV PYTHONPATH=/app HOME=/tmp ENVREC_WORK=/work GLOG_minloglevel=2
ENTRYPOINT ["python", "-m", "envrec"]
