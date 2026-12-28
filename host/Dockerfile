# PC with an NVIDIA GPU (x86_64). CUDA 12.8 is the first release for RTX 50 (Blackwell).
# The CUDA runtime image has the NPP libraries that NVBLOX links to.
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-venv curl ca-certificates libglib2.0-0 \
   && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
# nvblox_torch 0.0.10 needs torch <= 2.9.1 and numpy < 1.27. Installed without its dependencies:
# they include Open3D and others (several GB), used only by its own viewer, see open3d.py below.
RUN pip install --no-cache-dir torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128 \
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

# The models that find and name the objects (SAM 3, Qwen3-VL in 4 bit);
# the models are downloaded on the first run
RUN pip install --no-cache-dir "transformers==5.9.0" "bitsandbytes==0.51.0" "accelerate==1.16.0" \
      pillow "numpy==1.26.4" \
 && python -c "import torchvision, bitsandbytes; from transformers import Sam3Model, Sam3Processor, \
Qwen3VLForConditionalGeneration"

# FoundationStereo (stereo.py): runs from its ONNX file. 1.23 works with the CUDA 12 of torch 2.9
RUN pip install --no-cache-dir "onnxruntime-gpu==1.23.2" "numpy==1.26.4" \
 && python -c "import onnxruntime as o; o.preload_dlls(); assert 'CUDAExecutionProvider' in o.get_available_providers()"

# Boxer (boxer.py): only the network itself, it needs nothing else. BOXER License, see /opt/boxer/LICENSE
RUN mkdir /opt/boxer && curl -fsSL \
      https://codeload.github.com/facebookresearch/boxer/tar.gz/3fd6a70594a923dbf72d6b7585a0c05ac34b7019 \
      | tar xz -C /opt/boxer --strip-components=1 --wildcards '*/boxernet' '*/utils' '*/LICENSE*' '*/NOTICE' \
 && cd /opt/boxer && python -c "from boxernet.boxernet import BoxerNet"

WORKDIR /work
COPY envrec /app/envrec
# GLOG: only errors of NVBLOX, not its hundreds of status lines
ENV PYTHONPATH=/app HOME=/tmp ENVREC_WORK=/work GLOG_minloglevel=2 HF_HOME=/work/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
ENTRYPOINT ["python", "-m", "envrec"]
