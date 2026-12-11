# ct_laboratory study-pipeline image: NVIDIA CUDA + PyTorch + ct_laboratory (compiled projectors) + CT-CLIP code.
#   docker build -f docker/Dockerfile -t tivnanmatt/ct-laboratory:pipeline .
#   docker run --gpus all -e HF_TOKEN=... -v /path/inputs:/app/inputs -v /path/outputs:/app/outputs \
#          tivnanmatt/ct-laboratory:pipeline ctlab pipeline run /app/configs/ctrate_staticct.yml
# /app/inputs   shared one-time files (preconditioner, model checkpoint, downloaded cases)  - `ctlab pipeline precompute` fills it
# /app/outputs  results: <case>/metrics.json, <case>/<arm>/dicom, <case>/<arm>/sinogram.npy, summary/
FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel
# ct_laboratory version (ct_laboratory/_version.py); `make docker` passes it and tags the image <image>:<version>
ARG CTLAB_VERSION=unknown
LABEL org.opencontainers.image.title="ct_laboratory" org.opencontainers.image.version="${CTLAB_VERSION}"
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential rsync openssh-client openssh-server && rm -rf /var/lib/apt/lists/*
RUN pip install numpy scipy pandas pyyaml nibabel pydicom huggingface_hub lpips einops beartype ema_pytorch accelerate \
        "transformers>=4.40,<5" "vector-quantize-pytorch==1.1.2" opencv-python-headless ftfy regex tqdm pillow
# CT-CLIP model code (not pip-installable as used here); the checkpoint is fetched at run time into /app/inputs
RUN git clone https://github.com/ibrahimethemhamamci/CT-CLIP.git /opt/CT-CLIP && git -C /opt/CT-CLIP checkout a2a155c
ENV CTCLIP_REPO=/opt/CT-CLIP
RUN pip install xraydb matplotlib scikit-learn
# Generative reconstruction: MAISI v2 code (NV-Generate-CTMR, Apache 2.0, pinned); weights are fetched at run time (NVIDIA licence, not redistributed here)
RUN pip install "monai==1.6.2" scikit-image fire tensorboard && \
    git clone https://github.com/NVIDIA-Medtech/NV-Generate-CTMR.git /opt/NV-Generate-CTMR && git -C /opt/NV-Generate-CTMR checkout f6362e4d0bc572e387f35b522369f0f15b27dade
ENV MAISI_REPO=/opt/NV-Generate-CTMR
# ct_laboratory: compile the CUDA projectors for RTX 30/40/50-class and RTX PRO 6000 (Blackwell) GPUs
COPY . /opt/ct_laboratory
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0"
RUN cd /opt/ct_laboratory && pip install -e . && python -c "import ct_laboratory._C, ct_laboratory as c; print('ct_laboratory', c.__version__)"
# Monte Carlo scatter (ct_laboratory.physics.xray.scatter.monte_carlo): spectrum model, and MC-GPU (FDA, public domain) with the history-log patch.
# The fixed-ring MC-GPU source is not in this repository: place it in third_party/mcgpu/ before building; without it the image builds as before.
RUN apt-get update && apt-get install -y --no-install-recommends zlib1g-dev && rm -rf /var/lib/apt/lists/* && pip install spekpy
RUN if [ -f /opt/ct_laboratory/third_party/mcgpu/MC-GPU_v1.3.cu ]; then cp -r /opt/ct_laboratory/third_party/mcgpu /opt/mcgpu && \
        python /opt/ct_laboratory/ct_laboratory/physics/xray/scatter/monte_carlo/mcgpu_patch.py /opt/mcgpu --build --arch=80,86,89,90,120; fi
ENV MCGPU_HOME=/opt/mcgpu
# pre-fetch the small public weights (LPIPS AlexNet, text encoder) so runs need the network only for gated CT-RATE files
RUN python -c "import lpips; lpips.LPIPS(net='alex')" && \
    python -c "from transformers import BertTokenizer, BertModel; n='microsoft/BiomedVLP-CXR-BERT-specialized'; BertTokenizer.from_pretrained(n, do_lower_case=True); BertModel.from_pretrained(n)"
RUN mkdir -p /app/inputs /app/outputs /app/configs && cp /opt/ct_laboratory/docker/*.yml /app/configs/
WORKDIR /app
ENTRYPOINT ["/opt/ct_laboratory/docker/entrypoint.sh"]
CMD ["ctlab", "pipeline", "run", "/app/configs/ctrate_staticct.yml"]
