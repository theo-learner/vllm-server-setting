FROM nvidia/cuda:13.0.0-devel-ubuntu24.04

RUN apt-get update && apt-get install -y \
    python3-venv python3-pip git curl wget \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /vllm-env
ENV PATH="/vllm-env/bin:$PATH"

RUN /vllm-env/bin/pip install --upgrade pip setuptools wheel

# v0.20.0: default wheel이 cu130 (PyTorch 2.11.0 + CUDA 13.0.2)
# Qwen3.5/3.6 MoE architecture 지원 (v0.17.0+에서 추가됨)
RUN /vllm-env/bin/pip install "vllm==0.20.0" \
    --extra-index-url https://download.pytorch.org/whl/cu130

# Qwen3.6 vision/멀티모달
RUN /vllm-env/bin/pip install pillow huggingface-hub

WORKDIR /workspace
CMD ["bash"]
