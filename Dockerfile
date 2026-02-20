# ============================================================
#  WavLM-EEND Dockerfile
#  Base      : nvidia/cuda:12.6-cudnn-devel-ubuntu22.04
#  Python    : 3.12 (cp312)
#  CUDA      : 12.6
#  PyTorch   : 2.6.0  ← pip 으로 직접 설치
#  torchaudio: 2.6.0
#
#  Mamba 의존성 설치 흐름:
#    1. causal-conv1d v1.6.0  (cu12 + torch2.6 + cp312 + cxx11abiFALSE)
#    2. mamba-ssm    v2.3.0   (cu12 + torch2.6 + cp312 + cxx11abiFALSE)
#
#  빌드:
#    docker build -t wavlm-eend .
#  실행:
#    docker run --gpus all --rm -it wavlm-eend
# ============================================================

FROM nvidia/cuda:12.6.0-cudnn-devel-ubuntu22.04

# ── 빌드 인자 ───────────────────────────────────────────────
ARG DEBIAN_FRONTEND=noninteractive

# ── 시스템 패키지 + Python 3.12 ──────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa -y \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-dev \
        python3.12-distutils \
        python3-pip \
        git \
        curl \
        wget \
        libsndfile1 \
        libsndfile1-dev \
        ffmpeg \
        build-essential \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ── Python 3.12 를 기본 python / pip 으로 설정 ───────────────
RUN update-alternatives --install /usr/bin/python  python  /usr/bin/python3.12 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12

# ── 작업 디렉터리 ────────────────────────────────────────────
WORKDIR /workspace

# ── pip 업그레이드 ───────────────────────────────────────────
RUN pip install --upgrade pip setuptools wheel

# ── PyTorch 2.6.0 + torchaudio 2.6.0 (CUDA 12.4) ────────────
RUN pip install --no-cache-dir \
    torch==2.6.0 \
    torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu126

# ── requirements.txt 로 일반 패키지 설치 ─────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── causal-conv1d v1.6.0 ─────────────────────────────────────
# cu12 + torch2.6 + cxx11abiFALSE + cp312 공식 pre-built wheel
RUN pip install --no-cache-dir --no-deps \
    "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.0/causal_conv1d-1.6.0+cu12torch2.6cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"

# ── mamba-ssm v2.3.0 ─────────────────────────────────────────
# cu12 + torch2.6 + cxx11abiFALSE + cp312 — causal-conv1d 와 동일한 ABI 기반
RUN pip install --no-cache-dir --no-deps \
    "https://github.com/state-spaces/mamba/releases/download/v2.3.0/mamba_ssm-2.3.0+cu12torch2.6cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"

# ── 설치 검증 ────────────────────────────────────────────────
RUN python - <<'EOF'
import torch, torchaudio, causal_conv1d, mamba_ssm
print(f"Python       : {__import__('sys').version}")
print(f"PyTorch      : {torch.__version__}")
print(f"torchaudio   : {torchaudio.__version__}")
print(f"CUDA         : {torch.version.cuda}")
print(f"causal-conv1d: {causal_conv1d.__version__}")
print(f"mamba-ssm    : {mamba_ssm.__version__}")
assert torch.__version__.startswith("2.6"), "PyTorch 버전 불일치"
print("All OK ✓")
EOF

# ── 소스 코드 복사 ───────────────────────────────────────────
COPY . .

# ── HuggingFace 캐시 디렉터리 (모델 자동 다운로드 경로) ──────
ENV HF_HOME=/workspace/.cache/huggingface
ENV TRANSFORMERS_CACHE=/workspace/.cache/huggingface/transformers

# ── 기본 실행 ────────────────────────────────────────────────
CMD ["python", "train.py"]
