# ============================================================
#  WavLM-EEND Dockerfile  (RunPod SSH 지원)
#  Base      : nvidia/cuda:12.6.0-cudnn-devel-ubuntu22.04
#  Python    : 3.12 (cp312)
#  CUDA      : 12.6
#  PyTorch   : 2.6.0
#  torchaudio: 2.6.0
#
#  RunPod 배포:
#    - PUBLIC_KEY 환경변수로 SSH 공개키 자동 주입
#    - TRAIN=1 환경변수 시 학습 자동 시작
#
#  빌드:  docker build -t <user>/wavlm-eend:latest .
#  Push:  docker push <user>/wavlm-eend:latest
# ============================================================

FROM nvidia/cuda:12.6.0-cudnn-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive

# ── 시스템 패키지 + Python 3.12 + SSH ────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa -y \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
        openssh-server \
        curl wget git vim tmux \
        libsndfile1 libsndfile1-dev \
        ffmpeg build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ── SSH 사전 설정 ────────────────────────────────────────────
RUN mkdir -p /var/run/sshd /root/.ssh \
    && chmod 700 /root/.ssh \
    && ssh-keygen -A \
    && echo "PermitRootLogin yes"        >> /etc/ssh/sshd_config \
    && echo "PubkeyAuthentication yes"   >> /etc/ssh/sshd_config \
    && echo "PasswordAuthentication no"  >> /etc/ssh/sshd_config \
    && echo "AuthorizedKeysFile .ssh/authorized_keys" >> /etc/ssh/sshd_config

# ── Python 3.12 기본값 설정 ──────────────────────────────────
RUN update-alternatives --install /usr/bin/python  python  /usr/bin/python3.12 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12

WORKDIR /workspace

RUN pip install --upgrade pip setuptools wheel

# ── PyTorch 2.6.0 + torchaudio (CUDA 12.6) ──────────────────
RUN pip install --no-cache-dir \
    torch==2.6.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu126

# ── requirements.txt ─────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── causal-conv1d v1.6.0 ─────────────────────────────────────
RUN pip install --no-cache-dir --no-deps \
    "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.0/causal_conv1d-1.6.0+cu12torch2.6cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"

# ── mamba-ssm v2.3.0 ─────────────────────────────────────────
RUN pip install --no-cache-dir --no-deps \
    "https://github.com/state-spaces/mamba/releases/download/v2.3.0/mamba_ssm-2.3.0+cu12torch2.6cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"

# ── 설치 검증 (GPU 없는 빌드 환경 → mamba import 제외) ───────
RUN python - <<'EOF'
import sys, torch, torchaudio
print(f"Python  : {sys.version}")
print(f"PyTorch : {torch.__version__}")
print(f"CUDA    : {torch.version.cuda}")
assert torch.__version__.startswith("2.6"), "PyTorch 버전 불일치"
print("OK ✓")
EOF
RUN pip show causal-conv1d mamba-ssm | grep -E "^(Name|Version)"

# ── 소스 코드 복사 ───────────────────────────────────────────
COPY . .

# ── 시작 스크립트를 Dockerfile 안에 직접 작성 ────────────────
#    (COPY 의존 제거 → 반드시 이미지에 포함됨)
RUN cat > /start.sh << 'STARTSCRIPT'
#!/bin/bash
echo "=== WavLM-EEND container starting ==="

# SSH authorized_keys 구성
mkdir -p /root/.ssh && chmod 700 /root/.ssh

if [ -n "${PUBLIC_KEY}" ]; then
    echo "${PUBLIC_KEY}" >> /root/.ssh/authorized_keys
    echo "[SSH] PUBLIC_KEY 등록 완료"
fi
if [ -n "${AUTHORIZED_KEYS}" ]; then
    echo "${AUTHORIZED_KEYS}" >> /root/.ssh/authorized_keys
    echo "[SSH] AUTHORIZED_KEYS 등록 완료"
fi

chmod 600 /root/.ssh/authorized_keys 2>/dev/null || true

# SSH 호스트 키 재생성 + SSHD 실행
ssh-keygen -A
/usr/sbin/sshd -D &
SSHD_PID=$!
echo "[SSH] SSHD 시작 완료 PID=${SSHD_PID} (port 22)"

# 환경 정보
echo ""
echo "=============================="
echo " Python : $(python --version 2>&1)"
echo " Torch  : $(python -c 'import torch; print(torch.__version__)' 2>/dev/null)"
echo " GPU    : $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo 'N/A')"
echo " WORKDIR: /workspace"
echo "=============================="
echo ""

# TRAIN=1 이면 학습 시작, 아니면 SSH 대기
if [ "${TRAIN}" = "1" ]; then
    echo "[INFO] TRAIN=1 → python /workspace/train.py 실행"
    exec python /workspace/train.py
else
    echo "[INFO] SSH 대기 모드"
    wait ${SSHD_PID}
fi
STARTSCRIPT

RUN chmod +x /start.sh

# ── HuggingFace 캐시 ─────────────────────────────────────────
ENV HF_HOME=/workspace/.cache/huggingface
ENV TRANSFORMERS_CACHE=/workspace/.cache/huggingface/transformers

EXPOSE 22 8888

CMD ["/start.sh"]
