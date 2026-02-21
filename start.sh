#!/bin/bash
# ============================================================
#  RunPod 컨테이너 시작 스크립트
#  - SSH 서버 설정 (PUBLIC_KEY 환경변수에서 키 주입)
#  - 이후 bash 세션 유지 (SSH 접속 대기)
# ============================================================
set -e

echo "=== WavLM-EEND container starting ==="

# ── SSH authorized_keys 설정 ────────────────────────────────
mkdir -p /root/.ssh
chmod 700 /root/.ssh

# RunPod 이 주입하는 PUBLIC_KEY 환경변수로 authorized_keys 구성
if [ -n "${PUBLIC_KEY}" ]; then
    echo "${PUBLIC_KEY}" >> /root/.ssh/authorized_keys
    echo "[SSH] PUBLIC_KEY 등록 완료"
fi
# 추가 공개키 환경변수 (커스텀)
if [ -n "${AUTHORIZED_KEYS}" ]; then
    echo "${AUTHORIZED_KEYS}" >> /root/.ssh/authorized_keys
    echo "[SSH] AUTHORIZED_KEYS 등록 완료"
fi

chmod 600 /root/.ssh/authorized_keys 2>/dev/null || true

# ── SSH 서버 설정 ────────────────────────────────────────────
# 호스트 키 생성 (없을 경우)
ssh-keygen -A

# root 로그인 허용 설정
cat > /etc/ssh/sshd_config.d/runpod.conf <<'SSHCFG'
PermitRootLogin yes
PubkeyAuthentication yes
AuthorizedKeysFile .ssh/authorized_keys
PasswordAuthentication no
X11Forwarding no
PrintMotd no
AcceptEnv LANG LC_*
Subsystem sftp /usr/lib/openssh/sftp-server
SSHCFG

# ── SSH 데몬 시작 ────────────────────────────────────────────
service ssh start || /usr/sbin/sshd
echo "[SSH] SSHD 시작 완료 (port 22)"

# ── 환경 정보 출력 ───────────────────────────────────────────
echo ""
echo "============================================"
echo " Python : $(python --version 2>&1)"
echo " PyTorch: $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'N/A')"
echo " CUDA   : $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo 'No GPU found')"
echo " WORKDIR: /workspace"
echo "============================================"
echo ""
echo "[INFO] SSH 접속 준비 완료. 컨테이너 실행 중..."

# ── 컨테이너 유지 (종료 방지) ─────────────────────────────
# TRAIN=1 환경변수가 있으면 학습 자동 시작
if [ "${TRAIN}" = "1" ]; then
    echo "[INFO] TRAIN=1 감지 → python train.py 실행"
    exec python /workspace/train.py "$@"
else
    echo "[INFO] 대기 모드 (SSH 접속 후 수동 실행)"
    # tail -f /dev/null 로 컨테이너 alive 유지
    exec tail -f /dev/null
fi
