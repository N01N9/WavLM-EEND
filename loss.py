"""
================================================
 유사 화자 절대 방어형 EEND - 손실 함수 모음
================================================
Total Loss = L_pit + λ_arc * L_arcface + λ_ortho * L_ortho

구성:
  1. L_pit      : Permutation-Invariant Training Loss (기본 다이어리제이션)
  2. L_arcface  : Sub-center ArcFace Loss (유사 화자 마진 확보)
  3. L_ortho    : Orthogonal Attractor Loss (화자 중심 벡터 90도 분리 강제)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import permutations
from typing import Optional, Tuple


# ─────────────────────────────────────────────────────────────────
# 1. PIT Loss (Permutation-Invariant Training)
# ─────────────────────────────────────────────────────────────────

class PITLoss(nn.Module):
    """
    화자 레이블의 순서 불변성을 처리하는 PIT Loss.

    모든 화자 순열(Permutation) 중 BCE Loss 가 최소인 순열을 선택하여
    그 Loss 를 역전파합니다. EEND 의 핵심 학습 손실입니다.

    Args:
        speaker_loss_weight: 화자 수 예측 손실의 가중치
    """

    def __init__(self, speaker_loss_weight: float = 1.0):
        super().__init__()
        self.speaker_loss_weight = speaker_loss_weight
        self.bce = nn.BCEWithLogitsLoss(reduction="mean")

    def _pit_bce(
        self,
        logits: torch.Tensor,   # (T, S)  — 단일 샘플
        labels: torch.Tensor,   # (T, S)
    ) -> torch.Tensor:
        """
        최적 순열의 BCE Loss 를 반환합니다.
        S! 순열 탐색 (S ≤ 8 권장; 8! = 40320 으로 CPU에서도 감당 가능)
        """
        T, S = logits.shape
        min_loss = None

        for perm in permutations(range(S)):
            perm_labels = labels[:, list(perm)]   # (T, S)
            loss = F.binary_cross_entropy_with_logits(
                logits, perm_labels, reduction="mean"
            )
            if min_loss is None or loss < min_loss:
                min_loss = loss

        return min_loss

    def forward(
        self,
        doa_logits: torch.Tensor,    # (B, T, S)
        doa_labels: torch.Tensor,    # (B, T, S)  0/1 binary
        exist_logits: torch.Tensor,  # (B, S+1)
        num_speakers: torch.Tensor,  # (B,)  실제 화자 수 (정수)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            pit_loss      : 다이어리제이션 PIT BCE Loss
            spk_cnt_loss  : 화자 수 예측 Cross-Entropy Loss
        """
        B, T, S = doa_logits.shape

        # ── 1. PIT Loss ───────────────────────────────────────────
        pit_loss = torch.stack([
            self._pit_bce(doa_logits[b], doa_labels[b])
            for b in range(B)
        ]).mean()

        # ── 2. 화자 수 예측 Loss ──────────────────────────────────
        # exist_logits: (B, S+1)  →  argmax 로 화자 수 분류
        spk_cnt_loss = F.cross_entropy(exist_logits, num_speakers.long())

        total = pit_loss + self.speaker_loss_weight * spk_cnt_loss
        return total, pit_loss, spk_cnt_loss


# ─────────────────────────────────────────────────────────────────
# 2. Sub-center ArcFace Loss (유사 화자 마진 확보)
# ─────────────────────────────────────────────────────────────────

class SubCenterArcFaceLoss(nn.Module):
    """
    ArcFace (Additive Angular Margin) 의 Sub-center 변형.

    일반 ArcFace 의 한계:
      - 노이즈나 비전형적 발화가 단 하나의 클래스 중심 벡터를 오염

    Sub-center ArcFace 의 해결:
      - 각 화자마다 K 개의 보조 중심 벡터(sub-center)를 두고
        가장 가까운 중심까지의 각도만 마진 패널티 부여
      - 노이즈 발화는 보조 중심에 할당 → 주 중심 오염 방지

    참고: Deng et al., "Sub-center ArcFace", ECCV 2020

    Args:
        in_features   : 임베딩 차원
        num_classes   : 전체 화자 클래스 수 (학습 데이터 기준)
        sub_centers   : 화자당 보조 중심 수 (K), 기본 3
        scale (s)     : 코사인 유사도 스케일 팩터 (논문 권장: 64)
        margin (m)    : 각도 마진 (라디안, 기본 0.5 ≈ 28.6°)
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        sub_centers: int = 3,
        scale: float = 64.0,
        margin: float = 0.5,
    ):
        super().__init__()
        self.in_features  = in_features
        self.num_classes  = num_classes
        self.sub_centers  = sub_centers
        self.scale        = scale
        self.margin       = margin

        # 가중치: (num_classes, sub_centers, in_features)
        self.weight = nn.Parameter(
            torch.FloatTensor(num_classes, sub_centers, in_features)
        )
        nn.init.xavier_uniform_(self.weight)

        # 각도 마진 상수
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th    = math.cos(math.pi - margin)   # cos(π - m)
        self.mm    = math.sin(math.pi - margin) * margin

    def forward(
        self,
        features: torch.Tensor,   # (B, in_features)  화자 임베딩
        labels: torch.Tensor,     # (B,)               정수 레이블
    ) -> torch.Tensor:
        # ── 정규화 ────────────────────────────────────────────────
        # features: (B, F)
        # weight  : (C, K, F) → (C*K, F)
        normed_feat   = F.normalize(features, dim=1)            # (B, F)
        normed_weight = F.normalize(
            self.weight.view(-1, self.in_features), dim=1
        )   # (C*K, F)

        # ── 코사인 유사도 → 서브센터 중 최대값 선택 ──────────────
        cosine_all = normed_feat @ normed_weight.T               # (B, C*K)
        cosine_all = cosine_all.view(-1, self.num_classes, self.sub_centers)
        cosine, _  = cosine_all.max(dim=2)                       # (B, C)

        # ── ArcFace 마진 적용 ────────────────────────────────────
        sine   = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=1e-6))
        # cos(θ + m) = cos θ · cos m - sin θ · sin m
        phi    = cosine * self.cos_m - sine * self.sin_m

        # 각도 > π - m 이면 마진 적용 불필요 (수치 안정성)
        phi    = torch.where(cosine > self.th, phi, cosine - self.mm)

        # target label 에 해당하는 위치만 마진 적용
        one_hot = F.one_hot(labels.long(), num_classes=self.num_classes).float()
        output  = one_hot * phi + (1.0 - one_hot) * cosine

        # ── 스케일 & Cross-Entropy ────────────────────────────────
        output = output * self.scale
        return F.cross_entropy(output, labels.long())


# ─────────────────────────────────────────────────────────────────
# 3. Orthogonal Attractor Loss (화자 중심 벡터 직교 강제)
# ─────────────────────────────────────────────────────────────────

class OrthogonalAttractorLoss(nn.Module):
    """
    EDA 가 생성한 화자 어트랙터 벡터들이 서로 직교(90°)하도록
    강제하는 정규화 손실.

    수식:
        L_ortho = Σ_{i≠j} |aᵢ · aⱼ| / (||aᵢ|| · ||aⱼ||)
                = Σ_{i≠j} |cos(aᵢ, aⱼ)|

    완벽 직교 시 코사인 유사도 = 0 → Loss = 0
    벡터가 겹칠수록 Loss 증가 → 모델이 멀어지는 방향으로 학습

    Args:
        only_active: True 이면 실제 활성 화자 어트랙터만 포함
    """

    def __init__(self, only_active: bool = True):
        super().__init__()
        self.only_active = only_active

    def forward(
        self,
        attractors: torch.Tensor,        # (B, S, dim)
        num_speakers: Optional[torch.Tensor] = None,  # (B,) 활성 화자 수
    ) -> torch.Tensor:
        B, S, dim = attractors.shape

        # 정규화
        normed = F.normalize(attractors, dim=-1)  # (B, S, dim)

        total_loss = torch.tensor(0.0, device=attractors.device)
        count = 0

        for b in range(B):
            if self.only_active and num_speakers is not None:
                n = int(num_speakers[b].item())
                a = normed[b, :n, :]           # (n, dim)
            else:
                a = normed[b]                   # (S, dim)

            n = a.shape[0]
            if n < 2:
                continue

            # 그람 행렬: (n, n)  — 코사인 유사도 행렬
            gram = a @ a.T  # (n, n)

            # 대각선(자기 자신과의 유사도 = 1) 제외
            mask = ~torch.eye(n, dtype=torch.bool, device=gram.device)
            ortho_loss = gram[mask].abs().mean()

            total_loss = total_loss + ortho_loss
            count += 1

        return total_loss / max(count, 1)


# ─────────────────────────────────────────────────────────────────
# 4. 통합 손실 함수
# ─────────────────────────────────────────────────────────────────

class EENDTotalLoss(nn.Module):
    """
    최종 손실: L_total = L_pit + λ_arc * L_arcface + λ_ortho * L_ortho

    사용 예시:
        criterion = EENDTotalLoss(
            num_speaker_classes=500,
            feature_dim=256,
            lambda_arcface=0.1,
            lambda_ortho=0.05,
        )
        loss, info = criterion(
            doa_logits, doa_labels,
            exist_logits, num_speakers,
            attractors,
            speaker_embeddings, speaker_ids,
        )
    """

    def __init__(
        self,
        num_speaker_classes: int,
        feature_dim: int = 256,
        sub_centers: int = 3,
        arcface_scale: float = 64.0,
        arcface_margin: float = 0.5,
        lambda_arcface: float = 0.1,
        lambda_ortho: float = 0.05,
        speaker_loss_weight: float = 1.0,
    ):
        super().__init__()
        self.lambda_arcface = lambda_arcface
        self.lambda_ortho   = lambda_ortho

        self.pit_loss    = PITLoss(speaker_loss_weight=speaker_loss_weight)
        self.arcface     = SubCenterArcFaceLoss(
            in_features=feature_dim,
            num_classes=num_speaker_classes,
            sub_centers=sub_centers,
            scale=arcface_scale,
            margin=arcface_margin,
        )
        self.ortho_loss  = OrthogonalAttractorLoss(only_active=True)

    def forward(
        self,
        # PIT 관련
        doa_logits: torch.Tensor,     # (B, T, S)
        doa_labels: torch.Tensor,     # (B, T, S)
        exist_logits: torch.Tensor,   # (B, S+1)
        num_speakers: torch.Tensor,   # (B,)
        # Ortho 관련
        attractors: torch.Tensor,     # (B, S, dim)
        # ArcFace 관련 (Optional: 화자 ID가 있을 때만)
        speaker_embeddings: Optional[torch.Tensor] = None,  # (N, dim)
        speaker_ids: Optional[torch.Tensor] = None,         # (N,)
    ) -> Tuple[torch.Tensor, dict]:

        # ── PIT Loss ──────────────────────────────────────────────
        pit_total, pit, spk_cnt = self.pit_loss(
            doa_logits, doa_labels, exist_logits, num_speakers
        )

        # ── Orthogonal Loss ───────────────────────────────────────
        ortho = self.ortho_loss(attractors, num_speakers)

        # ── ArcFace Loss (화자 ID 레이블이 있을 때) ───────────────
        if speaker_embeddings is not None and speaker_ids is not None:
            arc = self.arcface(speaker_embeddings, speaker_ids)
        else:
            arc = torch.tensor(0.0, device=doa_logits.device)

        # ── 총 손실 ───────────────────────────────────────────────
        total = pit_total + self.lambda_arcface * arc + self.lambda_ortho * ortho

        info = {
            "loss_total"   : total.item(),
            "loss_pit"     : pit.item(),
            "loss_spk_cnt" : spk_cnt.item(),
            "loss_arcface" : arc.item(),
            "loss_ortho"   : ortho.item(),
        }

        return total, info


# ─────────────────────────────────────────────────────────────────
# 간단한 동작 확인
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    B, T, S, DIM = 2, 100, 4, 256

    criterion = EENDTotalLoss(
        num_speaker_classes=200,
        feature_dim=DIM,
        lambda_arcface=0.1,
        lambda_ortho=0.05,
    ).to(device)

    doa_logits   = torch.randn(B, T, S, device=device)
    doa_labels   = (torch.rand(B, T, S) > 0.5).float().to(device)
    exist_logits = torch.randn(B, S + 1, device=device)
    num_speakers = torch.tensor([3, 2], device=device)
    attractors   = torch.randn(B, S, DIM, device=device)
    spk_embs     = torch.randn(B, DIM, device=device)
    spk_ids      = torch.tensor([0, 1], device=device)

    loss, info = criterion(
        doa_logits, doa_labels, exist_logits, num_speakers,
        attractors, spk_embs, spk_ids,
    )

    print(f"[Loss Test] Total Loss: {loss.item():.4f}")
    for k, v in info.items():
        print(f"  {k}: {v:.4f}")
    print("[Loss Test] 성공 ✓")
