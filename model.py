"""
================================================
 유사 화자 절대 방어형 EEND - 전체 모델 아키텍처
================================================
LoRA-Enhanced Multi-Scale Mamba-Conformer EEND

구성:
  1. Front-end  : WavLM-Large (LoRA 파인튜닝) + Weighted Layer Sum + F0 융합
  2. Local       : Multi-scale Conformer (커널 3/7/11/15 병렬 Conv)
  3. Global      : Mamba 블록 (선형 복잡도 장기 문맥)
  4. Separation  : Orthogonal EDA Attractor

16GB VRAM 최적화 포인트:
  - WavLM 가중치 완전 동결 (Freeze)
  - LoRA rank=8 로 파라미터 최소화
  - gradient_checkpointing 지원
  - 입력 청크 분할 처리 지원
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WavLMModel, WavLMConfig
from typing import Optional, Tuple, List


# ─────────────────────────────────────────────────────────────────
# 1. LoRA 모듈
# ─────────────────────────────────────────────────────────────────

class LoRALinear(nn.Module):
    """
    Linear 레이어에 LoRA(Low-Rank Adaptation)를 주입하는 래퍼.
    원본 가중치(W)는 동결하고, 저랭크 행렬 A·B 만 학습한다.
    출력: W·x + (B·A·x) * scale
    """

    def __init__(
        self,
        original_linear: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
    ):
        super().__init__()
        in_features  = original_linear.in_features
        out_features = original_linear.out_features

        # 원본 가중치 동결
        self.weight = original_linear.weight
        self.bias   = original_linear.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

        # LoRA 저랭크 행렬
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.scale  = alpha / rank

        # 초기화: A는 Kaiming, B는 0 (초기 ΔW = 0)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return base_out + lora_out


def inject_lora_to_wavlm(model: WavLMModel, rank: int = 8, alpha: float = 16.0):
    """
    WavLM 의 모든 Attention Q/K/V/Out projection 에 LoRA 를 주입한다.
    나머지 파라미터는 모두 동결 상태를 유지한다.
    """
    # 먼저 전체 동결
    for param in model.parameters():
        param.requires_grad_(False)

    replaced = 0
    for layer in model.encoder.layers:
        attn = layer.attention

        # Q, K, V, Out 프로젝션 교체
        for proj_name in ["q_proj", "k_proj", "v_proj", "out_proj"]:
            original = getattr(attn, proj_name)
            if isinstance(original, nn.Linear):
                setattr(attn, proj_name, LoRALinear(original, rank=rank, alpha=alpha))
                replaced += 1

    print(f"[LoRA] {replaced}개의 Attention 프로젝션에 LoRA 주입 완료 (rank={rank})")
    return model


# ─────────────────────────────────────────────────────────────────
# 2. WavLM Front-end (Weighted Layer Sum + F0 Fusion)
# ─────────────────────────────────────────────────────────────────

class WavLMFrontend(nn.Module):
    """
    WavLM-Large 백본 위에:
      - LoRA 어댑터 주입
      - 레이어별 가중합 (하위/중간 레이어 강조)
      - F0 피처 융합 (Concat → Linear)

    출력 shape: (B, T, output_dim)
    """

    def __init__(
        self,
        wavlm_model_name: str = "microsoft/wavlm-large",
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        output_dim: int = 256,
        f0_dim: int = 1,            # F0 입력 채널 수
        use_f0: bool = True,
        gradient_checkpointing: bool = True,
    ):
        super().__init__()
        self.use_f0 = use_f0

        # ── WavLM 로드 및 LoRA 주입 ──────────────────────────────
        print(f"[WavLM] '{wavlm_model_name}' 모델 로딩 중...")
        self.wavlm = WavLMModel.from_pretrained(
            wavlm_model_name,
            output_hidden_states=True,    # 모든 레이어 hidden state 반환
        )
        self.wavlm = inject_lora_to_wavlm(self.wavlm, rank=lora_rank, alpha=lora_alpha)

        if gradient_checkpointing:
            self.wavlm.gradient_checkpointing_enable()

        # WavLM-Large hidden size = 1024
        wavlm_hidden = self.wavlm.config.hidden_size  # 1024
        num_layers   = self.wavlm.config.num_hidden_layers  # 24

        # ── Weighted Layer Sum ────────────────────────────────────
        # 학습 가능한 가중치 (softmax 정규화)
        # 하위/중간 레이어(음향 질감)에 더 높은 초기값 부여
        init_weights = torch.ones(num_layers + 1)  # +1 for embedding layer
        # 레이어 인덱스 0~11 에 1.5 배 초기 가중치 (하위 레이어 강조)
        init_weights[:12] = 1.5
        self.layer_weights = nn.Parameter(init_weights)

        # ── F0 입력 프로젝션 ─────────────────────────────────────
        if use_f0:
            # F0 시계열을 WavLM feature 길이에 맞게 보간 후 concat
            fused_dim = wavlm_hidden + f0_dim
        else:
            fused_dim = wavlm_hidden

        # ── 출력 프로젝션 ─────────────────────────────────────────
        self.output_proj = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, output_dim),
            nn.GELU(),
        )

    def forward(
        self,
        waveform: torch.Tensor,           # (B, T_samples)  raw waveform
        attention_mask: Optional[torch.Tensor] = None,
        f0_feature: Optional[torch.Tensor] = None,  # (B, T_frames, f0_dim)
    ) -> torch.Tensor:
        """
        Returns:
            out : (B, T_frames, output_dim)
        """
        # ── WavLM Forward ───────────────────────────────────────
        outputs = self.wavlm(
            input_values=waveform,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        # hidden_states: tuple of (B, T, 1024), length = num_layers + 1
        hidden_states = outputs.hidden_states  # (24+1) tensors

        # ── Weighted Layer Sum ───────────────────────────────────
        # shape: (num_layers+1, B, T, 1024)
        stacked = torch.stack(hidden_states, dim=0)
        # softmax 로 가중치 정규화
        weights = F.softmax(self.layer_weights, dim=0)  # (num_layers+1,)
        # 가중합: (B, T, 1024)
        weighted = (stacked * weights[:, None, None, None]).sum(dim=0)

        # ── F0 Fusion ────────────────────────────────────────────
        if self.use_f0 and f0_feature is not None:
            # f0_feature: (B, T_f0, f0_dim) → WavLM 길이 T_frames 에 보간
            T_frames = weighted.shape[1]
            f0 = f0_feature.permute(0, 2, 1)          # (B, f0_dim, T_f0)
            f0 = F.interpolate(f0, size=T_frames, mode="linear", align_corners=False)
            f0 = f0.permute(0, 2, 1)                  # (B, T_frames, f0_dim)
            weighted = torch.cat([weighted, f0], dim=-1)

        # ── Output Projection ────────────────────────────────────
        out = self.output_proj(weighted)  # (B, T_frames, output_dim)
        return out


# ─────────────────────────────────────────────────────────────────
# 3. Multi-scale Conformer Block (Local Feature)
# ─────────────────────────────────────────────────────────────────

class MultiScaleConvModule(nn.Module):
    """
    다중 커널 크기의 Depthwise Conv 를 병렬로 배치하여
    다양한 시간 해상도의 국소 패턴을 동시에 포착합니다.
    kernels: (3, 7, 11, 15)
    """

    def __init__(self, dim: int, kernels: List[int] = [3, 7, 11, 15]):
        super().__init__()
        assert dim % len(kernels) == 0, "dim 은 kernel 수의 배수여야 합니다."
        self.sub_dim = dim // len(kernels)

        # 각 커널 크기별 Depthwise → Pointwise Conv 브랜치
        self.branches = nn.ModuleList([
            nn.Sequential(
                # 채널 분배: dim → sub_dim
                nn.Conv1d(dim, self.sub_dim, kernel_size=1),
                nn.SiLU(),
                # Depthwise Conv (각 채널 독립)
                nn.Conv1d(
                    self.sub_dim, self.sub_dim,
                    kernel_size=k,
                    padding=k // 2,
                    groups=self.sub_dim,
                ),
                nn.BatchNorm1d(self.sub_dim),
                nn.SiLU(),
            )
            for k in kernels
        ])

        # 브랜치 출력 결합 → 원래 차원 복원
        self.merge = nn.Linear(dim, dim)  # 병렬 concat → 원래 dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, dim)
        """
        x_t = x.permute(0, 2, 1)  # (B, dim, T) for Conv1d

        branch_outs = [branch(x_t) for branch in self.branches]
        # (B, dim, T) 로 concat
        merged = torch.cat(branch_outs, dim=1)       # (B, dim, T)
        merged = merged.permute(0, 2, 1)             # (B, T, dim)
        return self.merge(merged)


class ConformerBlock(nn.Module):
    """
    표준 Conformer 블록 위에 Multi-scale Conv Module 을 탑재한 변형.
    구조: FFN → MHSA → Multi-scale Conv → FFN + Residual
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        ffn_expansion: int = 4,
        conv_kernels: List[int] = [3, 7, 11, 15],
        dropout: float = 0.1,
    ):
        super().__init__()

        # Feed-Forward 1 (pre-FFN, Macaron style)
        self.ffn1 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * ffn_expansion),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_expansion, dim),
            nn.Dropout(dropout),
        )

        # Multi-Head Self-Attention
        self.norm_attn = nn.LayerNorm(dim)
        self.attn      = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads,
            dropout=dropout, batch_first=True,
        )
        self.attn_drop = nn.Dropout(dropout)

        # Multi-scale Convolution Module
        self.norm_conv = nn.LayerNorm(dim)
        self.conv_mod  = MultiScaleConvModule(dim=dim, kernels=conv_kernels)
        self.conv_drop = nn.Dropout(dropout)

        # Feed-Forward 2 (post-FFN)
        self.ffn2 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * ffn_expansion),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_expansion, dim),
            nn.Dropout(dropout),
        )

        self.final_norm = nn.LayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x: (B, T, dim)"""
        # Macaron FFN (half-step)
        x = x + 0.5 * self.ffn1(x)

        # MHSA
        x_norm = self.norm_attn(x)
        attn_out, _ = self.attn(
            x_norm, x_norm, x_norm,
            key_padding_mask=src_key_padding_mask,
        )
        x = x + self.attn_drop(attn_out)

        # Multi-scale Conv
        x = x + self.conv_drop(self.conv_mod(self.norm_conv(x)))

        # Post FFN (half-step)
        x = x + 0.5 * self.ffn2(x)

        return self.final_norm(x)


# ─────────────────────────────────────────────────────────────────
# 4. Mamba 블록 (Global Context)
#    주의: mamba_ssm 패키지가 필요합니다.
#    설치: pip install mamba-ssm (CUDA 필수)
#    없을 경우 경량 GRU 를 폴백으로 사용합니다.
# ─────────────────────────────────────────────────────────────────

try:
    from mamba_ssm import Mamba

    class MambaBlock(nn.Module):
        """Mamba SSM 블록 (선형 복잡도 장기 문맥 모델링)"""

        def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
            super().__init__()
            self.norm  = nn.LayerNorm(dim)
            self.mamba = Mamba(
                d_model=dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """x: (B, T, dim)"""
            return x + self.mamba(self.norm(x))

    MAMBA_AVAILABLE = True
    print("[Mamba] mamba_ssm 패키지 로드 성공 ✓")

except ImportError:

    class MambaBlock(nn.Module):  # type: ignore[no-redef]
        """
        mamba_ssm 미설치 시 GRU 폴백.
        GRU는 양방향으로 실행하여 전역 문맥을 최대한 포착.
        """

        def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.gru  = nn.GRU(
                input_size=dim,
                hidden_size=dim // 2,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=0.1,
            )
            self.proj = nn.Linear(dim, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.gru(self.norm(x))
            return x + self.proj(out)

    MAMBA_AVAILABLE = False
    print("[Mamba] mamba_ssm 미설치 → BiGRU 폴백 모드로 실행")


# ─────────────────────────────────────────────────────────────────
# 5. Orthogonal EDA (Encoder-Decoder Attractor)
# ─────────────────────────────────────────────────────────────────

class OrthogonalEDA(nn.Module):
    """
    EDA (Encoder-Decoder Attractor) 변형:
      - LSTM 인코더로 어트랙터 시퀀스 생성
      - 각 어트랙터가 하나의 화자 중심 벡터
      - 직교 손실(Orthogonal Loss)로 화자 간 중심 벡터 분리 강제

    Returns:
        attractors : (B, max_speakers, dim)     화자 중심 벡터
        exist_logits: (B, max_speakers + 1)     화자 수 예측 로짓
        doa_logits  : (B, T, max_speakers)      프레임별 화자 활성 로짓
    """

    def __init__(
        self,
        input_dim: int,
        attractor_dim: int = 256,
        max_speakers: int = 8,
        num_lstm_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.max_speakers  = max_speakers
        self.attractor_dim = attractor_dim

        # 인코더: 입력 시퀀스 → context hidden
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=attractor_dim,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.enc_proj = nn.Linear(attractor_dim * 2, attractor_dim)

        # 디코더: 학습 가능한 쿼리로 어트랙터 생성 (고정 쿼리 방식)
        # 쿼리: (1, max_speakers+1, attractor_dim)  +1 은 "없음" 신호
        self.attractor_queries = nn.Parameter(
            torch.randn(1, max_speakers + 1, attractor_dim) * 0.02
        )

        self.decoder = nn.TransformerDecoder(
            decoder_layer=nn.TransformerDecoderLayer(
                d_model=attractor_dim,
                nhead=4,
                dim_feedforward=attractor_dim * 2,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            ),
            num_layers=2,
        )

        # 화자 존재 여부 분류 헤드 (각 어트랙터가 유효한 화자인지)
        self.exist_head = nn.Linear(attractor_dim, 1)

        # 프레임-어트랙터 유사도 → 발화 활성 로짓
        # 내적 후 learnable temperature 스케일
        self.log_temp = nn.Parameter(torch.tensor(0.0))  # exp(0) = 1.0

    def forward(
        self,
        x: torch.Tensor,  # (B, T, input_dim)
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        B, T, _ = x.shape

        # ── 인코더 ──────────────────────────────────────────────
        enc_out, _ = self.encoder(x)           # (B, T, 2*attractor_dim)
        memory     = self.enc_proj(enc_out)    # (B, T, attractor_dim)

        # ── 어트랙터 디코더 ──────────────────────────────────────
        queries = self.attractor_queries.expand(B, -1, -1)  # (B, max_spk+1, dim)
        attractors_all = self.decoder(
            tgt=queries,
            memory=memory,
            memory_key_padding_mask=src_key_padding_mask,
        )  # (B, max_spk+1, attractor_dim)

        # max_speakers 개: 실제 화자 어트랙터
        attractors   = attractors_all[:, :self.max_speakers, :]   # (B, S, dim)
        # 마지막 1개: 종료(EOS) 신호
        eos_attractor = attractors_all[:, self.max_speakers:, :]   # (B, 1, dim)

        # ── 화자 수 예측 ─────────────────────────────────────────
        exist_logits = self.exist_head(attractors_all).squeeze(-1)  # (B, S+1)

        # ── 프레임별 화자 활성 (내적 유사도) ──────────────────────
        # attractors: (B, S, dim) → (B, dim, S)
        temp = self.log_temp.exp()
        # memory: (B, T, dim)
        doa_logits = torch.bmm(memory, attractors.permute(0, 2, 1)) * temp
        # doa_logits: (B, T, S)

        return attractors, exist_logits, doa_logits


# ─────────────────────────────────────────────────────────────────
# 6. 전체 통합 모델
# ─────────────────────────────────────────────────────────────────

class WavLMEENDModel(nn.Module):
    """
    LoRA-Enhanced Multi-Scale Mamba-Conformer EEND
    ================================================
    Pipeline:
      1. WavLMFrontend  : WavLM-Large + LoRA + Weighted Sum + F0 Fusion
      2. ConformerBlocks: Multi-scale Local Feature Modeling
      3. MambaBlocks    : Long-range Global Context
      4. OrthogonalEDA  : Speaker Attractor + Diarization Output

    Args:
        wavlm_model_name: HuggingFace 모델 이름
        feature_dim     : 중간 표현 차원 (256 권장)
        num_conformer   : Conformer 레이어 수
        num_mamba       : Mamba 레이어 수
        max_speakers    : 최대 화자 수
        lora_rank       : LoRA 랭크 (메모리 절감용)
        use_f0          : F0 피처 융합 여부
        f0_dim          : F0 입력 차원
    """

    def __init__(
        self,
        wavlm_model_name: str = "microsoft/wavlm-large",
        feature_dim: int = 256,
        num_conformer: int = 4,
        num_mamba: int = 4,
        max_speakers: int = 8,
        num_attn_heads: int = 4,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        use_f0: bool = True,
        f0_dim: int = 1,
        dropout: float = 0.1,
        gradient_checkpointing: bool = True,
    ):
        super().__init__()

        # ── 1. Front-end ─────────────────────────────────────────
        self.frontend = WavLMFrontend(
            wavlm_model_name=wavlm_model_name,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            output_dim=feature_dim,
            f0_dim=f0_dim,
            use_f0=use_f0,
            gradient_checkpointing=gradient_checkpointing,
        )

        # ── 2. Multi-scale Conformer (Local) ─────────────────────
        self.conformer_blocks = nn.ModuleList([
            ConformerBlock(
                dim=feature_dim,
                num_heads=num_attn_heads,
                conv_kernels=[3, 7, 11, 15],
                dropout=dropout,
            )
            for _ in range(num_conformer)
        ])

        # ── 3. Mamba Blocks (Global) ─────────────────────────────
        self.mamba_blocks = nn.ModuleList([
            MambaBlock(dim=feature_dim)
            for _ in range(num_mamba)
        ])

        # ── 4. Orthogonal EDA ────────────────────────────────────
        self.eda = OrthogonalEDA(
            input_dim=feature_dim,
            attractor_dim=feature_dim,
            max_speakers=max_speakers,
            dropout=dropout,
        )

    def forward(
        self,
        waveform: torch.Tensor,                       # (B, T_samples)
        attention_mask: Optional[torch.Tensor] = None,
        f0_feature: Optional[torch.Tensor] = None,    # (B, T_frames, f0_dim)
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Returns dict:
            attractors   : (B, max_speakers, feature_dim)
            exist_logits : (B, max_speakers + 1)
            doa_logits   : (B, T_frames, max_speakers)
        """
        # ── Front-end ──────────────────────────────────────────────
        x = self.frontend(waveform, attention_mask, f0_feature)
        # x: (B, T_frames, feature_dim)

        # ── Conformer ─────────────────────────────────────────────
        for block in self.conformer_blocks:
            x = block(x, src_key_padding_mask=src_key_padding_mask)

        # ── Mamba ──────────────────────────────────────────────────
        for block in self.mamba_blocks:
            x = block(x)

        # ── EDA ────────────────────────────────────────────────────
        attractors, exist_logits, doa_logits = self.eda(
            x, src_key_padding_mask=src_key_padding_mask
        )

        return {
            "attractors"   : attractors,    # (B, S, dim)
            "exist_logits" : exist_logits,  # (B, S+1)
            "doa_logits"   : doa_logits,    # (B, T, S)
        }

    def trainable_parameters(self):
        """LoRA + 비동결 파라미터만 반환 (최적화기 등록용)"""
        return [p for p in self.parameters() if p.requires_grad]

    def count_parameters(self):
        total    = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen   = total - trainable
        print(f"[Model] 전체 파라미터 : {total:,}")
        print(f"[Model] 학습 파라미터 : {trainable:,}  ({100*trainable/total:.2f}%)")
        print(f"[Model] 동결 파라미터 : {frozen:,}  ({100*frozen/total:.2f}%)")
        return trainable


# ─────────────────────────────────────────────────────────────────
# 간단한 동작 확인 (직접 실행 시)
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Test] 사용 디바이스: {device}")

    model = WavLMEENDModel(
        wavlm_model_name="microsoft/wavlm-large",
        feature_dim=256,
        num_conformer=4,
        num_mamba=4,
        max_speakers=8,
        lora_rank=8,
        use_f0=True,
        f0_dim=1,
    ).to(device)

    model.count_parameters()

    # 더미 입력 (1초 오디오 @ 16kHz)
    B, T_samples = 2, 16000
    T_frames = 49  # WavLM stride ~ 320 samples → 50fps

    waveform    = torch.randn(B, T_samples, device=device)
    f0_feature  = torch.randn(B, T_frames, 1, device=device)

    with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
        outputs = model(waveform, f0_feature=f0_feature)

    print(f"[Test] attractors  : {outputs['attractors'].shape}")
    print(f"[Test] exist_logits: {outputs['exist_logits'].shape}")
    print(f"[Test] doa_logits  : {outputs['doa_logits'].shape}")
    print("[Test] 순전파 성공 ✓")
