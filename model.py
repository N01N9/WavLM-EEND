"""
================================================
 유사 화자 절대 방어형 EEND - 개선형 모델 아키텍처 v2
================================================
LoRA-Enhanced Multi-Scale Dual-Path Mamba-Conformer EEND

개선 요약 (vs v1):
  1. Front-end  : Weighted Layer Sum → Dynamic Layer Attention Fusion
                  (scalar 가중합 → query 기반 동적 레이어 선택)
  2. LoRA       : Attention Q/K/V/Out → FFN intermediate에도 확장
  3. Local      : 단순 concat → Dynamic Scale Attention (scale 간 상호작용)
  4. Global     : Mamba/GRU → Dual-Path (Intra-chunk + Inter-chunk) Mamba
                  (긴 녹음 DER 대폭 감소)
  5. EDA        : Variational noise + learnable temperature 유지

16GB VRAM 최적화:
  - WavLM 완전 동결 + LoRA rank=8
  - gradient_checkpointing 지원
  - Dual-Path chunk 단위 분할로 메모리 선형화
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WavLMModel
from typing import Optional, Tuple, List


# ─────────────────────────────────────────────────────────────────
# 1. LoRA 모듈 (FFN 확장 포함)
# ─────────────────────────────────────────────────────────────────

class LoRALinear(nn.Module):
    """
    Linear 레이어에 LoRA 주입.
    출력: W·x + scale * (B·A·x)
    원본 W는 동결, A·B 만 학습.
    """
    def __init__(self, original_linear: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        in_f  = original_linear.in_features
        out_f = original_linear.out_features

        self.weight = original_linear.weight
        self.bias   = original_linear.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

        self.lora_A = nn.Parameter(torch.empty(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        self.scale  = alpha / rank
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (F.linear(x, self.weight, self.bias) +
                F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale)


def inject_lora_to_wavlm(model: WavLMModel, rank: int = 8, alpha: float = 16.0,
                          inject_ffn: bool = True):
    """
    WavLM Attention Q/K/V/Out + FFN intermediate 에 LoRA 주입.
    inject_ffn=True 로 설정하면 FFN 공간에서도 화자 판별 학습 가능.
    """
    for param in model.parameters():
        param.requires_grad_(False)

    replaced = 0
    for layer in model.encoder.layers:
        # Attention projections
        for proj_name in ["q_proj", "k_proj", "v_proj", "out_proj"]:
            orig = getattr(layer.attention, proj_name, None)
            if isinstance(orig, nn.Linear):
                setattr(layer.attention, proj_name,
                        LoRALinear(orig, rank=rank, alpha=alpha))
                replaced += 1

        # FFN intermediate (feed_forward.intermediate_dense)
        if inject_ffn:
            ff = getattr(layer, "feed_forward", None)
            if ff is not None:
                for attr in ["intermediate_dense", "output_dense"]:
                    orig = getattr(ff, attr, None)
                    if isinstance(orig, nn.Linear):
                        setattr(ff, attr, LoRALinear(orig, rank=rank, alpha=alpha))
                        replaced += 1

    print(f"[LoRA] {replaced}개 프로젝션에 LoRA 주입 (rank={rank}, FFN={inject_ffn})")
    return model


# ─────────────────────────────────────────────────────────────────
# 2. Dynamic Layer Attention Fusion (v1 Weighted Sum 대체)
# ─────────────────────────────────────────────────────────────────

class DynamicLayerFusion(nn.Module):
    """
    WavLM 레이어 출력을 **query 기반 attention** 으로 동적 융합.

    v1 문제: scalar softmax 가중합 → 레이어 간 상호작용 없음,
              프레임 위치/내용과 무관하게 동일 가중치 적용.

    개선:
      - 각 프레임 x 레이어 조합에 대해 attention score 계산
      - Gated: 시간 프레임별로 레이어 선택 가중치를 다르게 부여
      - 연산: (B, T, L, D) → attention pool → (B, T, D)

    Args:
        num_layers : WavLM 레이어 수 + 1 (embedding 포함)
        hidden_dim : WavLM hidden size (1024)
        query_dim  : 내부 attention 쿼리 차원 (기본 64, 경량)
    """

    def __init__(self, num_layers: int, hidden_dim: int, query_dim: int = 64):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

        # 프레임-level 쿼리 생성기: D → query_dim
        self.query_proj = nn.Linear(hidden_dim, query_dim, bias=False)
        # 레이어-level 키: (L, query_dim) — 각 레이어마다 고유한 키 벡터
        self.layer_keys = nn.Parameter(torch.randn(num_layers, query_dim) * 0.02)
        # Gating: 각 레이어별 게이트 (시그모이드로 0~1 사이)
        self.gate_proj  = nn.Linear(hidden_dim, num_layers)

        self.scale = query_dim ** -0.5

    def forward(self, hidden_states: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        """
        hidden_states: tuple of (B, T, D), length = num_layers

        Returns:
            fused: (B, T, D)
        """
        # (L, B, T, D) → (B, T, L, D)
        stacked = torch.stack(hidden_states, dim=0)          # (L, B, T, D)
        stacked = stacked.permute(1, 2, 0, 3)                # (B, T, L, D)

        B, T, L, D = stacked.shape

        # ── Query: 마지막 레이어의 표현으로 프레임별 쿼리 생성 ──
        # (B, T, D) → (B, T, query_dim)
        last_layer = hidden_states[-1]                        # (B, T, D)
        q = self.query_proj(last_layer)                      # (B, T, query_dim)

        # ── Attention Score: q vs layer_keys ──────────────────
        # (B, T, query_dim) × (query_dim, L) → (B, T, L)
        attn_score = torch.einsum("btq, lq -> btl", q, self.layer_keys) * self.scale

        # ── Gating: 프레임별 레이어 게이트 (내용 기반) ───────
        gate = torch.sigmoid(self.gate_proj(last_layer))     # (B, T, L)

        # ── 최종 가중치: attention + gate 결합 ───────────────
        weights = F.softmax(attn_score, dim=-1) * gate       # (B, T, L)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)

        # ── 가중합 ────────────────────────────────────────────
        # (B, T, L, 1) * (B, T, L, D) → (B, T, D)
        fused = (weights.unsqueeze(-1) * stacked).sum(dim=2) # (B, T, D)
        return fused


# ─────────────────────────────────────────────────────────────────
# 3. WavLM Front-end (Dynamic Layer Fusion + F0 Fusion)
# ─────────────────────────────────────────────────────────────────

class WavLMFrontend(nn.Module):
    """
    WavLM-Large 백본 위에:
      - LoRA 어댑터 주입 (Attention + FFN)
      - Dynamic Layer Attention Fusion (v1 Weighted Sum 대체)
      - F0 피처 융합

    출력 shape: (B, T, output_dim)
    """

    def __init__(
        self,
        wavlm_model_name: str = "microsoft/wavlm-large",
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        output_dim: int = 256,
        f0_dim: int = 1,
        use_f0: bool = True,
        gradient_checkpointing: bool = True,
        inject_ffn_lora: bool = True,
    ):
        super().__init__()
        self.use_f0 = use_f0

        print(f"[WavLM] '{wavlm_model_name}' 로딩 중...")
        self.wavlm = WavLMModel.from_pretrained(
            wavlm_model_name, output_hidden_states=True
        )
        self.wavlm = inject_lora_to_wavlm(
            self.wavlm, rank=lora_rank, alpha=lora_alpha, inject_ffn=inject_ffn_lora
        )
        if gradient_checkpointing:
            self.wavlm.gradient_checkpointing_enable()

        wavlm_hidden = self.wavlm.config.hidden_size        # 1024
        num_layers   = self.wavlm.config.num_hidden_layers  # 24

        # ── Dynamic Layer Fusion (v1 → v2) ───────────────────────
        self.layer_fusion = DynamicLayerFusion(
            num_layers=num_layers + 1,   # +1 for embedding layer
            hidden_dim=wavlm_hidden,
            query_dim=64,
        )

        fused_dim = wavlm_hidden + f0_dim if use_f0 else wavlm_hidden

        self.output_proj = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, output_dim),
            nn.GELU(),
        )

    def forward(
        self,
        waveform: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        f0_feature: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.wavlm(
            input_values=waveform,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden_states = outputs.hidden_states  # tuple of (B, T, 1024)

        # ── Dynamic Layer Fusion ─────────────────────────────────
        x = self.layer_fusion(hidden_states)   # (B, T, 1024)

        # ── F0 Fusion ────────────────────────────────────────────
        if self.use_f0 and f0_feature is not None:
            T = x.shape[1]
            f0 = F.interpolate(
                f0_feature.permute(0, 2, 1), size=T, mode="linear", align_corners=False
            ).permute(0, 2, 1)
            x = torch.cat([x, f0], dim=-1)

        return self.output_proj(x)  # (B, T, output_dim)


# ─────────────────────────────────────────────────────────────────
# 4. Multi-Scale Conformer (Dynamic Scale Attention)
# ─────────────────────────────────────────────────────────────────

class DynamicMultiScaleConv(nn.Module):
    """
    다중 커널 Conv 브랜치 출력을 **scale-wise attention** 으로 가중합.

    v1 문제: 단순 concat → scale 간 상호작용 없음, dynamic selection 부재.

    개선:
      - 각 scale 출력에 대해 attention score 계산
      - 프레임별로 scale 중요도를 다르게 선택 (동적)
    """

    def __init__(self, dim: int, kernels: List[int] = [3, 7, 11, 15]):
        super().__init__()
        self.num_scales = len(kernels)
        self.sub_dim    = dim // self.num_scales

        # scale 별 브랜치 (Depthwise + Pointwise)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(dim, self.sub_dim, kernel_size=1),
                nn.SiLU(),
                nn.Conv1d(
                    self.sub_dim, self.sub_dim,
                    kernel_size=k, padding=k // 2,
                    groups=self.sub_dim,
                ),
                nn.BatchNorm1d(self.sub_dim),
                nn.SiLU(),
                nn.Conv1d(self.sub_dim, dim, kernel_size=1),  # → full dim per scale
            )
            for k in kernels
        ])

        # Scale attention: 프레임별 scale 가중치
        # 입력 dim → num_scales (softmax)
        self.scale_attn = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Linear(dim // 4, self.num_scales),
        )

        self.merge = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, dim)"""
        x_t = x.permute(0, 2, 1)  # (B, dim, T)

        # 각 scale 브랜치 출력: list of (B, dim, T)
        branch_outs = [b(x_t) for b in self.branches]    # each (B, dim, T)

        # (B, num_scales, dim, T)
        stacked = torch.stack(branch_outs, dim=1)         # (B, K, dim, T)
        stacked = stacked.permute(0, 3, 1, 2)             # (B, T, K, dim)

        # Scale attention weights: (B, T, K)
        attn_w = F.softmax(self.scale_attn(x), dim=-1)   # (B, T, K)

        # 가중합: (B, T, K, 1) * (B, T, K, dim) → (B, T, dim)
        fused = (attn_w.unsqueeze(-1) * stacked).sum(dim=2)  # (B, T, dim)
        return self.merge(fused)


class ConformerBlock(nn.Module):
    """
    Conformer 블록 (Dynamic Multi-Scale Conv 탑재).
    구조: FFN → MHSA → DynamicMultiScaleConv → FFN + Residual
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

        self.ffn1 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * ffn_expansion), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_expansion, dim),
            nn.Dropout(dropout),
        )

        self.norm_attn = nn.LayerNorm(dim)
        self.attn      = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads,
            dropout=dropout, batch_first=True,
        )
        self.attn_drop = nn.Dropout(dropout)

        self.norm_conv = nn.LayerNorm(dim)
        self.conv_mod  = DynamicMultiScaleConv(dim=dim, kernels=conv_kernels)
        self.conv_drop = nn.Dropout(dropout)

        self.ffn2 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * ffn_expansion), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_expansion, dim),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor,
                src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)

        xn = self.norm_attn(x)
        attn_out, _ = self.attn(xn, xn, xn, key_padding_mask=src_key_padding_mask)
        x = x + self.attn_drop(attn_out)

        x = x + self.conv_drop(self.conv_mod(self.norm_conv(x)))
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


# ─────────────────────────────────────────────────────────────────
# 5. Dual-Path Global Modeling (v1 Mamba 대체)
#    DPRNN 스타일: Intra-chunk + Inter-chunk modeling
#    긴 녹음에서 DER 감소에 효과적
# ─────────────────────────────────────────────────────────────────

try:
    from mamba_ssm import Mamba

    class _MambaLayer(nn.Module):
        def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
            super().__init__()
            self.norm  = nn.LayerNorm(dim)
            self.mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        def forward(self, x):
            return x + self.mamba(self.norm(x))

    MAMBA_AVAILABLE = True
    print("[Mamba] mamba_ssm 로드 성공 ✓")

except ImportError:

    class _MambaLayer(nn.Module):  # type: ignore[no-redef]
        """mamba_ssm 미설치 시 Bi-GRU 폴백"""
        def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.gru  = nn.GRU(dim, dim // 2, num_layers=2,
                               batch_first=True, bidirectional=True, dropout=0.1)
            self.proj = nn.Linear(dim, dim)
        def forward(self, x):
            out, _ = self.gru(self.norm(x))
            return x + self.proj(out)

    MAMBA_AVAILABLE = False
    print("[Mamba] mamba_ssm 미설치 → BiGRU 폴백")


class DualPathBlock(nn.Module):
    """
    Dual-Path Global Modeling Block.

    DPRNN 스타일로 긴 시퀀스를 chunk 단위로 분할하여 처리:
      1. Intra-chunk: chunk 내부의 지역 문맥 (short-range)
      2. Inter-chunk: chunk 간 전역 문맥 (long-range)

    두 패스를 번갈아 실행하여 O(T) 메모리로 장기 의존성 포착.

    Args:
        dim        : 특징 차원
        chunk_size : 청크 크기 (프레임 수, 기본 64 ≈ 0.64초 @ 100fps)
    """

    def __init__(self, dim: int, chunk_size: int = 64,
                 d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.chunk_size = chunk_size

        # Intra-chunk: 각 청크 내 지역 문맥
        self.intra = _MambaLayer(dim, d_state=d_state, d_conv=d_conv, expand=expand)
        # Inter-chunk: 청크 간 전역 문맥
        self.inter = _MambaLayer(dim, d_state=d_state, d_conv=d_conv, expand=expand)

        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, dim)
        """
        B, T, D = x.shape
        C = self.chunk_size

        # ── Padding to make T divisible by C ─────────────────────
        pad_len = (C - T % C) % C
        if pad_len > 0:
            x = F.pad(x, (0, 0, 0, pad_len))
        T_pad = x.shape[1]
        n_chunks = T_pad // C  # number of chunks

        # ── Intra-chunk: (B * n_chunks, C, D) ────────────────────
        x_chunked = x.reshape(B, n_chunks, C, D)
        x_intra   = x_chunked.reshape(B * n_chunks, C, D)
        x_intra   = self.intra(x_intra)                    # (B*n, C, D)
        x_intra   = x_intra.reshape(B, n_chunks, C, D)

        # ── Inter-chunk: (B * C, n_chunks, D) ────────────────────
        # 각 프레임 위치별로 청크를 넘어가는 시퀀스를 모델링
        x_inter = x_intra.permute(0, 2, 1, 3)             # (B, C, n_chunks, D)
        x_inter = x_inter.reshape(B * C, n_chunks, D)
        x_inter = self.inter(x_inter)                      # (B*C, n_chunks, D)
        x_inter = x_inter.reshape(B, C, n_chunks, D)

        # ── 재조합: (B, T_pad, D) ────────────────────────────────
        out = x_inter.permute(0, 2, 1, 3)                 # (B, n_chunks, C, D)
        out = out.reshape(B, T_pad, D)

        # 패딩 제거
        if pad_len > 0:
            out = out[:, :T, :]

        return self.norm(out + x[:, :T, :])


# ─────────────────────────────────────────────────────────────────
# 6. Orthogonal EDA (개선: Variational noise + 안정적 존재 예측)
# ─────────────────────────────────────────────────────────────────

class OrthogonalEDA(nn.Module):
    """
    개선된 EDA:
      - Variational attractor noise (학습 안정)
      - Learnable temperature (내적 스케일 동적 조절)
      - 존재예측 헤드에 LayerNorm 추가 (attractor collapse 방지)

    Returns:
        attractors  : (B, max_speakers, dim)
        exist_logits: (B, max_speakers + 1)
        doa_logits  : (B, T, max_speakers)
    """

    def __init__(
        self,
        input_dim: int,
        attractor_dim: int = 256,
        max_speakers: int = 8,
        num_lstm_layers: int = 2,
        dropout: float = 0.1,
        variational_noise: float = 0.01,
    ):
        super().__init__()
        self.max_speakers      = max_speakers
        self.attractor_dim     = attractor_dim
        self.variational_noise = variational_noise

        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=attractor_dim,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.enc_proj = nn.Linear(attractor_dim * 2, attractor_dim)

        # Learnable speaker queries (DETR 스타일)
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

        # 존재 예측 헤드 (LayerNorm 추가 → collapse 방지)
        self.exist_head = nn.Sequential(
            nn.LayerNorm(attractor_dim),
            nn.Linear(attractor_dim, 1),
        )

        self.log_temp = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        B, T, _ = x.shape

        enc_out, _ = self.encoder(x)
        memory     = self.enc_proj(enc_out)              # (B, T, attractor_dim)

        queries = self.attractor_queries.expand(B, -1, -1)
        attractors_all = self.decoder(
            tgt=queries,
            memory=memory,
            memory_key_padding_mask=src_key_padding_mask,
        )  # (B, max_spk+1, attractor_dim)

        # Variational noise (학습 시 정규화)
        if self.training and self.variational_noise > 0:
            attractors_all = attractors_all + torch.randn_like(attractors_all) * self.variational_noise

        attractors   = attractors_all[:, :self.max_speakers, :]  # (B, S, dim)
        exist_logits = self.exist_head(attractors_all).squeeze(-1)  # (B, S+1)

        temp = self.log_temp.exp()
        doa_logits = torch.bmm(memory, attractors.permute(0, 2, 1)) * temp  # (B, T, S)

        return attractors, exist_logits, doa_logits


# ─────────────────────────────────────────────────────────────────
# 7. 전체 통합 모델 v2
# ─────────────────────────────────────────────────────────────────

class WavLMEENDModel(nn.Module):
    """
    WavLM-EEND v2 - 개선형 아키텍처
    ================================
    Pipeline:
      1. WavLMFrontend   : WavLM-Large + LoRA(Attn+FFN) + Dynamic Layer Fusion + F0
      2. ConformerBlocks : Dynamic Multi-Scale Conv (scale-wise attention)
      3. DualPathBlocks  : Dual-Path Mamba (Intra/Inter chunk, 장기 문맥)
      4. OrthogonalEDA   : Variational Attractor + Learnable Query (DETR 스타일)

    주요 개선 vs v1:
      - Dynamic Layer Fusion: 프레임별 레이어 동적 선택 (scalar → attention)
      - FFN LoRA: FFN 공간에서 화자 판별 학습
      - Dynamic Scale Attention: scale 간 상호작용 추가
      - Dual-Path Global: DER 감소 (특히 장시간 녹음)
      - Variational Attractor: 학습 안정성 향상
    """

    def __init__(
        self,
        wavlm_model_name: str = "microsoft/wavlm-large",
        feature_dim: int = 256,
        num_conformer: int = 4,
        num_dualpath: int = 4,
        num_mamba: Optional[int] = None,     # ← train.py 하위 호환 (num_dualpath 별칭)
        max_speakers: int = 8,
        num_attn_heads: int = 4,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        use_f0: bool = True,
        f0_dim: int = 1,
        dropout: float = 0.1,
        gradient_checkpointing: bool = True,
        inject_ffn_lora: bool = True,
        dual_path_chunk_size: int = 64,
        variational_noise: float = 0.01,
    ):
        super().__init__()
        # num_mamba 가 전달된 경우 num_dualpath 로 사용 (하위 호환)
        if num_mamba is not None:
            num_dualpath = num_mamba

        # ── 1. Front-end (Dynamic Layer Fusion) ──────────────────
        self.frontend = WavLMFrontend(
            wavlm_model_name=wavlm_model_name,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            output_dim=feature_dim,
            f0_dim=f0_dim,
            use_f0=use_f0,
            gradient_checkpointing=gradient_checkpointing,
            inject_ffn_lora=inject_ffn_lora,
        )

        # ── 2. Multi-scale Conformer (Dynamic Scale Attention) ────
        self.conformer_blocks = nn.ModuleList([
            ConformerBlock(
                dim=feature_dim,
                num_heads=num_attn_heads,
                conv_kernels=[3, 7, 11, 15],
                dropout=dropout,
            )
            for _ in range(num_conformer)
        ])

        # ── 3. Dual-Path Global Modeling ─────────────────────────
        self.dualpath_blocks = nn.ModuleList([
            DualPathBlock(
                dim=feature_dim,
                chunk_size=dual_path_chunk_size,
            )
            for _ in range(num_dualpath)
        ])

        # ── 4. Orthogonal EDA (Variational) ──────────────────────
        self.eda = OrthogonalEDA(
            input_dim=feature_dim,
            attractor_dim=feature_dim,
            max_speakers=max_speakers,
            dropout=dropout,
            variational_noise=variational_noise,
        )

    def forward(
        self,
        waveform: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        f0_feature: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Returns dict:
            attractors   : (B, max_speakers, feature_dim)
            exist_logits : (B, max_speakers + 1)
            doa_logits   : (B, T_frames, max_speakers)
        """
        # 1. Front-end
        x = self.frontend(waveform, attention_mask, f0_feature)

        # 2. Conformer (local)
        for block in self.conformer_blocks:
            x = block(x, src_key_padding_mask=src_key_padding_mask)

        # 3. Dual-Path (global)
        for block in self.dualpath_blocks:
            x = block(x)

        # 4. EDA
        attractors, exist_logits, doa_logits = self.eda(
            x, src_key_padding_mask=src_key_padding_mask
        )

        return {
            "attractors"   : attractors,
            "exist_logits" : exist_logits,
            "doa_logits"   : doa_logits,
        }

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def count_parameters(self):
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen    = total - trainable
        print(f"[Model] 전체 파라미터 : {total:,}")
        print(f"[Model] 학습 파라미터 : {trainable:,}  ({100*trainable/total:.2f}%)")
        print(f"[Model] 동결 파라미터 : {frozen:,}  ({100*frozen/total:.2f}%)")
        return trainable


# ─────────────────────────────────────────────────────────────────
# 동작 확인 (직접 실행 시)
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Test] 디바이스: {device}")

    model = WavLMEENDModel(
        wavlm_model_name="microsoft/wavlm-large",
        feature_dim=256,
        num_conformer=4,
        num_dualpath=4,
        max_speakers=8,
        lora_rank=8,
        use_f0=True,
        f0_dim=1,
        dual_path_chunk_size=64,
    ).to(device)

    model.count_parameters()

    B, T_samples = 2, 16000
    T_frames = 49

    waveform   = torch.randn(B, T_samples, device=device)
    f0_feature = torch.randn(B, T_frames, 1, device=device)

    with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
        out = model(waveform, f0_feature=f0_feature)

    print(f"[Test] attractors  : {out['attractors'].shape}")
    print(f"[Test] exist_logits: {out['exist_logits'].shape}")
    print(f"[Test] doa_logits  : {out['doa_logits'].shape}")
    print("[Test] 순전파 성공 ✓")
