"""
================================================
 유사 화자 절대 방어형 EEND - 학습 스크립트
================================================
16GB VRAM 최적화 전략:
  1. WavLM 가중치 동결 + LoRA 파라미터만 학습
  2. torch.cuda.amp (AMP) Mixed Precision (fp16)
  3. gradient_checkpointing (Activation Recomputation)
  4. gradient accumulation (실질적 배치 크기 확장)
  5. 오디오 청크 분할 (긴 오디오를 잘라서 순차 처리)

의존 패키지 설치:
  pip install torch torchaudio transformers
  pip install peft          # (선택) HuggingFace PEFT LoRA
  pip install mamba-ssm     # (선택, CUDA 필요) Mamba SSM
  pip install praat-parselmouth  # F0 추출
"""

import os
import math
import time
import warnings
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Any

import torch
import torch.nn as nn
import torchaudio
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import Dataset

# 내부 모듈
from model      import WavLMEENDModel
from loss       import EENDTotalLoss
from dataloader import DataConfig, build_dataloaders, StreamingSpeakerMap

warnings.filterwarnings("ignore", category=UserWarning)
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# 설정 (Config)
# ─────────────────────────────────────────────────────────────────

@dataclass
class TrainConfig:
    # ── 데이터 ─────────────────────────────────────────────────
    # HuggingFace 스트리밍 데이터셋
    hf_dataset_name:    str   = "N02N9/ncgm-voxceleb"
    hf_split:           str   = "train"
    sample_rate:        int   = 16_000
    chunk_duration_sec: float = 30.0
    max_speakers:       int   = 8
    # 멀티 화자 믹스업 (VoxCeleb 1인 클립 → 다화자 시뮬레이션)
    mix_speakers:       bool  = True
    mix_min_speakers:   int   = 2
    mix_max_speakers:   int   = 4
    mix_buffer_size:    int   = 64
    shuffle_buffer:     int   = 1000

    # ── 모델 ──────────────────────────────────────────────────
    wavlm_model:        str   = "microsoft/wavlm-large"
    feature_dim:        int   = 256
    num_conformer:      int   = 4
    num_mamba:          int   = 4
    lora_rank:          int   = 8
    lora_alpha:         float = 16.0
    use_f0:             bool  = True
    f0_dim:             int   = 1

    # ── 손실 ──────────────────────────────────────────────────
    num_speaker_classes: int  = 5000              # 학습 화자 클래스 수
    arcface_margin:     float = 0.5
    arcface_scale:      float = 64.0
    sub_centers:        int   = 3
    lambda_arcface:     float = 0.1
    lambda_ortho:       float = 0.05

    # ── 학습 ──────────────────────────────────────────────────
    epochs:             int   = 50
    batch_size:         int   = 2                 # 실제 GPU 배치
    grad_accum_steps:   int   = 8                 # 유효 배치 = 2×8 = 16
    learning_rate:      float = 1e-4
    lora_lr:            float = 1e-4              # LoRA 학습률 (별도)
    weight_decay:       float = 1e-2
    max_grad_norm:      float = 5.0
    warmup_steps:       int   = 500

    # ── 최적화 (16GB VRAM) ────────────────────────────────────
    use_amp:            bool  = True              # Mixed Precision (fp16)
    gradient_checkpointing: bool = True
    pin_memory:         bool  = True
    num_workers:        int   = 0                 # 스트리밍: 0 권장

    # ── 저장 ──────────────────────────────────────────────────
    ckpt_dir:           str   = "./checkpoints"
    log_interval:       int   = 10               # step 단위 로그 출력 주기
    save_interval:      int   = 1                # epoch 단위 저장 주기
    resume_ckpt:        Optional[str] = None


# ─────────────────────────────────────────────────────────────────
# 데이터셋 (예시 구조 — 실제 데이터에 맞게 수정 필요)
# ─────────────────────────────────────────────────────────────────

class DiarizationDataset(Dataset):
    """
    RTTM 형식 레이블을 읽어 (waveform, diarization_label) 쌍을 반환.

    !! 이 클래스는 뼈대(Skeleton)입니다 !!
       실제 데이터 경로와 RTTM 파싱 로직에 맞게 수정하세요.

    반환 형식:
        {
          "waveform"     : (T_samples,)  float32
          "doa_label"    : (T_frames, max_speakers)  binary
          "num_speakers" : int
          "speaker_id"   : int  (화자 ID, ArcFace 용)
          "f0"           : (T_frames, 1)  float32  (선택)
        }
    """

    FRAME_SHIFT = 0.01   # 10ms 프레임 시프트 (WavLM ≈ 20ms)

    def __init__(
        self,
        data_dir: str,
        sample_rate: int = 16000,
        chunk_duration_sec: float = 30.0,
        max_speakers: int = 8,
        use_f0: bool = True,
    ):
        self.data_dir         = Path(data_dir)
        self.sample_rate      = sample_rate
        self.chunk_samples    = int(chunk_duration_sec * sample_rate)
        self.max_speakers     = max_speakers
        self.use_f0           = use_f0

        # rttm 파일 목록 수집
        self.rttm_files = sorted(self.data_dir.glob("**/*.rttm"))
        if len(self.rttm_files) == 0:
            logger.warning(
                f"[Dataset] '{data_dir}' 에서 RTTM 파일을 찾지 못했습니다. "
                "더미 데이터로 실행됩니다."
            )
        logger.info(f"[Dataset] {len(self.rttm_files)}개 RTTM 파일 로드")

    def _load_rttm(self, rttm_path: Path) -> List[Tuple[float, float, str]]:
        """RTTM 파일 파싱 → [(start_sec, end_sec, speaker_id), ...]"""
        segments = []
        with open(rttm_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 8:
                    continue
                start     = float(parts[3])
                duration  = float(parts[4])
                speaker   = parts[7]
                segments.append((start, start + duration, speaker))
        return segments

    def _make_doa_label(
        self,
        segments: List[Tuple[float, float, str]],
        start_sec: float,
        n_frames: int,
        speaker_map: Dict[str, int],
    ) -> torch.Tensor:
        """발화 구간 정보 → 프레임별 이진 레이블 (T, max_speakers)"""
        label = torch.zeros(n_frames, self.max_speakers)
        for seg_start, seg_end, spk in segments:
            if spk not in speaker_map:
                continue
            spk_idx   = speaker_map[spk]
            f_start   = max(0, int((seg_start - start_sec) / self.FRAME_SHIFT))
            f_end     = min(n_frames, int((seg_end - start_sec) / self.FRAME_SHIFT))
            label[f_start:f_end, spk_idx] = 1.0
        return label

    def __len__(self) -> int:
        return max(len(self.rttm_files), 1)

    def __getitem__(self, idx: int) -> dict:
        if len(self.rttm_files) == 0:
            return self._dummy_item()

        rttm_path  = self.rttm_files[idx % len(self.rttm_files)]
        audio_path = rttm_path.with_suffix(".wav")
        if not audio_path.exists():
            audio_path = rttm_path.parent / (rttm_path.stem + ".flac")

        try:
            waveform, sr = torchaudio.load(str(audio_path))
        except Exception:
            return self._dummy_item()

        # 모노 리샘플
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        waveform = waveform.squeeze(0)  # (T_samples,)

        # 청크 자르기 (랜덤 오프셋)
        total_samples = waveform.shape[0]
        if total_samples > self.chunk_samples:
            offset = torch.randint(0, total_samples - self.chunk_samples, (1,)).item()
            waveform = waveform[offset: offset + self.chunk_samples]
            start_sec = offset / self.sample_rate
        else:
            # 짧으면 zero-pad
            pad = self.chunk_samples - total_samples
            waveform  = torch.nn.functional.pad(waveform, (0, pad))
            start_sec = 0.0

        # 레이블 생성
        segments   = self._load_rttm(rttm_path)
        speakers   = sorted(set(spk for _, _, spk in segments))[:self.max_speakers]
        speaker_map = {spk: i for i, spk in enumerate(speakers)}
        n_frames   = int(self.chunk_samples / self.sample_rate / self.FRAME_SHIFT)
        doa_label  = self._make_doa_label(segments, start_sec, n_frames, speaker_map)

        # F0 추출 (선택) — parselmouth 사용
        f0 = self._extract_f0(waveform) if self.use_f0 else torch.zeros(n_frames, 1)

        return {
            "waveform"     : waveform,                              # (T_samples,)
            "doa_label"    : doa_label,                             # (T_frames, S)
            "num_speakers" : len(speakers),
            "speaker_id"   : idx % 200,                            # 임시 화자 ID
            "f0"           : f0,                                   # (T_frames, 1)
        }

    def _extract_f0(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        parselmouth 로 F0 추출.
        미설치 시 zeros 반환.
        """
        try:
            import parselmouth
            import numpy as np

            wav_np = waveform.numpy().astype("float64")
            snd    = parselmouth.Sound(wav_np, sampling_frequency=self.sample_rate)
            pitch  = snd.to_pitch(time_step=self.FRAME_SHIFT)
            f0_arr = pitch.selected_array["frequency"]
            f0_arr = np.where(f0_arr == 0, np.nan, f0_arr)    # 무음 → NaN
            # NaN → 보간 또는 0 처리
            nan_mask = np.isnan(f0_arr)
            f0_arr[nan_mask] = 0.0
            f0_tensor = torch.from_numpy(f0_arr).float().unsqueeze(-1)  # (T, 1)
            return f0_tensor
        except ImportError:
            n_frames = int(waveform.shape[0] / self.sample_rate / self.FRAME_SHIFT)
            return torch.zeros(n_frames, 1)

    def _dummy_item(self) -> dict:
        """데이터가 없을 때 사용하는 더미 아이템"""
        T_samples = self.chunk_samples
        T_frames  = int(self.chunk_samples / self.sample_rate / self.FRAME_SHIFT)
        return {
            "waveform"     : torch.randn(T_samples),
            "doa_label"    : torch.zeros(T_frames, self.max_speakers),
            "num_speakers" : 2,
            "speaker_id"   : 0,
            "f0"           : torch.zeros(T_frames, 1),
        }


def collate_fn(batch: List[dict]) -> dict:
    """가변 길이를 처리하는 Custom Collate"""
    waveforms     = torch.stack([b["waveform"] for b in batch])
    # doa_label, f0 은 n_frames 가 다를 수 있으므로 최소 T 로 자름
    min_T = min(b["doa_label"].shape[0] for b in batch)
    doa_labels    = torch.stack([b["doa_label"][:min_T] for b in batch])
    f0s           = torch.stack([b["f0"][:min_T] for b in batch])
    num_speakers  = torch.tensor([b["num_speakers"] for b in batch])
    speaker_ids   = torch.tensor([b["speaker_id"] for b in batch])
    return {
        "waveform"     : waveforms,
        "doa_label"    : doa_labels,
        "num_speakers" : num_speakers,
        "speaker_id"   : speaker_ids,
        "f0"           : f0s,
    }


# ─────────────────────────────────────────────────────────────────
# 학습 루프
# ─────────────────────────────────────────────────────────────────

class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg    = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"[Trainer] 디바이스: {self.device}")

        # ── VRAM 사용량 보고 ─────────────────────────────────────
        if self.device.type == "cuda":
            total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            logger.info(f"[Trainer] GPU: {torch.cuda.get_device_name(0)} | VRAM: {total_vram:.1f} GB")

        # ── 모델 ──────────────────────────────────────────────────
        self.model = WavLMEENDModel(
            wavlm_model_name=cfg.wavlm_model,
            feature_dim=cfg.feature_dim,
            num_conformer=cfg.num_conformer,
            num_mamba=cfg.num_mamba,
            max_speakers=cfg.max_speakers,
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            use_f0=cfg.use_f0,
            f0_dim=cfg.f0_dim,
            gradient_checkpointing=cfg.gradient_checkpointing,
        ).to(self.device)

        self.model.count_parameters()

        # ── 손실 ──────────────────────────────────────────────────
        self.criterion = EENDTotalLoss(
            num_speaker_classes=cfg.num_speaker_classes,
            feature_dim=cfg.feature_dim,
            sub_centers=cfg.sub_centers,
            arcface_scale=cfg.arcface_scale,
            arcface_margin=cfg.arcface_margin,
            lambda_arcface=cfg.lambda_arcface,
            lambda_ortho=cfg.lambda_ortho,
        ).to(self.device)

        # ── 옵티마이저 (파라미터 그룹 분리) ──────────────────────
        # LoRA 파라미터와 나머지 학습 파라미터를 다른 lr 로 관리
        lora_params  = [p for n, p in self.model.named_parameters()
                        if p.requires_grad and "lora" in n.lower()]
        other_params = [p for n, p in self.model.named_parameters()
                        if p.requires_grad and "lora" not in n.lower()]
        # 손실 함수 파라미터 (ArcFace weight 등)
        loss_params  = list(self.criterion.parameters())

        self.optimizer = AdamW(
            [
                {"params": lora_params,  "lr": cfg.lora_lr},
                {"params": other_params, "lr": cfg.learning_rate},
                {"params": loss_params,  "lr": cfg.learning_rate},
            ],
            weight_decay=cfg.weight_decay,
        )

        # ── 스케줄러 ───────────────────────────────────────────────
        # CosineAnnealingWarmRestarts (주기적 재시작)
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=cfg.epochs,
            T_mult=1,
            eta_min=1e-6,
        )

        # Warmup 래퍼: 첫 warmup_steps 동안 lr 선형 증가
        self._global_step = 0

        # ── Mixed Precision ─────────────────────────────────────
        self.scaler = torch.cuda.amp.GradScaler(enabled=cfg.use_amp)

        # ── 데이터 (N02N9/ncgm-voxceleb 스트리밍) ─────────────
        data_cfg = DataConfig(
            hf_dataset_name    = cfg.hf_dataset_name,
            hf_split           = cfg.hf_split,
            streaming          = True,
            sample_rate        = cfg.sample_rate,
            chunk_duration_sec = cfg.chunk_duration_sec,
            max_speakers       = cfg.max_speakers,
            mix_speakers       = cfg.mix_speakers,
            mix_min_speakers   = cfg.mix_min_speakers,
            mix_max_speakers   = cfg.mix_max_speakers,
            mix_buffer_size    = cfg.mix_buffer_size,
            shuffle_buffer     = cfg.shuffle_buffer,
            use_f0             = cfg.use_f0,
            f0_dim             = cfg.f0_dim,
            augment            = True,
            batch_size         = cfg.batch_size,
            num_workers        = cfg.num_workers,
            pin_memory         = cfg.pin_memory,
        )
        self.loader, self.valid_loader, self.spk_map = build_dataloaders(data_cfg)
        # num_speaker_classes: 스트리밍 중 동적으로 증가하므로 설정값 사용
        logger.info(
            f"[Trainer] num_speaker_classes={cfg.num_speaker_classes} "
            f"(스트리밍 중 화자 수 동적 확장됨)"
        )

        # ── 체크포인트 디렉토리 ──────────────────────────────────
        Path(cfg.ckpt_dir).mkdir(parents=True, exist_ok=True)

        # ── 재개 ────────────────────────────────────────────────
        self.start_epoch = 0
        if cfg.resume_ckpt:
            self._load_checkpoint(cfg.resume_ckpt)

    # ── Warmup lr 헬퍼 ──────────────────────────────────────────
    def _warmup_lr_factor(self) -> float:
        if self._global_step < self.cfg.warmup_steps:
            return self._global_step / max(1, self.cfg.warmup_steps)
        return 1.0

    def _apply_warmup(self):
        factor = self._warmup_lr_factor()
        for pg in self.optimizer.param_groups:
            pg["lr"] = pg.get("_base_lr", pg["lr"]) * factor

    def _store_base_lr(self):
        for pg in self.optimizer.param_groups:
            pg["_base_lr"] = pg["lr"]

    # ── 체크포인트 ───────────────────────────────────────────────
    def _save_checkpoint(self, epoch: int, loss: float):
        path = Path(self.cfg.ckpt_dir) / f"eend_epoch{epoch:03d}_loss{loss:.4f}.pt"
        torch.save({
            "epoch"           : epoch,
            "global_step"     : self._global_step,
            "model_state"     : self.model.state_dict(),
            "criterion_state" : self.criterion.state_dict(),
            "optimizer_state" : self.optimizer.state_dict(),
            "scheduler_state" : self.scheduler.state_dict(),
            "scaler_state"    : self.scaler.state_dict(),
            "config"          : self.cfg,
        }, path)
        logger.info(f"[Ckpt] 저장 완료: {path}")

    def _load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.criterion.load_state_dict(ckpt["criterion_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.scaler.load_state_dict(ckpt["scaler_state"])
        self.start_epoch   = ckpt["epoch"] + 1
        self._global_step  = ckpt["global_step"]
        logger.info(f"[Ckpt] '{path}' 로드 완료 (epoch={self.start_epoch})")

    # ── 단일 step ───────────────────────────────────────────────
    def _train_step(self, batch: dict) -> Optional[dict]:
        """
        단일 배치를 처리하고 loss dict 를 반환.
        grad_accum 을 위한 나눗셈 포함.
        """
        waveform     = batch["waveform"].to(self.device)          # (B, T_samp)
        doa_label    = batch["doa_label"].to(self.device)         # (B, T_fr, S)
        num_speakers = batch["num_speakers"].to(self.device)      # (B,)
        speaker_ids  = batch["speaker_id"].to(self.device)        # (B,)
        f0           = batch["f0"].to(self.device)                # (B, T_fr, 1)

        with torch.cuda.amp.autocast(enabled=self.cfg.use_amp):
            outputs = self.model(waveform, f0_feature=f0)

            doa_logits   = outputs["doa_logits"]    # (B, T, max_S)
            exist_logits = outputs["exist_logits"]  # (B, max_S+1)
            attractors   = outputs["attractors"]    # (B, max_S, dim)

            # doa_label 의 S 차원이 max_speakers 와 다를 경우 패딩
            T, S = doa_logits.shape[1], doa_logits.shape[2]
            label_S = doa_label.shape[2]
            if label_S < S:
                pad = torch.zeros(
                    doa_label.shape[0], doa_label.shape[1], S - label_S,
                    device=self.device
                )
                doa_label = torch.cat([doa_label, pad], dim=2)
            elif label_S > S:
                doa_label = doa_label[:, :, :S]

            # 시간축 맞추기
            T_label = doa_label.shape[1]
            if T_label != T:
                doa_label = doa_label[:, :T] if T_label > T else \
                    torch.nn.functional.pad(doa_label, (0, 0, 0, T - T_label))

            # 화자 임베딩: attractor 중 첫 번째를 사용 (B, dim)
            first_attractors = attractors[:, 0, :]  # (B, dim)

            loss, info = self.criterion(
                doa_logits    = doa_logits,
                doa_labels    = doa_label,
                exist_logits  = exist_logits,
                num_speakers  = num_speakers,
                attractors    = attractors,
                speaker_embeddings = first_attractors,
                speaker_ids   = speaker_ids,
            )

            # Gradient Accumulation 에 맞게 스케일
            loss = loss / self.cfg.grad_accum_steps

        self.scaler.scale(loss).backward()
        return info

    # ── 에폭 학습 ───────────────────────────────────────────────
    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        self.criterion.train()

        epoch_loss = 0.0
        step_count = 0 # Added this line
        self.optimizer.zero_grad()
        t0 = time.time()

        # IterableDataset 은 len() 을 지원하지 않으므로
        # step 카운터로 직접 관리합니다.
        for step, batch in enumerate(self.loader):
            info = self._train_step(batch)
            epoch_loss += info["loss_total"]
            step_count += 1 # Added this line

            # Gradient Accumulation: accum_steps 마다 optimizer step
            is_accum_step = (step + 1) % self.cfg.grad_accum_steps == 0

            if is_accum_step:
                # Gradient Clipping
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg.max_grad_norm
                )
                nn.utils.clip_grad_norm_(
                    self.criterion.parameters(), self.cfg.max_grad_norm
                )

                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                self._global_step += 1

                # Warmup 적용
                if self._global_step <= self.cfg.warmup_steps:
                    self._apply_warmup()
                else:
                    # IterableDataset 이므로 global_step 기준으로 scheduler 호출
                    self.scheduler.step(epoch + self._global_step / max(1, self.cfg.warmup_steps)) # Modified this line

            # 로그 출력
            if (step + 1) % self.cfg.log_interval == 0:
                elapsed = time.time() - t0
                vram = (
                    torch.cuda.memory_reserved() / 1024**3
                    if self.device.type == "cuda" else 0.0
                )
                logger.info(
                    f"Epoch {epoch+1:03d} | Step {step+1:04d} " # Modified this line
                    f"| loss={info['loss_total']:.4f} "
                    f"| pit={info['loss_pit']:.4f} "
                    f"| arc={info['loss_arcface']:.4f} "
                    f"| ortho={info['loss_ortho']:.4f} "
                    f"| VRAM={vram:.2f}GB "
                    f"| {elapsed:.1f}s"
                )
                t0 = time.time()

        return epoch_loss / max(step_count, 1) # Modified this line

    # ── 메인 학습 루프 ──────────────────────────────────────────
    def fit(self):
        logger.info("=" * 60)
        logger.info("  유사 화자 절대 방어형 EEND 학습 시작")
        logger.info("=" * 60)
        logger.info(f"  Epochs        : {self.cfg.epochs}")
        logger.info(f"  Batch Size    : {self.cfg.batch_size} x {self.cfg.grad_accum_steps} = {self.cfg.batch_size * self.cfg.grad_accum_steps} (유효)")
        logger.info(f"  AMP (fp16)    : {self.cfg.use_amp}")
        logger.info(f"  Grad Ckpt     : {self.cfg.gradient_checkpointing}")
        logger.info(f"  Mamba 사용    : {self.cfg.num_mamba} 블록")
        logger.info("=" * 60)

        self._store_base_lr()

        best_loss = float("inf")

        for epoch in range(self.start_epoch, self.cfg.epochs):
            epoch_start = time.time()
            avg_loss    = self.train_epoch(epoch)
            elapsed     = time.time() - epoch_start

            logger.info(
                f"[Epoch {epoch+1:03d}] avg_loss={avg_loss:.4f} | "
                f"time={elapsed/60:.1f}min"
            )

            # 저장
            if (epoch + 1) % self.cfg.save_interval == 0:
                self._save_checkpoint(epoch + 1, avg_loss)
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best_path = Path(self.cfg.ckpt_dir) / "best_model.pt"
                    torch.save(self.model.state_dict(), best_path)
                    logger.info(f"[Best] 최고 모델 저장: {best_path}  loss={best_loss:.4f}")

        logger.info("학습 완료 ✓")


# ─────────────────────────────────────────────────────────────────
# 진입점
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── 설정 ──────────────────────────────────────────────────────
    cfg = TrainConfig(
        # ── 데이터 (HuggingFace 스트리밍) ──────────────────────
        hf_dataset_name      = "N02N9/ncgm-voxceleb",
        hf_split             = "train",
        sample_rate          = 16_000,
        chunk_duration_sec   = 30.0,
        max_speakers         = 8,
        mix_speakers         = True,       # 1인 클립 → 다화자 믹스업
        mix_min_speakers     = 2,
        mix_max_speakers     = 4,
        mix_buffer_size      = 64,
        shuffle_buffer       = 1000,

        # ── 모델 ────────────────────────────────────────────────
        wavlm_model          = "microsoft/wavlm-large",
        feature_dim          = 256,
        num_conformer        = 4,
        num_mamba            = 4,
        lora_rank            = 8,
        lora_alpha           = 16.0,
        use_f0               = False,      # 스트리밍 중 F0 꺼둠 (속도 우선)

        # ── 손실 ────────────────────────────────────────────────
        num_speaker_classes  = 5000,       # VoxCeleb 화자 수 상한
        lambda_arcface       = 0.1,
        lambda_ortho         = 0.05,

        # ── 학습 ────────────────────────────────────────────────
        epochs               = 50,
        batch_size           = 2,          # 16GB VRAM 기준
        grad_accum_steps     = 8,          # 유효 배치 16
        learning_rate        = 1e-4,
        lora_lr              = 1e-4,
        warmup_steps         = 500,
        use_amp              = True,
        gradient_checkpointing = True,
        num_workers          = 0,          # 스트리밍: 0 권장
        ckpt_dir             = "./checkpoints",
        log_interval         = 10,
        save_interval        = 1,
        resume_ckpt          = None,
    )

    trainer = Trainer(cfg)
    trainer.fit()
