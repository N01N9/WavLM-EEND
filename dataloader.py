"""
================================================
 유사 화자 절대 방어형 EEND - DataLoader 모듈
================================================
HuggingFace 스트리밍 데이터셋 전용 구현
대상 데이터셋: N02N9/ncgm-voxceleb (WebDataset 형식)

데이터셋 특성:
  - 약 290,967 샘플, WebDataset (.tar) 형식
  - 컬럼: audio (array + sampling_rate), rttm (str), speaker_id 등
  - 스트리밍  모드: 로컬 저장 없이 네트워크에서 직접 소비
  - VoxCeleb 기반 → 클립당 1~N 화자 (짧은 발화 단위)

파이프라인:
  1. HuggingFace streaming → IterableDataset 래핑
  2. 샘플 버퍼 셔플 (buffer_size 조절)
  3. 단일-클립 or 멀티-화자 믹스업으로 EEND 레이블 생성
  4. Collate → train DataLoader 반환

설치:
  pip install datasets soundfile
  pip install praat-parselmouth   # (선택) F0
"""

from __future__ import annotations

import io
import math
import random
import logging
import warnings
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Tuple, Dict, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

warnings.filterwarnings("ignore", category=UserWarning)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# 0. 설정
# ─────────────────────────────────────────────────────────────────

@dataclass
class DataConfig:
    """DataLoader 관련 모든 하이퍼파라미터."""

    # ── HuggingFace 데이터셋 ───────────────────────────────────
    hf_dataset_name:     str   = "N02N9/ncgm-voxceleb"
    hf_split:            str   = "train"
    hf_trust_remote:     bool  = True
    streaming:           bool  = True          # 항상 True 권장

    # ── 오디오 ─────────────────────────────────────────────────
    sample_rate:         int   = 16_000
    chunk_duration_sec:  float = 30.0
    min_duration_sec:    float = 1.0           # 이보다 짧은 클립 건너뜀

    # ── 레이블 ─────────────────────────────────────────────────
    max_speakers:        int   = 8
    frame_shift_sec:     float = 0.02          # WavLM stride ≈ 20ms

    # ── 멀티-스피커 믹스업 ─────────────────────────────────────
    # VoxCeleb은 1인 클립이 많으므로 여러 클립을 합성해 다화자 장면 생성
    mix_speakers:        bool  = True
    mix_min_speakers:    int   = 2             # 믹스업 최솟값
    mix_max_speakers:    int   = 4             # 믹스업 최댓값
    mix_buffer_size:     int   = 64            # 믹스용 클립 버퍼 크기

    # ── F0 ─────────────────────────────────────────────────────
    use_f0:              bool  = False         # 스트리밍에서 기본 꺼둠
    f0_dim:              int   = 1
    f0_backend:          str   = "parselmouth" # "parselmouth" | "none"
    f0_min_hz:           float = 60.0
    f0_max_hz:           float = 500.0

    # ── 증강 ───────────────────────────────────────────────────
    augment:             bool  = True
    aug_noise_snr_db:    float = 20.0
    aug_noise_prob:      float = 0.4
    aug_time_mask_prob:  float = 0.3
    aug_time_mask_max_ms: float = 300.0

    # ── DataLoader ─────────────────────────────────────────────
    batch_size:          int   = 2
    num_workers:         int   = 0             # 스트리밍은 0 권장
    pin_memory:          bool  = True
    shuffle_buffer:      int   = 1000          # 스트림 셔플 버퍼


# ─────────────────────────────────────────────────────────────────
# 1. RTTM 파서 (텍스트 → 세그먼트 리스트)
# ─────────────────────────────────────────────────────────────────

def parse_rttm_str(rttm_text: str) -> List[Tuple[float, float, str]]:
    """
    RTTM 문자열 → [(start_sec, end_sec, speaker_id), ...]
    데이터셋에 rttm 컬럼이 없으면 빈 리스트 반환.
    """
    segments: List[Tuple[float, float, str]] = []
    if not rttm_text:
        return segments
    for line in rttm_text.strip().splitlines():
        parts = line.strip().split()
        if len(parts) < 8 or parts[0] != "SPEAKER":
            continue
        try:
            start    = float(parts[3])
            duration = float(parts[4])
            speaker  = parts[7]
            if duration > 0:
                segments.append((start, start + duration, speaker))
        except (ValueError, IndexError):
            continue
    return sorted(segments, key=lambda x: x[0])


def make_doa_label(
    segments: List[Tuple[float, float, str]],
    start_sec: float,
    n_frames: int,
    speaker_map: Dict[str, int],
    max_speakers: int,
    frame_shift: float,
) -> torch.Tensor:
    """발화 구간 → (n_frames, max_speakers) 이진 레이블."""
    label = torch.zeros(n_frames, max_speakers)
    for seg_start, seg_end, spk in segments:
        if spk not in speaker_map:
            continue
        idx = speaker_map[spk]
        if idx >= max_speakers:
            continue
        fs = max(0, int((seg_start - start_sec) / frame_shift))
        fe = min(n_frames, int((seg_end - start_sec) / frame_shift))
        if fe > fs:
            label[fs:fe, idx] = 1.0
    return label


# ─────────────────────────────────────────────────────────────────
# 2. F0 추출기
# ─────────────────────────────────────────────────────────────────

class F0Extractor:
    """WavLM 특징과 결합할 F0 시계열 추출기."""

    def __init__(
        self,
        backend: str = "parselmouth",
        sample_rate: int = 16_000,
        frame_shift_sec: float = 0.02,
        f0_min_hz: float = 60.0,
        f0_max_hz: float = 500.0,
    ):
        self.backend     = backend
        self.sample_rate = sample_rate
        self.frame_shift = frame_shift_sec
        self.f0_min      = f0_min_hz
        self.f0_max      = f0_max_hz
        self._pm         = None

        if backend == "parselmouth":
            try:
                import parselmouth
                self._pm = parselmouth
            except ImportError:
                logger.warning("[F0] parselmouth 미설치 → zeros 반환")
                self.backend = "none"

    def extract(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: (T_samples,)
        Returns:
            f0: (T_frames, 1)  log 정규화
        """
        n_frames = int(waveform.shape[0] / self.sample_rate / self.frame_shift)
        if self.backend == "parselmouth" and self._pm is not None:
            return self._parselmouth(waveform, n_frames)
        return torch.zeros(n_frames, 1)

    def _parselmouth(self, waveform: torch.Tensor, n_frames: int) -> torch.Tensor:
        try:
            wav_np = waveform.numpy().astype("float64")
            snd    = self._pm.Sound(wav_np, sampling_frequency=self.sample_rate)
            pitch  = snd.to_pitch(
                time_step=self.frame_shift,
                pitch_floor=self.f0_min,
                pitch_ceiling=self.f0_max,
            )
            f0 = pitch.selected_array["frequency"].astype("float32")
            f0[f0 == 0] = float("nan")
            if not np.all(np.isnan(f0)):
                nans = np.isnan(f0)
                idxs = np.arange(len(f0))
                f0   = np.interp(idxs, idxs[~nans], f0[~nans], left=0.0, right=0.0)
            else:
                f0 = np.zeros(len(f0), dtype="float32")
            f0_t = torch.from_numpy(
                (np.log1p(f0) / math.log1p(self.f0_max)).astype("float32")
            )
            # 길이 맞춤
            if f0_t.shape[0] > n_frames:
                f0_t = f0_t[:n_frames]
            else:
                f0_t = F.pad(f0_t, (0, n_frames - f0_t.shape[0]))
            return f0_t.unsqueeze(-1)
        except Exception as e:
            logger.debug(f"[F0] parselmouth 오류: {e}")
            return torch.zeros(n_frames, 1)


# ─────────────────────────────────────────────────────────────────
# 3. 오디오 증강
# ─────────────────────────────────────────────────────────────────

class AudioAugmenter:
    """백색잡음 + 시간 마스킹 온라인 증강."""

    def __init__(self, cfg: DataConfig):
        self.cfg = cfg

    def _add_noise(self, wav: torch.Tensor) -> torch.Tensor:
        sig_pow  = wav.pow(2).mean().clamp(min=1e-9)
        snr_lin  = 10 ** (self.cfg.aug_noise_snr_db / 10)
        noise    = torch.randn_like(wav) * (sig_pow / snr_lin).sqrt()
        return (wav + noise).clamp(-1.0, 1.0)

    def _time_mask(self, wav: torch.Tensor) -> torch.Tensor:
        T       = wav.shape[0]
        max_len = int(self.cfg.aug_time_mask_max_ms * self.cfg.sample_rate / 1000)
        mlen    = random.randint(1, max(1, max_len))
        start   = random.randint(0, max(0, T - mlen))
        wav     = wav.clone()
        wav[start: start + mlen] = 0.0
        return wav

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        if random.random() < self.cfg.aug_noise_prob:
            wav = self._add_noise(wav)
        if random.random() < self.cfg.aug_time_mask_prob:
            wav = self._time_mask(wav)
        return wav


# ─────────────────────────────────────────────────────────────────
# 4. HuggingFace 스트리밍 → 원시 클립 변환
# ─────────────────────────────────────────────────────────────────

def _detect_columns(sample: dict) -> Dict[str, Optional[str]]:
    """
    데이터셋 샘플의 컬럼 이름을 자동 감지한다.
    N02N9/ncgm-voxceleb 는 WebDataset 이므로 실제 컬럼이
    버전마다 다를 수 있다.

    VoxCeleb WebDataset 의 경우:
      - __key__ : 'id10001/videoXXX/00001'  ← 화자 ID 포함
      - wav     : bytes (오디오 원시 데이터)
      - txt     : str   (메타데이터, RTTM 등)

    Returns: {'audio': key, 'rttm': key or None, 'speaker': key or None}
    """
    keys = set(sample.keys())
    logger.debug(f"[Schema] 감지된 컬럼: {sorted(keys)}")

    # 오디오 컬럼
    audio_key = None
    for k in ["audio", "wav", "waveform", "speech", "flac", "mp3"]:
        if k in keys:
            audio_key = k
            break

    # RTTM 컬럼
    rttm_key = None
    for k in ["rttm", "rttm_text", "diarization", "txt", "label"]:
        if k in keys:
            rttm_key = k
            break

    # 화자 ID 컬럼
    # VoxCeleb WebDataset: __key__ = 'id10001/video/clip'
    spk_key = None
    for k in ["speaker_id", "speaker", "label_id", "subject_id"]:
        if k in keys:
            spk_key = k
            break
    # __key__ 폴백: 화자 ID가 별도 컬럼 없이 키에 내장된 경우
    if spk_key is None and "__key__" in keys:
        spk_key = "__key__"

    return {"audio": audio_key, "rttm": rttm_key, "speaker": spk_key}


def _parse_speaker_from_key(raw_key: str) -> str:
    """
    WebDataset __key__ 에서 화자 ID를 추출한다.

    VoxCeleb 패턴:
      'id10001/videoXXX/00001'  →  'id10001'
      'id10001_videoXXX_00001'  →  'id10001'
      'ncgm_spk001/...'         →  'ncgm_spk001'

    첫 번째 '/' 또는 '_' (첫 id... 부분) 까지를 화자 ID로 반환.
    """
    if not raw_key:
        return "unk"
    # '/' 기준 분리 (경로 형식)
    parts = raw_key.strip().split("/")
    spk = parts[0] if parts else raw_key
    # 완전히 숫자인 경우 두 번째 레벨까지 포함
    if spk.isdigit() and len(parts) > 1:
        spk = f"{parts[0]}_{parts[1]}"
    return spk


def _extract_audio_array(sample: dict, audio_key: str, target_sr: int) -> Optional[torch.Tensor]:
    """
    HuggingFace Audio feature 딕셔너리 or bytes → (T_samples,) torch 텐서.
    """
    try:
        raw = sample[audio_key]

        # Case 1: HF Audio feature dict {"array": np.ndarray, "sampling_rate": int}
        if isinstance(raw, dict) and "array" in raw:
            array = raw["array"]
            sr    = raw.get("sampling_rate", target_sr)
            wav   = torch.from_numpy(np.asarray(array, dtype="float32"))
            if wav.ndim > 1:
                wav = wav.mean(0)
        # Case 2: bytes (WebDataset .flac / .wav bytes)
        elif isinstance(raw, (bytes, bytearray)):
            import torchaudio
            buf = io.BytesIO(raw)
            wav, sr = torchaudio.load(buf)
            if wav.shape[0] > 1:
                wav = wav.mean(0)
            else:
                wav = wav.squeeze(0)
        # Case 3: numpy ndarray 직접
        elif isinstance(raw, np.ndarray):
            wav = torch.from_numpy(raw.astype("float32"))
            sr  = target_sr
        else:
            return None

        # 리샘플
        if sr != target_sr:
            import torchaudio
            wav = torchaudio.functional.resample(wav, sr, target_sr)

        # 모노 보장
        if wav.ndim > 1:
            wav = wav.mean(0)

        return wav.float()

    except Exception as e:
        logger.debug(f"[Audio] 추출 실패: {e}")
        return None


# ─────────────────────────────────────────────────────────────────
# 5. 글로벌 화자 ID 테이블 (스트리밍 중 동적 확장)
# ─────────────────────────────────────────────────────────────────

class StreamingSpeakerMap:
    """
    스트리밍 도중 새 화자를 발견할 때마다 ID를 동적으로 할당한다.
    최종 num_speakers 는 학습 후반부에 결정된다.
    """

    def __init__(self):
        self._map: Dict[str, int] = {}

    @property
    def num_speakers(self) -> int:
        return len(self._map)

    def get(self, spk: str) -> int:
        if spk not in self._map:
            self._map[spk] = len(self._map)
        return self._map[spk]


# ─────────────────────────────────────────────────────────────────
# 6. 멀티-스피커 믹스업
# ─────────────────────────────────────────────────────────────────

class MultiSpeakerMixer:
    """
    VoxCeleb 처럼 1인 클립이 많은 데이터에서
    여러 클립을 합산하여 다화자 시뮬레이션을 생성한다.

    전략:
      - buffer_size 개 클립을 버퍼에 쌓아 두고
      - min_speakers ~ max_speakers 개를 무작위 선택
      - 각 화자 파형에 무작위 시간-오프셋을 부여한 뒤 가산 믹스
      - doa_label 도 오프셋에 맞게 생성
    """

    def __init__(self, cfg: DataConfig, spk_map: StreamingSpeakerMap):
        self.cfg         = cfg
        self.spk_map     = spk_map
        self._buffer: List[dict] = []  # 각 원소: {"wav", "global_spk_id", "duration"}
        self.chunk_samples = int(cfg.chunk_duration_sec * cfg.sample_rate)
        self.n_frames      = int(cfg.chunk_duration_sec / cfg.frame_shift_sec)

    def push(self, clip: dict):
        """버퍼에 클립 추가."""
        self._buffer.append(clip)
        if len(self._buffer) > self.cfg.mix_buffer_size:
            self._buffer.pop(0)

    def ready(self) -> bool:
        return len(self._buffer) >= self.cfg.mix_min_speakers

    def mix(self) -> Optional[dict]:
        """버퍼에서 무작위 화자를 뽑아 믹스된 배치 샘플을 반환."""
        if not self.ready():
            return None

        n_spk   = random.randint(
            self.cfg.mix_min_speakers,
            min(self.cfg.mix_max_speakers, len(self._buffer), self.cfg.max_speakers),
        )
        chosen  = random.sample(self._buffer, n_spk)

        mixed_wav = torch.zeros(self.chunk_samples)
        doa_label = torch.zeros(self.n_frames, self.cfg.max_speakers)
        spk_ids   = []

        for i, clip in enumerate(chosen):
            wav      = clip["wav"]           # (T_clip,)
            clip_len = wav.shape[0]
            max_off  = max(0, self.chunk_samples - clip_len)
            offset   = random.randint(0, max_off)

            # 파형 믹스
            end = min(offset + clip_len, self.chunk_samples)
            mixed_wav[offset:end] += wav[: end - offset]

            # 레이블 생성: 해당 화자가 말하는 구간 = 1
            f_start = int(offset / self.cfg.sample_rate / self.cfg.frame_shift_sec)
            f_end   = min(
                self.n_frames,
                int((offset + clip_len) / self.cfg.sample_rate / self.cfg.frame_shift_sec),
            )
            if i < self.cfg.max_speakers:
                doa_label[f_start:f_end, i] = 1.0

            spk_ids.append(clip["global_spk_id"])

        # 클리핑 후 정규화
        peak = mixed_wav.abs().max()
        if peak > 1e-6:
            mixed_wav = mixed_wav / peak

        # 대표 화자 ID (첫 번째)
        rep_spk_id = spk_ids[0] if spk_ids else 0

        return {
            "waveform"    : mixed_wav,
            "doa_label"   : doa_label,
            "num_speakers": n_spk,
            "speaker_id"  : rep_spk_id,
        }


# ─────────────────────────────────────────────────────────────────
# 7. IterableDataset — 스트리밍 메인 클래스
# ─────────────────────────────────────────────────────────────────

class VoxCelebStreamingDataset(IterableDataset):
    """
    N02N9/ncgm-voxceleb HuggingFace 스트리밍 데이터셋을
    EEND 학습용 배치 형태로 변환하는 IterableDataset.

    반환 dict:
        waveform    : (chunk_samples,)           float32
        doa_label   : (n_frames, max_speakers)   float32  이진 레이블
        num_speakers: int
        speaker_id  : int                         전역 화자 ID (ArcFace 용)
        f0          : (n_frames, 1)               float32
    """

    def __init__(
        self,
        cfg:       DataConfig,
        spk_map:   StreamingSpeakerMap,
        augmenter: Optional[AudioAugmenter] = None,
        f0_ext:    Optional[F0Extractor]    = None,
    ):
        super().__init__()
        self.cfg           = cfg
        self.spk_map       = spk_map
        self.augmenter     = augmenter
        self.f0_ext        = f0_ext
        self.chunk_samples = int(cfg.chunk_duration_sec * cfg.sample_rate)
        self.n_frames      = int(cfg.chunk_duration_sec / cfg.frame_shift_sec)

    # ── HuggingFace 스트림 로드 ────────────────────────────────
    def _load_hf_stream(self):
        from datasets import load_dataset
        logger.info(
            f"[Stream] '{self.cfg.hf_dataset_name}' "
            f"split='{self.cfg.hf_split}' 스트리밍 로드 중..."
        )
        ds = load_dataset(
            self.cfg.hf_dataset_name,
            split=self.cfg.hf_split,
            streaming=True,
            trust_remote_code=self.cfg.hf_trust_remote,
        )
        # 버퍼 셔플 (스트리밍 순서 무작위화)
        ds = ds.shuffle(
            seed=random.randint(0, 2**31),
            buffer_size=self.cfg.shuffle_buffer,
        )
        return ds

    # ── 단일 샘플 전처리 ──────────────────────────────────────
    def _process_sample(
        self,
        sample: dict,
        col: Dict[str, Optional[str]],
    ) -> Optional[dict]:
        """
        HuggingFace 샘플 1개 → EEND 학습용 클립 dict
        (mix_speakers=True 이면 중간 버퍼용 클립 반환)
        """
        # ── 오디오 로드 ─────────────────────────────────────
        if col["audio"] is None:
            return None

        wav = _extract_audio_array(sample, col["audio"], self.cfg.sample_rate)
        if wav is None or wav.shape[0] < int(self.cfg.min_duration_sec * self.cfg.sample_rate):
            return None

        # 피크 정규화
        peak = wav.abs().max()
        if peak > 1e-6:
            wav = wav / peak

        # ── 화자 ID ──────────────────────────────────────────
        # 우선순위: 전용 컬럼 > __key__ 파싱 > 'unk'
        if col["speaker"] == "__key__":
            # VoxCeleb WebDataset: __key__ = 'id10001/videoXXX/00001'
            raw_key = str(sample.get("__key__", "unk"))
            spk_str = _parse_speaker_from_key(raw_key)
        elif col["speaker"]:
            spk_str = str(sample.get(col["speaker"], "unk"))
        else:
            # 마지막 수단: __key__ 를 직접 시도
            raw_key = str(sample.get("__key__", "unk"))
            spk_str = _parse_speaker_from_key(raw_key)
        global_spk_id = self.spk_map.get(spk_str)


        # ── RTTM 파싱 (있을 때) ───────────────────────────────
        rttm_text = sample.get(col["rttm"], "") if col["rttm"] else ""
        segments  = parse_rttm_str(rttm_text or "")

        # ── 믹스업 모드: 버퍼용 원시 클립 반환 ───────────────
        if self.cfg.mix_speakers:
            # 청크화 (최대 chunk_samples)
            if wav.shape[0] > self.chunk_samples:
                offset = random.randint(0, wav.shape[0] - self.chunk_samples)
                wav    = wav[offset: offset + self.chunk_samples]
            return {
                "wav"          : wav,
                "global_spk_id": global_spk_id,
                "duration"     : wav.shape[0] / self.cfg.sample_rate,
            }

        # ── 단일 화자 모드: 직접 EEND 샘플 생성 ──────────────
        return self._single_speaker_item(wav, segments, global_spk_id, spk_str)

    def _single_speaker_item(
        self,
        wav: torch.Tensor,
        segments: List[Tuple[float, float, str]],
        global_spk_id: int,
        spk_str: str,
    ) -> dict:
        # 청크 / 패딩
        if wav.shape[0] >= self.chunk_samples:
            offset = random.randint(0, wav.shape[0] - self.chunk_samples)
            wav    = wav[offset: offset + self.chunk_samples]
            start_sec = offset / self.cfg.sample_rate
        else:
            repeats   = math.ceil(self.chunk_samples / wav.shape[0])
            wav       = wav.repeat(repeats)[: self.chunk_samples]
            start_sec = 0.0

        # 증강
        if self.augmenter:
            wav = self.augmenter(wav)

        # 레이블 생성
        if segments:
            local_speakers = sorted({sp for _, _, sp in segments})[: self.cfg.max_speakers]
            local_map      = {sp: i for i, sp in enumerate(local_speakers)}
            doa_label = make_doa_label(
                segments, start_sec, self.n_frames,
                local_map, self.cfg.max_speakers, self.cfg.frame_shift_sec,
            )
            num_spk = len(local_speakers)
        else:
            # RTTM 없는 경우: 전체 구간을 단일 화자로 마킹
            doa_label = torch.zeros(self.n_frames, self.cfg.max_speakers)
            doa_label[:, 0] = 1.0
            num_spk = 1

        # F0
        f0 = self._get_f0(wav)

        return {
            "waveform"    : wav,
            "doa_label"   : doa_label,
            "num_speakers": num_spk,
            "speaker_id"  : global_spk_id,
            "f0"          : f0,
        }

    def _get_f0(self, wav: torch.Tensor) -> torch.Tensor:
        if self.f0_ext and self.cfg.use_f0:
            f0 = self.f0_ext.extract(wav)
            if f0.shape[0] > self.n_frames:
                f0 = f0[: self.n_frames]
            elif f0.shape[0] < self.n_frames:
                f0 = F.pad(f0, (0, 0, 0, self.n_frames - f0.shape[0]))
            return f0
        return torch.zeros(self.n_frames, 1)

    # ── __iter__ ──────────────────────────────────────────────
    def __iter__(self) -> Iterator[dict]:
        ds  = self._load_hf_stream()
        col = None   # 컬럼 감지 (첫 샘플에서)

        if self.cfg.mix_speakers:
            mixer = MultiSpeakerMixer(self.cfg, self.spk_map)

        for raw in ds:
            # 첫 샘플에서 컬럼 감지
            if col is None:
                col = _detect_columns(raw)
                logger.info(
                    f"[Stream] 컬럼 감지 완료  "
                    f"audio='{col['audio']}' "
                    f"rttm='{col['rttm']}' "
                    f"speaker='{col['speaker']}'"
                )
                if col["audio"] is None:
                    raise ValueError(
                        f"오디오 컬럼을 찾을 수 없습니다. "
                        f"사용 가능한 컬럼: {sorted(raw.keys())}"
                    )
                # 첫 샘플로 전체 컬럼 목록 출력 (디버깅용)
                logger.debug(f"[Stream] 전체 컬럼: {sorted(raw.keys())}")

            clip = self._process_sample(raw, col)
            if clip is None:
                continue

            if self.cfg.mix_speakers:
                mixer.push(clip)
                if mixer.ready():
                    mixed = mixer.mix()
                    if mixed is None:
                        continue
                    # 증강
                    if self.augmenter:
                        mixed["waveform"] = self.augmenter(mixed["waveform"])
                    # F0
                    mixed["f0"] = self._get_f0(mixed["waveform"])
                    yield mixed
            else:
                yield clip


# ─────────────────────────────────────────────────────────────────
# 8. Collate 함수
# ─────────────────────────────────────────────────────────────────

def collate_fn(batch: List[dict]) -> dict:
    """IterableDataset 에서 온 배치를 텐서로 묶는다."""
    waveforms    = torch.stack([b["waveform"]  for b in batch])
    min_T        = min(b["doa_label"].shape[0] for b in batch)
    doa_labels   = torch.stack([b["doa_label"][:min_T]  for b in batch])
    f0s          = torch.stack([b["f0"][:min_T]          for b in batch])
    num_speakers = torch.tensor([b["num_speakers"] for b in batch], dtype=torch.long)
    speaker_ids  = torch.tensor([b["speaker_id"]  for b in batch], dtype=torch.long)

    return {
        "waveform"    : waveforms,     # (B, T_samples)
        "doa_label"   : doa_labels,    # (B, T_frames, max_speakers)
        "num_speakers": num_speakers,  # (B,)
        "speaker_id"  : speaker_ids,   # (B,)
        "f0"          : f0s,           # (B, T_frames, 1)
    }


# ─────────────────────────────────────────────────────────────────
# 9. DataLoader 팩토리
# ─────────────────────────────────────────────────────────────────

def build_dataloaders(
    cfg: DataConfig,
    speaker_map_path: Optional[str] = None,   # 호환성 유지 (스트리밍에선 미사용)
) -> Tuple["DataLoader", Optional["DataLoader"], "StreamingSpeakerMap"]:
    """
    학습 DataLoader와 StreamingSpeakerMap을 반환한다.
    검증 DataLoader 는 현재 스트리밍 전용이므로 None 반환.

    Returns:
        train_loader  : DataLoader
        valid_loader  : None (스트리밍 모드에서는 미지원)
        spk_map       : StreamingSpeakerMap (학습 중 동적 확장)
    """
    spk_map   = StreamingSpeakerMap()
    augmenter = AudioAugmenter(cfg) if cfg.augment else None
    f0_ext    = F0Extractor(
        backend=cfg.f0_backend,
        sample_rate=cfg.sample_rate,
        frame_shift_sec=cfg.frame_shift_sec,
        f0_min_hz=cfg.f0_min_hz,
        f0_max_hz=cfg.f0_max_hz,
    ) if cfg.use_f0 else None

    dataset = VoxCelebStreamingDataset(
        cfg=cfg,
        spk_map=spk_map,
        augmenter=augmenter,
        f0_ext=f0_ext,
    )

    # IterableDataset 은 shuffle 인수 사용 불가 (스트림 내부에서 처리)
    train_loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory and (cfg.num_workers > 0),
        collate_fn=collate_fn,
        # IterableDataset 전용 옵션
        prefetch_factor=2 if cfg.num_workers > 0 else None,
        persistent_workers=cfg.num_workers > 0,
    )

    logger.info(
        f"[DataLoader] 스트리밍 DataLoader 생성 완료  "
        f"batch={cfg.batch_size}, workers={cfg.num_workers}, "
        f"mix_speakers={cfg.mix_speakers}"
    )

    return train_loader, None, spk_map


# ─────────────────────────────────────────────────────────────────
# 10. 동작 확인 (단독 실행)
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import time
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = DataConfig(
        hf_dataset_name   = "N02N9/ncgm-voxceleb",
        hf_split          = "train",
        streaming         = True,
        sample_rate       = 16_000,
        chunk_duration_sec= 20.0,   # 원본 클립 ~20초에 매칭
        max_speakers      = 4,
        mix_speakers      = True,
        mix_min_speakers  = 2,
        mix_max_speakers  = 4,
        mix_buffer_size   = 32,
        use_f0            = False,
        augment           = True,
        batch_size        = 2,
        num_workers       = 0,
        shuffle_buffer    = 200,
    )

    print("=" * 58)
    print("  N02N9/ncgm-voxceleb 스트리밍 DataLoader 테스트")
    print("=" * 58)

    loader, _, spk_map = build_dataloaders(cfg)

    t0 = time.time()
    for i, batch in enumerate(loader):
        elapsed = time.time() - t0
        print(f"\n[Batch {i:02d}]  ({elapsed:.2f}s)")
        print(f"  waveform    : {batch['waveform'].shape}   dtype={batch['waveform'].dtype}")
        print(f"  doa_label   : {batch['doa_label'].shape}")
        print(f"  num_speakers: {batch['num_speakers'].tolist()}")
        print(f"  speaker_id  : {batch['speaker_id'].tolist()}")
        print(f"  f0          : {batch['f0'].shape}")
        print(f"  전역 화자 수: {spk_map.num_speakers}")

        if i >= 4:
            break
        t0 = time.time()

    print("\n[DataLoader] 테스트 완료 ✓")
