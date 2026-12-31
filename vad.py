import logging
import threading
from bisect import bisect_right
from functools import partial
from typing import Any, NamedTuple

import numpy as np
from silero_vad import get_speech_timestamps, load_silero_vad

from audio import WAV_SAMPLE_RATE


logger = logging.getLogger(__name__)


class _VadEngine(NamedTuple):
    model: Any
    sequence: bool


_VAD_MODEL: _VadEngine | None = None
_VAD_MODEL_LOCK = threading.Lock()
# 切片保留全部音频。检测阶段不向两端扩张，避免两处相邻语音吞掉短停顿。
_PRIMARY_VAD_PARAMS = {
    "threshold": 0.5,
    "min_speech_duration_ms": 200,
    "min_silence_duration_ms": 200,
    "speech_pad_ms": 0,
}
_LOOSE_VAD_PARAMS = {
    **_PRIMARY_VAD_PARAMS,
    "threshold": 0.35,
}
_MIN_SPLIT_SILENCE_MS = 200
_PREFERRED_SILENCE_MS = 400
_ENERGY_SEARCH_RADIUS_MS = 5000
_ENERGY_FRAME_MS = 120
_ENERGY_HOP_MS = 50


def get_vad_model(*, force_jit: bool = False) -> _VadEngine:
    global _VAD_MODEL
    with _VAD_MODEL_LOCK:
        if _VAD_MODEL is not None and not (force_jit and _VAD_MODEL.sequence):
            return _VAD_MODEL
        if not force_jit:
            try:
                model = load_silero_vad(sequence=True, sampling_rate=WAV_SAMPLE_RATE)
                _VAD_MODEL = _VadEngine(model, True)
                return _VAD_MODEL
            except Exception as exc:
                logger.warning("Silero ONNX Sequence 加载失败，回退到 TorchScript: %s", exc)
        _VAD_MODEL = _VadEngine(load_silero_vad(), False)
        return _VAD_MODEL


def warmup_vad() -> None:
    get_vad_model()


def _seconds_to_samples(seconds: float | int) -> int:
    return max(1, int(round(float(seconds) * WAV_SAMPLE_RATE)))


def _milliseconds_to_samples(milliseconds: float | int) -> int:
    return max(1, int(round(float(milliseconds) * WAV_SAMPLE_RATE / 1000)))


def _normalize_speech_ranges(
    speech_timestamps: list[dict[str, int]],
    total_samples: int,
) -> list[tuple[int, int]]:
    ranges = []
    for ts in speech_timestamps:
        start = max(0, min(total_samples, int(ts["start"])))
        end = max(0, min(total_samples, int(ts["end"])))
        if end > start:
            ranges.append((start, end))

    ranges.sort()
    merged: list[tuple[int, int]] = []
    for start, end in ranges:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def _speech_coverage(speech_ranges: list[tuple[int, int]], total_samples: int) -> float:
    if total_samples <= 0:
        return 0.0
    speech_samples = sum(end - start for start, end in speech_ranges)
    return speech_samples / total_samples


def _silence_ranges_from_speech(
    speech_ranges: list[tuple[int, int]],
    total_samples: int,
) -> list[tuple[int, int]]:
    silence_ranges = []
    cursor = 0
    for start, end in speech_ranges:
        if start > cursor:
            silence_ranges.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < total_samples:
        silence_ranges.append((cursor, total_samples))
    return silence_ranges


def _choose_silence_split(
    target: int,
    lower: int,
    upper: int,
    silence_ranges: list[tuple[int, int]],
    wav: np.ndarray | None,
) -> int | None:
    """优先选明显停顿的中点。首尾或过长的静音可能包含漏检语音，只在区间内细调。"""
    minimum = _milliseconds_to_samples(_MIN_SPLIT_SILENCE_MS)
    preferred = _milliseconds_to_samples(_PREFERRED_SILENCE_MS)
    wide_gap = 2 * _milliseconds_to_samples(_ENERGY_SEARCH_RADIUS_MS)
    # 区间已按时间排序，长录音无需从头反复扫描。
    first = bisect_right(silence_ranges, lower, key=lambda gap: gap[1])
    best = None
    best_score = None
    for i in range(first, len(silence_ranges)):
        start, end = silence_ranges[i]
        if start >= upper:
            break
        if end - start < minimum:
            continue
        # 在停顿两端都留出余量，尤其是静音区间横跨切片上限时。
        margin = min(minimum, (end - start) // 2)
        lo = max(lower, start + margin)
        hi = min(upper, end - margin)
        if lo > hi:
            continue
        refine = start == 0 or (wav is not None and end == len(wav)) or end - start >= wide_gap
        point = target if refine else (start + end) // 2
        point = min(max(point, lo), hi)

        score = (end - start < preferred, abs(point - target))
        if best_score is None or score < best_score:
            best_score = score
            best = (point, lo, hi, refine)

    if best is None:
        return None
    point, lo, hi, refine = best
    return _refine_split_by_energy(wav, point, lo, hi) if refine else point


def _refine_split_by_energy(
    wav: np.ndarray | None,
    target: int,
    lower: int,
    upper: int,
) -> int:
    if wav is None or len(wav) == 0 or upper <= lower:
        return target

    search_radius = _milliseconds_to_samples(_ENERGY_SEARCH_RADIUS_MS)
    frame_samples = _milliseconds_to_samples(_ENERGY_FRAME_MS)
    hop_samples = _milliseconds_to_samples(_ENERGY_HOP_MS)
    search_lower = max(lower, target - search_radius)
    search_upper = min(upper, target + search_radius, len(wav))
    if search_upper <= search_lower:
        return target

    half_frame = max(1, frame_samples // 2)
    best_point = target
    best_score: tuple[float, int] | None = None
    for point in range(search_lower, search_upper + 1, hop_samples):
        start = max(0, point - half_frame)
        end = min(len(wav), point + half_frame)
        if end <= start:
            continue

        frame = wav[start:end].astype(np.float32, copy=False)
        energy = float(np.mean(frame * frame))
        score = (energy, abs(point - target))
        if best_score is None or score < best_score:
            best_score = score
            best_point = point

    return int(best_point)


def _split_points_from_speech(
    total_samples: int,
    speech_ranges: list[tuple[int, int]],
    segment_samples: int,
    max_samples: int,
    wav: np.ndarray | None = None,
) -> list[int]:
    if total_samples <= 0:
        return []

    max_samples = max(1, max_samples)
    target_samples = max(1, min(segment_samples, max_samples))
    silences = _silence_ranges_from_speech(speech_ranges, total_samples) if speech_ranges else []
    min_segment = max(1, min(target_samples // 2, 10 * WAV_SAMPLE_RATE))
    min_tail = min(min_segment, 2 * WAV_SAMPLE_RATE)
    split_points = [0]
    current = 0
    while current + target_samples < total_samples:
        target = current + target_samples
        # 留出尾段，避免把最后几个采样点单独送给 ASR。
        upper = min(current + max_samples, total_samples - min_tail)
        lower = min(current + min_segment, upper)
        split = _choose_silence_split(target, lower, upper, silences, wav)
        if split is None:
            split = _refine_split_by_energy(wav, min(target, upper), lower, upper)
        split_points.append(split)
        current = split

    split_points.append(total_samples)
    return split_points


def _segments_from_split_points(
    wav: np.ndarray,
    split_points: list[int],
) -> list[tuple[int, int, np.ndarray]]:
    segments = []
    for index in range(len(split_points) - 1):
        start, end = int(split_points[index]), int(split_points[index + 1])
        if end > start:
            segments.append((start, end, wav[start:end]))
    return segments


def _detect_speech_ranges(wav: np.ndarray, engine: _VadEngine) -> list[tuple[int, int]]:
    if engine.sequence:
        try:
            from silero_vad import get_speech_timestamps_from_probs

            # 与 get_speech_timestamps_sequence 共用后处理。低覆盖率时只重算阈值，
            # 不再为同一条长录音做第二次推理。最后一帧可能有零填充。
            probs = engine.model.audio_forward(wav, sampling_rate=WAV_SAMPLE_RATE)
            timestamps = partial(
                get_speech_timestamps_from_probs,
                probs,
                audio_length_samples=len(wav),
                sampling_rate=WAV_SAMPLE_RATE,
            )
        except Exception as exc:
            logger.warning("Silero ONNX Sequence 推理失败，回退到 TorchScript: %s", exc)
            engine = get_vad_model(force_jit=True)
    if not engine.sequence:
        timestamps = partial(get_speech_timestamps, wav, engine.model, sampling_rate=WAV_SAMPLE_RATE)

    primary = timestamps(**_PRIMARY_VAD_PARAMS)
    ranges = _normalize_speech_ranges(primary, len(wav))
    if _speech_coverage(ranges, len(wav)) >= 0.15:
        return ranges
    return _normalize_speech_ranges(primary + timestamps(**_LOOSE_VAD_PARAMS), len(wav))


def process_vad(
    wav: np.ndarray,
    segment_duration: int = 120,
    max_segment_duration: int = 180,
) -> list[tuple[int, int, np.ndarray]]:
    """按原始采样位置连续切片，停顿不足或检测失败时使用低能量切点。"""
    segment_samples = _seconds_to_samples(segment_duration)
    max_samples = _seconds_to_samples(max_segment_duration)
    if not len(wav):
        return []
    if len(wav) <= min(segment_samples, max_samples):
        return [(0, len(wav), wav)]

    try:
        speech_ranges = _detect_speech_ranges(wav, get_vad_model())
    except Exception as exc:
        logger.warning("Silero VAD 不可用，回退到低能量切片: %s", exc)
        speech_ranges = []

    points = _split_points_from_speech(len(wav), speech_ranges, segment_samples, max_samples, wav)
    return _segments_from_split_points(wav, points)
