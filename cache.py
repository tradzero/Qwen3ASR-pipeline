import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlparse

import numpy as np

from audio import WAV_SAMPLE_RATE
from config import Config


CACHE_VERSION = 2
VAD_CACHE_VERSION = "silero-vad:stream:gap400_200_pad0:v4"


def _is_remote_source(input_file: str) -> bool:
    scheme = urlparse(input_file).scheme.lower()
    return len(scheme) > 1 and scheme != "file"


def _input_stem(input_file: str) -> str:
    parsed = urlparse(input_file)
    if _is_remote_source(input_file):
        name = os.path.basename(unquote(parsed.path.rstrip("/")))
    else:
        name = os.path.basename(input_file)
    stem = os.path.splitext(name)[0] or "input"
    stem = re.sub(r"[^A-Za-z0-9._@-]+", "_", stem).strip("._ ")
    return (stem or "input")[:80]


def _normalized_input(input_file: str) -> str:
    if _is_remote_source(input_file):
        return input_file

    local_path = _local_input_path(input_file)
    return os.path.normcase(os.path.abspath(os.path.expanduser(local_path)))


def _local_input_path(input_file: str) -> str:
    parsed = urlparse(input_file)
    if parsed.scheme.lower() != "file":
        return input_file

    local_path = unquote(parsed.path)
    if re.match(r"^/[A-Za-z]:/", local_path):
        return local_path[1:]
    return local_path


def _input_file_stat(input_file: str) -> dict[str, int | None]:
    if _is_remote_source(input_file):
        return {"size": None, "mtime_ns": None}

    try:
        stat = os.stat(_local_input_path(input_file))
    except OSError:
        return {"size": None, "mtime_ns": None}
    return {"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def _cache_metadata(config: Config) -> dict[str, object]:
    file_stat = _input_file_stat(config.input_file)
    return {
        "cache_version": CACHE_VERSION,
        "vad_cache_version": VAD_CACHE_VERSION,
        "input": _normalized_input(config.input_file),
        "input_size": file_stat["size"],
        "input_mtime_ns": file_stat["mtime_ns"],
        "sample_rate": WAV_SAMPLE_RATE,
        "segment_duration": config.segment_duration,
        "max_segment_duration": config.max_segment_duration,
    }


def get_cache_dir(config: Config) -> Path:
    metadata = _cache_metadata(config)
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return Path(config.cache_dir).expanduser() / f"{_input_stem(config.input_file)}-{digest}"


def clear_preprocess_cache(config: Config) -> None:
    cache_dir = get_cache_dir(config)
    if not cache_dir.exists():
        return
    for path in cache_dir.iterdir():
        if path.is_file():
            path.unlink()
    cache_dir.rmdir()


def load_preprocess_cache(config: Config) -> list[tuple[int, int, np.ndarray]] | None:
    cache_dir = get_cache_dir(config)
    metadata_path = cache_dir / "metadata.json"
    segments_path = cache_dir / "segments.json"
    audio_path = cache_dir / "audio.npy"
    if not metadata_path.is_file() or not segments_path.is_file() or not audio_path.is_file():
        return None

    try:
        with open(metadata_path, "r", encoding="utf-8") as file:
            cached_metadata = json.load(file)
        if cached_metadata != _cache_metadata(config):
            return None

        with open(segments_path, "r", encoding="utf-8") as file:
            ranges = json.load(file)
        # 仅读取头部和切片索引，音频数据在当前批次访问时才按需调页。
        wav = np.load(audio_path, mmap_mode="r", allow_pickle=False)
        if wav.ndim != 1 or wav.dtype != np.float32 or not len(wav):
            return None
        segments = []
        cursor = 0
        for start, end in ranges:
            if start != cursor or not start < end <= len(wav):
                return None
            segments.append((start, end, wav[start:end]))
            cursor = end
        return segments if cursor == len(wav) else None
    except (OSError, ValueError, TypeError, EOFError, IndexError):
        return None


def _write_header(file, length: int) -> int:
    # NumPy 为第一维预留了增长空间，完成后回填真实长度，无需再复制整条音轨。
    file.seek(0)
    np.lib.format.write_array_header_2_0(
        file, {"descr": "<f4", "fortran_order": False, "shape": (length,)}
    )
    return file.tell()


@contextmanager
def preprocess_cache_writer(config: Config):
    """边切边写。只有正常读到文件末尾才发布缓存，取消或异常时清理临时文件。"""
    metadata = _cache_metadata(config)
    cache_dir = get_cache_dir(config)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    ranges = []
    with TemporaryDirectory(dir=cache_dir.parent, prefix=".asr-") as tmp:
        staging = Path(tmp)
        with (staging / "audio.npy").open("wb") as audio:
            header_size = _write_header(audio, 0)

            def append(start: int, end: int, samples: np.ndarray) -> None:
                if start != (ranges[-1][1] if ranges else 0) or end - start != len(samples):
                    raise ValueError("预处理缓存的音频切片不连续")
                audio.write(np.ascontiguousarray(samples, dtype="<f4"))
                ranges.append((int(start), int(end)))

            yield append
            if not ranges:
                return
            if _write_header(audio, ranges[-1][1]) != header_size:
                raise RuntimeError("无法回填音频缓存长度")

        if _cache_metadata(config) != metadata:
            raise RuntimeError("音频输入在处理过程中发生变化，已跳过缓存写入")
        with (staging / "segments.json").open("w", encoding="utf-8") as file:
            json.dump(ranges, file)
        with (staging / "metadata.json").open("w", encoding="utf-8") as file:
            json.dump(metadata, file, ensure_ascii=False, indent=2, sort_keys=True)

        cache_dir.mkdir(parents=True, exist_ok=True)
        # metadata 是完成标记，替换到一半的缓存不会被当成完整结果。
        (cache_dir / "metadata.json").unlink(missing_ok=True)
        for name in ("audio.npy", "segments.json", "metadata.json"):
            os.replace(staging / name, cache_dir / name)


def save_preprocess_cache(
    config: Config,
    wav: np.ndarray,
    segments: list[tuple[int, int, np.ndarray]],
) -> Path:
    with preprocess_cache_writer(config) as append:
        for start, end, _ in segments:
            append(start, end, wav[start:end])
    return get_cache_dir(config)
