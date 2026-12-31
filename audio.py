import os
import re
import subprocess
import threading
from collections import deque
from collections.abc import Callable, Iterator
from urllib.parse import urlparse

import librosa
import numpy as np

WAV_SAMPLE_RATE = 16000
VIDEO_EXTENSIONS = {
    ".3gp",
    ".avi",
    ".flv",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".ts",
    ".webm",
    ".wmv",
}


def _is_ffmpeg_only_source(file_path: str) -> bool:
    scheme = urlparse(file_path).scheme.lower()
    return len(scheme) > 1 and scheme not in {"file"}


def _should_prefer_ffmpeg(file_path: str) -> bool:
    if _is_ffmpeg_only_source(file_path):
        return True

    parsed = urlparse(file_path)
    path = parsed.path if parsed.scheme.lower() == "file" else file_path
    return os.path.splitext(path)[1].lower() in VIDEO_EXTENSIONS


def _ffmpeg_command(file_path: str, log_level: str) -> list[str]:
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        log_level,
        "-nostdin",
        "-nostats",
        "-i",
        file_path,
        "-vn",
        "-ar",
        str(WAV_SAMPLE_RATE),
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        "-f",
        "s16le",
        "-",
    ]


def _load_audio_with_ffmpeg(file_path: str) -> np.ndarray:
    process = subprocess.Popen(
        _ffmpeg_command(file_path, "error"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout_data, stderr_data = process.communicate()

    if process.returncode != 0:
        raise RuntimeError(
            f"ffmpeg 处理失败: {stderr_data.decode('utf-8', errors='ignore')}"
        )

    return np.frombuffer(stdout_data, dtype=np.int16).astype(np.float32) / 32768.0


def load_audio(file_path: str) -> np.ndarray:
    """加载音频文件为 16kHz mono float32 ndarray。

    视频/远程输入优先使用 ffmpeg pipe，音频文件优先使用 librosa。
    """
    if _should_prefer_ffmpeg(file_path):
        return _load_audio_with_ffmpeg(file_path)

    try:
        wav_data, _ = librosa.load(file_path, sr=WAV_SAMPLE_RATE, mono=True)
        return wav_data.astype(np.float32, copy=False)
    except Exception:
        return _load_audio_with_ffmpeg(file_path)


# 128 个 32 ms 帧。管道的单次底层读取可能远小于这个长度。
_BLOCK_SAMPLES = 128 * 512
_DURATION = re.compile(rb"^\s*Duration: (\d+):(\d+):([\d.]+)")


def iter_audio_blocks(
    file_path: str,
    should_stop: Callable[[], bool],
    on_duration: Callable[[float], None],
) -> Iterator[np.ndarray]:
    """一次解码，按块交付 16 kHz 单声道音频。容器时长只用来估算进度。"""
    try:
        process = subprocess.Popen(
            _ffmpeg_command(file_path, "info"), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except FileNotFoundError:
        if _should_prefer_ffmpeg(file_path):
            raise
        # 兼容只安装了 librosa 的本地音频环境。
        wav = load_audio(file_path)
        for start in range(0, len(wav), _BLOCK_SAMPLES):
            if should_stop():
                return
            yield wav[start:start + _BLOCK_SAMPLES]
        return

    errors = deque(maxlen=8)
    finished = threading.Event()

    def drain_stderr():
        # stdout 和 stderr 必须同时消费，避免任意一端管道写满后阻塞。
        for line in process.stderr:
            errors.append(line[-512:])
            match = _DURATION.match(line)
            if match:
                h, m, s = map(float, match.groups())
                on_duration(h * 3600 + m * 60 + s)

    def interrupt_read():
        # 网络输入可能长时间卡在 read()，Windows 上也需要能中止子进程。
        while not finished.wait(0.1):
            if should_stop():
                if process.poll() is None:
                    process.kill()
                return

    stderr_reader = threading.Thread(target=drain_stderr, name="ffmpeg-stderr")
    watcher = threading.Thread(target=interrupt_read, name="ffmpeg-cancel")
    stderr_reader.start()
    watcher.start()
    try:
        while not should_stop():
            block = process.stdout.read(_BLOCK_SAMPLES * 2)
            if not block:
                break
            if len(block) % 2:
                raise RuntimeError("ffmpeg 返回了不完整的 16 位音频采样")
            yield np.frombuffer(block, dtype="<i2").astype(np.float32) / 32768.0
        if should_stop():
            return
        code = process.wait()
        stderr_reader.join()
        if code and not should_stop():
            detail = b"".join(errors).decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg 处理失败 ({code}): {detail}")
    finally:
        finished.set()
        watcher.join()
        if process.poll() is None:
            process.kill()
        process.wait()
        stderr_reader.join()
        process.stdout.close()
        process.stderr.close()
