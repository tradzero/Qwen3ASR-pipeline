from __future__ import annotations

import gc
import os
import platform
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

if TYPE_CHECKING:
    from qwen_asr import Qwen3ASRModel

from audio import WAV_SAMPLE_RATE
from config import DEFAULT_ASR_MODEL, Config


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_LOCAL_MODEL_DIR = PROJECT_ROOT / "models"
USER_LOCAL_MODEL_DIR = Path.home() / "models"
VALID_BACKENDS = {"auto", "vllm", "transformers"}
_MODEL_CACHE: dict[tuple[Any, ...], Qwen3ASRModel] = {}
_MODEL_CACHE_LOCK = threading.Lock()


class TranscriptionCanceled(Exception):
    pass


ProgressCallback = Callable[[dict[str, Any]], None]


def _is_cancel_requested(cancel_token: object | None) -> bool:
    return bool(cancel_token is not None and getattr(cancel_token, "is_canceled", False))


def _raise_if_canceled(cancel_token: object | None) -> None:
    if _is_cancel_requested(cancel_token):
        raise TranscriptionCanceled("ASR 推理已取消")


def _torch_dtype(dtype: str) -> torch.dtype:
    normalized = dtype.lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"不支持的 dtype: {dtype}")


def select_backend(requested_backend: str) -> str:
    backend = requested_backend.lower()
    if backend not in VALID_BACKENDS:
        raise ValueError(f"不支持的 backend: {requested_backend}")
    if backend == "auto":
        return "transformers" if platform.system() == "Windows" else "vllm"
    return backend


def _looks_like_forced_aligner(model: str | None) -> bool:
    return bool(model and "forcedaligner" in model.replace("_", "").replace("-", "").lower())


def resolve_model_source(model: str | None) -> str | None:
    """优先复用本地预下载模型目录，避免重复从 HuggingFace 拉取。"""
    if not model:
        return None

    explicit_path = Path(model).expanduser()
    if model.startswith((".", "/", "~")) or explicit_path.exists():
        return str(explicit_path)

    if model.count("/") != 1:
        return model

    model_dir_name = model.rsplit("/", 1)[-1]
    for model_root in (DEFAULT_LOCAL_MODEL_DIR, USER_LOCAL_MODEL_DIR):
        local_candidate = model_root / model_dir_name
        if local_candidate.is_dir():
            return str(local_candidate)

    return model


def init_model(config: Config, use_cache: bool = True) -> Qwen3ASRModel:
    """初始化 ASR 模型。"""
    from qwen_asr import Qwen3ASRModel

    asr_model = config.model
    forced_aligner_model = config.forced_aligner_model
    selected_backend = select_backend(config.backend)

    if _looks_like_forced_aligner(asr_model):
        print(
            "[配置] ForcedAligner 是时间戳对齐模型，不能单独做 ASR；"
            f"已将 {asr_model} 作为对齐模型，并使用 {DEFAULT_ASR_MODEL} 作为 ASR 主模型。"
        )
        forced_aligner_model = asr_model
        asr_model = DEFAULT_ASR_MODEL

    model_source = resolve_model_source(asr_model)
    if model_source != asr_model:
        print(f"[GPU] 检测到本地预下载模型，优先使用: {model_source}")

    print(f"[GPU] 推理后端: {selected_backend}")

    common_kwargs: dict[str, Any] = dict(
        max_inference_batch_size=config.max_inference_batch_size,
        max_new_tokens=config.max_new_tokens,
    )

    aligner_source = None
    if config.return_time_stamps and forced_aligner_model:
        aligner_source = resolve_model_source(forced_aligner_model)
        if aligner_source != forced_aligner_model:
            print(f"[GPU] 检测到本地预下载对齐模型，优先使用: {aligner_source}")
        common_kwargs["forced_aligner"] = aligner_source
        common_kwargs["forced_aligner_kwargs"] = dict(
            dtype=_torch_dtype(config.dtype),
            device_map=config.device_map,
        )

    cache_key = (
        selected_backend,
        model_source,
        aligner_source if config.return_time_stamps else None,
        config.return_time_stamps,
        config.device_map,
        config.dtype,
        config.gpu_memory_utilization,
        config.max_inference_batch_size,
        config.max_new_tokens,
    )

    def load_model() -> Qwen3ASRModel:
        if selected_backend == "transformers":
            return Qwen3ASRModel.from_pretrained(
                model_source,
                dtype=_torch_dtype(config.dtype),
                device_map=config.device_map,
                **common_kwargs,
            )

        try:
            return Qwen3ASRModel.LLM(
                model=model_source,
                gpu_memory_utilization=config.gpu_memory_utilization,
                **common_kwargs,
            )
        except ImportError as exc:
            if config.backend.lower() == "auto":
                print(f"[GPU] vLLM 后端不可用，回退到 transformers: {exc}")
                return Qwen3ASRModel.from_pretrained(
                    model_source,
                    dtype=_torch_dtype(config.dtype),
                    device_map=config.device_map,
                    **common_kwargs,
                )
            raise ImportError(
                "vLLM 后端在当前环境不可用。Windows 原生环境通常缺少 vllm._C，"
                "请改用 --backend transformers，或在 WSL/Linux/Docker 中运行 --backend vllm。"
            ) from exc

    if not use_cache:
        return load_model()

    with _MODEL_CACHE_LOCK:
        cached_model = _MODEL_CACHE.get(cache_key)
        if cached_model is not None:
            print("[GPU] 复用已预热模型")
            return cached_model
        _MODEL_CACHE.clear()
        clear_model_cache()
        model = load_model()
        _MODEL_CACHE[cache_key] = model
        return model


def clear_model_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class TranscriptionProgress:
    """多批共享一个计时器。切片总数未知时按已转录的音频时长估算进度。"""

    def __init__(self, callback: ProgressCallback | None):
        self.callback = callback
        self.started = time.monotonic()
        self.done = 0
        self.total = 0
        self.duration = 0.0
        self.samples = 0
        self.percent = 0.0

    def report(self, done: int, batch_size: int, message: str = "") -> None:
        elapsed = time.monotonic() - self.started
        total = self.total
        if self.duration:
            fraction = self.samples / WAV_SAMPLE_RATE / self.duration
        else:
            fraction = done / total if total else 0
        if total and done == total:
            self.percent = 100.0
        else:
            self.percent = max(self.percent, min(99.0, fraction * 100))
        eta = elapsed * (1 / fraction - 1) if 0 < fraction < 1 and self.percent < 100 else None
        if not message:
            count = f"{done}/{total}" if total else str(done)
            remaining = f"{eta:.1f}s" if eta is not None else "--"
            message = (
                f"[ASR] 已完成 {count} 段，下一批 {batch_size} 段，"
                f"耗时 {elapsed:.1f}s，预计剩余 {remaining}"
            )
        print(message)
        if self.callback:
            self.callback({
                "event": "progress",
                "stage": "transcribing",
                "message": message,
                "progress": {
                    "done": done, "total": total, "percent": self.percent,
                    "elapsed_seconds": elapsed, "eta_seconds": eta, "batch_size": batch_size,
                },
            })


def transcribe_segments(
    model: Qwen3ASRModel,
    segments: list[tuple[int, int, np.ndarray]],
    language: str | None = None,
    batch_size: int = 0,
    return_time_stamps: bool = False,
    cuda_cache_policy: str = "batch",
    progress_callback: ProgressCallback | None = None,
    cancel_token: object | None = None,
    progress: TranscriptionProgress | None = None,
) -> tuple[list[str], list[list[Any] | None]]:
    """批量转录所有切片，返回有序文本和模型时间戳。"""
    normalized_cache_policy = cuda_cache_policy.lower()
    if normalized_cache_policy not in {"batch", "oom"}:
        raise ValueError(f"不支持的 CUDA cache 清理策略: {cuda_cache_policy}")

    audio_inputs = [(seg, WAV_SAMPLE_RATE) for _, _, seg in segments]
    total = len(audio_inputs)
    if progress is None:
        progress = TranscriptionProgress(progress_callback)
        progress.total = total
    if not progress.done:
        print(f"[ASR] CUDA cache policy={normalized_cache_policy}")

    def collect_outputs(results) -> tuple[list[str], list[list[Any] | None]]:
        texts = [getattr(r, "text", "") for r in results]
        time_stamps = [getattr(r, "time_stamps", None) for r in results]
        return texts, time_stamps

    def clear_cuda_cache() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def cuda_peak_text() -> str:
        if not torch.cuda.is_available():
            return ""
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        reserved_gb = torch.cuda.memory_reserved() / 1024**3
        return f", CUDA peak={peak_gb:.1f}GiB, reserved={reserved_gb:.1f}GiB"

    def infer(batch_audio):
        results = model.transcribe(
            audio=batch_audio, language=language, return_time_stamps=return_time_stamps,
        )
        if len(results) != len(batch_audio):
            raise RuntimeError(f"ASR 结果数量异常，提交 {len(batch_audio)} 段，返回 {len(results)} 段")
        return results

    def run_transcribe(batch_audio):
        started_done = progress.done
        _raise_if_canceled(cancel_token)
        progress.report(started_done, len(batch_audio))
        _raise_if_canceled(cancel_token)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        batch_oom = False
        try:
            results = infer(batch_audio)
            _raise_if_canceled(cancel_token)
            progress.samples += sum(len(wav) for wav, _ in batch_audio)
            progress.done += len(batch_audio)
            progress.report(progress.done, len(batch_audio), f"[ASR] batch 完成{cuda_peak_text()}")
            return results
        except torch.cuda.OutOfMemoryError:
            batch_oom = True
            message = f"[ASR] batch OOM{cuda_peak_text()}"
            progress.report(started_done, len(batch_audio), message)
            clear_cuda_cache()
            if len(batch_audio) == 1:
                raise RuntimeError(
                    "CUDA 显存不足。请尝试加 --batch-size 1 --segment-duration 45 "
                    "--max-segment 60，或临时加 --no-timestamps 关闭 ForcedAligner 时间戳。"
                )
            print("[ASR] 当前 batch 显存不足，自动降到单段重试...")
            retry_results = []
            for retry_index, single_audio in enumerate(batch_audio, start=1):
                _raise_if_canceled(cancel_token)
                clear_cuda_cache()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                retry_results.extend(infer([single_audio]))
                _raise_if_canceled(cancel_token)
                progress.samples += len(single_audio[0])
                progress.done += 1
                message = f"[ASR] 单段重试完成 [{retry_index}/{len(batch_audio)}]{cuda_peak_text()}"
                progress.report(progress.done, 1, message)
            return retry_results
        finally:
            if normalized_cache_policy == "batch" or batch_oom:
                clear_cuda_cache()

    if not total:
        return [], []
    if batch_size <= 0 or total <= batch_size:
        return collect_outputs(run_transcribe(audio_inputs))

    all_texts: list[str] = []
    all_time_stamps: list[list[Any] | None] = []
    for i in range(0, total, batch_size):
        texts, time_stamps = collect_outputs(run_transcribe(audio_inputs[i:i + batch_size]))
        all_texts.extend(texts)
        all_time_stamps.extend(time_stamps)
    return all_texts, all_time_stamps
