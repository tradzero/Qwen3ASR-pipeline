import argparse
import multiprocessing as mp
import os
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import unquote, urlparse

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from config import Config


ProgressCallback = Callable[[dict[str, Any]], None]


class AsrJobCanceled(Exception):
    pass


def configure_runtime() -> None:
    """在导入 vLLM 前固定 multiprocessing 启动方式。"""
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass


def parse_args() -> Config:
    defaults = Config()
    parser = argparse.ArgumentParser(description="Qwen3-ASR 长视频转录工具")
    parser.add_argument("-i", "--input", required=True, help="输入视频/音频文件路径")
    parser.add_argument("-o", "--output-dir", default=defaults.output_dir, help="输出目录 (默认: ./output)")
    parser.add_argument("--srt", dest="save_srt", action="store_true", default=defaults.save_srt, help="输出 SRT 字幕文件 (默认开启)")
    parser.add_argument("--no-srt", dest="save_srt", action="store_false", help="不输出 SRT 字幕文件")
    parser.add_argument("--model", default=defaults.model, help="ASR 主模型名称或本地路径")
    parser.add_argument("--aligner-model", default=defaults.forced_aligner_model, help="ForcedAligner 模型名称或本地路径；设为空字符串可关闭")
    parser.add_argument("--timestamps", dest="return_time_stamps", action="store_true", default=defaults.return_time_stamps, help="启用 ForcedAligner 时间戳 (默认开启)")
    parser.add_argument("--no-timestamps", dest="return_time_stamps", action="store_false", help="关闭 ForcedAligner 时间戳，SRT 回退到 VAD 段落级时间")
    parser.add_argument("--language", default=defaults.language, help=f"语言 (默认: {defaults.language or '自动检测'}；auto=自动检测)")
    parser.add_argument("--backend", choices=("auto", "vllm", "transformers"), default=defaults.backend, help="推理后端 (默认: auto；Windows 自动使用 transformers)")
    parser.add_argument("--device-map", default=defaults.device_map, help="transformers 后端设备映射 (默认: cuda:0)")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default=defaults.dtype, help="transformers/ForcedAligner dtype (默认: bfloat16)")
    parser.add_argument("--gpu-mem", type=float, default=defaults.gpu_memory_utilization, help="vLLM GPU 显存利用率 (默认: 0.5；transformers 后端不使用)")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=defaults.max_inference_batch_size,
        help=f"最大推理批大小 (默认: {defaults.max_inference_batch_size}，显存不足时可降为 1)",
    )
    parser.add_argument("--max-tokens", type=int, default=defaults.max_new_tokens, help=f"最大生成 token 数 (默认: {defaults.max_new_tokens})")
    parser.add_argument(
        "--cuda-cache-policy",
        choices=("batch", "oom"),
        default=defaults.cuda_cache_policy,
        help=f"CUDA cache 清理策略 (默认: {defaults.cuda_cache_policy}; batch=每批清理, oom=仅 OOM/重试时清理)",
    )
    parser.add_argument("--segment-duration", type=int, default=defaults.segment_duration, help=f"VAD 目标切片长度/秒 (默认: {defaults.segment_duration})")
    parser.add_argument("--max-segment", type=int, default=defaults.max_segment_duration, help=f"VAD 切片上限/秒 (默认: {defaults.max_segment_duration})")
    parser.add_argument("--cache-dir", default=defaults.cache_dir, help="音频/VAD 预处理缓存目录 (默认: ./cache)")
    parser.add_argument("--no-cache", dest="use_cache", action="store_false", default=defaults.use_cache, help="关闭音频/VAD 预处理缓存")
    parser.add_argument("--refresh-cache", action="store_true", default=defaults.refresh_cache, help="忽略并重建当前输入的音频/VAD 缓存")
    parser.add_argument("--srt-max-chars", type=int, default=defaults.srt_max_chars, help="单条 SRT 字幕最大字符数 (默认: 42)")
    parser.add_argument("--srt-max-duration", type=float, default=defaults.srt_max_duration, help="单条 SRT 字幕最长秒数 (默认: 6.0)")

    args = parser.parse_args()
    return Config(
        input_file=args.input,
        output_dir=args.output_dir,
        save_srt=args.save_srt,
        model=args.model,
        forced_aligner_model=args.aligner_model or None,
        return_time_stamps=args.return_time_stamps,
        language=None if str(args.language or "").lower() == "auto" else args.language,
        backend=args.backend,
        device_map=args.device_map,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_mem,
        max_inference_batch_size=args.batch_size,
        max_new_tokens=args.max_tokens,
        cuda_cache_policy=args.cuda_cache_policy,
        segment_duration=args.segment_duration,
        max_segment_duration=args.max_segment,
        use_cache=args.use_cache,
        cache_dir=args.cache_dir,
        refresh_cache=args.refresh_cache,
        srt_max_chars=args.srt_max_chars,
        srt_max_duration=args.srt_max_duration,
    )


def get_input_stem(input_file: str) -> str:
    parsed = urlparse(input_file)
    if len(parsed.scheme) > 1 and parsed.scheme.lower() not in {"", "file"}:
        path = unquote(parsed.path.rstrip("/"))
        stem = os.path.splitext(os.path.basename(path))[0]
        return stem or "transcription"
    return os.path.splitext(os.path.basename(input_file))[0]


def _is_cancel_requested(cancel_token: object | None) -> bool:
    return bool(cancel_token is not None and getattr(cancel_token, "is_canceled", False))


def _raise_if_canceled(cancel_token: object | None) -> None:
    if _is_cancel_requested(cancel_token):
        raise AsrJobCanceled("ASR 任务已取消")


def run_asr_job(
    config: Config,
    progress_callback: ProgressCallback | None = None,
    cancel_token: object | None = None,
    parallel_model_load: bool = True,
) -> dict[str, str]:
    from cache import get_cache_dir
    from output import save_srt, save_txt
    from pipeline import SegmentStream
    from transcribe import TranscriptionProgress, init_model, transcribe_segments

    input_name = get_input_stem(config.input_file)
    use_model_time_stamps = config.return_time_stamps and bool(config.forced_aligner_model)
    t_start = time.monotonic()
    artifacts: dict[str, str] = {}

    def notify(
        event: str,
        stage: str,
        message: str | None = None,
        progress: dict[str, Any] | None = None,
        artifact: dict[str, str] | None = None,
    ) -> None:
        if progress_callback is None:
            return
        progress_callback(
            {
                "event": event,
                "stage": stage,
                "message": message,
                "progress": progress,
                "artifact": artifact,
            }
        )

    def emit_log(stage: str, message: str) -> None:
        print(message)
        notify("log", stage, message)

    def load_model():
        _raise_if_canceled(cancel_token)
        emit_log("model_loading", f"[GPU] 请求后端: {config.backend}")
        emit_log("model_loading", f"[GPU] 加载 ASR 模型: {config.model}")
        if use_model_time_stamps:
            emit_log("model_loading", f"[GPU] 加载对齐模型: {config.forced_aligner_model}")
        model = init_model(config)
        emit_log("model_ready", "[GPU] 模型加载完成")
        return model

    _raise_if_canceled(cancel_token)
    texts, time_stamps, seg_ranges = [], [], []
    progress = None
    with SegmentStream(config, lambda: _is_cancel_requested(cancel_token), emit_log) as stream:
        # CLI 并行加载模型。Web 先验证能取得首段，后续解码与推理重叠。
        model = load_model() if parallel_model_load else None
        for batch in stream.batches():
            _raise_if_canceled(cancel_token)
            if model is None:
                model = load_model()
            if progress is None:
                emit_log("transcribing", f"[ASR] 首批就绪，距任务开始 {time.monotonic() - t_start:.2f}s")
                progress = TranscriptionProgress(progress_callback)
            progress.total = stream.total
            progress.duration = stream.duration
            batch_texts, batch_times = transcribe_segments(
                model, batch, config.language,
                batch_size=config.max_inference_batch_size,
                return_time_stamps=use_model_time_stamps,
                cuda_cache_policy=config.cuda_cache_policy,
                progress=progress,
                cancel_token=cancel_token,
            )
            texts.extend(batch_texts)
            time_stamps.extend(batch_times)
            seg_ranges.extend((start, end) for start, end, _ in batch)

    _raise_if_canceled(cancel_token)
    if progress is None or len(texts) != stream.total:
        raise RuntimeError("音频切片与推理结果数量不一致")
    if not progress.total:
        progress.total = stream.total
        progress.report(progress.done, 0, "[ASR] 全部切片推理完成")
    emit_log(
        "cpu_done",
        f"[CPU] 音频 {stream.duration:.1f}s，切片完成: {stream.total} 段，含等待队列耗时 {stream.elapsed:.2f}s",
    )
    if config.use_cache and not stream.cache_hit:
        emit_log("cache_save", f"[CPU] 预处理缓存已保存: {get_cache_dir(config)}")
    emit_log("transcribed", f"[ASR] 推理完成，含等待切片耗时 {time.monotonic() - progress.started:.1f}s")

    # --- 输出 ---
    _raise_if_canceled(cancel_token)
    os.makedirs(config.output_dir, exist_ok=True)
    txt_path = os.path.join(config.output_dir, f"{input_name}.txt")
    save_txt(texts, txt_path)
    artifacts["transcript"] = txt_path
    emit_log("output", f"[输出] 文本已保存: {txt_path}")
    notify("artifact", "output", f"[输出] 文本已保存: {txt_path}", artifact={"name": "transcript", "kind": "txt", "path": txt_path})

    if config.save_srt:
        _raise_if_canceled(cancel_token)
        srt_path = os.path.join(config.output_dir, f"{input_name}.srt")
        save_srt(
            texts,
            seg_ranges,
            srt_path,
            time_stamps=time_stamps,
            max_caption_chars=config.srt_max_chars,
            max_caption_duration=config.srt_max_duration,
        )
        artifacts["subtitle"] = srt_path
        emit_log("output", f"[输出] 字幕已保存: {srt_path}")
        notify("artifact", "output", f"[输出] 字幕已保存: {srt_path}", artifact={"name": "subtitle", "kind": "srt", "path": srt_path})

    emit_log("finished", f"[完成] 总耗时 {time.monotonic() - t_start:.1f}s")
    return artifacts


def run(config: Config) -> None:
    run_asr_job(config)


if __name__ == "__main__":
    configure_runtime()
    config = parse_args()
    run(config)
