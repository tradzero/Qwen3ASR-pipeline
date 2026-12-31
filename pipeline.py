"""按原始顺序把 CPU 预处理结果交给推理线程。"""

import queue
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext

import numpy as np

from audio import WAV_SAMPLE_RATE, iter_audio_blocks
from cache import get_cache_dir, load_preprocess_cache, preprocess_cache_writer
from config import Config
from vad import iter_vad_segments

Segment = tuple[int, int, np.ndarray]


class SegmentStream:
    def __init__(self, config: Config, canceled: Callable[[], bool], log: Callable[[str, str], None]):
        self.config = config
        self.canceled = canceled
        self.log = log
        self.batch_size = max(1, config.max_inference_batch_size)
        self._queue: queue.Queue[Segment] = queue.Queue(maxsize=self.batch_size)
        self._stop = threading.Event()
        self.duration = 0.0
        self.total = 0
        self.cache_hit = False
        self.elapsed = 0.0

    def _stopped(self) -> bool:
        return self._stop.is_set() or self.canceled()

    def _put(self, output: queue.Queue, item) -> None:
        while not self._stopped():
            try:
                output.put(item, timeout=0.1)
                return
            except queue.Full:
                continue
        raise InterruptedError("已停止预处理")

    def _duration_hint(self, seconds: float) -> None:
        self.duration = seconds

    def _read(self, output: queue.Queue) -> None:
        blocks = iter_audio_blocks(self.config.input_file, self._stopped, self._duration_hint)
        with closing(blocks):
            for block in blocks:
                self._put(output, block)
        self._put(output, None)

    def _blocks(self) -> Iterator[np.ndarray]:
        # 让 ffmpeg 在 VAD 工作时继续解码，最多预读两个 PCM 块。
        audio = queue.Queue(maxsize=2)
        reader = self._pool.submit(self._read, audio)
        while not self._stopped():
            if reader.done():
                reader.result()
            try:
                block = audio.get(timeout=0.1)
            except queue.Empty:
                continue
            if block is None:
                return
            yield block
        raise InterruptedError("已停止预处理")

    def _produce(self) -> None:
        started = time.monotonic()
        cfg = self.config
        if cfg.use_cache and cfg.refresh_cache:
            self.log("cache_refresh", "[CPU] 将重建预处理缓存")
        elif cfg.use_cache:
            cached = load_preprocess_cache(cfg)
            if cached is not None:
                self.log("cache_hit", f"[CPU] 命中预处理缓存: {get_cache_dir(cfg)}")
                self.cache_hit = True
                self.duration = cached[-1][1] / WAV_SAMPLE_RATE
                self.total = len(cached)
                for start, end, audio in cached:
                    self._put(self._queue, (start, end, audio.copy()))
                self.elapsed = time.monotonic() - started
                return
            self.log("cache_miss", "[CPU] 未命中预处理缓存，将随切片写入")

        self.log("audio_loading", f"[CPU] 流式解码和 VAD 切片: {cfg.input_file}")
        count = 0
        last_end = 0
        writer = preprocess_cache_writer(cfg) if cfg.use_cache else nullcontext()
        with writer as append:
            for segment in iter_vad_segments(self._blocks(), cfg.segment_duration, cfg.max_segment_duration):
                if append is not None:
                    append(*segment)
                self._put(self._queue, segment)
                count += 1
                last_end = segment[1]
            # 解码器被中断也会结束迭代，不能把这个 EOF 当成缓存完成信号。
            if self._stopped():
                raise InterruptedError("已停止预处理")
            if not count:
                raise RuntimeError("输入中没有可转录的音频")
        self.duration = last_end / WAV_SAMPLE_RATE
        self.total = count
        self.elapsed = time.monotonic() - started

    def __enter__(self):
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="asr-cpu")
        self._worker = self._pool.submit(self._produce)
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._pool.shutdown(wait=True)

    def batches(self) -> Iterator[list[Segment]]:
        # 首段可用就开跑。后续批次优先取已就绪的片段，慢源不必等待凑满一批。
        first = True
        while not self._stopped():
            batch = []
            deadline = None
            while len(batch) < self.batch_size and not self._stopped():
                if self._worker.done():
                    try:
                        self._worker.result()
                    except InterruptedError:
                        if self._stopped():
                            return
                        raise
                    if self._queue.empty():
                        break
                timeout = 0.1 if not batch else max(0.0, deadline - time.monotonic())
                try:
                    batch.append(self._queue.get(timeout=timeout))
                except queue.Empty:
                    if batch:
                        break
                    continue
                if deadline is None:
                    deadline = time.monotonic() + (0 if first and not self.cache_hit else 0.1)
            if self._stopped() or not batch:
                return
            yield batch
            first = False
