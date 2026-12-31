import io
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

import audio
import cache
import main
import transcribe
import vad
from audio import WAV_SAMPLE_RATE as SR
from config import Config


def result(text):
    return SimpleNamespace(text=str(text), time_stamps=None)


class StreamingVadTests(unittest.TestCase):
    def test_irregular_chunks_and_partial_last_frame_preserve_samples(self):
        rng = np.random.default_rng(42)
        with patch.object(vad._WindowVad, "detect", return_value=[]):
            self.assertEqual(list(vad.iter_vad_segments([], 4, 6)), [])
            for length in (1, 4 * SR, 4 * SR + 1, 20 * SR + 173):
                wav = rng.standard_normal(length, dtype=np.float32)
                for width in (503, 65536, length):
                    blocks = (wav[i:i + width] for i in range(0, length, width))
                    segments = list(vad.iter_vad_segments(blocks, 4, 6))
                    cursor = 0
                    for start, end, samples in segments:
                        self.assertEqual(cursor, start)
                        self.assertTrue(0 < end - start <= 6 * SR)
                        np.testing.assert_array_equal(samples, wav[start:end])
                        cursor = end
                    self.assertEqual(cursor, length)

    def test_sequence_continues_context_and_state_without_reprocessing_frames(self):
        # 强制 ONNX 调用边界、读取边界和切点三者都不同。
        frames, states = [], []

        def run(names, inputs):
            frames.extend(inputs["input"])
            states.append(float(inputs["h"].flat[0]))
            self.assertEqual(float(inputs["c"].flat[0]), -states[-1])
            return np.ones(len(inputs["input"]), np.float32), inputs["h"] + 1, inputs["c"] - 1

        model = SimpleNamespace(max_frames=53, session=SimpleNamespace(run=run))
        wav = np.arange(SR * 21 + 97, dtype=np.float32)
        with patch.object(vad, "get_vad_model", return_value=vad._VadEngine(model, True)):
            blocks = (wav[i:i + 34567] for i in range(0, len(wav), 34567))
            segments = list(vad.iter_vad_segments(blocks, 5, 6))
        self.assertGreater(len(segments), 2)
        self.assertGreater(len(states), 2)
        self.assertEqual(states, list(range(len(states))))
        frames = np.stack(frames)
        pcm = frames[:, 64:].reshape(-1)
        self.assertLess(len(pcm) - len(wav), 512)
        np.testing.assert_array_equal(pcm[:len(wav)], wav)
        np.testing.assert_array_equal(frames[1:, :64], frames[:-1, -64:])

    def test_silence_crossing_right_edge_keeps_its_midpoint(self):
        wav = np.zeros(30 * SR, np.float32)
        speech = [(0, 14 * SR), (21 * SR, len(wav))]

        def detect(window):
            return [(a, min(b, len(window))) for a, b in speech if a < len(window)]

        with patch.object(vad._WindowVad, "detect", side_effect=detect):
            first = next(vad.iter_vad_segments([wav], 15, 18))
        self.assertEqual(first[1], int(17.5 * SR))

    def test_sequence_runtime_failure_retries_current_window_with_jit(self):
        sequence = Mock(max_frames=128)
        sequence.session.run.side_effect = RuntimeError("bad session")
        jit = vad._VadEngine(Mock(), False)
        wav = np.zeros(12 * SR, np.float32)
        with (
            patch.object(vad, "get_vad_model", side_effect=[vad._VadEngine(sequence, True), jit]) as load,
            patch.object(vad, "_detect_speech_ranges", return_value=[]) as detect,
            self.assertLogs("vad", level="WARNING"),
        ):
            segments = list(vad.iter_vad_segments([wav], 3, 5))
        load.assert_called_with(force_jit=True)
        self.assertIs(detect.call_args_list[0].args[1], jit)
        self.assertEqual(segments[-1][1], len(wav))
        sequence.session.run.assert_called_once()


class StreamingJobTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.cfg = Config(
            input_file="stream.mkv", output_dir=str(Path(tmp) / "out"), cache_dir=str(Path(tmp) / "cache"),
            max_inference_batch_size=3, segment_duration=2, max_segment_duration=3,
            return_time_stamps=False, cuda_cache_policy="oom",
        )
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(vad._WindowVad, "detect", return_value=[]))
        self.model = Mock()
        self.load = self.enterContext(patch.object(transcribe, "init_model", return_value=self.model))
        self.model.transcribe.side_effect = lambda **kw: [result("ok") for _ in kw["audio"]]

    def test_first_inference_unlocks_reader_and_cache_hit_skips_decode(self):
        for parallel in (False, True):
            with self.subTest(parallel=parallel):
                self.cfg.input_file = f"stream-{parallel}.mkv"
                first_inference = threading.Event()
                vad_started = threading.Event()
                reader_running = threading.Event()
                second_window = threading.Event()
                events = []
                batches = []
                seen = []
                wav = np.arange(19 * SR + 31, dtype=np.float32)

                def read(path, stop, duration):
                    duration(10)  # 容器的时长估计可能偏小。
                    yield wav[:6 * SR]
                    self.assertTrue(vad_started.wait(3))
                    reader_running.set()
                    if not first_inference.wait(3):
                        raise AssertionError("推理在等待完整音轨")
                    yield wav[6 * SR:]

                def detect(window):
                    if not vad_started.is_set():
                        vad_started.set()
                        self.assertTrue(reader_running.wait(3))
                    else:
                        second_window.set()
                    return []

                def infer(audio, **kwargs):
                    if not batches:
                        self.assertIsNone(cache.load_preprocess_cache(self.cfg))
                        first_inference.set()
                        self.assertTrue(second_window.wait(3))
                    batches.append(len(audio))
                    seen.extend(x for x, _ in audio)
                    return [result(f"第{len(seen) - len(audio) + i}段") for i in range(len(audio))]

                self.model.transcribe.side_effect = infer
                with (
                    patch("pipeline.iter_audio_blocks", read),
                    patch.object(vad._WindowVad, "detect", side_effect=detect),
                ):
                    outputs = main.run_asr_job(self.cfg, events.append, parallel_model_load=parallel)
                np.testing.assert_array_equal(np.concatenate(seen), wav)
                self.assertEqual(batches[0], 1)
                self.assertIn(3, batches)
                self.assertTrue(all(1 <= n <= 3 for n in batches))
                steps = [e["progress"] for e in events if e["event"] == "progress"]
                for key in ("done", "percent", "elapsed_seconds"):
                    values = [e[key] for e in steps]
                    self.assertEqual(values, sorted(values))
                self.assertTrue(all(e["percent"] < 100 for e in steps[:-1]))
                self.assertEqual(steps[-1]["percent"], 100)
                self.assertEqual(steps[-1]["done"], sum(batches))
                self.assertEqual(steps[-1]["total"], sum(batches))
                self.assertTrue(Path(outputs["subtitle"]).is_file())
                cached = cache.load_preprocess_cache(self.cfg)
                self.assertIsInstance(cached[0][2], np.memmap)
                np.testing.assert_array_equal(np.concatenate([x for _, _, x in cached]), wav)
                del cached
                seen.clear()
                with patch("pipeline.iter_audio_blocks", side_effect=AssertionError("missed cache")):
                    main.run_asr_job(self.cfg, parallel_model_load=parallel)
                np.testing.assert_array_equal(np.concatenate(seen), wav)

    def test_empty_input_fails_before_loading_web_model(self):
        def empty(*args):
            yield from ()

        with patch("pipeline.iter_audio_blocks", empty), self.assertRaisesRegex(RuntimeError, "没有可转录"):
            main.run_asr_job(self.cfg, parallel_model_load=False)
        self.load.assert_not_called()
        self.assertIsNone(cache.load_preprocess_cache(self.cfg))

    def test_decode_failure_after_first_batch_does_not_publish_partial_outputs(self):
        started = threading.Event()

        def read(path, stop, duration):
            yield np.zeros(6 * SR, np.float32)
            self.assertTrue(started.wait(3))
            raise RuntimeError("late decode error")

        def infer(audio, **kwargs):
            started.set()
            return [result("text") for _ in audio]

        self.model.transcribe.side_effect = infer
        with patch("pipeline.iter_audio_blocks", read), self.assertRaisesRegex(RuntimeError, "late decode"):
            main.run_asr_job(self.cfg)
        self.assertFalse(Path(self.cfg.output_dir).exists())
        self.assertEqual(list(Path(self.cfg.cache_dir).iterdir()), [])

    def test_model_failure_or_cancel_stops_full_queues_and_closes_reader(self):
        self.cfg.max_inference_batch_size = 1
        for cancel in (True, False):
            token = SimpleNamespace(is_canceled=False)
            closed = threading.Event()
            ahead = threading.Event()
            reads = []

            def read(path, stop, duration):
                try:
                    for i in range(100):
                        reads.append(i)
                        if i == 5:
                            ahead.set()
                        yield np.zeros(2 * SR, np.float32)
                finally:
                    closed.set()

            def infer(**kwargs):
                self.assertTrue(ahead.wait(3))
                if cancel:
                    token.is_canceled = True
                    return [result("cancel")]
                raise ValueError("inference failed")

            self.model.transcribe.side_effect = infer
            error = transcribe.TranscriptionCanceled if cancel else ValueError
            with patch("pipeline.iter_audio_blocks", read), self.assertRaises(error):
                main.run_asr_job(self.cfg, cancel_token=token)
            self.assertTrue(closed.is_set())
            self.assertLess(len(reads), 12)
            self.assertEqual(list(Path(self.cfg.cache_dir).iterdir()), [])
            self.assertFalse(Path(self.cfg.output_dir).exists())

    def test_cancel_kills_blocked_ffmpeg_read(self):
        token = SimpleNamespace(is_canceled=False)
        killed = threading.Event()
        process = Mock()
        process.stderr = io.BytesIO(b"")
        process.poll.return_value = None
        process.kill.side_effect = killed.set

        def blocked(n):
            token.is_canceled = True
            self.assertTrue(killed.wait(3))
            return b""

        process.stdout.read.side_effect = blocked
        with patch.object(audio.subprocess, "Popen", return_value=process), self.assertRaises(main.AsrJobCanceled):
            main.run_asr_job(self.cfg, cancel_token=token, parallel_model_load=False)
        self.assertTrue(killed.is_set())
        process.wait.assert_called()
        self.load.assert_not_called()

    def test_failed_refresh_keeps_previous_complete_cache(self):
        wav = np.ones(3 * SR, np.float32)
        cache.save_preprocess_cache(self.cfg, wav, [(0, len(wav), wav)])
        self.cfg.refresh_cache = True

        with (
            patch("pipeline.iter_audio_blocks", side_effect=RuntimeError("bad file")),
            self.assertRaisesRegex(RuntimeError, "bad file"),
        ):
            main.run_asr_job(self.cfg, parallel_model_load=False)
        [(start, end, samples)] = cache.load_preprocess_cache(self.cfg)
        self.assertEqual((start, end), (0, len(wav)))
        np.testing.assert_array_equal(samples, wav)
        del samples

    def test_no_cache_and_missing_transcript_fail_before_output(self):
        self.cfg.use_cache = False
        self.model.transcribe.side_effect = lambda **kwargs: []

        def read(*args):
            yield np.ones(SR, np.float32)

        with patch("pipeline.iter_audio_blocks", read), self.assertRaisesRegex(RuntimeError, "结果数量异常"):
            main.run_asr_job(self.cfg)
        self.assertFalse(Path(self.cfg.output_dir).exists())
        self.assertFalse(Path(self.cfg.cache_dir).exists())

    def test_oom_retries_in_order_with_global_progress(self):
        events = []

        def infer(audio, **kwargs):
            if len(audio) > 1:
                raise torch.cuda.OutOfMemoryError()
            return [result(int(audio[0][0][0]))]

        self.model.transcribe.side_effect = infer
        progress = transcribe.TranscriptionProgress(events.append)
        progress.total = 4
        segments = [(i, i + 1, np.array([i], np.float32)) for i in range(4)]
        with patch("transcribe.gc.collect"):
            for batch in [segments[:1], segments[1:]]:
                texts, _ = transcribe.transcribe_segments(self.model, batch, progress=progress)
                self.assertEqual(texts, [str(s) for s, _, _ in batch])
        self.assertEqual([e["progress"]["done"] for e in events], [0, 1, 1, 1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
