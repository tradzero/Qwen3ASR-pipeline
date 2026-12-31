import unittest
from unittest.mock import Mock, call, patch

import numpy as np

import vad
from audio import WAV_SAMPLE_RATE
from vad import _split_points_from_speech


def samples(seconds: float) -> int:
    return int(round(seconds * WAV_SAMPLE_RATE))


class VadSplitPointTests(unittest.TestCase):
    def test_split_uses_silence_before_next_speech_not_speech_start(self):
        total_samples = samples(103.45)
        speech_ranges = [
            (samples(44.5), samples(48.8)),
            (samples(59.5), samples(63.3)),
        ]

        split_points = _split_points_from_speech(
            total_samples,
            speech_ranges,
            samples(60),
            samples(120),
        )

        self.assertEqual(split_points[0], 0)
        self.assertEqual(split_points[-1], total_samples)
        self.assertEqual(len(split_points), 3)
        split_seconds = split_points[1] / WAV_SAMPLE_RATE
        self.assertGreater(split_seconds, 48.8)
        self.assertLess(split_seconds, 59.5)

    def test_no_speech_fallback_uses_target_duration_not_max_duration(self):
        split_points = _split_points_from_speech(
            samples(258),
            [],
            samples(60),
            samples(120),
        )

        self.assertEqual(
            [round(point / WAV_SAMPLE_RATE) for point in split_points],
            [0, 60, 120, 180, 240, 258],
        )

    def test_target_duration_is_capped_by_max_duration(self):
        split_points = _split_points_from_speech(
            samples(100),
            [],
            samples(120),
            samples(45),
        )

        self.assertEqual(
            [round(point / WAV_SAMPLE_RATE) for point in split_points],
            [0, 45, 90, 100],
        )

    def test_energy_refinement_avoids_missed_speech_near_target(self):
        wav = np.zeros(samples(100), dtype=np.float32)
        wav[samples(59.5) : samples(63.0)] = 0.5

        split_points = _split_points_from_speech(
            len(wav),
            [(samples(44.5), samples(48.8))],
            samples(60),
            samples(120),
            wav,
        )

        split_seconds = split_points[1] / WAV_SAMPLE_RATE
        self.assertLess(split_seconds, 59.5)
        self.assertGreater(split_seconds, 54.0)

    def test_prefer_clear_pause_midpoint_over_shorter_pause_and_energy_dip(self):
        wav = np.ones(samples(32), dtype=np.float32)
        wav[samples(13) : samples(14)] = 0
        speech = [(0, samples(15)), (samples(15.25), samples(16)), (samples(16.6), len(wav))]
        points = _split_points_from_speech(len(wav), speech, samples(15), samples(18), wav)
        self.assertEqual(points[1], samples(16.3))

    def test_short_pause_is_preferred_over_energy_inside_detected_speech(self):
        wav = np.ones(samples(28), dtype=np.float32)
        wav[samples(14) : samples(15)] = 0
        speech = [(0, samples(16)), (samples(16.2), len(wav))]
        points = _split_points_from_speech(len(wav), speech, samples(15), samples(18), wav)
        self.assertEqual(points[1], samples(16.1))

    def test_energy_search_stays_inside_wide_pause(self):
        wav = np.ones(samples(28), dtype=np.float32)
        wav[samples(12) : samples(13)] = 0
        speech = [(0, samples(14)), (samples(25), len(wav))]
        points = _split_points_from_speech(len(wav), speech, samples(15), samples(18), wav)
        self.assertGreater(points[1], samples(14))
        self.assertLessEqual(points[1], samples(18))

    def test_midpoint_of_multi_second_pause_is_not_pulled_to_target(self):
        speech = [(0, samples(10)), (samples(16), samples(28))]
        points = _split_points_from_speech(samples(28), speech, samples(15), samples(18))
        self.assertEqual(points, [0, samples(13), samples(28)])

    def test_pause_crossing_maximum_is_used_without_exceeding_limit(self):
        speech = [(0, samples(14.7)), (samples(15.9), samples(28))]
        points = _split_points_from_speech(samples(28), speech, samples(15), samples(15))
        self.assertEqual(points, [0, samples(15), samples(28)])

    def test_continuous_speech_falls_back_to_energy_and_reserves_tail(self):
        wav = np.ones(samples(15) + 1, dtype=np.float32)
        wav[samples(12) : samples(13)] = 0
        points = _split_points_from_speech(len(wav), [(0, len(wav))], samples(15), samples(15), wav)
        self.assertEqual(len(points), 3)
        self.assertTrue(samples(12) < points[1] < samples(13))
        self.assertGreaterEqual(len(wav) - points[1], samples(2))


class VadEngineTests(unittest.TestCase):
    def setUp(self):
        model = patch.object(vad, "_VAD_MODEL", None)
        model.start()
        self.addCleanup(model.stop)

    def test_warmup_and_inference_reuse_sequence_model_and_probabilities(self):
        wav = np.zeros(samples(20) + 17, dtype=np.float32)
        model = Mock()
        model.audio_forward.return_value = np.zeros(626, dtype=np.float32)
        primary = [{"start": samples(1), "end": samples(2)}]
        loose = [{"start": samples(18), "end": len(wav)}]
        with (
            patch.object(vad, "load_silero_vad", return_value=model) as load,
            patch("silero_vad.get_speech_timestamps_from_probs", side_effect=[primary, loose]) as post,
        ):
            vad.warmup_vad()
            ranges = vad._detect_speech_ranges(wav, vad.get_vad_model())

        load.assert_called_once_with(sequence=True, sampling_rate=WAV_SAMPLE_RATE)
        model.audio_forward.assert_called_once_with(wav, sampling_rate=WAV_SAMPLE_RATE)
        self.assertEqual([c.kwargs["threshold"] for c in post.call_args_list], [0.5, 0.35])
        for c in post.call_args_list:
            self.assertIs(c.args[0], model.audio_forward.return_value)
            self.assertEqual(c.kwargs["audio_length_samples"], len(wav))
        self.assertEqual(ranges, [(samples(1), samples(2)), (samples(18), len(wav))])

    def test_load_failure_uses_cached_torchscript(self):
        jit = Mock()
        with (
            patch.object(vad, "load_silero_vad", side_effect=[ImportError("onnxruntime"), jit]) as load,
            self.assertLogs("vad", level="WARNING"),
        ):
            vad.warmup_vad()
            engine = vad.get_vad_model()
        self.assertFalse(engine.sequence)
        self.assertIs(engine.model, jit)
        self.assertEqual(load.call_args_list, [call(sequence=True, sampling_rate=WAV_SAMPLE_RATE), call()])

    def test_sequence_failure_retries_same_audio_on_torchscript(self):
        wav = np.zeros(samples(20), dtype=np.float32)
        sequence, jit = Mock(), Mock()
        sequence.audio_forward.side_effect = RuntimeError("inference failed")
        with (
            patch.object(vad, "load_silero_vad", side_effect=[sequence, jit]),
            patch.object(vad, "get_speech_timestamps", return_value=[{"start": 0, "end": len(wav)}]) as detect,
            self.assertLogs("vad", level="WARNING"),
        ):
            ranges = vad._detect_speech_ranges(wav, vad.get_vad_model())
            self.assertIs(vad.get_vad_model().model, jit)
        detect.assert_called_once_with(wav, jit, sampling_rate=WAV_SAMPLE_RATE, **vad._PRIMARY_VAD_PARAMS)
        self.assertEqual(ranges, [(0, len(wav))])

    def test_model_failure_keeps_every_sample_and_respects_maximum(self):
        wav = np.arange(samples(24) + 7, dtype=np.float32)
        with (
            patch.object(vad, "load_silero_vad", side_effect=RuntimeError("unavailable")),
            self.assertLogs("vad", level="WARNING"),
        ):
            segments = vad.process_vad(wav, 12, 8)
        cursor = 0
        for start, end, chunk in segments:
            self.assertEqual(start, cursor)
            self.assertGreater(end, start)
            self.assertLessEqual(end - start, samples(8))
            np.testing.assert_array_equal(chunk, wav[start:end])
            cursor = end
        self.assertEqual(cursor, len(wav))

    def test_empty_and_short_audio_skip_vad(self):
        wav = np.zeros(samples(10), dtype=np.float32)
        with patch.object(vad, "get_vad_model") as load:
            self.assertEqual(vad.process_vad(wav[:0], 10, 20), [])
            [(start, end, audio)] = vad.process_vad(wav, 10, 20)
        load.assert_not_called()
        self.assertEqual((start, end), (0, len(wav)))
        self.assertIs(audio, wav)


if __name__ == "__main__":
    unittest.main()
