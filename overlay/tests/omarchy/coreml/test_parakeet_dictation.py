# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Focused tests for the arbitrary-audio Parakeet dictation module.

Chunk planning, waveform validation, cancellation-before-start, probe
facts, acceptance receipts, and the resampler's host-visible contract
are covered without the ANE. The full-pipeline tests run only where
the qualified ANE/Vulkan runtime is installed and skip elsewhere with
named reasons; the fixture oracle transcript must match through the
dictation path exactly as it does through the CLI.
"""

import math
import sys
import threading
import unittest
from pathlib import Path

try:
    from _bootstrap import _TOOLS  # plain-script execution
except ImportError:  # package discovery (omarchy.coreml.*)
    from ._bootstrap import _TOOLS  # noqa: F401

import numpy as np

from coreml import parakeet_dictation as pd


class PlanChunksTest(unittest.TestCase):
    def test_splits_at_chunk_samples(self):
        self.assertEqual(pd.plan_chunks(1), [1])
        self.assertEqual(pd.plan_chunks(480_000), [480_000])
        self.assertEqual(pd.plan_chunks(480_001), [480_000, 1])
        self.assertEqual(pd.plan_chunks(960_000), [480_000, 480_000])
        self.assertEqual(
            pd.plan_chunks(960_001), [480_000, 480_000, 1]
        )

    def test_rejects_nonpositive_counts(self):
        for count in (0, -5):
            with self.assertRaisesRegex(ValueError, "sample_count"):
                pd.plan_chunks(count)


class TranscribeInputValidationTest(unittest.TestCase):
    """Refusals happen before the runtime is ever touched."""

    def setUp(self):
        self.transcriber = pd.DictationTranscriber()

    def test_rejects_non_float32_waveform(self):
        with self.assertRaisesRegex(ValueError, "numpy float32"):
            self.transcriber.transcribe_waveform(
                np.zeros(100, dtype=np.int16), 16_000
            )

    def test_rejects_two_dimensional_or_empty_waveform(self):
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            self.transcriber.transcribe_waveform(
                np.zeros((10, 10), dtype=np.float32), 16_000
            )
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.transcriber.transcribe_waveform(
                np.zeros(0, dtype=np.float32), 16_000
            )

    def test_rejects_wrong_sample_rate(self):
        with self.assertRaisesRegex(ValueError, "16000"):
            self.transcriber.transcribe_waveform(
                np.zeros(100, dtype=np.float32), 48_000
            )


class CancelBeforeStartTest(unittest.TestCase):
    def test_cancelled_event_short_circuits(self):
        cancel = threading.Event()
        cancel.set()
        transcriber = pd.DictationTranscriber()
        with self.assertRaisesRegex(
            pd.DictationCancelled, "before transcription"
        ):
            transcriber.transcribe_waveform(
                np.zeros(100, dtype=np.float32), 16_000, cancel
            )


class SessionErrorIsOneRequestTest(unittest.TestCase):
    def test_a_dead_session_refuses_one_request_and_keeps_the_worker(self):
        # A session-level failure (dead resident worker, expired batch
        # window, device refusal) used to escape transcribe_waveform and
        # kill the worker process, so every later request 503'd on the
        # respawn. It must surface as a DictationRefusal -- one
        # "unavailable" answer -- with the transcriber still open.
        from coreml.ane_resident import ResidentWorkerError

        transcriber = pd.DictationTranscriber()
        transcriber._started = True
        transcriber._mx = None
        transcriber._np = np
        transcriber._fixture_samples_sha = None
        transcriber._tokenizer = type(
            "T", (), {"decode": staticmethod(lambda tokens: "")}
        )()

        def dead_session(*_args):
            raise ResidentWorkerError(
                "resident worker closed its output"
            )

        transcriber._encode_chunk = dead_session
        with self.assertRaises(pd.DictationRefusal):
            transcriber.transcribe_waveform(
                np.zeros(16_000, dtype=np.float32), 16_000
            )
        self.assertFalse(transcriber._closed)


class _FakeMx:
    """The two mx handles _decode_chunk touches; arrays stay numpy."""

    float32 = np.float32
    gpu = object()

    @staticmethod
    def eval(*_args):
        pass

    @staticmethod
    def stream(_device):
        import contextlib

        return contextlib.nullcontext()

    @staticmethod
    def zeros(shape, dtype=None):
        return np.zeros(shape, dtype=np.float32)


class DecodeChunkSpecTest(unittest.TestCase):
    """The host joint loop resolves covered frames from the window the
    decoder step already synced, not from a fresh worker submit."""

    def _transcriber(self, spec_frames=5):
        from types import SimpleNamespace

        from coreml.parakeet_tdt import (
            DecoderStep, JointDecision, SpeculativeJointWindow,
        )
        from coreml.reference import TdtConfig

        transcriber = pd.DictationTranscriber()
        transcriber._started = True
        transcriber._mx = _FakeMx
        transcriber._np = np
        transcriber._packed = object()
        transcriber._DecoderStep = DecoderStep
        transcriber._JointDecision = JointDecision
        transcriber._SpeculativeJointWindow = SpeculativeJointWindow
        transcriber._spec_frames = spec_frames
        transcriber._joint_vocab = 8193
        transcriber._joint_out = 8198
        transcriber._reference = SimpleNamespace(
            tdt=TdtConfig(
                blank_token_id=8192,
                durations=[0, 1, 2],
                max_symbols_per_step=6,
                vocab_size=8193,
            )
        )
        return transcriber

    def test_covered_joints_resolve_without_a_submit(self):
        from types import SimpleNamespace

        transcriber = self._transcriber()
        calls = []

        def run_step(packed, hidden, cell, token, encoder, frame,
                     skip_lstm=False, dec_in=None, spec_frames=0,
                     spec_valid=None):
            calls.append({
                "frame": frame,
                "skip_lstm": skip_lstm,
                "spec_frames": spec_frames,
                "spec_valid": spec_valid,
            })
            rows = None
            if spec_frames:
                rows = np.zeros((spec_frames, 8198), dtype=np.float32)
                rows[0, 7] = 9.0            # base+0 -> token 7
                rows[0, 8193 + 2] = 8.0     #          -> duration index 2
                rows[2, 9] = 5.0            # base+2 -> token 9
                rows[2, 8193 + 1] = 6.0     #          -> duration index 1
            return np.zeros(3200, dtype=np.float32), 5, 2, None, None, rows

        transcriber._run_step = run_step
        decisions = {}

        def scripted(**kwargs):
            hidden = np.zeros((2, 1, 640), dtype=np.float32)
            cell = np.zeros((2, 1, 640), dtype=np.float32)
            step = kwargs["run_decoder"](0, hidden, cell)
            # The decoder step ran on frame 0 and published rows for
            # frames 1..: the fused fast-path answers frame 0 itself,
            # the window answers frame 3, and frame 200 misses.
            decisions["same_frame"] = kwargs["run_joint"](0, step.decoder_state)
            decisions["covered"] = kwargs["run_joint"](3, step.decoder_state)
            decisions["miss"] = kwargs["run_joint"](200, step.decoder_state)
            decisions["re_covered"] = kwargs["run_joint"](201, step.decoder_state)
            return SimpleNamespace(
                token_ids=[5], hidden=step.hidden, cell=step.cell)

        transcriber._tdt_decode = scripted
        token_ids, _hidden, _cell = transcriber._decode_chunk(
            np.zeros((1, 4, 1024), dtype=np.float32), 4,
            np.zeros((2, 1, 640), dtype=np.float32),
            np.zeros((2, 1, 640), dtype=np.float32),
            threading.Event(),
        )
        self.assertEqual(token_ids, [5])
        # Exactly two submits: the decoder step and the out-of-window
        # joint. The covered joints (frames 3 and 201) never called it.
        self.assertEqual(
            calls,
            [
                {"frame": 0, "skip_lstm": False,
                 "spec_frames": 5, "spec_valid": 4},
                {"frame": 200, "skip_lstm": True,
                 "spec_frames": 5, "spec_valid": 4},
            ],
        )
        self.assertEqual(
            (decisions["same_frame"].token_id,
             decisions["same_frame"].duration_index), (5, 2))
        self.assertEqual(
            (decisions["covered"].token_id,
             decisions["covered"].duration_index), (9, 1))
        self.assertEqual(
            (decisions["miss"].token_id,
             decisions["miss"].duration_index), (5, 2))
        self.assertEqual(
            (decisions["re_covered"].token_id,
             decisions["re_covered"].duration_index), (7, 2))

    def test_no_window_means_every_joint_submits(self):
        from types import SimpleNamespace

        transcriber = self._transcriber(spec_frames=0)
        calls = []

        def run_step(packed, hidden, cell, token, encoder, frame,
                     skip_lstm=False, dec_in=None, spec_frames=0,
                     spec_valid=None):
            calls.append(frame)
            return np.zeros(3200, dtype=np.float32), 1, 1, None, None, None

        transcriber._run_step = run_step

        def scripted(**kwargs):
            hidden = np.zeros((2, 1, 640), dtype=np.float32)
            cell = np.zeros((2, 1, 640), dtype=np.float32)
            step = kwargs["run_decoder"](0, hidden, cell)
            kwargs["run_joint"](9, step.decoder_state)
            kwargs["run_joint"](10, step.decoder_state)
            return SimpleNamespace(
                token_ids=[1], hidden=step.hidden, cell=step.cell)

        transcriber._tdt_decode = scripted
        transcriber._decode_chunk(
            np.zeros((1, 4, 1024), dtype=np.float32), 4,
            np.zeros((2, 1, 640), dtype=np.float32),
            np.zeros((2, 1, 640), dtype=np.float32),
            threading.Event(),
        )
        # decoder @0 + both joints -- the off arm keeps the old
        # semantics where a joint is always its own submit.
        self.assertEqual(calls, [0, 9, 10])


class StartWiringTest(unittest.TestCase):
    """_start hands the encoder runner const_cache=True and primes the
    speculative-joint knobs from the step weights' own constants."""

    def test_start_wires_const_cache_and_the_spec_window(self):
        import tempfile
        import types

        root = Path(tempfile.mkdtemp(prefix="dictation-start-"))
        for child in ("cache", "share", "source"):
            (root / child).mkdir()
        captured = {}

        class FakeIsland:
            def __init__(self, *args, **kwargs):
                captured["island"] = (args, kwargs)

        class FakeRunner:
            def __init__(self, mil_path, model_root, island, **kwargs):
                captured["runner"] = {
                    "mil_path": mil_path, "model_root": model_root,
                    "island": island, "kwargs": kwargs,
                }

        cache_dir = root / "cache"
        share = root / "share"
        source = root / "source"
        fixture = root / "no-fixture.wav"

        class Refusal(Exception):
            pass

        lock = types.SimpleNamespace(
            files=[types.SimpleNamespace(
                path="tokenizer.json", sha256="0" * 64)],
            tdt=None,
        )
        cli = types.SimpleNamespace(
            TranscribeRefusal=Refusal,
            ReferenceError=Refusal,
            _load_pin=lambda: {"assets": {}},
            _check_runtime_deps=lambda: None,
            _check_ane_capability=lambda: None,
            _worker_path=lambda: root / "worker",
            _share_dir=lambda: share,
            ReferenceLock=types.SimpleNamespace(load=lambda: lock),
            _cache_dir=lambda _lock: cache_dir,
            fetch=types.SimpleNamespace(
                verify_cache=lambda _dir, _lock: (True, [])),
            _ensure_encoder_source=lambda *_a: source,
            default_cache_root=lambda: root,
            _fixture_path=lambda _dir: fixture,
            _env_off=lambda _name: False,
        )
        step_module = types.SimpleNamespace(
            _WINDOW_SLOTS=6, _VOCAB=8193, _JOINT_OUT=8198,
            pack_step_weights=lambda *_a: object(),
            run_step=lambda *_a, **_k: None,
        )
        mx_core = types.SimpleNamespace(
            gpu=object(), set_default_device=lambda _d: None)
        modules = {
            "mlx": types.SimpleNamespace(core=mx_core),
            "mlx.core": mx_core,
            "coreml.vulkan_decoder": types.SimpleNamespace(
                load_decoder=lambda _p: object()),
            "coreml.vulkan_decoder_step": step_module,
            "coreml.vulkan_encoder": types.SimpleNamespace(
                AneIsland=FakeIsland, EncoderRunner=FakeRunner),
            "coreml.tokenizer": types.SimpleNamespace(
                ParakeetTokenizer=types.SimpleNamespace(
                    load=lambda *_a, **_k: object())),
            "coreml.vulkan_mel": types.SimpleNamespace(
                extract_chunk_features=lambda *_a: None),
        }
        from unittest import mock

        transcriber = pd.DictationTranscriber()
        with mock.patch.object(pd, "load_cli_module", lambda: cli), \
                mock.patch.dict("sys.modules", modules):
            transcriber._start()
        self.assertIs(captured["runner"]["kwargs"].get("const_cache"), True)
        self.assertEqual(transcriber._spec_frames, 6)
        self.assertEqual(transcriber._joint_vocab, 8193)
        self.assertEqual(transcriber._joint_out, 8198)
        self.assertIs(
            transcriber._SpeculativeJointWindow,
            __import__(
                "coreml.parakeet_tdt",
                fromlist=["SpeculativeJointWindow"],
            ).SpeculativeJointWindow,
        )


class ProbeTest(unittest.TestCase):
    def test_probe_reports_named_facts(self):
        probe = pd.probe_runtime()
        self.assertIsInstance(probe["ok"], bool)
        facts = probe["facts"]
        self.assertIn("cli", facts)
        self.assertEqual(facts["sample_rate"], 16_000)
        self.assertEqual(facts["chunk_samples"], 480_000)
        if not probe["ok"]:
            self.assertTrue(probe["reasons"], probe)
            for reason in probe["reasons"]:
                self.assertIsInstance(reason, str)

    def test_probe_names_platform_blocker_without_ane(self):
        import platform

        machine = platform.machine().lower()
        if machine in ("aarch64", "arm64"):
            self.skipTest(f"ANE platform present ({machine})")
        probe = pd.probe_runtime()
        self.assertFalse(probe["ok"])
        self.assertTrue(
            any(reason.startswith("platform:") for reason in probe["reasons"]),
            probe["reasons"],
        )


class CliLocatorTest(unittest.TestCase):
    def test_pinned_sample_detection(self):
        """Only the fixture's own decoded samples use the pinned mel
        contract; unknown audio and a missing fixture must not."""
        waveform = np.linspace(-1.0, 1.0, 16_000, dtype=np.float32)
        sha = pd._samples_sha256(waveform)
        self.assertTrue(pd._is_pinned_samples(waveform, sha))
        self.assertFalse(pd._is_pinned_samples(waveform * 0.5, sha))
        self.assertFalse(pd._is_pinned_samples(waveform, None))
        # Chunked reads see different sample bytes than the whole clip.
        self.assertFalse(pd._is_pinned_samples(waveform[:8000], sha))

    def test_loads_pinned_product_module(self):
        cli = pd.load_cli_module()
        self.assertTrue(callable(cli._load_pin))

    def test_every_cli_attribute_dictation_uses_exists(self):
        """Dictation drives the CLI module; a renamed or removed CLI helper
        must fail here, not at the first resident start on hardware."""
        import ast

        tree = ast.parse(Path(pd.__file__).read_text(encoding="utf-8"))
        used = {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "cli"
        }
        cli = pd.load_cli_module()
        missing = sorted(name for name in used if not hasattr(cli, name))
        self.assertEqual(missing, [])

    def test_loads_extensionless_installed_script(self):
        """The installed CLI has no .py suffix; the loader must cope."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "mlx-omarchy-parakeet"
            script.write_text(
                "VALUE = 41 + 1\n"
                "def _load_pin():\n"
                "    return 'pin'\n",
                encoding="utf-8",
            )
            module = pd._load_script_module("extensionless_probe", script)
            self.assertEqual(module.VALUE, 42)
            self.assertEqual(module._load_pin(), "pin")

    def test_installed_venv_layout_is_a_cli_candidate(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            venv = Path(tmp)
            root = venv / "lib" / "python3.14" / "site-packages" / "mlx"
            (root / "bin").mkdir(parents=True)
            (root / "bin" / "mlx-omarchy-parakeet").write_text("x = 1\n")
            previous = os.environ.get("OMARCHY_MLX_VENV")
            os.environ["OMARCHY_MLX_VENV"] = str(venv)
            try:
                candidates = list(pd._script_candidates())
            finally:
                if previous is None:
                    os.environ.pop("OMARCHY_MLX_VENV", None)
                else:
                    os.environ["OMARCHY_MLX_VENV"] = previous
            self.assertIn(root / "bin" / "mlx-omarchy-parakeet", candidates)


class AcceptanceReceiptTest(unittest.TestCase):
    def setUp(self):
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = self._tmp.name

    def test_receipt_round_trip_and_revision_guard(self):
        cli = pd.load_cli_module()
        try:
            pin = cli._load_pin()
        except Exception as error:
            self.skipTest(
                f"runtime pin not resolvable without the installed product: "
                f"{error}"
            )
        revision = cli.ReferenceLock.load().model_revision
        path = pd.write_acceptance_receipt(
            self.home, transcript=pin["e2e"]["transcript"],
            emissions=pin["e2e"]["emissions"], host="unit-test",
        )
        receipt = pd.read_acceptance_receipt(self.home)
        self.assertIsNotNone(receipt)
        self.assertEqual(receipt["model_revision"], revision)
        self.assertEqual(
            receipt["transcript_sha256"], pin["e2e"]["transcript_sha256"]
        )
        import json

        tampered = json.loads(path.read_text())
        tampered["model_revision"] = "0" * 40
        path.write_text(json.dumps(tampered))
        self.assertIsNone(pd.read_acceptance_receipt(self.home))

    def test_missing_receipt_is_none(self):
        self.assertIsNone(pd.read_acceptance_receipt(self.home))


class PeakFrequencyEstimatorTest(unittest.TestCase):
    """Pure-numpy guard for the estimator used by the gated resampler tests."""

    @staticmethod
    def peak_frequency_hz(samples: np.ndarray, rate: int) -> float:
        """Dominant frequency in Hz via rfftfreq (bins are not Hz)."""
        spectrum = np.abs(np.fft.rfft(samples.astype(np.float64)))
        frequencies = np.fft.rfftfreq(samples.size, d=1.0 / rate)
        return float(frequencies[int(np.argmax(spectrum))])

    def test_estimator_is_hz_accurate_on_cropped_windows(self):
        t = np.arange(15_800, dtype=np.float64) / 16_000
        sine = np.sin(2 * math.pi * 440.0 * t)
        self.assertAlmostEqual(
            self.peak_frequency_hz(sine, 16_000), 440.0, delta=1.0
        )
        t = np.arange(15_600, dtype=np.float64) / 16_000
        sine = np.sin(2 * math.pi * 440.0 * t)
        self.assertAlmostEqual(
            self.peak_frequency_hz(sine, 16_000), 440.0, delta=1.0
        )


class ResamplerTest(unittest.TestCase):
    """GPU polyphase resampling; MLX import gates the tests."""

    @classmethod
    def setUpClass(cls):
        try:
            import mlx.core  # noqa: F401

            cls.mx_missing = False
        except ImportError:
            raise unittest.SkipTest("mlx is not importable on this host")

    peak_frequency_hz = staticmethod(PeakFrequencyEstimatorTest.peak_frequency_hz)

    def resample(self, samples, rate):
        return pd.resample_to_16k(samples, rate)

    def test_16k_is_identity(self):
        samples = np.zeros(1_600, dtype=np.float32)
        out = self.resample(samples, 16_000)
        np.testing.assert_array_equal(out, samples)

    def test_narrowband_source_regenerates_top_octave(self):
        """Sources at or below 12 kHz carry no content above half their
        rate; the resampler regenerates voiced-band harmonics into the
        empty 4-8 kHz octave the fp16 encoder needs fricative margin in."""
        t = np.arange(8_000, dtype=np.float64) / 8_000
        sine = (0.5 * np.sin(2 * math.pi * 3_000.0 * t)).astype(np.float32)
        resampled = self.resample(sine, 8_000)
        self.assertEqual(resampled.size, 16_000)
        spectrum = np.abs(np.fft.rfft(resampled.astype(np.float64)))
        freqs = np.fft.rfftfreq(resampled.size, d=1.0 / 16_000)
        top_band_peak = float(spectrum[freqs > 5_000.0].max())
        self.assertGreater(top_band_peak, 0.01 * float(spectrum.max()))
        self.assertAlmostEqual(
            self.peak_frequency_hz(resampled[100:-100], 16_000),
            3_000.0,
            delta=5.0,
        )

    def test_above_narrowband_rate_gets_no_extension(self):
        """The extension gate stays closed above the narrowband bound."""
        t = np.arange(12_800, dtype=np.float64) / 12_800
        sine = (0.5 * np.sin(2 * math.pi * 3_000.0 * t)).astype(np.float32)
        resampled = self.resample(sine, 12_800)
        self.assertEqual(resampled.size, 16_000)
        spectrum = np.abs(np.fft.rfft(resampled.astype(np.float64)))
        freqs = np.fft.rfftfreq(resampled.size, d=1.0 / 16_000)
        top_band_peak = float(spectrum[freqs > 5_000.0].max())
        self.assertLess(top_band_peak, 0.01 * float(spectrum.max()))

    def test_narrowband_silence_stays_silent(self):
        out = self.resample(np.zeros(8_000, dtype=np.float32), 8_000)
        np.testing.assert_array_equal(
            out, np.zeros(16_000, dtype=np.float32)
        )

    def test_48k_sine_keeps_frequency_and_gain(self):
        import math

        t = np.arange(48_000, dtype=np.float64) / 48_000
        sine = (0.8 * np.sin(2 * math.pi * 440.0 * t)).astype(np.float32)
        resampled = self.resample(sine, 48_000)
        self.assertEqual(resampled.size, 16_000)
        self.assertEqual(resampled.dtype, np.float32)
        core = resampled[100:-100]
        self.assertAlmostEqual(
            self.peak_frequency_hz(core, 16_000), 440.0, delta=2.0
        )
        peak = float(np.abs(core.astype(np.float64)).max())
        self.assertAlmostEqual(peak / 0.8, 1.0, delta=0.02)

    def test_44100_sine_maps_to_exact_length(self):
        import math

        t = np.arange(44_100, dtype=np.float64) / 44_100
        sine = (0.8 * np.sin(2 * math.pi * 440.0 * t)).astype(np.float32)
        resampled = self.resample(sine, 44_100)
        self.assertEqual(resampled.size, 16_000)
        core = resampled[200:-200]
        self.assertAlmostEqual(
            self.peak_frequency_hz(core, 16_000), 440.0, delta=4.0
        )
        peak = float(np.abs(core.astype(np.float64)).max())
        self.assertAlmostEqual(peak / 0.8, 1.0, delta=0.02)

    def test_dc_level_is_preserved(self):
        flat = np.full(48_000, 0.25, dtype=np.float32)
        resampled = self.resample(flat, 48_000)
        middle = resampled[100:-100].astype(np.float64)
        self.assertAlmostEqual(float(middle.mean()), 0.25, delta=0.001)


class HardwareDictationTest(unittest.TestCase):
    """Real ANE/Vulkan execution; skips with named reasons elsewhere."""

    @classmethod
    def setUpClass(cls):
        cls.probe = pd.probe_runtime(verify_cache=True)
        if not cls.probe["ok"]:
            raise unittest.SkipTest(
                "qualified Parakeet runtime unavailable: "
                + "; ".join(cls.probe["reasons"])
            )
        cls.transcriber = pd.DictationTranscriber()

    @classmethod
    def tearDownClass(cls):
        cls.transcriber.close()

    def _fixture_waveform(self):
        cli = pd.load_cli_module()
        lock = cli.ReferenceLock.load()
        fixture = cli._fixture_path(cli._cache_dir(lock))
        pcm, rate, _decoder, _timing = cli._decode_audio(fixture)
        waveform = np.asarray(pcm, dtype=np.float32) / 32768.0
        return waveform, rate

    def test_fixture_audio_matches_pinned_oracle(self):
        cli = pd.load_cli_module()
        pin = cli._load_pin()
        waveform, rate = self._fixture_waveform()
        self.assertEqual(rate, 16_000)
        transcript = self.transcriber.transcribe_waveform(waveform, rate)
        self.assertEqual(transcript, pin["e2e"]["transcript"])

    def test_silence_produces_no_text(self):
        transcript = self.transcriber.transcribe_waveform(
            np.zeros(16_000, dtype=np.float32), 16_000
        )
        self.assertEqual(transcript, "")

    def test_multi_chunk_carries_recurrent_state(self):
        waveform, rate = self._fixture_waveform()
        spaced = np.concatenate(
            [waveform, np.zeros(16_000, dtype=np.float32), waveform]
        )
        self.assertGreater(spaced.size, 480_000)
        transcript = self.transcriber.transcribe_waveform(spaced, rate)
        self.assertIsInstance(transcript, str)
        self.assertTrue(transcript.strip(), "two speech segments must decode")

    def test_close_releases_and_refuses_further_work(self):
        transcriber = pd.DictationTranscriber()
        transcriber.close()
        transcriber.close()  # idempotent
        with self.assertRaises(pd.DictationRefusal):
            transcriber.transcribe_waveform(
                np.zeros(100, dtype=np.float32), 16_000
            )


if __name__ == "__main__":
    unittest.main()
