import importlib.util
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

CORPUS = Path(__file__).resolve().parent


class WindowAlign(unittest.TestCase):
    TOOL = CORPUS.parent / "harness/window_align.py"

    def wav(self, path, pcm, rate):
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(np.asarray(pcm, np.int16).tobytes())

    def build(self, tmp, uploads):
        rng = np.random.default_rng(7)
        src16 = (rng.standard_normal(40000) * 12000).astype(np.int16)
        # fake_mic_long at 48 kHz; the tool takes every 3rd sample
        src48 = np.zeros(len(src16) * 3, np.int16)
        src48[::3] = src16
        self.wav(Path(tmp) / "fake_mic_long.wav", src48, 48000)
        for i, pcm in enumerate(uploads, 1):
            self.wav(Path(tmp) / f"upload-{i:02d}.wav", pcm, 16000)
        return src16

    def align(self, tmp, *turns):
        import subprocess
        return subprocess.run(
            [sys.executable, str(self.TOOL), tmp, *map(str, turns)],
            capture_output=True, text=True)

    def test_contiguous_windows_report_zero_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self.build(tmp, [])
            # the tool drops a trailing window (start < len - win)
            up = np.concatenate([src[0:4000], src[4000:8000], src[8000:12000], src[12000:16000]])
            self.wav(Path(tmp) / "upload-01.wav", up, 16000)
            r = self.align(tmp, 1)
            self.assertEqual(r.returncode, 0, r.stderr)
            # second field is (source offset - window start): zero drift
            out = eval(r.stdout.split(None, 1)[1])
            self.assertEqual([d for _, d, _ in out], [0, 0, 0])
            self.assertTrue(all(c > 0.9 for _, _, c in out))

    def test_gap_in_upload_shows_as_offset_jump(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self.build(tmp, [])
            # 2000-sample gap, then a re-joined tail: drifts grow by 2000
            up = np.concatenate([src[0:4000], src[6000:10000], src[14000:18000], src[18000:22000]])
            self.wav(Path(tmp) / "upload-01.wav", up, 16000)
            r = self.align(tmp, 1)
            self.assertEqual(r.returncode, 0, r.stderr)
            out = eval(r.stdout.split(None, 1)[1])
            self.assertEqual([d for _, d, _ in out], [0, 2000, 6000])


class UploadFidelity(unittest.TestCase):
    TOOL = CORPUS.parent / "harness/upload_fidelity.py"

    def build(self, tmp, uploads, turns):
        rng = np.random.default_rng(7)
        src16 = (rng.standard_normal(40000) * 12000).astype(np.int16)
        src48 = np.zeros(len(src16) * 3, np.int16)
        src48[::3] = src16
        WindowAlign.wav(self, Path(tmp) / "fake_mic_long.wav", src48, 48000)
        for i, pcm in uploads.items():
            WindowAlign.wav(self, Path(tmp) / f"upload-{i:02d}.wav", pcm, 16000)
        (Path(tmp) / "browser_latency_turns.json").write_text(json.dumps(turns))
        return src16

    def run_tool(self, tmp):
        import subprocess
        r = subprocess.run([sys.executable, str(self.TOOL), tmp],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout.splitlines()[0]), r.stdout

    def test_clean_and_attenuated_uploads(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self.build(tmp, {
                1: (np.random.default_rng(9).standard_normal(8000) * 100).astype(np.int16),
            }, [])
            up = src[5000:13000]  # captured verbatim
            self.build(tmp, {1: up, 2: (up * 0.5).astype(np.int16)}, [
                {"i": 0, "warmup": True, "stop_to_transcript_ms": 1, "words": 0},
                {"i": 1, "warmup": False, "stop_to_transcript_ms": 10, "words": 5},
                {"i": 2, "warmup": False, "stop_to_transcript_ms": 10, "words": 5},
            ])
            rows, out = self.run_tool(tmp)
            by_i = {r["i"]: r for r in rows}
            self.assertGreater(by_i[1]["corr"], 0.99)
            self.assertAlmostEqual(by_i[1]["rms_ratio"], 1.0, places=2)
            self.assertGreater(by_i[2]["corr"], 0.99)
            self.assertAlmostEqual(by_i[2]["rms_ratio"], 0.5, places=2)
            self.assertEqual((Path(tmp) / "upload_fidelity.json").exists(), True)
            self.assertIn("corr min/median", out)
            self.assertIsNone(by_i[0]["upload"])  # warmup turn, no upload file

    def test_missing_upload_row_and_missing_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.build(tmp, {}, [
                {"i": 3, "warmup": False, "stop_to_transcript_ms": None, "words": 0},
                {"i": 1, "warmup": False, "stop_to_transcript_ms": 5, "words": 2},
            ])
            src16 = (np.random.default_rng(7).standard_normal(40000) * 12000).astype(np.int16)
            WindowAlign.wav(self, Path(tmp) / "upload-01.wav", src16[0:8000], 16000)
            rows, out = self.run_tool(tmp)
            by_i = {r["i"]: r for r in rows}
            self.assertIsNone(by_i[3]["upload"])
            self.assertIn("missing 1", out)


class DriverPassWrap(unittest.TestCase):
    def test_wrap_signature(self):
        spec = importlib.util.spec_from_file_location(
            "driver_pass", CORPUS.parent / "harness/driver_pass.py")
        sys.path.insert(0, str(CORPUS.parent / "harness"))
        try:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        finally:
            sys.path.pop(0)
        got = mod.wrap("k", "out[0] = in[0];", ["a", "b"], ["o"])
        self.assertIn("const device float* a [[buffer(0)]]", got)
        self.assertIn("const device float* b [[buffer(1)]]", got)
        self.assertIn("device float* o [[buffer(2)]]", got)
        self.assertTrue(got.startswith("[[kernel]] void k("))
        self.assertIn("out[0] = in[0];", got)
        d = mod.wrap(None, "x;", None, None)
        self.assertIn("void probe(", d)
        self.assertIn("const device float* in [[buffer(0)]]", d)
        self.assertIn("device float* out [[buffer(1)]]", d)


if __name__ == "__main__":
    unittest.main()
