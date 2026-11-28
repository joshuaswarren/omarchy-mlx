import importlib.util
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

CORPUS = Path(__file__).resolve().parent


def load():
    spec = importlib.util.spec_from_file_location("build_noise", CORPUS / "build_noise.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_wav(path):
    with wave.open(str(path)) as w:
        n, rate = w.getnframes(), w.getframerate()
        pcm = np.frombuffer(w.readframes(n), "<i2")
    return pcm, rate


class BuildNoise(unittest.TestCase):
    def manifest(self, samples):
        return {"samples": samples}

    def run_main(self, tmp, samples):
        bn = load()
        man = Path(tmp) / "manifest.json"
        man.write_text(json.dumps(self.manifest(samples)))
        out = Path(tmp) / "synthetic"
        out.mkdir()
        bn.MANIFEST, bn.OUT_DIR = man, out
        bn.main()
        return json.loads(man.read_text())

    def test_silence_and_noise_generated_and_manifest_stamped(self):
        with tempfile.TemporaryDirectory() as tmp:
            got = self.run_main(tmp, [
                {"utt_id": "sil", "subset": "silence", "duration_s": 0.01,
                 "sample_rate": 16000, "audio_path": "<generated/sil>"},
                {"utt_id": "pn", "subset": "noise", "duration_s": 0.01,
                 "sample_rate": 16000, "audio_path": "<generated/pn>"},
                {"utt_id": "real", "subset": "x", "duration_s": 0.01,
                 "sample_rate": 16000, "audio_path": "clips/real.wav"},
            ])
            sil, rate = read_wav(Path(tmp) / "synthetic/sil.wav")
            self.assertEqual(rate, 16000)
            self.assertTrue((sil == 0).all())
            self.assertEqual(len(sil), 160)
            pn, _ = read_wav(Path(tmp) / "synthetic/pn.wav")
            self.assertEqual(len(pn), 160)
            self.assertFalse((pn == 0).all())
            by_id = {s["utt_id"]: s for s in got["samples"]}
            self.assertTrue(by_id["sil"]["audio_path"].endswith("sil.wav"))
            self.assertIn("sha256", by_id["pn"])
            self.assertEqual(by_id["real"]["audio_path"], "clips/real.wav")
            self.assertNotIn("sha256", by_id["real"])

    def test_pink_noise_deterministic_per_seed(self):
        bn = load()
        a = bn.pink_noise(256, np.random.default_rng(20260929))
        b = bn.pink_noise(256, np.random.default_rng(20260929))
        np.testing.assert_array_equal(a, b)
        self.assertAlmostEqual(float(np.abs(a).max()), 1.0, places=5)
        # pink: strong low-frequency content relative to white
        spec = np.abs(np.fft.rfft(a))
        c = bn.pink_noise(256, np.random.default_rng(1))
        self.assertFalse(np.array_equal(a, c))

    def test_sha256_file(self):
        bn = load()
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "f"
            p.write_bytes(b"x" * (3 << 20) + b"tail")
            self.assertEqual(bn.sha256_file(p),
                             hashlib.sha256(p.read_bytes()).hexdigest())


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


if __name__ == "__main__":
    unittest.main()
