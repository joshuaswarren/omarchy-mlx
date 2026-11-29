import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_noise as bn


class PinkNoise(unittest.TestCase):
    def test_deterministic_per_seed_and_normalized(self):
        a = bn.pink_noise(4096, np.random.default_rng(7))
        b = bn.pink_noise(4096, np.random.default_rng(7))
        c = bn.pink_noise(4096, np.random.default_rng(8))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertAlmostEqual(float(np.abs(a).max()), 1.0, places=6)
        self.assertEqual(a.dtype, np.float32)


class WriteWav(unittest.TestCase):
    def test_writes_16bit_mono_pcm_at_the_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.wav"
            bn.write_wav(p, np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32))
            with wave.open(str(p), "rb") as wf:
                self.assertEqual((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()), (1, 2, 16000))
                frames = wf.readframes(4)
            vals = np.frombuffer(frames, dtype=np.int16)
            self.assertEqual(vals.tolist(), [0, 16383, -16383, 32767])

    def test_clips_out_of_range_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.wav"
            bn.write_wav(p, np.array([2.0, -2.0], dtype=np.float32), rate=8000)
            with wave.open(str(p), "rb") as wf:
                vals = np.frombuffer(wf.readframes(2), dtype=np.int16)
            self.assertEqual(vals.tolist(), [32767, -32767])


class Sha256File(unittest.TestCase):
    def test_known_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x"
            p.write_bytes(b"coreglass")
            import hashlib
            self.assertEqual(bn.sha256_file(p), hashlib.sha256(b"coreglass").hexdigest())


if __name__ == "__main__":
    unittest.main()
