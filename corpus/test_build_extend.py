import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_extend as be

try:
    import soundfile  # noqa: F401
    import build_manifest as bm
    HAVE_SF = True
except ImportError:
    HAVE_SF = False


class FinalChunk(unittest.TestCase):
    def test_silent_clip_names_itself_instead_of_index_error(self):
        self.assertIsNone(be.final_chunk(np.zeros(16_000, dtype=np.float32), 16_000))

    def test_empty_clip_and_zero_rate_refuse(self):
        self.assertIsNone(be.final_chunk(np.zeros(0, dtype=np.float32), 16_000))
        self.assertIsNone(be.final_chunk(np.ones(100, dtype=np.float32), 0))

    def test_trims_to_the_last_voiced_window(self):
        audio = np.zeros(16_000, dtype=np.float32)
        audio[:5_000] = 0.8
        cut = be.final_chunk(audio, 16_000)
        self.assertIsNotNone(cut)
        self.assertLessEqual(len(cut), 5_000 + 16_000 // 50 + 1)
        self.assertGreater(len(cut), 0)


class MixAtSnr(unittest.TestCase):
    def setUp(self):
        # Every test that passes a draw helper starts from a fresh ledger,
        # so a refusal path that never draws asserts an empty one cleanly.
        self.draws = []

    def _draw(self, low, high):
        self.draws.append((low, high))
        return low

    def test_mixes_at_the_drawn_offset(self):
        self.draws = []
        rng = np.random.default_rng(3)
        speech = np.full(1_000, 0.5, dtype=np.float32)
        noise = np.full(4_000, 0.1, dtype=np.float32)
        mix, start = be.mix_at_snr(speech, noise, 10, rng.integers)
        self.assertEqual(mix.shape, speech.shape)
        self.assertTrue(np.isfinite(mix).all())
        self.assertLess(float(np.abs(mix).max()), 1.0)
        self.assertGreaterEqual(start, 0)
        self.assertLess(start, len(noise) - len(speech))

    def test_silent_noise_window_refuses_instead_of_writing_nan(self):
        speech = np.full(1_000, 0.5, dtype=np.float32)
        noise = np.zeros(4_000, dtype=np.float32)
        with self.assertRaises(SystemExit):
            be.mix_at_snr(speech, noise, 0, self._draw)

    def test_silent_speech_refuses_instead_of_writing_a_zero_mix(self):
        speech = np.zeros(1_000, dtype=np.float32)
        noise = np.full(4_000, 0.1, dtype=np.float32)
        with self.assertRaises(SystemExit):
            be.mix_at_snr(speech, noise, 0, self._draw)

    def test_noise_bed_shorter_than_speech_refuses_before_the_draw(self):
        self.draws = []
        speech = np.zeros(1_000, dtype=np.float32)
        with self.assertRaises(SystemExit):
            be.mix_at_snr(speech, np.zeros(1_000, dtype=np.float32), 0, self._draw)
        self.assertEqual(self.draws, [])


@unittest.skipUnless(HAVE_SF, "soundfile not installed")
class CorruptClipSkipping(unittest.TestCase):
    def _fixture(self, tmp, under):
        chapter = Path(tmp) / under / "speaker" / "chapter"
        chapter.mkdir(parents=True)
        (chapter / "speaker-chapter.trans.txt").write_text(
            "utt1 hello world\nmissingflac two words\nutt2 more words\n")
        # utt1 and utt2 exist but are unreadable; missingflac has no file
        (chapter / "utt1.flac").write_bytes(b"not a flac")
        (chapter / "utt2.flac").write_bytes(b"\x00\x01")

    def test_libri_pool_skips_unreadable_and_zero_rate_clips(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._fixture(tmp, "LibriSpeech/test-clean")
            old_root = be.ROOT
            be.ROOT = Path(tmp)
            try:
                self.assertEqual(list(be.libri_pool("test-clean")), [])
            finally:
                be.ROOT = old_root

    def test_collect_libri_skips_unreadable_like_the_midlands_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._fixture(tmp, "subset")
            self.assertEqual(list(bm.collect_libri(Path(tmp) / "subset", 5)), [])


if __name__ == "__main__":
    unittest.main()
