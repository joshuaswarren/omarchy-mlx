# SPDX-License-Identifier: Apache-2.0
"""Loader detokenizer-selection tests plus a real-class ABBA benchmark.

The bonsai2 loader constructs TokenizerWrapper directly, which skips
mlx_lm.load's auto-detection and lands every pack on the naive
streaming detokenizer - the one that re-decodes every token of the
current line on each streamed segment (quadratic per line on the serve
loop). _detokenizer_class_for replays mlx_lm's own tokenizer.json
dispatch; these tests check the dispatch decisions and, with the real
mlx_lm classes on a synthetic byte-level vocab, the streaming parity and
the alternating A/B/A/B timing that motivates the gate. No network, no
GPU; mlx_lm itself is the only dependency under test.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from time import perf_counter

import pytest

mlx_lm = pytest.importorskip("mlx_lm", reason="needs mlx_lm (tokenizer_utils classes)")

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "serve") not in sys.path:
    sys.path.insert(0, str(REPO / "serve"))

from mlx_omarchy_bonsai2.loader import _detokenizer_class_for

from mlx_lm.tokenizer_utils import (
    BPEStreamingDetokenizer,
    NaiveStreamingDetokenizer,
    SPMStreamingDetokenizer,
)

from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast


def _write_tokenizer_json(tmpdir, decoder):
    path = Path(tmpdir) / "tokenizer.json"
    path.write_text(json.dumps({"decoder": decoder}))
    return Path(tmpdir)


class TestSelection(unittest.TestCase):
    def test_byte_level_picks_bpe(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_tokenizer_json(td, {"type": "ByteLevel"})
            self.assertTrue(issubclass(_detokenizer_class_for(p), BPEStreamingDetokenizer))

    def test_spm_sequence_picks_spm(self):
        decoder = {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            p = _write_tokenizer_json(td, decoder)
            self.assertIs(_detokenizer_class_for(p), SPMStreamingDetokenizer)

    def test_missing_or_broken_json_stays_naive(self):
        self.assertIs(_detokenizer_class_for(Path("/nonexistent/pack")), NaiveStreamingDetokenizer)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tokenizer.json"
            p.write_text("{ not json")
            self.assertIs(_detokenizer_class_for(p), NaiveStreamingDetokenizer)


class TestStreamingParity(unittest.TestCase):
    def setUp(self):
        pieces = ["ĠThe", "quick", "Ġwor", "ld", ".", "Ġdon", "'t", "ä½", "łå¥½", "Ġ", "a", ",", "b"]
        backend = Tokenizer(models.BPE({piece: i for i, piece in enumerate(pieces)}, []))
        backend.decoder = decoders.ByteLevel()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, clean_up_tokenization_spaces=False)
        with tempfile.TemporaryDirectory() as td:
            self.fast = _detokenizer_class_for(_write_tokenizer_json(td, {"type": "ByteLevel"}))

    def _run(self, ids, cls):
        detok = cls(self.tokenizer)
        segments = []
        for tid in ids:
            detok.add_token(tid)
            segments.append(detok.last_segment)
        detok.finalize()
        segments.append(detok.last_segment)
        return "".join(segments)

    def test_bpe_and_naive_finalize_identically(self):
        ids = [9, 0, 1, 2, 3, 4, 5, 6]
        self.assertEqual(self._run(ids, self.fast), "  Thequick world. don't")
        self.assertEqual(self._run(ids, self.fast), self._run(ids, NaiveStreamingDetokenizer))

    def test_split_multibyte_finalizes_identically(self):
        ids = [0, 7, 8, 3]
        self.assertEqual(self._run(ids, self.fast), " The你好ld")
        self.assertEqual(self._run(ids, self.fast), self.tokenizer.decode(ids))

    def test_bpe_streaming_beats_naive_per_line(self):
        ids = [0, 1, 2, 3] * 250
        ref_times, bpe_times, texts = [], [], []
        for _ in range(4):  # A/B/A/B
            t0 = perf_counter()
            ref = self._run(ids, NaiveStreamingDetokenizer)
            ref_times.append(perf_counter() - t0)
            t0 = perf_counter()
            m = self._run(ids, self.fast)
            bpe_times.append(perf_counter() - t0)
            texts.append((ref, m))
        ref_med = sorted(ref_times)[len(ref_times) // 2]
        bpe_med = sorted(bpe_times)[len(bpe_times) // 2]
        for ref, m in texts:
            self.assertEqual(ref, m, "final texts must match exactly")
        self.assertLess(
            bpe_med, ref_med,
            f"byte-level streaming ({bpe_med:.4f}s) should beat the naive "
            f"line re-decode ({ref_med:.4f}s) on a single-line stream",
        )


if __name__ == "__main__":
    unittest.main()
