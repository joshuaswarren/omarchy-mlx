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
import os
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

# The GPT-2 byte -> unicode table, as in mlx_lm's byte decoder.
def _byte_table():
    table = {}
    n = 0
    for start, stop in ((33, 127), (161, 173), (174, 256)):
        for b in range(start, stop):
            table[chr(b)] = b
            n += 1
    for b in tuple(range(33)) + tuple(range(127, 161)) + (173,):
        table[chr(256 + n)] = b
        n += 1
    return table


_TABLE = _byte_table()
_TABLE_INV = {v: k for k, v in _TABLE.items()}


def _gpt2_map(byte_seq):
    """Map raw bytes to the GPT-2 unicode representation."""
    return "".join(_TABLE_INV[c] for c in byte_seq)


def _batch_decode(ids, tokenmap):
    barr = bytearray()
    for tid in ids:
        for c in tokenmap[tid]:
            barr.append(_TABLE[c])
    return barr.decode("utf-8", "replace")


class _FakeBPE:
    """Surface BPEStreamingDetokenizer needs: vocab + clean_spaces flag."""

    def __init__(self, vocab, clean_spaces=False):
        self.vocab = vocab
        self.clean_up_tokenization_spaces = clean_spaces


class _FakeNaive:
    """Surface NaiveStreamingDetokenizer needs: a batch decode."""

    def __init__(self, tokenmap):
        self._tokenmap = tokenmap

    def decode(self, ids, skip_special_tokens=True):
        return _batch_decode(ids, self._tokenmap)


def _write_tokenizer_json(tmpdir, decoder):
    path = Path(tmpdir) / "tokenizer.json"
    path.write_text(json.dumps({"decoder": decoder}))
    return Path(tmpdir)


class TestSelection(unittest.TestCase):
    def test_byte_level_picks_bpe(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_tokenizer_json(td, {"type": "ByteLevel"})
            self.assertIs(_detokenizer_class_for(p), BPEStreamingDetokenizer)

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


def _build_vocab():
    pieces = {
        " The": b" The",
        "quick": b"quick",
        " wor": b" wor",
        "ld": b"ld",
        ".": b".",
        "\n": b"\n",
        " ": b" ",
        " don": b" don",
        "'t": b"'t",
    }
    pieces[_gpt2_map(b"\xe4\xbd")] = b"\xe4\xbd"
    pieces[_gpt2_map(b"\xa5\xbd")] = b"\xa5\xbd"
    tokenmap = [tok for _, tok in sorted(pieces.items(), key=lambda kv: kv[1])]
    vocab = {tok: i for i, tok in enumerate(tokenmap)}
    return vocab, tokenmap


def _ids(tokenmap, *toks):
    rev = {tok: i for i, tok in enumerate(tokenmap)}
    return [rev[t] for t in toks]


class TestStreamingParity(unittest.TestCase):
    """Both streaming classes must finalize to the batch decode."""

    def setUp(self):
        self.vocab, self.tokenmap = _build_vocab()

    def _run(self, ids, cls):
        detok = cls(_FakeBPE(self.vocab)) if cls is BPEStreamingDetokenizer else cls(
            _FakeNaive(self.tokenmap)
        )
        detok.reset()
        for tid in ids:
            detok.add_token(tid)
            _ = detok.last_segment
        detok.finalize()
        return detok.text

    def test_bpe_and_naive_finalize_identically(self):
        ids = _ids(self.tokenmap, " The", "quick", " wor", "ld", ".", " don", "'t")
        self.assertEqual(
            self._run(ids, BPEStreamingDetokenizer),
            self._run(ids, NaiveStreamingDetokenizer),
        )
        self.assertEqual(self._run(ids, BPEStreamingDetokenizer), _batch_decode(ids, self.tokenmap))

    def test_split_multibyte_finalizes_identically(self):
        ids = _ids(
            self.tokenmap, " The", _gpt2_map(b"\xe4\xbd"), _gpt2_map(b"\xa5\xbd"), "ld"
        )
        self.assertEqual(
            self._run(ids, BPEStreamingDetokenizer),
            self._run(ids, NaiveStreamingDetokenizer),
        )
        self.assertEqual(self._run(ids, BPEStreamingDetokenizer), _batch_decode(ids, self.tokenmap))


class TestABBA(unittest.TestCase):
    """The serve loop adds a token and reads last_segment once per step.

    On a single long line the naive class re-decodes the whole pending
    line at every one of those reads; the byte-level class decodes each
    token once. Alternating A/B/A/B medians on the same token stream.
    """

    def setUp(self):
        self.vocab, self.tokenmap = _build_vocab()
        self.ids = _ids(self.tokenmap, " The", "quick", " wor", "ld") * 250

    def _run(self, cls):
        detok = cls(_FakeBPE(self.vocab)) if cls is BPEStreamingDetokenizer else cls(
            _FakeNaive(self.tokenmap)
        )
        detok.reset()
        for tid in self.ids:
            detok.add_token(tid)
            _ = detok.last_segment
        detok.finalize()
        return detok.text

    def test_bpe_streaming_beats_naive_per_line(self):
        ref_times, bpe_times, texts = [], [], []
        for _ in range(4):  # A/B/A/B
            t0 = perf_counter()
            ref = self._run(NaiveStreamingDetokenizer)
            ref_times.append(perf_counter() - t0)
            t0 = perf_counter()
            m = self._run(BPEStreamingDetokenizer)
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
