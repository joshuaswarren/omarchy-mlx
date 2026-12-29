# SPDX-License-Identifier: MIT
"""Exercise the installed 0.32 suffix algorithm and real mlx-lm verifier."""

import pytest

from tests.test_apply_mlxlm_series import _patched_mlx_lm, _run_patched


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    return _patched_mlx_lm(tmp_path_factory.mktemp("gpu-suffix"), "0.32.0")


CHILD = r"""
import os
import sys
from pathlib import Path

import mlx.core as mx
from mlx_provenance import native_provenance, provenance_line

prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), file=sys.stderr, flush=True)
assert prov["verified"] == "match", prov
mx.set_default_device(mx.cpu)
sys.path.insert(0, str(Path(sys.argv[1]).parent))
from mlx_lm.generate import stream_generate
from mlx_lm.models.cache import KVCache
from mlx_lm.omarchy_suffix import AdaptiveVerification, SuffixCorpus
from mlx_lm.tokenizer_utils import TokenizerWrapper


def arr(tokens):
    return mx.array(tokens, dtype=mx.uint32)


def corpus(ring=64, buckets=64):
    return SuffixCorpus(ring, buckets, adaptive=False)


def proposal(c, prompt, cap=7):
    session = c.begin(arr(prompt))
    draft = session.propose(cap).tolist()
    return draft, session.source, session.match


def test_local():
    c = corpus()
    assert SuffixCorpus().nbytes == 36 * 1024**2
    assert proposal(c, [8, 9, 1, 8, 9, 2, 8, 9]) == ([2, 8, 9], 0, 2)
    assert proposal(c, [8, 9, 1, 8, 9, 2, 8, 9], 1) == ([2], 0, 2)
    s = c.begin(arr([8, 9, 1, 8]))
    s.append(9)
    assert s.propose(1).tolist() == [1]
    assert proposal(c, [7, 8, 9]) == ([], 0, 0)


def test_corpus():
    c = corpus()
    for doc in ([30, 8, 9, 10, 11], [31, 8, 9, 10, 12], [32, 8, 9, 5, 6], [101, 102, 103]):
        c.ingest(arr(doc))
    # The 2-1 vote wins the first token, the newest vote wins the tie,
    # and a terminal delimiter stops rather than borrowing the next document.
    assert proposal(c, [100, 8, 9]) == ([10, 12], 1, 2)
    c.reset()
    c.ingest(arr([30, 31, 8, 9, 70, 71]))
    assert proposal(c, [8, 9, 50, 99, 30, 31, 8, 9]) == ([70, 71], 1, 4)
    # Enter through the 2-token hash, then extend beyond each indexed key width.
    c.ingest(arr([40, 41, 42, 43, 8, 9, 80]))
    assert proposal(c, [100, 40, 41, 42, 43, 8, 9]) == ([80], 1, 6)


def test_wrap_collision():
    c = corpus(ring=8)
    c.ingest(arr([1, 2, 3, 4]))
    assert proposal(c, [1, 2]) == ([3, 4], 1, 2)
    c.ingest(arr([20, 21, 22, 23, 24, 25, 26]))
    assert proposal(c, [1, 2]) == ([], 0, 0)
    assert proposal(c, [23, 24]) == ([25, 26], 1, 2)
    c = corpus(buckets=1)
    c.ingest(arr([9, 1, 2, 3, 4]))
    assert proposal(c, [1, 2]) == ([], 0, 0)  # table contains a colliding key only
    assert proposal(c, [2, 3]) == ([4], 1, 2)  # newest entry in the doc's way


def test_controller():
    ctl = AdaptiveVerification()
    assert 0 < ctl.choose(0, 2, 7, 100) < 7
    for _ in range(40):
        ctl.observe(0, 2, 7, 0)
        ctl.observe(1, 8, 7, 7)
    assert ctl.choose(0, 2, 7, 100) == 0
    assert ctl.choose(1, 8, 7, 100) == 7
    assert ctl.stats[ctl.bucket(0, 2)][:2] == [(0, 40), (0, 0)]
    assert ctl.choose(1, 8, 2, 100) == 2
    ctl.steps = 63
    assert ctl.choose(0, 2, 7, 100) == 7  # retry otherwise censored positions
    for _ in range(8):
        ctl.observe(1, 8, 0, 0, context=100, elapsed=1e-3)
        ctl.observe(1, 8, 7, 7, context=100, elapsed=100e-3)
    assert ctl.choose(1, 8, 7, 100) < 7


class Detokenizer:
    last_segment = ""

    def reset(self): pass
    def add_token(self, token): pass
    def finalize(self): pass


class Tokenizer(TokenizerWrapper):
    def __init__(self): pass
    eos_token_ids = set()
    detokenizer = Detokenizer()


class Toy:
    layers = [0]

    def make_cache(self):
        return [KVCache()]

    def __call__(self, x, cache=None):
        rows = mx.zeros((*x.shape[:1], 1, x.shape[1], 1))
        cache[0].update_and_fetch(rows, rows)
        want = ((x + 1) % 11)[..., None]
        return mx.where(mx.arange(11) == want, 0.0, -1000.0)


def test_stream():
    os.environ.pop("MLX_OMARCHY_PROMPT_LOOKUP", None)
    tokens = arr([4, 7, 8])
    def generate(**kw):
        return stream_generate(Toy(), Tokenizer(), tokens, max_tokens=12, **kw)

    plain = [g.token for g in generate()]
    c = corpus()
    c.ingest(arr([4, 7, 8, 9, 10, 0, 1]))
    got = list(generate(suffix_corpus=c))
    assert [g.token for g in got] == plain
    assert got[0].from_draft
    assert c.cursor == 1 + 8 + 3 + 12 + 1  # finished request, plus prompt seed and delimiter
    rejected = corpus()
    rejected.ingest(arr([4, 7, 8, 2, 3]))
    got = list(generate(suffix_corpus=rejected))
    assert [g.token for g in got] == plain and not got[0].from_draft

    untouched = corpus()
    gen = generate(suffix_corpus=untouched)
    next(gen)
    gen.close()
    assert untouched.cursor == 1
    # Custom samplers must not enter the suffix route, even if they happen to be greedy.
    assert [g.token for g in generate(suffix_corpus=untouched,
                                     sampler=lambda lp: mx.argmax(lp, axis=-1))] == plain
    assert untouched.cursor == 1


def test_bands():
    os.environ.pop("MLX_OMARCHY_PROMPT_LOOKUP", None)
    os.environ["MLX_OMARCHY_SPEC_BAND_ROWS"] = "3,8"

    class Logged(Toy):
        def __init__(self):
            self.calls = []

        def __call__(self, x, cache=None):
            self.calls.append(x.size)
            return super().__call__(x, cache)

    def run(mode):
        os.environ["MLX_OMARCHY_SPEC_BAND"] = mode
        model, c = Logged(), corpus()
        c.ingest(arr([4, 7, 8, 9, 10, 0, 1]))
        got = [g.token for g in stream_generate(
            model, Tokenizer(), arr([4, 7, 8]), max_tokens=7, suffix_corpus=c
        )]
        return got, model.calls[1]

    assert run("") == ([9, 10, 0, 1, 2, 3, 4], 5)
    assert run("down") == ([9, 10, 0, 1, 2, 3, 4], 3)
    assert run("up") == ([9, 10, 0, 1, 2, 3, 4], 5)


globals()["test_" + CASE]()
"""


@pytest.mark.parametrize("case", ["local", "corpus", "wrap_collision", "controller", "stream", "bands"])
def test_gpu_suffix_port(site, case):
    _run_patched(f"CASE = {case!r}\n{CHILD}", site)
