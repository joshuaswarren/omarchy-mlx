# SPDX-License-Identifier: MIT
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
"""DFlash2 suffix drafting: 3-5 candidates, 95%+ acceptance, >2x decode latency.

The small model is an order-2 Markov table. The target is the same rule with
a per-forward cost, which is the decode-bound shape speculative decoding
exploits: one verify scores the whole suffix. ``decode`` is the integrated
loop; the Inkling-2 ``dflash2_generate_step`` calls the same ``propose_suffix``.
"""

import ast
import time
from pathlib import Path

import pytest

from omarchy_mlx.dflash2_suffix import (
    DRAFT_MAX,
    DRAFT_MIN,
    SUFFIX_CONTEXT,
    MarkovSuffixModel,
    accept_prefix,
    attach_suffix_model,
    decode,
    decode_plain,
    propose_suffix,
)

REPO = Path(__file__).resolve().parents[1]
PATCHES = (
    REPO / "patches" / "mlx-lm-inkling2-dflash2.patch",
    REPO / "patches" / "mlx-lm-0.32" / "mlx-lm-inkling2-dflash2.patch",
)
VOCAB = 64


def _rule(left: int, right: int) -> int:
    return (left * 3 + right + 1) % VOCAB


def _next(ctx: list[int]) -> int:
    if len(ctx) >= 2:
        return _rule(ctx[-2], ctx[-1])
    if ctx:
        return (ctx[-1] * 3 + 1) % VOCAB
    return 0


class ChainTarget:
    """Greedy chain. Each prefill/verify burns a fixed cost, like a decode step."""

    def __init__(self, burn=None):
        self.ctx: list[int] = []
        self.calls = 0
        self.burn = burn
        self._sink = 0

    def _cost(self):
        self.calls += 1
        if self.burn is not None:
            self._sink ^= self.burn()

    def prefill(self, prompt):
        self._cost()
        self.ctx = list(prompt)
        return _next(self.ctx)

    def verify(self, window):
        self._cost()
        ctx = list(self.ctx)
        preds = []
        for tok in window:
            ctx.append(int(tok))
            preds.append(_next(ctx))
        self.ctx = ctx
        return preds

    def rollback(self, n_tokens):
        n_tokens = int(n_tokens)
        if n_tokens < 0 or n_tokens > len(self.ctx):
            raise ValueError(f"rollback {n_tokens} against cache {len(self.ctx)}")
        if n_tokens:
            self.ctx = self.ctx[:-n_tokens]


class FlakySuffix:
    """Exact drafter, except every ``every``-th drafted token is wrong.

    Errors land on a block boundary (``every % k == 0``), so each miss rejects
    one token and the measured rate stays above 95% without a random draw.
    """

    def __init__(self, inner, every=40):
        self.inner = inner
        self.every = every
        self.calls = 0
        self.issued = 0

    def propose(self, context, k):
        self.calls += 1
        out = []
        for tok in self.inner.propose(context, k):
            self.issued += 1
            if self.issued % self.every == 0:
                tok = (int(tok) + 1) % VOCAB
            out.append(tok)
        return out


def _fitted():
    model = MarkovSuffixModel(order=2)
    model.fit_rule(_rule, VOCAB)
    # Order-1 / empty-adjacent keys the first prompt steps can hit.
    for right in range(VOCAB):
        model.learn([right], (right * 3 + 1) % VOCAB)
    return model


def _extract_added_file(patch: Path) -> str:
    lines = []
    for line in patch.read_text(encoding="utf-8").splitlines():
        if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
            continue
        if line.startswith("+"):
            lines.append(line[1:])
    return "\n".join(lines) + "\n"


def test_propose_suffix_is_one_call_of_three_to_five_tokens():
    model = _fitted()
    context = [1, 2, 3]
    for k in (3, 4, 5):
        before = model.calls
        drafts = propose_suffix(model, context, k)
        assert model.calls == before + 1
        assert len(drafts) == k
        assert DRAFT_MIN <= len(drafts) <= DRAFT_MAX
    with pytest.raises(ValueError):
        propose_suffix(model, context, 2)
    with pytest.raises(ValueError):
        propose_suffix(model, context, 6)
    with pytest.raises(ValueError):
        propose_suffix(model, [], 4)


def test_accept_prefix_stops_at_the_first_mismatch():
    assert accept_prefix([1, 2, 3, 4], [1, 2, 3, 4, 9]) == 4
    assert accept_prefix([1, 2, 8, 4], [1, 2, 3, 4, 9]) == 2
    assert accept_prefix([7, 2, 3], [1, 2, 3, 0]) == 0


def test_small_model_acceptance_is_at_least_95_percent_and_lossless():
    prompt = [4, 9, 12]
    model = _fitted()
    spec = decode(prompt, ChainTarget(), model, max_tokens=81, k=4)
    plain = decode_plain(prompt, ChainTarget(), max_tokens=81)

    assert spec.tokens == plain.tokens
    assert spec.rounds >= 1
    assert spec.draft_lengths
    assert all(DRAFT_MIN <= n <= DRAFT_MAX for n in spec.draft_lengths)
    assert all(n == 4 for n in spec.draft_lengths)
    assert spec.drafted == spec.rounds * 4
    # One propose per decode step, not one per candidate token.
    assert model.calls == spec.rounds
    # 1 prefill + 16 rounds of (4 drafts + 1 bonus) = 81 emitted.
    # Drafted tokens exclude the bonus, so this is 16*4, not 80.
    assert spec.rounds == 16
    assert spec.drafted == 64
    assert spec.acceptance_rate >= 0.95
    assert spec.accepted == spec.drafted

    flaky = FlakySuffix(_fitted(), every=40)
    noisy = decode(prompt, ChainTarget(), flaky, max_tokens=51, k=4)
    assert noisy.tokens == plain.tokens[:51]
    # 1 prefill + 10*(4+1) = 51 emitted; 10*4 drafted; the 40th draft misses.
    assert noisy.rounds == 10
    assert noisy.drafted == 40
    assert noisy.accepted == 39
    assert noisy.acceptance_rate == pytest.approx(0.975)
    assert flaky.calls == noisy.rounds


def test_decode_loop_cuts_synthetic_latency_by_more_than_2x():
    """Each target forward costs 1. Suffix verify emits several tokens per call."""
    prompt = [8, 1, 6]
    max_tokens = 31
    k = 4
    plain = decode_plain(prompt, ChainTarget(), max_tokens=max_tokens, call_cost=1.0)
    spec = decode(prompt, ChainTarget(), _fitted(), max_tokens=max_tokens, k=k, call_cost=1.0)

    assert spec.tokens == plain.tokens
    assert len(spec.tokens) == max_tokens
    assert all(DRAFT_MIN <= n <= DRAFT_MAX for n in spec.draft_lengths)
    speedup = plain.latency / spec.latency
    assert spec.target_calls * 2 < plain.target_calls
    assert speedup > 2.0
    # 1 prefill + 6 verifies of 4 drafts + bonus, versus 31 plain forwards.
    assert spec.target_calls == 7
    assert plain.target_calls == max_tokens
    assert speedup == pytest.approx(31 / 7)


def test_wall_clock_speedup_on_synthetic_target_forwards():
    """Same loop, with a fixed CPU burn standing in for a decode forward."""

    def burn():
        x = 2166136261
        for i in range(120_000):
            x ^= (x + i * 1664525) & 0xFFFFFFFF
            x = (x * 16777619) & 0xFFFFFFFF
        return x

    prompt = [2, 5, 7]
    max_tokens = 31

    def once():
        plain_t = ChainTarget(burn)
        spec_t = ChainTarget(burn)
        t0 = time.perf_counter()
        plain = decode_plain(prompt, plain_t, max_tokens=max_tokens)
        plain_dt = time.perf_counter() - t0
        t1 = time.perf_counter()
        spec = decode(prompt, spec_t, _fitted(), max_tokens=max_tokens, k=4)
        spec_dt = time.perf_counter() - t1
        return plain, spec, plain_dt, spec_dt, plain_t.calls, spec_t.calls

    # Warm the burn so the first timed pass is not a cold-interpreter outlier.
    once()
    ratios = []
    for _ in range(3):
        plain, spec, plain_dt, spec_dt, plain_calls, spec_calls = once()
        assert spec.tokens == plain.tokens
        assert plain_calls == 31 and spec_calls == 7
        ratios.append(plain_dt / spec_dt)
    assert min(ratios) > 2.0


def test_eos_and_short_tail_stay_lossless():
    prompt = [3, 3]
    plain = decode_plain(prompt, ChainTarget(), max_tokens=6)
    eos = plain.tokens[2]
    spec = decode(prompt, ChainTarget(), _fitted(), max_tokens=17, k=5, eos=eos)
    assert spec.tokens == plain.tokens[:3]
    assert spec.tokens[-1] == eos
    assert all(DRAFT_MIN <= n <= DRAFT_MAX for n in spec.draft_lengths)

    short = decode(prompt, ChainTarget(), _fitted(), max_tokens=2, k=4)
    assert short.tokens == plain.tokens[:2]
    assert short.rounds == 0  # tail shorter than 3 is plain steps, not a 1-token draft


def test_k_outside_3_to_5_is_clamped_in_the_loop():
    prompt = [1, 1]
    wide = decode(prompt, ChainTarget(), _fitted(), max_tokens=21, k=9)
    narrow = decode(prompt, ChainTarget(), _fitted(), max_tokens=21, k=1)
    plain = decode_plain(prompt, ChainTarget(), max_tokens=21)
    assert wide.tokens == plain.tokens
    assert narrow.tokens == plain.tokens
    assert wide.draft_lengths and set(wide.draft_lengths) <= {DRAFT_MAX}
    assert narrow.draft_lengths and set(narrow.draft_lengths) <= {DRAFT_MIN}


def test_dflash2_generate_step_uses_propose_suffix():
    for patch in PATCHES:
        src = _extract_added_file(patch)
        ast.parse(src)
        assert "from omarchy_mlx.dflash2_suffix import SUFFIX_CONTEXT, propose_suffix" in src
        assert 'kwargs.get("suffix_model"' in src
        assert "suffix_model" in src
        assert "propose_suffix(suffix_model, suffix_ctx, want)" in src
        # Resolved once, before the decode loop, not on every token.
        assert src.index("from omarchy_mlx.dflash2_suffix import SUFFIX_CONTEXT, propose_suffix") < src.index(
            "while max_tokens < 0 or ntoks < max_tokens:"
        )
        # One block proposal, inside the configured verify width, never below 3.
        assert "and bs - 1 >= 3" in src
        assert "want = min(5, bs - 1, rem)" in src
        assert "del suffix_ctx[:-SUFFIX_CONTEXT]" in src
    assert PATCHES[0].read_text(encoding="utf-8") == PATCHES[1].read_text(encoding="utf-8")


def test_propose_suffix_passes_only_the_bounded_tail():
    seen = {}

    class Spy:
        def propose(self, context, k):
            seen["n"] = len(context)
            seen["tail"] = list(context)
            return [1, 2, 3][:k] if k == 3 else [1, 2, 3, 4][:k]

    long = list(range(SUFFIX_CONTEXT + 80))
    drafts = propose_suffix(Spy(), long, 4)
    assert drafts == [1, 2, 3, 4]
    assert seen["n"] == SUFFIX_CONTEXT
    assert seen["tail"] == long[-SUFFIX_CONTEXT:]
    # The tail still determines an order-2 draft, so a long prompt stays lossless.
    prompt = long[:8]
    assert decode(prompt, ChainTarget(), _fitted(), max_tokens=11, k=4).tokens == decode_plain(
        prompt, ChainTarget(), max_tokens=11
    ).tokens


def test_attach_suffix_model_sets_the_attribute_the_loop_reads():
    class Drafter:
        pass

    dflash = Drafter()
    model = _fitted()
    attach_suffix_model(dflash, model)
    assert dflash.suffix_model is model
