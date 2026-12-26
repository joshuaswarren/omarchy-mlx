# SPDX-License-Identifier: Apache-2.0
"""Parity tests for the vectorized speculative-verify pass.

Port of the jundot/omlx#6203 test additions: the batched support equals
the per-row support bit for bit (sparse top-k with mixed params; nucleus
with per-row exact flags), and the batched verify keeps the distribution
while skipping vocab-wide log-probs on the sparse path.
"""

import pytest

mx = pytest.importorskip("mlx.core", reason="needs an MLX GPU backend")

from omarchy_mlx import spec_verify_batch as sv


class _S:
    def __init__(self, temp=1.0, top_p=0.0, top_k=0, min_p=0.0, xtc=0.0,
                 sampling_logits=None):
        self.temp = temp
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.xtc_probability = xtc
        self._mtp_sampling_logits = sampling_logits

    def __call__(self, logits):
        # Independent oracle mirroring mlx-lm's make_sampler order with raw
        # mx ops only (deliberately NOT sv._accept_lp_for: the reference
        # must not run the code under test). Filter on the unscaled
        # log-probs, then categorical-sample with temperature.
        out = logits.astype(mx.float32)
        if 0.0 < float(self.top_p) < 1.0:
            order = mx.argsort(-out, axis=-1)
            vals = mx.take_along_axis(out, order, axis=-1)
            probs = mx.exp(vals - mx.max(vals, axis=-1, keepdims=True))
            mass_above = mx.cumsum(probs, axis=-1, reverse=True, inclusive=False)
            keep = mass_above < float(self.top_p) * probs.sum(
                axis=-1, keepdims=True
            )
            cutoff = mx.min(
                mx.where(keep, vals, mx.max(vals, axis=-1, keepdims=True)),
                axis=-1,
                keepdims=True,
            )
            out = mx.where(out < cutoff, -float("inf"), out)
        t = float(self.temp) if float(self.temp) > 0 else 1.0
        return mx.random.categorical(out / t)


def _stack_dense_q_reference(ids, drafts, q_rows):
    full = mx.stack([mx.stack(q[: drafts.shape[1]]) for q in q_rows])
    at = mx.take_along_axis(full, drafts[:, :, None], axis=-1).squeeze(-1)
    support = mx.exp(mx.take_along_axis(full, ids, axis=-1).astype(mx.float32))
    return at, support


def _assert_same_bits(result, reference):
    assert result.shape == reference.shape
    assert result.dtype == reference.dtype
    assert mx.array_equal(result.view(mx.uint8), reference.view(mx.uint8)).item()


@pytest.fixture
def cpu_dense_gather(monkeypatch):
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    # Exercise the large-workload path with tiny, exact fixtures.
    monkeypatch.setattr(sv, "_DENSE_Q_MIN_VOCAB", 1)
    monkeypatch.setattr(sv, "_DENSE_Q_MIN_STACK_BYTES", 1)
    try:
        yield
    finally:
        mx.set_default_device(previous)


@pytest.mark.parametrize("mixed_sparse", [False, True])
def test_dense_acceptance_gathers_only_selected_values(mixed_sparse, cpu_dense_gather, monkeypatch):
    # Include rows past the active verification depth, mixed dtypes and
    # storage, repeated ids, and -inf / signed-zero log probabilities.
    row = mx.array([0.0, -0.0, -float("inf"), -0.125, -0.25, -0.75, -2.0])
    a = mx.stack([row, row[::-1], row]).astype(mx.bfloat16)
    b = [row[::-1].astype(mx.float16), (row - 0.5).astype(mx.float16), row]
    drafts = mx.array([[1, 6], [0, 2]], dtype=mx.int32)
    ids = mx.array([[[2, 1, 2], [5, 4, 6]], [[0, 4, 1], [6, 2, 2]]])
    if mixed_sparse:
        # An equivalent sparse row with the whole sorted id set. The mixed
        # path verifies each row independently and promotes on concatenate.
        b = sv.SparseDraftQ(mx.broadcast_to(mx.arange(7), (3, 7)), mx.stack(b), 7)
        q_at, q_sup = _stack_dense_q_reference(ids, drafts, [a, b.logq])
    else:
        q_at, q_sup = _stack_dense_q_reference(ids, drafts, [a, b])
        stack = mx.stack

        def stack_selected(rows):
            assert all(row.shape[-1] <= ids.shape[-1] + 1 for row in rows)
            return stack(rows)

        monkeypatch.setattr(mx, "stack", stack_selected)
    for result, reference in zip(sv._q_at_and_sup(ids, drafts, [a, b]), (q_at, q_sup)):
        _assert_same_bits(result, reference)


def test_dense_acceptance_preserves_seeded_verify_packet(cpu_dense_gather, monkeypatch):
    target = mx.array([0.07, 0.18, 0.32, 0.43])
    draft_q = mx.log(mx.array([0.1, 0.4, 0.2, 0.3]))
    logits = mx.broadcast_to(mx.log(target), (2, 3, 4))
    samplers = [_S(top_k=2), _S(top_k=3, temp=0.8)]
    drafts = mx.array([[1, 2], [3, 0]], dtype=mx.int32)
    dense = [mx.stack([draft_q, draft_q]), [draft_q, draft_q[::-1]]]

    def packets():
        for seed in (17, 43, 211):
            mx.random.seed(seed)
            packet, lp = sv.verify_stochastic_batch(samplers, logits, drafts, dense)
            assert lp is None
            mx.eval(packet)
            yield packet

    actual = list(packets())
    monkeypatch.setattr(sv, "_q_at_and_sup", _stack_dense_q_reference)
    for packet, reference in zip(actual, packets()):
        _assert_same_bits(packet, reference)


def test_batched_sparse_support_matches_per_row_mixed_params():
    mx.random.seed(41)
    logits = mx.random.normal((4, 5, 4096)).astype(mx.bfloat16) * 2.0
    logits = logits.at[:, :, :12].add(mx.array(14.0, dtype=mx.bfloat16))
    samplers = [
        _S(temp=0.7, top_p=0.95, top_k=20),
        _S(temp=1.0, top_p=0.9, top_k=8),
        _S(temp=0.5, top_p=1.0, top_k=32),
        _S(temp=1.2, top_p=0.0, top_k=5),
    ]
    ks = [sv._sparse_top_k(s) for s in samplers]
    b_ids, b_logp = sv._sparse_support(logits, ks, samplers, normalize=True)
    for i, (sampler, k) in enumerate(zip(samplers, ks)):
        r_ids, r_logp = sv._sparse_support(logits[i], [k], [sampler], normalize=True)
        # bf16 ties make argpartition order shape/backend dependent, so
        # compare the top-k as sets: sort by id, then compare values in
        # id order (binds each log-prob to its token).
        b_order = mx.argsort(b_ids[i, :, :k], axis=-1)
        r_order = mx.argsort(r_ids, axis=-1)
        assert mx.array_equal(
            mx.take_along_axis(b_ids[i, :, :k], b_order, axis=-1),
            mx.take_along_axis(r_ids, r_order, axis=-1),
        ).item()
        assert mx.array_equal(
            mx.take_along_axis(b_logp[i, :, :k], b_order, axis=-1),
            mx.take_along_axis(r_logp, r_order, axis=-1),
        ).item()
        if k < max(ks):
            assert mx.all(mx.isneginf(b_logp[i, :, k:])).item()


def test_batched_nucleus_support_matches_per_row_and_flags_inexact_row():
    mx.random.seed(42)
    logits = mx.random.normal((4, 4, 65536)).astype(mx.bfloat16) * 2.0
    logits = logits.at[:, :, :12].add(mx.array(18.0, dtype=mx.bfloat16))
    logits = logits.at[2].multiply(mx.array(0.05, dtype=mx.bfloat16))
    lp = sv._logprobs(logits)
    samplers = [
        _S(temp=0.6, top_p=0.95, sampling_logits=lambda x: x),
        _S(temp=1.0, top_p=0.9, sampling_logits=lambda x: x),
        _S(temp=0.8, top_p=0.95, sampling_logits=lambda x: x),
        _S(temp=1.2, top_p=0.85, sampling_logits=lambda x: x),
    ]
    top_p = mx.array([float(s.top_p) for s in samplers], dtype=mx.float32)[
        :, None, None
    ]
    inv_temp = mx.array([1.0 / float(s.temp) for s in samplers], dtype=lp.dtype)[
        :, None, None
    ]
    b_ids, b_logp, b_exact = sv._nucleus_support_core(lp, top_p, inv_temp)
    assert b_exact.tolist() == [True, True, False, True]
    for i, sampler in enumerate(samplers):
        r_ids, r_logp, r_exact = sv._nucleus_support(sampler, lp[i])
        assert b_exact[i].item() == r_exact.item()
        assert mx.array_equal(b_ids[i], r_ids).item()
        assert mx.array_equal(b_logp[i], r_logp).item()


def test_batched_verify_skips_logprobs_and_handles_heterogeneous_q(monkeypatch):
    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(790)
        target = mx.array([0.05, 0.1, 0.3, 0.55])
        filtered = mx.array([0.0, 0.1, 0.3, 0.55]) / 0.95
        logits = mx.broadcast_to(mx.log(target) + 3.0, (2, 3, 4))
        samplers = [_S(temp=1.0, top_k=3), _S(temp=1.0, top_k=3)]
        q_dense = mx.log(mx.array([0.05, 0.8, 0.1, 0.05]))
        q_copy = sv._copy_draft_q([1, 1], 4)
        q_sparse = sv.SparseDraftQ(
            mx.broadcast_to(mx.arange(4, dtype=mx.int32), (2, 4)),
            mx.broadcast_to(q_dense, (2, 4)),
            4,
        )

        def fail_logprobs(_):
            raise AssertionError("sparse-k batched verify must skip _logprobs")

        monkeypatch.setattr(sv, "_logprobs", fail_logprobs)
        counts = mx.zeros((2, 4), dtype=mx.int32)
        for step in range(64):
            q_list = (
                [q_copy, q_sparse]
                if step % 2 == 0
                else [q_copy, [q_dense, q_dense]]
            )
            samples = []
            for _ in range(64):
                d1 = mx.random.categorical(mx.broadcast_to(q_dense, (2, 4)))
                drafts = mx.stack(
                    [mx.array([1, 1], dtype=mx.int32), d1.astype(mx.int32)]
                )
                pkt, lp_all = sv.verify_stochastic_batch(
                    samplers, logits, drafts, q_list
                )
                assert lp_all is None
                assert pkt.shape == (2, 7)
                assert pkt[:, -1].tolist() == [1, 1]
                samples.append(mx.where(pkt[:, 0] > 0, pkt[:, 1], pkt[:, 3]))
            emitted = mx.stack(samples)
            counts = counts + (emitted[:, :, None] == mx.arange(4)).sum(axis=0)
            mx.eval(counts)
        assert counts[:, 0].tolist() == [0, 0]
        assert mx.all(mx.abs(counts / 4096 - filtered[None, :]) < 0.03)
    finally:
        mx.set_default_device(previous_device)

    mixed_samplers = [_S(temp=1.0, top_k=3), _S(temp=1.0, min_p=0.1)]
    logits_m = mx.broadcast_to(mx.log(mx.array([0.05, 0.1, 0.3, 0.55])), (2, 3, 4))
    q_m = mx.log(mx.array([0.25, 0.25, 0.25, 0.25]))
    drafts_m = mx.array([[1, 2], [2, 3]], dtype=mx.int32)
    monkeypatch.undo()
    pkt_m, lp_m = sv.verify_stochastic_batch(
        mixed_samplers, logits_m, drafts_m, [[q_m, q_m], [q_m, q_m]]
    )
    assert lp_m is None
    assert pkt_m.shape == (2, 7)
    assert pkt_m[:, -1].tolist() == [1, 1]


def _hist_of(tokens, V):
    return (tokens[:, None] == mx.arange(V)).sum(axis=0).astype(mx.float32)


@pytest.mark.parametrize("temp,top_p", [(0.5, 0.0), (0.5, 0.9), (0.7, 0.8)])
def test_dense_fallback_preserves_sampler_distribution(temp, top_p):
    # wFW repro + w71 ordering: the dense per-row fallback must emit the
    # sampler's own distribution - tempered, filtered on the unscaled
    # log-probs (mlx-lm order), renormalized. Compares the verify path
    # against direct sampler draws, so the reference is not circular.
    # S=64 rows per call exercise the dense per-row fallback inside
    # verify_stochastic_batch (no _mtp_* hooks, no top-k).
    mx.random.seed(1234 + int(temp * 10))
    V, S, K = 48, 64, 1
    raw = mx.random.uniform(shape=(V,)).astype(mx.float32)
    logits = mx.log(raw / raw.sum())
    q = mx.log(mx.full((V,), 1.0 / V))
    samplers = [_S(temp=temp, top_p=top_p) for _ in range(S)]
    lps = mx.broadcast_to(logits, (S, K + 1, V))
    N = 8192
    all_drafts = mx.random.categorical(mx.broadcast_to(q, (N, V))).astype(mx.int32)[
        :, None
    ]
    hist = mx.zeros((V,), dtype=mx.float32)
    for s in range(0, N, S):
        d = all_drafts[s : s + S]
        pkt, _ = sv.verify_stochastic_batch(samplers, lps, d, [[q]] * S)
        assert pkt.shape == (S, K + 4)
        assert pkt[:, -1].tolist() == [1] * S
        first = mx.where(pkt[:, 0] > 0, pkt[:, 1], pkt[:, 2])
        hist = hist + _hist_of(first, V)
        mx.eval(hist)
    direct = mx.zeros((V,), dtype=mx.float32)
    one = _S(temp=temp, top_p=top_p)
    for s in range(0, N, S):
        draws = one(mx.broadcast_to(logits, (S, V)))
        direct = direct + _hist_of(draws.reshape(-1), V)
        mx.eval(direct)
    freq = hist / N
    ref = direct / N
    mx.eval(freq, ref)
    assert mx.max(mx.abs(freq - ref)).item() < 0.05


def test_dense_fallback_top_p_temperature_matches_closed_form():
    # wFW's separating case: logits [2,1,.5,0,-.5,-1], top_p=0.8, T=0.5.
    # mlx-lm order (filter unscaled, then temper) keeps {0,1,2} and emits
    # [0.844,0.114,0.042,0,0,0]. The scale-first mutant keeps only {0}
    # (tempered top-p sees 0.844 >= 0.8) and emits token 0 always, so this
    # test fails on the mutant by construction.
    mx.random.seed(99)
    V, S, K, T = 6, 64, 1, 0.5
    logits = mx.array([2.0, 1.0, 0.5, 0.0, -0.5, -1.0], dtype=mx.float32)
    closed = mx.array([0.844, 0.114, 0.042, 0.0, 0.0, 0.0], dtype=mx.float32)
    assert abs(closed.sum().item() - 1.0) < 0.002
    degenerate = mx.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)
    q = mx.log(mx.full((V,), 1.0 / V))
    samplers = [_S(temp=T, top_p=0.8) for _ in range(S)]
    lps = mx.broadcast_to(logits, (S, K + 1, V))
    N = 8192
    all_drafts = mx.random.categorical(mx.broadcast_to(q, (N, V))).astype(mx.int32)[
        :, None
    ]
    hist = mx.zeros((V,), dtype=mx.float32)
    for s in range(0, N, S):
        d = all_drafts[s : s + S]
        pkt, _ = sv.verify_stochastic_batch(samplers, lps, d, [[q]] * S)
        assert pkt.shape == (S, K + 4)
        first = mx.where(pkt[:, 0] > 0, pkt[:, 1], pkt[:, 2])
        hist = hist + _hist_of(first, V)
        mx.eval(hist)
    freq = hist / N
    mx.eval(freq)
    assert mx.max(mx.abs(freq - closed)).item() < 0.03
    assert mx.max(mx.abs(freq - degenerate)).item() > 0.10


def test_dense_fallback_temperature_only_matches_analytic_target():
    # Temperature-only plain sampler (T=0.5, no hooks, no filters): the
    # verify path must emit softmax(logits / T). Spread-out logits so the
    # tempered and untempered distributions differ well beyond noise.
    mx.random.seed(7)
    V, S, K, T = 6, 64, 1, 0.5
    logits = mx.array([2.0, 1.0, 0.5, 0.0, -0.5, -1.0], dtype=mx.float32)
    target = mx.softmax(logits / T)
    untarget = mx.softmax(logits)
    assert mx.max(mx.abs(target - untarget)).item() > 0.20
    q = mx.log(mx.full((V,), 1.0 / V))
    samplers = [_S(temp=T) for _ in range(S)]
    lps = mx.broadcast_to(logits, (S, K + 1, V))
    N = 8192
    all_drafts = mx.random.categorical(mx.broadcast_to(q, (N, V))).astype(mx.int32)[
        :, None
    ]
    hist = mx.zeros((V,), dtype=mx.float32)
    for s in range(0, N, S):
        d = all_drafts[s : s + S]
        pkt, _ = sv.verify_stochastic_batch(samplers, lps, d, [[q]] * S)
        assert pkt.shape == (S, K + 4)
        first = mx.where(pkt[:, 0] > 0, pkt[:, 1], pkt[:, 2])
        hist = hist + _hist_of(first, V)
        mx.eval(hist)
    freq = hist / N
    mx.eval(freq)
    assert mx.max(mx.abs(freq - target)).item() < 0.05
    assert mx.max(mx.abs(freq - untarget)).item() > 0.10
