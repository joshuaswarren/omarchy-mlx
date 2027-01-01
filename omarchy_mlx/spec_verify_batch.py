# SPDX-License-Identifier: Apache-2.0
"""Vectorized speculative-decode verify (single pass over the batch).

Port of jundot/omlx#6203 (bleugreen/omlx perf/batched-stochastic-verify):
when the requests in a shared verify forward sample (temperature with
top-k and/or top-p), the accept/resample step runs once for all rows
instead of once per request in a Python loop. Plain MLX, no new Metal
kernels.

Two fast paths, then fallbacks (same shape as upstream):
- all rows top-k (1..64, with or without top-p): one fused top-k log-probs
  over (B, k+1, V), then one vectorized accept/resample. Rows with
  different top_k / top_p / temperature are handled by masking. No
  vocab-wide log-probabilities are computed.
- all rows top-p-only on a wide vocab: one batched log-probs, one batched
  nucleus support with a per-row exact flag, one vectorized accept/resample.
- anything else, or mixed sampler kinds: the existing per-row functions.

Draft densities q may be sparse (SparseDraftQ, possibly of different widths
in one batch), dense, or a mix. Greedy requests are not touched.

Sampler duck-typing: the fast paths key off omlx sampler attributes
(_mtp_sampling_logits for the nucleus path, _mtp_sampling_density for the
fused top-k density). Plain mlx-lm style samplers (temp/top_p/top_k/min_p
only) take the dense per-row fallback, which applies temperature scaling
and renormalization itself so accept/resample match sampler()'s
softmax(logits / T). Top-p-only rows from plain samplers therefore never
use the batched nucleus path.
"""

from __future__ import annotations

import math
from typing import List

import mlx.core as mx


# --- plain-MLX sampling helpers (no Metal kernels) ---
def _logprobs(logits_2d):
    return logits_2d - mx.logsumexp(logits_2d, axis=-1, keepdims=True)


def fused_topk_logprobs(values, k, *, normalize=True):
    """Descending top-k (ids, vals) in float32, plain-MLX fallback.

    When normalize is True, values are raw logits and vals are exact float32
    log-probabilities without materializing a vocab-wide buffer.
    """
    source = (
        values.astype(mx.float32)
        - mx.logsumexp(values.astype(mx.float32), axis=-1, keepdims=True)
        if normalize
        else values
    )
    idx = top_k_indices(source, k).astype(mx.int32)
    vals = mx.take_along_axis(source, idx, axis=-1).astype(mx.float32)
    order = mx.argsort(-vals, axis=-1)
    return (
        mx.take_along_axis(idx, order, axis=-1),
        mx.take_along_axis(vals, order, axis=-1),
    )


def top_k_indices(values, k):
    vocab = values.shape[-1]
    if k >= vocab:
        return mx.argsort(-values, axis=-1)[..., :k]
    return mx.argpartition(-values, kth=k - 1, axis=-1)[..., :k]


def top_k_indices_wide(values, k):
    return top_k_indices(values, k)


def apply_top_p(logprobs, top_p):
    sorted_logprobs = mx.sort(logprobs, axis=-1)
    sorted_probs = mx.exp(sorted_logprobs.astype(mx.float32))
    mass_above = mx.cumsum(sorted_probs, axis=-1, reverse=True, inclusive=False)
    total_mass = mass_above[..., :1] + sorted_probs[..., :1]
    num_dropped = (mass_above >= top_p * total_mass).sum(axis=-1, keepdims=True)
    threshold = mx.take_along_axis(sorted_logprobs, num_dropped, axis=-1)
    return mx.where(logprobs < threshold, -float("inf"), logprobs)


def apply_top_k(logprobs, top_k):
    vocab_size = logprobs.shape[-1]
    if not isinstance(top_k, int) or not (0 < top_k < vocab_size):
        raise ValueError(
            f"`top_k` has to be an integer in the (0, {vocab_size}] interval,"
            f" but is {top_k}."
        )
    keep = top_k_indices(logprobs, top_k)
    out = mx.full(logprobs.shape, -float("inf"), dtype=logprobs.dtype)
    return mx.put_along_axis(
        out, keep, mx.take_along_axis(logprobs, keep, axis=-1), axis=-1
    )


def apply_min_p(logprobs, min_p, min_tokens_to_keep=1):
    top_logprobs = mx.max(logprobs, axis=-1, keepdims=True)
    scaled_min_p = top_logprobs + math.log(min_p)
    tokens_to_remove = logprobs < scaled_min_p
    return mx.where(tokens_to_remove, -float("inf"), logprobs)


def apply_top_p_top_k(logprobs, top_p, top_k):
    vocab_size = logprobs.shape[-1]
    if top_k >= vocab_size:
        return apply_top_p(logprobs, top_p)
    idx, vals = fused_topk_logprobs(logprobs, top_k, normalize=False)
    probs = mx.exp(vals)
    mass_above = mx.cumsum(probs, axis=-1) - probs
    vals = mx.where(mass_above < top_p, vals, -float("inf"))
    out = mx.full(logprobs.shape, -float("inf"), dtype=logprobs.dtype)
    return mx.put_along_axis(out, idx, vals, axis=-1)


class SparseDraftQ:
    """Draft log-densities over per-position candidate ids, zero elsewhere."""

    def __init__(self, ids, logq, vocab: int):
        self.ids = ids
        self.logq = logq
        self.vocab = int(vocab)

    def __len__(self) -> int:
        return int(self.ids.shape[0])

    def __getitem__(self, index):
        row = mx.full((self.vocab,), -float("inf"), dtype=mx.float32)
        return mx.put_along_axis(row, self.ids[index], self.logq[index], axis=-1)

    def arrays(self):
        return [self.ids, self.logq]


def _dense_q_rows(draft_accept_lps):
    if isinstance(draft_accept_lps, SparseDraftQ):
        return [draft_accept_lps[i] for i in range(len(draft_accept_lps))]
    return list(draft_accept_lps)


def _accept_lp_for(sampler, lp):
    fused_density = getattr(sampler, "_mtp_sampling_density", None)
    if callable(fused_density):
        top_k = int(getattr(sampler, "top_k", 0) or 0)
        if 0 < top_k < lp.shape[-1]:
            return fused_density(lp)
    temp = float(getattr(sampler, "temp", 0.0) or 0.0)
    if temp == 0.0:
        return lp
    # Manual branch for hook-less (plain mlx-lm style) samplers: unlike
    # upstream, which only exercises this path with omlx samplers carrying
    # _mtp_sampling_logits/_mtp_sampling_density, this port duck-types the
    # sampler API, so temperature must be applied and the result
    # renormalized here. Without this, accept/resample target
    # softmax(logits) while sampler() draws softmax(logits / T).
    # Order matters (w71): mlx-lm filters on the UNSCALED log-probs, then
    # categorical-samples with temperature. So mask first, then scale by
    # 1/T, then renormalize. (Top-k is order-independent, but top-p is not.)
    out = lp
    top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
    min_p = float(getattr(sampler, "min_p", 0.0) or 0.0)
    top_k = int(getattr(sampler, "top_k", 0) or 0)
    if 0.0 < top_p < 1.0 and top_k > 0 and min_p == 0.0:
        out = apply_top_p_top_k(out, top_p, top_k)
    else:
        if 0.0 < top_p < 1.0:
            out = apply_top_p(out, top_p)
        if min_p != 0.0:
            out = apply_min_p(out, min_p)
        if top_k > 0:
            out = apply_top_k(out, top_k)
    scaled = out / temp
    return scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)


def _sparse_top_k(sampler) -> int:
    """Top-k of a sampler whose target filter is exactly top-p + top-k, else 0."""
    top_k = int(getattr(sampler, "top_k", 0) or 0)
    if (
        float(getattr(sampler, "temp", 0.0) or 0.0) <= 0.0
        or not 0 < top_k <= 64
        or float(getattr(sampler, "min_p", 0.0) or 0.0) != 0.0
        or float(getattr(sampler, "xtc_probability", 0.0) or 0.0) > 0.0
    ):
        return 0
    return top_k


def _sparse_support(values, ks, samplers, *, normalize: bool):
    max_k = max(ks)
    ids, vals = fused_topk_logprobs(values, max_k, normalize=normalize)
    if min(ks) < max_k:
        col = mx.arange(max_k, dtype=mx.int32)[None, None, :]
        k_lim = mx.array(ks, dtype=mx.int32)[:, None, None]
        vals = mx.where(col < k_lim, vals, -float("inf"))
    top_ps = [float(getattr(s, "top_p", 0.0) or 0.0) for s in samplers]
    if any(0.0 < p < 1.0 for p in top_ps):
        probs = mx.exp(vals)
        tp = (
            top_ps[0]
            if len(set(top_ps)) == 1
            else mx.array(
                [p if 0.0 < p < 1.0 else float("inf") for p in top_ps],
                dtype=mx.float32,
            )[:, None, None]
        )
        vals = mx.where(mx.cumsum(probs, axis=-1) - probs < tp, vals, -float("inf"))
    temps = [float(s.temp) for s in samplers]
    inv_temp = (
        1.0 / temps[0]
        if len(set(temps)) == 1
        else mx.array([1.0 / t for t in temps], dtype=mx.float32)[:, None, None]
    )
    scaled = vals * inv_temp
    logp = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
    return ids, logp


def _stochastic_verify_tokens_sparse(
    sampler, combined_lp, drafts, draft_accept_lps, top_k, *, normalize=False, limit=None
):
    ids, logp = _sparse_support(combined_lp, [top_k], [sampler], normalize=normalize)
    return _verify_on_support(ids, logp, drafts, draft_accept_lps, limit)


def _q_at_and_sup(ids_k, d, draft_accept_lps_list):
    k = int(d.shape[1])
    if all(isinstance(q, SparseDraftQ) for q in draft_accept_lps_list):
        widths = [int(q.ids.shape[-1]) for q in draft_accept_lps_list]
        max_c = max(widths)
        if min(widths) == max_c:
            q_ids = mx.stack([q.ids[:k].astype(mx.int32) for q in draft_accept_lps_list])
            q_lp = mx.stack([q.logq[:k].astype(mx.float32) for q in draft_accept_lps_list])
        else:
            q_ids = mx.stack(
                [
                    mx.pad(
                        q.ids[:k].astype(mx.int32),
                        [(0, 0), (0, max_c - w)],
                        constant_values=-1,
                    )
                    for q, w in zip(draft_accept_lps_list, widths)
                ]
            )
            q_lp = mx.stack(
                [
                    mx.pad(
                        q.logq[:k].astype(mx.float32),
                        [(0, 0), (0, max_c - w)],
                        constant_values=-float("inf"),
                    )
                    for q, w in zip(draft_accept_lps_list, widths)
                ]
            )
        q_hit = q_ids == d[:, :, None]
        q_at = mx.where(
            mx.any(q_hit, axis=-1),
            mx.sum(mx.where(q_hit, q_lp, 0.0), axis=-1),
            -float("inf"),
        )
        match = ids_k[:, :, :, None] == q_ids[:, :, None, :]
        q_sup = mx.sum(mx.where(match, mx.exp(q_lp)[:, :, None, :], 0.0), axis=-1)
        return q_at, q_sup
    if not any(isinstance(q, SparseDraftQ) for q in draft_accept_lps_list):
        q_rows = mx.stack([mx.stack(q[:k]) for q in draft_accept_lps_list])
        q_at = mx.take_along_axis(q_rows, d[:, :, None], axis=-1).squeeze(-1)
        q_sup = mx.exp(mx.take_along_axis(q_rows, ids_k, axis=-1).astype(mx.float32))
        return q_at, q_sup
    pairs = [
        _q_at_and_sup(ids_k[i : i + 1], d[i : i + 1], [q])
        for i, q in enumerate(draft_accept_lps_list)
    ]
    return (
        mx.concatenate([pair[0] for pair in pairs], axis=0),
        mx.concatenate([pair[1] for pair in pairs], axis=0),
    )


def _verify_on_support_batch(ids, logp, drafts, draft_accept_lps_list, limit=None):
    batch, k = int(drafts.shape[0]), int(drafts.shape[1])
    ids = ids.astype(mx.int32)
    d = drafts.astype(mx.int32)
    hit = ids[:, :k] == d[:, :, None]
    p_at = mx.where(
        mx.any(hit, axis=-1),
        mx.sum(mx.where(hit, logp[:, :k], 0.0), axis=-1),
        -float("inf"),
    )
    q_at, q_sup = _q_at_and_sup(ids[:, :k], d, draft_accept_lps_list)
    ratio = p_at - q_at
    u = mx.random.uniform(shape=(batch, k))
    acc = mx.logical_or(ratio >= 0, mx.log(u) < ratio)
    if limit is not None:
        acc = mx.logical_and(acc, mx.arange(k) < limit)
    m_arr = mx.cumprod(acc.astype(mx.int32), axis=1).sum(axis=1, keepdims=True)
    p_sup = mx.exp(logp[:, :k])
    res = mx.maximum(p_sup - q_sup, 0.0)
    z = res.sum(axis=-1, keepdims=True)
    res_dist = mx.where(z > 0, res, p_sup)
    if limit is not None:
        res_dist = mx.where((mx.arange(k) == limit)[:, None], p_sup, res_dist)
    res_pos = mx.random.categorical(mx.log(res_dist))
    res_samples = mx.take_along_axis(ids[:, :k], res_pos[:, :, None], axis=-1).squeeze(-1)
    bonus_pos = mx.random.categorical(logp[:, k])
    bonus_tok = mx.take_along_axis(ids[:, k], bonus_pos[:, None], axis=-1)
    return mx.concatenate([m_arr.astype(mx.int32), d, res_samples, bonus_tok], axis=1)


def _verify_on_support(ids, logp, drafts, draft_accept_lps, limit=None):
    return _verify_on_support_batch(
        ids[None], logp[None], drafts[None], [draft_accept_lps], limit
    )[0]


_NUCLEUS_CANDIDATES = 512


def _nucleus_verify_eligible(sampler, vocab: int) -> bool:
    top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
    return (
        vocab > 2 * _NUCLEUS_CANDIDATES
        and float(getattr(sampler, "temp", 0.0) or 0.0) > 0.0
        and 0.0 < top_p < 1.0
        and int(getattr(sampler, "top_k", 0) or 0) == 0
        and float(getattr(sampler, "min_p", 0.0) or 0.0) == 0.0
        and float(getattr(sampler, "xtc_probability", 0.0) or 0.0) <= 0.0
        and getattr(sampler, "_mtp_sampling_logits", None) is not None
    )


def _nucleus_support_core(combined_lp, top_p, inv_temp):
    ids = top_k_indices_wide(combined_lp, _NUCLEUS_CANDIDATES)
    vals = mx.take_along_axis(combined_lp, ids, axis=-1)
    order = mx.argsort(-vals.astype(mx.float32), axis=-1)
    vals = mx.take_along_axis(vals, order, axis=-1)
    ids = mx.take_along_axis(ids, order, axis=-1)
    probs = mx.exp(vals.astype(mx.float32))
    total = mx.exp(combined_lp.astype(mx.float32)).sum(axis=-1, keepdims=True)
    mass_above = mx.cumsum(probs, axis=-1, inclusive=False)
    num_kept = (mass_above < top_p * total).sum(axis=-1, keepdims=True).astype(mx.int32)
    cutoff = mx.take_along_axis(vals, num_kept - 1, axis=-1)
    exact = mx.all(vals[..., -1:] < cutoff, axis=(-2, -1))
    scaled = (mx.where(vals < cutoff, -float("inf"), vals) * inv_temp).astype(mx.float32)
    logp = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
    return ids, logp, exact


def _nucleus_support(sampler, combined_lp):
    return _nucleus_support_core(
        combined_lp, float(sampler.top_p), 1.0 / float(sampler.temp)
    )


def verify_stochastic_batch(samplers, logits, drafts, draft_accept_lps_list):
    """Batched speculative-verify packet + log-probs (or None when skipped).

    Fast paths first (all top-k; all top-p-only wide vocab), then the
    per-row fallback. Packet layout per row: [m, drafts..., resamples...,
    bonus, exact]. Greedy rows are not handled here.
    """
    ks = [_sparse_top_k(s) for s in samplers]
    if all(ks):
        ids, logp = _sparse_support(logits, ks, samplers, normalize=True)
        packet = _verify_on_support_batch(ids, logp, drafts, draft_accept_lps_list)
        return (
            mx.concatenate([packet, mx.ones((len(samplers), 1), dtype=mx.int32)], axis=1),
            None,
        )
    vocab = int(logits.shape[-1])
    if all(_nucleus_verify_eligible(s, vocab) for s in samplers):
        lp = _logprobs(logits)
        top_ps = [float(s.top_p) for s in samplers]
        temps = [float(s.temp) for s in samplers]
        top_p = (
            top_ps[0]
            if len(set(top_ps)) == 1
            else mx.array(top_ps, dtype=mx.float32)[:, None, None]
        )
        inv_temp = (
            1.0 / temps[0]
            if len(set(temps)) == 1
            else mx.array([1.0 / t for t in temps], dtype=lp.dtype)[:, None, None]
        )
        ids, logp, exact = _nucleus_support_core(lp, top_p, inv_temp)
        packet = _verify_on_support_batch(ids, logp, drafts, draft_accept_lps_list)
        return mx.concatenate([packet, exact.astype(mx.int32)[:, None]], axis=1), lp
    if not any(ks):
        lp = _logprobs(logits)
        nucleus = [
            i for i in range(len(samplers))
            if _nucleus_verify_eligible(samplers[i], vocab)
        ]
        if len(nucleus) <= 1:
            host_arr = mx.stack(
                [
                    _verify_stochastic(samplers[i], lp[i], drafts[i],
                                       draft_accept_lps_list[i])
                    for i in range(len(samplers))
                ]
            )
            return host_arr, lp
        return (
            _grouped_rows(samplers, logits, drafts, draft_accept_lps_list,
                          ks, nucleus, lp),
            lp,
        )
    return (
        _grouped_rows(samplers, logits, drafts, draft_accept_lps_list,
                      ks, None, None),
        None,
    )


def _grouped_rows(samplers, logits, drafts, draft_accept_lps_list, ks,
                  nucleus, lp):
    """One batched pass per fast-path kind, then per-row dense leftovers.

    Mixed sampler kinds used to issue a full dispatch chain per row; rows
    sharing a fast path (all top-k sparse, all nucleus-eligible) verify in
    one grouped call each, and only dense-fallback rows keep per-row calls.
    """
    vocab = int(logits.shape[-1])
    packets = {}
    group = [i for i in range(len(samplers)) if ks[i]]
    if group:
        rows = mx.array(group, dtype=mx.int32)
        ids, logp = _sparse_support(
            mx.take(logits, rows, axis=0),
            [ks[i] for i in group],
            [samplers[i] for i in group],
            normalize=True,
        )
        packet = _verify_on_support_batch(
            ids, logp, mx.take(drafts, rows, axis=0),
            [draft_accept_lps_list[i] for i in group],
        )
        packet = mx.concatenate(
            [packet, mx.ones((len(group), 1), dtype=mx.int32)], axis=1
        )
        for j, i in enumerate(group):
            packets[i] = packet[j]
    rest = [i for i in range(len(samplers)) if not ks[i]]
    if nucleus is None:
        nucleus = [
            i for i in rest if _nucleus_verify_eligible(samplers[i], vocab)
        ]
    dense = [i for i in rest if i not in set(nucleus)]
    if nucleus:
        rows = mx.array(nucleus, dtype=mx.int32)
        lp_n = (
            mx.take(lp, rows, axis=0)
            if lp is not None
            else _logprobs(mx.take(logits, rows, axis=0))
        )
        top_ps = [float(samplers[i].top_p) for i in nucleus]
        temps = [float(samplers[i].temp) for i in nucleus]
        top_p = (
            top_ps[0]
            if len(set(top_ps)) == 1
            else mx.array(top_ps, dtype=mx.float32)[:, None, None]
        )
        inv_temp = (
            1.0 / temps[0]
            if len(set(temps)) == 1
            else mx.array(
                [1.0 / t for t in temps], dtype=lp_n.dtype
            )[:, None, None]
        )
        ids, logp_n, exact = _nucleus_support_core(lp_n, top_p, inv_temp)
        packet = _verify_on_support_batch(
            ids, logp_n, mx.take(drafts, rows, axis=0),
            [draft_accept_lps_list[i] for i in nucleus],
        )
        packet = mx.concatenate(
            [packet, exact.astype(mx.int32)[:, None]], axis=1
        )
        for j, i in enumerate(nucleus):
            packets[i] = packet[j]
    if dense:
        rows = mx.array(dense, dtype=mx.int32)
        lp_d = (
            mx.take(lp, rows, axis=0)
            if lp is not None
            else _logprobs(mx.take(logits, rows, axis=0))
        )
        for j, i in enumerate(dense):
            packets[i] = _verify_stochastic(
                samplers[i], lp_d[j], drafts[i], draft_accept_lps_list[i]
            )
    return mx.stack([packets[i] for i in range(len(samplers))])


_verify_stochastic_batch = verify_stochastic_batch


def _verify_stochastic(sampler, combined_lp, drafts, draft_accept_lps):
    if int(drafts.shape[0]) > 0 and _nucleus_verify_eligible(
        sampler, combined_lp.shape[-1]
    ):
        ids, logp, exact = _nucleus_support(sampler, combined_lp)
        packet = _verify_on_support(ids, logp, drafts, draft_accept_lps)
        return mx.concatenate([packet, exact.astype(mx.int32).reshape(1)])
    packet = _stochastic_verify_tokens(sampler, combined_lp, drafts, draft_accept_lps)
    return mx.concatenate([packet, mx.ones((1,), dtype=mx.int32)])


def _settled_verify(host, sampler, combined_lp, drafts, draft_accept_lps):
    *packet, exact = host
    if exact:
        return packet
    return _stochastic_verify_tokens(sampler, combined_lp, drafts, draft_accept_lps).tolist()


def _stochastic_verify_tokens(sampler, combined_lp, drafts, draft_accept_lps):
    k = int(drafts.shape[0])
    top_k = _sparse_top_k(sampler)
    if top_k and k > 0:
        return _stochastic_verify_tokens_sparse(
            sampler, combined_lp, drafts,
            draft_accept_lps, top_k,
        )
    sampling_logits = getattr(sampler, "_mtp_sampling_logits", None)
    filtered = None
    if sampling_logits is None:
        accept_rows = _accept_lp_for(sampler, combined_lp)
    else:
        filtered = sampling_logits(combined_lp)
        density = filtered.astype(mx.float32)
        accept_rows = density - mx.logsumexp(density, axis=-1, keepdims=True)
    q_rows = mx.stack(_dense_q_rows(draft_accept_lps))
    idx = drafts.astype(mx.int32)[:, None]
    p_at = mx.take_along_axis(accept_rows[:k], idx, axis=-1).squeeze(-1)
    q_at = mx.take_along_axis(q_rows, idx, axis=-1).squeeze(-1)
    ratio = p_at - q_at
    u = mx.random.uniform(shape=(k,))
    acc = mx.logical_or(ratio >= 0, mx.log(u) < ratio)
    m_arr = mx.cumprod(acc.astype(mx.int32)).sum().reshape(1)
    p_all = mx.exp(accept_rows[:k])
    res = mx.maximum(p_all - mx.exp(q_rows), 0.0)
    z = res.sum(axis=-1, keepdims=True)
    res_dist = mx.where(z > 0, res, p_all)
    res_samples = mx.random.categorical(mx.log(res_dist))
    bonus_tok = (
        sampler(combined_lp[k : k + 1])
        if filtered is None
        else mx.random.categorical(filtered[k : k + 1])
    ).reshape(1)
    return mx.concatenate(
        [
            m_arr.astype(mx.int32),
            drafts.astype(mx.int32),
            res_samples.astype(mx.int32),
            bonus_tok.astype(mx.int32),
        ]
    )


def _copy_draft_q(copied: List[int], vocab: int) -> SparseDraftQ:
    ids = mx.array(copied, dtype=mx.int32)[:, None]
    return SparseDraftQ(ids, mx.zeros(ids.shape, dtype=mx.float32), vocab)
