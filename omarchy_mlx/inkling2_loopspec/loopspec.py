# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""LoopSpec: batched-MoE pipelined self-speculative decoding for Inkling2.

LoopAhead (loopahead.py) already pipelines a looped decode: the oldest row in
flight finishes its last pass and yields the true token, younger rows run
earlier passes and draft the next token from early exits. This module keeps
every one of those semantics and changes only HOW a step executes: the rows'
MoE expert dispatches are deferred and served by ONE stacked SparseMoeBlock
call per core layer per step, so the 128-expert weights -- the bandwidth-bound
cost LoopSpec targets -- stream once per step instead of once per row.

Exactness. Inside one core traversal the rows never interact: a row at pass
p >= 1 re-enters the core from its own prelude output with its own message
bank (``TextModel._run_loop`` resets ``hidden_states`` to ``prelude`` before
every pass after the first). Each row runs the layer body in its own
``DecoderLayer._iter_call`` generator against its own visit cache, so the
fused single-dispatch quantized QKV decode paths keep their required
``batch == 1`` and every per-row cache window stays untouched. The only
stacked call is ``layer.mlp``: ``SparseMoeBlock`` routing, dispatch and
combine are per-row independent, so a [M, 1, H] call returns exactly what M
separate [1, 1, H] calls return. Greedy output is token for token identical
to ``generate_step``: drafts only decide which speculative rows exist, and
every yielded token comes from the oldest row's full-depth head.

The gated second proposal (d2 = 2): when a row finishes pass 2 of 3, its
early exit re-reads the draft. If the pass-2 token disagrees with the pass-1
draft already in flight, the young row is rolled back and respawned from the
pass-2 token -- one pass of work instead of the full pipeline stall a
final-pass miss costs.
"""

from __future__ import annotations

import os
from typing import Any, Generator, Optional, Tuple

import mlx.core as mx
from mlx_lm.models.inkling2.loopahead import _Engine, _Row

from mlx_lm.models.inkling2 import layers as _layers


class _BatchedEngine(_Engine):
    """LoopAhead's engine with the batched-MoE core traversal."""

    def __init__(self, model, cache, greedy, stats, *, gate_d2: bool = True):
        super().__init__(model, cache, greedy, stats)
        self.gate_d2 = gate_d2
        self.stats.setdefault("d2_redirects", 0)
        self.stats.setdefault("batched_steps", 0)

    def advance_serial_prelude(self, row: _Row) -> None:
        """Embed the row and run the prelude layers; its core passes follow."""
        if row.stage != 0 or row.prelude is not None:
            return
        _layers._LAST_NORMED[:] = [None, None]
        hidden = self.lm.embed(mx.array([[row.token]], dtype=mx.uint32))
        row.dtype = hidden.dtype
        row.conv_mask = self.cache[0][1].make_mask(1)
        row.prelude = self._visits(row, 0, self.core.start, 0, (hidden, None))

    def advance_batch(self, rows: list[_Row]) -> None:
        """Run one loop pass for every row; the MoE dispatches stack.

        Rows must be ordered oldest first and past their prelude. Rows sit at
        staggered passes, so row ``k`` visits ``core.start + stage_k * width +
        i`` at core layer ``i`` -- disjoint visits, no cache sharing.
        """
        self.stats["batched_steps"] += 1
        core = self.core
        width = self.width
        if len(rows) == 1:
            # One row: the MoE-boundary suspension buys nothing, so take
            # LoopAhead's serial pass -- one _run_layers call, no per-layer
            # spec machinery.
            row = rows[0]
            first = core.start + row.stage * width
            for visit in range(first, first + width):
                if visit not in row.saved:
                    row.saved[visit] = self._state(visit)
            bank = None
            if row.stage > 0:
                _layers._LAST_NORMED[:] = row.normed
                bank = self.lm._loop_bank(row.prelude, *row.out)
            row.out = self._visits(
                row, core.start, core.stop, first, row.prelude, bank
            )
            row.normed = list(_layers._LAST_NORMED)
            row.stage += 1
            return
        for row in rows:
            first = core.start + row.stage * width
            for visit in range(first, first + width):
                if visit not in row.saved:
                    row.saved[visit] = self._state(visit)
            row.bank = None
            if row.stage > 0:
                # Same slice TextModel._run_loop takes: the block states the
                # core pass accumulated, past the prelude's own entries.
                blocks = row.out[1]
                skip = row.prelude[1].shape[0] + 1
                row.bank = (
                    blocks[skip:],
                    _unweighted_rms(row.out[0].astype(mx.float32)),
                )

        # Layer-major traversal: every row advances through core layer i
        # before any row enters layer i + 1, so each layer's MoE sees all
        # rows at once. Each row runs its own generator (its own visit cache,
        # its own conv mask, batch 1 so the fused QKV paths stay armed); the
        # generators suspend at the MoE boundary and the stacked SparseMoeBlock
        # call serves all rows with one weight stream.
        batch = len(rows)
        for row in rows:
            row.cur = row.prelude
        for i in range(width):
            layer = self.layers[core.start + i]
            # Same-stage rows carry same-shaped banks, and the depth
            # kernel's blocks arg is already (K, N, D) per-row-bank
            # aware — one stacked call per shape group replaces the
            # per-row calls (bitwise-verified on G13C).
            _bank_groups = {}
            for k, row in enumerate(rows):
                if row.bank is not None:
                    _bank_groups.setdefault(
                        (row.bank[0].shape, row.bank[1].shape), []
                    ).append(k)
            _msgs = {}
            for _shape, idxs in _bank_groups.items():
                if len(idxs) == 1:
                    _msgs[idxs[0]] = self.lm.message_input(
                        rows[idxs[0]].bank, i
                    )
                else:
                    for k, m in zip(
                        idxs,
                        self.lm.message_input.forward_stacked(
                            [rows[k].bank for k in idxs], i
                        ),
                    ):
                        _msgs[k] = m
            specs = []
            for k, row in enumerate(rows):
                first = core.start + row.stage * width
                visit = self.cache[first + i]
                specs.append(
                    {
                        "hidden": row.cur[0],
                        "block_states": row.cur[1],
                        "cache": visit,
                        "messages": _msgs.get(k),
                        "normed": getattr(row, "normed", None),
                    }
                )
            if os.environ.get("LS_TRACE"):
                import json as _json

                def _fp(a):
                    if a is None:
                        return None
                    import hashlib

                    import numpy as _np

                    return hashlib.md5(
                        _np.asarray(a.astype(mx.float32)).tobytes()
                    ).hexdigest()[:16]

                _rec = [
                    {
                        "i": i,
                        "k": k,
                        "h": _fp(s["hidden"]),
                        "hdt": str(s["hidden"].dtype),
                        "bs": _fp(s["block_states"]),
                        "bdt": str(s["block_states"].dtype)
                        if s["block_states"] is not None
                        else None,
                        "msg": _fp(s["messages"]),
                        "nm": _fp(s["normed"][1])
                        if s["normed"] is not None
                        else None,
                        "kv_off": getattr(s["cache"][0], "offset", None),
                        "kv": [_fp(s["cache"][0].keys), _fp(s["cache"][0].values)]
                        if getattr(s["cache"][0], "keys", None) is not None
                        else None,
                        "kvdt": [
                            str(s["cache"][0].keys.dtype),
                            str(s["cache"][0].values.dtype),
                        ]
                        if getattr(s["cache"][0], "keys", None) is not None
                        else None,
                        "cv": [
                            _fp(w[-1] if isinstance(w, tuple) else w)
                            for w in s["cache"][1].cache
                        ]
                        if getattr(s["cache"][1], "cache", None) is not None
                        else None,
                        "conv_len": _fp(s["cache"][1].lengths),
                        "kv_idx": getattr(s["cache"][0], "_idx", None),
                        "kv_keep": getattr(s["cache"][0], "keep", None),
                        "kv_max": getattr(s["cache"][0], "max_size", None),
                        "cv_lp": _fp(getattr(s["cache"][1], "_left_padding", None)),
                        "cv_lpl": [
                            _fp(w) for w in getattr(s["cache"][1], "left_padding_list", [])
                        ]
                        if getattr(s["cache"][1], "left_padding_list", None)
                        else None,
                    }
                    for k, s in enumerate(specs)
                ]
                _tf = os.environ["LS_TRACE"]
                with open(_tf, "a") as _fh:
                    for _r in _rec:
                        _fh.write(_json.dumps(_r) + "\n")
            # Rows are independent here (disjoint visit caches), so they
            # may be regrouped freely: partition by messages presence so each
            # uniform group rides one stacked _iter_call_rows pass.
            eligible = (
                os.environ.get("LS_SERIAL") is None
                and all(row.conv_mask is None for row in rows)
                and all(
                    not getattr(s["cache"][1], "mtp_capture", False)
                    for s in specs
                )
                and len({row.stage for row in rows}) == len(rows)
            )
            groups = []
            if eligible:
                by_key = {}
                for k, s in enumerate(specs):
                    key = (
                        s["messages"] is None,
                        s["hidden"].shape,
                        None if s["block_states"] is None else s["block_states"].shape,
                        None if s["messages"] is None else s["messages"].shape,
                    )
                    by_key.setdefault(key, []).append(k)
                groups = list(by_key.values())
            if eligible and groups:
                results = [None] * batch
                gens = []
                for g in groups:
                    if len(g) == 1:
                        # Singleton: the serial generator skips the row-stack
                        # machinery; it still suspends at the same MoE
                        # boundary and joins the shared stacked mlp call.
                        s = specs[g[0]]
                        gens.append(
                            (
                                g,
                                layer._iter_call(
                                    s["hidden"],
                                    s["block_states"],
                                    cache=s["cache"],
                                    conv_mask=rows[g[0]].conv_mask,
                                    messages=s["messages"],
                                ),
                            )
                        )
                    else:
                        gens.append(
                            (g, layer._iter_call_rows([specs[k] for k in g]))
                        )
                if os.environ.get("LS_MLP_GROUP"):
                    for g, gen in gens:
                        try:
                            group_out = gen.send(layer.mlp(next(gen)))
                        except StopIteration as stop:
                            group_out = stop.value
                        for j, k in enumerate(g):
                            results[k] = group_out[j]
                else:
                    # One stacked mlp over all rows in row order, exactly like
                    # the serial fallback: SparseMoeBlock output is not
                    # bit-stable across batch size, so per-group calls fork.
                    per_row = []
                    for g, gen in gens:
                        mi = next(gen)
                        for j, k in enumerate(g):
                            per_row.append((k, mi[j : j + 1]))
                    per_row.sort()
                    mlp_out = layer.mlp(
                        mx.concatenate([mi for _, mi in per_row], axis=0)
                        if batch > 1
                        else per_row[0][1]
                    )
                    for g, gen in gens:
                        try:
                            group_out = gen.send(
                                mx.concatenate(
                                    [mlp_out[k : k + 1] for k in g], axis=0
                                )
                                if len(g) > 1
                                else mlp_out[g[0] : g[0] + 1]
                            )
                        except StopIteration as stop:
                            group_out = stop.value
                        if len(g) == 1:
                            # _iter_call returns the row tuple directly and
                            # leaves the reuse pair in _LAST_NORMED.
                            h, b = group_out[0], group_out[1]
                            results[g[0]] = (
                                h,
                                b,
                                list(_layers._LAST_NORMED),
                            )
                        else:
                            for j, k in enumerate(g):
                                results[k] = group_out[j]
                if os.environ.get("LS_TRACE"):
                    _tf = os.environ["LS_TRACE"]
                    with open(_tf, "a") as _fh:
                        for k, rr in enumerate(results):
                            _fh.write(
                                _json.dumps(
                                    {
                                        "out": 1,
                                        "i": i,
                                        "k": k,
                                        "h": _fp(rr[0]),
                                        "bs": _fp(rr[1]),
                                        "nm": _fp(rr[2][1]) if rr[2] else None,
                                    }
                                )
                                + "\n"
                            )
                for k, row in enumerate(rows):
                    h, b, nm = results[k]
                    row.cur = (h, b)
                    row.normed = nm
            else:
                mlp_ins = []
                meta = []
                for k, row in enumerate(rows):
                    s = specs[k]
                    gen = layer._iter_call(
                        s["hidden"],
                        s["block_states"],
                        cache=s["cache"],
                        conv_mask=row.conv_mask,
                        messages=s["messages"],
                    )
                    mlp_ins.append(next(gen))
                    meta.append((gen, row))
                stacked = (
                    mx.concatenate(mlp_ins, axis=0) if batch > 1 else mlp_ins[0]
                )
                mlp_out = layer.mlp(stacked)
                for k, (gen, row) in enumerate(meta):
                    out_k = mlp_out[k : k + 1] if batch > 1 else mlp_out
                    try:
                        row.cur = gen.send(out_k)
                    except StopIteration as stop:
                        row.cur = stop.value
                    row.normed = list(_layers._LAST_NORMED)
                if os.environ.get("LS_TRACE"):
                    _tf = os.environ["LS_TRACE"]
                    with open(_tf, "a") as _fh:
                        for k, (gen, row) in enumerate(meta):
                            _fh.write(
                                _json.dumps(
                                    {
                                        "out": 1,
                                        "i": i,
                                        "k": k,
                                        "h": _fp(row.cur[0]),
                                        "bs": _fp(row.cur[1]),
                                        "nm": _fp(row.normed[1]),
                                    }
                                )
                                + "\n"
                            )
        for row in rows:
            row.out = row.cur
            row.stage += 1

    # LoopAhead's advance() stays available for the settle path.

    def coda_batched(self, rows: list[_Row]) -> list:
        """One coda traversal whose SparseMoeBlock calls stack the rows.

        ``rows[0]`` must be the verified row: every visit's KV append lands
        during ``next(gen)`` and its conv append during ``gen.send``, both in
        row order, so later rows attend over history plus each earlier row's
        fresh write -- exactly the order the sequential ``head()`` then
        ``draft()`` produced. Non-head appends are snapshotted per visit (KV
        offset before that row's ``next``, conv state after the previous row's
        ``send``) and are still trimmed by ``end_step()``.

        ``_LAST_NORMED`` is restored per row before each ``next`` so the
        fused post-MLP conv's carried norm stays bit-identical to the serial
        traversal; a stale cross-row value would only lose the reuse hit but
        we keep it exact anyway.
        """
        n_coda = len(self.layers) - self.core.stop
        curs = [row.out for row in rows]
        normed = [row.normed for row in rows]
        pending_offsets: dict = {}
        for i in range(n_coda):
            layer = self.layers[self.core.stop + i]
            visit = self.coda_first + i
            entry = self.cache[visit]
            specs = [
                {
                    "hidden": curs[k][0],
                    "block_states": curs[k][1],
                    "cache": entry,
                    "messages": None,
                    "normed": normed[k],
                }
                for k in range(len(rows))
            ]
            batched = (
                len(rows) > 1
                and all(row.conv_mask is None for row in rows)
                and not getattr(entry[1], "mtp_capture", False)
                and all(
                    s["hidden"].shape == specs[0]["hidden"].shape for s in specs
                )
                and all(
                    (s["block_states"] is None) == (specs[0]["block_states"] is None)
                    and (
                        s["block_states"] is None
                        or s["block_states"].shape == specs[0]["block_states"].shape
                    )
                    for s in specs
                )
            )
            if batched:

                def on_next(k, visit=visit, entry=entry):
                    if k > 0:
                        if self.coda_saved is None:
                            self.coda_saved = {}
                        if (
                            visit not in self.coda_saved
                            and visit not in pending_offsets
                        ):
                            pending_offsets[visit] = entry[0].offset

                def on_send(k, visit=visit, entry=entry):
                    if k > 0 and visit in pending_offsets:
                        self.coda_saved[visit] = (
                            pending_offsets.pop(visit),
                            list(entry[1].cache),
                        )

                gen = layer._iter_call_rows(
                    specs, on_next=on_next, on_send=on_send
                )
                stacked = next(gen)
                mlp_out = layer.mlp(stacked)
                try:
                    results = gen.send(mlp_out)
                except StopIteration as stop:
                    results = stop.value
                for k, (h, b, nm) in enumerate(results):
                    curs[k] = (h, b)
                    normed[k] = nm
            else:
                mlp_ins = []
                gens = []
                for k, row in enumerate(rows):
                    if k > 0:
                        if self.coda_saved is None:
                            self.coda_saved = {}
                        if visit not in self.coda_saved and visit not in pending_offsets:
                            pending_offsets[visit] = entry[0].offset
                    _layers._LAST_NORMED[:] = normed[k]
                    gen = layer._iter_call(
                        curs[k][0],
                        curs[k][1],
                        cache=entry,
                        conv_mask=row.conv_mask,
                        messages=None,
                    )
                    mlp_ins.append(next(gen))
                    gens.append((gen, k))
                stacked = (
                    mx.concatenate(mlp_ins, axis=0)
                    if len(rows) > 1
                    else mlp_ins[0]
                )
                mlp_out = layer.mlp(stacked)
                for gen, k in gens:
                    if k > 0 and visit in pending_offsets:
                        self.coda_saved[visit] = (
                            pending_offsets.pop(visit),
                            list(entry[1].cache),
                        )
                    out_k = mlp_out[k : k + 1] if len(rows) > 1 else mlp_out
                    try:
                        curs[k] = gen.send(out_k)
                    except StopIteration as stop:
                        curs[k] = stop.value
                    normed[k] = list(_layers._LAST_NORMED)
        return curs

    def head_from_coda(self, row: _Row, coda_out):
        """The readout half of head(): coda output -> (token, logprobs)."""
        hidden = self.lm._final_states(*coda_out, row.dtype)
        if self.greedy is not None:
            return self.greedy(hidden[:, -1, :])
        logits = self.model._logits(hidden)[:, -1, :]
        logprobs = logits - mx.logsumexp(logits, keepdims=True)
        return mx.argmax(logprobs, axis=-1), logprobs.squeeze(0)

    def head(self, row: _Row):
        return self.head_from_coda(row, self.coda(row))


def _unweighted_rms(x):
    return _layers.unweighted_rms_norm(x)


_DRAFT_TAU_ENV = os.environ.get("MLX_OMARCHY_LOOPSPEC_DRAFT_TAU")
_DRAFT_TAU = None if _DRAFT_TAU_ENV is None else float(_DRAFT_TAU_ENV)


def _draft_confident(logprobs: mx.array, guess: int) -> bool:
    """Guess-confidence gate for the early-exit draft oracle.

    Drafts only decide which speculative rows exist -- every emitted token is
    verified by the oldest row's full-depth head, so skipping a guess is
    exactness-safe by construction. ``logprobs`` is the draft head's lazy
    logprob vector; reading ``logprobs[guess]`` materializes one lm_head
    projection, which costs less than the child prelude + doomed batched
    passes a low-confidence guess spawns. Tau is a natural-log threshold
    (e.g. -0.5 gates at ~61% draft-head probability).
    """
    if _DRAFT_TAU is None:
        return True
    return float(logprobs.reshape(-1)[guess].item()) >= _DRAFT_TAU


def loopspec_generate_step(
    prompt: mx.array,
    model,
    *,
    max_tokens: int = 256,
    prompt_cache: Optional[list] = None,
    prefill_step_size: Optional[int] = None,
    stats: Optional[dict] = None,
    gate_d2: bool = True,
) -> Generator[Tuple[int, Any, bool], None, None]:
    """Greedy decode with LoopSpec batching; yields (token, logprobs, hit).

    Token for token identical to ``generate_step`` on the same arguments. The
    prompt is prefilled the way ``generate_step`` prefills it and afterwards
    the cache holds the prompt and every yielded token. ``stats`` receives
    steps, exits, hits, dropped, d2_redirects and batched_steps counts.
    """
    from mlx_lm import generate

    greedy = getattr(generate, "_greedy_head", lambda model: None)(model)
    cache = prompt_cache if prompt_cache is not None else model.make_cache()
    total = prompt.size
    start = cache[0][0].offset
    UNPAD = int(getattr(model.args.text, "unpadded_vocab_size", 0) or 0)
    # Whole-prompt prefill (raw-greedy convention): the cache carries every
    # prompt token, so serial one-token steps match ``model()`` numerics
    # bit-for-bit instead of the split-prefill convention generate_step uses.
    # Chunked like generate_step's prefill so the workspace stays bounded.
    logits = None
    while prompt.size:
        n = min(2048, prompt.size)
        out = model(prompt[None, :n], cache=cache)
        if n == prompt.size:
            logits = out
        mx.eval(*(([out] if n == prompt.size else []) + [c.state for c in cache]))
        prompt = prompt[n:]
    if UNPAD:
        first = int(mx.argmax(logits[0, -1, :UNPAD]).item())
    else:
        first = int(mx.argmax(logits[0, -1]).item())
    lp0 = logits[0, -1] - mx.logsumexp(logits[0, -1], keepdims=True)

    engine = _BatchedEngine(
        model, cache, greedy, {} if stats is None else stats, gate_d2=gate_d2
    )
    seed = _Row(first, start + total, True)
    engine.advance_serial_prelude(seed)
    rows = [seed]
    emitted = 0
    yield first, lp0, False
    emitted += 1
    try:
        while max_tokens < 0 or emitted < max_tokens:
            engine.stats["steps"] += 1
            for row in list(rows):
                engine.advance_serial_prelude(row)
            in_flight = [row for row in rows if row.stage < engine.passes]
            if in_flight:
                engine.advance_batch(in_flight)
            # The verified head coda and the step's one draft coda share a
            # single layer-major pass: rows[0]'s append lands first at every
            # visit, so the draft attends over history + the fresh verified
            # KV -- identical to running head() then draft() serially, with
            # the 6-layer coda weight stream read once instead of twice.
            oldest = rows[0]
            drafted = False
            if oldest.stage >= engine.passes:
                draft_idx = _pick_draft(engine, rows)
                draft_row = rows[draft_idx] if draft_idx is not None else None
                codas = engine.coda_batched(
                    [oldest] + ([draft_row] if draft_row is not None else [])
                )
                token, logprobs = engine.head_from_coda(oldest, codas[0])
                token = int(token.item())
                rows.pop(0)
                hit = bool(rows) and rows[0].token == token
                if hit:
                    rows[0].known = True
                    engine.stats["hits"] += 1
                else:
                    engine.stats["dropped"] += len(rows)
                    engine.drop(rows)
                    fresh = _Row(token, oldest.pos + 1, True)
                    engine.advance_serial_prelude(fresh)
                    rows[:] = [fresh]
                    draft_row = None
                yield token, logprobs, hit
                emitted += 1
                if draft_row is not None:
                    engine.stats["exits"] += 1
                    guess_tok, guess_lp = engine.head_from_coda(
                        draft_row, codas[-1]
                    )
                    guess = int(guess_tok.item())
                    if _draft_confident(guess_lp, guess):
                        _apply_draft(
                            engine, rows, rows.index(draft_row), guess
                        )
                    else:
                        engine.stats["draft_skipped"] = (
                            engine.stats.get("draft_skipped", 0) + 1
                        )
                    drafted = True
            # One draft per step (LoopAhead's rule): on an emit step the
            # batched pass already consumed it, so _readouts is skipped.
            if not drafted:
                _readouts(engine, rows)
            engine.end_step()
    except GeneratorExit:
        engine.settle(rows)
        raise
    engine.settle(rows)


def _readouts(engine: _BatchedEngine, rows: list[_Row]) -> None:
    """One early-exit draft per step, from the deepest eligible row.

    The deepest exit is the best draft and each draft costs a 6-layer coda
    pass, so re-drafting every row every step (LoopAhead's rule) buys little
    and costs a second coda stream: measured on the real checkpoint
    (256 tokens, 16-inch M1 Max), one-exit is exact and ~11% faster than
    two-exit (21.3 vs 19.2 tok/s vs 25.3 plain). The replacement rule is
    LoopAhead's: when the draft disagrees with the young row below, that row
    and everything under it are rolled back and respawned from the draft.
    """
    idx = _pick_draft(engine, rows)
    if idx is None:
        return
    if _DRAFT_TAU is None:
        _apply_draft(engine, rows, idx, engine.draft(rows[idx]))
        return
    # Same body as _Engine.draft() but keeps the logprobs for the
    # confidence gate: snapshot the coda visits, run head(), gate on the
    # guess token's own probability before spawning a speculative child.
    if engine.coda_saved is None:
        visits = range(engine.coda_first, len(engine.cache))
        engine.coda_saved = {v: engine._state(v) for v in visits}
    engine.stats["exits"] += 1
    token, lp = engine.head(rows[idx])
    guess = int(token.item())
    if not _draft_confident(lp, guess):
        engine.stats["draft_skipped"] = engine.stats.get("draft_skipped", 0) + 1
        return
    _apply_draft(engine, rows, idx, guess)


def _pick_draft(engine: _BatchedEngine, rows: list[_Row]):
    """Deepest draft-eligible row index (LoopAhead's readout rule), or None."""
    for idx in range(len(rows) - 1, -1, -1):
        row = rows[idx]
        if (
            row.stage >= engine.passes
            or row.stage == 0
            or row.normed is None
            or not engine.can_draft(row)
        ):
            continue
        return idx
    return None


def _apply_draft(engine: _BatchedEngine, rows: list[_Row], idx: int, guess: int) -> None:
    """LoopAhead's replacement rule for a computed draft token."""
    row = rows[idx]
    if idx + 1 < len(rows):
        child = rows[idx + 1]
        if child.token == guess:
            return
        engine.stats["dropped"] += len(rows) - idx - 1
        if row.stage >= 2:
            engine.stats["d2_redirects"] += 1
        engine.drop(rows[idx + 1 :])
        del rows[idx + 1 :]
    else:
        if guess == row.token:
            return
    child = _Row(guess, row.pos + 1, False)
    engine.advance_serial_prelude(child)
    rows.insert(idx + 1, child)
