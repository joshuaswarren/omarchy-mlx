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
            mlp_ins = []
            meta = []
            for row in rows:
                first = core.start + row.stage * width
                visit = self.cache[first + i]
                messages = (
                    None
                    if row.bank is None
                    else self.lm.message_input(row.bank, i)
                )
                gen = layer._iter_call(
                    row.cur[0],
                    row.cur[1],
                    cache=visit,
                    conv_mask=row.conv_mask,
                    messages=messages,
                )
                mlp_ins.append(next(gen))
                meta.append((gen, row))
            stacked = mx.concatenate(mlp_ins, axis=0) if batch > 1 else mlp_ins[0]
            mlp_out = layer.mlp(stacked)
            for k, (gen, row) in enumerate(meta):
                out_k = mlp_out[k : k + 1] if batch > 1 else mlp_out
                try:
                    row.cur = gen.send(out_k)
                except StopIteration as stop:
                    row.cur = stop.value
                row.normed = list(_layers._LAST_NORMED)
        for row in rows:
            row.out = row.cur
            row.stage += 1

    # LoopAhead's advance() stays available for the settle path.


def _unweighted_rms(x):
    return _layers.unweighted_rms_norm(x)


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

    Token for token identical to whole-prompt plain greedy decode (one
    ``model()`` call over the full prompt, then one call per token) on the
    same arguments. Afterwards the cache holds the prompt and every yielded
    token. ``stats`` receives steps, exits, hits, dropped, d2_redirects and
    batched_steps counts.
    """
    from mlx_lm import generate

    greedy = getattr(generate, "_greedy_head", lambda model: None)(model)
    cache = prompt_cache if prompt_cache is not None else model.make_cache()
    total = prompt.size
    start = cache[0][0].offset
    UNPAD = int(getattr(model.args.text, "unpadded_vocab_size", 0) or 0)
    # Whole-prompt prefill: the cache carries every prompt token before the
    # first step, so one-token steps match ``model()`` numerics bit-for-bit.
    # Splitting the last prompt token out as a separate step (generate_step's
    # convention) shifts the seq-dim tiling and flips near-tie argmaxes vs
    # whole-prompt greedy. Chunked so the prefill workspace stays bounded.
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
    emitted = 1
    yield first, lp0, False
    try:
        while max_tokens < 0 or emitted < max_tokens:
            engine.stats["steps"] += 1
            for row in list(rows):
                engine.advance_serial_prelude(row)
            in_flight = [row for row in rows if row.stage < engine.passes]
            if in_flight:
                engine.advance_batch(in_flight)
            # Yield the oldest row's verified token BEFORE any draft runs:
            # the draft readouts append speculative KV to the coda visits, and
            # a head that ran after them would attend over that pollution
            # (LoopAhead yields first for the same reason).
            oldest = rows[0]
            if oldest.stage >= engine.passes:
                token, logprobs = engine.head(oldest)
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
                yield token, logprobs, hit
                emitted += 1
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
    for idx in range(len(rows) - 1, -1, -1):
        row = rows[idx]
        if (
            row.stage >= engine.passes
            or row.stage == 0
            or row.normed is None
            or not engine.can_draft(row)
        ):
            continue
        guess = engine.draft(row)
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
        return
