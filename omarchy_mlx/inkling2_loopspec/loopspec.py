# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""LoopSpec: batched pipelined self-speculative decoding for looped Inkling2.

LoopAhead (loopahead.py) already pipelines a looped decode: the oldest row in
flight finishes its last pass and yields the true token, younger rows run
earlier passes and draft the next token from early exits. This module keeps
every one of those semantics and changes only HOW a step executes: the rows'
MoE expert dispatches are deferred and served by ONE stacked SparseMoeBlock
call per core layer per step, so the 128-expert weights (the bandwidth-bound
cost LoopSpec targets) stream once per step instead of once per row.

Why that is exact: inside one core traversal the rows never interact. A row
at pass p >= 1 re-enters the core from its own prelude output with its own
message bank (``TextModel._run_loop`` resets ``hidden_states`` to ``prelude``
before every pass after the first), so stacking the rows along the batch axis
changes nothing any row computes. Routing, dispatch and combine in
``SparseMoeBlock`` are per-row independent, so a [M, 1, H] MoE call returns
exactly what M separate [1, 1, H] calls return.

Why the rows' attention stays serial: the fused single-dispatch quantized QKV
decode path in ``FullAttention``/``SlidingAttention`` guards on
``hidden_states.shape[0] == 1``; stacking rows would drop that fused path and
entangle the per-row visit caches. Attention is compute-light at decode
(single token against the cached prefix), so the batched-MoE engine runs each
row's attention per row and batches only the expert pass. That split is the
measured-bottleneck trade LoopSpec's own SGLang build makes.

Status: design + row/cascade machinery; the deferred-MoE hook into
``DecoderLayer.__call__`` is the remaining piece (a batched-mode flag that
runs the existing per-row attention/conv/norm code and defers exactly the
``self.mlp`` call into the stacked call). Nothing here has run on the GPU
yet; the ABBA script and exactness tests are staged with it.

On top of the batching this module adds LoopSpec's gated residual second
proposal: when the oldest row reaches pass 2 of ``num_passes`` (``d2 = 2``
for the 3-pass core), its early exit re-reads the draft. If the pass-2 token
disagrees with the pass-1 draft the young row is rolled back and respawned
from the pass-2 token, which costs one pass of work instead of the full
pipeline stall a final-pass miss costs. Greedy output stays token for token
identical to ``generate_step``: every yielded token comes from the oldest
row's full-depth head, never from a draft.
"""

from __future__ import annotations

from typing import Any, Generator, Optional, Tuple

import mlx.core as mx

from . import layers as _layers
from .loopahead import _Row, _Engine


class _BatchedEngine(_Engine):
    """LoopAhead's engine with a batched core traversal and a gated d2."""

    def __init__(self, model, cache, greedy, stats, *, gate_d2: bool = True):
        super().__init__(model, cache, greedy, stats)
        self.gate_d2 = gate_d2
        self.stats.setdefault("d2_redirects", 0)
        self.stats.setdefault("batched_passes", 0)

    # -- batched helpers ---------------------------------------------------

    def _join_visits(self, rows, firsts):
        """Join one row's per-visit cache entries into batched entries.

        ``rows[k]`` runs core layer ``i`` at visit ``firsts[k] + i``. The
        returned list holds, per core layer, the rows' entries stacked along
        the batch axis (left-padded where lengths differ). Rows never share a
        visit inside one traversal, so the join is a pure view build.
        """
        width = self.width
        joined = []
        for i in range(width):
            entries = []
            for k, row in enumerate(rows):
                visit = firsts[k] + i
                entries.append(self.cache[visit])
            joined.append(self._join_entries(entries))
        return joined

    def _join_entries(self, entries):
        """Stack same-shaped cache entries along the batch axis."""
        head = []
        for slot in range(len(entries[0])):
            parts = [entry[slot] for entry in entries]
            if all(p is None for p in parts):
                head.append(None)
            elif all(isinstance(p, tuple) for p in parts):
                head.append(tuple(self._join_entries(list(p)) for p in [parts])[0])
            else:
                head.append(mx.concatenate([p for p in parts if p is not None], axis=0))
        return head

    def _scatter_visits(self, rows, firsts, joined):
        """Write the batched cache state back into each row's own visits."""
        width = self.width
        for i in range(width):
            for k, row in enumerate(rows):
                visit = firsts[k] + i
                entry = self.cache[visit]
                self._scatter_entry(entry, joined[i], k)

    def _scatter_entry(self, entry, joined, k):
        for slot, value in enumerate(joined):
            if value is None:
                continue
            target = entry[slot]
            if isinstance(target, tuple):
                self._scatter_entry(target, value, k)
            elif isinstance(value, mx.array) and target is not None:
                row = value[k : k + 1]
                if target.shape == row.shape:
                    entry[slot] = row
                else:
                    entry[slot] = row

    # -- the batched step --------------------------------------------------

    def advance_batch(self, rows):
        """Run every row's next loop pass in one batched core traversal.

        Rows must be in flight order (oldest first) and past their prelude.
        A row in ``prelude_rows`` still owes its prelude; that part is serial
        because it runs different layers (0..core.start) per row. The core
        pass itself -- the part whose weights dominate -- is batched.
        """
        self.stats["batched_passes"] += 1
        core = self.core
        firsts = [core.start + row.stage * self.width for row in rows]
        for k, row in enumerate(rows):
            for visit in range(firsts[k], firsts[k] + self.width):
                if visit not in row.saved:
                    row.saved[visit] = self._state(visit)

        batch = len(rows)
        hiddens = []
        banks = []
        blocks = []
        for row in rows:
            _layers._LAST_NORMED[:] = row.normed
            hidden, block_states = row.prelude
            bank = None
            if row.stage > 0:
                prelude_blocks = block_states.shape[0]
                bank = (
                    block_states[prelude_blocks + 1 :],
                    _unweighted_rms(hidden.astype(mx.float32)),
                )
                hidden, block_states = row.prelude
            hiddens.append(hidden[:, -1:, :] if hidden.shape[1] > 1 else hidden)
            blocks.append(block_states)
            banks.append(bank)

        stacked_hidden = mx.concatenate(hiddens, axis=0)
        stacked_blocks = _concat_blocks(blocks)
        joined = self._join_visits(rows, firsts)

        conv_mask = self.cache[0][1].make_mask(stacked_hidden.shape[1])
        hidden = stacked_hidden
        block_states = stacked_blocks
        for i in range(self.width):
            layer = self.layers[core.start + i]
            bank = None
            if any(b is not None for b in banks):
                bank = _stack_banks(banks, i)
            messages = None if bank is None else self.model.message_input(bank, i)
            hidden, block_states = layer(
                hidden,
                block_states,
                cache=joined[i],
                conv_mask=conv_mask,
                messages=messages,
            )
            mx.eval(hidden)
        self._scatter_visits(rows, firsts, joined)

        for k, row in enumerate(rows):
            row.out = (
                hidden[k : k + 1],
                _slice_blocks(block_states, k, batch),
            )
            row.normed = list(_layers._LAST_NORMED)
            row.stage += 1


def _unweighted_rms(x):
    return mx.sqrt(
        (mx.mean(x * x, axis=-1, keepdims=True)) + 1e-6
    ).astype(x.dtype)


def _concat_blocks(blocks):
    """Stack rows' block-state stacks; all rows carry the same block count."""
    width = blocks[0].shape[0]
    parts = []
    for b in range(width):
        parts.append(mx.concatenate([blk[b] for blk in blocks], axis=0))
    return mx.stack(parts, axis=0)


def _slice_blocks(block_states, k, batch):
    return block_states[:, k : k + 1]


def _stack_banks(banks, i):
    """Stack per-row banks for core layer ``i``.

    A bank is ``(states, normed)``; ``states`` has one entry per block
    boundary past the prelude. Rows at pass 0 have no bank; the batched call
    only carries banks when every row is past pass 0, which the step loop
    guarantees by keeping rows staggered.
    """
    states = mx.concatenate([b[0] for b in banks], axis=1)
    normed = mx.concatenate([b[1] for b in banks], axis=0)
    return (states, normed)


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

    Token for token identical to ``generate_step`` on the same arguments:
    drafts only decide which speculative rows exist, and every yielded token
    is the oldest row's full-depth head. ``stats`` receives step, exit, hit,
    dropped, d2_redirect and batched_pass counts.
    """
    engine = _BatchedEngine(model, prompt_cache, None, {} if stats is None else stats, gate_d2=gate_d2)
    rows = []
    emitted = 0

    def spawn(parent, token):
        row = _Row(token, parent.pos + 1, False)
        engine.advance_serial_prelude(row)
        rows.append(row)
        return row

    # seed the first row from the prompt's last token
    start_token = int(prompt[0, -1].item()) if prompt.ndim > 1 else int(prompt[-1].item())
    seed = _Row(start_token, engine.cache[0][0].offset + prompt.size - 1, True)
    engine.advance_serial_prelude(seed)
    rows.append(seed)

    try:
        while max_tokens < 0 or emitted < max_tokens:
            engine.stats["steps"] += 1
            # run each row's prelude (serial, cheap) so every row is in the core
            for row in list(rows):
                if row.stage == 0:
                    engine.advance_serial_prelude(row)
            # stagger: advance every row one pass, batched
            advance_batched = [row for row in rows if row.stage < engine.passes]
            if advance_batched:
                engine.advance_batch(advance_batched)
            # readouts
            _loop_spec_readouts(engine, rows, spawn)
            # the oldest row finishes: head, yield, accept or restart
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
            engine.end_step()
    except GeneratorExit:
        engine.settle(rows)
        raise
    engine.settle(rows)


def _loop_spec_readouts(engine, rows, spawn):
    """Early-exit drafts: d1 from the youngest pass-1 row, gated d2 at pass 2.

    Rows are ordered oldest first, so the youngest row is the newest
    speculative token. The pass-2 gate only fires when it disagrees with the
    pass-1 draft that is already in flight.
    """
    if not rows:
        return
    youngest = rows[-1]
    # d1: the youngest row just finished its first pass
    if youngest.stage >= 1 and not getattr(youngest, "drafted", False) and engine.can_draft(youngest):
        guess = engine.draft(youngest)
        youngest.drafted = True
        if guess != youngest.token:
            spawn(youngest, guess)
    # gated d2: a middle row at pass 2 re-reads the draft
    if engine.gate_d2 and len(rows) >= 3:
        parent = rows[-2]
        child = rows[-1]
        if parent.stage >= 2 and getattr(child, "drafted", False):
            guess2 = engine.draft(parent)
            if guess2 != child.token and guess2 != parent.token:
                engine.stats["d2_redirects"] += 1
                engine.drop([child])
                rows.remove(child)
                spawn(parent, guess2)
