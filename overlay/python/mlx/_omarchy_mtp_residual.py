# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Depth-2 MTP residual correction helper (offline reference).

Ports the *shape* of the depth-2 multi-token-prediction (MTP)
residual correction that Quench verified as a win (DeeStiz/quench
HEAD ``99447b5`` / v0.3.5, WB #359 receipts on an M5 Max 48 GiB —
NOT reproduced on Omarchy hardware): a second-depth predictor adds a
correction residual to the depth-1 draft scores before greedy
selection, and the win is throughput-side, not accuracy-side.

WB #359 receipts for that win (external):

- +3.6% to +7.4% decode on 256-ID code/reasoning workloads;
- +4.5% on identical-output pairs across 32 wider workloads — the
  correction kept greedy outputs identical while the parallel-down
  path got faster;
- shipped automatic as ``rows-mtp``.

The parity contract this module enforces offline:

1. With the residual gate off (or a zero residual), corrected scores
   are bit-identical to the base scores and greedy outputs match the
   baseline exactly. Identical-output parity is a hard property, not
   a tolerance.
2. With the gate on, a flip is accepted only when the corrected
   argmax's margin over the base argmax exceeds the configured
   margin. Every accepted flip is recorded so callers can audit what
   the correction changed.
3. Decisions are deterministic under paired A/B alternation: running
   the batch with reversed round order must produce identical
   outputs, mirroring Quench's reversed-round qualification runs.

This module owns only the score-space contract (residual add, margin
gate, greedy selection, parity check, alternation harness). It is
pure Python with no device dependency; the serving-side rows-mtp
integration is future work and nothing here has run on a GPU.

Kill switch: ``MLX_OMARCHY_NO_MTP_RESIDUAL=1`` forces the gate off
so callers keep depth-1-only drafts while debugging.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

__all__ = [
    "DEPTH_BASE",
    "DEPTH_CORRECTION",
    "DECODE_WIN_FRAC_MIN",
    "DECODE_WIN_FRAC_MAX",
    "PARITY_WIN_FRAC",
    "DraftProposal",
    "CorrectionFlip",
    "mtp_residual_kill_switch",
    "add_residual",
    "greedy_id",
    "apply_correction",
    "outputs_identical",
    "rows_mtp_gate",
    "alternating_rounds",
    "deterministic_under_alternation",
]

DEPTH_BASE = 1
DEPTH_CORRECTION = 2

# WB #359 receipt anchors for the decode win and identical-output
# parity win (documented, not re-measured here).
DECODE_WIN_FRAC_MIN = 0.036
DECODE_WIN_FRAC_MAX = 0.074
PARITY_WIN_FRAC = 0.045


@dataclass(frozen=True)
class DraftProposal:
    """One draft row: token ids plus the scores they were picked from."""

    depth: int
    token_ids: list[int]
    scores: list[float]

    def __post_init__(self) -> None:
        if self.depth not in (DEPTH_BASE, DEPTH_CORRECTION):
            raise ValueError("depth must be 1 (base) or 2 (correction)")
        if len(self.token_ids) != len(self.scores):
            raise ValueError("token_ids and scores must align")


@dataclass(frozen=True)
class CorrectionFlip:
    """Audit record for one accepted residual flip."""

    position: int
    base_id: int
    corrected_id: int
    margin: float


@dataclass
class CorrectionResult:
    """Corrected ids plus the audit trail of accepted flips."""

    token_ids: list[int]
    flips: list[CorrectionFlip] = field(default_factory=list)


def mtp_residual_kill_switch(environ: dict[str, str] | None = None) -> bool:
    """True when callers must keep depth-1-only drafts."""
    env = os.environ if environ is None else environ
    return env.get("MLX_OMARCHY_NO_MTP_RESIDUAL", "") == "1"


def add_residual(base_scores: list[float],
                 residual: list[float]) -> list[float]:
    """Score-space correction: exact elementwise add of the residual."""
    if len(base_scores) != len(residual):
        raise ValueError("residual must align with the base scores")
    return [b + r for b, r in zip(base_scores, residual)]


def greedy_id(scores: list[float]) -> int:
    """Greedy argmax with deterministic lowest-index tie-breaking."""
    if not scores:
        raise ValueError("greedy_id needs at least one score")
    best = 0
    for i in range(1, len(scores)):
        if scores[i] > scores[best]:
            best = i
    return best


def apply_correction(base: DraftProposal, residual: list[float],
                     margin: float = 0.0,
                     gate_enabled: bool = True) -> CorrectionResult:
    """Depth-2 correction over the base row with a margin gate.

    With the gate off, or an all-zero residual, the base ids come
    back unchanged (identical-output parity). With the gate on, a
    position flips only when the corrected argmax differs from the
    base argmax AND its corrected margin over the base pick exceeds
    ``margin``; ties resolve to the lowest index on both sides so the
    decision is stable under reordering.
    """
    if base.depth != DEPTH_BASE:
        raise ValueError("correction applies to the depth-1 base row")
    if not gate_enabled:
        return CorrectionResult(list(base.token_ids))

    corrected_scores = add_residual(base.scores, residual)
    base_ids = base.token_ids
    out_ids = list(base_ids)
    flips: list[CorrectionFlip] = []

    corrected_best = greedy_id(corrected_scores)
    base_best = greedy_id(base.scores)
    if corrected_best != base_best:
        win = (corrected_scores[corrected_best]
               - corrected_scores[base_best])
        if win > margin:
            # The correction moves the pick to candidate
            # ``corrected_best``; the token that lands in the output is
            # that candidate's OWN token id, never the candidate index
            # (``DraftProposal`` keeps ids and scores aligned, so the
            # index is valid for ``token_ids`` too).
            position = base_best
            out_ids[position] = base_ids[corrected_best]
            flips.append(CorrectionFlip(position, base_ids[position],
                                        base_ids[corrected_best], win))
    return CorrectionResult(out_ids, flips)


def outputs_identical(baseline_ids: list[int],
                      corrected_ids: list[int]) -> bool:
    """Identical-output parity: greedy token streams must match exactly."""
    return list(baseline_ids) == list(corrected_ids)


def rows_mtp_gate(vocab_rows: int, verified_rows: int = 256,
                  environ: dict[str, str] | None = None) -> bool:
    """Automatic ``rows-mtp`` participation gate.

    WB #359 verified the decode win on 256-ID code/reasoning rows and
    identical-output parity on 32 wider workloads; the gate enables
    the correction for rows at or below the verified width unless the
    kill switch forces it off. Wider-than-verified rows stay off
    until they are measured — the honest default.
    """
    if mtp_residual_kill_switch(environ):
        return False
    return 0 < vocab_rows <= verified_rows


def alternating_rounds(n: int = 2) -> list[bool]:
    """Round orders for paired A/B alternation (False then True)."""
    if n < 2:
        raise ValueError("paired alternation needs at least two rounds")
    return [i % 2 == 1 for i in range(n)]


def deterministic_under_alternation(run) -> bool:
    """Run ``run(round_flipped)`` across paired rounds; all must agree.

    Mirrors Quench's reversed-round qualification: a correction whose
    decision depends on dispatch order is a bug, so any disagreement
    fails the contract.
    """
    results = [run(flipped) for flipped in alternating_rounds()]
    return all(r == results[0] for r in results[1:])
