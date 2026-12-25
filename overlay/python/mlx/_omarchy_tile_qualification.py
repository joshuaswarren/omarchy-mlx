# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Startup poisoned-buffer tile qualification contract.

Ports the *contract* of Quench's 3-tier startup tile qualification
(``tile_qualification.h`` / ``tile_policy.h``, DeeStiz/quench HEAD
``99447b5`` / v0.3.5, audited in Cross-Pollination Workbook #359) to
Omarchy's dispatch stack. Quench shipped this after a community M1 Max
report hit wrong tokens and nonfinite logits from a silently degraded
per-vendor matmul path: the fix is to never trust a fast tier that has
not proven itself, at startup, with poisoned output buffers.

The contract is device-agnostic and runs model-free:

1. Pick three candidate tiers per operation group:

   - ``native`` — the fast per-vendor path (Quench: MPP ``matmul2d``;
     Omarchy: the fused Vulkan/NAX path for the group),
   - ``block-8x8`` — the direct 8x8 block tier (Quench:
     ``simdgroup_float8x8``),
   - ``portable`` — the scalar portable tier (Quench: FP32
     ``simd_shuffle``).

2. For every (group, tier) case, allocate the output buffer here and
   pre-fill it with a poison sentinel (``0xff`` at startup; tuning
   microbenches use the ``0xa5`` / bitwise-NOT pair), then hand it to
   the dispatcher to fill IN PLACE, and require the result to match a
   CPU-computed reference *byte for byte*. The module owns the
   buffer, so a dispatcher that never writes leaves sentinel bytes
   behind (a silently skipped fallback) and a dispatcher that reuses
   its own stale bytes cannot fake a pass; any other wrong byte is
   silent corruption. Both failures are verdicts — the poison makes
   "quietly wrong" impossible to ship as "fast".

3. Selection (Quench's exact rules): a passing native tier keeps
   priority. A failing native tier promotes ``block-8x8`` only when
   the block tier passes AND beats portable by more than 5% on that
   group. A shared layout decision additionally requires the block
   tier to pass ALL groups and beat portable by more than 10%
   everywhere; otherwise groups decide individually.

4. Cache the decision per (contract version, GPU, OS build, and the
   content digests of every candidate shader library), the same key
   shape Quench uses (version, GPU, OS build, 3 metallib SHA-256s).

This module owns only the contract: payloads, poison sentinels,
verdict classification, tier selection, cache keys, and a shareable
report shape (paths, usernames, and hosts stripped — mirrors
``quench qualify --report``). Dispatch itself is injected as a
callable, so the whole contract is verifiable offline against a CPU
emulator; no GPU run is required or claimed here.

Measured receipts that motivated the thresholds are Quench's, on
hardware this repository does not operate (M5 Max 48 GiB and
community M1 Max 64 GiB; WB #359): the emulated 16x32 MPP tile ran
2,928 B/thread of spill at 217,636 B of code, while the direct 8x8
blocks run 0 spill at 6,638 B on M1-M5, with 128/128 exact-match
cases after the switch. None of those numbers were reproduced on
Omarchy hardware; see ``docs/quench-wb359-dead-ends.md``.

Kill switch: ``MLX_OMARCHY_NO_TILE_QUALIFICATION=1`` reports the
startup gate as disabled so callers keep their current dispatch
while debugging.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass

__all__ = [
    "TIER_NATIVE",
    "TIER_BLOCK_8X8",
    "TIER_PORTABLE",
    "TIERS",
    "GROUP_COUNT",
    "POISON_STARTUP",
    "POISON_TUNING",
    "POISON_TUNING_NOT",
    "BLOCK_8X8_ADVANTAGE_FRAC",
    "SHARED_LAYOUT_ADVANTAGE_FRAC",
    "CONTRACT_VERSION",
    "VERDICT_PASS",
    "VERDICT_POISON_LEFT",
    "VERDICT_MISMATCH",
    "Decision",
    "CaseReport",
    "qualification_kill_switch",
    "poison_sentinel",
    "poison_sentinel_pair",
    "bf16_bits",
    "bf16_from_bits",
    "integer_payload",
    "half_payload",
    "classify_case",
    "run_case",
    "run_qualification",
    "beats_by",
    "select_backend",
    "select_shared_layout",
    "cache_key",
    "decisions_stable_under_alternation",
    "startup_decision",
    "report",
]

TIER_NATIVE = "native"
TIER_BLOCK_8X8 = "block-8x8"
TIER_PORTABLE = "portable"
TIERS = (TIER_NATIVE, TIER_BLOCK_8X8, TIER_PORTABLE)

# Quench qualifies 14 model-free operation groups at startup.
GROUP_COUNT = 14

# Startup qualification poisons with 0xff; the tuning microbench path
# alternates 0xa5 with its bitwise NOT (0x5a) so a kernel that writes
# one constant byte cannot half-match the sentinel.
POISON_STARTUP = 0xFF
POISON_TUNING = 0xA5
POISON_TUNING_NOT = 0x5A

# A failed native tier promotes block-8x8 only when it beats portable
# by MORE than 5% per group; a shared layout needs MORE than 10% plus
# all groups passing (WB #359, quench tile_policy.h rules).
BLOCK_8X8_ADVANTAGE_FRAC = 0.05
SHARED_LAYOUT_ADVANTAGE_FRAC = 0.10

CONTRACT_VERSION = "wb359-omarchy-1"

VERDICT_PASS = "pass"
VERDICT_POISON_LEFT = "poison-left"
VERDICT_MISMATCH = "mismatch"


def qualification_kill_switch(environ: dict[str, str] | None = None) -> bool:
    """True when callers should skip startup qualification entirely."""
    env = os.environ if environ is None else environ
    return env.get("MLX_OMARCHY_NO_TILE_QUALIFICATION", "") == "1"


@dataclass(frozen=True)
class Decision:
    """One (group, tier) qualification case."""

    group_id: int
    tier: str
    dtype_kind: str  # "integer" or "half"
    payload_bytes: int
    expected: bytes


@dataclass(frozen=True)
class CaseReport:
    """Outcome of one dispatched qualification case."""

    group_id: int
    tier: str
    verdict: str
    elapsed_us: float = 0.0
    first_bad_offset: int | None = None

    @property
    def passed(self) -> bool:
        return self.verdict == VERDICT_PASS


def poison_sentinel(nbytes: int, byte: int = POISON_STARTUP) -> bytes:
    """Startup sentinel: the whole output buffer filled with one byte."""
    if nbytes < 0:
        raise ValueError("nbytes must be non-negative")
    if not 0x00 <= byte <= 0xFF:
        raise ValueError("poison byte must fit in one byte")
    return bytes([byte]) * nbytes


def poison_sentinel_pair(nbytes: int) -> bytes:
    """Tuning sentinel: 0xa5 and its bitwise NOT alternating per byte."""
    if nbytes < 0:
        raise ValueError("nbytes must be non-negative")
    return bytes(
        POISON_TUNING if i % 2 == 0 else POISON_TUNING_NOT
        for i in range(nbytes)
    )


def bf16_bits(value: float) -> int:
    """One BF16 value as its exact 16-bit pattern (round-half-even)."""
    word = struct.unpack(">I", struct.pack(">f", value))[0]
    hi = word >> 16
    # Round to nearest even from the truncated 16 low bits.
    low = word & 0xFFFF
    if low > 0x8000 or (low == 0x8000 and (hi & 1) == 1):
        hi += 1
    return hi & 0xFFFF


def bf16_from_bits(bits: int) -> float:
    """Exact float value of one BF16 bit pattern."""
    return struct.unpack(">f", struct.pack(">I", bits << 16))[0]


def integer_payload(values: list[int]) -> bytes:
    """Canonical CPU reference for an integer group: big-endian u32s."""
    for v in values:
        if not 0 <= v <= 0xFFFFFFFF:
            raise ValueError("integer payloads carry unsigned 32-bit values")
    out = bytearray()
    for v in values:
        out += struct.pack(">I", v)
    return bytes(out)


def half_payload(values: list[float]) -> bytes:
    """Canonical CPU reference for a half group: big-endian BF16 bits.

    Half comparisons are exact bit compares, never tolerance compares:
    a tier that loses one ULP fails the group, which is the whole
    point of qualifying tiers against silent degradation.
    """
    out = bytearray()
    for v in values:
        out += struct.pack(">H", bf16_bits(v))
    return bytes(out)


def classify_case(expected: bytes, produced: bytes,
                  sentinel: bytes) -> tuple[str, int | None]:
    """Classify one dispatched buffer against reference and sentinel.

    Returns ``(verdict, first_bad_offset)``. ``poison-left`` means the
    dispatch never wrote that region (the silently-skipped-fallback
    signature this contract exists to catch); ``mismatch`` means
    something wrote wrong bytes (silent corruption).

    Caveat inherited from the sentinel design: a position whose
    expected byte equals the sentinel byte (e.g. a 0xff payload byte
    under the startup sentinel) cannot distinguish "written" from
    "unwritten". Reference payloads for qualification plans should
    avoid sentinel-valued bytes at positions that matter; the exact
    byte-for-byte compare still catches wrong values either way.
    """
    if len(produced) != len(expected):
        raise ValueError("produced buffer must match the expected size")
    if produced == expected:
        return VERDICT_PASS, None
    for offset, (got, want, sent) in enumerate(
            zip(produced, expected, sentinel)):
        if got != want:
            if got == sent:
                continue
            return VERDICT_MISMATCH, offset
    return VERDICT_POISON_LEFT, _first_poison_offset(produced, sentinel)


def _first_poison_offset(produced: bytes, sentinel: bytes) -> int:
    for offset, (got, sent) in enumerate(zip(produced, sentinel)):
        if got == sent:
            return offset
    return 0  # pragma: no cover - produced != expected guarantees one


def run_case(decision: Decision, dispatch, sentinel_byte: int = POISON_STARTUP,
             elapsed_us: float = 0.0) -> CaseReport:
    """Poison, dispatch one case, and classify the produced bytes.

    The contract OWNS the output buffer: it is allocated here,
    pre-filled with the sentinel, and handed to ``dispatch`` as
    ``(group_id, tier, payload_bytes, buffer)`` for the dispatcher to
    fill in place. A dispatcher that never writes leaves the sentinel
    intact and fails as ``poison-left`` — a dispatcher that returns or
    reuses its own bytes cannot sneak a stale pass past the poison.
    The injected callable owns all device work; offline tests inject a
    CPU emulator that writes the reference payload into the buffer.
    """
    sentinel = poison_sentinel(decision.payload_bytes, sentinel_byte)
    buffer = bytearray(sentinel)
    dispatch(decision.group_id, decision.tier, decision.payload_bytes,
             buffer)
    verdict, first_bad = classify_case(decision.expected, bytes(buffer),
                                       sentinel)
    return CaseReport(decision.group_id, decision.tier, verdict,
                      elapsed_us, first_bad)


def run_qualification(decisions: list[Decision], dispatch,
                      sentinel_byte: int = POISON_STARTUP,
                      timings: dict[tuple[int, str], float] | None = None,
                      alternate: bool = True) -> list[CaseReport]:
    """Run every case, dispatching tiers in alternated order.

    Quench alternates the dispatch order across paired runs so a tier
    can never win by always running second (cache-warm). Exact-match
    verdicts must not depend on dispatch order; the caller proves that
    by running the whole plan twice with opposite orders and requiring
    identical decisions (see ``startup_decision``).

    ``decisions`` may list cases in any order; within each group the
    tier dispatch order is ``TIERS`` on even groups and
    ``reversed(TIERS)`` on odd groups when ``alternate`` is set.
    Reports come back grouped by ``group_id`` then ``TIERS`` order.

    To prove order-independence, run the whole plan twice with
    opposite ``alternate`` values and require
    ``decisions_stable_under_alternation(startup_decision(a),
    startup_decision(b))`` — this module never assumes it on the
    caller's behalf.
    """
    timings = timings or {}
    grouped: dict[int, dict[str, Decision]] = {}
    for decision in decisions:
        grouped.setdefault(decision.group_id, {})[decision.tier] = decision

    reports: list[CaseReport] = []
    for group_id in sorted(grouped):
        tiers = grouped[group_id]
        order = TIERS
        if alternate and group_id % 2 == 1:
            order = tuple(reversed(TIERS))
        for tier in order:
            decision = tiers.get(tier)
            if decision is None:
                continue
            elapsed = timings.get((group_id, tier), 0.0)
            reports.append(
                run_case(decision, dispatch, sentinel_byte, elapsed))
    return reports


def beats_by(candidate_us: float, baseline_us: float,
             frac: float) -> bool:
    """True when ``candidate`` is strictly more than ``frac`` faster."""
    if candidate_us <= 0 or baseline_us <= 0:
        return False
    return candidate_us < baseline_us * (1.0 - frac)


def _timings_for(timings: dict[tuple[int, str], float], group_id: int,
                 tier: str, reports: list[CaseReport]) -> float:
    key = (group_id, tier)
    if key in timings:
        return timings[key]
    for r in reports:
        if r.group_id == group_id and r.tier == tier:
            return r.elapsed_us
    return 0.0


def select_backend(reports: list[CaseReport],
                   timings: dict[tuple[int, str], float] | None = None,
                   ) -> dict[int, str]:
    """Per-group backend selection under Quench's rules.

    Passing native keeps priority. A failing native tier promotes
    block-8x8 only when that tier passed AND beats portable by more
    than 5%. Otherwise a passing portable tier carries the group. A
    group where nothing passed resolves to ``"unqualified"`` and the
    caller must refuse the fast path for it (exact compatibility
    error upstream).
    """
    timings = timings or {}
    by_group: dict[int, dict[str, CaseReport]] = {}
    for r in reports:
        by_group.setdefault(r.group_id, {})[r.tier] = r

    chosen: dict[int, str] = {}
    for group_id in sorted(by_group):
        tier_reports = by_group[group_id]
        native = tier_reports.get(TIER_NATIVE)
        block = tier_reports.get(TIER_BLOCK_8X8)
        portable = tier_reports.get(TIER_PORTABLE)
        if native is not None and native.passed:
            chosen[group_id] = TIER_NATIVE
            continue
        block_us = _timings_for(timings, group_id, TIER_BLOCK_8X8, reports)
        portable_us = _timings_for(timings, group_id, TIER_PORTABLE, reports)
        block_passes = block is not None and block.passed
        portable_passes = portable is not None and portable.passed
        if (block_passes and portable_passes
                and beats_by(block_us, portable_us,
                             BLOCK_8X8_ADVANTAGE_FRAC)):
            chosen[group_id] = TIER_BLOCK_8X8
        elif portable_passes:
            chosen[group_id] = TIER_PORTABLE
        else:
            chosen[group_id] = "unqualified"
    return chosen


def select_shared_layout(reports: list[CaseReport],
                         timings: dict[tuple[int, str], float] | None = None,
                         ) -> str | None:
    """Shared-layout decision: block-8x8 everywhere or nothing.

    Quench allows one layout for every group only when the block tier
    passed ALL groups and beat portable by more than 10% everywhere.
    Returns ``TIER_BLOCK_8X8`` for a shared block layout, or ``None``
    to tell the caller to use the per-group decision instead.

    A shared decision may only OVERRIDE groups whose native tier
    failed: if any group's native tier passed, the answer is ``None``
    so ``select_backend``'s per-group decision keeps native there.
    In particular a healthy machine where every tier passes never
    gets demoted to the portable tier by this shortcut.
    """
    timings = timings or {}
    by_group: dict[int, dict[str, CaseReport]] = {}
    for r in reports:
        by_group.setdefault(r.group_id, {})[r.tier] = r
    if not by_group:
        return None
    if any(tiers.get(TIER_NATIVE) is not None and tiers[TIER_NATIVE].passed
           for tiers in by_group.values()):
        return None

    def _all_pass(tier: str) -> bool:
        return all(
            reports_tier is not None and reports_tier.passed
            for reports_tier in
            (tiers.get(tier) for tiers in by_group.values()))

    if not _all_pass(TIER_PORTABLE):
        return None
    if _all_pass(TIER_BLOCK_8X8):
        margins_ok = True
        for group_id, tiers in by_group.items():
            portable = tiers.get(TIER_PORTABLE)
            if portable is None:
                margins_ok = False
                break
            portable_us = _timings_for(timings, group_id, TIER_PORTABLE,
                                       reports)
            block_us = _timings_for(timings, group_id, TIER_BLOCK_8X8,
                                    reports)
            if not beats_by(block_us, portable_us,
                            SHARED_LAYOUT_ADVANTAGE_FRAC):
                margins_ok = False
                break
        if margins_ok:
            return TIER_BLOCK_8X8
    # Native failed everywhere but block-8x8 did not win shared: the
    # per-group decision (block where it won, portable elsewhere) is
    # strictly better than forcing portable everywhere.
    return None


def cache_key(version: str, gpu: str, os_build: str,
              library_digests: dict[str, str]) -> str:
    """Stable qualification cache key.

    Mirrors Quench's key shape: contract version, GPU, OS build, and
    one content digest per candidate shader library, so any library
    rebuild re-qualifies. Library entries are length-prefixed
    (``len(name):name=digest``) so names containing ``=`` cannot
    collide with values that do; fields are joined with ``\\x1f`` and
    reject control characters so keys cannot collide by concatenation.
    """
    if not library_digests:
        raise ValueError("library digests must be non-empty (a key "
                         "without digests would not re-qualify on a "
                         "library rebuild)")
    fields = [version, gpu, os_build]
    fields.extend(
        f"{len(name)}:{name}={library_digests[name]}"
        for name in sorted(library_digests))
    for f in fields:
        if not f or "\x1f" in f or any(ord(ch) < 0x20 for ch in f):
            raise ValueError("cache key fields must be non-empty and "
                             "free of control characters")
    for name, digest in library_digests.items():
        if not name or not digest:
            raise ValueError("library names and digests must be "
                             "non-empty (a missing digest would break "
                             "re-qualification on rebuild)")
    return "\x1f".join(fields)


def decisions_stable_under_alternation(
        first: dict[int | str, str],
        second: dict[int | str, str]) -> bool:
    """Paired A/B check: two opposite-order runs must decide alike.

    ``run_qualification(alternate=...)`` permutes the dispatch order;
    exact-match verdicts must not depend on it. Run the whole plan
    twice (``alternate=False`` then ``alternate=True``), build a
    ``startup_decision`` mapping from each, and require this to hold —
    mirroring Quench's reversed-round qualification runs.
    """
    return first == second


def startup_decision(reports: list[CaseReport],
                     timings: dict[tuple[int, str], float] | None = None,
                     prefer_shared: bool = True,
                     ) -> dict[int | str, str]:
    """Full startup contract: shared layout when it holds, else mixed.

    The returned mapping maps ``"layout"`` to the shared decision
    (or ``"mixed"``) and every group id to its selected tier.
    """
    per_group = select_backend(reports, timings)
    out: dict[int | str, str] = {}
    layout: str | None = None
    if prefer_shared:
        layout = select_shared_layout(reports, timings)
    if layout is not None:
        out["layout"] = layout
        for group_id in per_group:
            out[group_id] = layout
    else:
        out["layout"] = "mixed"
        for group_id, tier in per_group.items():
            out[group_id] = tier
    return out


def report(group_reports: dict[int, str],
           case_reports: list[CaseReport] | None = None,
           gpu: str = "", os_build: str = "",
           extra: dict[str, object] | None = None) -> dict[str, object]:
    """Shareable qualification report with private fields stripped.

    Mirrors ``quench qualify --report``: per-group pass/selected
    backend plus case detail, with the host always redacted — this
    repository is public and never carries host names in receipts.
    """
    cases = [
        {
            "group": r.group_id,
            "tier": r.tier,
            "verdict": r.verdict,
            "us": r.elapsed_us,
        }
        for r in (case_reports or [])
    ]
    payload: dict[str, object] = {
        "contract": CONTRACT_VERSION,
        "gpu": gpu,
        "os_build": os_build,
        "groups": {str(g): t for g, t in sorted(group_reports.items())},
        "cases": cases,
    }
    if extra:
        payload.update(extra)
    # The host is redacted LAST, unconditionally: this repository is
    # public and `extra` never gets to name a host.
    payload["host"] = "<redacted>"
    return payload
