"""Hardware-aware auto-sizing: the model tier a host can hold with a
zero-OOM KV budget (G27, 16 GB machines).

On a unified-memory host (the 16 GB Macs this was built for) the KV cache,
the weights and the workspace all draw from one RAM heap. An entry is
servable on a host only when all three fit together at the context being
served. That is exactly what budget.estimate_required answers, so this
module adds no budgeting math of its own. It adds one decision on top:

    tier = the largest model tier with a candidate whose estimate at the
           minimum context fits in the host's budgetable memory

A tier is a memory class of the CHECKPOINT (its weights bytes), not a
parameter count: the weights are the one part a shorter context cannot
shrink, so they decide what the host can hold. The power-of-two rungs sit
where the bundled catalog's classes are: 2B-4B at 4-bit (1.06-2.83 GiB)
are compact, the 9B at 4-bit (5.54 GiB) is standard, the 27B class is
large whether at 2-bit (8.01 GiB) or 4-bit (14.17-14.95 GiB), and the 27B
at 8-bit (27.48 GiB) and everything above it are extended. Quantization
moves a model between tiers.

On a 16 GiB profile (14 GiB budgetable) that selects large: the 2-bit 27B
holds 4096 tokens in about 10.3 GiB, while a 15 GiB checkpoint plus the
workspace floor exceeds the budget at every context, so no smaller context
rescues it. The 16 GB M1's measured 11.46 GiB MemAvailable baseline
(receipts/2026-11-26-qwen35-4b-8192-16gb) is 9.46 GiB budgetable, which
drops the same rule to standard on the 9B (about 7.7 GiB). That agrees
with the Tier fit row in docs/serve.md: the 9B class fits 16 GB, the 4-bit
27B does not.

"Zero-OOM" is a claim about the budget model and only about it:
- a selected candidate has a KNOWN kv_bytes_per_token. An unknown rate is
  budgeted as a flat guess (budget.UNKNOWN_KV_MARGIN), and a guess is never
  reported as a zero-OOM budget;
- the fit is budget.entry_estimate: the workspace floor, the prefill
  scratch of the chunk the backend really launches, and any measured
  worker peak the catalog carries for the entry;
- the safety reserve is subtracted here, so no caller can forget it;
- live admission (budget.admit) still runs at serve time against
  MemAvailable: a profile that fits is not a reservation.

What it does not do: pick a model to serve. Qualification, the
`recommended` quarantine, SoC compatibility and curation stay with the
caller. Candidates arrive in the caller's preference order; the first
fitting candidate of the winning tier is the one reported.
"""

from __future__ import annotations

import dataclasses

from . import budget, catalog

GiB = 1024 ** 3

# (name, ceiling weights bytes), small to large; the last tier is open.
TIERS = (
    ("compact", 4 * GiB),
    ("standard", 8 * GiB),
    ("large", 16 * GiB),
    ("extended", None),
)


def tier_name(weights_bytes: int) -> str:
    """The tier of a checkpoint by its weights bytes."""
    for name, ceiling in TIERS[:-1]:
        if weights_bytes <= ceiling:
            return name
    return TIERS[-1][0]


def budgetable_bytes(memory_bytes: int) -> int:
    """What a host with memory_bytes can give to models: the safety reserve
    stays with the OS/desktop. Floored at 0, never negative."""
    return max(0, int(memory_bytes) - budget.SAFETY_RESERVE_BYTES)


def floor_context(entry: dict) -> int:
    """The least context an entry must hold to count as servable: the
    shared minimum usable context, or the entry's own limit if smaller."""
    limit = entry["context"]["max_tokens"]
    if limit is None:
        return budget.DEFAULT_CONTEXT_TOKENS
    return min(budget.DEFAULT_CONTEXT_TOKENS, int(limit))


def context_limit(entry: dict) -> int:
    """The entry's declared context limit; without one, the catalog schema
    ceiling. An open-ended entry then reports the cap the budget really
    allows, not the 4096-token default admission falls back to."""
    limit = entry["context"]["max_tokens"]
    return limit if limit is not None else catalog.MAX_CONTEXT_TOKENS


def ineligible_reason(entry: dict) -> str | None:
    """Why an entry cannot be part of a zero-OOM claim, or None."""
    memory = entry["memory"]
    if not memory.get("weights_bytes"):
        return "weights unknown"
    if memory.get("kv_bytes_per_token") is None:
        return "kv_bytes_per_token unknown"
    return None


@dataclasses.dataclass(frozen=True)
class Sizing:
    memory_bytes: int            # the input: profile RAM, or live MemAvailable
    budgetable_bytes: int        # input minus the safety reserve
    tier: str | None             # largest tier with a zero-OOM candidate; None when none fits
    entry: dict | None           # first fitting candidate of that tier, caller's order
    floor_context: int           # the context floor_bytes was measured at
    floor_bytes: int             # entry_estimate total at that context (0 when nothing fits)
    context_cap: int             # largest context whose estimate fits (0 when nothing fits)
    smallest_bytes: int | None   # cheapest floor requirement seen, any tier
    ineligible: dict             # entry id -> why it is outside the zero-OOM claim


def select_tier(entries, memory_bytes: int) -> Sizing:
    """The largest model tier this host can hold with a zero-OOM KV budget.

    entries: catalog entries in the caller's preference order (kind,
    qualification and curation already applied by the caller). Every
    candidate must clear the floor context (floor_context) inside
    budgetable_bytes; among the tiers that do, the largest wins and its
    first fitting candidate is reported together with the context cap the
    budget allows for it (budget.max_fitting_context).

    memory_bytes answers both questions asked here, the budget and the
    catalog floor (min_mem_gib), and is the same figure pick_recommended
    holds that floor against: live MemAvailable on a host, installed RAM
    for a hardware profile.
    """
    budgetable = budgetable_bytes(memory_bytes)
    fitting = []                 # (tier, entry, floor, floor_bytes) in caller order
    ineligible = {}
    smallest = None
    for entry in entries:
        reason = ineligible_reason(entry)
        floor_gib = entry["capability"]["min_mem_gib"]
        if reason is None and floor_gib is not None and memory_bytes < floor_gib * GiB:
            reason = f"catalog min_mem_gib {floor_gib}"
        if reason is not None:
            ineligible[entry["id"]] = reason
            continue
        floor = floor_context(entry)
        need = budget.entry_estimate(entry, floor).total
        smallest = need if smallest is None else min(smallest, need)
        if need > budgetable:
            continue
        fitting.append((tier_name(entry["memory"]["weights_bytes"]), entry, floor, need))
    for name, _ceiling in reversed(TIERS):
        for tier, entry, floor, need in fitting:
            if tier != name:
                continue
            cap = budget.max_fitting_context(entry, context_limit(entry), budgetable)
            return Sizing(memory_bytes, budgetable, tier, entry, floor, need, cap,
                          smallest, ineligible)
    return Sizing(memory_bytes, budgetable, None, None, 0, 0, 0, smallest, ineligible)


def _gib(n: int) -> str:
    return f"{n / GiB:.2f} GiB"


def describe(sizing: Sizing, reason: str | None = None) -> str:
    """One line for `recommend`. `reason` is the caller's gate on the
    reported entry (auto_serve_reason), shown in brackets: a tier that fits
    is a memory statement, never a promotion."""
    head = (f"auto-size: {_gib(sizing.memory_bytes)} memory, "
            f"{_gib(sizing.budgetable_bytes)} budgetable -> ")
    if sizing.tier is None:
        if sizing.smallest_bytes is None:
            # Unknown KV rate, unknown weights, or under the catalog floor:
            # sizing.ineligible holds each reason; none of them is a fit verdict.
            return head + "no tier: no eligible candidate"
        return head + (f"no tier fits; the smallest candidate needs "
                       f"{_gib(sizing.smallest_bytes)} at its minimum context")
    ceiling = dict(TIERS)[sizing.tier]
    bound = f"weights <= {ceiling // GiB} GiB" if ceiling else "any weights"
    line = (f"{head}tier {sizing.tier} ({bound}): {sizing.entry['id']} fits from "
            f"{sizing.floor_context} tokens ({_gib(sizing.floor_bytes)}); "
            f"zero-OOM context cap {sizing.context_cap} tokens")
    return f"{line} [{reason}]" if reason else line
