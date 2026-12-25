# SPDX-License-Identifier: Apache-2.0
"""ASD (Aggressive Speculative Decoding) benchmark/policy guard (Workbook #374).

Baidu OmegaLoop (arXiv:2612.35519, sec. 3) pairs a single-loop MTP drafter
with a two-stage verify on the looped backbone:

* the drafter proposes a block of M tokens against the backbone's
  first-pass KV,
* a shallow check at loop depth ``d`` (the paper's greedy run uses
  ``d=1``) decides only whether to *keep drafting* — when at least
  ``eta`` of the block's tokens match the shallow readout and fewer than
  ``n_max`` blocks are drafted, another block follows (paper: eta=4,
  n_max=4),
* when drafting stops, the backbone resumes from the saved shallow states
  and runs the remaining loops once, verifying every drafted block
  together — acceptance lives at depth ``k*`` only, never at depth ``d``.

This module does not run the model. It encodes the round contract
(``draft_blocks``, ``round_accounting``) and the receipt gate every ASD
speedup claim must clear (``check``). The gate's own rule — this repo's,
not the paper's — is that a speedup is only real against a **graphed**
baseline: a ratio against an ungraphed baseline folds launch and dispatch
overhead into the baseline's per-token time and inflates the measured
speedup, the classic ungraphed-baseline trap. The gate therefore refuses
to credit a speedup whose baseline arm was not captured, and
cross-checks each receipt round against the contract it declares:

* more drafted blocks than ``n_max``,
* drafting that continued after a shallow check under ``eta``,
* acceptance beyond the drafted span plus the one bonus token,
* a shallow depth that is not strictly shallower than ``k*``,

all flag the receipt rather than pass it silently. Standard library only;
no mlx import, so the gate runs anywhere a receipt exists.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

SCHEMA = "omarchy-mlx/asd-bench/v1"
REPORT_SCHEMA = "omarchy-mlx/asd-bench-report/v1"
# The paper's greedy configuration; a receipt may declare another shape but
# the gate still checks it against the contract bounds.
CLAIM_TOLERANCE = 0.05


def _number(v) -> bool:
    """Finite non-bool number; a JSON int past the float range is refused too."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


@dataclass(frozen=True)
class AsdConfig:
    """One ASD decode-round contract.

    ``target_depth`` is the backbone loop count k*; ``shallow_depth`` is
    the draft-gate depth d and must sit strictly below it (depth k*
    checking is just verification — there is no shallow gate). The rest
    is the drafter geometry: ``block_tokens`` per proposal, drafting
    continues while a shallow check matches >= ``extend_threshold`` of
    them, for at most ``max_blocks`` blocks a round.
    """

    target_depth: int
    shallow_depth: int = 1
    block_tokens: int = 12
    extend_threshold: int = 4
    max_blocks: int = 4

    def __post_init__(self) -> None:
        for name in ("target_depth", "shallow_depth", "block_tokens",
                     "extend_threshold", "max_blocks"):
            v = getattr(self, name)
            if type(v) is not int or v < 1:
                raise ValueError(f"{name} must be a whole number of 1 or more, got {v!r}")
        if self.shallow_depth >= self.target_depth:
            raise ValueError(
                f"shallow_depth {self.shallow_depth} is not shallower than "
                f"target_depth {self.target_depth}")
        if self.extend_threshold > self.block_tokens:
            raise ValueError(
                f"extend_threshold {self.extend_threshold} exceeds a "
                f"{self.block_tokens}-token block")


def config_from(doc: dict) -> AsdConfig:
    """The declared round contract, or a ValueError naming the field."""
    return AsdConfig(
        target_depth=doc.get("target_depth"),
        shallow_depth=doc.get("shallow_depth", 1),
        block_tokens=doc.get("block_tokens", 12),
        extend_threshold=doc.get("extend_threshold", 4),
        max_blocks=doc.get("max_blocks", 4),
    )


def draft_blocks(cfg: AsdConfig, shallow_matches: Sequence[int]) -> int:
    """Blocks a round drafts under its shallow checks.

    Drafting always starts with one block; a shallow check matching c of
    its tokens continues the round exactly when ``c >= eta`` and the round
    still holds fewer than ``n_max`` blocks. ``shallow_matches`` lists the
    observed match counts in draft order; entries past the contracted
    stop are not reached.
    """
    blocks = 1
    for c in shallow_matches:
        if blocks >= cfg.max_blocks or c < cfg.extend_threshold:
            break
        blocks += 1
    return blocks


def round_accounting(cfg: AsdConfig, n_blocks: int) -> dict[str, int]:
    """Forward passes one round costs under the contract.

    Each drafted block pays one drafter pass and one depth-d shallow
    check; drafting's end pays a single depth-k* verify over all drafted
    blocks at once. The drafted span plus the anchor/bonus slot bounds
    what the deep pass can accept.
    """
    if type(n_blocks) is not int or not 1 <= n_blocks <= cfg.max_blocks:
        raise ValueError(f"a round drafts 1..{cfg.max_blocks} blocks, got {n_blocks!r}")
    return {
        "draft_forwards": n_blocks,
        "shallow_forwards": n_blocks,
        "deep_forwards": 1,
        "drafted_tokens": n_blocks * cfg.block_tokens,
        "max_accepted": n_blocks * cfg.block_tokens + 1,
    }


def _arm(doc: dict, name: str) -> tuple[dict, list[dict]]:
    """An arm's fields plus its structural problems (not yet its verdicts)."""
    findings = []
    arm = doc.get(name)
    if not isinstance(arm, dict):
        return {}, [{"kind": "arm-missing",
                     "detail": f"{name} arm: expected an object with 'graphed' and 'tok_per_s'"}]
    if arm.get("graphed") is not True:
        findings.append({"kind": "ungraphed-" + name,
                         "detail": f"{name} arm was not graph-captured: a speedup against it is "
                                   "not a graphed-baseline measurement"})
    tps = arm.get("tok_per_s")
    if not (_number(tps) and tps > 0):
        findings.append({"kind": "unmeasurable",
                         "detail": f"{name} arm: tok_per_s must be a finite number > 0, got {tps!r}"})
    return arm, findings


def _check_round(cfg: AsdConfig, i: int, rnd: Any) -> list[dict]:
    """Contract violations inside one reported decode round."""
    findings = []
    if not isinstance(rnd, dict):
        return [{"kind": "round-malformed", "detail": f"rounds[{i}]: expected an object"}]
    matches = rnd.get("shallow_matches", [])
    if not isinstance(matches, list) or not matches:
        return [{"kind": "round-malformed",
                 "detail": f"rounds[{i}]: shallow_matches must list one check per drafted block"}]
    for b, c in enumerate(matches):
        if type(c) is not int or not 0 <= c <= cfg.block_tokens:
            findings.append({"kind": "round-malformed",
                             "detail": f"rounds[{i}]: block {b} matched {c!r} of "
                                       f"{cfg.block_tokens} tokens"})
            return findings
    findings += _contract_round(cfg, i, matches, rnd.get("accepted"))
    return findings


def _contract_round(cfg: AsdConfig, i: int, matches: list[int], accepted) -> list[dict]:
    findings = []
    if len(matches) > cfg.max_blocks:
        findings.append({"kind": "past-max-blocks",
                         "detail": f"rounds[{i}] drafted {len(matches)} blocks, "
                                   f"n_max is {cfg.max_blocks}"})
    # A check under eta stops drafting; a later entry means the round kept
    # going after its own shallow gate failed.
    for b, c in enumerate(matches[:-1]):
        if c < cfg.extend_threshold:
            findings.append({"kind": "drafted-past-shallow-fail",
                             "detail": f"rounds[{i}] block {b} matched {c} < eta "
                                       f"{cfg.extend_threshold}, yet block {b + 1} was drafted"})
            break
    if accepted is not None:
        max_ok = len(matches) * cfg.block_tokens + 1
        if type(accepted) is not int or not 0 <= accepted <= max_ok:
            findings.append({"kind": "impossible-acceptance",
                             "detail": f"rounds[{i}] accepted {accepted!r} of at most {max_ok} "
                                       "(drafted span plus the bonus token)"})
    return findings


def check(doc: dict) -> dict:
    """Judge an ``omarchy-mlx/asd-bench/v1`` receipt: (ok, report).

    The gate is fail-closed: a speedup is credited only when both arms
    were graph-captured, both rates are real measurements, the declared
    round contract is coherent, every reported round honours it, and any
    claimed ratio agrees with the measured one.
    """
    findings: list[dict] = []
    if not isinstance(doc, dict):
        raise ValueError("expected an ASD bench receipt object")
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}")
    cfg_doc = doc.get("config")
    try:
        if cfg_doc is not None and not isinstance(cfg_doc, dict):
            raise ValueError(f"config must be an object, got {type(cfg_doc).__name__}")
        cfg = config_from(cfg_doc or {})
    except ValueError as exc:
        findings.append({"kind": "config-invalid", "detail": str(exc)})
        cfg = None

    baseline, found = _arm(doc, "baseline")
    findings += found
    asd, found = _arm(doc, "asd")
    findings += found

    blocks = 0
    rounds = doc.get("rounds")
    if not isinstance(rounds, list):
        findings.append({"kind": "rounds-malformed", "detail": "rounds must be a list"})
    elif not rounds:
        findings.append({"kind": "rounds-missing",
                         "detail": "no decode rounds reported: nothing shows the contract held"})
    elif cfg is not None:
        for i, rnd in enumerate(rounds):
            findings += _check_round(cfg, i, rnd)
            if isinstance(rnd, dict) and isinstance(rnd.get("shallow_matches"), list):
                blocks += len(rnd["shallow_matches"])

    measured = None
    if _number(baseline.get("tok_per_s")) and baseline.get("tok_per_s", 0) > 0 \
            and _number(asd.get("tok_per_s")) and asd.get("tok_per_s", 0) > 0:
        ratio = asd["tok_per_s"] / baseline["tok_per_s"]
        if math.isfinite(ratio) and ratio > 0:
            measured = ratio
        else:
            findings.append({"kind": "unmeasurable",
                             "detail": f"tok_per_s ratio {asd['tok_per_s']!r} / "
                                       f"{baseline['tok_per_s']!r} overflows the float range"})
    claimed = doc.get("claimed_speedup")
    if claimed is not None:
        if not (_number(claimed) and claimed > 0):
            findings.append({"kind": "unmeasurable",
                             "detail": f"claimed_speedup must be a finite number > 0, got {claimed!r}"})
        elif measured is not None and abs(claimed - measured) > CLAIM_TOLERANCE * measured:
            findings.append({"kind": "inflated-claim",
                             "detail": f"claimed speedup {claimed:.3g} is more than "
                                       f"{CLAIM_TOLERANCE:.0%} off the measured {measured:.3g}"})
    return {
        "schema": REPORT_SCHEMA,
        "prov": "measured",
        "engine": doc.get("engine"),
        "speedup": measured if not findings else None,
        "measured_ratio": measured,
        "claimed_speedup": claimed,
        "blocks_drafted": blocks,
        "findings": findings,
        "ok": not findings,
    }


def describe(report: dict) -> str:
    """One human-readable line per gate verdict, then the findings."""
    speed = "not credited" if report["speedup"] is None else f"{report['speedup']:.3g}x"
    lines = [f"{report.get('engine') or 'asd-bench'}: speedup {speed} "
             f"(measured ratio {report['measured_ratio']:.3g}x)"
             if report["measured_ratio"] is not None
             else f"{report.get('engine') or 'asd-bench'}: no measurable ratio"]
    lines += [f"FINDING {f['kind']}: {f['detail']}" for f in report["findings"]]
    return "\n".join(lines)
