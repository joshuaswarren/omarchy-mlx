#!/usr/bin/env python3
"""G24 wired-path ceiling receipt gate (stdlib only).

Reads the result.json written by scripts/spec_quant_abba.py --rule-target
and decides whether the WIRED-PATH CEILING claim holds. This receipt is the
upper limit of the combined decode path on a constructed rule-following
target where the drafter has been fitted to the target's measured
transitions; it is NOT a trained-model 2x claim. The gate says so in its
own verdict line.

  0  receipt complete, receipted GPU (Apple Silicon or the documented
     omarchy-egpu-pool card), provenance verified=match, ABBA
     legs intact and consistent with the summary (means, ratio, acceptance
     recomputed from the legs, not trusted), the mixed oQ3e/STQ-4 arm wired
     (real stq_decode, no CPU inverse), DFlash2 suffix drafting ran only in
     arm B, quality parity is exact-match, enough cycles/tokens, and the
     bootstrap CI for the B/A effective-tok/s ratio sits at or above
     --min-ratio (default 2.0).
  2  receipt missing or unreadable.
  3  malformed: wrong schema, CPU or non-receipted device, valid_for_comparison
     false, a leg that did not decode, tok_s inconsistent with
     decode_tokens/decode_s, summary or acceptance not matching the legs,
     drafting in arm A or none in arm B, the CPU inverse shim installed,
     non-finite/null numbers, or unbalanced legs.
  4  the ceiling claim is unmet: too few cycles or tokens, ratio CI low
     below --min-ratio, quality not exact-match, or almost no acceptance.

Subcommands:
  gate                 Read --receipt and exit with the verdict.
  --self-test          Build a synthetic receipt that must pass, then fail
                       it through gate in one fresh process per planted
                       defect (--negative-controls).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

SCHEMA = "spec-quant-abba/3"
STQ_MODE = "pair1-w16-v1"
APPLE_DEVICE_PREFIX = "Apple M"
# The omarchy-egpu-pool runner (jw16) exposes an Intel Arc Pro B60 (BMG G21)
# eGPU as the default Vulkan device — that card IS the pool's receipted
# hardware (receipts/2026-12-31-g29-egpu-slot-throughput). The wired-path
# ceiling receipt claims the pool's card, so accept its exact PCI identity
# beside Apple Silicon iGPUs; any other vendor string stays refused.
POOL_DEVICE_NAMES = frozenset({
    "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)",
})
MIN_ACCEPTANCE = 0.5
EXIT_OK = 0
EXIT_MISSING = 2
EXIT_MALFORMED = 3
EXIT_UNMET = 4

CEILING_NOTE = "wired-path ceiling (rule target), not a trained-model 2x claim"


def _num(value):
    """A finite int/float (bools are not numbers here), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _close(a, b, rel=1e-6, abs_tol=1e-9):
    return abs(a - b) <= max(abs_tol, rel * max(1.0, abs(a), abs(b)))


def leg_plan(cycles):
    """The matched ABBA order the harness runs."""
    return ["A", "B", "B", "A"] * int(cycles)


def check_receipt(receipt, min_ratio, min_cycles=2, min_tokens=16):
    """Return (exit_code, reason). EXIT_OK means the ceiling claim holds."""
    try:
        return _check(receipt, min_ratio, min_cycles, min_tokens)
    except (TypeError, KeyError, AttributeError, ValueError, ZeroDivisionError) as exc:
        return EXIT_MALFORMED, f"malformed receipt: {exc!r}"


def _check(receipt, min_ratio, min_cycles, min_tokens):
    if not isinstance(receipt, dict):
        return EXIT_MALFORMED, "receipt is not an object"
    if receipt.get("schema") != SCHEMA:
        return EXIT_MALFORMED, f"schema {receipt.get('schema')!r} != {SCHEMA!r}"
    environment = receipt.get("environment")
    if not isinstance(environment, dict):
        return EXIT_MALFORMED, "no environment block"
    if (environment.get("provenance") or {}).get("verified") != "match":
        return EXIT_MALFORMED, "provenance is not verified=match"
    device = environment.get("device")
    if not isinstance(device, dict) or device.get("type") != "gpu":
        return EXIT_MALFORMED, f"device is {device!r}, not a gpu"
    name = device.get("device_name")
    if not isinstance(name, str) or not (
        name.startswith(APPLE_DEVICE_PREFIX) or name in POOL_DEVICE_NAMES
    ):
        return EXIT_MALFORMED, f"device_name {name!r} is not an accepted receipt device"
    if receipt.get("valid_for_comparison") is not True:
        return EXIT_MALFORMED, "valid_for_comparison is not true"

    config = receipt.get("config")
    if not isinstance(config, dict):
        return EXIT_MALFORMED, "no config block"
    rule = config.get("rule_target") or {}
    if rule.get("enabled") is not True:
        return EXIT_MALFORMED, "the receipt is not a rule-target ceiling run"
    mixed = config.get("mixed") or {}
    stq = mixed.get("stq") or {}
    if stq.get("mode") != STQ_MODE or not stq.get("path"):
        return EXIT_MALFORMED, f"mixed STQ entry is {stq}"
    if mixed.get("cpu_stq_inverse") is not False:
        return EXIT_MALFORMED, "cpu_stq_inverse is not false: the CPU inverse shim must never run on hardware"
    layerwise = config.get("layerwise") or {}
    if stq.get("path") not in (layerwise.get("stq_modules") or {}):
        return EXIT_MALFORMED, "the STQ bank was not bound in layerwise.stq_modules"
    max_tokens = config.get("max_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        return EXIT_MALFORMED, f"config.max_tokens is {max_tokens!r}"

    legs = receipt.get("legs")
    if not isinstance(legs, list) or not legs:
        return EXIT_MALFORMED, "legs are missing"
    for leg in legs:
        if not isinstance(leg, dict):
            return EXIT_MALFORMED, f"leg is not an object: {leg!r}"
    arms = [leg.get("arm") for leg in legs]
    cycles = len(legs) // 4
    if cycles < 1 or arms != leg_plan(cycles):
        return EXIT_MALFORMED, f"legs are not in matched ABBA order: {arms}"
    b_legs = [leg for leg in legs if leg.get("arm") == "B"]
    a_legs = [leg for leg in legs if leg.get("arm") == "A"]

    rates = {"A": [], "B": []}
    for leg in legs:
        tokens = _num(leg.get("tokens"))
        decode_tokens = _num(leg.get("decode_tokens"))
        decode_s = _num(leg.get("decode_s"))
        tok_s = _num(leg.get("tok_s"))
        if tokens != max_tokens or decode_tokens != tokens - 1:
            return EXIT_MALFORMED, f"leg tokens/decode_tokens inconsistent: {leg}"
        if decode_s is None or decode_s <= 0 or tok_s is None or tok_s <= 0:
            return EXIT_MALFORMED, f"leg rate is missing or not positive: {leg}"
        if not _close(tok_s, decode_tokens / decode_s):
            return EXIT_MALFORMED, f"leg tok_s {tok_s} != decode_tokens/decode_s {decode_tokens / decode_s}"
        rates[leg["arm"]].append(tok_s)
    if any(leg.get("suffix_calls") or leg.get("neural_calls") or leg.get("tokens_from_draft") for leg in a_legs):
        return EXIT_MALFORMED, "arm A drafted"
    if any(not leg.get("suffix_calls") for leg in b_legs):
        return EXIT_MALFORMED, "arm B never called the suffix drafter"
    if any(not isinstance(leg.get("tokens_from_draft"), int) or leg["tokens_from_draft"] < 0
           or leg["tokens_from_draft"] > leg["decode_tokens"] for leg in b_legs):
        return EXIT_MALFORMED, "arm B tokens_from_draft is missing or out of range"

    # Recompute the headline numbers from the legs; the summary must agree.
    mean_a = sum(rates["A"]) / len(rates["A"])
    mean_b = sum(rates["B"]) / len(rates["B"])
    ratio_mean = mean_b / mean_a
    drafted = sum(leg["tokens_from_draft"] for leg in b_legs)
    decode_b = sum(leg["decode_tokens"] for leg in b_legs)
    acceptance = drafted / decode_b

    summary = receipt.get("summary")
    if not isinstance(summary, dict):
        return EXIT_MALFORMED, "no summary block"
    for arm, recomputed in (("A", mean_a), ("B", mean_b)):
        ci = (summary.get(arm) or {}).get("mean_tps_bootstrap")
        if not isinstance(ci, dict):
            return EXIT_MALFORMED, f"arm {arm} has no mean_tps_bootstrap: {ci!r}"
        mean = _num(ci.get("mean"))
        low = _num(ci.get("low"))
        high = _num(ci.get("high"))
        if mean is None or low is None or high is None:
            return EXIT_MALFORMED, f"arm {arm} bootstrap interval is missing or non-finite: {ci}"
        if not _close(mean, recomputed):
            return EXIT_MALFORMED, f"arm {arm} summary mean {mean} != legs mean {recomputed}"
        if not (low <= mean <= high):
            return EXIT_MALFORMED, f"arm {arm} bootstrap interval does not bracket its mean: {ci}"
    ratio = summary.get("ratio_b_over_a_bootstrap")
    if not isinstance(ratio, dict):
        return EXIT_MALFORMED, f"no ratio_b_over_a_bootstrap: {ratio!r}"
    r_mean = _num(ratio.get("mean"))
    r_low = _num(ratio.get("low"))
    r_high = _num(ratio.get("high"))
    if r_mean is None or r_low is None or r_high is None:
        return EXIT_MALFORMED, f"B/A bootstrap interval is missing or non-finite: {ratio}"
    if not _close(r_mean, ratio_mean):
        return EXIT_MALFORMED, f"summary ratio mean {r_mean} != legs ratio {ratio_mean}"
    if not (r_low <= r_mean <= r_high):
        return EXIT_MALFORMED, f"B/A bootstrap interval does not bracket its mean: {ratio}"
    reported = _num(receipt.get("speculative_acceptance_rate_b"))
    if reported is None:
        return EXIT_MALFORMED, "speculative_acceptance_rate_b is missing or non-finite"
    if abs(reported - acceptance) > 1e-3:
        return EXIT_MALFORMED, f"reported acceptance {reported} != legs acceptance {acceptance}"

    if cycles < min_cycles:
        return EXIT_UNMET, f"{cycles} ABBA cycles is below --min-cycles {min_cycles}"
    if max_tokens < min_tokens:
        return EXIT_UNMET, f"{max_tokens} tokens per leg is below --min-tokens {min_tokens}"
    parity = receipt.get("parity") or {}
    if parity.get("exact_match") is not True:
        return EXIT_UNMET, f"quality parity is not exact-match: {parity}"
    agreement = _num(parity.get("teacher_forced_top1_agreement"))
    ceiling = _num(parity.get("teacher_forced_top1_agreement_ceiling"))
    if agreement is None or ceiling is None or agreement + 1e-9 < ceiling:
        return EXIT_UNMET, f"teacher-forced agreement {agreement} is below its ceiling {ceiling}"
    if acceptance < MIN_ACCEPTANCE:
        return EXIT_UNMET, f"arm B acceptance {acceptance:.3f} is below {MIN_ACCEPTANCE}"
    if r_low < min_ratio:
        return EXIT_UNMET, f"B/A ratio CI low {r_low} is below --min-ratio {min_ratio}"
    return EXIT_OK, (
        f"{CEILING_NOTE}: ratio {r_low:.3f}-{r_high:.3f} (mean {r_mean:.3f}), "
        f"acceptance {acceptance:.3f}, parity exact"
    )


def synthetic_receipt(**overrides):
    """A receipt that passes the gate; the negative controls mutate it."""
    tokens = 128
    decode_tokens = tokens - 1
    drafted = 102  # 4 accepted drafts + bonus per round on the cycle target
    acceptance = drafted / decode_tokens  # every B leg is identical
    legs = []
    for arm in leg_plan(2):
        tok_s = 40.0 if arm == "A" else 90.0
        legs.append({
            "arm": arm, "tokens": tokens, "decode_tokens": decode_tokens,
            "decode_s": decode_tokens / tok_s, "tok_s": tok_s,
            "suffix_calls": 0 if arm == "A" else 25, "neural_calls": 0,
            "tokens_from_draft": 0 if arm == "A" else drafted,
        })
    receipt = {
        "schema": SCHEMA,
        "valid_for_comparison": True,
        "environment": {
            "provenance": {"verified": "match"},
            "device": {"type": "gpu", "device_name": "Apple M1 Max (G13C C0)"},
        },
        "config": {
            "max_tokens": tokens,
            "rule_target": {"enabled": True, "construction": "next = (prev + 1) mod vocab_size",
                            "drafter_fit": "fit_rule over the transition table measured "
                                           "from the dense target"},
            "mixed": {"stq": {"path": "model.language_model.layers.0.mlp.experts.down_proj", "mode": STQ_MODE},
                      "cpu_stq_inverse": False},
            "layerwise": {"bits": [4, 8], "lm_head_bits": 8,
                          "stq_modules": {"model.language_model.layers.0.mlp.experts.down_proj": {"bits": 4}}},
        },
        "legs": legs,
        "summary": {
            "legs_per_arm": 4,
            "A": {"mean_tps_bootstrap": {"low": 39.0, "mean": 40.0, "high": 41.0}},
            "B": {"mean_tps_bootstrap": {"low": 88.0, "mean": 90.0, "high": 92.0}},
            "ratio_b_over_a_bootstrap": {"low": 2.19, "mean": 2.25, "high": 2.31},
        },
        "parity": {"exact_match": True, "teacher_forced_top1_agreement": 1.0,
                   "teacher_forced_top1_agreement_ceiling": 1.0},
        "speculative_acceptance_rate_b": acceptance,
    }
    receipt.update(overrides)
    return receipt


def _mutate(base, overrides):
    receipt = json.loads(json.dumps(base))
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(receipt.get(key), dict):
            receipt[key].update(value)
        else:
            receipt[key] = value
    return receipt


def _with_legs(base, legs):
    receipt = json.loads(json.dumps(base))
    receipt["legs"] = legs
    return receipt


def _legs(base, **per_arm):
    return [dict(leg, **per_arm.get(leg["arm"], {})) for leg in base["legs"]]


# Override-mutated controls: each is a partial dict merged over synthetic_receipt().
CONTROLS = (
    ({"schema": "spec-quant-abba/2"}, EXIT_MALFORMED, "wrong schema"),
    ({"environment": {"provenance": {"verified": "mismatch"}, "device": {"type": "gpu", "device_name": "Apple M1 Max"}}},
     EXIT_MALFORMED, "provenance mismatch"),
    ({"environment": {"provenance": {"verified": "match"}, "device": {"type": "cpu"}}}, EXIT_MALFORMED, "cpu device"),
    ({"environment": {"provenance": {"verified": "match"}, "device": {"type": "gpu", "device_name": "NVIDIA B60"}}},
     EXIT_MALFORMED, "non-Apple device"),
    ({"environment": {"provenance": {"verified": "match"}, "device": {"type": "gpu", "device_name": "Intel(R) Arc(tm) A770 Graphics"}}},
     EXIT_MALFORMED, "wrong pool card"),
    ({"environment": {"provenance": {"verified": "match"}, "device": {"type": "gpu"}}},
     EXIT_MALFORMED, "missing device_name"),
    ({"valid_for_comparison": False}, EXIT_MALFORMED, "smoke run"),
    ({"config": {"max_tokens": "128"}}, EXIT_MALFORMED, "non-integer tokens"),
    ({"config": {"rule_target": {"enabled": False}}}, EXIT_MALFORMED, "not a rule run"),
    ({"config": {"mixed": {"stq": {"path": None, "mode": "affine"}, "cpu_stq_inverse": False}}},
     EXIT_MALFORMED, "no STQ bank"),
    ({"config": {"mixed": {"stq": {"path": "p", "mode": STQ_MODE}, "cpu_stq_inverse": True}}},
     EXIT_MALFORMED, "CPU shim on hardware"),
    ({"config": {"layerwise": {"stq_modules": {}}}}, EXIT_MALFORMED, "STQ not bound"),
    ({"summary": {"ratio_b_over_a_bootstrap": {"low": 2.4, "mean": 2.25, "high": 2.3}}},
     EXIT_MALFORMED, "interval not bracketing mean"),
    ({"summary": {"ratio_b_over_a_bootstrap": {"low": None, "mean": 2.25, "high": 2.31}}},
     EXIT_MALFORMED, "null ratio low"),
    ({"summary": {"ratio_b_over_a_bootstrap": {"mean": 2.25, "high": 2.31}}},
     EXIT_MALFORMED, "missing ratio low"),
    ({"speculative_acceptance_rate_b": None}, EXIT_MALFORMED, "null acceptance"),
    ({"parity": {"exact_match": False, "teacher_forced_top1_agreement": 1.0,
                 "teacher_forced_top1_agreement_ceiling": 1.0}}, EXIT_UNMET, "parity not exact"),
    ({"parity": {"exact_match": True, "teacher_forced_top1_agreement": 0.9,
                 "teacher_forced_top1_agreement_ceiling": 1.0}}, EXIT_UNMET, "agreement below ceiling"),
    ({"speculative_acceptance_rate_b": 0.1}, EXIT_MALFORMED, "acceptance not matching legs"),
)


def _full_receipt_controls(base):
    """Controls that need a coherent receipt rewired end to end."""
    out = []

    def copy():
        return json.loads(json.dumps(base))

    # Summary claiming 90/40 while every leg is 10/40.
    slow = copy()
    for leg in slow["legs"]:
        if leg["arm"] == "B":
            leg["tok_s"] = 10.0
            leg["decode_s"] = leg["decode_tokens"] / 10.0
    out.append((slow, EXIT_MALFORMED, "summary disagrees with legs"))

    # Zero drafted tokens in every B leg, with the field still claiming 0.8.
    zero = _with_legs(base, _legs(base, B={"tokens_from_draft": 0}))
    out.append((zero, EXIT_MALFORMED, "zero drafted tokens"))

    # One cycle with full-length legs.
    one_cycle = copy()
    one_cycle["legs"] = one_cycle["legs"][:4]
    out.append((one_cycle, EXIT_UNMET, "one cycle"))

    # Two-token legs, fully consistent.
    tiny = copy()
    for leg in tiny["legs"]:
        leg["tokens"], leg["decode_tokens"] = 2, 1
        leg["decode_s"] = 1 / leg["tok_s"]
        if leg["arm"] == "B":
            leg["tokens_from_draft"] = 1
    tiny["config"]["max_tokens"] = 2
    tiny["speculative_acceptance_rate_b"] = 1.0
    out.append((tiny, EXIT_UNMET, "two-token legs"))

    # A leg whose tok_s does not equal decode_tokens / decode_s.
    bad_rate = copy()
    bad_rate["legs"][0]["tok_s"] *= 1.5
    out.append((bad_rate, EXIT_MALFORMED, "tok_s inconsistent with leg timing"))

    # A consistent receipt whose true B/A ratio is 70/40 = 1.75.
    slow_ratio = copy()
    for leg in slow_ratio["legs"]:
        if leg["arm"] == "B":
            leg["tok_s"] = 70.0
            leg["decode_s"] = leg["decode_tokens"] / 70.0
    slow_ratio["summary"]["B"]["mean_tps_bootstrap"] = {"low": 68.0, "mean": 70.0, "high": 72.0}
    slow_ratio["summary"]["ratio_b_over_a_bootstrap"] = {"low": 1.68, "mean": 1.75, "high": 1.82}
    out.append((slow_ratio, EXIT_UNMET, "ratio CI below 2"))
    return out


def negative_controls():
    """Every planted defect must fail with its documented exit code."""
    base = synthetic_receipt()
    controls = _full_receipt_controls(base) + [
        (_mutate(base, overrides), expected, name) for overrides, expected, name in CONTROLS
    ]
    with tempfile.TemporaryDirectory() as tmp:
        code, reason = gate(Path(tmp) / "absent.json", 2.0)
        if code != EXIT_MISSING:
            sys.exit(f"a missing receipt must exit {EXIT_MISSING}, got {code}")
        for payload, expected, name in controls:
            path = Path(tmp) / f"{abs(hash(name))}.json"
            path.write_text(json.dumps(payload))
            code, reason = gate(path, 2.0)
            if code != expected:
                sys.exit(f"control {name!r}: expected exit {expected}, got {code} ({reason})")
    print(f"negative controls: {len(controls)} planted defects each failed with its code")
    return EXIT_OK


def gate(path, min_ratio, min_cycles=2, min_tokens=16):
    try:
        receipt = json.loads(Path(path).read_text())
    except FileNotFoundError:
        return EXIT_MISSING, "receipt not found"
    except (OSError, ValueError) as exc:
        return EXIT_MISSING, f"unreadable receipt: {exc}"
    return check_receipt(receipt, min_ratio, min_cycles, min_tokens)


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pass.json"
        path.write_text(json.dumps(synthetic_receipt()))
        code, reason = gate(path, 2.0)
        if code != EXIT_OK:
            sys.exit(f"the synthetic receipt must pass: {code} {reason}")
        if CEILING_NOTE not in reason:
            sys.exit(f"the verdict line must name the ceiling: {reason}")
        code, reason = gate(path, 2.5)
        if code != EXIT_UNMET:
            sys.exit(f"the synthetic receipt must fail a 2.5 gate: {code} {reason}")
    assert leg_plan(2) == ["A", "B", "B", "A", "A", "B", "B", "A"]
    print("self-test: OK")
    return EXIT_OK


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--negative-controls", action="store_true")
    parser.add_argument("gate", nargs="?", help="the gate subcommand", default=None)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--min-ratio", type=float, default=2.0)
    parser.add_argument("--min-cycles", type=int, default=2)
    parser.add_argument("--min-tokens", type=int, default=16)
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.negative_controls:
        return negative_controls()
    if args.gate == "gate" and args.receipt is not None:
        code, reason = gate(args.receipt, args.min_ratio, args.min_cycles, args.min_tokens)
        print(f"g24 gate: {'PASS' if code == EXIT_OK else 'FAIL'} ({reason})")
        return code
    parser.error("expected --self-test, --negative-controls, or gate --receipt PATH")
    return 2


if __name__ == "__main__":
    sys.exit(main())
