#!/usr/bin/env python3
"""G24 quantized+speculative decode receipt gate (stdlib only).

Reads the result.json written by scripts/spec_quant_abba.py and decides
whether the G24 hardware claim holds:

  0  receipt complete, GPU, provenance verified=match, ABBA legs intact,
     the mixed oQ3e/STQ-4 arm is wired (real stq_decode, no CPU inverse),
     DFlash2 suffix drafting ran only in arm B, quality parity is
     exact-match, and the bootstrap CI for the B/A effective-tok/s ratio
     sits entirely at or above --min-ratio (default 2.0).
  2  receipt missing or unreadable.
  3  malformed: wrong schema, CPU device, valid_for_comparison false, a leg
     that did not decode, drafting in arm A or none in arm B, the CPU
     inverse shim still installed, a bootstrap interval that does not
     bracket its mean, or unbalanced legs.
  4  the claim itself is unmet: ratio CI low below --min-ratio, quality not
     exact-match, or the B arm drafted nothing.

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
EXIT_OK = 0
EXIT_MISSING = 2
EXIT_MALFORMED = 3
EXIT_UNMET = 4

REPO_ROOT = Path(__file__).resolve().parents[2]


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def leg_plan(cycles):
    """The matched ABBA order the harness runs."""
    return ["A", "B", "B", "A"] * int(cycles)


def check_receipt(receipt, min_ratio):
    """Return (exit_code, reason). EXIT_OK means the claim is substantiated."""
    if receipt.get("schema") != SCHEMA:
        return EXIT_MALFORMED, f"schema {receipt.get('schema')!r} != {SCHEMA!r}"
    environment = receipt.get("environment") or {}
    if (environment.get("provenance") or {}).get("verified") != "match":
        return EXIT_MALFORMED, "provenance is not verified=match"
    if (environment.get("device") or {}).get("type") != "gpu":
        return EXIT_MALFORMED, f"device is {(environment.get('device') or {}).get('type')!r}, not gpu"
    if receipt.get("valid_for_comparison") is not True:
        return EXIT_MALFORMED, "valid_for_comparison is not true"

    config = receipt.get("config") or {}
    rule = config.get("rule_target") or {}
    if rule.get("enabled") is not True or not rule.get("rule"):
        return EXIT_MALFORMED, "the receipt is not a rule-target run"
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
    if not isinstance(max_tokens, int) or max_tokens < 1:
        return EXIT_MALFORMED, f"config.max_tokens is {max_tokens!r}"

    legs = receipt.get("legs") or []
    cycles = len(legs) // 4
    if not legs or [leg.get("arm") for leg in legs] != leg_plan(cycles):
        return EXIT_MALFORMED, "legs are missing or not in matched ABBA order"
    b_legs = [leg for leg in legs if leg.get("arm") == "B"]
    a_legs = [leg for leg in legs if leg.get("arm") == "A"]
    if not b_legs or len(b_legs) != len(a_legs):
        return EXIT_MALFORMED, "unbalanced ABBA legs"
    for leg in legs:
        if leg.get("tokens") != max_tokens or not _finite(leg.get("tok_s")) or leg["tok_s"] <= 0:
            return EXIT_MALFORMED, f"leg did not decode completely: {leg}"
    if any(leg.get("suffix_calls") or leg.get("neural_calls") or leg.get("tokens_from_draft") for leg in a_legs):
        return EXIT_MALFORMED, "arm A drafted"
    if any(not leg.get("suffix_calls") for leg in b_legs):
        return EXIT_MALFORMED, "arm B never called the suffix drafter"

    summary = receipt.get("summary") or {}
    ratio = summary.get("ratio_b_over_a_bootstrap") or {}
    for arm in ("A", "B"):
        ci = (summary.get(arm) or {}).get("mean_tps_bootstrap") or {}
        if not (_finite(ci.get("mean")) and ci.get("low") <= ci["mean"] <= ci.get("high", float("-inf"))):
            return EXIT_MALFORMED, f"arm {arm} bootstrap interval does not bracket its mean: {ci}"
    if not (_finite(ratio.get("mean")) and ratio.get("low") <= ratio["mean"] <= ratio.get("high", float("-inf"))):
        return EXIT_MALFORMED, f"B/A bootstrap interval does not bracket its mean: {ratio}"

    parity = receipt.get("parity") or {}
    if parity.get("exact_match") is not True:
        return EXIT_UNMET, f"quality parity is not exact-match: {parity}"
    agreement = parity.get("teacher_forced_top1_agreement")
    ceiling = parity.get("teacher_forced_top1_agreement_ceiling")
    if not (_finite(agreement) and _finite(ceiling) and agreement + 1e-9 >= ceiling):
        return EXIT_UNMET, f"teacher-forced agreement {agreement} is below its ceiling {ceiling}"
    if receipt.get("speculative_acceptance_rate_b", 0) < 0.5:
        return EXIT_UNMET, f"arm B drafted almost nothing: {receipt.get('speculative_acceptance_rate_b')}"
    if not (_finite(ratio.get("low")) and ratio["low"] >= min_ratio):
        return EXIT_UNMET, f"B/A ratio CI low {ratio.get('low')} is below --min-ratio {min_ratio}"
    return EXIT_OK, (
        f"ratio {ratio['low']:.3f}-{ratio['high']:.3f} (mean {ratio['mean']:.3f}), "
        f"acceptance {receipt['speculative_acceptance_rate_b']:.3f}, parity exact"
    )


def synthetic_receipt(**overrides):
    """A receipt that passes the gate; the negative controls mutate it."""
    receipt = {
        "schema": SCHEMA,
        "valid_for_comparison": True,
        "environment": {"provenance": {"verified": "match"}, "device": {"type": "gpu"}},
        "config": {
            "max_tokens": 128,
            "rule_target": {"enabled": True, "rule": "next = (prev + 1) mod vocab_size"},
            "mixed": {"stq": {"path": "model.language_model.layers.0.mlp.experts.down_proj", "mode": STQ_MODE},
                      "cpu_stq_inverse": False},
            "layerwise": {"bits": [4, 8], "lm_head_bits": 8,
                          "stq_modules": {"model.language_model.layers.0.mlp.experts.down_proj": {"bits": 4}}},
        },
        "legs": [],
        "summary": {
            "A": {"mean_tps_bootstrap": {"low": 39.0, "mean": 40.0, "high": 41.0}},
            "B": {"mean_tps_bootstrap": {"low": 88.0, "mean": 90.0, "high": 92.0}},
            "ratio_b_over_a_bootstrap": {"low": 2.19, "mean": 2.25, "high": 2.31},
        },
        "parity": {"exact_match": True, "teacher_forced_top1_agreement": 1.0,
                   "teacher_forced_top1_agreement_ceiling": 1.0},
        "speculative_acceptance_rate_b": 0.99,
    }
    receipt["legs"] = [
        {"arm": arm, "tokens": 128, "tok_s": 40.0 if arm == "A" else 90.0,
         "suffix_calls": 0 if arm == "A" else 25, "neural_calls": 0,
         "tokens_from_draft": 0 if arm == "A" else 100}
        for arm in leg_plan(1)
    ]
    receipt.update(overrides)
    return receipt


CONTROLS = (
    ({"schema": "spec-quant-abba/2"}, EXIT_MALFORMED, "wrong schema"),
    ({"environment": {"provenance": {"verified": "mismatch"}, "device": {"type": "gpu"}}}, EXIT_MALFORMED, "provenance mismatch"),
    ({"environment": {"provenance": {"verified": "match"}, "device": {"type": "cpu"}}}, EXIT_MALFORMED, "cpu device"),
    ({"valid_for_comparison": False}, EXIT_MALFORMED, "smoke run"),
    ({"config": {"max_tokens": "128"}}, EXIT_MALFORMED, "non-integer tokens"),
    ({"config": {"rule_target": {"enabled": False}}}, EXIT_MALFORMED, "not a rule run"),
    ({"config": {"mixed": {"stq": {"path": None, "mode": "affine"}, "cpu_stq_inverse": False}}}, EXIT_MALFORMED, "no STQ bank"),
    ({"config": {"mixed": {"stq": {"path": "p", "mode": STQ_MODE}, "cpu_stq_inverse": True}}}, EXIT_MALFORMED, "CPU shim on hardware"),
    ({"config": {"layerwise": {"stq_modules": {}}}}, EXIT_MALFORMED, "STQ not bound"),
    ({"legs": [{"arm": "A", "tokens": 128, "tok_s": 1.0}, {"arm": "B", "tokens": 128, "tok_s": 2.0}]}, EXIT_MALFORMED, "unbalanced legs"),
    ({"summary": {"ratio_b_over_a_bootstrap": {"low": 2.4, "mean": 2.25, "high": 2.3}}}, EXIT_MALFORMED, "interval not bracketing mean"),
    ({"parity": {"exact_match": False, "teacher_forced_top1_agreement": 1.0,
                 "teacher_forced_top1_agreement_ceiling": 1.0}}, EXIT_UNMET, "parity not exact"),
    ({"parity": {"exact_match": True, "teacher_forced_top1_agreement": 0.9,
                 "teacher_forced_top1_agreement_ceiling": 1.0}}, EXIT_UNMET, "agreement below ceiling"),
    ({"speculative_acceptance_rate_b": 0.1}, EXIT_UNMET, "no acceptance"),
    ({"summary": {"ratio_b_over_a_bootstrap": {"low": 1.9, "mean": 2.0, "high": 2.1}}}, EXIT_UNMET, "ratio CI below 2"),
)


def negative_controls():
    """Every planted defect must fail with its documented exit code."""
    base = synthetic_receipt()
    with tempfile.TemporaryDirectory() as tmp:
        code, reason = gate(Path(tmp) / "absent.json", 2.0)
        if code != EXIT_MISSING:
            sys.exit(f"a missing receipt must exit {EXIT_MISSING}, got {code}")
        for overrides, expected, name in CONTROLS:
            receipt = json.loads(json.dumps(base))
            for key, value in overrides.items():
                if isinstance(value, dict) and isinstance(receipt.get(key), dict):
                    receipt[key].update(value)
                else:
                    receipt[key] = value
            path = Path(tmp) / f"{abs(hash(name))}.json"
            path.write_text(json.dumps(receipt))
            code, reason = gate(path, 2.0)
            if code != expected:
                sys.exit(f"control {name!r}: expected exit {expected}, got {code} ({reason})")
    print(f"negative controls: {len(CONTROLS)} planted defects each failed with its code")
    return EXIT_OK


def gate(path, min_ratio):
    try:
        receipt = json.loads(Path(path).read_text())
    except FileNotFoundError:
        return EXIT_MISSING, "receipt not found"
    except (OSError, ValueError) as exc:
        return EXIT_MISSING, f"unreadable receipt: {exc}"
    return check_receipt(receipt, min_ratio)


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pass.json"
        path.write_text(json.dumps(synthetic_receipt()))
        code, reason = gate(path, 2.0)
        if code != EXIT_OK:
            sys.exit(f"the synthetic receipt must pass: {code} {reason}")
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
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.negative_controls:
        return negative_controls()
    if args.gate == "gate" and args.receipt is not None:
        code, reason = gate(args.receipt, args.min_ratio)
        print(f"g24 gate: {'PASS' if code == EXIT_OK else 'FAIL'} ({reason})")
        return code
    parser.error("expected --self-test, --negative-controls, or gate --receipt PATH")
    return 2


if __name__ == "__main__":
    sys.exit(main())
