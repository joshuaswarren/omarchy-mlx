#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Fail-closed gate for a moe-decode-bench receipt.

    python3 validate_receipt.py receipt.json [--require-m-series]
                                         [--min-tool-pass 1.0]
                                         [--min-decode-tok-s 0]

Exit 0 only when the receipt is a moe-decode-bench/1 document that carries
ttft_ms, decode_tok_s, peak_vram_bytes, peak_ram_bytes and
tool_call_pass_rate as positive / in-range numbers, its tool-call counts
agree with its pass rate, the pass rate meets --min-tool-pass, the decode
rate meets --min-decode-tok-s, every timed round is present, the loaded
mlx binary matched its wheel RECORD (provenance.verified == "match"), and,
with --require-m-series, the run was on macOS arm64 with an Apple M chip.

--expect-trained verifies the pinned 122B mixed-precision model and
replays the scores from its normalized greedy tool calls.

--expect-checkpoint gates a checkpoint run's receipt instead: the model
block must satisfy the frontier contract (banked sparse MoE, affine expert
quantization at two or more bit widths, and, with --min-model-params N, a
declared parameter count at or above N — 95000000000 pins the 95B+ bar).
--allow-unverified-provenance accepts a CPU-oracle drive whose wheel
carries no RECORD hash; it is never valid for a pinned hardware receipt.
Every miss is printed; the first one sets exit 1. --self-test proves the
gate rejects a broken receipt and accepts a good one (no mlx needed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import moe_checkpoint as ck  # noqa: E402
import moe_decode_bench as mdb  # noqa: E402
import moe_fixture as fx  # noqa: E402
import moe_trained as cp  # noqa: E402


def trained_errors(model, tools, env):
    """Replay the four unforced calls without MLX or the model weights."""
    cpu = isinstance(env, dict) and "cpu" in str(env.get("device"))
    expected = {"kind": cp.KIND, "model": cp.MODEL, "revision": cp.REVISION,
                "manifest_sha256": cp.MANIFEST_SHA256, "n_params": 122_111_522_304,
                "experts": 256, "top_k": 8, "layers": 48, "expert_bank_bits": {"2": 113, "4": 31},
                "tool_max_tokens": cp.MAX_TOKENS, "floating_dtype": "float32" if cpu else "bfloat16"}
    if model != expected:
        return ["expected the pinned 122B sparse checkpoint with mixed 2/4-bit routed expert banks"]
    if not isinstance(tools, dict) or tools.get("decoding") != "greedy" or tools.get("parser") != cp.PARSER:
        return ["checkpoint requires greedy calls and the native tool parser"]
    return replay_calls(tools.get("cases"))


def replay_calls(cases):
    prompts = fx.default_tool_cases()
    if not isinstance(cases, list) or len(cases) != len(prompts):
        return ["checkpoint requires every tool case"]
    errors = []
    for case, prompt in zip(cases, prompts):
        if not isinstance(case, dict) or case.get("tool") != prompt.name or "call" not in case:
            errors.append(f"missing checkpoint call for {prompt.name}")
            continue
        violations = cp.violations(case["call"], prompt)
        passed = not violations
        if case.get("violations") != violations or case.get("pass") is not passed:
            errors.append(f"checkpoint call for {prompt.name} disagrees with its score")
    return errors


def tool_errors(tc, rate):
    if not isinstance(tc, dict) or type(tc.get("total")) is not int or tc["total"] < 1:
        return ["tool_calls.total must be >= 1 (a pass rate needs cases)"]
    cases = tc.get("cases")
    if not isinstance(cases, list) or len(cases) != tc["total"]:
        return ["tool_calls.cases must list one entry per case"]
    if not all(isinstance(c, dict) and type(c.get("pass")) is bool for c in cases):
        return ["tool_calls.cases must contain boolean outcomes"]
    return score_errors(tc["cases"], tc.get("passed"), rate)


def score_errors(cases, recorded, rate):
    passed = sum(c["pass"] for c in cases)
    errors = []
    if type(recorded) is not int or recorded != passed or rate != round(passed / len(cases), 4):
        errors.append("tool_calls passed/total disagrees with cases or tool_call_pass_rate")
    for case in cases:
        errors.extend(case_errors(case))
    return errors


def case_errors(case):
    errors = []
    tool = case.get("tool")
    if case["pass"] == bool(case.get("violations")):
        reason = "passes with violations" if case["pass"] else "fails without a named violation"
        errors.append(f"case {tool!r} {reason}")
    rate = case.get("decode_tok_s")
    if not case["pass"] and case.get("tokens") == 1 and rate is None:
        return errors  # immediate EOS has no inter-token gap
    if type(rate) not in (int, float) or not rate > 0:
        errors.append(f"case {tool!r} has no decode rate")
    return errors


def validate(receipt: Any, *, require_m_series: bool, min_tool_pass: float,
             min_decode_tok_s: float, expect_checkpoint: bool = False,
             min_model_params: int = 0, expect_trained: bool = False,
             allow_unverified_provenance: bool = False) -> list[str]:
    """Every rule the CI gate enforces; empty list means pass."""
    errors: list[str] = []
    if not isinstance(receipt, dict):
        return ["receipt is not a JSON object"]
    # The first trained measurement (e615454e3) predates the separate model block.
    fixture = receipt.get("fixture")
    if isinstance(fixture, dict) and fixture.get("kind") == cp.KIND and "model" not in receipt:
        receipt = receipt.copy()
        receipt["model"] = receipt.pop("fixture")
    model = receipt.get("model")
    trained = expect_trained or (isinstance(model, dict) and model.get("kind") == cp.KIND)
    errors += mdb.validate_receipt_shape(receipt)
    # Field-dependent rules run only when the field they read is usable,
    # so a receipt with several defects reports all of them.
    rate = receipt.get("tool_call_pass_rate")
    if isinstance(rate, (int, float)) and not isinstance(rate, bool) and rate < min_tool_pass:
        errors.append(f"tool_call_pass_rate {rate} < required {min_tool_pass}")
    tps = receipt.get("decode_tok_s")
    if isinstance(tps, (int, float)) and not isinstance(tps, bool) and tps < min_decode_tok_s:
        errors.append(f"decode_tok_s {tps} < required {min_decode_tok_s}")
    tc = receipt.get("tool_calls")
    errors += tool_errors(tc, rate)

    dec = receipt.get("decode")
    if not isinstance(dec, dict) or not (isinstance(dec.get("n"), int) and dec["n"] >= 1) \
            or len(dec.get("all", [])) != dec.get("n"):
        errors.append("decode must keep every timed round's rate")
    elif isinstance(tps, (int, float)) and dec["n"] % 2 == 1 \
            and abs(sorted(dec["all"])[len(dec["all"]) // 2] - tps) > 1e-3:
        errors.append("decode_tok_s is not the median of the timed rounds")
    ttft = receipt.get("ttft")
    if not isinstance(ttft, dict) or ttft.get("n", 0) != (dec.get("n") if isinstance(dec, dict) else -1):
        errors.append("ttft and decode must cover the same rounds")
    if not isinstance(receipt.get("decode_digest"), str) or len(receipt["decode_digest"]) != 64:
        errors.append("decode_digest must be a sha256 hex digest")
    if not isinstance(receipt.get("cold_start"), dict):
        errors.append("cold_start must be recorded separately")

    prov = receipt.get("provenance")
    if not isinstance(prov, dict) or (prov.get("verified") != "match"
                                     and (trained or not allow_unverified_provenance)):
        errors.append("provenance.verified must be 'match' (loaded binary == wheel RECORD)")
    if not isinstance(prov, dict) or not prov.get("harness_commit"):
        errors.append("provenance.harness_commit is missing")

    env = receipt.get("env")
    # The env block is checked against its declared shape on any host
    # (undeclared keys, wrong value shapes), then the M-series rule and
    # the own-host-name tripwire run on top.
    errors += mdb.validate_env_shape(env)
    if isinstance(env, dict):
        if require_m_series:
            reasons = mdb.is_m_series(env.get("system", ""), env.get("machine", ""),
                                      env.get("chip", ""))
            if reasons:
                errors.append("--require-m-series: " + "; ".join(reasons))
        if not env.get("mlx"):
            errors.append("env.mlx version is missing")

    fixture = receipt.get("fixture")
    if fixture is not None and (not isinstance(fixture, dict)
                                or fixture.get("kind") != "sparse-moe-fixture"
                                or not (fixture.get("experts", 0) >= 2
                                        and fixture.get("top_k", 0) >= 1)):
        errors.append("fixture must be a sparse MoE block with >= 2 experts")
    if min_model_params and not expect_checkpoint:
        errors.append("--min-model-params needs --expect-checkpoint")
    if trained:
        errors += trained_errors(model, tc, env)
    if expect_checkpoint:
        if not isinstance(model, dict):
            errors.append("--expect-checkpoint: the receipt carries no model block")
        else:
            errors += ck.identity_errors(model, min_params=min_model_params)
    blob = json.dumps(receipt, sort_keys=True)
    import socket  # noqa: PLC0415
    host = socket.gethostname()
    if host and host in blob:
        errors.append("receipt carries the host name")
    return errors


def _good_receipt() -> dict[str, Any]:
    """A minimal receipt that satisfies every rule."""
    rates = [100.0, 110.0, 120.0]
    ttfts = [1.0, 2.0, 3.0]
    return {
        "schema": mdb.SCHEMA, "engine": mdb.ENGINE,
        "ttft_ms": 2.0, "decode_tok_s": 110.0, "peak_vram_bytes": 1 << 20,
        "peak_ram_bytes": 2 << 20, "tool_call_pass_rate": 1.0,
        "ttft": {**mdb.summarize(ttfts)}, "decode": {**mdb.summarize(rates)},
        "decode_digest": "0" * 64, "cold_start": {"ttft_ms": 9.0, "decode_tok_s": 50.0},
        "tool_calls": {"passed": 1, "total": 1, "parser": mdb.TOOL_PARSER,
                       "cases": [{"tool": "t", "pass": True, "violations": [],
                                  "decode_tok_s": 90.0}]},
        "provenance": {"verified": "match", "harness_commit": "abc1234"},
        "env": {"platform": "macOS-15.8.3-arm64-arm-64bit", "system": "Darwin",
                "machine": "arm64", "chip": "Apple M1 (Virtual)", "python": "3.11.9",
                "mlx": "0.32.4", "mlx_lm": "0.31.3", "device": "Device(gpu, 0)",
                "load1": 1.5},
        "fixture": {"kind": "sparse-moe-fixture", "experts": 32, "top_k": 4},
    }


def self_test() -> int:
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    kw = dict(require_m_series=True, min_tool_pass=1.0, min_decode_tok_s=0.0)
    check(validate(_good_receipt(), **kw) == [], "good receipt passes")

    def broken(mutate):
        r = _good_receipt()
        mutate(r)
        return validate(r, **kw)

    for key in mdb.REQUIRED_FIELDS:
        errs = broken(lambda r, k=key: r.pop(k))
        check(any(k in e for e in errs for k in [key]), f"missing {key} rejected: {errs}")
    check(any("must be 'match'" in e for e in broken(lambda r: r["provenance"].__setitem__("verified", "unverified"))),
          "unverified provenance rejected")
    check(any("required 1.0" in e for e in broken(lambda r: r.__setitem__("tool_call_pass_rate", 0.75))),
          "low pass rate rejected")
    check(any("disagrees" in e for e in broken(lambda r: r["tool_calls"].__setitem__("passed", 0))),
          "count disagreement rejected")
    check(any("passes with violations" in e for e in broken(lambda r: r["tool_calls"]["cases"][0].__setitem__("violations", ["x"]))),
          "pass with violations rejected")
    check(any("Apple Silicon" in e or "not Apple" in e for e in broken(lambda r: r["env"].__setitem__("chip", "Intel"))),
          "non-M chip rejected under --require-m-series")
    check(broken(lambda r: r["env"].__setitem__("chip", "Intel")) !=
          validate({**_good_receipt(), "env": {**_good_receipt()["env"], "chip": "Intel"}},
                   require_m_series=False, min_tool_pass=1.0, min_decode_tok_s=0.0),
          "without --require-m-series the chip is not gated")
    check(any("not the median" in e for e in broken(lambda r: r.__setitem__("decode_tok_s", 1.0))),
          "decode_tok_s off median rejected")
    check(any("every timed round" in e for e in broken(lambda r: r["decode"].__setitem__("all", []))),
          "dropped rounds rejected")
    check(any("host name" in e for e in broken(lambda r: r["env"].__setitem__("chip", "leak-" + __import__("socket").gethostname()))),
          "host name leak rejected")
    # an undeclared key is rejected on any host, whatever its value
    check(any("undeclared keys ['host']" in e for e in broken(lambda r: r["env"].__setitem__("host", "some-other-machine"))),
          "undeclared env key rejected")
    check(any("undeclared keys" in e for e in broken(lambda r: r["env"].__setitem__("hostname", "x"))),
          "hostname key rejected")
    check(any("must be one of" in e for e in broken(lambda r: r["env"].__setitem__("system", "darwin"))),
          "wrong env.system rejected")
    check(any("version string" in e for e in broken(lambda r: r["env"].__setitem__("mlx", "lab-box"))),
          "non-version env.mlx rejected")
    check(validate("not a dict", **kw) == ["receipt is not a JSON object"], "non-object rejected")

    # checkpoint gating: the model block and the frontier contract
    ident = {"kind": mdb.ck.CHECKPOINT_KIND, "model_type": "qwen3_moe", "layers": 2,
             "experts": 128, "top_k": 8, "hidden": 4096, "moe_intermediate": 1280,
             "vocab": 151936, "n_params": 99_000_000_000, "n_bytes": 1, "shards": 1,
             "banked": True, "banked_modules": 6,
             "expert_bits": [4, 3], "distinct_expert_bits": [3, 4],
             "quantization": {"group_size": 64, "bits": 4, "mode": "affine"}}
    ck_receipt = _good_receipt()
    del ck_receipt["fixture"]
    ck_receipt["model"] = ident
    check(validate(ck_receipt, require_m_series=False, min_tool_pass=1.0,
                   min_decode_tok_s=0.0) == [], "fixture-less receipt passes without --expect-checkpoint")
    frontier = dict(require_m_series=False, min_tool_pass=1.0, min_decode_tok_s=0.0,
                    expect_checkpoint=True, min_model_params=95_000_000_000)
    check(validate(ck_receipt, **frontier) == [], "frontier checkpoint receipt passes")
    bad = dict(ck_receipt)
    bad["model"] = dict(ident, n_params=94_000_000_000)
    check(any("below the required" in e for e in validate(bad, **frontier)),
          "sub-frontier parameter count rejected")
    bad = dict(ck_receipt)
    bad["model"] = dict(ident, expert_bits=[4, 4], distinct_expert_bits=[4])
    check(any("mixed precision" in e for e in validate(bad, **frontier)),
          "uniform expert bit width rejected")
    bad = dict(ck_receipt)
    bad["fixture"] = {"kind": "sparse-moe-fixture", "experts": 32, "top_k": 4}
    check(validate(bad, **frontier) != [], "a fixture block alongside a model block rejected")
    check(validate(_good_receipt(), **frontier) != [],
          "a fixture receipt does not pass --expect-checkpoint")
    check(any("needs --expect-checkpoint" in e
              for e in validate(ck_receipt, require_m_series=False, min_tool_pass=1.0,
                                min_decode_tok_s=0.0, expect_checkpoint=False,
                                min_model_params=95_000_000_000)),
          "--min-model-params alone is rejected")
    # the CPU oracle may emit an unverifiable provenance line, but only
    # when the gate says so
    unverified = _good_receipt()
    unverified["provenance"] = {"verified": "no-record", "harness_commit": "abc1234"}
    kw_np = dict(kw, allow_unverified_provenance=True)
    check(validate(unverified, **kw) != [], "unverified provenance rejected by default")
    check(validate(unverified, **kw_np) == [], "unverified provenance allowed under the flag")
    if failures:
        print("VALIDATOR SELF-TEST FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("validate_receipt self-test: ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--self-test" in argv:
        return self_test()
    ap = argparse.ArgumentParser(prog="validate_receipt", description=__doc__.split("\n\n")[0])
    ap.add_argument("receipt", help="path to a moe-decode-bench JSON receipt")
    ap.add_argument("--require-m-series", action="store_true")
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--expect-trained", action="store_true",
                        help="require unforced greedy calls on the pinned 122B checkpoint")
    source.add_argument("--expect-checkpoint", action="store_true",
                        help="the receipt must record a banked sparse-MoE checkpoint "
                             "with mixed-precision expert quantization (the model block)")
    ap.add_argument("--min-model-params", type=int, default=0,
                    help="with --expect-checkpoint: the declared parameter count "
                         "must be at or above this bar (95000000000 for the frontier)")
    ap.add_argument("--allow-unverified-provenance", action="store_true",
                    help="accept a receipt whose loaded binary could not be checked "
                         "against a wheel RECORD (the upstream CPU oracle); never "
                         "valid for a pinned hardware receipt")
    ap.add_argument("--min-tool-pass", type=float, default=1.0)
    ap.add_argument("--min-decode-tok-s", type=float, default=0.0)
    args = ap.parse_args(argv)
    if not 0.0 <= args.min_tool_pass <= 1.0:
        ap.error("--min-tool-pass must be within [0, 1]")
    if args.min_model_params and not args.expect_checkpoint:
        ap.error("--min-model-params needs --expect-checkpoint")
    path = Path(args.receipt)
    try:
        receipt = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        print(f"REJECTED: cannot read receipt {path}: {exc}", file=sys.stderr)
        return 1
    errors = validate(receipt, require_m_series=args.require_m_series,
                      min_tool_pass=args.min_tool_pass,
                      min_decode_tok_s=args.min_decode_tok_s,
                      expect_checkpoint=args.expect_checkpoint,
                      expect_trained=args.expect_trained,
                      min_model_params=args.min_model_params,
                      allow_unverified_provenance=args.allow_unverified_provenance)
    if errors:
        print(f"REJECTED: {path}", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"accepted: {path} ttft_ms={receipt['ttft_ms']} decode_tok_s={receipt['decode_tok_s']} "
          f"peak_vram_bytes={receipt['peak_vram_bytes']} peak_ram_bytes={receipt['peak_ram_bytes']} "
          f"tool_call_pass_rate={receipt['tool_call_pass_rate']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
