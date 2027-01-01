#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""CI gate and validator for G51 Aurora Vulkan Q4 gather before-receipts.

Stdlib-only. Verifies that a committed G51 Q4 gather before-receipt directory
is complete, cryptographically pinned (SHA256SUMS), provenance-verified,
internally consistent (medians re-derived from raw per-rep timings),
numerically sound, dispatched the real GatherQmmQ4* Vulkan kernel, and passed
the post-run Vulkan device reopen check.

Subcommands:
  validate <receipt_dir> [--allow-synthetic]
  compare  <candidate_json> --ref <before_receipt_json> [--max-regression-pct 5]

Exit codes:
  0  valid / within regression budget
  2  missing or unreadable receipt
  3  malformed receipt, bad SHA256SUMS, provenance/trace/reopen/median mismatch
  4  performance regression beyond --max-regression-pct

Offline self-test and negative-control matrix:
  python3 scripts/ci/g51_q4_gather_receipt.py --self-test --negative-controls
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

SCHEMA = "omarchy-mlx/g51-q4-gather-before-receipt.v1"
EXIT_OK = 0
EXIT_MISSING = 2
EXIT_MALFORMED = 3
EXIT_REGRESSION = 4

REQUIRED_FILES = ("receipt.json", "dispatch-trace.txt", "README.md", "SHA256SUMS")


def _pos_finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _nonneg_finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def verify_sha256sums(receipt_dir: Path) -> list[str]:
    sums_path = receipt_dir / "SHA256SUMS"
    if not sums_path.is_file():
        return ["missing SHA256SUMS"]
    errors: list[str] = []
    listed: dict[str, str] = {}
    for lineno, raw in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != 64:
            errors.append(f"SHA256SUMS:{lineno}: malformed entry")
            continue
        digest, name = parts[0].lower(), parts[1]
        listed[name] = digest

    actual_files = sorted(
        p.name for p in receipt_dir.iterdir()
        if p.is_file() and p.name != "SHA256SUMS"
    )
    for name in actual_files:
        if name not in listed:
            errors.append(f"SHA256SUMS: missing file {name}")
    for name, expected in sorted(listed.items()):
        target = receipt_dir / name
        if not target.is_file():
            errors.append(f"SHA256SUMS: listed file missing on disk: {name}")
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            errors.append(f"SHA256SUMS: digest mismatch for {name}")
    return errors


def validate_receipt_data(
    data: dict[str, Any], *, allow_synthetic: bool = False
) -> list[str]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["receipt.json root must be an object"]

    if data.get("schema") != SCHEMA:
        errors.append(f"unexpected schema: {data.get('schema')!r}")
    if data.get("goal_id") != "G51":
        errors.append(f"unexpected goal_id: {data.get('goal_id')!r}")
    if data.get("role") != "before":
        errors.append(f"unexpected role: {data.get('role')!r}")

    kind = data.get("data_kind")
    if kind == "synthetic_self_test":
        if not allow_synthetic:
            errors.append("synthetic_self_test receipt refused without --allow-synthetic")
    elif kind != "hardware":
        errors.append(f"unexpected data_kind: {kind!r}")

    prov = data.get("provenance")
    if not isinstance(prov, dict) or prov.get("verified") != "match":
        errors.append("provenance.verified must be 'match'")

    dev = data.get("device")
    if not isinstance(dev, dict):
        errors.append("missing device object")
    else:
        dev_name = str(dev.get("device_name", ""))
        if "apple m" not in dev_name.lower():
            errors.append(f"device_name is not an Apple M-series target: {dev_name!r}")
        drv = f"{dev.get('driver_name', '')} {dev.get('driver_info', '')}".lower()
        if "borealis" not in drv and "honeykrisp" not in drv:
            errors.append(f"driver is not Aurora Borealis/Honeykrisp: {drv!r}")

    runs = data.get("runs")
    if not isinstance(runs, list) or len(runs) < 3:
        errors.append("runs must contain at least 3 replicates")
    else:
        tps_vals: list[float] = []
        digests: set[str] = set()
        for idx, row in enumerate(runs, 1):
            if not isinstance(row, dict):
                errors.append(f"runs[{idx}] is not an object")
                continue
            tps = row.get("tokens_per_sec")
            elapsed = row.get("elapsed_s")
            tokens = row.get("tokens")
            if not _pos_finite(tps):
                errors.append(f"runs[{idx}].tokens_per_sec must be positive finite: {tps!r}")
            else:
                tps_vals.append(float(tps))
            if not _pos_finite(elapsed) or not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 1:
                errors.append(f"runs[{idx}] invalid tokens/elapsed_s")
            elif _pos_finite(tps):
                expected_tps = tokens / float(elapsed)
                if abs(expected_tps - float(tps)) / expected_tps > 1e-3:
                    errors.append(f"runs[{idx}].tokens_per_sec disagrees with tokens/elapsed_s")
            dig = row.get("output_sha256")
            if not isinstance(dig, str) or len(dig) != 64:
                errors.append(f"runs[{idx}].output_sha256 must be 64-hex")
            else:
                digests.add(dig)

        summ = data.get("summary")
        if not isinstance(summ, dict):
            errors.append("missing summary object")
        else:
            claimed = summ.get("tokens_per_sec_median")
            if not _pos_finite(claimed):
                errors.append(f"summary.tokens_per_sec_median invalid: {claimed!r}")
            elif tps_vals:
                recomputed = statistics.median(tps_vals)
                if abs(recomputed - float(claimed)) > 1e-2:
                    errors.append(
                        f"summary.tokens_per_sec_median ({claimed}) disagrees with "
                        f"recomputed median ({recomputed:.4f})"
                    )
        if len(digests) != 1:
            errors.append(f"replicate output_sha256 digests diverged ({len(digests)} distinct)")

    projs = data.get("projections")
    if not isinstance(projs, dict):
        errors.append("missing projections object")
    else:
        for pname in ("gate_up", "down"):
            p = projs.get(pname)
            if not isinstance(p, dict):
                errors.append(f"missing projections.{pname}")
                continue
            samples = p.get("samples_us")
            lat = p.get("latency_us")
            if not isinstance(samples, list) or len(samples) < 3 or not all(_pos_finite(v) for v in samples):
                errors.append(f"projections.{pname}.samples_us invalid")
            elif not isinstance(lat, dict) or not _pos_finite(lat.get("median")):
                errors.append(f"projections.{pname}.latency_us.median invalid")
            else:
                recomp = statistics.median(samples)
                if abs(recomp - float(lat["median"])) > 1e-2:
                    errors.append(
                        f"projections.{pname}.latency_us.median ({lat['median']}) "
                        f"disagrees with recomputed ({recomp:.4f})"
                    )

    num = data.get("numerics")
    if not isinstance(num, dict):
        errors.append("missing numerics object")
    else:
        if num.get("bit_exact_across_reps") is not True:
            errors.append("numerics.bit_exact_across_reps must be true")
        diff = num.get("max_abs_diff")
        if not _nonneg_finite(diff) or float(diff) >= 1e-1:
            errors.append(f"numerics.max_abs_diff out of bounds: {diff!r}")

    dt_info = data.get("dispatch_trace")
    if not isinstance(dt_info, dict):
        errors.append("missing dispatch_trace object")
    else:
        cnt = dt_info.get("q4_gather_dispatches")
        kernels = dt_info.get("q4_gather_kernels")
        if not isinstance(cnt, int) or isinstance(cnt, bool) or cnt < 2:
            errors.append(f"dispatch_trace.q4_gather_dispatches must be >= 2: {cnt!r}")
        if not isinstance(kernels, dict) or not kernels:
            errors.append("dispatch_trace.q4_gather_kernels must be non-empty")
        elif not all("gatherqmm" in k.lower() and "q4" in k.lower() for k in kernels):
            errors.append(f"unexpected non-Q4-gather kernel in trace: {list(kernels)}")

    reopen = data.get("reopen")
    if not isinstance(reopen, dict) or reopen.get("ok") is not True:
        errors.append("reopen.ok must be true")

    return errors


def cmd_validate(receipt_dir: Path, allow_synthetic: bool) -> int:
    if not receipt_dir.is_dir():
        sys.stderr.write(f"g51_q4_gather_receipt: directory missing: {receipt_dir}\n")
        return EXIT_MISSING
    for name in REQUIRED_FILES:
        if not (receipt_dir / name).is_file():
            sys.stderr.write(f"g51_q4_gather_receipt: missing required file: {name}\n")
            return EXIT_MISSING

    errors = verify_sha256sums(receipt_dir)
    try:
        data = json.loads((receipt_dir / "receipt.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"g51_q4_gather_receipt: unreadable receipt.json: {exc}\n")
        return EXIT_MALFORMED

    errors.extend(validate_receipt_data(data, allow_synthetic=allow_synthetic))
    if errors:
        for err in errors:
            sys.stderr.write(f"g51_q4_gather_receipt: FAIL: {err}\n")
        return EXIT_MALFORMED

    dev = data["device"]["device_name"]
    tps = data["summary"]["tokens_per_sec_median"]
    kernels = ",".join(sorted(data["dispatch_trace"]["q4_gather_kernels"]))
    print(f"g51_q4_gather_receipt: OK ({dev}, {tps:.2f} tokens/sec, kernels={kernels})")
    return EXIT_OK


def cmd_compare(candidate: Path, ref: Path, max_regression_pct: float,
                allow_synthetic: bool) -> int:
    for label, path in (("candidate", candidate), ("ref", ref)):
        if not path.is_file():
            sys.stderr.write(f"g51_q4_gather_receipt: missing {label}: {path}\n")
            return EXIT_MISSING
    try:
        cand_data = json.loads(candidate.read_text(encoding="utf-8"))
        ref_data = json.loads(ref.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"g51_q4_gather_receipt: bad JSON: {exc}\n")
        return EXIT_MALFORMED

    for label, payload in (("candidate", cand_data), ("ref", ref_data)):
        errs = validate_receipt_data(payload, allow_synthetic=allow_synthetic)
        if errs:
            sys.stderr.write(f"g51_q4_gather_receipt: {label} invalid: {errs[0]}\n")
            return EXIT_MALFORMED

    ref_tps = float(ref_data["summary"]["tokens_per_sec_median"])
    cand_tps = float(cand_data["summary"]["tokens_per_sec_median"])
    delta_pct = 100.0 * (cand_tps - ref_tps) / ref_tps
    print(
        f"g51_q4_gather_receipt: compare ref={ref_tps:.2f} tok/s "
        f"candidate={cand_tps:.2f} tok/s ({delta_pct:+.2f}%)"
    )
    if delta_pct < -abs(max_regression_pct):
        sys.stderr.write(
            f"g51_q4_gather_receipt: REGRESSION {delta_pct:+.2f}% exceeds "
            f"-{abs(max_regression_pct):.2f}% floor\n"
        )
        return EXIT_REGRESSION
    return EXIT_OK


def make_synthetic_receipt(receipt_dir: Path, *, tps: list[float] | None = None,
                           overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    tps = tps or [200.0, 202.0, 204.0]
    digest = "a" * 64
    runs = [
        {"rep": i + 1, "tokens": 64, "elapsed_s": round(64.0 / v, 6),
         "tokens_per_sec": v, "output_sha256": digest}
        for i, v in enumerate(tps)
    ]
    data: dict[str, Any] = {
        "schema": SCHEMA,
        "goal_id": "G51",
        "role": "before",
        "data_kind": "synthetic_self_test",
        "tool": "scripts/bench_q4_gather.py",
        "generated_at": "2027-01-01T00:00:00+00:00",
        "source_commit": "0" * 40,
        "command": "python3 scripts/bench_q4_gather.py",
        "device": {
            "device_name": "Apple M5 Max (G17C B1)",
            "driver_name": "Borealis",
            "driver_info": "Mesa 27.0.0-devel (git-0000000000), Borealis",
            "api_version": "1.4.370",
            "vendor_id": "0x10005",
            "device_id": "0x6050",
            "mlx_device": "Device(gpu, 0)",
        },
        "provenance": {"verified": "match", "summary_line": "provenance: synthetic"},
        "runs": runs,
        "summary": {"tokens_per_sec_median": round(statistics.median(tps), 4)},
        "projections": {
            "gate_up": {"samples_us": [25.0, 26.0, 27.0], "latency_us": {"median": 26.0}},
            "down": {"samples_us": [28.0, 29.0, 30.0], "latency_us": {"median": 29.0}},
        },
        "numerics": {"bit_exact_across_reps": True, "max_abs_diff": 0.0005},
        "dispatch_trace": {
            "q4_gather_dispatches": 2,
            "q4_gather_kernels": {"GatherQmmQ4W2R4S8BF16": {"gate_up": 1, "down": 1}},
        },
        "reopen": {"ok": True, "device": "Device(gpu, 0)"},
    }
    if overrides:
        data.update(overrides)
    receipt_dir.mkdir(parents=True, exist_ok=True)
    (receipt_dir / "receipt.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (receipt_dir / "dispatch-trace.txt").write_text(
        "[rtmod] DISPATCH kernel=984 count=4096 gx=128 gy=1 gz=1  # GatherQmmQ4W2R4S8BF16\n",
        encoding="utf-8",
    )
    (receipt_dir / "README.md").write_text("# Synthetic G51 Q4 gather receipt\n", encoding="utf-8")
    entries = []
    for p in sorted(receipt_dir.iterdir()):
        if p.name != "SHA256SUMS" and p.is_file():
            entries.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
    (receipt_dir / "SHA256SUMS").write_text("".join(entries), encoding="utf-8")
    return data


def run_self_test(*, negative_controls: bool = False) -> None:
    script = Path(__file__).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        good = root / "good"
        make_synthetic_receipt(good)
        assert cmd_validate(good, allow_synthetic=True) == EXIT_OK
        assert cmd_compare(good / "receipt.json", good / "receipt.json", 5.0,
                           allow_synthetic=True) == EXIT_OK

        if negative_controls:
            cases: list[tuple[str, list[str], int]] = []
            # 1. Missing directory -> exit 2
            cases.append(("missing_dir", ["validate", str(root / "nope")], EXIT_MISSING))
            # 2. Synthetic refused without flag -> exit 3
            cases.append(("synthetic_refused", ["validate", str(good)], EXIT_MALFORMED))
            # 3. Tampered SHA256SUMS -> exit 3
            bad_sha = root / "bad_sha"
            make_synthetic_receipt(bad_sha)
            (bad_sha / "README.md").write_text("# tampered\n", encoding="utf-8")
            cases.append(("bad_sha", ["validate", "--allow-synthetic", str(bad_sha)], EXIT_MALFORMED))
            # 4. Tampered median -> exit 3
            bad_med = root / "bad_med"
            make_synthetic_receipt(bad_med, overrides={"summary": {"tokens_per_sec_median": 999.0}})
            cases.append(("bad_median", ["validate", "--allow-synthetic", str(bad_med)], EXIT_MALFORMED))
            # 5. Missing Q4 gather dispatch -> exit 3
            bad_trace = root / "bad_trace"
            make_synthetic_receipt(bad_trace, overrides={"dispatch_trace": {
                "q4_gather_dispatches": 0, "q4_gather_kernels": {}}})
            cases.append(("bad_trace", ["validate", "--allow-synthetic", str(bad_trace)], EXIT_MALFORMED))
            # 6. Failed reopen -> exit 3
            bad_reopen = root / "bad_reopen"
            make_synthetic_receipt(bad_reopen, overrides={"reopen": {"ok": False}})
            cases.append(("bad_reopen", ["validate", "--allow-synthetic", str(bad_reopen)], EXIT_MALFORMED))
            # 7. Regression -> exit 4
            slow = root / "slow"
            make_synthetic_receipt(slow, tps=[150.0, 151.0, 152.0])
            cases.append(("regression", [
                "compare", "--allow-synthetic", str(slow / "receipt.json"),
                "--ref", str(good / "receipt.json"), "--max-regression-pct", "5",
            ], EXIT_REGRESSION))

            for label, cli_args, expected_rc in cases:
                proc = subprocess.run(
                    [sys.executable, str(script), *cli_args],
                    capture_output=True, text=True, check=False,
                )
                assert proc.returncode == expected_rc, (
                    f"negative control {label}: expected {expected_rc}, got {proc.returncode}\n"
                    f"stdout={proc.stdout}\nstderr={proc.stderr}"
                )
    print(f"g51_q4_gather_receipt self-test: ok (negative_controls={negative_controls})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--negative-controls", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    v = sub.add_parser("validate")
    v.add_argument("receipt_dir", type=Path)
    v.add_argument("--allow-synthetic", action="store_true")

    c = sub.add_parser("compare")
    c.add_argument("candidate", type=Path)
    c.add_argument("--ref", type=Path, required=True)
    c.add_argument("--max-regression-pct", type=float, default=5.0)
    c.add_argument("--allow-synthetic", action="store_true")

    args = ap.parse_args(argv)
    if args.self_test or args.negative_controls:
        run_self_test(negative_controls=args.negative_controls)
        return EXIT_OK
    if args.cmd == "validate":
        return cmd_validate(args.receipt_dir, allow_synthetic=args.allow_synthetic)
    if args.cmd == "compare":
        return cmd_compare(args.candidate, args.ref, args.max_regression_pct,
                           allow_synthetic=args.allow_synthetic)
    ap.print_help()
    return EXIT_MALFORMED


if __name__ == "__main__":
    raise SystemExit(main())
