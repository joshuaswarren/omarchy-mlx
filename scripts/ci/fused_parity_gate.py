#!/usr/bin/env python3
"""fused_parity_gate: the fused-kernel differential parity merge gate.

The table overlay/tests/omarchy/fused_parity.json names every fused
ComputeKernel (enum names matching its fused_kernel_pattern) and the
differential doctest cases that compare it against the unfused or composed
path. A kernel is exact (bitwise against its reference) unless the table
declares a tolerance for it, and a tolerance needs a stated reduction-order
reason and an existing token-parity receipt. docs/parity-contract.md
section 8 has the rules.

  check  static, no GPU, about a second: every fused kernel is gated or in
         the shrinking unverified list, every gate case exists, every
         tolerance carries its bound, reason and receipt.
  run    runs every gate case on software Vulkan, on each backend PR, under
         a 60 s budget. Lavapipe runs with 1024-bit vectors so it exposes
         the 32-lane subgroups the Apple kernels need; at its default 8 lanes
         those kernels decline and a fused-vs-unfused case passes by comparing
         the unfused path with itself. A case passes only when it ran exactly
         one test case with assertions, skipped nothing, and its step timeline
         shows every kernel the table credits it with.

Usage:
  fused_parity_gate.py check
  fused_parity_gate.py run --build .work/build [--budget 60]
Exit: 0 pass, 1 gate failure, 2 usage error.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "overlay/tests/omarchy/fused_parity.json"
ENUM_SOURCE = ROOT / "overlay/mlx/backend/omarchy/compute.h"
TEST_SOURCES = ROOT / "overlay/tests/omarchy"
LAVAPIPE_VECTOR_BITS = "1024"  # llvmpipe subgroup size = vector bits / 32
CASE_TIMEOUT_S = 120.0  # per case when run has no budget
CASE_RE = re.compile(r'TEST_CASE\("((?:[^"\\]|\\.)*)"')
SUMMARY_RE = re.compile(r"test cases:\s*(\d+)\s*\|\s*(\d+) passed\s*\|\s*(\d+) failed")
ASSERT_RE = re.compile(r"assertions:\s*(\d+)\s*\|\s*(\d+) passed\s*\|\s*(\d+) failed")


def kernel_names(source):
    """ComputeKernel enum members in declaration order; the index is the enum value (the enum has no initializers)."""
    body = re.search(r"enum class ComputeKernel\b[^{]*\{(.*?)\n\};", source, re.S)
    if body is None:
        raise ValueError("enum class ComputeKernel not found")
    lines = (re.sub(r"//.*", "", line).strip() for line in body.group(1).splitlines())
    names = [line.rstrip(",") for line in lines if line]
    bad = [n for n in names if not re.fullmatch(r"[A-Za-z_]\w*", n)]
    if bad:
        raise ValueError("ComputeKernel members the gate cannot index: %s" % bad[:3])
    return names


def test_cases(test_dir):
    cases = set()
    for path in Path(test_dir).glob("*.cpp"):
        cases.update(m.group(1).replace('\\"', '"') for m in CASE_RE.finditer(path.read_text(errors="replace")))
    return cases


def check(table, kernels, cases, root):
    """Every rule the table must satisfy; returns the error messages."""
    errors = []
    fused = {k for k in kernels if re.search(table["fused_kernel_pattern"], k)}
    gates = table["gates"]
    covered = {}
    for gid, gate in gates.items():
        for key in ("binary", "case", "kernels"):
            if not gate.get(key):
                errors.append("gate %s: missing %s" % (gid, key))
        if gate.get("case") and gate["case"] not in cases:
            errors.append("gate %s: no TEST_CASE named %r in overlay/tests/omarchy" % (gid, gate["case"]))
        for k in gate.get("kernels", []):
            covered.setdefault(k, []).append(gid)
    for k in sorted(set(covered) - set(kernels)):
        errors.append("%s: gated but not a ComputeKernel (renamed or removed)" % k)
    unverified = table["unverified"]
    if unverified != sorted(set(unverified)):
        errors.append("unverified: keep it sorted and free of duplicates")
    for k in sorted(set(unverified) - fused):
        errors.append("%s: listed unverified but not a fused ComputeKernel; delete the line" % k)
    for k in sorted(set(unverified) & set(covered)):
        errors.append("%s: gated by %s, so delete it from unverified" % (k, ", ".join(covered[k])))
    for k in sorted(fused - set(covered) - set(unverified)):
        errors.append("%s: new fused kernel without a parity gate; add a differential case and a gates entry" % k)
    cap = table["unverified_cap"]
    if len(unverified) > cap:
        errors.append("unverified lists %d kernels, over the cap of %d: gate the new kernel instead" % (
            len(unverified), cap))
    elif len(unverified) < cap:
        errors.append("unverified shrank to %d: lower unverified_cap from %d to %d" % (len(unverified), cap,
                                                                                       len(unverified)))
    for k, tol in table["tolerances"].items():
        for key in ("bound", "reason", "token_parity_receipt"):
            if not str(tol.get(key, "")).strip():
                errors.append("tolerance %s: missing %s (a kernel is bitwise exact unless all three are given)" % (
                    k, key))
        receipt = tol.get("token_parity_receipt")
        if receipt and not (Path(root) / receipt).is_file():
            errors.append("tolerance %s: token-parity receipt %s does not exist" % (k, receipt))
        if k not in covered:
            errors.append("tolerance %s: no gate runs it" % k)
    return errors


def doctest_filter(name):
    """A -tc= value matching exactly `name`: doctest splits filters on commas unless escaped."""
    return name.replace("\\", "\\\\").replace(",", "\\,")


def timeline_kernels(path, kernels):
    """Kernel names the run recorded into a command buffer, from an MLX_OMARCHY_STEP_TIMELINE file; None when
    events were dropped. A cmd_record/dispatch event carries the ComputeKernel index in d. Pipeline lookups do not
    count: a creation probe looks a pipeline up and can still fall back without dispatching it."""
    seen = set()
    with open(path) as f:
        meta = json.loads(f.readline())
        if meta.get("dropped") or meta.get("busy_dropped"):
            return None
        for line in f:
            event = json.loads(line)
            if event.get("kind") == "cmd_record" and event.get("sub") == "dispatch":
                d = event.get("d", -1)
                if 0 <= d < len(kernels):
                    seen.add(kernels[d])
    return seen


def run_case(binary, case, env, timeout):
    """One doctest case in its own process: (output, exit status, step-timeline path); a case still running after
    `timeout` seconds is killed and reported with exit status -9."""
    fd, timeline = tempfile.mkstemp(suffix=".ndjson", prefix="fused-parity-")
    os.close(fd)
    os.unlink(timeline)
    env = dict(env, MLX_OMARCHY_STEP_TIMELINE=timeline)
    try:
        proc = subprocess.run([str(binary), "-tc=" + doctest_filter(case)], env=env, capture_output=True, text=True,
                              timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return "[killed after %.0f s]" % timeout, -9, timeline
    return proc.stdout + proc.stderr, proc.returncode, timeline


def judge(gid, gate, output, returncode, seen):
    """Why one gate run fails, or an empty list."""
    errors = []
    summary = SUMMARY_RE.search(output)
    asserts = ASSERT_RE.search(output)
    if "Skipping:" in output:
        errors.append("%s: the case skipped on this device" % gid)
    if summary is None or summary.groups() != ("1", "1", "0"):
        errors.append("%s: expected exactly one passing test case, got %r" % (
            gid, summary.group(0) if summary else "no doctest summary"))
    if asserts is None or int(asserts.group(1)) == 0 or int(asserts.group(3)) != 0:
        errors.append("%s: no assertions ran or some failed (%s)" % (gid, asserts.group(0) if asserts else "none"))
    if returncode != 0:
        errors.append("%s: exit status %d" % (gid, returncode))
    if seen is None:
        errors.append("%s: the step timeline dropped events, so kernel coverage is unproven" % gid)
    else:
        missing = sorted(set(gate["kernels"]) - seen)
        if missing:
            errors.append("%s: the case never dispatched %s" % (gid, ", ".join(missing)))
    return errors


def provenance(build, binaries, root=ROOT):
    """(lines to print, errors) for the build the gate is about to run. The timeline names kernels by this checkout's
    ComputeKernel order, so the build must have compiled the same compute.h, and every binary must postdate it."""
    lines, errors = [], []
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, check=False)
    lines.append("harness %s%s" % (head.stdout.strip() or "unknown", " (dirty)" if dirty.stdout.strip() else ""))
    cache = Path(build) / "CMakeCache.txt"
    source = None
    if cache.is_file():
        m = re.search(r"^CMAKE_HOME_DIRECTORY:INTERNAL=(.*)$", cache.read_text(errors="replace"), re.M)
        source = Path(m.group(1)) if m else None
    built_enum = source / "mlx/backend/omarchy/compute.h" if source else None
    if built_enum is None or not built_enum.is_file():
        return lines, ["build %s: no CMakeCache source tree with mlx/backend/omarchy/compute.h" % build]
    want = hashlib.sha256(ENUM_SOURCE.read_bytes()).hexdigest()
    got = hashlib.sha256(built_enum.read_bytes()).hexdigest()
    lines.append("build %s from %s, compute.h %s" % (build, source, got[:12]))
    if want != got:
        errors.append("the build compiled compute.h %s, this checkout has %s: rerun scripts/prepare-mlx.sh and rebuild"
                      % (got[:12], want[:12]))
    for b in sorted(set(binaries)):
        path = Path(build) / "tests/omarchy" / b
        if not path.is_file():
            errors.append("%s: not built in %s" % (b, build))
            continue
        lines.append("%s sha256 %s" % (b, hashlib.sha256(path.read_bytes()).hexdigest()[:12]))
        if path.stat().st_mtime < built_enum.stat().st_mtime:
            errors.append("%s is older than the compute.h it must index: rebuild it" % b)
    return lines, errors


def run(table, kernels, build, budget):
    lines, errors = provenance(build, [g["binary"] for g in table["gates"].values()])
    for line in lines:
        print("fused-parity: " + line)
    if errors:
        return errors
    env = dict(os.environ, MLX_OMARCHY_ALLOW_NON_APPLE="1")
    env.setdefault("LP_NATIVE_VECTOR_WIDTH", LAVAPIPE_VECTOR_BITS)
    start = time.monotonic()
    gates = list(table["gates"].items())
    for n, (gid, gate) in enumerate(gates):
        binary = Path(build) / "tests/omarchy" / gate["binary"]
        t = time.monotonic()
        left = budget - (t - start) if budget else CASE_TIMEOUT_S
        if left <= 0:
            errors.append("the %.0f s budget ran out before %s and %d more cases" % (budget, gid, len(gates) - n - 1))
            break
        output, rc, timeline = run_case(binary, gate["case"], env, left)
        try:
            seen = timeline_kernels(timeline, kernels) if os.path.exists(timeline) else set()
        finally:
            if os.path.exists(timeline):
                os.unlink(timeline)
        found = judge(gid, gate, output, rc, seen)
        print("%-34s %5.1f s  %s" % (gid, time.monotonic() - t, "FAIL" if found else "ok"), flush=True)
        if found:
            print(output[-3000:], file=sys.stderr)
        errors += found
    wall = time.monotonic() - start
    print("fused-parity: %d cases, %.1f s wall" % (len(table["gates"]), wall))
    if budget and wall > budget:
        errors.append("the cases took %.1f s, over the %.0f s budget: speed up or drop the slowest case" % (
            wall, budget))
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description="fused-kernel differential parity merge gate")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    r = sub.add_parser("run")
    r.add_argument("--build", required=True)
    r.add_argument("--budget", type=float, default=0.0, help="seconds; 0 means no limit")
    args = parser.parse_args(argv)
    table = json.loads(TABLE.read_text())
    kernels = kernel_names(ENUM_SOURCE.read_text())
    errors = check(table, kernels, test_cases(TEST_SOURCES), ROOT)
    if not errors and args.cmd == "run":
        errors = run(table, kernels, args.build, args.budget)
    for e in errors:
        print("fused-parity: " + e, file=sys.stderr)
    if args.cmd == "check" and not errors:
        gated = {k for g in table["gates"].values() for k in g["kernels"]}
        print("fused-parity: %d gated kernels, %d tolerances, %d unverified" % (
            len(gated), len(table["tolerances"]), len(table["unverified"])))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
