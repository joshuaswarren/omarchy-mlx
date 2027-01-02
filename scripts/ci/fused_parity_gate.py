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
  run    runs the lavapipe cases within the supplied budget. Lavapipe uses
         1024-bit vectors so it reports 32-lane subgroups, but llvmpipe
         still executes compute at most 16 lanes wide: a 128-wide workgroup
         runs as eight 16-lane subgroups, so a kernel must fold
         gl_NumSubgroups partials, not a fixed four. FP32 cooperative matrix
         cases run separately on physical G14C and require a pinned receipt.
         Every case must pass assertions without skipping, and its timeline
         must show every kernel named by the gate. A gate may also
         name kernels_admission entries: {kernel: base} pairs where
         kernel is required in the step timeline iff the run dispatched
         base - i.e. the runner provably admitted that tile class.

  A gate that has never been deliberately broken is unverified, so both
  commands take --negative-control. It feeds the gate a known-bad input and
  requires a rejection, prints gate_caught: true|false per break, and exits 1
  on any false.
    check --negative-control  breaks copies of the real table five ways: a
                               fused kernel without a gate, a gate naming a
                               kernel that is not a ComputeKernel, a gate
                               naming a case that does not exist, a tolerance
                               without its reason and receipt, and a grown
                               unverified list.
    run --negative-control    [GATE ...] flips the low mantissa bit of the
                               fused output after the kernel ran
                               (overlay/tests/omarchy/parity_negative_control.h)
                               in each bit-exact FP16 gate: an FP16 kernel,
                               a bit-exact case and no declared tolerance.
                               That bit is a step below one bit of the FP16
                               value. The case must fail at an assertion once
                               its timeline shows the kernel dispatched. A
                               pass, a skip, a crash or a timeout is not a
                               catch.

Usage:
  binaries  prints the test binaries the runner's gates execute, so a build
            target list is read from the table and not copied from it.

Usage:
  fused_parity_gate.py check [--negative-control]
  fused_parity_gate.py run --build .work/build [--budget 90] [--negative-control [GATE ...]]
  fused_parity_gate.py binaries
Exit: 0 pass, 1 gate failure, 2 usage error.
"""
import argparse
import copy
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
LAVAPIPE_RUNNER = "lavapipe"
G14C_RUNNER = "g14c-fp32-coopmat"
G14C_DEVICE = "Apple M2 Max (G14C B1)"
FP16_KERNEL = re.compile(r"(?<!B)F16")  # an FP16 kernel; a BF16 name carries the leading B
BIT_EXACT_CASE = re.compile(r"bit-exact|bitwise", re.IGNORECASE)
NEGATIVE_CONTROL_ENV = "MLX_OMARCHY_PARITY_NEGATIVE_CONTROL"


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


def runner_gates(table, runner):
    return {gid: gate for gid, gate in table["gates"].items()
            if gate.get("runner", LAVAPIPE_RUNNER) == runner}


def gate_kernels(gate):
    """Every kernel a gate names: the ones it requires, and the ones it requires once their base tile dispatched."""
    admitted = gate.get("kernels_admission", {})
    return gate.get("kernels", []) + (list(admitted) if isinstance(admitted, dict) else [])


def fp16_bit_parity_gates(table, runner):
    """The gates a planted FP16 break must fail: an FP16 kernel (required, or admitted with its base tile), a
    bit-exact differential case and no declared tolerance, among the cases this runner executes."""
    tolerances = table["tolerances"]
    return {gid: gate for gid, gate in runner_gates(table, runner).items()
            if any(FP16_KERNEL.search(k) for k in gate_kernels(gate))
            and not set(gate_kernels(gate)) & set(tolerances)
            and BIT_EXACT_CASE.search(gate["case"])}


def binaries(table, runner):
    """Each test binary the runner's gates execute, once."""
    return sorted({g["binary"] for g in runner_gates(table, runner).values()})


def gate_env(runner):
    """The environment every gate case runs in."""
    env = dict(os.environ)
    if runner == LAVAPIPE_RUNNER:
        env["MLX_OMARCHY_ALLOW_NON_APPLE"] = "1"
        env.setdefault("LP_NATIVE_VECTOR_WIDTH", LAVAPIPE_VECTOR_BITS)
    return env


def g14c_receipt_error(gate, root):
    path = gate.get("receipt")
    sources = gate.get("sources")
    if not isinstance(path, str) or not Path(path).parts or Path(path).parts[0] != "receipts":
        return "a G14C receipt under receipts/ is required"
    if not isinstance(sources, list) or not sources or not all(isinstance(p, str) for p in sources):
        return "G14C source files are required"
    root = Path(root).resolve()
    try:
        receipt = (root / path).resolve()
        paths = {p: (root / p).resolve() for p in sources}
        if not receipt.is_relative_to(root / "receipts") or not all(p.is_relative_to(root) for p in paths.values()):
            return "G14C receipt and sources must be inside the repository"
        proof = json.loads(receipt.read_text())
        digests = {key: hashlib.sha256(file.read_bytes()).hexdigest() for key, file in paths.items()}
    except (OSError, ValueError) as err:
        return f"G14C receipt {path}: {err}"
    if not isinstance(proof, dict) or proof.get("device") != G14C_DEVICE or proof.get("case") != gate.get("case"):
        return f"G14C receipt {path}: wrong device or test case"
    assertions = proof.get("assertions_passed")
    if proof.get("exit_status") != 0 or proof.get("test_cases_passed") != 1 or type(assertions) is not int or assertions < 1:
        return f"G14C receipt {path}: expected one passing case with assertions and exit status 0"
    dispatched = proof.get("dispatched_kernels")
    if not isinstance(dispatched, list) or not all(isinstance(k, str) for k in dispatched) or not set(
            gate.get("kernels", [])).issubset(dispatched):
        return f"G14C receipt {path}: dispatched kernels do not cover the gate"
    if proof.get("source_sha256") != digests:
        return f"G14C receipt {path}: source digest mismatch"
    return None


def check(table, kernels, cases, root, *, verify_g14c=True):
    """Every rule the table must satisfy; returns the error messages."""
    errors = []
    fused = {k for k in kernels if re.search(table["fused_kernel_pattern"], k)}
    gates = table["gates"]
    covered = {}
    for gid, gate in gates.items():
        for key in ("binary", "case"):
            if not gate.get(key):
                errors.append("gate %s: missing %s" % (gid, key))
        if not gate.get("kernels") and not gate.get("kernels_admission"):
            errors.append("gate %s: missing kernels" % gid)
        adm = gate.get("kernels_admission", {})
        if not isinstance(adm, dict):
            errors.append("gate %s: kernels_admission must be a {kernel: base} map" % gid)
        else:
            for k, base in adm.items():
                if base not in kernels:
                    errors.append(
                        "gate %s: kernels_admission %s conditions on %s, which is not a ComputeKernel"
                        % (gid, k, base))
        if gate.get("case") and gate["case"] not in cases:
            errors.append("gate %s: no TEST_CASE named %r in overlay/tests/omarchy" % (gid, gate["case"]))
        runner = gate.get("runner", LAVAPIPE_RUNNER)
        if runner not in (LAVAPIPE_RUNNER, G14C_RUNNER):
            errors.append(f"gate {gid}: unknown runner {runner!r}")
        elif runner == G14C_RUNNER and verify_g14c and (error := g14c_receipt_error(gate, root)):
            errors.append(f"gate {gid}: {error}")
        for k in gate_kernels(gate):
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
            value = tol.get(key)
            if not isinstance(value, str) or not value.strip():
                errors.append("tolerance %s: missing %s (a kernel is bitwise exact unless all three are given)" % (
                    k, key))
            elif key == "token_parity_receipt" and not (Path(root) / value).is_file():
                errors.append("tolerance %s: token-parity receipt %s does not exist" % (k, value))
        if k not in covered:
            errors.append("tolerance %s: no gate runs it" % k)
    return errors


def doctest_filter(name):
    """A -tc= value matching exactly `name`: doctest splits filters on commas unless escaped."""
    return name.replace("\\", "\\\\").replace(",", "\\,")


def timeline_kernels(path, kernels):
    """Kernel names recorded in a complete MLX_OMARCHY_STEP_TIMELINE, or None.

    An incomplete trace cannot prove a dispatch was absent. Match the
    producer's snapshot count and sequence and require its final summary.
    Only cmd_record/dispatch counts, not pipeline lookups.
    """
    seen = set()
    records, complete = 0, False
    try:
        with open(path, encoding="utf-8") as f:
            meta = json.loads(f.readline())
            if not isinstance(meta, dict) or meta.get("k") != "meta":
                return None
            written = meta.get("written")
            if type(written) is not int or written < 0:
                return None
            for key in ("dropped", "busy_dropped"):
                value = meta.get(key)
                if type(value) is not int or value != 0:
                    return None

            for line in f:
                event = json.loads(line)
                if complete or not isinstance(event, dict):
                    return None
                if event.get("k") == "summary":
                    if not isinstance(event.get("totals"), list):
                        return None
                    complete = True
                    continue
                sequence = event.get("seq")
                if (event.get("k") != "e" or type(sequence) is not int
                        or sequence != records or records >= written):
                    return None
                records += 1
                kind, sub = event.get("kind"), event.get("sub")
                if not isinstance(kind, str) or not isinstance(sub, str):
                    return None
                if kind == "cmd_record" and sub == "dispatch":
                    d = event.get("d")
                    if type(d) is not int or d < 0:
                        return None
                    if d < len(kernels):
                        seen.add(kernels[d])
    except (OSError, ValueError, RecursionError):
        return None
    return seen if complete and records == written else None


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
    if gate.get("runner") == G14C_RUNNER and f"Hardware device: {G14C_DEVICE}" not in output.splitlines():
        errors.append(f"{gid}: physical {G14C_DEVICE} device not verified")
    if summary is None or summary.groups() != ("1", "1", "0"):
        errors.append("%s: expected exactly one passing test case, got %r" % (
            gid, summary.group(0) if summary else "no doctest summary"))
    if asserts is None or int(asserts.group(1)) == 0 or int(asserts.group(3)) != 0:
        errors.append("%s: no assertions ran or some failed (%s)" % (gid, asserts.group(0) if asserts else "none"))
    if returncode != 0:
        errors.append("%s: exit status %d" % (gid, returncode))
    errors += dispatch_errors(gid, gate, seen)
    return errors


def dispatch_errors(gid, gate, seen):
    """What a run's step timeline fails to prove: no complete timeline, a kernel the gate names that never
    dispatched, or a kernels_admission kernel missing although its base tile dispatched."""
    if seen is None:
        return ["%s: missing or incomplete step timeline, so kernel coverage is unproven" % gid]
    errors = []
    missing = sorted(set(gate.get("kernels", [])) - seen)
    if missing:
        errors.append("%s: the case never dispatched %s" % (gid, ", ".join(missing)))
    adm = gate.get("kernels_admission", {})
    if isinstance(adm, dict):
        for k, base in sorted(adm.items()):
            if base in seen and k not in seen:
                errors.append(
                    "%s: the case dispatched %s, so the runner admits the tile and %s was required but never dispatched"
                    % (gid, base, k))
    return errors


def judge_break(gid, gate, output, returncode, seen):
    """Why a deliberate FP16 break was NOT caught by `gid`, or an empty list. The break counts only
    when the differential case rejected the corrupted output at an assertion: a pass, a skip, a crash, a
    timeout or a run without the kernel dispatch fails for another reason and proves nothing."""
    errors = []
    summary = SUMMARY_RE.search(output)
    asserts = ASSERT_RE.search(output)
    if "Skipping:" in output:
        errors.append("%s: the control run skipped on this device" % gid)
    if summary is None or summary.groups() != ("1", "0", "1"):
        errors.append("%s: the planted break must fail the case, got %r" % (
            gid, summary.group(0) if summary else "no doctest summary"))
    if asserts is None or int(asserts.group(1)) == 0 or int(asserts.group(3)) < 1:
        errors.append("%s: the planted break must fail an assertion (%s)" % (
            gid, asserts.group(0) if asserts else "none"))
    if returncode == 0:
        errors.append("%s: the case passed with a planted FP16 difference (exit status 0)" % gid)
    elif returncode < 0:
        errors.append("%s: the control run died with status %d, which is not a rejected parity break" % (
            gid, returncode))
    errors += dispatch_errors(gid, gate, seen)
    return errors


def run_case_and_read(binary, case, env, timeout, kernels):
    """One case in its own process; (output, exit status, kernels dispatched into a command buffer)."""
    output, returncode, timeline = run_case(binary, case, env, timeout)
    try:
        seen = timeline_kernels(timeline, kernels)
    finally:
        if os.path.exists(timeline):
            os.unlink(timeline)
    return output, returncode, seen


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


def run(table, kernels, build, budget, runner=LAVAPIPE_RUNNER):
    selected = runner_gates(table, runner)
    if not selected:
        return [f"no parity cases for runner {runner}"]
    lines, errors = provenance(build, [g["binary"] for g in selected.values()])
    for line in lines:
        print("fused-parity: " + line)
    if errors:
        return errors
    env = gate_env(runner)
    start = time.monotonic()
    gates = list(selected.items())
    attempted = failed = 0
    for n, (gid, gate) in enumerate(gates):
        binary = Path(build) / "tests/omarchy" / gate["binary"]
        t = time.monotonic()
        left = budget - (t - start) if budget else CASE_TIMEOUT_S
        if left <= 0:
            errors.append("the %.0f s budget ran out before %s and %d more cases" % (budget, gid, len(gates) - n - 1))
            break
        output, rc, seen = run_case_and_read(binary, gate["case"], env, left, kernels)
        attempted += 1
        found = judge(gid, gate, output, rc, seen)
        print("%-34s %5.1f s  %s" % (gid, time.monotonic() - t, "FAIL" if found else "ok"), flush=True)
        if found:
            failed += 1
            print(output[-3000:], file=sys.stderr)
        elif runner == G14C_RUNNER:
            print(output, end="")
            print(f"{gid}: dispatched {', '.join(sorted(seen & set(gate.get('kernels', []))))}")
        errors += found
    wall = time.monotonic() - start
    if budget and wall > budget:
        errors.append("the cases took %.1f s, over the %.0f s budget: speed up or drop the slowest case" % (
            wall, budget))
    if not errors:
        print(f"fused-parity: {len(gates)} {runner} cases, {wall:.1f} s wall")
    else:
        print(f"fused-parity: {runner} cases: {attempted - failed} passed, {failed} failed, "
              f"{len(gates) - attempted} not run, {wall:.1f} s wall")
    return errors


def table_breaks(table, kernels):
    """Deliberately broken copies of `table`: (what broke, the error the gate must raise, the broken table,
    the ComputeKernel names to check it against)."""
    fused_pattern = re.compile(table["fused_kernel_pattern"])
    # Explicit gates can also cover kernels outside the automatic fused
    # inventory (e.g. DeltaProduct). The planted ungated kernel must be
    # in that inventory, regardless of manifest order.
    first, gated = next(
        (gate_id, k)
        for gate_id, gate in table["gates"].items()
        for k in gate_kernels(gate)
        if fused_pattern.search(k)
    )
    ungated = gated + "ControlBreak"  # still matches fused_kernel_pattern, and no gate names it
    renamed = copy.deepcopy(table)
    renamed["gates"][first]["kernels"] = [gated + "Renamed"]
    nocase = copy.deepcopy(table)
    nocase["gates"][first]["case"] = "a case that does not exist"
    unreasoned = copy.deepcopy(table)
    unreasoned["tolerances"][gated] = {"bound": "within 1 ULP", "reason": "",
                                       "token_parity_receipt": "receipts/control-break.md"}
    grown = copy.deepcopy(table)
    grown["unverified"] = sorted(grown["unverified"] + [ungated])
    return [
        ("a fused kernel without a parity gate", "new fused kernel without a parity gate", table, kernels + [ungated]),
        ("a gate naming a kernel that is not a ComputeKernel", "gated but not a ComputeKernel", renamed, kernels),
        ("a gate naming a case that does not exist", "no TEST_CASE named", nocase, kernels),
        ("a tolerance without its reason and receipt", "missing reason", unreasoned, kernels),
        ("the unverified list growing by one kernel", "over the cap", grown, kernels),
    ]


def check_breaks(table, kernels, cases, root, *, verify_g14c=True):
    """Run the static gate over each broken table; returns the breaks it let through."""
    let_through = []
    for what, must_say, broken, enum in table_breaks(table, kernels):
        found = check(broken, enum, cases, root, verify_g14c=verify_g14c)
        caught = any(must_say in e for e in found)
        print("gate_caught: %-5s %s" % ("true" if caught else "false", what), flush=True)
        if not caught:
            let_through.append("negative control: %s was not rejected (%s)" % (what, "; ".join(found) or "no error"))
    return let_through


def run_breaks(table, kernels, build, budget, runner, targets):
    """Run each target's case with the low mantissa bit of the fused output flipped; `judge_break` must report
    nothing."""
    selected = [(gid, table["gates"][gid]) for gid in targets]
    lines, errors = provenance(build, [g["binary"] for _, g in selected])
    for line in lines:
        print("fused-parity: " + line)
    if errors:
        return errors
    env = dict(gate_env(runner), **{NEGATIVE_CONTROL_ENV: "1"})
    start = time.monotonic()
    caught = 0
    for n, (gid, gate) in enumerate(selected):
        binary = Path(build) / "tests/omarchy" / gate["binary"]
        t = time.monotonic()
        left = budget - (t - start) if budget else CASE_TIMEOUT_S
        if left <= 0:
            errors.append("the %.0f s budget ran out before the planted break in %s and %d more cases" % (
                budget, gid, len(selected) - n - 1))
            break
        output, rc, seen = run_case_and_read(binary, gate["case"], env, left, kernels)
        missed = judge_break(gid, gate, output, rc, seen)
        print("%-34s %5.1f s  gate_caught: %s" % (gid, time.monotonic() - t, "false" if missed else "true"),
              flush=True)
        if missed:
            print(output[-3000:], file=sys.stderr)
        else:
            caught += 1
        errors += missed
    print("fused-parity: negative control caught %d of %d planted FP16 breaks" % (caught, len(selected)))
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description="fused-kernel differential parity merge gate")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--negative-control", action="store_true",
                   help="break copies of the table and require the gate to reject each break")
    r = sub.add_parser("run")
    r.add_argument("--build", required=True)
    r.add_argument("--budget", type=float, default=0.0, help="seconds; 0 means no limit")
    r.add_argument("--runner", choices=(LAVAPIPE_RUNNER, G14C_RUNNER), default=LAVAPIPE_RUNNER)
    r.add_argument("--negative-control", action="store_true",
                   help="flip the low mantissa bit of the fused output in each bit-exact FP16 gate and require "
                        "the gate to fail")
    r.add_argument("gates", nargs="*",
                   help="with --negative-control: the gates to break; default every bit-exact FP16 gate")
    b = sub.add_parser("binaries", help="print, space-separated, the test binaries the runner's gates execute")
    b.add_argument("--runner", choices=(LAVAPIPE_RUNNER, G14C_RUNNER), default=LAVAPIPE_RUNNER)
    args = parser.parse_args(argv)
    table = json.loads(TABLE.read_text())
    kernels = kernel_names(ENUM_SOURCE.read_text())
    cases = test_cases(TEST_SOURCES)
    runner = getattr(args, "runner", LAVAPIPE_RUNNER)
    if args.cmd == "binaries":
        print(" ".join(binaries(table, runner)))
        return 0
    control = getattr(args, "negative_control", False)
    if control and args.cmd == "run" and [g for g in args.gates if g not in table["gates"]]:
        parser.error("no gate named %s" % ", ".join(g for g in args.gates if g not in table["gates"]))
    errors = check(table, kernels, cases, ROOT, verify_g14c=runner != G14C_RUNNER)
    if not errors and control:
        if args.cmd == "check":
            errors = check_breaks(table, kernels, cases, ROOT, verify_g14c=runner != G14C_RUNNER)
        else:
            targets = args.gates or list(fp16_bit_parity_gates(table, runner))
            if not targets:
                parser.error("no bit-exact FP16 gate on runner %s to break" % runner)
            errors = run_breaks(table, kernels, args.build, args.budget, runner, targets)
    elif not errors and args.cmd == "run":
        errors = run(table, kernels, args.build, args.budget, runner)
    for e in errors:
        print("fused-parity: " + e, file=sys.stderr)
    if args.cmd == "check" and not errors and not control:
        gated = {k for g in table["gates"].values() for k in g.get("kernels", [])}
        print("fused-parity: %d gated kernels, %d tolerances, %d unverified" % (
            len(gated), len(table["tolerances"]), len(table["unverified"])))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
