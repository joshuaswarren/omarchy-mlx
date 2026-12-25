#!/usr/bin/env python3
"""quant_dispatch_parity: Metal/Vulkan quantization kernel dispatch parity gate.

The table overlay/tests/omarchy/quant_dispatch_parity.json has one row per
served weight format (affine Q4, affine Q8, dense BF16), weight layout and
row class. Each row pairs the dispatch class the pinned Metal backend picks
for that operand class (decode: one row; prefill: many rows) with the
ComputeKernel family the Omarchy backend must dispatch for the same
operands. docs/parity-contract.md section 10 has the rules.

  check  static, no GPU, a few seconds.
         - the rows are exactly the table's matrix: no format, layout or
           row class can drop out of the gate without a diff;
         - every require/forbid regex names a declared ComputeKernel, every
           require matches a kernel of the row's dispatch class, and a
           kernel satisfying each row is referenced by the backend;
         - affine rows forbid ^Matmul and dense rows forbid ^Qmm, so a
           quantized matmul can never become a dequantize-then-matmul pair
           and a dense matmul can never become a quantized kernel;
         - the affine admission sets the Omarchy gate accepts (bits, group
           size) equal the table's sets.
         With the prepared upstream tree (.work/mlx after
         scripts/prepare-mlx.sh) the Metal side is re-derived from the
         pinned sources: the route order in dispatch_qmm_t, the M >= 4 /
         K < 1024 ladder in QuantizedMatmul::eval_gpu, the gemv /
         steel_matmul split in Matmul::eval_gpu and the affine admission
         sets in ops.cpp. Without the tree the Metal side is reported as
         unverified and every other rule still runs.
         - every known_gaps entry names a row, records its dispatch with
           regexes that name declared kernels, and carries a date and a
           note; the list never exceeds known_gaps_cap.
  run    runs every row as its own doctest case in its own process and reads
         the dispatch from the MLX_OMARCHY_STEP_TIMELINE file: exactly one
         passing case with assertions and no skip, a dispatched kernel that
         satisfies the row's require list, no dispatched kernel matching its
         forbid list, and every pinned kernel dispatched when the row pins
         any. A row in known_gaps is a measured Metal/Vulkan divergence: the
         run accepts exactly the recorded failure (a dispatch gap: the case
         passes and the recorded dequantize-then-matmul composition ran; a
         numerics gap: the case fails the bf16 bound and the recorded kernel
         ran) and reports it as a known gap. A gap row that passes outright
         fails the run, so the list only shrinks. The run refuses under
         MLX_OMARCHY_CAPS_SIM: the gate records the real dispatch.

Usage:
  quant_dispatch_parity.py check [--prepared DIR]
  quant_dispatch_parity.py run --build .work/build [--budget S]
Exit: 0 pass, 1 gate failure, 2 usage error.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fused_parity_gate import (  # noqa: E402
    ASSERT_RE,
    LAVAPIPE_VECTOR_BITS,
    SUMMARY_RE,
    kernel_names,
    run_case,
    timeline_kernels,
)

TABLE = ROOT / "overlay/tests/omarchy/quant_dispatch_parity.json"
PREPARED = ROOT / ".work/mlx"
SOURCE_SUFFIXES = (".cpp", ".h")
CASE_TIMEOUT_S = 120.0  # per case when run has no budget
# A quantized matmul never becomes a dense matmul after dequantization, and a
# dense matmul never becomes a quantized kernel.
MUST_FORBID = {"affine": "^Matmul", "dense": "^Qmm"}
GAP_KINDS = ("dispatch", "numerics")
NUMERICS_GAP_BOUND = re.compile(
    r"^(?:[^\n]*/)?test_quant_dispatch_parity\.cpp:\d+:[ \t]+ERROR:[ \t]+"
    r"CHECK\([ \t]*max_diff[ \t]*<=[ \t]*bound[ \t]*\) is NOT correct![ \t]*$", re.M,
)
# The enum declaration itself is not a use of a kernel.
ENUM_FILE = "compute.h"


def read(path):
    return Path(path).read_text(errors="replace")


BRACES = re.compile(r"[{}]")


def function_body(text, name):
    """Body of `void <name>(...) { ... }` by brace matching; None when absent."""
    m = re.search(r"\bvoid\s+" + re.escape(name) + r"\s*\(", text)
    if not m:
        return None
    start = text.find("{", m.end())
    if start < 0:
        return None
    depth = 0
    for brace in BRACES.finditer(text, start):
        depth += 1 if brace.group() == "{" else -1
        if depth == 0:
            return text[start:brace.start()]
    return None


def backend_text(directory, skip=()):
    """Concatenated top-level sources of the Omarchy backend, minus `skip` file names."""
    parts = []
    for path in sorted(Path(directory).iterdir()):
        if path.is_file() and path.suffix in SOURCE_SUFFIXES and path.name not in skip:
            parts.append(read(path))
    return "\n".join(parts)


IDENTIFIERS = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def identifiers_in(uses):
    """Every identifier the backend names outside the enum declaration."""
    return set(IDENTIFIERS.findall(uses))


def admission_chains(text, subject):
    """Every `subject != N && subject != M ...` chain in `text`, as sets of ints."""
    chains = []
    atom = re.escape(subject) + r"\s*!=\s*(\d+)"
    for m in re.finditer(r"(?:" + atom + r"\s*&&\s*)+" + atom, text):
        chains.append({int(v) for v in re.findall(r"!=\s*(\d+)", m.group(0))})
    return chains


def widest_chain(text, subject):
    chains = admission_chains(text, subject)
    return max(chains, key=len) if chains else None


def row_key(row):
    return (row["kind"], row.get("bits"), row.get("group_size"), row["transpose"],
            row["m_class"], row["dtype"])


def expected_keys(matrix):
    keys = set()
    for dtype in matrix["dtypes"]:
        for m_class in matrix["m_classes"]:
            if matrix["dense"]:
                keys.add(("dense", None, None, True, m_class, dtype))
                keys.add(("dense", None, None, False, m_class, dtype))
            for bits in matrix["affine_bits"]:
                for group in matrix["transposed_group_sizes"]:
                    keys.add(("affine", bits, group, True, m_class, dtype))
                for group in matrix["non_transposed_group_sizes"]:
                    keys.add(("affine", bits, group, False, m_class, dtype))
    return keys


def class_members(kernels, classes, name):
    return [k for k in kernels if any(k.startswith(p) for p in classes[name]["prefixes"])]


def check_rows(table, kernels, backend, identifiers):
    """Every table and Vulkan-side rule; returns the error messages."""
    errors = []
    classes = {k: v for k, v in table["classes"].items() if not k.startswith("_")}
    rows = table["rows"]
    keys = [row_key(r) for r in rows]
    ids = [r["id"] for r in rows]
    for key in sorted(set(k for k in keys if keys.count(k) > 1)):
        errors.append("duplicate row for %r" % (key,))
    for rid in sorted(set(i for i in ids if ids.count(i) > 1)):
        errors.append("duplicate row id %s" % rid)
    missing = expected_keys(table["matrix"]) - set(keys)
    for key in sorted(missing, key=str):
        errors.append("no row for %r: every format, layout and row class in the "
                      "matrix needs a row" % (key,))
    for row in rows:
        rid = row["id"]
        if row["metal"]["class"] != row["vulkan"]["class"]:
            errors.append("%s: Metal dispatches %s but the Vulkan expectation is %s"
                          % (rid, row["metal"]["class"], row["vulkan"]["class"]))
        klass = row["vulkan"]["class"]
        if klass not in classes:
            errors.append("%s: unknown dispatch class %s" % (rid, klass))
            continue
        members = class_members(kernels, classes, klass)
        require = row["vulkan"]["require"]
        forbid = row["vulkan"]["forbid"]
        if not require:
            errors.append("%s: no require regex" % rid)
        satisfied = set()
        for pattern in require + forbid:
            hits = [k for k in kernels if re.search(pattern, k)]
            if not hits:
                errors.append("%s: /%s/ names no declared ComputeKernel" % (rid, pattern))
            if pattern in require:
                satisfied.update(hits)
        if require and not (satisfied & set(members)):
            errors.append("%s: no declared %s-class kernel matches %s (class prefixes %s)"
                          % (rid, klass, require, classes[klass]["prefixes"]))
        elif require and not any(name in identifiers for name in satisfied & set(members)):
            errors.append("%s: every %s-class kernel matching %s is declared but never "
                          "named by the backend" % (rid, klass, require))
        must_forbid = MUST_FORBID.get(row["kind"])
        if must_forbid is None:
            errors.append("%s: unknown row kind %r" % (rid, row["kind"]))
        elif must_forbid not in forbid:
            errors.append("%s: a %s row must forbid /%s/" % (rid, row["kind"], must_forbid))
        for name in row["vulkan"].get("pin", []):
            if name not in kernels:
                errors.append("%s: pin %s is not a declared ComputeKernel" % (rid, name))
                continue
            if not any(re.search(p, name) for p in require):
                errors.append("%s: pin %s matches none of the row's require regexes" % (rid, name))
            if name not in identifiers:
                errors.append("%s: pin %s is never named by the backend" % (rid, name))
    return errors


def check_omarchy_admission(table, backend):
    """The affine bits and group-size gate equals the table's admission sets."""
    errors = []
    body = function_body(backend, table["omarchy"]["quantized_eval_function"])
    if body is None:
        return ["%s not found in the Omarchy backend: the affine admission gate "
                "cannot be read" % table["omarchy"]["quantized_eval_function"]]
    for subject, key in (("bits_", "affine_bits"), ("group_size_", "affine_group_sizes")):
        got = widest_chain(body, subject)
        want = set(table["admission"][key])
        if got is None:
            errors.append("no `%s != N && ...` admission chain in %s" % (
                subject, table["omarchy"]["quantized_eval_function"]))
        elif got != want:
            errors.append("Omarchy admits %s %s but the table's %s is %s: one side "
                          "drifted, review the parity table" % (
                              subject, sorted(got), key, sorted(want)))
    return errors


def check_metal(table, prepared):
    """Re-derive the Metal dispatch from the pinned sources; (errors, verified)."""
    lock = (ROOT / table["metal"]["lock"]).read_text(errors="replace")
    commit = re.search(r"^MLX_COMMIT=(\w+)", lock, re.M)
    sources = {}
    for name, relative in table["metal"]["sources"].items():
        path = Path(prepared) / relative
        if not path.is_file():
            return ["prepared tree %s has no %s: run scripts/prepare-mlx.sh" % (prepared, relative)], False
        sources[name] = read(path)
    errors = []
    for section in ("quantized_eval_gpu", "dispatch_qmm_t", "dense_eval_gpu"):
        spec = table["metal"][section]
        body = function_body(sources[spec["source"]], spec["function"])
        if body is None:
            errors.append("Metal %s not found in %s at the pinned source" % (
                spec["function"], table["metal"]["sources"][spec["source"]]))
            continue
        errors += check_ordered(body, spec["ordered"], "Metal %s" % spec["function"])
    spec = table["metal"]["vector_kernel_names"]
    text = sources[spec["source"]]
    for anchor in spec["anchors"]:
        if not re.search(anchor["pattern"], text):
            errors.append("Metal %s: %s (anchor no longer present at the pinned source)" % (
                table["metal"]["sources"][spec["source"]], anchor["what"]))
    ops = sources["ops"]
    for subject, key in (("bits", "affine_bits"), ("group_size", "affine_group_sizes")):
        got = widest_chain(ops, subject)
        want = set(table["admission"][key])
        if got is None:
            errors.append("ops.cpp has no `%s != N && ...` admission chain" % subject)
        elif got != want:
            errors.append("ops.cpp admits %s %s but the table's %s is %s: one side "
                          "drifted, review the parity table" % (
                              subject, sorted(got), key, sorted(want)))
    return errors, True


def check_ordered(body, rules, where):
    """Each rule's pattern matches the body, in table order and after the previous match."""
    errors = []
    pos = 0
    for rule in rules:
        m = re.compile(rule["pattern"]).search(body, pos)
        if not m:
            errors.append("%s: %s (pattern /%s/ has no match after the previous route)"
                          % (where, rule["what"], rule["pattern"]))
            continue
        pos = m.end()
    return errors


def check(table, kernels, backend, uses, prepared=PREPARED, identifiers=None):
    """Every rule; returns (errors, metal_verified). `identifiers` caches identifiers_in(uses)."""
    errors = check_rows(table, kernels, backend, identifiers or identifiers_in(uses))
    errors += check_omarchy_admission(table, backend)
    errors += check_gaps(table, kernels)
    verified = False
    if prepared and Path(prepared).is_dir():
        metal, verified = check_metal(table, prepared)
        errors += metal
    return errors, verified


def check_gaps(table, kernels):
    """Every known_gaps rule; returns the error messages."""
    errors = []
    gaps = table.get("known_gaps", [])
    ids = [r["id"] for r in table["rows"]]
    if len(gaps) > table.get("known_gaps_cap", 0):
        errors.append("%d known gaps over the cap %d: adding a gap means raising "
                      "known_gaps_cap in the same diff" % (len(gaps), table["known_gaps_cap"]))
    seen_ids = []
    for gap in gaps:
        gid = gap.get("id")
        if gid not in ids:
            errors.append("known gap %r names no row" % (gid,))
            continue
        seen_ids.append(gid)
        if gap.get("kind") not in GAP_KINDS:
            errors.append("known gap %s: kind must be one of %s" % (gid, sorted(GAP_KINDS)))
        recorded = gap.get("dispatched") or []
        if not recorded:
            errors.append("known gap %s: records no dispatch" % gid)
        for pattern in recorded:
            if not any(re.search(pattern, k) for k in kernels):
                errors.append("known gap %s: /%s/ names no declared ComputeKernel" % (gid, pattern))
        for field in ("since", "note"):
            if not gap.get(field):
                errors.append("known gap %s: missing %s" % (gid, field))
    for gid in sorted(set(i for i in seen_ids if seen_ids.count(i) > 1)):
        errors.append("duplicate known gap %s" % gid)
    return errors


def case_errors(rid, output, returncode):
    """Why the doctest case itself did not pass cleanly, or an empty list."""
    errors = []
    summary = SUMMARY_RE.search(output)
    asserts = ASSERT_RE.search(output)
    if "Skipping:" in output:
        errors.append("%s: the case skipped on this device" % rid)
    if summary is None or summary.groups() != ("1", "1", "0"):
        errors.append("%s: expected exactly one passing test case, got %r" % (
            rid, summary.group(0) if summary else "no doctest summary"))
    if asserts is None or int(asserts.group(1)) == 0 or int(asserts.group(3)) != 0:
        errors.append("%s: no assertions ran or some failed (%s)" % (
            rid, asserts.group(0) if asserts else "none"))
    if returncode != 0:
        errors.append("%s: exit status %d" % (rid, returncode))
    return errors


def dispatch_errors(row, seen):
    """Why the recorded dispatch does not satisfy the row, or an empty list."""
    rid = row["id"]
    errors = []
    wanted = row["vulkan"]["require"]
    if not any(any(re.search(p, k) for p in wanted) for k in seen):
        errors.append("%s: no dispatched kernel matches %s (dispatched: %s)" % (
            rid, wanted, ", ".join(sorted(seen)) or "nothing"))
    banned = [p for p in row["vulkan"]["forbid"] if any(re.search(p, k) for k in seen)]
    if banned:
        errors.append("%s: dispatched a kernel matching the forbidden %s (dispatched: %s)" % (
            rid, banned, ", ".join(sorted(seen))))
    missing = [k for k in row["vulkan"].get("pin", []) if k not in seen]
    if missing:
        errors.append("%s: pinned kernels never dispatched: %s" % (rid, ", ".join(missing)))
    return errors


def judge(row, output, returncode, seen):
    """Why one row's run fails, or an empty list."""
    errors = case_errors(row["id"], output, returncode)
    if seen is None:
        errors.append("%s: missing or incomplete step timeline, so the dispatch is unproven"
                      % row["id"])
        return errors
    return errors + dispatch_errors(row, seen)


def is_recorded_bound_failure(output, returncode):
    """The case ran to completion and the only failed assertion was the bf16 bound."""
    if returncode != 1 or "Skipping:" in output:
        return False
    # Doctest counts cases excluded by -tc in its trailing "skipped" total.
    cases = SUMMARY_RE.search(output)
    if cases is None or cases.groups() != ("1", "0", "1"):
        return False
    assertions = ASSERT_RE.search(output)
    if assertions is None:
        return False
    total, passed, failed = map(int, assertions.groups())
    return (
        failed == 1 and passed > 0 and total == passed + failed
        and len(NUMERICS_GAP_BOUND.findall(output)) == 1
    )


def judge_gap(gap, row, output, returncode, seen):
    """Why a known-gap row's run is not exactly the recorded gap, or an empty list."""
    gid = gap["id"]
    if seen is None:
        return ["%s: missing or incomplete step timeline, so the gap is unproven" % gid]
    errors = []
    unrecorded = [p for p in gap["dispatched"] if not any(re.search(p, k) for k in seen)]
    changed = ("%s: the gap changed: the recorded dispatch %s no longer ran (dispatched: %s)"
               % (gid, unrecorded, ", ".join(sorted(seen))))
    passed_cleanly = not case_errors(gid, output, returncode)
    if gap["kind"] == "dispatch":
        errors += case_errors(gid, output, returncode)
        if not dispatch_errors(row, seen):
            errors.append("%s: the gap closed: the dispatch now satisfies the row; remove "
                          "the known gap" % gid)
        elif unrecorded:
            errors.append(changed)
    else:
        if unrecorded:
            errors.append(changed)
        if passed_cleanly:
            errors.append("%s: the gap closed: the case passes; remove the known gap" % gid)
        elif not is_recorded_bound_failure(output, returncode):
            errors.append("%s: the gap changed: the case fails on something other than the "
                          "recorded numerics bound" % gid)
    return errors


def run(table, kernels, build, budget, runner):
    rows = [r for r in table["rows"] if r.get("runner", table["runner"]) == runner]
    if not rows:
        return ["no parity rows for runner %s" % runner]
    errors = []
    if os.environ.get("MLX_OMARCHY_CAPS_SIM"):
        return ["unset MLX_OMARCHY_CAPS_SIM: the gate records the real dispatch, never a "
                "simulated capability profile"]
    binary = Path(build) / "tests/omarchy" / table["binary"]
    if not binary.is_file():
        return ["%s: not built in %s" % (binary, build)]
    # The timeline names kernels by this checkout's ComputeKernel order, so the
    # build must have compiled the same enum: the prepared tree's copy of the
    # overlay must equal the checkout's compute.h.
    enum = ROOT / table["omarchy"]["enum_source"]
    built_enum = None
    cache = Path(build) / "CMakeCache.txt"
    if cache.is_file():
        m = re.search(r"^CMAKE_HOME_DIRECTORY:INTERNAL=(.*)$", read(cache), re.M)
        if m:
            built_enum = Path(m.group(1)) / table["omarchy"]["prepared_enum_source"]
    if built_enum is None or not built_enum.is_file() or built_enum.read_bytes() != enum.read_bytes():
        errors.append("the build did not compile this checkout's %s: rerun "
                      "scripts/prepare-mlx.sh and rebuild" % enum)
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=False)
    print("quant-dispatch-parity: harness %s, %s sha256 %s" % (
        head.stdout.strip() or "unknown", table["binary"],
        hashlib.sha256(binary.read_bytes()).hexdigest()[:12]))
    if errors:
        return errors
    env = dict(os.environ)
    env["MLX_OMARCHY_ALLOW_NON_APPLE"] = "1"
    if runner == "lavapipe":
        env.setdefault("LP_NATIVE_VECTOR_WIDTH", LAVAPIPE_VECTOR_BITS)
    gaps = {g["id"]: g for g in table.get("known_gaps", [])}
    start = time.monotonic()
    for n, row in enumerate(rows):
        t = time.monotonic()
        left = budget - (t - start) if budget else CASE_TIMEOUT_S
        if left <= 0:
            errors.append("the %.0f s budget ran out before %s and %d more rows" % (
                budget, row["id"], len(rows) - n - 1))
            break
        output, rc, timeline = run_case(binary, row["case"], env, left)
        try:
            seen = timeline_kernels(timeline, kernels)
        finally:
            if os.path.exists(timeline):
                os.unlink(timeline)
        gap = gaps.get(row["id"])
        found = judge_gap(gap, row, output, rc, seen) if gap else judge(row, output, rc, seen)
        status = "FAIL" if found else ("known-gap (%s)" % gap["kind"] if gap else "ok")
        print("%-18s %5.1f s  %s" % (row["id"], time.monotonic() - t, status), flush=True)
        if found:
            print(output[-3000:], file=sys.stderr)
        else:
            shown = gap["dispatched"] if gap else row["vulkan"]["require"]
            print("    dispatched %s" % ", ".join(sorted(
                k for k in seen if any(re.search(p, k) for p in shown))))
        errors += found
    wall = time.monotonic() - start
    print("quant-dispatch-parity: %d %s rows (%d known gaps), %.1f s wall" % (
        len(rows), runner, len(gaps), wall))
    if budget and wall > budget:
        errors.append("the rows took %.1f s, over the %.0f s budget" % (wall, budget))
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description="Metal/Vulkan quantization dispatch parity gate")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--prepared", default=str(PREPARED),
                   help="prepared upstream tree (default .work/mlx); absent = Metal side unverified")
    r = sub.add_parser("run")
    r.add_argument("--build", required=True)
    r.add_argument("--budget", type=float, default=0.0, help="seconds; 0 means no limit")
    r.add_argument("--runner", choices=("lavapipe",), default="lavapipe")
    args = parser.parse_args(argv)
    table = json.loads(TABLE.read_text())
    kernels = kernel_names(read(ROOT / table["omarchy"]["enum_source"]))
    backend = backend_text(ROOT / table["omarchy"]["backend_dir"])
    uses = backend_text(ROOT / table["omarchy"]["backend_dir"], skip=(ENUM_FILE,))
    if args.cmd == "check":
        errors, verified = check(table, kernels, backend, uses, args.prepared)
        for e in errors:
            print("quant-dispatch-parity: " + e, file=sys.stderr)
        if not errors:
            print("quant-dispatch-parity: %d rows, %d known gaps, consistent; Metal side %s" % (
                len(table["rows"]), len(table.get("known_gaps", [])),
                "verified against the prepared tree" if verified else
                "UNVERIFIED (no prepared tree; run scripts/prepare-mlx.sh)"))
        return 1 if errors else 0
    errors, _ = check(table, kernels, backend, uses)
    if not errors:
        errors = run(table, kernels, args.build, args.budget, args.runner)
    for e in errors:
        print("quant-dispatch-parity: " + e, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
