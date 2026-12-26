#!/usr/bin/env python3
"""Time dense-q reads and support-ready verification from the packaged oMLX patch.

Point --omlx-src at a git checkout containing the pinned upstream commit. Both
arms apply their committed packager patch to that same pristine upstream blob.
No model weights, server install, or upstream checkout modifications are needed.
This is a Linux CPU benchmark, not a GPU or end-to-end decode measurement.
"""

import argparse
import ast
import hashlib
import json
import os
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from mlx_provenance import native_provenance, provenance_line

ROOT = Path(__file__).resolve().parents[1]
PIN = "c0b1056b41ebde9422af316cf5038a423eb8f24c"
PATCH = "packaging/omlx-linux/patches/0014-omlx-batch-stochastic-verify.patch"
SOURCE = "omlx/patches/mlx_lm_mtp/batch_generator.py"
FUNCTIONS = ("_q_at_and_sup", "_verify_on_support_batch")
SEED = 947


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd)


def load_packaged_verifier(mx, clean_source, patch):
    with tempfile.TemporaryDirectory(prefix="verify-dense-q-") as tmp:
        path = Path(tmp) / SOURCE
        path.parent.mkdir(parents=True)
        path.write_bytes(clean_source)
        subprocess.run(["git", "apply", f"--include={SOURCE}", "-"],
                       input=patch, cwd=tmp, check=True)
        applied = path.read_bytes()
    tree = ast.parse(applied, filename=SOURCE)
    wanted = ("SparseDraftQ", *FUNCTIONS)
    definitions = [node for node in tree.body if getattr(node, "name", None) in wanted]
    if {node.name for node in definitions} != set(wanted):
        raise RuntimeError("could not find the packaged verifier definitions")
    limits = {"_DENSE_Q_MIN_VOCAB", "_DENSE_Q_MIN_STACK_BYTES"}
    assignments = [
        node for node in tree.body if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id in limits for t in node.targets)
    ]
    ns = {"mx": mx}
    # Execute only the verifier definitions from the pinned git sources.
    module = ast.Module(body=[*assignments, *definitions], type_ignores=[])
    exec(compile(module, SOURCE, "exec"), ns)  # noqa: S102
    return tuple(ns[name] for name in FUNCTIONS), hashlib.sha256(applied).hexdigest()


def check_bits(mx, a, b):
    if (a.shape != b.shape or a.dtype != b.dtype
            or not mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()):
        raise RuntimeError("baseline and candidate are not bit-identical")


def timing(mx, baseline, candidate, cycles, reps):
    def verify():
        mx.random.seed(SEED)
        expected = baseline()
        mx.eval(*expected)
        mx.random.seed(SEED)
        actual = candidate()
        for a, b in zip(actual, expected, strict=True):
            check_bits(mx, a, b)

    def leg(run, n):
        mx.random.seed(SEED)
        start = time.perf_counter_ns()
        for _ in range(n):
            mx.eval(*run())
        return (time.perf_counter_ns() - start) / (1000 * n)

    order = (baseline, candidate, candidate, baseline)
    verify()
    for run in order:
        leg(run, reps)
    rows = []
    for _ in range(cycles):
        a1, b1, b2, a2 = (leg(run, reps) for run in order)
        rows.append({"baseline_us": [a1, a2], "candidate_us": [b1, b2]})
    verify()
    return {
        "baseline_median_us": statistics.median(v for row in rows for v in row["baseline_us"]),
        "candidate_median_us": statistics.median(v for row in rows for v in row["candidate_us"]),
        "paired_median_speedup": statistics.median(
            sum(row["baseline_us"]) / sum(row["candidate_us"]) for row in rows
        ),
        "bit_parity": True,
        "abba": rows,
    }


def bench_case(mx, a, b, batch, depth, vocab, support, cycles, reps):
    mx.random.seed(SEED)
    q = [[mx.random.normal((vocab,)) for _ in range(depth)] for _ in range(batch)]
    q = [[row - mx.logsumexp(row) for row in request] for request in q]
    # Choose unique support ids, and proposals both inside and outside it.
    start = mx.random.randint(0, vocab, (batch, depth + 1, 1))
    ids = (start + 17 * mx.arange(support)) % vocab
    drafts = mx.where(mx.arange(depth) % 2 == 0, ids[:, :depth, 0],
                      mx.random.randint(0, vocab, (batch, depth)))
    target = mx.random.normal(ids.shape)
    logp = target - mx.logsumexp(target, axis=-1, keepdims=True)
    mx.eval(q, ids, drafts, logp)
    selected = ids[:, :depth]
    mx.eval(selected)
    return {
        "batch": batch, "draft_depth": depth, "vocab": vocab, "support": support,
        "dense_stack_output_bytes_in_baseline": 2 * batch * depth * vocab * 4,
        "reads": timing(mx, lambda: a[0](selected, drafts, q),
                        lambda: b[0](selected, drafts, q), cycles, reps),
        "packet": timing(mx, lambda: (a[1](ids, logp, drafts, q),),
                         lambda: (b[1](ids, logp, drafts, q),), cycles, reps),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omlx-src", type=Path, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=7)
    parser.add_argument("--reps", type=int, default=12)
    args = parser.parse_args()
    if min(args.cycles, args.reps) < 1:
        parser.error("cycles and reps must be positive")

    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    runtime = native_provenance(upstream_cpu=True)
    print(provenance_line(runtime), flush=True)
    if runtime["verified"] != "match":
        raise RuntimeError("expected a verified upstream MLX Linux CPU wheel")
    clean_source = git("show", f"{PIN}:{SOURCE}", cwd=args.omlx_src)
    base = git("rev-parse", f"{args.base}^{{commit}}").decode().strip()
    head = git("rev-parse", "HEAD").decode().strip()
    old, old_sha = load_packaged_verifier(mx, clean_source, git("show", f"{base}:{PATCH}"))
    new, new_sha = load_packaged_verifier(mx, clean_source, git("show", f"{head}:{PATCH}"))
    if old_sha == new_sha:
        raise RuntimeError("expected a different committed candidate verifier")
    cpu = next((line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    report = {
        "benchmark": "packaged-omlx-dense-q-verification",
        "scope": "q reads and randomized verify packet after target support selection",
        "upstream_pin": PIN, "baseline_commit": base, "candidate_commit": head,
        "applied_baseline_sha256": old_sha, "applied_candidate_sha256": new_sha,
        "device": "cpu", "cpu": cpu, "arch": platform.machine(),
        "cpu_affinity_count": len(os.sched_getaffinity(0)),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "python": platform.python_version(), "runtime": runtime,
        "seed": SEED, "q_storage": "list of per-step float32 vectors",
        "cycles_per_scope": args.cycles, "iterations_per_leg": args.reps, "cases": [],
    }
    for shape in (
        (1, 4, 131_072, 32), (2, 4, 131_072, 32), (2, 8, 131_072, 32),
        (4, 8, 151_936, 64), (8, 8, 248_320, 512),
    ):
        row = bench_case(mx, old, new, *shape, args.cycles, args.reps)
        report["cases"].append(row)
        for scope in ("reads", "packet"):
            r = row[scope]
            print(f"{shape} {scope}: {r['baseline_median_us']:.1f} -> "
                  f"{r['candidate_median_us']:.1f} us; {r['paired_median_speedup']:.2f}x ABBA",
                  flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
