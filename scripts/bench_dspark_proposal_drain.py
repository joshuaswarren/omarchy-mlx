#!/usr/bin/env python3
"""ABBA timing of Ergo DSpark's production proposal-ID handoff.

Both arms drain the same already-drafted IDs and evaluate the returned MLX
array. This measures that part of the decode loop, not head execution or
end-to-end tokens/s. The baseline is loaded verbatim from the named commit;
the candidate is the committed checkout. No model weights are needed.

    python scripts/bench_dspark_proposal_drain.py --base <git-ref> \
        --cycles 9 --reps 2048 --output proposal-drain.json
"""

import argparse
import hashlib
import importlib.util
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

from mlx_provenance import native_provenance, provenance_line

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "serve/mlx_omarchy_ergo/mtp.py"
ANCHOR = 71
VOCAB = 131_072


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def load_baseline(source, commit):
    name = f"_dspark_proposal_drain_baseline_{commit[:12]}"
    with tempfile.TemporaryDirectory(prefix="dspark-proposal-base-") as tmp:
        path = Path(tmp) / "mtp.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module.ErgoMTPDraft


class Target:
    class Inner:
        pipeline_size = 1
        pipeline_rank = 0
        embed_tokens = None

        def __init__(self):
            self._mtp_capture = []

    def __init__(self):
        self.model = self.Inner()
        self.lm_head = None


def bench_case(mx, baseline_cls, candidate_cls, count, cycles, reps):
    # These IDs include a capped-out row; the existing peaked-logit contract
    # still maps it to 0. Use identical blocks and anchors in both arms.
    proposals = tuple(range(100, 100 + count - 1)) + (VOCAB,)
    expected = [*proposals[:-1], 0]
    anchor = mx.array([ANCHOR], mx.uint32)
    mx.eval(anchor)
    target = Target()  # the production shim holds weak references
    args = types.SimpleNamespace(vocab_size=VOCAB, block_size=count)
    draft_by_arm = {
        "baseline": baseline_cls(None, target, args),
        "host_drain": candidate_cls(None, target, args),
    }

    def handoff(draft):
        draft._pending.extend(proposals)
        draft._served[:] = [ANCHOR]
        return draft.serve_token_ids(anchor, count)

    def verify(draft):
        ids = handoff(draft)
        if (ids.dtype != mx.uint32 or ids.tolist() != expected
                or draft._served != [ANCHOR, *expected] or draft._pending):
            raise RuntimeError("proposal IDs or queue state differ")

    def block(arm, n):
        draft = draft_by_arm[arm]
        start = time.perf_counter_ns()
        for _ in range(n):
            mx.eval(handoff(draft))
        return (time.perf_counter_ns() - start) / (1000 * n)

    order = ("baseline", "host_drain", "host_drain", "baseline")
    for draft in draft_by_arm.values():
        verify(draft)
    for arm in order:
        block(arm, 128)

    pairs = []
    for _ in range(cycles):
        a1, b1, b2, a2 = [block(arm, reps) for arm in order]
        pairs.append({"baseline_us": [a1, a2], "host_drain_us": [b1, b2]})
    for draft in draft_by_arm.values():
        verify(draft)

    return {
        "proposals_per_handoff": count,
        "baseline_median_us": statistics.median(v for p in pairs for v in p["baseline_us"]),
        "host_drain_median_us": statistics.median(v for p in pairs for v in p["host_drain_us"]),
        "paired_median_speedup": statistics.median(
            sum(p["baseline_us"]) / sum(p["host_drain_us"]) for p in pairs
        ),
        "proposal_and_queue_parity": True,
        "abba": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="commit with the original serve_token_ids")
    parser.add_argument("--cycles", type=int, default=9)
    parser.add_argument("--reps", type=int, default=2048)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.cycles < 1 or args.reps < 1:
        parser.error("cycles and reps must be positive")

    import mlx.core as mx

    sys.path.insert(0, str(ROOT / "serve"))
    from mlx_omarchy_ergo.mtp import ErgoMTPDraft

    mx.set_default_device(mx.cpu)
    provenance = native_provenance(upstream_cpu=True)
    print(provenance_line(provenance), flush=True)
    if provenance["verified"] != "match":
        raise RuntimeError("expected a verified upstream MLX CPU wheel")

    base_commit = git("rev-parse", f"{args.base}^{{commit}}").decode().strip()
    candidate_commit = git("rev-parse", "HEAD").decode().strip()
    baseline_src = git("show", f"{base_commit}:{SOURCE}")
    candidate_src = git("show", f"{candidate_commit}:{SOURCE}")
    if candidate_src != (ROOT / SOURCE).read_bytes() or candidate_src == baseline_src:
        raise RuntimeError("expected distinct committed baseline and candidate implementations")
    baseline_cls = load_baseline(baseline_src, base_commit)

    report = {
        "benchmark": "ergo-dspark-proposal-drain",
        "scope": "already-drafted proposal ID handoff with real MLX array evaluation",
        "device": "cpu",
        "arch": platform.machine(),
        "python": platform.python_version(),
        "baseline_commit": base_commit,
        "candidate_commit": candidate_commit,
        "baseline_source_sha256": hashlib.sha256(baseline_src).hexdigest(),
        "candidate_source_sha256": hashlib.sha256(candidate_src).hexdigest(),
        "runtime": provenance,
        "cycles_per_case": args.cycles,
        "handoffs_per_leg": args.reps,
        "cases": [
            bench_case(mx, baseline_cls, ErgoMTPDraft, count, args.cycles, args.reps)
            for count in (1, 4, 8, 16)
        ],
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in report["cases"]:
        print(f"{row['proposals_per_handoff']:2d} IDs: {row['baseline_median_us']:.2f} -> "
              f"{row['host_drain_median_us']:.2f} us; {row['paired_median_speedup']:.2f}x ABBA")


if __name__ == "__main__":
    main()
