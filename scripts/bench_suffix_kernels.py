#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Paired ABBA microbenchmark for the 36 MiB GPU-resident suffix speculator.

Compares two distinct stamped omarchy-mlx builds on real Vulkan GPU across:
  1. SuffixCorpus.ingest() on the full 36 MiB ring+table (L = 128, 512, 2048),
     measuring latency and peak memory delta (buffer donation vs 36 MiB copy).
  2. SuffixSession.propose(7) on the 36 MiB corpus (context N = 512..32768),
     asserting bit-exact (draft, meta) SHA-256 parity across both arms.
"""

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

INGEST_LENS = (128, 512, 2048)
PROPOSE_CONTEXTS = (512, 2048, 8192, 16384, 32768)


def _digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def _make_doc(seed, length):
    # Deterministic agentic-code-like token stream with repeated idioms.
    pattern = [100 + ((seed * 17 + i * 31) % 256) for i in range(64)]
    out = []
    for i in range(length):
        if i % 96 < 32:
            out.append(pattern[i % 32])
        else:
            out.append(1000 + ((seed * 131 + i * 257) % 32000))
    return out


def _worker(a):
    import mlx.core as mx
    from mlx_lm.omarchy_suffix import MAX_DRAFT, SuffixCorpus
    from mlx_provenance import installed_provenance, provenance_line

    prov = installed_provenance()
    line = provenance_line(prov)
    print(line, file=sys.stderr, flush=True)
    stamp = (prov["dist_version"] or "").rsplit("+", 1)[-1]
    if prov["verified"] != "match" or stamp != a.expect[:7]:
        raise SystemExit(f"Expected wheel +{a.expect[:7]}, got {stamp!r}; {prov['mismatch']}")
    if not mx.is_available(mx.gpu):
        raise SystemExit("Suffix kernel benchmark requires a GPU")
    mx.set_default_device(mx.gpu)

    corpus = SuffixCorpus(adaptive=False)
    mx.eval(corpus.ring, corpus.table)
    mx.synchronize()
    assert corpus.nbytes == 36 * 1024 * 1024, corpus.nbytes

    ingest_results = {}
    for doc_len in INGEST_LENS:
        docs = [mx.array(_make_doc(doc_len + i, doc_len), dtype=mx.uint32) for i in range(8)]
        mx.eval(docs)
        mx.synchronize()
        for i in range(a.warmup):
            corpus.ingest(docs[i % len(docs)])
        mx.synchronize()
        mx.clear_cache()
        mx.reset_peak_memory()
        base_active = mx.get_active_memory()
        times_ms = []
        for i in range(a.ingest_iters):
            doc = docs[i % len(docs)]
            t0 = time.perf_counter()
            corpus.ingest(doc)
            mx.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1e3)
        peak_delta_mib = max(0, mx.get_peak_memory() - base_active) / (1024.0 * 1024.0)
        ingest_results[str(doc_len)] = {
            "median_ms": statistics.median(times_ms),
            "p90_ms": sorted(times_ms)[int(0.9 * (len(times_ms) - 1))],
            "peak_delta_mib": round(peak_delta_mib, 3),
        }

    # Seed a deterministic corpus sequence so corpus and local matches both fire.
    seed_seq = _make_doc(777, 1024)
    corpus.ingest(mx.array(seed_seq, dtype=mx.uint32))
    mx.synchronize()

    propose_results = {}
    parity_records = []
    for ctx_len in PROPOSE_CONTEXTS:
        # Place a known 12-token corpus suffix at the tail of the prompt.
        prompt_ids = _make_doc(ctx_len + 13, ctx_len - 12) + seed_seq[200:212]
        prompt = mx.array(prompt_ids, dtype=mx.uint32)
        mx.eval(prompt)
        session = corpus.begin(prompt)
        mx.eval(session.history)
        mx.synchronize()

        for _ in range(a.warmup):
            draft = session.propose(MAX_DRAFT)
            mx.eval(draft)
            mx.synchronize()

        mx.clear_cache()
        mx.reset_peak_memory()
        base_active = mx.get_active_memory()
        times_ms = []
        last_draft = None
        for _ in range(a.propose_iters):
            t0 = time.perf_counter()
            draft = session.propose(MAX_DRAFT)
            mx.eval(draft)
            mx.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1e3)
            last_draft = draft
        peak_delta_mib = max(0, mx.get_peak_memory() - base_active) / (1024.0 * 1024.0)
        parity_records.append({
            "ctx": ctx_len,
            "source": int(session.source),
            "match": int(session.match),
            "draft": [int(x) for x in last_draft.tolist()],
        })
        propose_results[str(ctx_len)] = {
            "median_ms": statistics.median(times_ms),
            "p90_ms": sorted(times_ms)[int(0.9 * (len(times_ms) - 1))],
            "peak_delta_mib": round(peak_delta_mib, 3),
            "source": int(session.source),
            "match": int(session.match),
            "draft_len": int(last_draft.size),
        }

    info = mx.device_info()
    return {
        "provenance": line,
        "stamp": stamp,
        "device": info.get("device_name"),
        "corpus_bytes": corpus.nbytes,
        "native_suffix": hasattr(mx.fast, "suffix_propose") and hasattr(mx.fast, "suffix_ingest"),
        "output_sha256": _digest(parity_records),
        "ingest": ingest_results,
        "propose": propose_results,
    }


def _run(a):
    arms = {"A": (a.a_python, a.a_commit), "B": (a.b_python, a.b_commit)}
    for arm, (py, commit) in arms.items():
        if not py or not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
            raise SystemExit(f"Arm {arm} requires an interpreter path and 40-char commit")
    if a.a_commit[:7] == a.b_commit[:7]:
        raise SystemExit("A and B must use distinct stamped builds")

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    legs = []
    for tag in "ABBA" * a.reps:
        py, commit = arms[tag]
        res = subprocess.run(
            [str(py), str(Path(__file__).resolve()), "--worker",
             "--expect", commit, "--warmup", str(a.warmup),
             "--ingest-iters", str(a.ingest_iters),
             "--propose-iters", str(a.propose_iters)],
            env=env, capture_output=True, text=True, timeout=600, check=False,
        )
        if res.returncode:
            raise SystemExit(f"Arm {tag} failed:\n{res.stderr[-2000:]}")
        leg = json.loads(res.stdout.splitlines()[-1])
        if leg["stamp"] != commit[:7]:
            raise SystemExit(f"Arm {tag} stamp mismatch: {leg['stamp']} != {commit[:7]}")
        if legs and any(leg[k] != legs[0][k] for k in ("device", "output_sha256")):
            raise SystemExit(f"Arm {tag} parity/device mismatch vs leg 0")
        print(f"{tag}: {leg['provenance']}", file=sys.stderr, flush=True)
        legs.append(dict(leg, arm=tag))

    def summarize(section, keys):
        out = {}
        for key in keys:
            k = str(key)
            ratios, a_ms, b_ms, a_mem, b_mem = [], [], [], [], []
            for first, second in zip(legs[::2], legs[1::2]):
                base, cand = (first, second) if first["arm"] == "A" else (second, first)
                bm = base[section][k]["median_ms"]
                cm = cand[section][k]["median_ms"]
                ratios.append(bm / cm)
                a_ms.append(bm)
                b_ms.append(cm)
                a_mem.append(base[section][k]["peak_delta_mib"])
                b_mem.append(cand[section][k]["peak_delta_mib"])
            out[k] = {
                "a_median_ms": round(statistics.median(a_ms), 4),
                "b_median_ms": round(statistics.median(b_ms), 4),
                "paired_speedups": [round(r, 3) for r in ratios],
                "median_speedup": round(statistics.median(ratios), 3),
                "a_peak_delta_mib": round(statistics.median(a_mem), 3),
                "b_peak_delta_mib": round(statistics.median(b_mem), 3),
            }
        return out

    return {
        "a_commit": a.a_commit,
        "b_commit": a.b_commit,
        "device": legs[0]["device"],
        "output_sha256": legs[0]["output_sha256"],
        "reps": a.reps,
        "ingest": summarize("ingest", INGEST_LENS),
        "propose": summarize("propose", PROPOSE_CONTEXTS),
        "legs": legs,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a-python", type=Path)
    p.add_argument("--a-commit")
    p.add_argument("--b-python", type=Path)
    p.add_argument("--b-commit")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--ingest-iters", type=int, default=30)
    p.add_argument("--propose-iters", type=int, default=30)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--expect", help=argparse.SUPPRESS)
    args = p.parse_args()
    print(json.dumps(_worker(args) if args.worker else _run(args), allow_nan=False))


if __name__ == "__main__":
    main()
