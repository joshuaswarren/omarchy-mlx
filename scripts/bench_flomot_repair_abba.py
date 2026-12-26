#!/usr/bin/env python3
"""Weight-free FloMoT repair ablation of the actual packaged DFlash2 generator.

A deterministic causal target uses small MLX projections. A scripted drafter
controls where proposals fail, so the recoverable and wasted-repair cases are
repeatable. These are mechanism measurements, not checkpoint throughput.

    OMP_NUM_THREADS=1 python -m scripts.bench_flomot_repair_abba --out abba.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import runpy
import statistics
import subprocess
import time
import types
from pathlib import Path

from scripts.mlx_provenance import native_provenance, provenance_line

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "patches/mlx-lm-0.32/mlx-lm-inkling2-dflash2.patch"
VOCAB, WIDTH = 256, 8
PROMPT = [13]


def benchmark(mx, mod, case, tokens, cycles):
    rows = mx.arange(VOCAB)
    weights = (mx.arange(32 * VOCAB).reshape(32, VOCAB) % 19 - 9).astype(mx.float32) / 32
    features = (mx.arange(VOCAB * 32).reshape(VOCAB, 32) % 13 - 6).astype(mx.float32) / 32
    mx.eval(rows, weights, features)

    def peak(prefix):
        return (sum(prefix[-3:]) * 11 + 7 * len(prefix)) % VOCAB

    def project(peaks):
        ids = mx.array(peaks)
        # Dyadic values keep the dot product exactly representable at either
        # verify shape; the two favored tokens give a non-degenerate top-p.
        return ((features[ids] @ weights) * 0.0625
                + mx.where(rows == ids[:, None], 8.0,
                           mx.where(rows == (ids[:, None] + 1) % VOCAB, 7.75, -6.0)))

    def greedy(lp):
        return mx.argmax(lp, axis=-1)

    def top_p(lp):
        order = mx.argsort(-lp, axis=-1)
        ranked = mx.take_along_axis(lp, order, axis=-1)
        mass_before = mx.cumsum(mx.exp(ranked), axis=-1, inclusive=False)
        j = mx.random.categorical(mx.where(mass_before < 0.8, ranked, -float("inf")))
        return mx.take_along_axis(order, j[:, None], axis=-1)[:, 0]

    sampler = top_p if case == "top-p-recoverable" else greedy
    mod._greedy_sampler = greedy
    prefix, oracle, oracle_lps = list(PROMPT), [], []
    mx.random.seed(29)
    for _ in range(tokens):
        raw = project([peak(prefix)])[0]
        lp = raw - mx.logsumexp(raw)
        token = sampler(lp[None])[0].item()
        prefix.append(token)
        oracle.append(token)
        oracle_lps.append(lp)
    serial = mx.stack(oracle_lps).view(mx.uint32)
    mx.eval(serial)

    class KV:
        def __init__(self):
            self.tokens = []

    class Target:
        def __init__(self):
            self.kv = KV()

        def make_cache(self):
            return [self.kv]

        def __call__(self, inputs, *, cache, capture):
            peaks = []
            for token in inputs[0].tolist():
                self.kv.tokens.append(token)
                peaks.append(peak(self.kv.tokens))
            capture["out"] = inputs[:, :, None]
            return project(peaks)[None]

    def rewind(cache, n):
        if n:
            del cache[0].tokens[-n:]

    # The generator is real; its MLX target and draft weights are not loaded.
    # The dedicated parity test separately exercises the actual MTP rewind.
    mod._rewind_kv_cache = rewind

    def leg(repair):
        target, counters = Target(), {}

        def draft(anchor, taps, cache, *unused, proposal_count):
            cursor = len(target.kv.tokens)
            proposals = oracle[cursor:cursor + proposal_count]
            faults = (1, 2) if case == "greedy-dead-suffix" else (1,)
            return mx.array([(x + 37) % VOCAB if i in faults else x
                             for i, x in enumerate(proposals)])

        drafter = types.SimpleNamespace(
            block_size=WIDTH, target_layer_ids=(), draft_vocab=None,
            make_cache=list, observe=lambda *_: None, draft_block=draft,
        )
        prompt = mx.array(PROMPT)
        mx.random.seed(29)
        start = time.perf_counter_ns()
        stream = list(mod.dflash2_generate_step(
            prompt, target, drafter, sampler=sampler, max_tokens=tokens,
            block_size=WIDTH, gate=False, internal_repair=repair, repair_stats=counters,
        ))
        mx.eval([lp for _, lp, _ in stream])
        elapsed = (time.perf_counter_ns() - start) / 1e9
        if ([t for t, _, _ in stream] != oracle
                or not mx.array_equal(mx.stack([lp for _, lp, _ in stream]).view(mx.uint32), serial).item()):
            raise RuntimeError("DFlash2 diverged from target-only tokens or reported logprobs")
        attempts = counters.get("repair_attempts", 0)
        return {
            **counters, "tokens": tokens, "wall_s": elapsed,
            "mean_acceptance": counters["accepted_drafts"] / counters["proposals"],
            "repair_hit_rate": counters["repair_hits"] / attempts if attempts else None,
            "tokens_per_s": tokens / elapsed,
            "proposal_step_ms": 1_000 * elapsed / counters["proposals"],
        }

    for arm in (False, True):
        leg(arm)  # warm identical fixture and verify before timing cycles
    pairs = []
    for _ in range(cycles):
        a1, b1, b2, a2 = (leg(arm) for arm in (False, True, True, False))
        pairs.append({"off": [a1, a2], "on": [b1, b2]})
    summaries = {}
    for arm in ("off", "on"):
        legs = [leg for pair in pairs for leg in pair[arm]]
        summaries[arm] = {
            key: statistics.median(r[key] for r in legs if r[key] is not None)
            if any(r[key] is not None for r in legs) else None
            for key in ("mean_acceptance", "repair_attempts", "repair_hit_rate", "tokens_per_s",
                        "proposal_step_ms", "verify_passes", "recovered_drafts")
        }
    return {"workload": case, "bit_parity_with_target_only": True, "arms": summaries,
            "paired_tok_s_ratio": statistics.median(
                sum(r["wall_s"] for r in p["off"]) / sum(r["wall_s"] for r in p["on"])
                for p in pairs), "abba": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cycles", type=int, default=7)
    parser.add_argument("--tokens", type=int, default=96)
    args = parser.parse_args()
    if args.tokens < WIDTH or args.cycles < 1:
        parser.error("require at least one full verify block and one ABBA cycle")

    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    provenance = native_provenance(upstream_cpu=platform.system() == "Linux")
    print(provenance_line(provenance), flush=True)
    if provenance["verified"] != "match":
        raise RuntimeError("loaded MLX runtime does not match its wheel RECORD")
    # Reuse the contract test's import fixture; only target/drafter and cache
    # are synthetic here. It operates on the same patch applied by serve.
    fixtures = runpy.run_path(str(ROOT / "tests/test_inkling2_dflash2_patch.py"))
    text = fixtures["_extract_added_file"](PATCH)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    committed = subprocess.check_output(["git", "show", f"{commit}:{PATCH.relative_to(ROOT)}"], cwd=ROOT)
    if committed != PATCH.read_bytes():
        raise RuntimeError("commit the production patch before collecting evidence")
    report = {
        "scope": "actual packaged DFlash2 generator with weight-free causal target and scripted drafter",
        "device": str(mx.default_device()), "arch": platform.machine(), "runtime": provenance,
        "production_commit": commit, "patch_sha256": hashlib.sha256(committed).hexdigest(),
        "fixture_tokens": args.tokens, "cycles": args.cycles, "proposal_width": WIDTH - 1,
        "cases": [],
    }
    with fixtures["_stubbed_dflash2"](text) as mod:
        mod.mx = mx
        for case in ("greedy-recoverable", "greedy-dead-suffix", "top-p-recoverable"):
            result = benchmark(mx, mod, case, args.tokens, args.cycles)
            report["cases"].append(result)
            print(case, json.dumps(result["arms"]), flush=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
