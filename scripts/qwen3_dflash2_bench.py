#!/usr/bin/env python3
"""Qwen3-8B BF16: DFlash2 + suffix drafting (PromptCopy), plain greedy reference, token-exact.

Standard llama-arch 8B target (e.g. mlx-community/Qwen3-8B-bf16) with a DFlash2
speculator (e.g. RedHatAI/Qwen3-8B-speculator.dflash2). Per round and prompt:
mx.clear_cache(), plain M=1 greedy (stream_generate, temp 0), then every arm:
DFlash2 neural draft and DFlash2 + suffix drafting (prompt_copy=True: the
verified block is the PromptCopy continuation when the committed text repeats
a >= 3-token suffix, else the neural draft). Both gate settings are timed.

tok/s counts tokens from the 4th onward over wall time from the 4th token, so
prefill is excluded. Before timing: M=1 x8 vs one M=8 forward from each
prompt's context (every row must agree on the greedy argmax; the bitwise
logit difference is recorded too, not a defect: batched BF16 GEMM rows are
not bit-identical to single-row decode), and a 32-token warm-up of every
arm. The target must be BF16 (the parity bar); --allow-non-bf16 overrides.
Drafters load with load_dflash2(quant_bits=8, group_size=64). Route pins for
verify-row parity: MLX_OMARCHY_SDPA_SPLIT_ROWS=1 and MLX_OMARCHY_SDPA_ONLINE=0.

Done rules: every drafted run token-identical to plain decode, and every
verify row's greedy argmax equals single-token decode's. The summary reports
the median tok/s speedup per prompt/arm and whether it reaches 2x.

Self-test (no GPU, no mlx): python3 qwen3_dflash2_bench.py --self-test

Exit codes: 0 measured and identical; 1 divergence; 2 bad invocation;
3 target is not BF16.
"""

import argparse
import contextlib
import hashlib
import importlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

SKIP = 4
TARGET_SPEEDUP = 2.0
PROMPTS = {
    "code_algo": "Write a clean, well-documented Python implementation of Dijkstra shortest path algorithm using heapq, including edge cases and time complexity analysis.",
    "math_chat": "Solve step by step: find all real solutions to x^3 - 6x^2 + 11x - 6 = 0, then compute the sum of squares and sum of cubes of the roots.",
    "chat": "Explain the difference between TCP and UDP in clear practical terms with real-world examples.",
    "repeat_code": (
        "Output the following line exactly 20 times, one per line, with no other text:\n"
        "for i in range(64): acc = (acc * 31 + i) & 0xFFFFFFFF\n"
        "for i in range(64): acc = (acc * 31 + i) & 0xFFFFFFFF\n"
        "for i in range(64)"
    ),
}


def emit(out, **row):
    line = json.dumps(row)
    print(line, flush=True)
    if out:
        out.write(line + "\n")
        out.flush()


def sha16(toks):
    return hashlib.sha256(str(toks).encode()).hexdigest()[:16]


def parity(toks, ref):
    """dflash2_generate_step has no EOS stop and stream_generate does, so compare on the plain run's length."""
    diff = next((i for i, (a, b) in enumerate(zip(toks, ref)) if a != b), None)
    if diff is None and len(toks) < len(ref):
        diff = len(toks)
    return diff is None, diff


def arm_name(gate, prompt_copy):
    return f"dflash2+{'suffix' if prompt_copy else 'neural'}/gate={'on' if gate else 'off'}"


def summarize(rows):
    """Median tok/s, drafted count and speedup vs plain per (prompt, arm)."""
    plain = {}
    cells = {}
    for r in rows:
        if r.get("kind") == "plain":
            plain.setdefault(r["prompt"], []).append(r["tok_s"])
        elif r.get("kind") == "draft":
            arm = r.get("arm") or arm_name(r["gate"], r.get("prompt_copy", False))
            cells.setdefault((r["prompt"], arm), []).append(r)
    out = {}
    for prompt, xs in plain.items():
        out[prompt] = {
            "plain": {
                "tok_s_median": round(statistics.median(xs), 2),
                "drafted_median": None,
                "rounds": len(xs),
            }
        }
    for (prompt, arm), rs in sorted(cells.items()):
        pmed = statistics.median(plain.get(prompt, [0.0]))
        med = round(statistics.median(r["tok_s"] for r in rs), 2)
        cell = {
            "tok_s_median": med,
            "drafted_median": statistics.median(r["drafted"] for r in rs),
            "rounds": len(rs),
        }
        if pmed:
            cell["speedup_median"] = round(med / pmed, 3)
            cell["meets_2x"] = med / pmed >= TARGET_SPEEDUP
        if "copied" in rs[0]:
            cell["copied_median"] = statistics.median(r["copied"] for r in rs)
        out.setdefault(prompt, {})[arm] = cell
    return {p: dict(sorted(arms.items())) for p, arms in sorted(out.items())}


def defects(rows):
    return [r for r in rows if r.get("parity") is False or r.get("m1_vs_m8_argmax_diffs") or r.get("bit_diffs")]


def parse_spec(spec):
    """NAME=REPO@REVISION -> (name, repo, revision)."""
    name, _, ref = spec.partition("=")
    repo, _, rev = ref.partition("@")
    if not (name and repo and rev):
        raise ValueError(f"expected NAME=REPO@REVISION, got {spec!r}")
    return name, repo, rev


def self_test():
    assert parity([1, 2, 3], [1, 2, 3]) == (True, None)
    assert parity([1, 2, 9], [1, 2, 3]) == (False, 2)
    assert parity([1, 2, 3, 4], [1, 2, 3]) == (True, None)  # no EOS stop on the draft side
    assert parity([1, 2], [1, 2, 3]) == (False, 2)
    rows = [
        {"kind": "plain", "prompt": "p", "tok_s": 20.0},
        {"kind": "plain", "prompt": "p", "tok_s": 22.0},
        {"kind": "plain", "prompt": "p", "tok_s": 24.0},
        {"kind": "draft", "prompt": "p", "gate": False, "prompt_copy": False, "tok_s": 44.0, "drafted": 120, "parity": True},
        {"kind": "draft", "prompt": "p", "gate": False, "prompt_copy": False, "tok_s": 46.0, "drafted": 122, "parity": True},
        {"kind": "draft", "prompt": "p", "gate": False, "prompt_copy": True, "tok_s": 50.0, "drafted": 140, "copied": 60, "parity": True},
        {"kind": "draft", "prompt": "p", "gate": False, "prompt_copy": True, "tok_s": 54.0, "drafted": 144, "copied": 64, "parity": True},
    ]
    s = summarize(rows)
    assert s["p"]["plain"]["tok_s_median"] == 22.0, s
    neural = s["p"]["dflash2+neural/gate=off"]
    assert neural["tok_s_median"] == 45.0 and neural["drafted_median"] == 121.0, s
    assert neural["speedup_median"] == 2.045 and neural["meets_2x"] is True, neural
    suffix = s["p"]["dflash2+suffix/gate=off"]
    assert suffix["tok_s_median"] == 52.0 and suffix["copied_median"] == 62.0, suffix
    assert suffix["speedup_median"] == 2.364 and suffix["meets_2x"] is True, suffix
    slow = [dict(r, tok_s=30.0) for r in rows if r.get("prompt_copy")]
    slow_summary = summarize(rows[:3] + slow)["p"]["dflash2+suffix/gate=off"]
    assert slow_summary["speedup_median"] == 1.364 and slow_summary["meets_2x"] is False, slow_summary
    assert defects(rows) == []
    assert len(defects(rows + [{"kind": "draft", "parity": False}, {"kind": "row_exact", "m1_vs_m8_argmax_diffs": 2}])) == 2
    assert defects([{"kind": "row_exact", "width": 3, "bit_diffs": 1}])
    # bitwise logit differences between M=1 and M=8 rows are recorded, not a defect
    assert defects([{"kind": "row_exact", "m1_vs_m8_bit_diffs": 9, "m1_vs_m8_argmax_diffs": 0}]) == []
    assert parse_spec("rh=RedHatAI/x@abc") == ("rh", "RedHatAI/x", "abc")
    try:
        parse_spec("rh=RedHatAI/x")
    except ValueError:
        pass
    else:
        raise AssertionError("revision must be required")
    assert arm_name(False, False) == "dflash2+neural/gate=off"
    assert arm_name(True, True) == "dflash2+suffix/gate=on"
    print("self-test: OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", help="REPO@REVISION of the BF16 MLX target")
    ap.add_argument("--drafter", action="append", default=[], help="NAME=REPO@REVISION (repeatable)")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--allow-non-bf16", action="store_true", help="measure a non-BF16 target anyway")
    ap.add_argument("--out", default=None, help="also append JSON lines here")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.target or not args.drafter:
        ap.error("--target and at least one --drafter are required")
    try:
        specs = [parse_spec(s) for s in args.drafter]
        trepo, _, trev = args.target.partition("@")
        if not trev:
            raise ValueError("--target needs REPO@REVISION")
    except ValueError as e:
        ap.error(str(e))
    if args.tokens <= SKIP:
        ap.error(f"--tokens must be greater than {SKIP}")
    with open(args.out, "a", encoding="utf-8") if args.out else contextlib.nullcontext() as out:
        rows = run(args, trepo, trev, specs, out)
    if any(r.get("kind") == "dtype" and not r.get("bf16") for r in rows) and not args.allow_non_bf16:
        return 3
    bad = defects(rows)
    summary = summarize(rows)
    meets = sorted(
        f"{p}/{arm}"
        for p, arms in summary.items()
        for arm, cell in arms.items()
        if arm != "plain" and cell.get("meets_2x")
    )
    emit(None, kind="summary", cells=summary, defects=len(bad), meets_2x=meets)
    return 1 if bad else 0


def run(args, trepo, trev, specs, out):
    # Route pins so a multi-row verify forward matches single-row decode on this stack:
    # split-rows SDPA (as speculative_generate_step sets) and the online single-query
    # decode SDPA kernel off (its rounding differs from the multi-row route; pilot on
    # jw16: M=1 x8 vs M=8 argmax diffs 0 with it off, 2-3 with it on).
    os.environ.setdefault("MLX_OMARCHY_SDPA_SPLIT_ROWS", "1")
    os.environ.setdefault("MLX_OMARCHY_SDPA_ONLINE", "0")
    import mlx.core as mx
    from huggingface_hub import try_to_load_from_cache
    from mlx_lm import utils
    from mlx_lm.generate import stream_generate
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.models.inkling2 import dflash2 as df2
    from mlx_lm.sample_utils import make_sampler

    def snap(repo, rev):
        # Drafter pulls are partial (weights + config), which snapshot_download(local_files_only=True) refuses.
        path = try_to_load_from_cache(repo, "config.json", revision=rev)
        if not isinstance(path, str):
            print(f"{repo}@{rev}: config.json is not in the local Hugging Face cache", file=sys.stderr)
            raise SystemExit(2)
        return str(Path(path).parent)

    rows = []

    def record(**row):
        rows.append(row)
        emit(out, **row)

    paths = {name: snap(repo, rev) for name, repo, rev in specs}
    model, tok = utils.load(snap(trepo, trev))
    head = getattr(model, "lm_head", None)
    weight = getattr(head, "weight", None)
    if weight is None:
        emb = getattr(getattr(model, "model", None), "embed_tokens", None)
        weight = getattr(emb, "weight", emb)
    dtype = getattr(weight, "dtype", None)
    is_bf16 = dtype == mx.bfloat16
    record(kind="env", mlx=mx.__version__, target=f"{trepo}@{trev}", target_dtype=str(dtype),
           drafters={n: f"{r}@{v}" for n, r, v in specs}, tokens=args.tokens, rounds=args.rounds,
           dflash2_custom_kernels=df2._kernels_enabled(),
           sdpa_split_rows=os.environ.get("MLX_OMARCHY_SDPA_SPLIT_ROWS"),
           sdpa_online=os.environ.get("MLX_OMARCHY_SDPA_ONLINE"))
    record(kind="dtype", bf16=is_bf16)
    if not is_bf16 and not args.allow_non_bf16:
        print(f"target dtype is {dtype}, not bfloat16; pass --allow-non-bf16 to measure anyway", file=sys.stderr)
        return rows

    drafts = {name: df2.load_dflash2(model, paths[name], tokenizer=tok, quant_bits=8, group_size=64) for name, _, _ in specs}
    for name, d in drafts.items():
        record(kind="drafter", name=name, layers=len(d.layers), target_layer_ids=d.target_layer_ids,
               mask=d.mask_token_id, sample_from_anchor=d.sample_from_anchor,
               input_embed_norm=d.input_embed_norm)

    ids = {}
    for p, text in PROMPTS.items():
        enc = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
        ids[p] = [int(i) for i in (enc["input_ids"] if hasattr(enc, "keys") else enc)]

    def plain(pid, n):
        toks, t0, t_start = [], None, time.perf_counter()
        for i, r in enumerate(stream_generate(model, tok, pid, max_tokens=n, sampler=make_sampler(temp=0.0))):
            toks.append(int(r.token))
            if i == SKIP - 1:
                t0 = time.perf_counter()
        t0 = t_start if t0 is None else t0
        return toks, (len(toks) - SKIP) / (time.perf_counter() - t0)

    def drafted(d, pid, n, gate, prompt_copy):
        toks, nd, copied, t0, t_start = [], 0, 0, None, time.perf_counter()
        counter = {"proposed": 0}
        maya = None
        if prompt_copy:
            maya = importlib.import_module("mlx_lm.omarchy_maya")
            base = maya.PromptCopy

            class _Counting(base):
                def propose(self, count):
                    out = super().propose(count)
                    counter["proposed"] += len(out)
                    return out

            maya.PromptCopy = _Counting
        try:
            stream = df2.dflash2_generate_step(
                mx.array(pid), model, d, max_tokens=n, gate=gate, prompt_copy=prompt_copy
            )
            for i, item in enumerate(stream):
                toks.append(int(item[0]))
                nd += bool(item[2])
                if i == SKIP - 1:
                    t0 = time.perf_counter()
        finally:
            if maya is not None:
                maya.PromptCopy = base
        copied = counter["proposed"]
        t0 = t_start if t0 is None else t0
        return toks, (len(toks) - SKIP) / (time.perf_counter() - t0), nd, copied

    for p, pid in ids.items():
        ctx, nxt = pid[:-8], pid[-8:]
        c1, c8 = make_prompt_cache(model), make_prompt_cache(model)
        mx.eval(model(mx.array([ctx]), cache=c1), model(mx.array([ctx]), cache=c8))
        one = []
        for t in nxt:
            row = model(mx.array([[t]]), cache=c1)[0, -1]
            mx.eval(row)
            one.append(row)
        one = mx.stack(one)
        # Full verify logits: the qwen3 last-logits patch trims a cached forward
        # to its final row unless MLX_OMARCHY_FULL_LOGITS=1 (as the generator's
        # verify pass sets).
        saved_full = os.environ.get("MLX_OMARCHY_FULL_LOGITS")
        os.environ["MLX_OMARCHY_FULL_LOGITS"] = "1"
        try:
            many = model(mx.array([nxt]), cache=c8)[0]
        finally:
            if saved_full is None:
                os.environ.pop("MLX_OMARCHY_FULL_LOGITS", None)
            else:
                os.environ["MLX_OMARCHY_FULL_LOGITS"] = saved_full
        view = mx.uint16 if one.dtype in (mx.bfloat16, mx.float16) else mx.uint32
        record(kind="row_exact", prompt=p,
               m1_vs_m8_bit_diffs=int((one.view(view) != many.view(view)).sum().item()),
               m1_vs_m8_argmax_diffs=int(
                   (mx.argmax(one, axis=-1) != mx.argmax(many, axis=-1)).sum().item()
               ),
               dtype=str(one.dtype), elements=int(one.size))

    warm = ids["chat"]
    plain(warm, 32)
    for d in drafts.values():
        for gate in (False, True):
            for prompt_copy in (False, True):
                drafted(d, warm, 32, gate, prompt_copy)

    for r in range(1, args.rounds + 1):
        for p, pid in ids.items():
            mx.clear_cache()
            ref, tps = plain(pid, args.tokens)
            record(kind="plain", round=r, prompt=p, tok_s=round(tps, 2), tokens=len(ref), sha=sha16(ref))
            for name, d in drafts.items():
                for gate in (False, True):
                    for prompt_copy in (False, True):
                        toks, dtps, nd, copied = drafted(d, pid, args.tokens, gate, prompt_copy)
                        ok, first = parity(toks, ref)
                        record(kind="draft", round=r, prompt=p, drafter=name, gate=gate,
                               prompt_copy=prompt_copy, arm=arm_name(gate, prompt_copy),
                               tok_s=round(dtps, 2), x=round(dtps / tps, 3), drafted=nd,
                               copied=copied, tokens=len(toks), parity=ok, first_diff=first,
                               sha=sha16(toks[: len(ref)]))

    # CONTRIBUTING.md asks speed results for memory use: the process peak over every timed run.
    record(kind="memory", peak_gb=round(mx.get_peak_memory() / 2**30, 2),
           active_gb=round(mx.get_active_memory() / 2**30, 2))
    return rows


if __name__ == "__main__":
    sys.exit(main())
