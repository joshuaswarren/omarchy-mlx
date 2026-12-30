#!/usr/bin/env python3
"""Inkling-2 DFlash2: plain greedy decode vs DFlash2 drafters, token-exact.

Per round and prompt: mx.clear_cache(), plain M=1 greedy (stream_generate,
temp 0), then every drafter with gate off and on. tok/s counts tokens from
the 4th onward over wall time from the 4th token, so prefill is excluded.
Before timing: M=1 x8 vs one M=8 forward from each prompt's context
(differing logit bit patterns must be 0), and a 32-token warm-up of every
path. Drafters load with load_dflash2(quant_bits=8, group_size=64).

--fp8-check FP8:BF16 compares an FP8 drafter's dequantized weights with its
BF16 release. --alignment-ab NAME reruns NAME with sample_from_anchor forced
off. --slot-probe replaces the timing pass with a teacher-forced probe: for
anchors p in the plain greedy output, which token S[p+s+o] each draft slot s
predicts, with normed (embed) and raw (embed_tokens) block embeddings.

--verify-abba PROMPT compares explicit fixed width (A) to the adaptive
default (B) in ABBA order, for each gate setting. Check every target
width from 2 to 8 against the same single-row context before timing.
Use a release wheel without GPU profiling for this measurement.

--tree-parity PROMPT --tokens N compares the seven-proposal tree to plain
greedy on one prompt. It replays each ancestor path with a fresh target cache,
so it checks isolation and token parity rather than packed target throughput.

Done rules: every drafted run token-identical to plain decode, and 0 bit
diffs between M=1 and M=8 rows. Draft+verify is greedy-exact by
construction, so any divergence is a defect, not a slower kernel.

Self-test (no GPU, no mlx): python3 inkling2_dflash2_bench.py --self-test

Exit codes: 0 measured and identical; 1 divergence; 2 bad invocation.
"""

import argparse
import contextlib
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

SKIP = 4
OFFSETS = (0, 1, 2)
PROMPTS = {
    "code_algo": "Write a clean, well-documented Python implementation of Dijkstra shortest path algorithm using heapq, including edge cases and time complexity analysis.",
    "math_chat": "Solve step by step: find all real solutions to x^3 - 6x^2 + 11x - 6 = 0, then compute the sum of squares and sum of cubes of the roots.",
    "chat": "Explain the difference between TCP and UDP in clear practical terms with real-world examples.",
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


def summarize(rows):
    """Median tok/s and drafted count per (prompt, arm) over rounds; arm is plain or drafter/gate."""
    cells = {}
    for r in rows:
        if r.get("kind") == "plain":
            arm = "plain"
        elif r.get("kind") == "dflash2":
            arm = f"{r['drafter']}/gate={'on' if r['gate'] else 'off'}"
            if "verify" in r:
                arm += "/" + r["verify"]
        else:
            continue
        cells.setdefault((r["prompt"], arm), []).append(r)
    out = {}
    for (prompt, arm), rs in sorted(cells.items()):
        out.setdefault(prompt, {})[arm] = {
            "tok_s_median": round(statistics.median(r["tok_s"] for r in rs), 2),
            "drafted_median": statistics.median(r["drafted"] for r in rs) if "drafted" in rs[0] else None,
            "rounds": len(rs),
        }
    return out


def defects(rows):
    return [r for r in rows if r.get("parity") is False or r.get("m1_vs_m8_bit_diffs") or r.get("bit_diffs")]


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
        {"kind": "plain", "prompt": "p", "tok_s": 80.0},
        {"kind": "plain", "prompt": "p", "tok_s": 82.0},
        {"kind": "plain", "prompt": "p", "tok_s": 90.0},
        {"kind": "dflash2", "prompt": "p", "drafter": "d", "gate": False, "tok_s": 160.0, "drafted": 214, "parity": True},
        {"kind": "dflash2", "prompt": "p", "drafter": "d", "gate": False, "tok_s": 170.0, "drafted": 214, "parity": True},
    ]
    s = summarize(rows)
    assert s["p"]["plain"]["tok_s_median"] == 82.0, s
    assert s["p"]["d/gate=off"] == {"tok_s_median": 165.0, "drafted_median": 214.0, "rounds": 2}, s
    assert defects(rows) == []
    assert len(defects(rows + [{"kind": "dflash2", "parity": False}, {"kind": "row_exact", "m1_vs_m8_bit_diffs": 3}])) == 2
    assert defects([{"kind": "row_exact", "width": 3, "bit_diffs": 1}])
    paired = [dict(rows[-1], verify=arm, tok_s=speed) for arm, speed in
              [("fixed", 90), ("adaptive", 110), ("adaptive", 114), ("fixed", 92)]]
    summary = summarize(paired)["p"]
    assert summary["d/gate=off/fixed"]["tok_s_median"] == 91
    assert summary["d/gate=off/adaptive"]["tok_s_median"] == 112
    assert parse_spec("rh=RedHatAI/x@abc") == ("rh", "RedHatAI/x", "abc")
    try:
        parse_spec("rh=RedHatAI/x")
    except ValueError:
        pass
    else:
        raise AssertionError("revision must be required")
    print("self-test: OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", help="REPO@REVISION of the MLX target")
    ap.add_argument("--drafter", action="append", default=[], help="NAME=REPO@REVISION (repeatable)")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--fp8-check", default=None, help="FP8NAME:BF16NAME")
    ap.add_argument("--alignment-ab", default=None, help="drafter NAME to rerun with sample_from_anchor off")
    ap.add_argument("--slot-probe", default=None, help="prompt name: teacher-forced slot probe instead of timing")
    ap.add_argument("--verify-abba", choices=PROMPTS, help="fixed vs adaptive verification on one prompt")
    ap.add_argument("--tree-parity", choices=PROMPTS,
                    help="seven-node tree path-replay parity on one prompt (no timing; use --tokens 2..64)")
    ap.add_argument("--out", default=None, help="also append JSON lines here")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.verify_abba:
        if args.slot_probe or args.alignment_ab or args.fp8_check:
            ap.error("--verify-abba requires a separate run")
        if args.tokens <= SKIP or args.rounds < 1:
            ap.error("--verify-abba requires more than four tokens and at least one round")
        from mlx_provenance import require_match

        print(require_match(), file=sys.stderr)
    if args.tree_parity:
        if args.verify_abba or args.slot_probe or args.alignment_ab or args.fp8_check:
            ap.error("--tree-parity requires a separate run")
        if not 2 <= args.tokens <= 64:
            ap.error("--tree-parity requires --tokens between 2 and 64")
        from mlx_provenance import require_match

        print(require_match(), file=sys.stderr)
    if not args.target or not args.drafter:
        ap.error("--target and at least one --drafter are required")
    try:
        specs = [parse_spec(s) for s in args.drafter]
        trepo, _, trev = args.target.partition("@")
        if not trev:
            raise ValueError("--target needs REPO@REVISION")
    except ValueError as e:
        ap.error(str(e))
    with open(args.out, "a", encoding="utf-8") if args.out else contextlib.nullcontext() as out:
        rows = run(args, trepo, trev, specs, out)
    bad = defects(rows)
    emit(None, kind="summary", cells=summarize(rows), defects=len(bad))
    return 1 if bad else 0


def run(args, trepo, trev, specs, out):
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

    orig_load_model = utils.load_model

    def load_model_nonstrict(*a, **k):
        # The 4-bit Inkling-2 checkpoint carries tensors the text model does not load.
        k["strict"] = False
        return orig_load_model(*a, **k)

    utils.load_model = load_model_nonstrict
    rows = []

    def record(**row):
        rows.append(row)
        emit(out, **row)

    paths = {name: snap(repo, rev) for name, repo, rev in specs}
    model, tok = utils.load(snap(trepo, trev))
    record(kind="env", mlx=mx.__version__, target=f"{trepo}@{trev}", drafters={n: f"{r}@{v}" for n, r, v in specs},
           tokens=args.tokens, rounds=args.rounds, dflash2_custom_kernels=df2._kernels_enabled())

    if args.fp8_check:
        fp8, bf16 = args.fp8_check.split(":")
        with open(f"{paths[fp8]}/config.json", encoding="utf-8") as f:
            qcfg = json.load(f)["quantization_config"]
        a_all = df2._dequantize_fp8_blocks(mx.load(f"{paths[fp8]}/model.safetensors"), qcfg)
        b_all = mx.load(f"{paths[bf16]}/model.safetensors")
        worst = max(
            ((mx.abs(a_all[n].astype(mx.float32) - b.astype(mx.float32)).max() / mx.maximum(mx.abs(b.astype(mx.float32)).max(), 1e-12)).item(), n)
            for n, b in b_all.items()
        )
        record(kind="fp8_check", same_tensor_names=sorted(a_all) == sorted(b_all), worst_rel_max_err=round(worst[0], 4), worst_tensor=worst[1])

    drafts = {name: df2.load_dflash2(model, paths[name], tokenizer=tok, quant_bits=8, group_size=64) for name, _, _ in specs}
    for name, d in drafts.items():
        record(kind="drafter", name=name, layers=len(d.layers), target_layer_ids=d.target_layer_ids, mask=d.mask_token_id,
               sample_from_anchor=d.sample_from_anchor, input_embed_norm=d.input_embed_norm)

    ids = {}
    for p, text in PROMPTS.items():
        enc = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
        ids[p] = [int(i) for i in (enc["input_ids"] if hasattr(enc, "keys") else enc)]

    if args.tree_parity:
        from mlx_lm.generate import generate_step

        pid = ids[args.tree_parity]
        ref = [int(token) for token, _ in generate_step(
            mx.array(pid), model, max_tokens=args.tokens)
        ]
        for name, d in drafts.items():
            tokens, counts = tree_replay(model, d, pid, args.tokens)
            ok, first = parity(tokens, ref)
            record(kind="tree_replay", prompt=args.tree_parity, drafter=name,
                   parity=ok and len(ref) == len(tokens) == args.tokens,
                   first_diff=first, tokens=len(tokens), sha=sha16(tokens), **counts)
        return rows

    def plain(pid, n):
        toks, t0 = [], None
        for i, r in enumerate(stream_generate(model, tok, pid, max_tokens=n, sampler=make_sampler(temp=0.0))):
            toks.append(int(r.token))
            if i == SKIP - 1:
                t0 = time.perf_counter()
        return toks, (len(toks) - SKIP) / (time.perf_counter() - t0)

    def drafted(d, pid, n, gate, block_size=None):
        toks, nd, t0 = [], 0, None
        stream = df2.dflash2_generate_step(mx.array(pid), model, d, max_tokens=n, gate=gate, block_size=block_size)
        for i, item in enumerate(stream):
            toks.append(int(item[0]))
            nd += bool(item[2])
            if i == SKIP - 1:
                t0 = time.perf_counter()
        return toks, (len(toks) - SKIP) / (time.perf_counter() - t0), nd

    if args.slot_probe:
        probe(args, mx, model, ids[args.slot_probe], plain, drafts, make_prompt_cache, record)
        return rows

    if args.verify_abba:
        ids = {args.verify_abba: ids[args.verify_abba]}
        record(kind="module", sha256=hashlib.sha256(Path(df2.__file__).read_bytes()).hexdigest())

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
        many = model(mx.array([nxt]), cache=c8)[0]
        view = mx.uint16 if one.dtype in (mx.bfloat16, mx.float16) else mx.uint32
        record(kind="row_exact", prompt=p, m1_vs_m8_bit_diffs=int((one.view(view) != many.view(view)).sum().item()),
               dtype=str(one.dtype), elements=int(one.size))

        if args.verify_abba:
            for width in range(2, 8):
                cache = make_prompt_cache(model)
                mx.eval(model(mx.array([ctx]), cache=cache))
                block = model(mx.array([nxt[:width]]), cache=cache)[0]
                diff = (one[:width].view(view) != block.view(view)).sum().item()
                record(kind="row_exact", prompt=p, width=width, bit_diffs=int(diff), elements=int(block.size))
            if defects(rows):
                return rows

    warm = ids[args.verify_abba or "chat"]
    plain(warm, 32)
    for d in drafts.values():
        for gate in (False, True):
            if args.verify_abba:
                drafted(d, warm, 32, gate, d.block_size)
            drafted(d, warm, 32, gate)

    for r in range(1, args.rounds + 1):
        for p, pid in ids.items():
            mx.clear_cache()
            ref, tps = plain(pid, args.tokens)
            record(kind="plain", round=r, prompt=p, tok_s=round(tps, 2), tokens=len(ref), sha=sha16(ref))
            for name, d in drafts.items():
                for gate in (False, True):
                    order = ("fixed", "adaptive", "adaptive", "fixed") if args.verify_abba else (None,)
                    for leg, mode in enumerate(order, 1):
                        if mode:
                            mx.clear_cache()
                        width = d.block_size if mode == "fixed" else None
                        toks, dtps, nd = drafted(d, pid, args.tokens, gate, width)
                        ok, first = parity(toks, ref)
                        if mode:
                            ok = ok and len(toks) == len(ref) == args.tokens
                        record(kind="dflash2", round=r, prompt=p, drafter=name, gate=gate,
                               tok_s=round(dtps, 2), x=round(dtps / tps, 3), drafted=nd, tokens=len(toks),
                               parity=ok, first_diff=first, sha=sha16(toks[: len(ref)]),
                               **({"verify": mode, "leg": leg} if mode else {}))

    # CONTRIBUTING.md asks speed results for memory use: the process peak over every timed run, target and drafters loaded.
    record(kind="memory", peak_gb=round(mx.get_peak_memory() / 2**30, 2), active_gb=round(mx.get_active_memory() / 2**30, 2))

    if args.alignment_ab:
        d = drafts[args.alignment_ab]
        d.sample_from_anchor = not d.sample_from_anchor
        for p, pid in ids.items():
            ref, _ = plain(pid, args.tokens)
            toks, dtps, nd = drafted(d, pid, args.tokens, False)
            ok, first = parity(toks, ref)
            record(kind="alignment_ab", prompt=p, drafter=args.alignment_ab, sample_from_anchor=d.sample_from_anchor,
                   tok_s=round(dtps, 2), drafted=nd, parity=ok, first_diff=first)
        d.sample_from_anchor = not d.sample_from_anchor
    return rows


def _last_tap(capture):
    """The block-readout last tap: the pre-norm out_raw readout when the
    capture armed it (loopahead builds), else the normed out."""
    return capture.get("out_raw", capture["out"])


def tree_replay(model, drafter, prompt, limit):
    """Parity oracle for real Inkling weights; target dispatch is path-by-path."""
    import mlx.core as mx
    from mlx_lm.models.omarchy_dflash2_tree import (
        MAX_PROPOSALS,
        VerificationTree,
        greedy_commit,
        replay_rows,
    )

    if not prompt or limit < 1 or drafter.block_size < 2:
        raise ValueError("tree replay requires a prompt, a positive limit, and a drafter with >= 2 rows")
    visits = set(drafter.target_layer_ids[:-1])
    draft_cache = drafter.make_cache()

    def capture_step(cache, tokens):
        capture = {"tap_visits": visits, "taps": []}
        logits = model(mx.array([tokens], dtype=mx.uint32), cache=cache, capture=capture)
        taps = mx.concatenate(capture["taps"] + [_last_tap(capture)], axis=-1)
        return logits, taps

    def prefix_cache(*, ingest=False):
        cache = model.make_cache()
        prefix = prompt[:-1]
        for start in range(0, len(prefix), 2048):
            chunk = prefix[start:start + 2048]
            if ingest:
                _, taps = capture_step(cache, chunk)
                drafter.observe(taps, draft_cache)
                mx.eval([c.state for c in draft_cache])
            else:
                model(mx.array([chunk], dtype=mx.uint32), cache=cache)
            mx.eval([c.state for c in cache])
        return cache

    def row(cache, token):
        logits, taps = capture_step(cache, [token])
        prediction = mx.argmax(logits[0, -1])
        mx.eval(prediction, taps)
        return int(prediction.item()), taps

    anchor, ctx = row(prefix_cache(ingest=True), prompt[-1])
    emitted = [anchor]
    counts = dict(cycles=0, branched_cycles=0, target_rows=0, accepted_drafts=0)
    for _ in range(limit - 1):
        remaining = limit - len(emitted)
        if not remaining:
            break
        # Every accepted draft is accompanied by one bonus token. Cap the
        # proposal at remaining-1, and don't draft a final bonus-only step.
        count = min(MAX_PROPOSALS, drafter.block_size - 1, remaining - 1)
        if count:
            tree = drafter.draft_tree(anchor, ctx, draft_cache, model, proposal_count=count)
        else:
            tree = VerificationTree((anchor,), (-1,))

        def evaluate(path):
            cache = prefix_cache()
            # Replay only committed tokens plus this row's ancestors. No
            # rotating KV or convolution state is rewound across siblings.
            tokens = [prompt[-1]] + emitted[:-1] + list(path)
            for token in tokens[:-1]:
                mx.eval(model(mx.array([[token]], dtype=mx.uint32), cache=cache))
            return row(cache, tokens[-1])

        results = replay_rows(tree, evaluate)
        commit = greedy_commit(tree, [prediction for prediction, _ in results])
        accepted = commit.rows[1:]
        emitted.extend(tree.tokens[i] for i in accepted)
        anchor = commit.next_token
        emitted.append(anchor)
        ctx = mx.concatenate([results[i][1] for i in commit.rows], axis=1)
        counts["cycles"] += 1
        counts["branched_cycles"] += tree.parents[1:] != tuple(range(len(tree.tokens) - 1))
        counts["target_rows"] += len(tree.tokens)
        counts["accepted_drafts"] += len(accepted)
    return emitted, counts


def probe(args, mx, model, pid, plain, drafts, make_prompt_cache, record):
    lm = model.model.language_model
    vocab = int(getattr(model.args.text, "unpadded_vocab_size", model.lm_head.weight.shape[0]))
    gen, _ = plain(pid, args.tokens)
    seq = pid + gen
    for name, d in drafts.items():
        capture = {"tap_visits": set(d.target_layer_ids[:-1]), "taps": []}
        model(mx.array([seq]), cache=make_prompt_cache(model), capture=capture)
        taps = mx.concatenate(capture["taps"] + [_last_tap(capture)], axis=-1)
        bs = d.block_size
        anchors = list(range(len(pid), len(seq) - bs - max(OFFSETS), 3))
        for raw in (False, True):
            hits = [[0] * len(OFFSETS) for _ in range(bs)]
            for p in anchors:
                cache = d.make_cache()
                d.observe(taps[:, :p], cache)
                inp = mx.array([[seq[p]] + [d.mask_token_id] * (bs - 1)], dtype=mx.int32)
                h = lm.embed_tokens(inp) if raw else lm.embed(inp)
                for layer, c in zip(d.layers, cache):
                    h = layer(h, None, None, d.rope, c)
                pred = mx.argmax(model.lm_head(d.norm(h))[0, :, :vocab], axis=-1).tolist()
                for s in range(bs):
                    for j, o in enumerate(OFFSETS):
                        hits[s][j] += pred[s] == seq[p + s + o]
            record(kind="slot_probe", prompt=args.slot_probe, drafter=name, embed="raw" if raw else "normed", anchors=len(anchors),
                   acc={f"slot{s}": {f"p+s+{o}": round(hits[s][j] / len(anchors), 3) for j, o in enumerate(OFFSETS)} for s in range(bs)})


if __name__ == "__main__":
    sys.exit(main())
