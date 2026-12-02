"""Inkling-2-Mini prefill A/B for fast::inkling_relative_attention (opus-prefill).

One arm per fresh process. The wheel under test comes from PYTHONPATH. The
installed mlx_lm is copied to a private directory and the relattn routing patch
is applied there, so the shared venv stays untouched. A wheel without
mx.fast.inkling_relative_attention keeps the old `_attention_reference` route.

Per prompt: 1 untimed warmup, then --reps timed prefills (fresh cache each),
timed as time-to-first-token through mlx_lm.generate.generate_step (prompt
chunks evaluated, then the first sampled token), then --decode greedy tokens
from the last run. Writes token ids and the first-token log-probabilities so
arms can be compared (token identity, KLD, top-1).

  PYTHONPATH=$ARM python bench_relattn_prefill.py --arm A1 --model $SNAP \
      --patch mlx-lm-inkling2-relattn.patch --out out/A1.json
  python bench_relattn_prefill.py --compare out/A1.json out/B1.json ...
"""

import argparse
import importlib.util
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

PROMPT_LENGTHS = {"chat": 31, "code_402": 402, "long1073": 1073, "long1643": 1643}
TEXT = (
    "The lighthouse keeper wrote each evening about the weather, the ships that "
    "passed, the lamp oil that remained, and the small repairs the tower needed. "
    "def merge(intervals):\n    intervals.sort()\n    out = []\n    for a, b in "
    "intervals:\n        if out and a <= out[-1][1]:\n            out[-1][1] = "
    "max(out[-1][1], b)\n        else:\n            out.append([a, b])\n    return out\n"
)


def overlay_mlx_lm(patch_path):
    spec = importlib.util.find_spec("mlx_lm")
    if spec is None or not spec.submodule_search_locations:
        sys.exit("mlx_lm not installed in this interpreter")
    src = list(spec.submodule_search_locations)[0]
    root = tempfile.mkdtemp(prefix="opus-relattn-mlxlm-")
    shutil.copytree(src, os.path.join(root, "mlx_lm"))
    patch = ["patch", "-d", root, "-p1", "--fuzz=0", "-i", os.path.abspath(patch_path)]
    applied = subprocess.run(patch + ["--dry-run", "--reverse", "--force"],
                             capture_output=True, text=True).returncode == 0
    if not applied:
        res = subprocess.run(patch + ["--forward"], capture_output=True, text=True)
        if res.returncode != 0:
            sys.exit("relattn patch did not apply:\n" + res.stdout + res.stderr)
    sys.path.insert(0, root)
    return root


def prompt_ids(tokenizer, n):
    ids = tokenizer.encode(TEXT)
    while len(ids) < n:
        ids += tokenizer.encode(TEXT)
    return ids[:n]


def verified_provenance(expect_commit):
    """Refuse to measure unless the loaded mlx binaries match the wheel RECORD
    (scripts/mlx_provenance.py) and the version stamp carries expect_commit."""
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (here, os.path.join(here, "..", "..", "scripts")):
        if os.path.exists(os.path.join(d, "mlx_provenance.py")):
            sys.path.insert(0, d)
            break
    import mlx.core as mx
    import mlx_provenance
    prov = mlx_provenance.installed_provenance()
    if prov["verified"] != "match" or not prov["version_match"]:
        sys.exit("refusing to measure: provenance %s: %s" % (prov["verified"], prov["mismatch"]))
    stamp = mx.__version__.rsplit("+", 1)[-1]
    if not expect_commit or not stamp.startswith(expect_commit[:7]):
        sys.exit("refusing to measure: wheel stamp %s, expected commit %s" % (mx.__version__, expect_commit))
    lib = [f for f in prov["files"] if str(f.get("path", "")).endswith("libmlx.so")]
    return dict(line=mlx_provenance.provenance_line(prov),
                libmlx_sha256=lib[0].get("sha256") if lib else None)


def run_arm(args):
    overlay_mlx_lm(args.patch)
    import mlx.core as mx
    import numpy as np
    from mlx_lm import load
    from mlx_lm.generate import generate_step
    from mlx_lm.models.cache import make_prompt_cache

    prov = verified_provenance(args.expect_commit)
    print(prov["line"], flush=True)
    model, tokenizer = load(args.model)
    has_op = hasattr(mx.fast, "inkling_relative_attention")
    result = dict(arm=args.arm, mlx=mx.__version__, expect_commit=args.expect_commit,
                  provenance=prov["line"], libmlx_sha256=prov["libmlx_sha256"],
                  has_relattn_op=has_op,
                  env_rel_attn=os.environ.get("MLX_OMARCHY_INKLING_REL_ATTN"),
                  prompts={})
    out_dir = os.path.dirname(os.path.abspath(args.out))
    for name, n in PROMPT_LENGTHS.items():
        ids = mx.array(prompt_ids(tokenizer, n))
        times = []
        tokens = None
        first_logprobs = None
        for rep in range(args.reps + 1):
            cache = make_prompt_cache(model)
            mx.synchronize()
            t0 = time.perf_counter()
            gen = generate_step(ids, model, prompt_cache=cache, max_tokens=args.decode)
            tok, logprobs = next(gen)
            mx.eval(logprobs)
            mx.synchronize()
            dt = time.perf_counter() - t0
            if rep > 0:
                times.append(dt)
            if rep == args.reps:
                first_logprobs = np.array(logprobs.astype(mx.float32))
                tokens = [int(tok)] + [int(t) for t, _ in gen]
            del gen, cache
            mx.clear_cache()
        med = statistics.median(times)
        lp_path = os.path.join(out_dir, f"{args.arm}-{name}-logprobs.npy")
        np.save(lp_path, first_logprobs)
        result["prompts"][name] = dict(
            L=n, ttft_ms_med=med * 1e3, ttft_ms_all=[t * 1e3 for t in times],
            prefill_tok_s=n / med,
            tokens=tokens, logprobs=lp_path)
        print(json.dumps(dict(arm=args.arm, prompt=name, L=n, ttft_ms=round(med * 1e3, 2),
                              prefill_tok_s=round(n / med, 2), mlx=mx.__version__,
                              libmlx=(prov["libmlx_sha256"] or "?")[:16])), flush=True)
    result["peak_memory_gb"] = mx.get_peak_memory() / 1e9
    json.dump(result, open(args.out, "w"), indent=1)


def check_stamps(arms):
    """Arms named A* are one build and B* another: each matched its expected
    commit at run time, and the two stamps must differ."""
    sides = {}
    for a in arms:
        sides.setdefault(a["arm"][0], set()).add(a["mlx"])
    stamps = {k: sorted(v) for k, v in sides.items()}
    bad = [k for k, v in stamps.items() if len(v) != 1]
    if bad or len(stamps) < 2 or len({v[0] for v in stamps.values()}) != len(stamps):
        sys.exit("refusing to compare: build stamps per side %s" % json.dumps(stamps))
    print("stamps", json.dumps(stamps))


def compare(paths):
    import numpy as np
    arms = [json.load(open(p)) for p in paths]
    check_stamps(arms)
    ref = arms[0]
    for a in arms:
        print(a["arm"], a["provenance"], "op=%s" % a["has_relattn_op"],
              "env=%s" % a["env_rel_attn"])
    for name in ref["prompts"]:
        row = [name]
        for a in arms:
            p = a["prompts"][name]
            same = sum(x == y for x, y in zip(p["tokens"], ref["prompts"][name]["tokens"]))
            lp_a = np.load(p["logprobs"]).reshape(-1)
            lp_r = np.load(ref["prompts"][name]["logprobs"]).reshape(-1)
            kld = float(np.sum(np.exp(lp_r) * (lp_r - lp_a)))
            row.append("%s %.1f ms %.1f tok/s tok %d/%d kld %.2e top1 %s" % (
                a["arm"], p["ttft_ms_med"], p["prefill_tok_s"], same, len(p["tokens"]), kld,
                int(np.argmax(lp_a)) == int(np.argmax(lp_r))))
        print(" | ".join(row))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm")
    ap.add_argument("--model")
    ap.add_argument("--expect-commit", help="short commit this arm's wheel must carry in its version stamp")
    ap.add_argument("--patch", default=os.path.join(os.path.dirname(__file__), "mlx-lm-inkling2-relattn.patch"))
    ap.add_argument("--out")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--decode", type=int, default=32)
    ap.add_argument("--compare", nargs="+")
    args = ap.parse_args()
    if args.compare:
        compare(args.compare)
    elif not args.expect_commit:
        ap.error("--expect-commit is required for a run")
    else:
        run_arm(args)


if __name__ == "__main__":
    main()
