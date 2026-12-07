#!/usr/bin/env python3
"""One Inkling-2-Mini forward with L new rows: MLX_OMARCHY_INKLING_MG_ROWINV A/B.

For each L, prefill a fresh cache, then time one forward of L tokens. Arm A
sets MLX_OMARCHY_INKLING_MG_ROWINV=0, arm B unsets it; the arms alternate in
ABBA order over SAMPLES samples (one warmup pair first). Prints median ms and
B/A per L. Refuses to print numbers unless scripts/mlx_provenance.py verifies
the loaded binaries.
"""
import os
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm.utils
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from mlx_provenance import installed_provenance, provenance_line

mlx_lm.utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")

ENV = "MLX_OMARCHY_INKLING_MG_ROWINV"
REPO = "mlx-community/Inkling-2-Mini-4bit"
SAMPLES = 8
PROMPT = ("Describe how a grouped quantized matrix-vector kernel for a 128-expert MoE model "
          "should lay out its scales and biases for coalesced loads on a unified-memory GPU.")


def main():
    prov = installed_provenance()
    print(provenance_line(prov), flush=True)
    if prov["verified"] != "match":
        sys.exit(f"provenance refusal: {prov.get('mismatch')}")
    model, tok = load(REPO)
    ids = tok.apply_chat_template([{"role": "user", "content": PROMPT}], add_generation_prompt=True)
    prompt = mx.array(ids)[None]
    nxt = tok.encode(" The kernel should store each group's scale next to its bias", add_special_tokens=False)

    def one(rows, arm):
        if arm == "A":
            os.environ[ENV] = "0"
        else:
            os.environ.pop(ENV, None)
        cache = make_prompt_cache(model)
        mx.eval(model(prompt, cache=cache))
        mx.synchronize()
        x = mx.array(nxt[:rows])[None]
        t0 = time.perf_counter()
        mx.eval(model(x, cache=cache))
        mx.synchronize()
        return (time.perf_counter() - t0) * 1e3

    print(f"mlx {mx.__version__} prompt {len(ids)}  env {ENV} (A=0, B=unset), ABBA x {SAMPLES}", flush=True)
    for rows in (1, 2, 3, 4, 6, 8):
        times = {"A": [], "B": []}
        for arm in "AB":
            one(rows, arm)
        for s in range(SAMPLES):
            for arm in ("AB" if s % 2 == 0 else "BA"):
                times[arm].append(one(rows, arm))
        os.environ.pop(ENV, None)
        a, b = statistics.median(times["A"]), statistics.median(times["B"])
        print(f"L={rows} A_ms={a:.2f} B_ms={b:.2f} B/A={b / a:.3f} "
              f"A={[round(t, 1) for t in times['A']]} B={[round(t, 1) for t in times['B']]}", flush=True)


if __name__ == "__main__":
    main()
