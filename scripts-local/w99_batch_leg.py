#!/usr/bin/env python3
# Env-driven clone of /root/calib/run_batch_leg.py for hosts where the
# exec channel cannot pass dash-prefixed argv (lab exec flag parser).
# MODEL/PF/GEN/BATCH via env; prints one JSON line.
import hashlib, json, os, sys, time

model_name = os.environ.get("W99_MODEL", "mlx-community/Qwen3-4B-4bit")
pf = int(os.environ.get("W99_PF", "512"))
gen = int(os.environ.get("W99_GEN", "64"))
batch = int(os.environ.get("W99_BATCH", "4"))
warm = int(os.environ.get("W99_WARM", "1"))

from mlx_lm import load, batch_generate
from mlx_lm.sample_utils import greedy_sampler

model, tok = load(model_name)
sampler = greedy_sampler
base = "The history of the omarchy project began with a small set of scripts. " * (pf // 10)
prompts = [tok.encode(base)[:pf] for _ in range(batch)]


def leg():
    t0 = time.time()
    resp = batch_generate(
        model, tok, prompts, max_tokens=gen,
        sampler=sampler, return_token_ids=True)
    wall = time.time() - t0
    ntok = sum(len(t) for t in resp.token_ids) if resp.token_ids else sum(
        len(t) for t in resp.texts)
    digest = hashlib.sha256("||".join(resp.texts).encode()).hexdigest()[:16]
    return wall, ntok, digest


for _ in range(warm):
    leg()
wall, ntok, digest = leg()
print(json.dumps({
    "batch": batch, "pf": pf, "gen": gen, "ntok": ntok,
    "agg_tps": round(ntok / wall, 2), "wall_s": round(wall, 2),
    "sha": digest,
    "env": {k: v for k, v in os.environ.items() if k.startswith("MLX_OMARCHY")},
}), flush=True)
