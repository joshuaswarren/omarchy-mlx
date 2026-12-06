#!/usr/bin/env python3
"""Inkling-2-Mini decode rate with exact-ID digest and the provenance gate.
usage: tokps_ids.py MODEL_DIR [N_TOKENS] [PROMPT]
Set MLX_OMARCHY_SCRIPTS to the repo's scripts/ dir (default: ../../scripts
relative to this file). Loads the community 4-bit snapshot the way the
g13c-moe-decode-budget receipt did (affine g64 + nvfp4 g16 experts for layers
0..19), warms 8 tokens, then times N tokens and prints the sha256 over the
generated token ids. Refuses to emit a number when the loaded binaries do not
match the installed wheel's RECORD (scripts/mlx_provenance.py)."""
import hashlib
import os
import sys
import time
from pathlib import Path

scripts = os.environ.get(
    "MLX_OMARCHY_SCRIPTS", str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, scripts)
from mlx_provenance import (ProvenanceRefusal, installed_provenance,  # noqa: E402
                            provenance_line)

try:
    prov = installed_provenance()
    if prov["verified"] == "mismatch":
        raise ProvenanceRefusal(prov["mismatch"])
except ProvenanceRefusal as exc:
    print(f"REFUSING TO EMIT NUMBERS: {exc}", file=sys.stderr)
    sys.exit(3)
print(provenance_line(prov))
print("host: loadavg", open("/proc/loadavg").read().strip(), "nproc", os.cpu_count())

import mlx.core as mx  # noqa: E402
from mlx_lm import stream_generate  # noqa: E402
from mlx_lm.utils import load_model, load_tokenizer  # noqa: E402

MODEL = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 96
PROMPT = sys.argv[3] if len(sys.argv) > 3 else "The capital of France is"

quant = {"group_size": 64, "bits": 4, "mode": "affine"}
for layer in range(20):
    for proj in ("gate_up_proj", "down_proj"):
        quant[f"model.language_model.layers.{layer}.mlp.experts.{proj}"] = {
            "group_size": 16, "bits": 4, "mode": "nvfp4", "global_scale": True}
model, cfg = load_model(Path(MODEL), strict=False, model_config={"quantization": quant})
tk = load_tokenizer(MODEL)
for _ in stream_generate(model, tk, prompt=PROMPT, max_tokens=8):
    pass
mx.synchronize()
load_before = open("/proc/loadavg").read().split()[0]
ids = []
t0 = time.perf_counter()
for res in stream_generate(model, tk, prompt=PROMPT, max_tokens=N):
    ids.append(res.token)
dt = time.perf_counter() - t0
load_after = open("/proc/loadavg").read().split()[0]
h = hashlib.sha256(",".join(str(i) for i in ids).encode()).hexdigest()
print(f"RESULT tok/s={len(ids)/dt:.2f} n={len(ids)} wall_s={dt:.3f} ids_sha256={h[:16]} "
      f"loadavg1={load_before}->{load_after}")
print("IDS", ids[:12], "...", ids[-4:])
