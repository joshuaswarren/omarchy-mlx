#!/usr/bin/env python3
"""Round-trip proof for the oQ (sglang-native) Inkling 2 sanitize.

Runs the real Inkling-2-Mini-4bit weights through oMLX's forward
converter (``omlx/patches/inkling2/loader.py`` ``sanitize_mlx_lm_weights``)
and then back through ``checkpoint._sanitize_runtime``, asserting
identical keys, shapes and values on all tensors, plus that the
original 4bit layout sanitizes unchanged.

Usage: copy oMLX's loader.py beside this file as
``omlx_inkling2_loader.py`` and run with a patched mlx_lm.
"""
import glob
import json
import sys

import mlx.core as mx

sys.path.insert(0, ".")
import omlx_inkling2_loader as loader  # noqa: E402
from mlx_lm.models.inkling2 import checkpoint  # noqa: E402
from mlx_lm.models.inkling2.config import ModelArgs  # noqa: E402
from mlx_lm.models.inkling2.model import Model  # noqa: E402

SNAP = (
    "~/.cache/huggingface/hub/"
    "models--mlx-community--Inkling-2-Mini-4bit/"
    "snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62"
)

import os  # noqa: E402

snap = os.path.expanduser(SNAP)
config = json.load(open(snap + "/config.json"))
model = Model(ModelArgs.from_dict(config))
t = model.args.text
lids = set(t.local_layer_ids)
t.is_sliding = lambda i: i in lids  # oMLX's converter calls args.is_sliding
model.vision_tower = model.model.vision_tower  # oMLX checks model.vision_tower
if not getattr(model.args, "quantization", None):
    model.args.quantization = config["quantization"]

weights = {}
for f in sorted(glob.glob(snap + "/model-*.safetensors")):
    weights.update(mx.load(f))
print("loaded", len(weights), "tensors")

same = checkpoint.sanitize(model, weights)
assert not (set(same) - set(weights))
assert all(
    mx.array_equal(same[k].astype(weights[k].dtype), weights[k])
    and same[k].shape == weights[k].shape
    for k in weights
), "4bit sanitize changed tensors"

rt, _ = loader.sanitize_mlx_lm_weights(model, weights)
inv = checkpoint.sanitize(model, rt)
missing = sorted(set(weights) - set(inv))
extra = sorted(set(inv) - set(weights))
bad = [
    k
    for k in weights
    if k not in inv
    or inv[k].shape != weights[k].shape
    or not mx.array_equal(inv[k].astype(weights[k].dtype), weights[k])
]
print("runtime keys:", len(rt), "inverse keys:", len(inv))
print("missing:", missing[:8], "extra:", extra[:8], "bad:", bad[:8])
assert not missing and not extra and not bad
print("ROUNDTRIP-OK", len(weights), "tensors")
