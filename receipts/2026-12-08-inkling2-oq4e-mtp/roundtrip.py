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

# The 4bit weights only exercise weight/scales/biases. oQ4e's nvfp4 layers
# (0-19) carry experts.w{13,2}.global_scale instead of biases, and its
# affine-g64 layers (20-23) carry biases with no global_scale; assert both
# suffixes survive the w13/w2 -> gate_up_proj/down_proj rename.
h = model.args.text.hidden_size
ks = model.args.text.sconv_kernel_size


def _runtime_layer_dict(biases=False):
    attn = model.model.language_model.layers[0].self_attn
    rows = sum(
        getattr(attn, n).weight.shape[0]
        for n in ("q_proj", "k_proj", "v_proj", "r_proj", "gate_proj", "sink_proj")
    )
    expert = {"weight": (rows, 8), "scales": (rows, 1)}
    expert["biases" if biases else "global_scale"] = (rows, 1)
    return {
        "attn.in_proj.weight": mx.zeros((rows, h)),
        "attn.k_conv": mx.zeros((attn.k_proj.weight.shape[0], ks)),
        "attn.v_conv": mx.zeros((attn.v_proj.weight.shape[0], ks)),
        "attn_norm.weight": mx.zeros((h,)),
        "attn.o_proj.weight": mx.zeros((h, h)),
        "attn.q_scale": mx.zeros(()),
        "attn.r_scale": mx.zeros(()),
        "attn.rel_proj": mx.zeros((4,)),
        "attn_conv": mx.zeros((h, ks)),
        "mlp_conv": mx.zeros((h, ks)),
        "mlp_norm.weight": mx.zeros((h,)),
        "mlp.router_weight": mx.zeros((4,)),
        "mlp.router_bias": mx.zeros((4,)),
        **{
            f"mlp.experts.{src}.{suffix}": mx.zeros(shape)
            for src in ("w13", "w2")
            for suffix, shape in expert.items()
        },
    }


synthetic = {}
for layer, extra in ((0, False), (20, True)):
    for k, v in _runtime_layer_dict(biases=extra).items():
        synthetic[f"model.layers.{layer}.{k}"] = v
san = checkpoint.sanitize(model, synthetic)
pre0 = "model.language_model.layers.0."
pre20 = "model.language_model.layers.20."
gs = synthetic["model.layers.0.mlp.experts.w13.global_scale"]
assert mx.array_equal(san[pre0 + "mlp.experts.gate_up_proj.global_scale"], gs)
assert mx.array_equal(
    san[pre0 + "mlp.experts.down_proj.global_scale"],
    synthetic["model.layers.0.mlp.experts.w2.global_scale"],
)
assert mx.array_equal(
    san[pre20 + "mlp.experts.gate_up_proj.biases"],
    synthetic["model.layers.20.mlp.experts.w13.biases"],
)
assert mx.array_equal(
    san[pre20 + "mlp.experts.down_proj.biases"],
    synthetic["model.layers.20.mlp.experts.w2.biases"],
)
assert "biases" not in {
    k.rsplit(".", 1)[-1] for k in san if k.startswith(pre0 + "mlp.experts")
}
print("NVFP4/AFFINE-SUFFIX-OK: global_scale and biases both carried")
