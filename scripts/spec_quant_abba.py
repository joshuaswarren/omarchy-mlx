#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""G24: BF16 plain decode (A) against the combined path (B) in matched ABBA legs.

A is plain greedy decode. B uses the same weights with the production
layerwise mixed quantization: oQ3e-style affine 4/8-bit on the linears and
one STQ-4 (pair1-w16-v1) routed-expert bank bound through
mlx.omarchy_mixed.prepare_mixed, so B's decode dispatches the same
QuantizedLinear / STQ modules the patched mlx-lm loader builds for real
mixed checkpoints. One stream_generate call verifies DFlash2 suffix
proposals from a fitted Markov model, with prompt copy and the neural
DFlash2 block for short tails. Both arms use the same MLX build and token
budget.

``--rule-target`` rebuilds the micro target as an ascending-cycle rule
machine (residual stream carries the previous embedding, lm_head reads the
next token's embedding, routed experts stay small but nonzero) with wide
logit margins. The drafter is fitted on the target's OWN transition table:
the dense target is teacher-forced over the vocab to MEASURE its greedy
next token for every preceding token, so a quantized weight change that
moved any transition fails the exact-match check instead of being assumed
away. This mode is the wired path's UPPER LIMIT on a target built to be
predictable: a Markov drafter cannot beat an iid random target either, so
the default random mode measures wiring and parity, not speculative
headroom (the 2026-12-29 receipt reads B/A 0.599 for exactly that reason).
It is NOT a trained-model 2x claim.

tok/s counts only tokens AFTER the first, through generation stream drain.
Each leg records time to first token separately. The random-init micro
Inkling-2 fixture exercises the decode path, not a trained serving model.

Run from a checkout with patched mlx-lm and the test dependencies:
    python3 scripts/spec_quant_abba.py --cycles 5 --tokens 128 --out result.json
    python3 scripts/spec_quant_abba.py --self-test
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import struct
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar

_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT), str(_ROOT / "scripts")]
from mixed_precision_abba import (
    bootstrap_mean_ci,
    bootstrap_ratio_ci,
    leg_plan,
)

from omarchy_mlx.dflash2_suffix import DRAFT_MIN, MarkovSuffixModel, attach_suffix_model

SCHEMA = "spec-quant-abba/3"
PROMPT = [1, 2, 3, 4, 5, 6, 7]
DRAFT_VOCAB = 32
STQ_MODE = "pair1-w16-v1"
RULE_TEXT = "next = (prev + 1) mod vocab_size"
EXPERT_SCALE = 0.02  # small but nonzero: the STQ bank must carry real data

# Documented tolerance for the layerwise-quantized logits against the dense
# reference on the micro rule fixture (oQ3e-style affine 4/8-bit linears plus
# one STQ-4 pair1-w16-v1 expert bank, bound by mlx.omarchy_mixed.prepare_mixed
# before any DFlash2 verify step):
#   - per-position teacher-forced cosine similarity >= cosine_min,
#   - mean relative L2 distance            <= rel_l2_mean_max,
#   - argmax agreement == 1.0 on the rule fixture (argmax-exact by design).
# Measured on the CPU stand-in wheel (upstream mlx[cpu]==0.32.4, seed 0, the
# 12 rule-appended positions after the shared prompt; upstream CPU GatherMM
# is float32-only). These limits are proven for float32 on the CPU wheel:
# the GPU leg's gate checks exact tokens and top-1 agreement, not this
# tolerance. Measured values: cosine_min 0.976, cosine_mean 0.989,
# rel_l2_mean 0.148, rel_l2_max 0.221.
# The thresholds pin that measurement with headroom; a regression that
# loosens them must re-measure and re-document, not drift.
LOGITS_PARITY_TOLERANCE = {
    "cosine_min": 0.95,
    "rel_l2_mean_max": 0.25,
}


def dflash2_config(hidden, vocab):
    """The exercise_g24 drafter config at the target's hidden size and vocab."""
    return {
        "architectures": ["DFlash2DraftModel"], "speculators_model_type": "dflash2",
        "aux_hidden_state_layer_ids": [0, 41, 42, 47, 48], "sample_from_anchor": True,
        "mask_token_id": vocab - 1, "block_size": 8, "selector_rank": 8, "selector_top_k": 4,
        "conv_kernel_size": 2, "conv_group_size": 16,
        "transformer_layer_config": {
            "hidden_size": hidden, "num_hidden_layers": 1, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16, "sliding_window": 32,
            "rope_parameters": {"rope_theta": 1000000.0}, "rms_norm_eps": 1e-6,
            "vocab_size": vocab, "intermediate_size": 128,
        },
    }


def make_mixed_predicate(nn):
    """4-bit dominant, 8-bit on lm_head and the k/v projections, gates native."""
    def mixed_predicate(path, module):
        if not isinstance(module, nn.Linear) or "_message_gate" in path:
            return False
        in_features = int(module.weight.shape[1])
        bits = 8 if (path == "lm_head" or path.endswith(("k_proj", "v_proj"))) else 4
        for group in ((128, 64) if bits == 8 else (64, 32, 16)):
            if in_features % group == 0:
                return {"bits": bits, "group_size": group}
        return False
    return mixed_predicate


def prefix_match(reference, generated):
    """Tokens before the first divergence between two greedy streams."""
    return next(
        (i for i, (a, b) in enumerate(zip(reference, generated)) if a != b),
        min(len(reference), len(generated)),
    )


def summarize(legs, iterations, seed):
    """Per-arm mean tok/s and the B/A ratio, each with a percentile bootstrap CI."""
    rates = {arm: [leg["tok_s"] for leg in legs if leg["arm"] == arm] for arm in "AB"}
    if not rates["A"] or len(rates["A"]) != len(rates["B"]):
        raise ValueError(f"unbalanced ABBA plan: {len(rates['A'])} A legs, {len(rates['B'])} B legs")
    return {
        "legs_per_arm": len(rates["A"]),
        "A": {"mean_tps_bootstrap": bootstrap_mean_ci(rates["A"], iterations, seed)},
        "B": {"mean_tps_bootstrap": bootstrap_mean_ci(rates["B"], iterations, seed + 1)},
        "ratio_b_over_a_bootstrap": bootstrap_ratio_ci(rates["A"], rates["B"], iterations, seed + 1000),
    }


def nonfinite_paths(obj, path="result"):
    if isinstance(obj, dict):
        yield from (p for key, value in obj.items() for p in nonfinite_paths(value, f"{path}.{key}"))
    elif isinstance(obj, list):
        yield from (p for i, value in enumerate(obj) for p in nonfinite_paths(value, f"{path}[{i}]"))
    elif isinstance(obj, float) and not math.isfinite(obj):
        yield path


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    """Host, device and install provenance for the receipt."""
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.models.inkling2 import dflash2

    env = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kernel": platform.release(),
        "python": platform.python_version(), "loadavg": list(os.getloadavg()),
        "mlx": mx.__version__, "mlx_lm": importlib.metadata.version("mlx-lm"),
        "generate_py_sha256": sha256_file(Path(mlx_lm.__file__).with_name("generate.py")),
        "dflash2_py_sha256": sha256_file(dflash2.__file__),
        "dflash2_kernels_enabled": getattr(dflash2, "_kernels_enabled", lambda: None)(),
    }
    device = mx.default_device()
    env["device"] = {"type": device.type.name}
    if device.type.name.lower() == "gpu":  # the CPU wheel carries no device table
        info = mx.device_info(device)
        env["device"].update(
            {k: info.get(k) for k in ("device_name", "driver_info", "api_version", "total_memory", "gpu_cores")})

    from mlx_provenance import installed_provenance, native_provenance, provenance_line
    if platform.system() == "Darwin":
        prov = native_provenance()
    elif device.type.name.lower() == "cpu" and os.environ.get("MLX_TEST_UPSTREAM_CPU") == "1":
        prov = native_provenance(upstream_cpu=True)
    else:
        prov = installed_provenance()
    env["provenance"] = {
        "verified": prov["verified"], "dist_version": prov["dist_version"],
        "line": provenance_line(prov),
    }
    return env, prov


def build_target(seed, dtype, *, rule=False):
    """A fresh micro Inkling-2 target; identical weights for an identical seed.

    STQ-4 packs 128-wide tiles, so the harness sizes the target's hidden and
    expert dimensions to 128; the shared micro fixture keeps its 64-wide
    defaults for every other caller.
    """
    import mlx.core as mx
    from mlx_lm.models.inkling2 import Model

    from tests.test_mlx_lm_inkling2_load import micro_model_args

    mx.random.seed(seed)
    target = Model(micro_model_args(hidden_size=128))
    if rule:
        apply_rule_weights(target, seed)
    target.set_dtype(dtype)
    target.eval()
    return target


def apply_rule_weights(target, seed):
    """Rebuild the target as the RULE_TEXT machine with wide logit margins.

    Every block branch is zeroed, so the residual stream carries the previous
    token's embedding; the routed experts keep small random weights so the
    STQ-4 bank and the MoE gather path carry real (nonzero) data through
    every verify forward, and lm_head reads back the next token's embedding.
    Seeded, so two targets built with the same seed are bit-identical.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    mx.random.seed(seed)
    text = target.args.text
    vocab, hidden = int(text.vocab_size), int(text.hidden_size)
    rebuilt = {}
    for key, value in tree_flatten(target.parameters()):
        if not isinstance(value, mx.array):
            continue
        if ".norm." in key or key.endswith(("norm.weight", "layernorm.weight")):
            # RMSNorm weights start at one; zeroing one would zero the whole
            # residual or the readout instead of just a branch.
            continue
        rebuilt[key] = mx.zeros_like(value)
    rows = mx.random.normal((vocab, hidden))
    unit = rows / mx.linalg.norm(rows, axis=-1, keepdims=True)
    for key in list(rebuilt):
        if key == "lm_head.weight":
            rebuilt[key] = mx.roll(unit, 1, axis=0)
        elif key.endswith("embed_tokens.weight"):
            rebuilt[key] = unit
        elif ".experts." in key and key.endswith(
            ("gate_proj.weight", "up_proj.weight", "down_proj.weight")
        ):
            shape = rebuilt[key].shape
            rebuilt[key] = (
                mx.random.normal(shape).astype(mx.float32) * EXPERT_SCALE
            ).astype(rebuilt[key].dtype)
    target.update(tree_unflatten(rebuilt))


def same_weights(a, b):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    pa, pb = dict(tree_flatten(a.parameters())), dict(tree_flatten(b.parameters()))
    return pa.keys() == pb.keys() and all(mx.array_equal(pa[k], pb[k]) for k in pa)


def layerwise_summary(model):
    from mlx import nn
    from mlx.utils import tree_flatten

    packed = {
        path: (int(m.bits), int(m.group_size))
        for path, m in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)
        if isinstance(m, nn.QuantizedLinear)
    }
    stq = {
        path: {"bits": int(m.bits), "mode": m.mode}
        for path, m in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)
        if hasattr(m, "mode") and hasattr(m, "trellis")
    }
    return {
        "quantized_linears": len(packed),
        "bits": sorted({b for b, _ in packed.values()}),
        "group_sizes": sorted({g for _, g in packed.values()}),
        "lm_head_bits": packed["lm_head"][0],
        "stq_modules": stq,
    }


def find_stq_path(model):
    """A routed-expert bank whose tiles STQ-4 packs natively (128 x 128).

    Same module test prepare_mixed uses for switch banks, so whatever bank
    this finds is one the production binder can replace.
    """
    for path, module in sorted(dict(model.named_modules()).items()):
        weight = getattr(module, "weight", None)
        if weight is None or weight.ndim != 3:
            continue
        if not (hasattr(module, "to_quantized") and hasattr(module, "num_experts")):
            continue
        k, n = int(weight.shape[-1]), int(weight.shape[-2])
        if k % 128 == 0 and n % 128 == 0 and path.endswith("down_proj"):
            return path
    raise RuntimeError("no 128-aligned routed-expert down_proj bank for STQ-4")


def install_stq_cpu_inverse(mx, numpy):
    """Upstream CPU stands in for mx.fast.stq_decode with the offline inverse.

    Exactly the shim tests/test_mlx_lm_mixed_decode.py uses for its
    installer-CI case; never installed on a device that has the real op.
    """
    from tests.stq4_fixture import unpack_reference

    def decode(t, u, v, k, n, bits, table, *, out_dtype, stream):
        # _stq_matmul pins the production stream argument; on the CPU wheel
        # the enum exists without a device behind it, exactly like the
        # tests/test_mlx_lm_mixed_decode.py shim asserts.
        assert (stream, bits, table) == (mx.gpu, 4, STQ_MODE), (stream, bits, table)
        bank = unpack_reference(*(numpy.asarray(x)[None, :] for x in (t, u, v)))
        return mx.array(bank[0], dtype=out_dtype)

    decode._omarchy_test_shim = True
    mx.fast.stq_decode = decode


def apply_layerwise_mixed(target, stq_path):
    """Bind the STQ-4 bank, then affine-quantize everything else (oQ3e style).

    prepare_mixed is the production code path: it validates the packed planes
    against the dense bank and replaces the module with the STQ linear the
    patched mlx-lm loader builds for mixed checkpoints. The affine predicate
    is the production 4-bit dominant / 8-bit lm_head+kv policy.
    """
    import mlx.core as mx
    import numpy as np
    from mlx import nn
    from mlx.utils import tree_flatten

    from tests.stq4_fixture import pack

    # The overlay extends the installed mlx package (namespace merge, no
    # __init__), so importing mlx.omarchy_mixed never shadows mlx.core.
    overlay = _ROOT / "overlay" / "python"
    if str(overlay) not in sys.path:
        sys.path.insert(0, str(overlay))
    dense = dict(tree_flatten(target.parameters()))
    # Promote to float32 in mlx before numpy: the 0.34 buffer protocol hands
    # bf16 to numpy as the PEP 3118 code 'oat16', which numpy refuses
    # (dispatch 53016870357, run log). bf16 -> float32 is exact, and this is
    # the same conversion mixed_precision_abba.py already does for 0.34
    # wheels; the old implicit fallback died with the wheel upgrade.
    words, suh, svh = pack(np.asarray(dense[f"{stq_path}.weight"].astype(mx.float32)))
    # A mixed checkpoint stores the packed planes in place of the dense bank,
    # exactly what _stq_planes validates against the module shape.
    weights = {key: value for key, value in dense.items() if key != f"{stq_path}.weight"}
    weights[f"{stq_path}.trellis"] = mx.array(words)
    weights[f"{stq_path}.suh"] = mx.array(suh)
    weights[f"{stq_path}.svh"] = mx.array(svh)
    quantization = {
        "bits": 4, "group_size": 64,
        stq_path: {"bits": 4, "group_size": 128, "mode": STQ_MODE},
    }
    from mlx.omarchy_mixed import prepare_mixed

    overrides = prepare_mixed(target, weights, quantization)
    nn.quantize(target, class_predicate=make_mixed_predicate(nn))
    assert stq_path in overrides and overrides[stq_path] is False, overrides
    return {"path": stq_path, "mode": STQ_MODE, "bits": 4, "group_size": 128}


def measure_transitions(target, vocab):
    """The dense target's greedy next token after each token id (measured).

    One teacher-forced forward over [b, b] rows for every b in the vocab;
    the last row's argmax is the target's own transition. The rule mode's
    drafter learns this table, so the drafter never assumes the construction
    and a quantized arm that moves a transition fails exact-match parity.
    """
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    ids = mx.array([[b, b] for b in range(vocab)])
    logits = target(ids, cache=make_prompt_cache(target))  # [rows, 2, vocab]
    last = logits[:, -1].astype(mx.float32)
    return [int(t) for t in mx.argmax(last, axis=-1).tolist()]


def build_drafter(target, work):
    """Random-init micro DFlash2 drafter, saved and loaded the exercise_g24 way."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models.inkling2.dflash2 import (
        Inkling2DFlash2,
        _normalize_dflash2_config,
        load_dflash2,
    )

    text = target.args.text
    cfg = dflash2_config(text.hidden_size, text.vocab_size)
    dmodel = Inkling2DFlash2(_normalize_dflash2_config(cfg))
    dmodel.set_dtype(target.lm_head.scales.dtype)
    dweights = {k.removesuffix(".weight") if "codebook" in k else k: v
                for k, v in tree_flatten(dmodel.parameters())}
    mx.save_safetensors(str(work / "model.safetensors"), dweights)
    (work / "config.json").write_text(json.dumps(cfg))
    draft = load_dflash2(target, work)
    vocab = work / "draft.bin"
    vocab.write_bytes(struct.pack(f"<{DRAFT_VOCAB}i", *range(DRAFT_VOCAB)))
    return draft, vocab


def make_tokenizer(TokenizerWrapper):
    """Ids in, ids out: no EOS, no detokenized text (the exercise_g24 shim)."""
    class Detokenizer:
        last_segment = ""

        def add_token(self, token):
            self.last_segment = str(token)

        def finalize(self):
            self.last_segment = ""

    class Tokens(TokenizerWrapper):
        eos_token_ids: ClassVar[set] = set()  # class attrs: the wrapper's properties are read-only
        detokenizer: ClassVar[Detokenizer] = Detokenizer()

        def __init__(self):
            pass
    return Tokens()


def count_draft_calls(draft):
    """Wrap the drafter's block so each leg records whether it proposed inside the decode."""
    calls = [0]
    real = draft.draft_block

    def counting(*args, **kwargs):
        calls[0] += 1
        return real(*args, **kwargs)
    draft.draft_block = counting
    return calls


def time_decode(rows, max_tokens, synchronize):
    """Time a single lazy stream, excluding prompt processing and token one."""
    synchronize()
    start = time.perf_counter()
    first = next(rows, None)
    first_at = time.perf_counter()
    tail = list(rows)
    synchronize()
    elapsed = time.perf_counter() - first_at
    if first is None or len(tail) != max_tokens - 1:
        raise ValueError(f"incomplete decode: expected {max_tokens} tokens")
    if elapsed <= 0:
        raise ValueError("nonpositive decode duration")
    return {
        "tokens": max_tokens,
        "ttft_s": first_at - start,
        "decode_tokens": len(tail),
        "decode_s": elapsed,
        "tok_s": len(tail) / elapsed,
        "tokens_from_draft": sum(bool(row.from_draft) for row in tail),
    }, [int(first.token)] + [int(row.token) for row in tail]


def parity(target_a, target_b, reference, generated):
    """B against A's reference tokens."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    seq = mx.array(PROMPT + reference)[None]
    la = target_a(seq, cache=make_prompt_cache(target_a))[0].astype(mx.float32)
    lb = target_b(seq, cache=make_prompt_cache(target_b))[0].astype(mx.float32)
    rows = mx.arange(len(PROMPT) - 1, len(PROMPT) + len(reference) - 1)  # rows predicting reference[i]
    la, lb = la[rows], lb[rows]
    nexts = mx.array(reference)
    cosine = mx.sum(la * lb, axis=-1) / (mx.linalg.norm(la, axis=-1) * mx.linalg.norm(lb, axis=-1))
    prefix = prefix_match(reference, generated)
    return {
        "prefix_match_tokens": prefix,
        "prefix_match_ratio": prefix / len(reference),
        "teacher_forced_top1_agreement": float((lb.argmax(axis=-1) == nexts).mean()),
        "teacher_forced_top1_agreement_ceiling": float((la.argmax(axis=-1) == nexts).mean()),
        "logit_cosine_mean": float(cosine.mean()),
    }


def benchmark(args):
    env, prov = environment()
    print(env["provenance"]["line"])
    if prov["verified"] != "match":
        print(f"REFUSING TO EMIT NUMBERS: provenance is {prov['verified']}: {prov.get('mismatch')}",
              file=sys.stderr)
        return 3
    if os.environ.get("MLX_OMARCHY_PROMPT_LOOKUP", "") not in ("", "0"):
        print("Unset MLX_OMARCHY_PROMPT_LOOKUP for the plain baseline", file=sys.stderr)
        return 3

    import mlx.core as mx
    from mlx_lm.generate import generation_stream, stream_generate
    from mlx_lm.tokenizer_utils import TokenizerWrapper

    # Upstream CPU GatherMM only implements float32. This explicit CI mode
    # exercises the full loop but cannot produce a GPU benchmark result.
    smoke = mx.default_device().type == mx.cpu
    if smoke and os.environ.get("MLX_TEST_UPSTREAM_CPU") != "1":
        print("GPU required (MLX_TEST_UPSTREAM_CPU=1 is for CI only)", file=sys.stderr)
        return 3
    if smoke and hasattr(mx.fast, "stq_decode") and getattr(mx.fast.stq_decode, "_omarchy_real", True):
        print("CPU smoke mode requires upstream MLX (no real stq_decode)", file=sys.stderr)
        return 3
    dtype = mx.float32 if smoke else mx.bfloat16
    rule = bool(args.rule_target)
    target_a = build_target(args.seed, dtype, rule=rule)
    target_b = build_target(args.seed, dtype, rule=rule)
    if not same_weights(target_a, target_b):
        print("REFUSING TO EMIT NUMBERS: the two arms did not build identical weights", file=sys.stderr)
        return 3
    import numpy as np

    if smoke:
        install_stq_cpu_inverse(mx, np)
    stq_path = find_stq_path(target_b)
    stq_info = apply_layerwise_mixed(target_b, stq_path)
    layerwise = layerwise_summary(target_b)
    if layerwise["bits"] != [4, 8] or layerwise["lm_head_bits"] != 8:
        print(f"Unexpected layerwise quantization: {layerwise}", file=sys.stderr)
        return 3
    if not layerwise["stq_modules"] or stq_path not in layerwise["stq_modules"]:
        print(f"STQ bank {stq_path} was not bound: {layerwise['stq_modules']}", file=sys.stderr)
        return 3
    tokenizer = make_tokenizer(TokenizerWrapper)
    prompt = mx.array(PROMPT)
    text = target_a.args.text

    with tempfile.TemporaryDirectory() as tmp:
        draft, draft_vocab = build_drafter(target_b, Path(tmp))
        vocab = int(text.vocab_size)
        if rule:
            # Measure the target's own greedy next token for every preceding
            # token; the drafter learns that measured table, not an assumed
            # rule, so any transition the quantized arm moves fails parity.
            table = measure_transitions(target_a, vocab)
            suffix = MarkovSuffixModel().fit_rule(lambda _left, right, t=table: t[right], vocab)
        else:
            suffix = MarkovSuffixModel().fit(PROMPT)
        attach_suffix_model(draft, suffix)
        calls = count_draft_calls(draft)
        spec = {"draft_model": draft, "draft_vocab": draft_vocab, "prompt_copy": True, "gate": False}

        def leg(arm):
            suffix.calls = calls[0] = 0
            model, extra = (target_a, {}) if arm == "A" else (target_b, spec)
            rows = stream_generate(model, tokenizer, prompt, max_tokens=args.tokens, **extra)
            row, tokens = time_decode(rows, args.tokens, lambda: mx.synchronize(generation_stream))
            row.update(arm=arm, suffix_calls=suffix.calls, neural_calls=calls[0])
            if arm == "B" and not suffix.calls:
                raise RuntimeError("B did not run DFlash2 suffix drafting")
            if arm == "A" and (suffix.calls or calls[0] or row["tokens_from_draft"]):
                raise RuntimeError("A unexpectedly drafted tokens")
            return row, tokens

        reference = None
        for _ in range(args.warmup):  # untimed; A's run is the BF16 reference
            _, reference = leg("A")
            _, generated = leg("B")
        scores = parity(target_a, target_b, reference, generated)
        mx.synchronize()
        legs = []
        for index, arm in enumerate(leg_plan(args.cycles)):
            row, _ = leg(arm)
            row["index"] = index
            legs.append(row)
            print(f"leg {index:2d} {arm} {row['tok_s']:.2f} decode tok/s suffix_calls={row['suffix_calls']}")
    exact = scores["prefix_match_tokens"] == len(reference)
    if rule and not exact:
        print(
            "REFUSING TO EMIT NUMBERS: the rule target diverged under draft+verify "
            f"({scores['prefix_match_tokens']} of {len(reference)} tokens); "
            "quantization must stay argmax-exact by construction",
            file=sys.stderr,
        )
        return 1
    drafted = sum(row["tokens_from_draft"] for row in legs if row["arm"] == "B")
    decode_tokens = sum(row["decode_tokens"] for row in legs if row["arm"] == "B")
    acceptance = drafted / decode_tokens if decode_tokens else 0.0

    result = {
        "schema": SCHEMA,
        "measurement": "micro Inkling-2 decode tok/s: (tokens - 1) / seconds after first token",
        "environment": env,
        "config": {
            "prompt": PROMPT, "max_tokens": args.tokens, "cycles": args.cycles,
            "warmup_runs_per_arm": args.warmup, "bootstrap_iterations": args.bootstrap, "seed": args.seed,
            "target": {"hidden_size": text.hidden_size, "num_hidden_layers": text.num_hidden_layers,
                       "vocab_size": text.vocab_size, "init": f"random, mx.random.seed({args.seed})",
                       "weight_dtype": str(target_a.lm_head.weight.dtype)},
            "layerwise": layerwise,
            "mixed": {"stq": stq_info, "affine_predicate": "4-bit dominant, 8-bit lm_head and k/v, gates native",
                      "binder": "mlx.omarchy_mixed.prepare_mixed",
                      "cpu_stq_inverse": bool(smoke)},
            "rule_target": {"enabled": rule,
                            "construction": RULE_TEXT if rule else None,
                            "drafter_fit": "fit_rule over the transition table measured "
                                           "from the dense target" if rule
                            else "MarkovSuffixModel(order=2).fit(prompt)"},
            "draft": {"config": dflash2_config(text.hidden_size, text.vocab_size), "vocab": DRAFT_VOCAB,
                      "load": "load_dflash2 defaults (quant_bits=8, group_size=64)"},
            "arm_A": "stream_generate(plain_target, prompt, max_tokens)",
            "arm_B": "stream_generate(layerwise_target, prompt, draft_model=dflash2, draft_vocab, "
                     "prompt_copy=True, gate=False, max_tokens)",
        },
        "legs": legs,
        "summary": summarize(legs, args.bootstrap, args.seed),
        "parity": {**scores, "exact_match": exact},
        "speculative_acceptance_rate_b": acceptance,
    }
    bad = list(nonfinite_paths(result))
    if bad:
        print(f"REFUSING TO EMIT NUMBERS: non-finite values at {bad}", file=sys.stderr)
        return 2
    result["valid_for_comparison"] = not smoke
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print("parity: " + json.dumps(scores, sort_keys=True))
    print("summary: " + json.dumps(result["summary"], sort_keys=True))
    return 0


def self_test():
    assert leg_plan(2) == ["A", "B", "B", "A", "A", "B", "B", "A"]
    legs = [{"arm": arm, "tok_s": rate} for arm, rate in zip(leg_plan(1), (10.0, 8.0, 8.0, 10.0))]
    summary = summarize(legs, 200, 0)
    assert summary["A"]["mean_tps_bootstrap"]["mean"] == 10.0
    assert summary["ratio_b_over_a_bootstrap"]["mean"] == 0.8
    assert summary["ratio_b_over_a_bootstrap"]["low"] <= 0.8 <= summary["ratio_b_over_a_bootstrap"]["high"]
    try:
        summarize(legs[:1], 200, 0)
        raise AssertionError("an unbalanced plan must be refused")
    except ValueError:
        pass
    assert prefix_match([1, 2, 3, 4], [1, 2, 5, 4]) == 2 and prefix_match([1], [1]) == 1
    cycle = MarkovSuffixModel().fit_rule(lambda _left, right: (right + 1) % 8, 8)
    assert cycle.propose([3, 4], 3) == [5, 6, 7] and cycle.propose([6, 7], 3) == [0, 1, 2]
    cfg = dflash2_config(64, 128)
    assert cfg["mask_token_id"] == 127 and cfg["transformer_layer_config"]["vocab_size"] == 128
    assert list(nonfinite_paths({"a": [1.0, float("nan")]})) == ["result.a[1]"]
    print("self-test: OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cycles", type=int, default=5, help="ABBA cycles; one cycle is A,B,B,A")
    parser.add_argument("--tokens", type=int, default=128, help="max_tokens per decode invocation")
    parser.add_argument("--warmup", type=int, default=1, help="untimed full runs per arm before the legs")
    parser.add_argument("--bootstrap", type=int, default=10000, help="bootstrap resamples for the CIs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rule-target", action="store_true",
                        help="build the ascending-cycle rule target and fit the drafter on its rule")
    parser.add_argument("--out", type=Path, help="write the full JSON result here")
    parser.add_argument("--self-test", action="store_true", help="offline checks, no mlx or model")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return 0
    if args.out is None:
        parser.error("--out is required")
    if args.cycles < 1 or args.tokens < 1 + DRAFT_MIN or args.warmup < 1:
        parser.error(f"--cycles >= 1, --tokens >= {1 + DRAFT_MIN} and --warmup >= 1 are required")
    if args.bootstrap < 100:
        parser.error("--bootstrap must be at least 100")
    return benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
