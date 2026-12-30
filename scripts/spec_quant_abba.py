#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""G24: BF16 plain decode (A) against the combined path (B) in matched ABBA legs.

A is plain greedy decode. B uses the same checkpoint with oQ3e and STQ-4
expert banks. With local checkpoints B verifies neural DFlash2 proposals
over the full vocabulary. With the default micro fixture B uses a Markov
suffix model with prompt copy and neural DFlash2 for short tails. Calibrate
the suffix model once on independent contexts scored by B only, before
warmup; report that cost separately. Neither arm's continuations are
training data. Both arms use the same MLX build and token budget.

tok/s counts only tokens AFTER the first, through generation stream drain.
Each ABBA cycle uses one distinct prompt. Bootstrap entire matched cycles,
not individual tokens or duplicate runs. Exact match compares the timed
continuations with their BF16 counterparts, requiring equal anchors too.
The random-init micro Inkling-2 fixture is not a trained serving model.
A qualifying GPU run requires at least five cycles and 128 tokens. Exit 1
after writing the receipt if the aggregate B/A rate is below 2x or the
95% lower exact-match bound is below 1. CPU tests never qualify. A BF16
reconstruction from low-bit weights is diagnostic, not a native baseline.

Run from a checkout with patched mlx-lm and the test dependencies:
    python3 scripts/spec_quant_abba.py --cycles 5 --tokens 128 --out result.json
    python3 scripts/spec_quant_abba.py --target DIR --bf16-origin native \\
        --drafter DIR --prompt-ids prompts.json --out result.json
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
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT), str(_ROOT / "scripts")]
import numpy as np
from mixed_precision_abba import leg_plan

from omarchy_mlx.dflash2_suffix import DRAFT_MIN, MarkovSuffixModel, attach_suffix_model

SCHEMA = "spec-quant-abba/4"
PROMPT = [1, 2, 3, 4, 5, 6, 7]
DRAFT_VOCAB = 32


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


def summarize(legs, iterations, seed):
    """Paired percentile bootstrap, using emitted tokens / total decode time."""
    if not legs or [r["arm"] for r in legs] != leg_plan(len(legs) // 4):
        raise ValueError("expected complete ABBA cycles")
    cycles = []
    prompts = set()
    for i in range(0, len(legs), 4):
        group = legs[i:i + 4]
        prompt = tuple(group[0]["prompt"])
        if prompt in prompts or any(tuple(r["prompt"]) != prompt for r in group):
            raise ValueError("each ABBA cycle needs one distinct matched prompt")
        prompts.add(prompt)
        count = group[0]["decode_tokens"]
        if count < 1 or any(r["decode_tokens"] != count for r in group):
            raise ValueError("mismatched decode budgets")
        if any(not math.isfinite(r["decode_s"]) or r["decode_s"] <= 0 for r in group):
            raise ValueError("invalid decode duration")
        a, b, b2, a2 = group
        # Do not let a lucky match against an unstable baseline count as parity.
        exact = len({(r["first_token"], r["decode_sha256"]) for r in group}) == 1
        cycles.append((2 * count, a["decode_s"] + a2["decode_s"],
                       b["decode_s"] + b2["decode_s"], exact))

    data = np.asarray(cycles, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(data), size=(iterations, len(data)))
    # The first row is the point estimate; all metrics use the same resamples.
    tokens, a_time, b_time, matches = np.vstack((data.sum(0), data[draws].sum(1))).T

    def ci(samples):
        low, high = np.percentile(samples[1:], [2.5, 97.5])
        return {"mean": float(samples[0]), "low": float(low), "high": float(high)}

    return {
        "cycles": len(cycles),
        "bootstrap_unit": "matched ABBA prompt",
        "confidence": 0.95,
        "A": {"effective_tps_bootstrap": ci(tokens / a_time)},
        "B": {"effective_tps_bootstrap": ci(tokens / b_time)},
        "ratio_b_over_a_bootstrap": ci(a_time / b_time),
        "exact_match_bootstrap": ci(matches / len(cycles)),
    }


def gate(summary, valid):
    return {
        "valid_for_comparison": valid,
        "speedup_at_least_2x": summary["ratio_b_over_a_bootstrap"]["mean"] >= 2,
        "exact_match_parity": summary["exact_match_bootstrap"]["low"] == 1,
    }


def nonfinite_paths(obj, path="result"):
    if isinstance(obj, dict):
        yield from (p for key, value in obj.items() for p in nonfinite_paths(value, f"{path}.{key}"))
    elif isinstance(obj, list):
        yield from (p for i, value in enumerate(obj) for p in nonfinite_paths(value, f"{path}[{i}]"))
    elif isinstance(obj, float) and not math.isfinite(obj):
        yield path


def sha256_file(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def checkpoint_digest(path, pattern):
    """Digest a local config and its ordered weight shards without retaining paths."""
    files = [path / "config.json", *sorted(path.glob(pattern))]
    if len(files) == 1:
        raise ValueError("no local checkpoint shards")
    return hashlib.sha256("".join(map(sha256_file, files)).encode()).hexdigest()


def environment():
    """Host, device and install provenance for the receipt."""
    import mlx.core as mx
    import mlx_lm
    from mlx import omarchy_mixed
    from mlx_lm.models.inkling2 import dflash2

    env = {
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "kernel": platform.release(),
        "python": platform.python_version(), "loadavg": list(os.getloadavg()),
        "mlx": mx.__version__, "mlx_lm": importlib.metadata.version("mlx-lm"),
        "generate_py_sha256": sha256_file(Path(mlx_lm.__file__).with_name("generate.py")),
        "dflash2_py_sha256": sha256_file(dflash2.__file__),
        "mixed_py_sha256": sha256_file(omarchy_mixed.__file__),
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


def build_targets(seed, dtype, work):
    """Derive both checkpoints from one set of tensors, then use the real loader."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models.inkling2 import Model, ModelArgs
    from mlx_lm.utils import load_model

    from tests.test_mlx_lm_inkling2_load import micro_text_config

    # PAIR1 requires H128 on both axes. Do not pad or crop a timed matmul.
    config = {"model_type": "inkling2_loop", "text_config": dict(micro_text_config(), hidden_size=128)}
    mx.random.seed(seed)
    source = Model(ModelArgs.from_dict(config))
    source.set_dtype(dtype)
    weights = dict(tree_flatten(source.parameters()))

    def load(arm, cfg):
        path = work / arm
        path.mkdir()
        (path / "config.json").write_text(json.dumps(cfg))
        checkpoint = path / "model.safetensors"
        mx.save_safetensors(str(checkpoint), weights)
        model, _ = load_model(path)
        return model, sha256_file(checkpoint)

    plain, sha_a = load("A", config)
    quant = pack_banks(weights)
    mixed, sha_b = load("B", dict(config, quantization=quant))
    check_banks(mixed, quant)
    if sha_a == sha_b or plain.lm_head.weight.dtype != dtype:
        raise RuntimeError("expected distinct packed and dense checkpoints")
    return plain, mixed, {"quantization": quant, "A_sha256": sha_a, "B_sha256": sha_b}


def pack_banks(weights):
    """Replace three dense banks in a private parameter map, not in A."""
    import mlx.core as mx

    from tests.stq4_fixture import pack

    affine = {"bits": 3, "group_size": 64, "mode": "affine"}
    stq = {"bits": 4, "group_size": 128, "mode": "pair1-w16-v1"}
    quant = dict(affine)
    for layer, layout in ((0, affine), (11, stq), (23, affine)):
        path = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
        quant[path] = layout
        weight = weights.pop(f"{path}.weight")
        if layout == affine:
            keys = ("weight", "scales", "biases")
            planes = mx.quantize(weight, **layout)
        else:
            keys = ("trellis", "suh", "svh")
            if any(d % 128 for d in weight.shape[-2:]):
                raise ValueError("PAIR1 requires H128-aligned banks")
            # Bound the offline encoder's candidate table on full-size banks.
            chunk = max(1, (1 << 18) // math.prod(weight.shape[-2:]))
            parts = [pack(np.asarray(weight[i:i + chunk].astype(mx.float32)))
                     for i in range(0, len(weight), chunk)]
            planes = (mx.array(np.concatenate(part)) for part in zip(*parts, strict=True))
        for key, plane in zip(keys, planes, strict=True):
            weights[f"{path}.{key}"] = plane
    return quant


def check_banks(mixed, quant):
    modules = dict(mixed.named_modules())
    for path, layout in quant.items():
        if not isinstance(layout, dict):
            continue
        module = modules[path]
        if layout["mode"] == "affine":
            ok = (module.bits, module.group_size, module.mode) == (3, 64, "affine")
        else:
            ok = (module.bits, module.mode) == (4, "pair1-w16-v1") and "weight" not in module
        if not ok:
            raise RuntimeError(f"wrong mixed layout for {path}")


def load_dense_pair(path, work):
    """Load A strictly and share its unmodified tensors with B, not two 53 GB copies."""
    import mlx.core as mx
    from mlx import nn
    from mlx.omarchy_mixed import prepare_mixed
    from mlx.utils import tree_flatten
    from mlx_lm.models.inkling2 import Model
    from mlx_lm.utils import load_model

    config = json.loads((path / "config.json").read_text())
    if (config.get("model_type") != "inkling2_loop" or "model_file" in config
            or any(c.get(k) for c in (config, config.get("text_config", {}))
                   for k in ("quantization", "quantization_config"))):
        raise ValueError("expected a dense Inkling-2 checkpoint without custom code")
    plain, _ = load_model(path, strict=True, lazy=True)
    weights = dict(tree_flatten(plain.parameters()))
    # Inkling protects small FP32 controller and router tensors. Never allow
    # an integer expert bank (even if the config advertises a BF16 model).
    if (plain.lm_head.weight.dtype != mx.bfloat16
            or any(w.dtype not in (mx.bfloat16, mx.float32)
                   or (".mlp.experts." in name and w.dtype != mx.bfloat16)
                   for name, w in weights.items())):
        raise ValueError("expected a BF16 head and dense BF16 expert banks")
    mx.eval(plain.parameters())
    digest = checkpoint_digest(path, "model*.safetensors")
    quant = pack_banks(weights)
    mixed = Model(plain.args)
    overrides = prepare_mixed(mixed, weights, quant)
    nn.quantize(mixed, class_predicate=lambda name, _: overrides.get(name, False))
    mixed.load_weights(list(weights.items()), strict=True)
    mixed.eval()
    mx.eval(mixed.parameters())
    check_banks(mixed, quant)
    delta = work / "packed.safetensors"
    mx.save_safetensors(str(delta), {name: w for name, w in weights.items()
                                     if name.rpartition(".")[0] in quant})
    return plain, mixed, {"quantization": quant, "A_sha256": digest,
                          "B_packed_delta_sha256": sha256_file(delta)}


def read_prompts(path, cycles, vocab):
    prompts = json.loads(path.read_text())
    if (not isinstance(prompts, list) or len(prompts) != cycles
            or any(not isinstance(row, list) or not row
                   or any(type(t) is not int or not 0 <= t < vocab for t in row) for row in prompts)
            or len(set(map(tuple, prompts))) != cycles):
        raise ValueError("expected one distinct, nonempty list of valid token IDs per cycle")
    return prompts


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
    dmodel.set_dtype(target.lm_head.weight.dtype)
    dweights = {k.removesuffix(".weight") if "codebook" in k else k: v
                for k, v in tree_flatten(dmodel.parameters())}
    mx.save_safetensors(str(work / "model.safetensors"), dweights)
    (work / "config.json").write_text(json.dumps(cfg))
    draft = load_dflash2(target, work)
    vocab = work / "draft.bin"
    vocab.write_bytes(struct.pack(f"<{DRAFT_VOCAB}i", *range(DRAFT_VOCAB)))
    return draft, vocab


def calibrate_suffix(mixed):
    """Distill next-token modes, not transitions in the random input rows."""
    import mlx.core as mx

    mx.synchronize()
    start = time.perf_counter()
    seed = 24001
    rng = np.random.default_rng(seed)
    vocab = mixed.args.text.vocab_size
    rows = np.stack([rng.permutation(vocab) for _ in range(8)]).reshape(-1, 32).astype("<u4")
    suffix = MarkovSuffixModel(order=2)
    for row in rows.tolist():
        predictions = mx.argmax(mixed(mx.array([row])), axis=-1)[0].tolist()
        for i, token in enumerate(predictions):
            suffix.learn(row[:i + 1], token)
    mx.synchronize()
    return suffix, {
        "source": "packed B next-token argmax on independent vocabulary permutations",
        "seed": seed, "sequences": len(rows), "length": rows.shape[1],
        "input_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
        "seconds": time.perf_counter() - start,
    }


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

    # The upstream CPU fixture supplies test-only STQ and GatherMM oracles.
    # Neither can produce a qualifying GPU benchmark result.
    smoke = mx.default_device().type == mx.cpu
    if smoke and os.environ.get("MLX_TEST_UPSTREAM_CPU") != "1":
        print("GPU required (MLX_TEST_UPSTREAM_CPU=1 is for CI only)", file=sys.stderr)
        return 3
    if smoke:
        env["test_oracles"] = ["CPU PAIR1 inverse", "BF16 expert selection + batched matmul"]
    if not hasattr(mx.fast, "stq_decode"):
        print("Missing Vulkan stq_decode (CPU tests must install the fixture inverse)", file=sys.stderr)
        return 3
    tokenizer = make_tokenizer(TokenizerWrapper)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if args.target:
            from mlx_lm.models.inkling2.dflash2 import load_dflash2

            target_a, target_b, layerwise = load_dense_pair(args.target, work)
            text = target_a.args.text
            prompts = read_prompts(args.prompt_ids, args.cycles, text.unpadded_vocab_size)
            init = f"local dense BF16 ({args.bf16_origin})"
            # No micro shortlist, prompt copier or Markov override. The
            # checkpoint's own DFlash2 block proposes on every verify pass.
            draft_info = {"sha256": checkpoint_digest(args.drafter, "*.safetensors"),
                          "vocab": text.unpadded_vocab_size, "suffix_mode": "neural"}
            draft = load_dflash2(target_b, args.drafter)
            draft_info.update(block_size=draft.block_size, target_layer_ids=draft.target_layer_ids)
            spec = {"draft_model": draft, "prompt_copy": False, "gate": False}
        else:
            target_a, target_b, layerwise = build_targets(args.seed, mx.bfloat16, work)
            text = target_a.args.text
            prompts = [[(t + i) % text.vocab_size for t in PROMPT] for i in range(args.cycles)]
            init = f"random, mx.random.seed({args.seed})"
            draft, draft_vocab = build_drafter(target_b, work)
            draft_info = {"config": dflash2_config(text.hidden_size, text.vocab_size), "vocab": DRAFT_VOCAB,
                          "suffix_model": "MarkovSuffixModel(order=2)", "suffix_mode": args.suffix_mode}
            spec = {"draft_model": draft, "draft_vocab": draft_vocab, "prompt_copy": True, "gate": False}
        calls = count_draft_calls(draft)

        calibrated = calibration = None
        if args.suffix_mode == "calibrated":
            calibrated, calibration = calibrate_suffix(target_b)
            attach_suffix_model(draft, calibrated)

        def leg(arm, ids):
            prompt = mx.array(ids)
            stats = {}
            suffix = calibrated
            if args.suffix_mode == "prompt" and arm == "B":
                suffix = MarkovSuffixModel().fit(ids)
                attach_suffix_model(draft, suffix)
            before = suffix.calls if suffix is not None else 0
            calls[0] = 0
            model, extra = (target_a, {}) if arm == "A" else (target_b, dict(spec, verify_stats=stats))
            rows = stream_generate(model, tokenizer, prompt, max_tokens=args.tokens, **extra)
            row, tokens = time_decode(rows, args.tokens, lambda: mx.synchronize(generation_stream))
            suffix_calls = suffix.calls - before if suffix is not None else 0
            # Do not export user-supplied prompt text or token IDs.
            prompt_key = hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest() if args.target else ids
            row.update(arm=arm, prompt=prompt_key, suffix_calls=suffix_calls, neural_calls=calls[0],
                       verify=stats, first_token=tokens[0],
                       decode_sha256=hashlib.sha256(np.asarray(tokens[1:], dtype="<u4").tobytes()).hexdigest())
            if arm == "B" and (not stats.get("stq_decodes") or stats["rows"] <= stats["passes"]):
                raise RuntimeError("B did not run multi-row mixed DFlash2 verification")
            if arm == "B" and args.target and not calls[0]:
                raise RuntimeError("the local DFlash2 drafter did not propose")
            if arm == "A" and (suffix_calls or calls[0] or row["tokens_from_draft"]):
                raise RuntimeError("A unexpectedly drafted tokens")
            return row

        for _ in range(args.warmup):
            leg("A", prompts[0])
            leg("B", prompts[0])
        mx.synchronize()
        legs = []
        for index, arm in enumerate(leg_plan(args.cycles)):
            row = leg(arm, prompts[index // 4])
            row["index"] = index
            legs.append(row)
            print(f"leg {index:2d} {arm} {row['tok_s']:.2f} decode tok/s verify={row['verify']}")

    result = {
        "schema": SCHEMA,
        "measurement": "Inkling-2 decode tok/s: (tokens - 1) / seconds after first token",
        "environment": env,
        "config": {
            "max_tokens": args.tokens, "cycles": args.cycles,
            "warmup_runs_per_arm": args.warmup, "bootstrap_iterations": args.bootstrap, "seed": args.seed,
            "target": {"hidden_size": text.hidden_size, "num_hidden_layers": text.num_hidden_layers,
                       "vocab_size": text.vocab_size, "init": init, "bf16_origin": args.bf16_origin or "fixture",
                       "weight_dtype": str(target_a.lm_head.weight.dtype)},
            "layerwise": layerwise,
            "draft": {**draft_info, "calibration": calibration,
                      "load": "load_dflash2 defaults (quant_bits=8, group_size=64)"},
            "arm_A": "stream_generate(plain_target, prompt, max_tokens)",
            "arm_B": "stream_generate(layerwise_target, prompt, draft_model=dflash2, "
                     f"prompt_copy={spec['prompt_copy']}, gate=False, max_tokens)",
        },
        "legs": legs,
        "summary": summarize(legs, args.bootstrap, args.seed),
    }
    bad = list(nonfinite_paths(result))
    if bad:
        print(f"REFUSING TO EMIT NUMBERS: non-finite values at {bad}", file=sys.stderr)
        return 2
    result["valid_for_comparison"] = (not smoke and args.bf16_origin != "reconstructed"
                                      and args.cycles >= 5 and args.tokens >= 128)
    result["gate"] = gate(result["summary"], result["valid_for_comparison"])
    result["passed"] = all(result["gate"].values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print("summary: " + json.dumps(result["summary"], sort_keys=True))
    print("gate: " + json.dumps(result["gate"], sort_keys=True))
    return 0 if smoke or result["passed"] else 1


def self_test():
    assert leg_plan(2) == ["A", "B", "B", "A", "A", "B", "B", "A"]
    legs = [{"arm": arm, "decode_s": seconds, "prompt": PROMPT, "first_token": 1,
             "decode_tokens": 10, "decode_sha256": "same"}
            for arm, seconds in zip(leg_plan(1), (1.0, 1.25, 1.25, 1.0))]
    summary = summarize(legs, 200, 0)
    assert summary["A"]["effective_tps_bootstrap"]["mean"] == 10.0
    assert summary["ratio_b_over_a_bootstrap"]["mean"] == 0.8
    assert summary["exact_match_bootstrap"]["low"] == 1
    try:
        summarize(legs[:1], 200, 0)
        raise AssertionError("an unbalanced plan must be refused")
    except ValueError:
        pass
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
    parser.add_argument("--suffix-mode", choices=("calibrated", "prompt"),
                        help="micro fixture: frozen mixed-only calibration (default) or prompt-only control")
    parser.add_argument("--target", type=Path, help="local dense Inkling-2 directory")
    parser.add_argument("--bf16-origin", choices=("native", "reconstructed"),
                        help="disclose whether the dense weights came from a quantized release")
    parser.add_argument("--drafter", type=Path, help="matching local DFlash2 directory")
    parser.add_argument("--prompt-ids", type=Path, help="JSON array of prompt token lists, one per cycle")
    parser.add_argument("--out", type=Path, help="write the full JSON result here")
    parser.add_argument("--self-test", action="store_true", help="offline checks, no mlx or model")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return 0
    if args.out is None:
        parser.error("--out is required")
    local = (args.target, args.bf16_origin, args.drafter, args.prompt_ids)
    if any(local):
        if not all(local) or args.suffix_mode:
            parser.error("supply --target, --bf16-origin, --drafter and --prompt-ids together, without --suffix-mode")
        if not args.target.is_dir() or not args.drafter.is_dir() or not args.prompt_ids.is_file():
            parser.error("local checkpoints and prompt IDs must already exist")
    elif not args.suffix_mode:
        args.suffix_mode = "calibrated"
    if not 1 <= args.cycles <= 128 or args.tokens < 1 + DRAFT_MIN or args.warmup < 1:
        parser.error(f"1 <= --cycles <= 128, --tokens >= {1 + DRAFT_MIN} and --warmup >= 1 are required")
    if args.bootstrap < 100:
        parser.error("--bootstrap must be at least 100")
    return benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
