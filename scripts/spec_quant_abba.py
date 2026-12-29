#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""G24: BF16 plain decode (A) against the combined path (B) in matched ABBA legs.

B is the same target with mixed-precision layerwise weights, decoded by ONE
``stream_generate`` call that carries the DFlash2 drafter, its draft shortlist
and prompt-copy proposals -- the construction ``exercise_g24`` pins in
tests/test_maya_generation.py. Speculative decode is greedy-exact, so any
parity loss against A's reference is quantization loss.

Arms share weights (one seed), prompt, ``--tokens`` and the decode API, so
drift lands on both arms. tok/s is ``--tokens`` over wall time between
``mx.synchronize()`` calls, prompt included. Parity: the free-running prefix
before B first diverges from A's reference, teacher-forced greedy top-1
agreement and mean logit cosine over the reference (A's own teacher-forced
agreement is the ceiling).

shortcut: the target is the micro random-init Inkling-2 from
tests/test_mlx_lm_inkling2_load.py (hidden 64, vocab 128), because no public
BF16 Inkling-2-Mini checkpoint exists; its rates are harness evidence, not a
serving rate. Upgrade to a real BF16 checkpoint when one is published.

Leg order and bootstrap CIs come from mixed_precision_abba.py.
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

SCHEMA = "spec-quant-abba/1"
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
        "host": platform.node(), "kernel": platform.release(),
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
    try:
        env["boot_id"] = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        env["boot_id"] = "not captured"

    from mlx_provenance import installed_provenance, provenance_line
    prov = installed_provenance()
    env["provenance"] = {
        "verified": prov["verified"], "dist_version": prov["dist_version"],
        "line": provenance_line(prov),
    }
    return env, prov


def build_target(seed):
    """A fresh BF16 micro Inkling-2 target; identical weights for an identical seed."""
    import mlx.core as mx
    from mlx_lm.models.inkling2 import Model

    from tests.test_mlx_lm_inkling2_load import micro_model_args

    mx.random.seed(seed)
    target = Model(micro_model_args())
    target.eval()
    return target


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
    return {
        "quantized_linears": len(packed),
        "bits": sorted({b for b, _ in packed.values()}),
        "group_sizes": sorted({g for _, g in packed.values()}),
        "lm_head_bits": packed["lm_head"][0],
    }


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


def decode(stream_generate, model, tokenizer, max_tokens, **spec):
    """One decode invocation: its tokens, synchronized tok/s and drafted-token count."""
    import mlx.core as mx

    mx.synchronize()
    start = time.perf_counter()
    rows = list(stream_generate(model, tokenizer, mx.array(PROMPT), max_tokens=max_tokens, **spec))
    mx.synchronize()
    elapsed = time.perf_counter() - start
    return ([int(row.token) for row in rows],
            len(rows) / elapsed,
            sum(bool(getattr(row, "from_draft", False)) for row in rows))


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
    if prov["verified"] not in ("match", "no-metadata"):
        print(f"REFUSING TO EMIT NUMBERS: provenance is {prov['verified']}: {prov.get('mismatch')}",
              file=sys.stderr)
        return 3
    print(env["provenance"]["line"])

    from mlx import nn
    from mlx_lm.generate import stream_generate
    from mlx_lm.tokenizer_utils import TokenizerWrapper

    target_a = build_target(args.seed)
    target_b = build_target(args.seed)
    if not same_weights(target_a, target_b):
        print("REFUSING TO EMIT NUMBERS: the two arms did not build identical weights", file=sys.stderr)
        return 3
    nn.quantize(target_b, class_predicate=make_mixed_predicate(nn))
    tokenizer = make_tokenizer(TokenizerWrapper)
    text = target_a.args.text

    with tempfile.TemporaryDirectory() as tmp:
        draft, draft_vocab = build_drafter(target_b, Path(tmp))
        calls = count_draft_calls(draft)
        spec = {"draft_model": draft, "draft_vocab": draft_vocab, "prompt_copy": True, "gate": False}

        def leg(arm):
            calls[0] = 0
            model, extra = (target_a, {}) if arm == "A" else (target_b, spec)
            tokens, tok_s, from_draft = decode(stream_generate, model, tokenizer, args.tokens, **extra)
            return {"arm": arm, "tok_s": tok_s, "tokens": len(tokens),
                    "draft_calls": calls[0], "tokens_from_draft": from_draft}, tokens

        reference = None
        for _ in range(args.warmup):  # untimed; A's run is the BF16 reference
            _, reference = leg("A")
            _, generated = leg("B")
        scores = parity(target_a, target_b, reference, generated)
        legs = []
        for index, arm in enumerate(leg_plan(args.cycles)):
            row, _ = leg(arm)
            row["index"] = index
            legs.append(row)
            print(f"leg {index:2d} {arm} {row['tok_s']:.2f} tok/s draft_calls={row['draft_calls']}")

    result = {
        "schema": SCHEMA,
        "measurement": "end-to-end greedy decode of a micro random-init Inkling-2 target, prompt included; "
                       "harness evidence, not a serving rate",
        "environment": env,
        "config": {
            "prompt": PROMPT, "max_tokens": args.tokens, "cycles": args.cycles,
            "warmup_runs_per_arm": args.warmup, "bootstrap_iterations": args.bootstrap, "seed": args.seed,
            "target": {"hidden_size": text.hidden_size, "num_hidden_layers": text.num_hidden_layers,
                       "vocab_size": text.vocab_size, "init": f"random, mx.random.seed({args.seed})"},
            "layerwise": layerwise_summary(target_b),
            "draft": {"config": dflash2_config(text.hidden_size, text.vocab_size), "vocab": DRAFT_VOCAB,
                      "load": "load_dflash2 defaults (quant_bits=8, group_size=64)"},
            "arm_A": "stream_generate(bf16_target, prompt, max_tokens)",
            "arm_B": "stream_generate(layerwise_target, prompt, draft_model=dflash2, draft_vocab, "
                     "prompt_copy=True, gate=False, max_tokens)",
        },
        "legs": legs,
        "summary": summarize(legs, args.bootstrap, args.seed),
        "parity": scores,
    }
    bad = list(nonfinite_paths(result))
    drafted = all(leg_["draft_calls"] > 0 for leg_ in legs if leg_["arm"] == "B")
    plain = all(leg_["draft_calls"] == 0 for leg_ in legs if leg_["arm"] == "A")
    result["valid_for_comparison"] = not bad and drafted and plain
    if bad:
        print(f"REFUSING TO EMIT NUMBERS: non-finite values at {bad}", file=sys.stderr)
        return 2
    if not drafted:
        print("REFUSING TO EMIT NUMBERS: the drafter never proposed inside B's decode", file=sys.stderr)
        return 2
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
    parser.add_argument("--out", type=Path, help="write the full JSON result here")
    parser.add_argument("--self-test", action="store_true", help="offline checks, no mlx or model")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return 0
    if args.out is None:
        parser.error("--out is required")
    if args.cycles < 1 or args.tokens < 2 or args.warmup < 1:
        parser.error("--cycles >= 1, --tokens >= 2 and --warmup >= 1 are required")
    if args.bootstrap < 100:
        parser.error("--bootstrap must be at least 100")
    return benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
