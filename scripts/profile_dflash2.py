#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""G24: profile #3117's micro Inkling-2 decode (random weights, not serving speed).

    MLX_OMARCHY_DFLASH2_KERNELS=0 mlx-omarchy scripts/profile_dflash2.py > profile.json

Use the repo-patched mlx-lm. The prompt repeats #3117's seven token IDs to
exactly 2048 IDs. Each arm generates 2048 more, greedily, without EOS. The
JSON is written even on a failed accuracy gate (exit 1). Compare identical
precisions first: a verifier error must not be called quantization loss.
A token comparison cannot establish the cause of a throughput regression.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import inkling2_micro as micro
from scripts import mlx_provenance

PROMPT = tuple(i % 7 + 1 for i in range(2048))
OUTPUT_TOKENS = 2048
SEED = 0


def acceptance(proposals, flags):
    """One verified prefix and one non-draft bonus per round, after the anchor."""
    if not flags or flags[0]:
        raise ValueError("missing initial target token")
    steps = []
    pos = 1
    for index, (source, width) in enumerate(proposals):
        if not 0 < width <= len(flags) - pos:
            raise ValueError("invalid proposal width or truncated output")
        start = pos
        while pos < len(flags) and flags[pos]:
            pos += 1
        accepted = pos - start
        if accepted > width:
            raise ValueError("more accepted tokens than proposed")
        steps.append({"step": index, "source": source, "output_start": start,
                      "proposed": width, "accepted": accepted, "rate": accepted / width})
        if pos < len(flags):  # A fully accepted final draft can exhaust the token budget.
            pos += 1
    if pos != len(flags):
        raise ValueError("unaccounted output outside verification rounds")

    def aggregate(rows):
        proposed = sum(s["proposed"] for s in rows)
        accepted = sum(s["accepted"] for s in rows)
        return {"proposed": proposed, "accepted": accepted,
                "rate": accepted / proposed if proposed else None}

    neural = aggregate([s for s in steps if s["source"] == "dflash2"])
    if not neural["proposed"]:
        raise ValueError("no neural DFlash2 proposals")
    return {"steps": steps, "overall": aggregate(steps), "dflash2": neural,
            "prompt_copy": aggregate([s for s in steps if s["source"] == "prompt_copy"])}


def decode(target, prompt, count, **options):
    from mlx_lm.generate import stream_generate

    tokens, flags = [], []
    for row in stream_generate(target, micro.tokenizer(), prompt, max_tokens=count, **options):
        if row.prompt_tokens != prompt.size:
            raise ValueError("unexpected prompt length")
        tokens.append(int(row.token))
        flags.append(row.from_draft)
    if len(tokens) != count:
        raise ValueError(f"expected {count} generated tokens, got {len(tokens)}")
    return tokens, flags


def speculative(target, prompt, count, draft, vocab):
    """Observe actual widths (including adaptive/tail widths) in ONE stream."""
    from mlx_lm.omarchy_maya import PromptCopy

    proposals = []
    lookups = 0
    propose, draft_block = PromptCopy.propose, draft.draft_block

    def copy(history, n):
        nonlocal lookups
        lookups += 1
        result = propose(history, n)
        if result:
            proposals.append(("prompt_copy", len(result)))
        return result

    def block(*args, **kwargs):
        result = draft_block(*args, **kwargs)
        proposals.append(("dflash2", result.size))
        return result

    with patch.object(PromptCopy, "propose", copy), patch.object(draft, "draft_block", block):
        tokens, flags = decode(target, prompt, count, draft_model=draft, draft_vocab=vocab,
                               prompt_copy=True, gate=False, internal_repair=False)
    # With plain stretches disabled, every lookup yields exactly one
    # proposal: either the copied suffix or (on a miss) a neural block.
    if lookups != len(proposals):
        raise ValueError("expected one prompt-copy lookup per DFlash2 round")
    return tokens, acceptance(proposals, flags)


def teacher_forced(target, reference):
    """Score the very same BF16 prefixes even after a free-running fork."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(target)
    inputs = mx.array([*PROMPT, *reference[:-1]])
    predictions = []
    for start in range(0, inputs.size, 256):
        logits = target(inputs[None, start:start + 256], cache=cache)
        predictions.extend(mx.argmax(logits[0], axis=-1).tolist())
    return predictions[len(PROMPT) - 1:]


def divergence(reference, output):
    if not reference or len(output) != len(reference):
        raise ValueError("need complete, equally long token sequences")
    different = [i for i, (a, b) in enumerate(zip(reference, output, strict=True)) if a != b]
    return {"different": len(different), "tokens": len(reference),
            "fraction": len(different) / len(reference),
            "first_difference": different[0] if different else None}


def grade(bf16, bf16_spec, quant, combined):
    comparisons = {
        "combined_vs_bf16": divergence(bf16, combined),
        "quant_vs_bf16": divergence(bf16, quant),
        "combined_vs_quant": divergence(quant, combined),
        "bf16_spec_vs_bf16": divergence(bf16, bf16_spec),
    }
    end_to_end = comparisons["combined_vs_bf16"]
    gates = {
        "divergence_below_0.1_percent": end_to_end["different"] * 1000 < end_to_end["tokens"],
        "quant_spec_exact": not comparisons["combined_vs_quant"]["different"],
        "bf16_spec_exact": not comparisons["bf16_spec_vs_bf16"]["different"],
    }
    return {"divergence": comparisons, "gates": gates, "passed": all(gates.values())}


def weights_sha256(model):
    """Hash the actual labeled arrays, independent of checkpoint key order."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    params = model.parameters()
    mx.eval(params)
    digest = hashlib.sha256()
    for name, array in sorted(tree_flatten(params)):
        digest.update(f"{name}:{array.shape}:{array.dtype}:".encode())
        digest.update(memoryview(array).tobytes())
    return digest.hexdigest()


def bf16_target():
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models.inkling2 import Model

    mx.random.seed(SEED)
    target = Model(micro.micro_model_args())
    target.eval()
    # The random fixture initializes in float32. Never infer BF16 from its name.
    target.set_dtype(mx.bfloat16)
    if any(w.dtype != mx.bfloat16 for _, w in tree_flatten(target.parameters())):
        raise ValueError("the reference must contain only BF16 weights")
    return target


def profile(work):
    import mlx.core as mx
    import mlx_lm

    prompt = mx.array(list(PROMPT))
    target = bf16_target()
    draft, vocab = micro.make_draft(target, work)
    weights = {"bf16": weights_sha256(target), "drafter": weights_sha256(draft)}
    bf16, _ = decode(target, prompt, OUTPUT_TOKENS)
    bf16_spec, bf16_acceptance = speculative(target, prompt, OUTPUT_TOKENS, draft, vocab)
    forced_bf16 = teacher_forced(target, bf16)

    # Pack the reference itself, not a separately initialized model. Both
    # speculative calls use the same drafter, with fresh request-local caches.
    packed = micro.quantize_mixed(target)
    bits = sorted({b for b, _ in packed.values()})
    if bits != [4, 8] or packed["lm_head"][0] != 8:
        raise ValueError("expected #3117 mixed 4/8-bit target with 8-bit lm_head")
    weights["quant"] = weights_sha256(target)
    quant, _ = decode(target, prompt, OUTPUT_TOKENS)
    combined, combined_acceptance = speculative(target, prompt, OUTPUT_TOKENS, draft, vocab)
    forced_quant = teacher_forced(target, bf16)
    return {
        "model": "random micro Inkling-2", "seed": SEED, "mlx_lm": mlx_lm.__version__,
        "weights_sha256": weights, "device": str(mx.default_device()),
        "dflash2_kernels_env": os.getenv("MLX_OMARCHY_DFLASH2_KERNELS", "1"),
        "prompt_tokens": len(PROMPT), "prompt_u8_sha256": hashlib.sha256(bytes(PROMPT)).hexdigest(),
        "output_tokens": OUTPUT_TOKENS, "quantized_linears": len(packed), "bits": bits,
        "acceptance": {"combined": combined_acceptance, "bf16_spec": bf16_acceptance},
        "teacher_forced": {"quant_vs_bf16": divergence(forced_bf16, forced_quant),
                           "bf16_vs_greedy": divergence(bf16, forced_bf16)},
        "tokens": {"bf16": bf16, "bf16_spec": bf16_spec, "quant": quant, "combined": combined},
        **grade(bf16, bf16_spec, quant, combined),
    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    import mlx.core as mx

    prov = mlx_provenance.prepare_probe(mx)
    if prov["verified"] != "match" or mx.default_device() != mx.gpu:
        raise SystemExit("requires a verified MLX GPU build (BF16 GatherMM)")
    with tempfile.TemporaryDirectory() as tmp:
        report = profile(Path(tmp))
    report["provenance"] = mlx_provenance.provenance_line(prov)
    return emit(report)


def emit(report):
    """Publish all observations before enforcing the gates, even with python -O."""
    print(json.dumps(report, allow_nan=False), flush=True)
    if not report["passed"]:
        failed = [key for key, passed in report["gates"].items() if not passed]
        print("G24 failed: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
