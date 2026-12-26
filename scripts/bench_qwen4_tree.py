#!/usr/bin/env python3
"""Same-boot Qwen4 packed verification ABBA, including greedy token parity."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx_lm.models
from mlx_lm import load
from mlx_provenance import installed_provenance, provenance_line
from omarchy_maya import PromptCopy

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = (
    "Write a Python solution and tests: given a list of integers, return the longest increasing subsequence.",
    "Continue this TSV with 20 more consecutive rows and no prose:\n" + "".join(
        f"{i}\tcomplete\tpending\tnone\n" for i in range(1, 41)
    ),
    "Explain why the sky looks blue to a curious ten-year-old.",
)


def timed_decode(model, prompt, count, packed, step):
    from mlx_lm.models.omarchy_dflash2_tree import MAX_PROPOSALS, VerificationTree

    cache = model.make_cache()
    anchor = mx.argmax(model(mx.array([prompt], dtype=mx.uint32), cache=cache)[0, -1]).item()
    mx.eval([c.state for c in cache])
    history = PromptCopy([*prompt, anchor])
    emitted = [anchor]
    proposed = accepted = 0
    start = perf_counter()
    while len(emitted) < count:
        budget = min(MAX_PROPOSALS, count - len(emitted) - 1)
        draft = history.propose(budget) if packed else []
        tree = VerificationTree((anchor, *draft), tuple(range(-1, len(draft))))
        tokens, cache = step(model, tree, cache)
        emitted.extend(tokens)
        for token in tokens:
            history.append(token)
        anchor = tokens[-1]
        proposed += len(draft)
        accepted += len(tokens) - 1
    return emitted, perf_counter() - start, proposed, accepted


def timed_fixture(model, tree, prefix, packed):
    from mlx_lm.models.qwen4_exp.layers import _fork_cache

    start = perf_counter()
    if packed:
        logits, _ = model.verify_tree(tree, prefix)
    else:
        states, rows = [], []
        for token, parent in zip(tree.tokens, tree.parents):
            state = [_fork_cache(c) for c in (prefix if parent == -1 else states[parent])]
            rows.append(model(mx.array([[token]], dtype=mx.uint32), cache=state))
            states.append(state)
        logits = mx.concatenate(rows, axis=1)
    ids = mx.argmax(logits[0], axis=-1).tolist()
    return ids, perf_counter() - start


def fixture_abba():
    from mlx_lm.models.omarchy_dflash2_tree import VerificationTree, replay_rows

    sys.path.insert(0, str(ROOT / "tests"))
    from mlx_lm.models.qwen4_exp.config import ModelArgs
    from mlx_lm.models.qwen4_exp.model import Model
    from test_vendored_qwen4_models import QWEN4_MOE_CONFIG

    mx.random.seed(17)
    config = dict(QWEN4_MOE_CONFIG)
    config["text_config"] = dict(config["text_config"], indexer_budget=8)
    model = Model(ModelArgs.from_dict(config))
    model.eval()
    prompt = mx.array([list(range(24))], dtype=mx.uint32)

    def prefill():
        cache = model.make_cache()
        mx.eval(model(prompt, cache=cache), [c.state for c in cache])
        return cache

    def oracle(path):
        cache = prefill()
        for token in path:
            logits = model(mx.array([[token]], dtype=mx.uint32), cache=cache)
        return logits

    prefix = prefill()
    tree = VerificationTree((24, 22, 36, 9, 41, 6, 71, 66), (-1, 0, 0, 2, 1, 1, 4, 5))
    expected = mx.concatenate(replay_rows(tree, oracle), axis=1)
    logits, _ = model.verify_tree(tree, prefix)
    assert mx.allclose(logits, expected, atol=2e-5).item()
    reference = mx.argmax(expected[0], axis=-1).tolist()
    timed_fixture(model, tree, prefix, False)
    timed_fixture(model, tree, prefix, True)
    for arm in "ABBA":
        samples = [timed_fixture(model, tree, prefix, arm == "B") for _ in range(12)]
        assert all(ids == reference for ids, _ in samples), (arm, samples, reference)
        print(json.dumps({"arm": arm, "argmax": reference, "seconds": [s for _, s in samples]}), flush=True)


def model_abba(path, count):
    from mlx_lm.models.qwen4_exp.speculative import speculative_step

    model, tokenizer = load(str(path), lazy=False)
    prompts = [tokenizer.encode(prompt) for prompt in PROMPTS]
    for packed in (False, True):
        timed_decode(model, prompts[1], 16, packed, speculative_step)
    reference = None
    for arm in "ABBA":
        rows = [timed_decode(model, p, count, arm == "B", speculative_step) for p in prompts]
        outputs = [ids for ids, *_ in rows]
        if reference is None:
            reference = outputs
        assert outputs == reference, (arm, reference, outputs)
        print(json.dumps({"arm": arm, "generated": count * len(rows), "outputs": outputs,
                          "seconds": [s for _, s, _, _ in rows],
                          "proposed": [p for _, _, p, _ in rows],
                          "accepted": [a for _, _, _, a in rows]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path)
    source.add_argument("--fixture", action="store_true")
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    if args.tokens < 2:
        parser.error("--tokens must be at least 2")
    mlx_lm.models.__path__.insert(0, str(ROOT / "scripts/vendor/mlx_lm_qwen4_exp/models"))
    provenance = installed_provenance()
    device = mx.device_info()
    print(provenance_line(provenance), flush=True)
    print(json.dumps({"device": device, "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}, default=str), flush=True)
    assert provenance["verified"] == "match", provenance
    assert mx.default_device() == mx.gpu and any(
        name in device.get("driver", "").lower() for name in ("honeykrisp", "borealis")
    ), device
    if args.fixture:
        fixture_abba()
    else:
        model_abba(args.model, args.tokens)


if __name__ == "__main__":
    main()
