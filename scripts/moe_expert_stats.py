#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Router statistics for a mixture-of-experts checkpoint (G25).

Counts how often each expert of each layer the router chooses while the
model processes a prompt set, and writes the table ``omarchy_mlx.
moe_expert_placement`` plans from. Every ``SwitchGLU`` (and ``SwitchMLP``)
call is tapped at the class level and attributed to its module path, so
the table also works on a banked checkpoint, whose projections are
``BankedQuantizedSwitchLinear``.

    python3 scripts/moe_expert_stats.py ~/.cache/model --prompts prompts.txt \\
        --max-tokens 64 --out expert_stats.json

``--random-tokens N`` feeds N seeded random token ids per prompt instead of
tokenizing (for a fixture without a tokenizer). The hotness of a layer is
its per-expert assignment count; a layer's rows sum to tokens x top-k.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omarchy_mlx.moe_expert_placement import dump_hotness, layer_key  # noqa: E402


def profile(model, prompts: list[list[int]], max_tokens: int) -> tuple[dict[str, list[float]], int]:
    """Route ``prompts`` through ``model`` for up to ``max_tokens`` new
    tokens each and count expert assignments per layer."""
    import mlx.core as mx
    import numpy as np
    from mlx_lm.generate import generate_step
    from mlx_lm.models import switch_layers

    paths: dict[int, str] = {}
    counts: dict[str, np.ndarray] = {}
    experts: dict[str, int] = {}

    def record(path, module, indices):
        key = layer_key(path)
        projection = getattr(module, "gate_proj", None) or getattr(module, "fc1", None)
        n = int(projection.num_experts)
        if key not in counts:
            counts[key] = np.zeros(n, np.int64)
            experts[key] = n
        counts[key] += np.bincount(np.array(indices.reshape(-1)), minlength=experts[key])

    orig_glu = switch_layers.SwitchGLU.__call__
    orig_mlp = getattr(switch_layers, "SwitchMLP", None)
    orig_mlp_call = orig_mlp.__call__ if orig_mlp else None

    def wrap(original):
        def call(self, x, indices):
            path = paths.get(id(self))
            if path is not None:
                record(path, self, indices)
            return original(self, x, indices)

        return call

    switched = [switch_layers.SwitchGLU] + ([orig_mlp] if orig_mlp is not None else [])

    def collect(path, module):
        if isinstance(module, tuple(switched)):
            paths[id(module)] = path

    model.apply_to_modules(collect)
    switch_layers.SwitchGLU.__call__ = wrap(orig_glu)
    if orig_mlp is not None:
        orig_mlp.__call__ = wrap(orig_mlp_call)
    tokens = 0
    try:
        for prompt in prompts:
            y = mx.array(prompt)  # generate_step takes one sequence and adds the batch axis
            generated = 0
            for step in generate_step(y, model, max_tokens=max_tokens):
                generated += 1
                if generated >= max_tokens:
                    break
            tokens += len(prompt) + generated
    finally:
        switch_layers.SwitchGLU.__call__ = orig_glu
        if orig_mlp is not None:
            orig_mlp.__call__ = orig_mlp_call
    return {key: values.tolist() for key, values in counts.items()}, tokens


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--prompts", help="text file: one prompt per line")
    parser.add_argument("--random-tokens", type=int, help="seeded random token ids per prompt, no tokenizer")
    parser.add_argument("--num-prompts", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if not args.prompts and not args.random_tokens:
        parser.error("one of --prompts or --random-tokens is required")

    import mlx_lm
    from mlx_lm.utils import load_model

    model, _ = load_model(Path(args.model))
    if args.prompts:
        from mlx_lm.tokenizer_utils import load_tokenizer

        tokenizer = load_tokenizer(args.model)
        prompts = [tokenizer.encode(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    else:
        import numpy as np

        rng = np.random.default_rng(args.seed)
        vocab = int(model.model.embed_tokens.weight.shape[0]) if hasattr(model, "model") else 32000
        prompts = [rng.integers(0, vocab, size=args.random_tokens).tolist() for _ in range(args.num_prompts)]
    hotness, tokens = profile(model, prompts, args.max_tokens)
    dump_hotness(args.out, hotness, model=args.model, tokens=tokens)
    import json

    print(json.dumps({"out": args.out, "layers": len(hotness), "tokens": tokens,
                      "assigned": int(sum(sum(v) for v in hotness.values()))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
