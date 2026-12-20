#!/usr/bin/env python3
"""Exactness test: LoopSpec batched-MoE decode == plain greedy decode.

Builds a tiny synthetic Inkling2 looped model (2 prelude + 2 core x3 + 2
coda, one global layer inside the core and one in the coda, 4-expert MoE,
random weights), then decodes the same prompt three ways:

  plain      -- prefill + one-token generate steps (the reference)
  loopahead  -- the serial pipelined engine (must already be exact)
  loopspec   -- the batched-MoE engine (must be exact)

Exit 0 = all three token streams identical. Any divergence prints the first
differing position and exits 1.
"""

import sys

import mlx.core as mx

import dataclasses
from mlx_lm.models.inkling2.config import ModelArgs, TextArgs


def tiny_args() -> TextArgs:
    return TextArgs(
        hidden_size=64,
        num_hidden_layers=6,
        vocab_size=128,
        unpadded_vocab_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=16,
        local_layer_ids=[0, 1, 2, 4],
        d_rel=4,
        rel_extent=8,
        log_scaling_n_floor=10,
        log_scaling_alpha=0.1,
        rms_norm_eps=1e-5,
        qk_l2_clip_threshold=1e4,
        rel_l2_clip_threshold=1e4,
        sconv_kernel_size=4,
        n_layers_per_attn_res_block=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=32,
        mlp_gate_softcap=15.0,
        mlp_up_softcap=15.0,
        route_scale=1.0,
        final_logit_softcapping=30.0,
        loop_config={
            "core_start": 2,
            "core_end": 4,
            "num_passes": 3,
            "gate_rank": 8,
        },
    )


def build_model():
    from mlx_lm.models.inkling2.model import Model

    mx.random.seed(7)
    model = Model(ModelArgs(model_type="inkling2", text_config=dataclasses.asdict(tiny_args())))
    model.eval()
    return model


def greedy(model, tokens, n):
    """Plain prefill + single-token steps; returns the token id list."""
    cache = model.make_cache()
    out = []
    logits = model(mx.array(tokens)[None], cache=cache)
    tok = int(mx.argmax(logits[0, -1], axis=-1).item())
    out.append(tok)
    while len(out) < n:
        logits = model(mx.array([[out[-1]]]), cache=cache)
        tok = int(mx.argmax(logits[0, -1], axis=-1).item())
        out.append(tok)
    return out


def run_engine(fn, model, tokens, n):
    cache = model.make_cache()
    prompt = mx.array(tokens)
    gen = fn(prompt, model, max_tokens=n, prompt_cache=cache)
    return [int(t) for t, _, _ in gen]


def main() -> int:
    model = build_model()
    mx.set_default_device(mx.cpu)
    prompt = [int(x) for x in mx.random.randint(0, 128, (6,))]
    n = 24

    from mlx_lm.models.inkling2.loopahead import loopahead_generate_step
    from omarchy_mlx.inkling2_loopspec.loopspec import loopspec_generate_step

    base = greedy(model, prompt, n)
    la = run_engine(loopahead_generate_step, model, prompt, n)
    ls = run_engine(loopspec_generate_step, model, prompt, n)

    ok = True
    for name, got in (("loopahead", la), ("loopspec", ls)):
        if got != base:
            for i, (a, b) in enumerate(zip(base, got)):
                if a != b:
                    print(f"FAIL {name}: position {i}: baseline {a} != {b}")
                    break
            else:
                print(f"FAIL {name}: length {len(got)} != {len(base)}")
            ok = False
        else:
            print(f"OK {name}: {len(got)} tokens identical to plain greedy")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
