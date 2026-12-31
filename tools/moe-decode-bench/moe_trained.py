# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Pinned Qwen3.5 text checkpoint and unconstrained tool-call scoring.

    python tools/moe-decode-bench/moe_decode_bench.py --trained-checkpoint DIR \\
        --warmup 1 --rounds 2 --out receipts/g25-moe-decode.json

DIR contains the nine model shards, index, configs, tokenizer and chat
template from MODEL at REVISION. The vision sidecar is not used.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import moe_fixture as fx

KIND = "sparse-moe-checkpoint"
MODEL = "mlx-community/Qwen3.5-122B-A10B-OptiQ-2bit"
REVISION = "8284ab1029a2b0114824175aa7f04740ff318934"
MANIFEST_SHA256 = "8f8a8fe7e3c682af198317f6296768c15d196727a30401d41836a546b999e58b"
PARSER = "mlx_lm.tool_parsers.qwen3_coder"
MAX_TOKENS = 128


def identity(model, n_params):
    """Count loaded routed projections, not attention or shared expert weights."""
    if n_params < 95_000_000_000:
        raise ValueError("checkpoint must have at least 95B parameters")
    widths = Counter(str(getattr(layer.mlp.switch_mlp, proj).bits)
                     for layer in model.layers for proj in ("gate_proj", "up_proj", "down_proj"))
    if len(widths) < 2:
        raise ValueError("expected mixed precision in routed expert banks")
    block = model.layers[0].mlp
    if not 0 < block.top_k < block.num_experts:
        raise ValueError("expected sparse routing")
    return {"kind": KIND, "model": MODEL, "revision": REVISION,
            "manifest_sha256": MANIFEST_SHA256, "n_params": n_params,
            "layers": len(model.layers), "experts": block.num_experts, "top_k": block.top_k,
            "expert_bank_bits": dict(widths), "tool_max_tokens": MAX_TOKENS}


def load_checkpoint(path: Path, mx):
    from mlx_provenance import sha256_file

    names = {"config.json", "generation_config.json", "model.safetensors.index.json",
             "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
    files = {p.name: sha256_file(p) for p in path.iterdir()
             if p.name in names or p.match("model*.safetensors")}
    if hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() != MANIFEST_SHA256:
        raise ValueError(f"checkpoint must match {MODEL}@{REVISION}")

    from mlx_lm import load
    from mlx_lm.utils import get_total_parameters

    model, tokenizer = load(str(path), lazy=True)
    if not tokenizer.has_tool_calling or tokenizer.tool_parser.__module__ != PARSER:
        raise ValueError(f"expected the checkpoint's {PARSER} parser")
    cpu = mx.default_device() == mx.cpu
    if cpu:
        # Avoid software BF16 on the upstream CPU oracle. set_dtype skips packed integers.
        mx.set_cache_limit(1 << 30)
        model.set_dtype(mx.float32)
    info = identity(model, get_total_parameters(model))
    info["floating_dtype"] = "float32" if cpu else "bfloat16"
    return model, tokenizer, info


def parse_call(text, parser, tools):
    if text.count(fx.TOOL_CALL_START) != 1 or text.count(fx.TOOL_CALL_END) != 1:
        return None
    body, end, _ = text.partition(fx.TOOL_CALL_START)[2].partition(fx.TOOL_CALL_END)
    if not end or body.count("<function=") != 1 or body.count("</function>") != 1:
        return None
    try:
        return parser(body.strip(), tools)
    except (ValueError, SyntaxError):
        return None


def violations(call, case):
    if call is None:
        return ["no well-formed tool_call body"]
    errors = fx.validate_tool_call(call, case.tools)
    if errors:
        return errors
    if call["name"] != case.name:
        return ["wrong tool"]
    # The scripted search adds tags and strict; neither is requested in the user turn.
    expected = {k: v for k, v in case.arguments.items() if k not in ("tags", "strict")}
    if any(call["arguments"].get(k) != v for k, v in expected.items()):
        return ["wrong arguments"]
    return []


def decode_call(measure, tokenizer, messages, case):
    tools = [{"type": "function", "function": tool} for tool in case.tools]
    prompt = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                           enable_thinking=False)
    run = measure(prompt, MAX_TOKENS, eos_id=tokenizer.eos_token_ids)
    text = tokenizer.decode(run.ids)
    call = parse_call(text, tokenizer.tool_parser, tools)
    return prompt, run, text, violations(call, case), {"call": call}
