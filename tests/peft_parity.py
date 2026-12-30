"""Shared fixture for the PEFT adapter parity test: one tiny Gemma 4 and three PEFT adapters.

The files are written with numpy alone, so mlx_lm.server and mlx-serve read the same bytes. Every
weight, LoRA factor and scale is exact in bfloat16: the engines hold identical parameters whatever
dtype they load them in, and only the rounding of activations can differ.

Record mlx-serve's answers (it takes one adapter per launch on Gemma 4, so each state is a launch):

    python tests/peft_parity.py <mlx-serve binary> <mlx-serve version> > tests/fixtures/peft_parity_mlx_serve.json
"""
import json
import math
import pathlib
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

import numpy as np

HIDDEN, INTER, HEADS, HEAD_DIM, LAYERS, VOCAB = 64, 128, 2, 32, 4, 256
STEPS, TOP = 4, 10
PROMPTS = ["adapter", "swap me", "alpha / r", "B(Ax)", "reset", "The quick brown fox"]
ATTN = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
MLP = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
# name: (target modules, adapter_config fields, the scale PEFT gives them)
ADAPTERS = {
    "attn": (ATTN, {"r": 4, "lora_alpha": 6}, 6 / 4),
    "mlp": (MLP, {"r": 8, "lora_alpha": 4}, 4 / 8),
    "rslora": (["self_attn.q_proj", "self_attn.v_proj"],
               {"r": 4, "lora_alpha": 6, "use_rslora": True}, 6 / math.sqrt(4)),
}


def _save(path, tensors):
    """A safetensors file of float32 arrays."""
    header, offset = {}, 0
    for name, value in tensors.items():
        header[name] = {"dtype": "F32", "shape": list(value.shape), "data_offsets": [offset, offset + value.nbytes]}
        offset += value.nbytes
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head)
        for value in tensors.values():
            f.write(value.tobytes())


def _shape(module):
    width = HEADS * HEAD_DIM
    return {"q_proj": (width, HIDDEN), "k_proj": (width, HIDDEN), "v_proj": (width, HIDDEN), "o_proj": (HIDDEN, width),
            "gate_proj": (INTER, HIDDEN), "up_proj": (INTER, HIDDEN), "down_proj": (HIDDEN, INTER)}[module.split(".")[1]]


def base_weights():
    # RandomState: its stream is frozen across numpy versions.
    rng = np.random.RandomState(331)

    def grid(shape, unit):
        return (rng.randint(-64, 65, shape) / unit).astype(np.float32)

    embed = grid((VOCAB, HIDDEN), 128)
    embed[:33] = embed[127:] = 0  # only printable ASCII can be a likely token, so token text names the id
    weights = {"embed_tokens.weight": embed, "norm.weight": np.ones(HIDDEN, np.float32)}
    for i in range(LAYERS):
        for module in ATTN + MLP:
            weights[f"layers.{i}.{module}.weight"] = grid(_shape(module), 512)
        for norm in ("q_norm", "k_norm"):
            weights[f"layers.{i}.self_attn.{norm}.weight"] = np.ones(HEAD_DIM, np.float32)
        for norm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            weights[f"layers.{i}.{norm}.weight"] = np.ones(HIDDEN, np.float32)
        weights[f"layers.{i}.layer_scalar"] = np.ones(1, np.float32)
    return weights


def adapter_weights(name):
    """{(layer, module): (A [r, in], B [out, r])}, the layout PEFT saves."""
    modules, config, _ = ADAPTERS[name]
    rng = np.random.RandomState(sum(map(ord, name)))
    r = config["r"]

    def grid(shape):
        return (rng.randint(-32, 33, shape) / 128).astype(np.float32)

    return {(i, m): (grid((r, _shape(m)[1])), grid((_shape(m)[0], r))) for i in range(LAYERS) for m in modules}


def write_model(path, weights):
    path.mkdir(parents=True)
    text = {
        "model_type": "gemma4_text", "hidden_size": HIDDEN, "intermediate_size": INTER, "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS, "num_key_value_heads": HEADS, "num_global_key_value_heads": HEADS,
        "head_dim": HEAD_DIM, "global_head_dim": HEAD_DIM, "vocab_size": VOCAB, "vocab_size_per_layer_input": VOCAB,
        "hidden_size_per_layer_input": 0, "num_kv_shared_layers": 0, "rms_norm_eps": 1e-6, "sliding_window": 512,
        "sliding_window_pattern": 2, "layer_types": ["sliding_attention", "full_attention"] * (LAYERS // 2),
        "max_position_embeddings": 2048, "attention_k_eq_v": False, "attention_bias": False, "enable_moe_block": False,
        "final_logit_softcapping": 30.0, "tie_word_embeddings": True, "pad_token_id": 0, "bos_token_id": 2,
        "eos_token_id": 1, "hidden_activation": "gelu_pytorch_tanh",
        "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
    }
    config = {"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4", "dtype": "float32",
              "eos_token_id": [1], "tie_word_embeddings": True, "vocab_size": VOCAB, "text_config": text}
    (path / "config.json").write_text(json.dumps(config))
    _save(path / "model.safetensors", {f"language_model.model.{k}": v for k, v in weights.items()})
    # Byte-level BPE without merges: token id = byte value.
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in printable]
    vocab = {chr(b): b for b in printable} | {chr(256 + n): b for n, b in enumerate(rest)}
    level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}
    (path / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
        "pre_tokenizer": level, "post_processor": None, "decoder": level,
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "vocab": vocab, "merges": []}}))
    (path / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "PreTrainedTokenizerFast", "add_bos_token": False, "clean_up_tokenization_spaces": False}))
    return path


def write_adapter(path, name, **config):
    path.mkdir(parents=True)
    modules, fields, _ = ADAPTERS[name]
    tensors = {}
    for (i, m), (a, b) in adapter_weights(name).items():
        stem = f"base_model.model.model.language_model.layers.{i}.{m}"
        tensors[f"{stem}.lora_A.weight"], tensors[f"{stem}.lora_B.weight"] = a, b
    _save(path / "adapter_model.safetensors", tensors)
    (path / "adapter_config.json").write_text(json.dumps(
        {"peft_type": "LORA", "task_type": "CAUSAL_LM", "bias": "none", "lora_dropout": 0.0, "fan_in_fan_out": False,
         "target_modules": sorted({m.split(".")[1] for m in modules}), **fields, **config}))
    return path


def merged_weights(name, scale=None):
    """W + scale * B @ A: the definition of the adapter, with no LoRA layer involved."""
    weights = base_weights()
    scale = ADAPTERS[name][2] if scale is None else scale
    for (i, m), (a, b) in adapter_weights(name).items():
        weights[f"layers.{i}.{m}.weight"] += np.float32(scale) * (b @ a)
    return weights


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port, body, path="/v1/completions"):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def wait_ready(port, process, log, path="/v1/models", seconds=180):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            break
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=2).close()
            return
        except (urllib.error.URLError, OSError):
            time.sleep(0.2)
    raise RuntimeError(f"server is not up (exit {process.poll()}):\n{pathlib.Path(log).read_text()[-3000:]}")


def record(binary, version):
    """Every state's greedy tokens and top logprobs, from a running mlx-serve."""
    states = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        model = write_model(tmp / "model", base_weights())
        for state in ("base", *ADAPTERS):
            port, log = free_port(), tmp / f"{state}.log"
            args = [binary, "--model", str(model), "--serve", "--host", "127.0.0.1", "--port", str(port)]
            if state != "base":
                args += ["--lora", str(write_adapter(tmp / state, state))]
            with open(log, "w") as out:
                process = subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT)
            try:
                wait_ready(port, process, log)
                states[state] = []
                for prompt in PROMPTS:
                    got = post(port, {"model": "model", "prompt": list(prompt.encode()), "max_tokens": STEPS,
                                      "temperature": 0, "logprobs": TOP})["choices"][0]["logprobs"]
                    states[state].append([
                        {"token": ord(token), "top": {str(ord(t)): p for t, p in top.items() if len(t) == 1 and ord(t) < 127}}
                        for token, top in zip(got["tokens"], got["top_logprobs"])])
            finally:
                process.terminate()
                process.wait(timeout=30)
    return {"engine": "mlx-serve", "version": version, "states": states}


if __name__ == "__main__":
    print(json.dumps(record(*sys.argv[1:3]), separators=(",", ":")))
