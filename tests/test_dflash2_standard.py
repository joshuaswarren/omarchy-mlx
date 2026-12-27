"""DFlash2 + suffix drafting on standard llama-arch targets (Qwen3-8B and family).

The patched ``mlx_lm/models/inkling2/dflash2.py`` is generalized for llama-family
targets (``model.layers`` + ``model.norm``, e.g. Qwen3-8B) through an in-place
pass-through tap capture. These tests pin:

- the twin patches stay identical and registered, and carry the generic-capture
  and PromptCopy suffix-drafting contract;
- the RedHatAI/Qwen3-8B-speculator.dflash2 speculators config (aux ids
  [2, 10, 18, 26, 34], block size 8) normalizes onto the nested schema;
- the target helpers resolve Inkling (``args.text``) and standard (flat
  ``args`` / ``model.layers`` + ``model.norm``) shapes;
- and, where the mlx CPU wheel imports, a toy llama target runs the greedy
  draft/verify loop token-identical to plain decode, with the PromptCopy suffix
  drafter engaged and verified, the tap capture restored, and the bench
  self-test green.
"""

from __future__ import annotations

import ast
import copy
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from tests.test_apply_mlxlm_series import SCRIPT, _pristine_venv
from tests.test_inkling2_dflash2_patch import PATCH_031, PATCH_032, _extract_added_file, _stubbed_dflash2

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "scripts" / "qwen3_dflash2_bench.py"
APPLY_SH = REPO / "scripts" / "apply-mlx-lm-patches.sh"

# RedHatAI/Qwen3-8B-speculator.dflash2 config.json, trimmed to the fields the
# loader reads (speculators schema).
QWEN3_DFLASH2_CONFIG = {
    "architectures": ["DFlash2DraftModel"],
    "speculators_model_type": "dflash2",
    "aux_hidden_state_layer_ids": [2, 10, 18, 26, 34],
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "draft_vocab_size": 151936,
    "mask_token_id": 151669,
    "sample_from_anchor": False,
    "selector_rank": 256,
    "selector_top_k": 16,
    "sliding_window_non_causal": True,
    "target_hidden_size": None,
    "transformer_layer_config": {
        "attention_bias": False,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "max_position_embeddings": 40960,
        "model_type": "qwen3",
        "num_attention_heads": 32,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
        "sliding_window": 2048,
        "tie_word_embeddings": False,
        "vocab_size": 151936,
    },
}


class TestStandardTargetContract:
    def test_twins_present_identical_and_registered(self) -> None:
        assert PATCH_031.read_text(encoding="utf-8") == PATCH_032.read_text(encoding="utf-8")
        assert "apply mlx-lm-inkling2-dflash2.patch" in APPLY_SH.read_text(encoding="utf-8")

    def test_generic_capture_and_suffix_drafting_contract(self) -> None:
        src = _extract_added_file(PATCH_031)
        tree = ast.parse(src)
        funcs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        for name in ("_target_text_args", "_target_valid_vocab", "_supports_capture", "_conv_logical_entries"):
            assert name in funcs, name
        assert "_StandardCapture" in classes
        # dflash2_generate_step still takes prompt_copy (the suffix drafter) and
        # routes standard targets through the capture shim.
        step = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "dflash2_generate_step")
        assert "prompt_copy" in [a.arg for a in step.args.kwonlyargs]
        assert "std_capture = None if _supports_capture(model) else _StandardCapture(model, tap_visits)" in src
        assert "copier.propose(" in src
        # No Inkling-only attribute access remains unguarded in the generator.
        assert "target_model.model.language_model\n" not in src
        assert 'lm = getattr(target_model.model, "language_model", target_model.model)' in src
        # Standard mlx-lm models have no make_cache(); the verify rows take the
        # split-rows SDPA route so a multi-row pass equals single-row decode.
        assert "model.make_cache()" not in src
        assert "make_prompt_cache(model)" in src
        assert "MLX_OMARCHY_SDPA_SPLIT_ROWS" in src
        # Verify rows need full logits: the qwen3 last-logits patch trims a
        # cached forward to its final row unless MLX_OMARCHY_FULL_LOGITS=1.
        assert 'os.environ["MLX_OMARCHY_FULL_LOGITS"] = "1"' in src

    def test_qwen3_speculators_config_maps_to_the_nested_schema(self) -> None:
        with _stubbed_dflash2(_extract_added_file(PATCH_031)) as mod:
            cfg = mod._normalize_dflash2_config(copy.deepcopy(QWEN3_DFLASH2_CONFIG))
        assert (cfg["hidden_size"], cfg["num_hidden_layers"], cfg["num_attention_heads"]) == (4096, 5, 32)
        assert (cfg["num_key_value_heads"], cfg["head_dim"], cfg["intermediate_size"]) == (8, 128, 12288)
        assert (cfg["sliding_window"], cfg["vocab_size"]) == (2048, 151936)
        assert cfg["rope_parameters"]["rope_theta"] == 1000000
        assert cfg["dflash_config"] == {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 151669,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [2, 10, 18, 26, 34],
            "sample_from_anchor": False,
            "input_embed_norm": False,
        }

    def test_target_helpers_resolve_standard_and_inkling_shapes(self) -> None:
        with _stubbed_dflash2(_extract_added_file(PATCH_031)) as mod:
            ink_text = types.SimpleNamespace(hidden_size=2304, vocab_size=201024, unpadded_vocab_size=200000)
            ink_args = types.SimpleNamespace(text=ink_text)
            assert mod._target_text_args(types.SimpleNamespace(args=ink_args)) is ink_text
            # Standard llama args are flat (vocab_size only; no unpadded_vocab_size).
            flat = types.SimpleNamespace(hidden_size=4096, vocab_size=151936)
            assert mod._target_text_args(types.SimpleNamespace(args=flat)) is flat
            model = types.SimpleNamespace(
                args=flat, lm_head=types.SimpleNamespace(weight=types.SimpleNamespace(shape=(151936, 4096)))
            )
            assert mod._target_valid_vocab(model) == 151936
            assert mod._target_valid_vocab(types.SimpleNamespace(args=ink_args, lm_head=model.lm_head)) == 200000

            class Plain:
                def __call__(self, inputs, cache=None):
                    return inputs

            class Capturing:
                def __call__(self, inputs, cache=None, capture=None):
                    return inputs

            assert mod._supports_capture(Plain()) is False
            assert mod._supports_capture(Capturing()) is True

            kv, conv = object(), object()
            assert mod._conv_logical_entries([(kv, conv), (kv, conv)]) == [(kv, conv), (kv, conv)]
            assert mod._conv_logical_entries([kv, kv]) == []


TOY = r"""
import os
os.environ["MLX_OMARCHY_DFLASH2_KERNELS"] = "0"
os.environ["MLX_OMARCHY_DFLASH2_GATE"] = "1"

import mlx.core as mx
import mlx.nn as nn
import mlx_lm.omarchy_maya as maya
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.inkling2 import dflash2 as df2
from mlx_lm.models.llama import Model, ModelArgs

# Mirror the qwen3 last-logits patch on the toy: a cached forward returns only
# its final row unless MLX_OMARCHY_FULL_LOGITS=1.
_orig_call = Model.__call__


def _call(self, inputs, cache=None, input_embeddings=None):
    out = _orig_call(self, inputs, cache=cache, input_embeddings=input_embeddings)
    if cache is not None and os.environ.get("MLX_OMARCHY_FULL_LOGITS", "") != "1":
        out = out[:, -1:, :]
    return out


Model.__call__ = _call


def build(seed=0):
    mx.random.seed(seed)
    a = ModelArgs(
        model_type="llama", rms_norm_eps=1e-5, vocab_size=128, hidden_size=32,
        intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, head_dim=16, rope_theta=10000.0,
        tie_word_embeddings=False,
    )
    m = Model(a)
    m.eval()
    return m


def toy_drafter():
    cfg = {
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
        "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 64,
        "rms_norm_eps": 1e-5, "vocab_size": 128, "sliding_window": 64,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "dflash_config": {
            "block_size": 4, "conv_group_size": 16, "conv_kernel_size": 2,
            "mask_token_id": 127, "selector_rank": 16, "selector_top_k": 8,
            "target_layer_ids": [0, 1, 2], "sample_from_anchor": False,
            "input_embed_norm": False,
        },
    }
    d = df2.Inkling2DFlash2(cfg)
    d.prepare_fused(bits=None, group_size=64)
    mx.eval(d.parameters())
    return d


def plain_greedy(model, pid, n):
    cache = make_prompt_cache(model)
    toks = []
    logits = model(pid[None], cache=cache)
    tok = mx.argmax(logits[0, -1]).astype(mx.uint32)
    mx.eval(tok)
    toks.append(int(tok.item()))
    for _ in range(n - 1):
        logits = model(tok[None][None], cache=cache)
        tok = mx.argmax(logits[0, -1]).astype(mx.uint32)
        mx.eval(tok)
        toks.append(int(tok.item()))
    return toks


def run_stream(model, dflash, pid, n, **kw):
    toks, drafted = [], 0
    stream = df2.dflash2_generate_step(pid, model, dflash, max_tokens=n, **kw)
    for item in stream:
        toks.append(int(item[0]))
        drafted += bool(item[2])
    return toks, drafted


model = build()
dflash = toy_drafter()
prompt = mx.array([1, 5, 9, 2, 7, 3, 11, 4, 6, 8], dtype=mx.uint32)

orig_layer0 = model.model.layers[0]
orig_norm = model.model.norm

ref = plain_greedy(model, prompt, 24)
# Random drafter: proposals mostly rejected -> exercises verify + rollback.
for kw in (
    {"gate": False, "block_size": 4},
    {"gate": True, "block_size": 4},
    {"gate": False, "block_size": None},
    {"gate": True, "block_size": None},
    {"gate": False, "block_size": 4, "prompt_copy": True},
    {"gate": False, "block_size": None, "prompt_copy": True},
):
    toks, drafted = run_stream(model, dflash, prompt, 24, **kw)
    assert toks == ref, (kw, toks, ref)
    assert model.model.layers[0] is orig_layer0, "layer wrapper leaked"
    assert model.model.norm is orig_norm, "norm wrapper leaked"
print("parity ok")


# Deterministic greedy: a constant lm_head always predicts token 7, so the
# PromptCopy suffix drafter on an all-7 prompt proposes and gets accepted.
class ConstLogits(nn.Module):
    def __init__(self, vocab=128, pick=7):
        super().__init__()
        mask = mx.arange(vocab) == pick
        self.pattern = mx.where(mask, mx.array(10.0), mx.array(0.0))

    def __call__(self, x):
        b, l, _ = x.shape
        return mx.broadcast_to(self.pattern.astype(x.dtype)[None, None, :], (b, l, self.pattern.shape[0]))


model2 = build(seed=1)
model2.lm_head = ConstLogits()
prompt7 = mx.array([7] * 8, dtype=mx.uint32)
ref7 = plain_greedy(model2, prompt7, 20)
assert ref7 == [7] * 20, ref7

counter = {"proposed": 0}
_base = maya.PromptCopy


class _Counting(_base):
    def propose(self, count):
        out = super().propose(count)
        counter["proposed"] += len(out)
        return out


maya.PromptCopy = _Counting
try:
    toks, drafted = run_stream(model2, dflash, prompt7, 20, gate=False, block_size=4, prompt_copy=True)
finally:
    maya.PromptCopy = _base
assert toks == ref7, (toks, ref7)
assert counter["proposed"] >= 6, counter
assert drafted >= 6, drafted
toks_n, _ = run_stream(model2, dflash, prompt7, 20, gate=False, block_size=4, prompt_copy=False)
assert toks_n == ref7, (toks_n, ref7)
print("suffix ok", counter["proposed"], drafted)

# Capture: taps are the embedding output and the head input; close() restores.
cap = df2._StandardCapture(model, {0, 1})
os.environ["MLX_OMARCHY_FULL_LOGITS"] = "1"
try:
    cap.begin()
    logits = model(prompt[None], cache=make_prompt_cache(model))
    raw = cap.end()
finally:
    cap.close()
    del os.environ["MLX_OMARCHY_FULL_LOGITS"]
assert len(raw) == 3, len(raw)
assert mx.array_equal(raw[0], model.model.embed_tokens(prompt)[None]), "tap 0 is not the embedding output"
assert raw[1].shape == (1, prompt.shape[0], 32) and raw[2].shape == (1, prompt.shape[0], 32)
assert mx.array_equal(model.lm_head(raw[-1])[0], logits[0]), "last tap is not the head input"
assert model.model.layers[0] is orig_layer0 and model.model.norm is orig_norm
print("capture ok")


class Bare(nn.Module):
    def __call__(self, x):
        return x


try:
    df2._StandardCapture(Bare(), {0})
except ValueError as e:
    assert "capture=" in str(e), e
else:
    raise AssertionError("expected ValueError for capture-less target")
print("ok")
"""


@pytest.fixture(scope="module", params=["0.31.3", "0.32.0"])
def site(request, tmp_path_factory):
    root = _pristine_venv(tmp_path_factory.mktemp(f"dflash2-std-{request.param}"), request.param)
    r = subprocess.run(["bash", str(SCRIPT), str(root)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-600:] + r.stderr[-600:]
    return next(root.glob("lib/python3.*/site-packages"))


def test_toy_llama_loop_parity_suffix_and_capture(site, tmp_path):
    pytest.importorskip("mlx.core")
    env = dict(os.environ, PYTHONPATH=str(site) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for k in list(env):
        if k.startswith("MLX_OMARCHY_DFLASH2"):
            env.pop(k)
    r = subprocess.run([sys.executable, "-c", TOY], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-600:] + r.stderr[-2000:]
    assert "parity ok" in r.stdout and "suffix ok" in r.stdout and "capture ok" in r.stdout
    assert r.stdout.strip().endswith("ok")


def test_bench_self_test_and_unpinned_drafter_is_refused() -> None:
    proc = subprocess.run(
        [sys.executable, str(BENCH), "--self-test"], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "self-test: OK" in proc.stdout
    proc = subprocess.run(
        [sys.executable, str(BENCH), "--target", "t@r", "--drafter", "d=RedHatAI/x"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 2
    assert "NAME=REPO@REVISION" in proc.stderr
