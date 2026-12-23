"""Tests for the vendored qwen4 model packages and their install step.

The packaged venv pins mlx-lm 0.31.3, which predates both the qwen4_exp
modules and the qwen4_moe model type, so `import mlx_lm.models.qwen4_moe`
failed in every packaged venv (Darkhorse launch blocker, 2026-12-13).
These tests pin the contract:

- install-vendored-mlx-lm-models.sh puts the vendored packages into the
  venv when the base mlx_lm lacks them, reports "left stock" for a
  module the base already ships, and skips cleanly without the vendor
  tree;
- apply-mlx-lm-patches.sh invokes the installer;
- the landed files import as a package graph with mlx stubbed, the
  qwen4_moe shim resolves to the qwen4_exp implementation, and
  ModelArgs parses the outer multimodal config shape a Qwen4-35B-A3B
  checkpoint ships (model_type qwen4_moe + text_config).

No mlx import and no network: mlx and mlx_lm are stubbed, and the venv
is a fixture tree.
"""

import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys
import types
import unittest
from unittest import mock

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
INSTALLER = REPO / "scripts" / "install-vendored-mlx-lm-models.sh"
PATCH_SCRIPT = REPO / "scripts" / "apply-mlx-lm-patches.sh"
VENDOR_MODELS = REPO / "scripts" / "vendor" / "mlx_lm_qwen4_exp" / "models"

# The outer config of mlx-community/Qwen4-35B-A3B-4bit (model_type
# qwen4_moe), trimmed to the fields TextArgs requires plus defaults.
QWEN4_MOE_CONFIG = {
    "model_type": "qwen4_moe",
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "text_config": {
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 128,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 10000.0},
        "eos_token_id": 1,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "hc_count": 2,
        "hc_lowrank": 4,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 16,
        "indexer_budget": 64,
        "indexer_compress_ratio": 2,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 64,
        "ple_embed_dim": 8,
        "ple_layer_ids": [1, 3],
    },
}


def make_checkout_fixture(root: pathlib.Path, with_vendor: bool = True) -> pathlib.Path:
    """A minimal checkout layout: scripts/install-vendored-mlx-lm-models.sh
    plus, when with_vendor, the vendored model tree. The installer resolves
    its vendor dir from its own location, so the fixture gets a copy."""
    installer_dir = root / "scripts"
    installer_dir.mkdir(parents=True)
    if with_vendor:
        shutil.copytree(VENDOR_MODELS, root / "scripts" / "vendor" / "mlx_lm_qwen4_exp" / "models")
    installer = installer_dir / "install-vendored-mlx-lm-models.sh"
    shutil.copy(INSTALLER, installer)
    site = root / "venv" / "lib" / "python3.14" / "site-packages" / "mlx_lm"
    (site / "models").mkdir(parents=True)
    (site / "generate.py").write_text("# fixture: no StopSequences class\n")
    return root


def run_installer(case_root: pathlib.Path, with_vendor: bool = True):
    checkout = make_checkout_fixture(case_root, with_vendor=with_vendor)
    env = dict(os.environ)
    env.pop("MLX_OMARCHY_CONV_RING", None)
    proc = subprocess.run(
        ["/usr/bin/bash", str(checkout / "scripts" / "install-vendored-mlx-lm-models.sh"),
         str(checkout / "venv")],
        capture_output=True, text=True, env=env, timeout=60, check=False,
    )
    return proc, checkout / "venv"


def site_models(venv: pathlib.Path) -> pathlib.Path:
    return venv / "lib" / "python3.14" / "site-packages" / "mlx_lm" / "models"


class InstallerContract(unittest.TestCase):
    def setUp(self):
        self.root = pathlib.Path(__file__).resolve().parent / "_vendored_qwen4_fixture"
        if self.root.exists():
            shutil.rmtree(self.root)
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def test_install_puts_both_packages_in_the_venv(self):
        proc, venv = run_installer(self.root / "case")
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("vendored-model qwen4_exp: installed", proc.stdout)
        self.assertIn("vendored-model qwen4_moe: installed", proc.stdout)
        self.assertTrue((site_models(venv) / "qwen4_exp" / "layers.py").is_file())
        self.assertTrue((site_models(venv) / "qwen4_moe" / "__init__.py").is_file())

    def test_second_run_reports_left_stock_and_keeps_files(self):
        proc, venv = run_installer(self.root / "case")
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        env = dict(os.environ)
        proc2 = subprocess.run(
            ["/usr/bin/bash", str(INSTALLER), str(venv)],
            capture_output=True, text=True, env=env, timeout=60, check=False,
        )
        self.assertEqual(proc2.returncode, 0, proc2.stderr[-2000:])
        self.assertIn("vendored-model qwen4_exp: base mlx_lm ships it; left stock", proc2.stdout)
        self.assertTrue((site_models(venv) / "qwen4_moe" / "__init__.py").is_file())

    def test_base_shipped_module_is_left_stock(self):
        checkout = make_checkout_fixture(self.root / "case", with_vendor=True)
        venv = checkout / "venv"
        shipped = site_models(venv) / "qwen4_moe" / "__init__.py"
        shipped.parent.mkdir(parents=True, exist_ok=True)
        shipped.write_text("# upstream module\n")
        proc = subprocess.run(
            ["/usr/bin/bash", str(checkout / "scripts" / "install-vendored-mlx-lm-models.sh"), str(venv)],
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("vendored-model qwen4_moe: base mlx_lm ships it; left stock", proc.stdout)
        self.assertEqual(shipped.read_text(), "# upstream module\n")

    def test_missing_vendor_tree_skips_cleanly(self):
        proc, _ = run_installer(self.root / "novendor", with_vendor=False)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("vendored models:", proc.stdout)
        self.assertIn("skipped", proc.stdout)

    def test_venv_without_mlx_lm_exits_3(self):
        checkout = make_checkout_fixture(self.root / "bare", with_vendor=False)
        proc = subprocess.run(
            ["/usr/bin/bash", str(checkout / "scripts" / "install-vendored-mlx-lm-models.sh"),
             str(self.root / "bare2")],
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(proc.returncode, 3)
        self.assertIn("mlx_lm not found", proc.stderr)

    def test_patch_script_invokes_the_installer(self):
        self.assertIn(
            "install-vendored-mlx-lm-models.sh",
            PATCH_SCRIPT.read_text(),
        )


def _stub_mlx_and_mlx_lm():
    """The smallest mx/nn/mlx_lm surface the vendored files touch at import time."""
    mx = types.ModuleType("mlx")
    mx_core = types.ModuleType("mlx.core")
    # A class, not a callable: def-time annotations use `mx.array | None`.
    mx_core.array = type("mx_array", (), {})
    mx_core.float32 = "float32"
    mx_core.int32 = "int32"
    mx_core.Dtype = str
    mx_core.metal = None  # the Linux mlx build has no mx.metal
    mx.nn = types.ModuleType("mlx.nn")

    class Module:
        def __init__(self, *args, **kwargs):
            pass

    mx.nn.Module = Module
    mx.fast = types.ModuleType("mlx.fast")
    sys.modules["mlx"] = mx
    sys.modules["mlx.core"] = mx_core
    sys.modules["mlx.nn"] = mx.nn
    sys.modules["mlx.fast"] = mx.fast

    mlx_lm = types.ModuleType("mlx_lm")
    models_pkg = types.ModuleType("mlx_lm.models")
    models_pkg.__path__ = [str(REPO / "tests")]
    base = types.ModuleType("mlx_lm.models.base")
    base.BaseModelArgs = type("BaseModelArgs", (), {})
    base.create_attention_mask = lambda *a, **k: None
    base.create_ssm_mask = lambda *a, **k: None
    base.scaled_dot_product_attention = lambda *a, **k: None
    cache = types.ModuleType("mlx_lm.models.cache")
    cache.KVCache = type("KVCache", (), {})
    cache.ArraysCache = type("ArraysCache", (), {})
    cache.CacheList = type("CacheList", (), {})
    switch = types.ModuleType("mlx_lm.models.switch_layers")
    switch.SwitchGLU = type("SwitchGLU", (), {})
    gated = types.ModuleType("mlx_lm.models.gated_delta")
    gated.gated_delta_update = lambda *a, **k: None
    sys.modules["mlx_lm"] = mlx_lm
    sys.modules["mlx_lm.models"] = models_pkg
    sys.modules["mlx_lm.models.base"] = base
    sys.modules["mlx_lm.models.cache"] = cache
    sys.modules["mlx_lm.models.switch_layers"] = switch
    sys.modules["mlx_lm.models.gated_delta"] = gated


def _load_as(name: str, path: pathlib.Path, is_pkg: bool):
    if is_pkg:
        init = path / "__init__.py"
        spec = importlib.util.spec_from_file_location(
            name, init, submodule_search_locations=[str(path)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class ImportGraphAndConfig(unittest.TestCase):
    """The landed files import as a package graph with mlx stubbed."""

    def setUp(self):
        self._added = []
        self.addCleanup(self._unload)

    def _unload(self):
        for name in self._added:
            sys.modules.pop(name, None)

    def _track(self, *names):
        self._added.extend(names)

    def test_shim_resolves_and_parses_outer_config(self):
        _stub_mlx_and_mlx_lm()
        import dataclasses

        base = sys.modules["mlx_lm.models.base"]

        class BaseModelArgs:
            @classmethod
            def from_dict(cls, args):
                fields = {f.name for f in dataclasses.fields(cls)}
                return cls(**{k: v for k, v in args.items() if k in fields})

        base.BaseModelArgs = BaseModelArgs
        self._track(
            "mlx", "mlx.core", "mlx.nn", "mlx.fast", "mlx_lm", "mlx_lm.models",
            "mlx_lm.models.base", "mlx_lm.models.cache", "mlx_lm.models.switch_layers",
            "mlx_lm.models.gated_delta",
        )

        _load_as("mlx_lm.models.qwen4_exp", VENDOR_MODELS / "qwen4_exp", is_pkg=True)
        self._track("mlx_lm.models.qwen4_exp")
        for mod in ("config", "checkpoint", "_sparse_attention", "layers", "model"):
            _load_as(
                f"mlx_lm.models.qwen4_exp.{mod}",
                VENDOR_MODELS / "qwen4_exp" / f"{mod}.py",
                is_pkg=False,
            )
            self._track(f"mlx_lm.models.qwen4_exp.{mod}")

        shim = _load_as("mlx_lm.models.qwen4_moe", VENDOR_MODELS / "qwen4_moe", is_pkg=True)
        self._track("mlx_lm.models.qwen4_moe")

        model_mod = sys.modules["mlx_lm.models.qwen4_exp.model"]
        self.assertIs(shim.Model, model_mod.Model)
        args = shim.ModelArgs.from_dict(QWEN4_MOE_CONFIG)
        self.assertEqual(args.model_type, "qwen4_moe")
        self.assertEqual(args.text.num_experts, 8)
        # layer_types derive from full_attention_interval when absent.
        self.assertEqual(len(args.text.layer_types), 4)
        self.assertEqual(args.text.layer_types[-1], "full_attention")

    def test_sanitize_drops_the_vision_tower_under_every_prefix(self):
        # mlx-community/Qwen4-35B-A3B-4bit stores its 333 vision weights as
        # model.vision_tower.*; any key sanitize keeps fails mlx_lm.load's strict
        # load with "Received ... parameters not in model".
        _stub_mlx_and_mlx_lm()
        self._track(
            "mlx", "mlx.core", "mlx.nn", "mlx.fast", "mlx_lm", "mlx_lm.models",
            "mlx_lm.models.base", "mlx_lm.models.cache", "mlx_lm.models.switch_layers",
            "mlx_lm.models.gated_delta",
        )
        _load_as("mlx_lm.models.qwen4_exp", VENDOR_MODELS / "qwen4_exp", is_pkg=True)
        self._track("mlx_lm.models.qwen4_exp")
        checkpoint = _load_as(
            "mlx_lm.models.qwen4_exp.checkpoint",
            VENDOR_MODELS / "qwen4_exp" / "checkpoint.py",
            is_pkg=False,
        )
        self._track("mlx_lm.models.qwen4_exp.checkpoint")

        text = ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight"]
        vision = [
            "model.vision_tower.blocks.0.norm1.weight",
            "model.vision_tower.merger.linear_fc1.weight",
            "model.vision_tower.patch_embed.proj.weight",
            "model.vision_tower.pos_embed.weight",
            "model.visual.blocks.0.attn.qkv.weight",
            "visual.blocks.0.attn.qkv.weight",
            "vision_tower.blocks.0.norm1.weight",
        ]
        out = checkpoint.sanitize(None, {k: object() for k in text + vision})
        self.assertEqual(sorted(out), sorted(text))

    def test_one_token_sparse_decode_runs_the_fused_op(self):
        # Past the indexer budget every decoded token attends over the picked cache
        # rows. mx.fast.indexed_attention does that in one dispatch; the result must
        # match gather + masked SDPA, and unselected slots must not leak in.
        _stub_mlx_and_mlx_lm()
        self._track(
            "mlx", "mlx.core", "mlx.nn", "mlx.fast", "mlx_lm", "mlx_lm.models",
            "mlx_lm.models.base", "mlx_lm.models.cache", "mlx_lm.models.switch_layers",
            "mlx_lm.models.gated_delta",
        )
        _load_as("mlx_lm.models.qwen4_exp", VENDOR_MODELS / "qwen4_exp", is_pkg=True)
        self._track("mlx_lm.models.qwen4_exp")
        for mod in ("config", "_sparse_attention", "layers"):
            _load_as(f"mlx_lm.models.qwen4_exp.{mod}", VENDOR_MODELS / "qwen4_exp" / f"{mod}.py", is_pkg=False)
            self._track(f"mlx_lm.models.qwen4_exp.{mod}")
        layers = sys.modules["mlx_lm.models.qwen4_exp.layers"]

        def sdpa(q, k, v, *, scale, mask):
            k, v = (np.repeat(a, q.shape[1] // a.shape[1], axis=1) for a in (k, v))
            score = np.where(mask, q @ k.swapaxes(-1, -2) * scale, -np.inf)
            w = np.exp(score - score.max(-1, keepdims=True))
            return w / w.sum(-1, keepdims=True) @ v

        fused_calls = []

        def indexed(q, k, v, idx, scale):
            fused_calls.append(idx)
            return sdpa(q, k[:, :, idx[0]], v[:, :, idx[0]], scale=scale, mask=idx[0] >= 0)

        def attend(batch, *, switch=None, has_op=True):
            rng = np.random.default_rng(0)
            q, k, v = (rng.normal(size=(batch, h, t, 8)) for h, t in ((4, 1), (2, 32), (2, 32)))
            k[:, :, 31] = v[:, :, 31] = 1e3  # what the two unselected slots point at
            tok = np.broadcast_to(np.array([3, 9, 20, 31, 31], np.int32), (batch, 1, 5))
            valid = tok != 31
            fast = types.SimpleNamespace(scaled_dot_product_attention=sdpa)
            if has_op:
                fast.indexed_attention = indexed
            np_mx = types.SimpleNamespace(
                where=np.where, arange=np.arange, take=np.take, int32=np.int32, fast=fast)
            attn = types.SimpleNamespace(
                n_kv_heads=2, scale=8**-0.5, sparse_prefill_fused=True, training=False)
            fused_calls.clear()
            with mock.patch.object(layers, "mx", np_mx), mock.patch.dict(os.environ):
                os.environ.pop("MLX_OMARCHY_INDEXED_ATTENTION", None)
                if switch is not None:
                    os.environ["MLX_OMARCHY_INDEXED_ATTENTION"] = switch
                out = layers.Attention._sparse_attention(attn, q, k, v, tok, valid)
            return out, len(fused_calls)

        composed, calls = attend(1, switch="0")
        self.assertEqual(calls, 0)
        fused, calls = attend(1)
        self.assertEqual(calls, 1)
        np.testing.assert_allclose(fused, composed, rtol=1e-12)
        # The op takes one sequence, and older wheels do not have it.
        self.assertEqual(attend(2)[1], 0)
        old_wheel, calls = attend(1, has_op=False)
        self.assertEqual(calls, 0)
        np.testing.assert_array_equal(old_wheel, composed)


if __name__ == "__main__":
    unittest.main()
