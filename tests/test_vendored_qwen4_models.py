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
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

REPO = pathlib.Path(__file__).absolute().parent.parent
INSTALLER = REPO / "scripts" / "install-vendored-mlx-lm-models.sh"
PATCH_SCRIPT = REPO / "scripts" / "apply-mlx-lm-patches.sh"
GDN_PATCH = REPO / "scripts" / "patch-mlx-lm-qwen4-gdn-conv.py"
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
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)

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

    def test_gdn_patch_reapply_and_drift(self):
        _, venv = run_installer(self.root / "gdn")
        target = site_models(venv) / "qwen4_exp" / "layers.py"
        stock = target.read_text()
        cmd = [sys.executable, str(GDN_PATCH), str(venv)]
        subprocess.run(cmd, capture_output=True, check=True)
        installed = target.read_text()
        self.assertIn("mx.fast.gdn_conv_update(", installed)
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertIn("already applied", result.stdout)
        self.assertEqual(target.read_text(), installed)

        for drifted in ("import math\n# other model layout\n", stock.replace("import math\n", "")):
            target.write_text(drifted)
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertIn("drifted", result.stdout)
            self.assertEqual(target.read_text(), drifted)
        target.unlink()
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertIn("no qwen4_exp/layers.py", result.stdout)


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
    base.quantized_scaled_dot_product_attention = lambda *a, **k: None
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

    def test_installed_qwen4_decode_conv_routes_only_eligible_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, venv = run_installer(pathlib.Path(tmp), with_vendor=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            # Run the model-specific patch from the same command used in packaging.
            for line in PATCH_SCRIPT.read_text().splitlines():
                if line.startswith('python3 "$ROOT/scripts/patch-mlx-lm-qwen4-gdn-conv.py"'):
                    subprocess.run(
                        ["/usr/bin/bash", "-ec", line],
                        env={**os.environ, "ROOT": str(REPO), "VENV": str(venv)},
                        check=True,
                    )
            vendor = site_models(venv) / "qwen4_exp"
            _stub_mlx_and_mlx_lm()
            self._track(
                "mlx", "mlx.core", "mlx.nn", "mlx.fast", "mlx_lm", "mlx_lm.models",
                "mlx_lm.models.base", "mlx_lm.models.cache", "mlx_lm.models.switch_layers",
                "mlx_lm.models.gated_delta", "mlx_lm.models.qwen4_exp",
                "mlx_lm.models.qwen4_exp.layers",
                "mlx_lm.models.qwen4_exp._sparse_attention",
                "mlx_lm.models.qwen4_exp.config",
            )
            _load_as("mlx_lm.models.qwen4_exp", vendor, is_pkg=True)
            layers = _load_as("mlx_lm.models.qwen4_exp.layers", vendor / "layers.py", False)

            class SplitReached(Exception):
                pass

            class Cache(list):
                lengths = None

            class Array:
                def __init__(self, shape, dtype="bf16"):
                    self.shape, self.dtype = shape, dtype

                def reshape(self, *shape):
                    return self

            net = layers.GatedDeltaNet.__new__(layers.GatedDeltaNet)
            state = Array((1, 3, 8))
            weight = Array((8, 4, 1))
            conv_in, convolved, activated, carried = (object() for _ in range(4))
            net.n_v = net.dv = 1
            net.key_dim, net.conv_kernel_size, net.conv_dim = 2, 4, 8
            net.training = False
            net.in_proj_qkv = net.in_proj_z = net.in_proj_a = net.in_proj_b = lambda x: x
            net.conv1d = Mock(weight=weight, return_value=convolved)
            layers.nn.silu = Mock(return_value=activated)
            layers._keep_last = Mock(return_value=carried)
            mx = layers.mx
            mx.fast = types.SimpleNamespace()
            mx.bfloat16, mx.gpu = "bf16", "gpu"
            mx.default_device = Mock(return_value=mx.gpu)
            mx.where = lambda mask, x, fill: x
            mx.concatenate = Mock(return_value=conv_in)
            mx.split = Mock(side_effect=SplitReached)
            fused = Mock(return_value=(activated, carried))

            for case in ("eligible", "default", "prefill", "padding", "mask", "fp16",
                         "cpu", "training", "missing_op"):
                with self.subTest(case=case), patch.dict(
                    os.environ, {"MLX_OMARCHY_QWEN4_GDN_CONV": "1"}
                ):
                    if case == "default":
                        del os.environ["MLX_OMARCHY_QWEN4_GDN_CONV"]
                    net.training = case == "training"
                    cache = Cache([state, None])
                    cache.lengths = object() if case == "padding" else None
                    mx.default_device.return_value = "cpu" if case == "cpu" else mx.gpu
                    mx.fast.gdn_conv_update = fused
                    if case == "missing_op":
                        del mx.fast.gdn_conv_update
                    x = Array((1, 2 if case == "prefill" else 1, 8),
                              "fp16" if case == "fp16" else "bf16")
                    mask = {(..., None): None} if case == "mask" else None
                    fused.reset_mock()
                    mx.concatenate.reset_mock()
                    with self.assertRaises(SplitReached):
                        net(x, mask=mask, cache=cache)
                    if case == "eligible":
                        fused.assert_called_once_with(state, x, weight, activate=True)
                        mx.concatenate.assert_not_called()
                    else:
                        fused.assert_not_called()
                        mx.concatenate.assert_called_once_with([state, x], axis=1)
                    self.assertIs(cache[0], carried)
                    self.assertIs(mx.split.call_args.args[0], activated)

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


if __name__ == "__main__":
    unittest.main()
