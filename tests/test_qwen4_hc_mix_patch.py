# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract & idempotency tests for Qwen4 HC mixer + inject + MoE residual wiring."""

import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
VENDOR_LAYERS = (
    REPO / "scripts" / "vendor" / "mlx_lm_qwen4_exp" / "models" / "qwen4_exp" / "layers.py"
)
PATCH_HC = REPO / "scripts" / "patch-mlx-lm-qwen4-hc-mix.py"
PATCH_MOE = REPO / "scripts" / "patch-mlx-lm-qwen4-moe-combine.py"
SHADERS = REPO / "overlay" / "mlx" / "backend" / "omarchy" / "shaders"


class Qwen4HcMixPatchContract(unittest.TestCase):
    def _make_venv(self, layers_src: str) -> tuple[tempfile.TemporaryDirectory, pathlib.Path, pathlib.Path]:
        td = tempfile.TemporaryDirectory()
        venv = pathlib.Path(td.name)
        target = venv / "lib" / "python3.12" / "site-packages" / "mlx_lm" / "models" / "qwen4_exp" / "layers.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(layers_src)
        return td, venv, target

    def test_hc_mix_and_inject_apply_and_are_idempotent_on_vendored_layers(self):
        td, venv, target = self._make_venv(VENDOR_LAYERS.read_text())
        try:
            r1 = subprocess.run([sys.executable, str(PATCH_HC), str(venv)], capture_output=True, text=True, check=True)
            self.assertIn("applied", r1.stdout)
            patched = target.read_text()
            self.assertIn("mx.fast.hc_residual_mix(", patched)
            self.assertIn("w_down.bits in (4, 8)", patched)
            self.assertIn("w_up.bits in (4, 8)", patched)
            self.assertIn("mx.fast.hc_inject(", patched)
            self.assertIn("mx.fast.hc_combine(up, normed, self.hc)", patched)
            compile(patched, str(target), "exec")

            r2 = subprocess.run([sys.executable, str(PATCH_HC), str(venv)], capture_output=True, text=True, check=True)
            self.assertIn("already applied", r2.stdout)
            self.assertEqual(target.read_text(), patched)
        finally:
            td.cleanup()

    def test_hc_mix_upgrades_a_venv_patched_before_hc_combine(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("patch_hc", PATCH_HC)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertNotIn("hc_combine", mod.NEW_VENDORED_PREV)

        stock = VENDOR_LAYERS.read_text()
        td, venv, target = self._make_venv(stock)
        try:
            subprocess.run([sys.executable, str(PATCH_HC), str(venv)], capture_output=True, text=True, check=True)
            fresh = target.read_text()
            target.write_text(fresh.replace(mod.NEW_VENDORED, mod.NEW_VENDORED_PREV, 1))
            self.assertNotIn("hc_combine", target.read_text())
            subprocess.run([sys.executable, str(PATCH_HC), str(venv)], capture_output=True, text=True, check=True)
            self.assertEqual(target.read_text(), fresh)
        finally:
            td.cleanup()

    def test_moe_combine_and_shared_residual_apply_and_are_idempotent(self):
        td, venv, target = self._make_venv(VENDOR_LAYERS.read_text())
        try:
            r1 = subprocess.run([sys.executable, str(PATCH_MOE), str(venv)], capture_output=True, text=True, check=True)
            self.assertIn("applied", r1.stdout)
            patched = target.read_text()
            self.assertIn("mx.fast.inkling_moe_combine(", patched)
            self.assertIn("mx.fast.moe_shared_residual(", patched)

            r2 = subprocess.run([sys.executable, str(PATCH_MOE), str(venv)], capture_output=True, text=True, check=True)
            self.assertIn("already applied", r2.stdout)
            self.assertEqual(target.read_text(), patched)
        finally:
            td.cleanup()

    def test_upgrade_from_previous_patch_versions(self):
        # Verify an already-patched venv from pre-PR main upgrades cleanly
        # without requiring git history.
        import importlib.util

        spec = importlib.util.spec_from_file_location("patch_moe", PATCH_MOE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        src = VENDOR_LAYERS.read_text()
        self.assertIn(mod.OLD, src)
        pre_pr_patched = src.replace(mod.OLD, mod.OLD_PREV, 1)
        td, venv, target = self._make_venv(pre_pr_patched)
        try:
            r1 = subprocess.run([sys.executable, str(PATCH_MOE), str(venv)], capture_output=True, text=True, check=True)
            self.assertIn("applied", r1.stdout)
            self.assertIn("mx.fast.moe_shared_residual(", target.read_text())
            compile(target.read_text(), str(target), "exec")
        finally:
            td.cleanup()

    def test_both_patchers_chain_cleanly_in_installer_order(self):
        td, venv, target = self._make_venv(VENDOR_LAYERS.read_text())
        try:
            for script in (PATCH_HC, PATCH_MOE):
                r = subprocess.run([sys.executable, str(script), str(venv)], capture_output=True, text=True, check=True)
                self.assertIn("applied", r.stdout)
            after_first = target.read_text()
            for script in (PATCH_HC, PATCH_MOE):
                r = subprocess.run([sys.executable, str(script), str(venv)], capture_output=True, text=True, check=True)
                self.assertIn("already applied", r.stdout)
            self.assertEqual(target.read_text(), after_first)
            compile(after_first, str(target), "exec")
        finally:
            td.cleanup()

    def test_hc_mix_shaders_static_invariants(self):
        down_q4 = (SHADERS / "hc_mix_down_gate_q4.comp").read_text()
        self.assertIn("shared float term[2048];", down_q4)
        self.assertNotIn("p_sh[2048]", down_q4)
        self.assertNotIn("n_sh[1024]", down_q4)
        self.assertIn("((hd & 63u) == 0u) && ((params.matrix_m & 7u) == 0u)", down_q4)

        up_q4 = (SHADERS / "hc_mix_up_combine_q4.comp").read_text()
        self.assertIsNone(re.search(r"^\s*shared\b", up_q4, re.M))
        self.assertNotIn("barrier()", up_q4)
        self.assertIn("((lowrank & 63u) == 0u) && ((hd & 7u) == 0u)", up_q4)
        self.assertIn("lowrank == 256u && hc == 4u && use_2w", up_q4)
        self.assertIn("subgroupShuffleXor", up_q4)

        up_q8 = (SHADERS / "hc_mix_up_combine.comp").read_text()
        self.assertIsNone(re.search(r"^\s*shared\b", up_q8, re.M))
        self.assertNotIn("barrier()", up_q8)


if __name__ == "__main__":
    unittest.main()
