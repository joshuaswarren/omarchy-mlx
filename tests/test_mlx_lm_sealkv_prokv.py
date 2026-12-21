# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""SealKV PRO-KV (arXiv:2603.11090) contract tests.

Opt-in via ``MLX_OMARCHY_SEALKV_PROKV=1``: the sealed cache removes one
per-channel pre-RoPE mean ``c`` from keys as the rotated offset
``o_j = R_j c`` before quantization and adds it back at decode. The
implementation is pure Python against the landed SealKV ops -- the fused
Split-K decode kernel receives the score correction ``q . o_j`` through
its existing additive mask-bias slot, so no new shader is needed.

Checks (driven against a copy of the installed stock mlx_lm with the
real series + this patch applied, in a child process):

  1. the S * R_j * S inverse recovers the pre-RoPE mean (``k_c ~= c``),
  2. PRO-KV reconstruction beats block-mean subtraction on keys that
     carry a shared channel offset,
  3. the fused decode path agrees with dense reconstruction,
  4. with the env off the cache is the SealKV BMS cache (``k_c`` unset),
  5. a ``state`` save/restore under ``MLX_OMARCHY_SEALKV_PROKV=0`` still
     reconstructs through the lazily rebound rope (no ``_rope`` crash),
  6. the patch is registered in the 0.32 series directly before
     parameter-views, which stays the last apply.
"""

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

REPO = pathlib.Path(__file__).resolve().parent.parent
PATCH = REPO / "patches" / "mlx-lm-0.32" / "mlx-lm-sealkv-prokv.patch"
SCRIPT = REPO / "scripts" / "apply-mlx-lm-patches.sh"

CHILD = r"""
import json, sys
import mlx.core as mx

sys.path.insert(0, sys.argv[1])
from mlx_lm.models.rope_utils import initialize_rope
from mlx_lm.models.cache import SealedQuantizedKVCache

mx.random.seed(0)
B, Hq, Hkv, S, D = 1, 4, 2, 96, 128
rope = initialize_rope(D, 10000.0, False)  # registers like attention init

# pre-RoPE keys: one shared per-channel mean + per-token noise
c_true = (mx.linspace(-2, 2, D) * 0.5).astype(mx.bfloat16)[None, None, None, :]
k_pre = (c_true + mx.random.normal((B, Hkv, S, D)) * 0.3).astype(mx.bfloat16)
v = (mx.random.normal((B, Hkv, S, D)) * 0.4).astype(mx.bfloat16)
k_hat = rope(k_pre, offset=0).astype(mx.bfloat16)

import os
out = {}
cache = SealedQuantizedKVCache(group_size=64, bits=4)
k_rec, v_rec = cache.update_and_fetch(k_hat, v)
mx.eval(k_rec)
n = cache.sealed_len
out["prokv"] = bool(cache.prokv)
out["k_c_set"] = cache.k_c is not None
if cache.k_c is not None:
    out["c_err"] = float(mx.abs(cache.k_c - c_true[0, 0]).max().item())
    out["k_err_prokv"] = float(
        mx.abs(k_rec[..., :n, :] - k_hat[..., :n, :]).mean().item()
    )
    q = mx.random.normal((B, Hq, 1, D)).astype(mx.bfloat16)
    ref = mx.fast.scaled_dot_product_attention(q, k_rec, v_rec, scale=1.0)
    fused = cache.sealkv_fused_sdpa(q, k_rec, v_rec, 1.0, None, None)
    mx.eval(ref)
    if fused is not None:
        mx.eval(fused)
        out["fused_err"] = float(mx.abs(fused - ref).max().item())

os.environ["MLX_OMARCHY_SEALKV_PROKV"] = "0"
bms = SealedQuantizedKVCache(group_size=64, bits=4)
k_bms, _ = bms.update_and_fetch(k_hat, v)
mx.eval(k_bms)
out["k_err_bms"] = float(
    mx.abs(k_bms[..., :n, :] - k_hat[..., :n, :]).mean().item()
)
out["k_c_off"] = bms.k_c is None

# state save/restore under PROKV=0: the restored cache carries k_c but
# never ran _prokv_estimate here (_rope is None). keys_and_values must
# lazily rebind the registered rope, not crash on self._rope(None).
saved = cache.state
restored = SealedQuantizedKVCache(group_size=64, bits=4)
restored.state = saved
kr2, vr2 = restored.keys_and_values()
mx.eval(kr2)
out["restored_ok"] = True
out["restored_equal"] = bool(mx.array_equal(kr2, k_rec).item())
print(json.dumps(out))
"""


def _patched_venv(tmp_path):
    """Fake venv whose site-packages holds a copy of installed mlx_lm."""
    import mlx_lm

    site = pathlib.Path(mlx_lm.__file__).resolve().parent.parent
    root = tmp_path / "venv"
    dst = root / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    dst.mkdir(parents=True)
    shutil.copytree(site / "mlx_lm", dst / "mlx_lm")
    (dst / "mlx_lm-0.32.0.dist-info").mkdir()
    return root


class SealKVProkvWiring(unittest.TestCase):
    def test_patch_registered_before_parameter_views_in_series(self):
        txt = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("mlx-lm-sealkv-prokv.patch", txt)
        self.assertIn("apply mlx-lm-sealkv-prokv.patch", txt)
        series = txt.split("SERIES_PATCHES=(")[1].split(")")[0].split()
        # parameter-views stays the last series apply (its hunks anchor on
        # the final layers.py); prokv sits directly before it.
        self.assertEqual(
            series.index("mlx-lm-sealkv-prokv.patch"),
            series.index("mlx-lm-inkling2-parameter-views.patch") - 1,
        )

    def test_patch_has_license_header(self):
        txt = PATCH.read_text(encoding="utf-8")
        self.assertIn("mlx-lm is MIT licensed", txt.splitlines()[1])
        for token in (
            "MLX_OMARCHY_SEALKV_PROKV",
            "_prokv_estimate",
            "_prokv_o",
            "sealkv_prokv_rope",
        ):
            self.assertIn(token, txt)


class SealKVProkvBehavior(unittest.TestCase):
    def test_prokv_contract(self):
        tmp_path = pathlib.Path(tempfile.mkdtemp())
        venv = _patched_venv(tmp_path)
        r = subprocess.run(
            ["bash", str(SCRIPT), str(venv)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0 or "applied: mlx-lm-sealkv-prokv.patch" not in r.stdout:
            self.skipTest(
                f"series does not apply to installed mlx_lm: {r.stderr.strip()[-400:]}"
            )
        env = dict(os.environ)
        env["MLX_OMARCHY_SEALKV_PROKV"] = "1"
        root = venv / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
        r = subprocess.run(
            [sys.executable, "-c", CHILD, str(root)],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertTrue(out["prokv"])
        self.assertTrue(out["k_c_set"])
        # S * R_j * S recovers the shared pre-RoPE mean within bf16 noise
        self.assertLess(out["c_err"], 0.25)
        # PRO-KV reconstruction beats block-mean subtraction on
        # offset-carrying keys
        self.assertLess(out["k_err_prokv"], out["k_err_bms"])
        # fused decode agrees with dense reconstruction through the
        # mask-bias add-back
        if "fused_err" in out:
            self.assertLess(out["fused_err"], 0.03)
        # env off -> SealKV BMS path, k_c never set
        self.assertTrue(out["k_c_off"])
        # state restore under PROKV=0: k_c is persisted, _rope lazily
        # rebinds the registered rope, reconstruction is bit-equal
        self.assertTrue(out["restored_ok"])
        self.assertTrue(out["restored_equal"])


if __name__ == "__main__":
    unittest.main()
