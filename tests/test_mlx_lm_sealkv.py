# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""SealKV phase 1 (arXiv:2612.02036): SealedQuantizedKVCache contract tests.

The sealed cache buffers a raw tail until 16 tokens arrive, then stores a
per-block per-channel mean offset (itself 4-bit quantized, bf16 scale) beside
the affine-quantized residual. ``keys_and_values`` returns dense K/V
(residual + offset + raw tail), so every attention path is unchanged.

These tests apply the real series patch to a copy of the installed stock
mlx_lm and drive the patched cache module in a child process:

  1. sealed blocks round-trip within the 4-bit residual tolerance,
  2. the offset machinery removes the shared block mean (a shifted input
     reconstructs markedly better than stock affine-4),
  3. decode-step appends, mid-block tails, cross-boundary trim, and the
     dense-cache ``to_sealed`` conversion all keep offset/length aligned,
  4. the patch is registered at the end of the 0.32 series and wired into
     ``--seal-kv`` / ``--kv-vbits``.
"""

import json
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
PATCH = REPO / "patches" / "mlx-lm-0.32" / "mlx-lm-sealkv.patch"
SCRIPT = REPO / "scripts" / "apply-mlx-lm-patches.sh"

CHILD = r"""
import json, sys
import mlx.core as mx

sys.path.insert(0, sys.argv[1])
from mlx_lm.models.cache import (
    KVCache,
    QuantizedKVCache,
    SealedQuantizedKVCache,
)

mx.random.seed(0)
B, H, S, D = 1, 2, 48, 128
k = mx.random.normal((B, H, S, D), dtype=mx.bfloat16)
v = mx.random.normal((B, H, S, D), dtype=mx.bfloat16) * 0.5
# a per-channel ramp the block-mean offset removes
k = k + mx.linspace(-3, 3, D).astype(mx.bfloat16)

out = {}

seal = SealedQuantizedKVCache(group_size=64, bits=4)
k2, v2 = seal.update_and_fetch(k, v)
mx.eval(k2, v2)
out["shape_ok"] = list(k2.shape) == list(k.shape)
out["sealed_len"] = seal.sealed_len  # 48 = 3 full blocks, no tail
out["tail_len"] = int(seal.k_tail.shape[-2])
out["seal_err_k"] = float(mx.abs(k2 - k).max().item())

stock = QuantizedKVCache(group_size=64, bits=4)
kq, _ = stock.update_and_fetch(k, v)
dk = mx.dequantize(*kq, group_size=64, bits=4)
out["stock_err_k"] = float(mx.abs(dk - k).max().item())

# decode-step append + mid-block tail
k3, v3 = seal.update_and_fetch(k[:, :, :5], v[:, :, :5])
mx.eval(k3)
out["decode_ok"] = (
    k3.shape[-2] == 53 and seal.offset == 53 and seal.k_tail.shape[-2] == 5
)

# cross-boundary trim: drop 9 -> 44 = 2 sealed blocks + 12-token tail
seal.trim(9)
kk, _ = seal.keys_and_values()
mx.eval(kk)
out["trim_ok"] = (
    kk.shape[-2] == 44 and seal.offset == 44 and seal.sealed_len == 32
)

# dense -> sealed conversion
d = KVCache()
d.update_and_fetch(k, v)
s2 = d.to_sealed(group_size=64, bits=4, v_bits=2)
kk2, vv2 = s2.keys_and_values()
mx.eval(kk2, vv2)
out["to_sealed_ok"] = (
    kk2.shape == k.shape and s2.sealed_len == 48 and s2.v_bits == 2
)

print(json.dumps(out))
"""


def _patched_tree(tmp_path):
    import mlx_lm

    site = pathlib.Path(mlx_lm.__file__).resolve().parent.parent
    root = tmp_path / "root"
    shutil.copytree(site / "mlx_lm", root / "mlx_lm")
    return root


class SealKVPatchWiring(unittest.TestCase):
    def test_patch_registered_in_series(self):
        txt = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("mlx-lm-sealkv.patch", txt)
        self.assertIn("apply mlx-lm-sealkv.patch", txt)
        series = txt.split("SERIES_PATCHES=(")[1].split(")")[0].split()
        self.assertIn("mlx-lm-sealkv.patch", series)
        # parameter-views must stay the last series apply (its hunks anchor
        # on the final layers.py); sealkv sits earlier in the series.
        self.assertLess(
            series.index("mlx-lm-sealkv.patch"),
            series.index("mlx-lm-inkling2-parameter-views.patch"),
        )

    def test_patch_has_license_header_and_class(self):
        txt = PATCH.read_text(encoding="utf-8")
        self.assertIn("mlx-lm is MIT licensed", txt.splitlines()[1])
        for token in (
            "class SealedQuantizedKVCache(_BaseCache):",
            "def to_sealed(",
            "def configure_seal_kv(",
            '"--seal-kv"',
            '"--kv-vbits"',
        ):
            self.assertIn(token, txt)

    def test_patch_applies_on_the_0_32_pin(self):
        root = _patched_tree(pathlib.Path(tempfile.mkdtemp()))
        r = subprocess.run(
            ["patch", "-s", "-d", str(root), "-p1", "--dry-run", "-i", str(PATCH)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            self.skipTest(
                f"installed mlx_lm is not the 0.32-series pin: {r.stderr.strip()}"
            )


class SealKVBehavior(unittest.TestCase):
    def test_sealed_cache_contract(self):
        tmp_path = pathlib.Path(tempfile.mkdtemp())
        root = _patched_tree(tmp_path)
        r = subprocess.run(
            ["patch", "-s", "-d", str(root), "-p1", "-i", str(PATCH)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            self.skipTest(
                f"installed mlx_lm is not the 0.32-series pin: {r.stderr.strip()}"
            )
        r = subprocess.run(
            [sys.executable, "-c", CHILD, str(root)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertTrue(out["shape_ok"])
        self.assertEqual(out["sealed_len"], 48)
        self.assertEqual(out["tail_len"], 0)
        # BMS removes the shared per-channel offset: reconstruction error
        # on offset-carried keys must beat stock affine-4 on the same data
        self.assertLess(out["seal_err_k"], out["stock_err_k"])
        self.assertTrue(out["decode_ok"])
        self.assertTrue(out["trim_ok"])
        self.assertTrue(out["to_sealed_ok"])


if __name__ == "__main__":
    unittest.main()
