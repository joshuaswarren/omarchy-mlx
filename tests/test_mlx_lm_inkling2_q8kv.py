"""Static & patch-integrity checks for Inkling-2 end-to-end q8 KV support
(mlx-lm-inkling2-q8kv.patch + mx.fast.quantized_sdpa_decode)."""
from __future__ import annotations

import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class Inkling2Q8KvPatchTests(unittest.TestCase):
    def test_both_series_carry_identical_q8kv_patch(self):
        p31 = ROOT / "patches" / "mlx-lm-inkling2-q8kv.patch"
        p32 = ROOT / "patches" / "mlx-lm-0.32" / "mlx-lm-inkling2-q8kv.patch"
        self.assertTrue(p31.is_file(), "missing 0.31 q8kv patch")
        self.assertTrue(p32.is_file(), "missing 0.32 q8kv patch")
        txt31 = p31.read_text(encoding="utf-8")
        txt32 = p32.read_text(encoding="utf-8")
        self.assertEqual(txt31, txt32)
        for token in (
            "class RotatingQuantizedKVCache(RotatingKVCache):",
            "def to_quantized(self, group_size: int = 64, bits: int = 4) -> \"CacheList\":",
            "mx.fast.quantized_sdpa_decode(",
        ):
            self.assertIn(token, txt31)

    def test_apply_script_registers_q8kv_patch(self):
        script = (ROOT / "scripts" / "apply-mlx-lm-patches.sh").read_text(encoding="utf-8")
        self.assertIn("mlx-lm-inkling2-q8kv.patch", script)
        self.assertIn("apply mlx-lm-inkling2-q8kv.patch", script)

    def test_mlx_fast_patch_registered_in_prepare_mlx(self):
        p = ROOT / "patches" / "mlx-fast-quantized-sdpa-decode.patch"
        self.assertTrue(p.is_file())
        txt = p.read_text(encoding="utf-8")
        for token in (
            "quantized_sdpa_decode",
            "class QuantizedSdpaDecode",
            "NO_GPU_MULTI(QuantizedSdpaDecode)",
        ):
            self.assertIn(token, txt)
        prep = (ROOT / "scripts" / "prepare-mlx.sh").read_text(encoding="utf-8")
        self.assertIn("mlx-fast-quantized-sdpa-decode.patch", prep)


if __name__ == "__main__":
    unittest.main()
