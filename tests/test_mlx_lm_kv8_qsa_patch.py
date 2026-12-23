# SPDX-License-Identifier: MIT
"""Contract: mlx-lm-kv8-qsa.patch binds S before the route guard (wB2 #2643)."""

from __future__ import annotations

import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
PATCHES = (
    ROOT / "patches" / "mlx-lm-kv8-qsa.patch",
    ROOT / "patches" / "mlx-lm-0.32" / "mlx-lm-kv8-qsa.patch",
)


class Kv8QsaPatchContractTests(unittest.TestCase):
    def test_both_series_identical_and_bind_s_before_use(self):
        texts = [p.read_text(encoding="utf-8") for p in PATCHES]
        self.assertEqual(texts[0], texts[1])
        text = texts[0]
        bind = text.index("S = keys[0].shape[2]")
        use = text.index("0 < S <=")
        self.assertLess(bind, use, "S must be bound before the KV8 guard reads it")
        self.assertNotIn("S = kq.shape[2]", text)
