# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""RADV GFX1201 (AMD Radeon RX 9070) fast-tile gate membership test.

`qmm_g14c_fast_only_default_part` admits RADV GFX1201 per the matched
ABBA in receipts/2026-12-21-rx9070-g14c-fast-only (Qwen3.8-9B-4Bit
ctx=2048: 15.33 vs 16.85 ms/tok median, ~9% decode, greedy toksha
identical on all legs).
"""

import pathlib
import re
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
DEVICE_H = (
    REPO / "overlay" / "mlx" / "backend" / "omarchy" / "device.h"
).read_text(encoding="utf-8")


def _fn_body(name: str) -> str:
    m = re.search(rf"inline \w+ {name}\([^)]*\) \{{(.*?)\n\}}", DEVICE_H, re.S)
    assert m, f"{name} not found in device.h"
    return m.group(1)


class TestGfx1201FastOnlyDefault(unittest.TestCase):
    def test_g14c_fast_only_admits_radv_gfx1201(self):
        body = _fn_body("qmm_g14c_fast_only_default_part")
        self.assertIn(
            'find("RADV GFX1201")',
            body,
            "RADV GFX1201 missing from qmm_g14c_fast_only_default_part "
            "(receipt 2026-12-21-rx9070-g14c-fast-only)",
        )
        # The env override still takes precedence over device match:
        # the env branch must run before any device_name.find() check.
        env_at = body.find('env_str("MLX_OMARCHY_G14C_FAST_ONLY")')
        self.assertNotEqual(env_at, -1, "MLX_OMARCHY_G14C_FAST_ONLY env "
                            "branch missing from qmm_g14c_fast_only_default_part")
        first_match = body.find("device_name.find(")
        self.assertTrue(
            0 <= env_at < first_match,
            "env override must be evaluated before the device-name matches",
        )


if __name__ == "__main__":
    unittest.main()
