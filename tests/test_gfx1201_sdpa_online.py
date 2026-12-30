# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""RADV GFX1201 (AMD Radeon RX 9070) SdpaDecodeOnline selector tests.

The GFX1201 entry in sdpa_online_max_keys is the measured window from
receipts/2026-12-20-rx9070-sdpa-online: kernel-level ABBA wins through
ctx 8192 (+10.8% min-delta), first crossover at ctx 16384, so the
HD=128 cap sits at 8448 (8K context + 256-token generation headroom).
HD=256: the outgate online kernel wins at every
depth measured on real RADV (receipt
2026-12-21-rx9070-sdpa-online-hd256, corrected table), so the cap
sits at the last measured-positive boundary 8328 keys.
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


class TestGfx1201SdpaOnlineDefaults(unittest.TestCase):
    def test_online_max_keys_gfx1201_caps(self):
        body = _fn_body("sdpa_online_max_keys")
        m = re.search(r'find\("GFX1201"\).*?\{(.*?)\}', body, re.S)
        self.assertIsNotNone(
            m, "GFX1201 branch missing from sdpa_online_max_keys")
        gfx = m.group(1)
        self.assertIn("head_dim == 128) return 8448u", gfx)
        # HD=256 admits the measured-positive window (receipt
        # 2026-12-21-rx9070-sdpa-online-hd256, RADV re-measurement).
        self.assertIn("head_dim == 256) return 8328u", gfx)
        self.assertIn("return 0u", gfx)


if __name__ == "__main__":
    unittest.main()
