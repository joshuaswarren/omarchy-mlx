# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""G13C/G13D (Apple M1 Max / M1 Ultra) HD=256 SdpaDecodeOnlineRope selector tests.

The HD=256 fused online-rope + outgate route is admitted through k_len 6144
on G13C/G13D (was 4096): the 4-arm ABBA on Qwen3.8-9B-mlx-4Bit (jw16,
receipts/2026-12-21-g13c-sdpa-hd256-online-rope) never measured it behind
Split-K through k_len ~6184.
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


def _g13c_block(body: str) -> str:
    m = re.search(
        r'find\("G13C"\) != std::string::npos \|\| '
        r'device_name\.find\("G13D"\) != std::string::npos\)\) \{(.*?)\n  \}',
        body,
        re.S,
    )
    assert m, "G13C/G13D branch missing"
    return m.group(1)


class TestG13cSdpaOnlineRopeHd256(unittest.TestCase):
    def test_hd256_outgate_cap_is_measured_boundary(self):
        g13c = _g13c_block(_fn_body("sdpa_online_rope_max_keys"))
        m = re.search(
            r"head_dim == 256 && has_outgate\)\s*return\s*(\d+)u;", g13c
        )
        self.assertIsNotNone(m, "G13C HD=256 outgate row missing")
        self.assertEqual(int(m.group(1)), 6144)

    def test_hd256_requires_outgate(self):
        g13c = _g13c_block(_fn_body("sdpa_online_rope_max_keys"))
        # The row is gated on has_outgate; the fallthrough returns 0.
        self.assertIn("head_dim == 256 && has_outgate", g13c)
        self.assertRegex(g13c, r"return 0u;")

    def test_hd128_cap_unchanged(self):
        g13c = _g13c_block(_fn_body("sdpa_online_rope_max_keys"))
        m = re.search(r"head_dim == 128\)\s*return\s*(\d+)u;", g13c)
        self.assertIsNotNone(m)
        self.assertEqual(int(m.group(1)), 2304)

    def test_split_wide_min_keys_g13c_documented(self):
        # G13C HD=256 split threshold stays 320: the online-rope fold claims
        # k_len <= 6144 at plan time, so the split route only sees deeper
        # caches on this part; the placeholder value is moot in production.
        body = _fn_body("sdpa_split_wide_min_keys")
        m = re.search(r'find\("G13C"\).*?return\s+(\d+);', body)
        self.assertIsNotNone(m, "G13C branch missing from sdpa_split_wide_min_keys")
        self.assertEqual(int(m.group(1)), 320)


if __name__ == "__main__":
    unittest.main()
