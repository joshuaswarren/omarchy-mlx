# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""G16S (Apple M4 Pro) short-context SdpaDecodeOnline / OnlineRope selector tests."""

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


class TestG16sSdpaOnlineDefaults(unittest.TestCase):
    def test_online_max_keys_g16s_below_split_thresholds(self):
        split_128 = int(
            re.search(
                r'find\("G16S"\).*?return\s+(\d+);',
                _fn_body("sdpa_split_min_keys"),
            ).group(1)
        )
        split_256 = int(
            re.search(
                r'find\("G16S"\).*?return\s+(\d+);',
                _fn_body("sdpa_split_wide_min_keys"),
            ).group(1)
        )
        body = _fn_body("sdpa_online_max_keys")
        m = re.search(
            r'find\("G16S"\).*?\{(.*?)\}', body, re.S
        )
        self.assertIsNotNone(m, "G16S branch missing from sdpa_online_max_keys")
        g16s = m.group(1)
        m128 = re.search(r"head_dim == 128\)\s*return\s*(\d+)u;", g16s)
        m256 = re.search(r"head_dim == 256\)\s*return\s*(\d+)u;", g16s)
        self.assertIsNotNone(m128)
        self.assertIsNotNone(m256)
        cap_128 = int(m128.group(1))
        cap_256 = int(m256.group(1))
        self.assertEqual(cap_128, split_128 - 1)
        self.assertEqual(cap_256, split_256 - 1)

    def test_online_rope_max_keys_g16s_hd256_only(self):
        body = _fn_body("sdpa_online_rope_max_keys")
        m = re.search(r'find\("G16S"\).*?\{(.*?)\}', body, re.S)
        self.assertIsNotNone(m, "G16S branch missing from sdpa_online_rope_max_keys")
        g16s = m.group(1)
        self.assertIn("head_dim == 256", g16s)
        self.assertIn("has_outgate ? 768u : 767u", g16s)
        self.assertNotIn("head_dim == 128", g16s)


if __name__ == "__main__":
    unittest.main()
