# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""RTX 5060 Ti (NVIDIA, proprietary driver) SdpaDecodeOnline selector tests."""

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


class TestRtx5060TiSdpaOnlineDefaults(unittest.TestCase):
    def test_online_max_keys_rtx_hd128_only(self):
        body = _fn_body("sdpa_online_max_keys")
        m = re.search(r'find\("RTX 5060 Ti"\).*?\{(.*?)\}', body, re.S)
        self.assertIsNotNone(
            m, "RTX 5060 Ti branch missing from sdpa_online_max_keys")
        rtx = m.group(1)
        self.assertIn("head_dim == 128 ? 17408u : 0u", rtx)
        # HD=256 is unmeasured on this part; only the HD=128 ternary
        # may appear inside the RTX branch.
        self.assertNotIn("head_dim == 256", rtx)


if __name__ == "__main__":
    unittest.main()
