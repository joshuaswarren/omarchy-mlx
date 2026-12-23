# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""RTX 5060 Ti QKV multi-weight R2S16 is width-scoped (receipts/2026-12-18-rtx5060ti-multi-r2s16-k-gate).

The pure gate is covered by the capability-simulation test case and by the standalone driver in the receipt. These checks
pin the two things a C++ test cannot see from inside the gate: that the production dispatch actually passes the reduction
width to it, and that the overload scopes exactly the measured widths to exactly this part.
"""

import pathlib
import re
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
OMARCHY = REPO / "overlay" / "mlx" / "backend" / "omarchy"
DEVICE_H = (OMARCHY / "device.h").read_text(encoding="utf-8")
PRIMITIVES = (OMARCHY / "primitives.cpp").read_text(encoding="utf-8")
CAPSIM = (REPO / "overlay" / "tests" / "omarchy" / "test_capability_simulation.cpp").read_text(encoding="utf-8")

GATE = "qmm_g14c_multi_r2s16_default_part"


def _overload_body() -> str:
    m = re.search(
        r"inline bool " + GATE + r"\(const std::string& device_name, uint32_t k\) \{(.*?)\n\}",
        DEVICE_H,
        re.DOTALL,
    )
    assert m, "width-aware overload not found in device.h"
    return m.group(1)


class Rtx5060TiMultiR2s16WidthGate(unittest.TestCase):
    def test_dispatch_passes_the_reduction_width(self):
        calls = re.findall(r"omarchy::" + GATE + r"\(([^;{]*?)\)\) \{", PRIMITIVES, re.DOTALL)
        self.assertEqual(len(calls), 1, "expected exactly one production call site")
        args = re.sub(r"\s+", " ", calls[0]).strip()
        self.assertEqual(args, "qmm_dev_name, static_cast<uint32_t>(k)")

    def test_no_one_argument_call_remains_in_production(self):
        self.assertNotRegex(PRIMITIVES, GATE + r"\(\s*qmm_dev_name\s*\)")

    def test_overload_scopes_exactly_the_measured_widths_to_this_part(self):
        body = _overload_body()
        self.assertIn('"RTX 5060 Ti"', body)
        self.assertEqual(set(re.findall(r"k == (\d+)u", body)), {"2048", "2560"})
        self.assertEqual(len(re.findall(r"k == \d+u", body)), 2)

    def test_env_override_is_consulted_before_the_width_rule(self):
        body = _overload_body()
        env = body.index("MLX_OMARCHY_MULTI_R2S16")
        width = body.index("k == 2048u")
        self.assertLess(env, width)

    def test_capsim_case_is_registered(self):
        self.assertIn('TEST_CASE("capsim rtx 5060 ti multi r2s16 width gate")', CAPSIM)


if __name__ == "__main__":
    unittest.main()
