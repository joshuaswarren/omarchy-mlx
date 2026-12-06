# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""G18G (Apple M6) fast-decode gate coverage: the DEC-12 audit's per-flag map."""

import pathlib
import re
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
DEVICE_H = (REPO / "overlay" / "mlx" / "backend" / "omarchy" / "device.h").read_text(encoding="utf-8")
PRIMITIVES = (REPO / "overlay" / "mlx" / "backend" / "omarchy" / "primitives.cpp").read_text(encoding="utf-8")
COMPUTE_H = (REPO / "overlay" / "mlx" / "backend" / "omarchy" / "compute.h").read_text(encoding="utf-8")
COMPUTE_CPP = (REPO / "overlay" / "mlx" / "backend" / "omarchy" / "compute.cpp").read_text(encoding="utf-8")

G18G = "Apple M6 (G18G)"


def _kernel_lanes() -> dict:
    """case-label -> lanes map from kernel_subgroup32_workgroup (the DEC-45 table)."""
    m = re.search(
        r"kernel_subgroup32_workgroup\(ComputeKernel \w+\) \{(.*?)\n\}",
        COMPUTE_CPP,
        re.S,
    )
    assert m, "kernel_subgroup32_workgroup not found in compute.cpp"
    lanes = {}
    pending = []
    for line in m.group(1).splitlines():
        pending += re.findall(r"case ComputeKernel::(\w+):", line)
        r = re.search(r"return (\d+)u?;", line)
        if r:
            for name in pending:
                lanes[name] = int(r.group(1))
            pending = []
    return lanes


def _enum_names(prefix: str) -> list:
    """ComputeKernel enum entries starting with prefix (compute.h)."""
    m = re.search(r"enum class ComputeKernel : uint16_t \{(.*?)\n\};", COMPUTE_H, re.S)
    assert m, "ComputeKernel enum not found in compute.h"
    return [n for n in re.findall(r"\b([A-Z][A-Za-z0-9_]*),", m.group(1)) if n.startswith(prefix)]


def _gate_body(name: str) -> str:
    m = re.search(rf"inline \w+ {name}\([^)]*\) \{{(.*?)\n\}}", DEVICE_H, re.S)
    assert m, f"{name} not found in device.h"
    return m.group(1)


def _default_on(name: str, device: str) -> bool:
    """Eval a no-env part-list gate: true iff the device's family token appears in the return chain."""
    body = _gate_body(name)
    if "getenv" in body and "return true" in body.split("return")[-1]:
        return True  # no-gating default
    m = re.search(r"device_name\.find\(\"(G\w+)\"\)", body)
    families = set(re.findall(r'device_name\.find\("(\w+)"\)', body))
    return any(f in device for f in families) and not re.search(r"==\s*std::string::npos;\s*$", body.strip())


class CorrectnessExclusionsHold(unittest.TestCase):
    """mesa#737 miscompute family stays off on G18G, except the
    gather_qmm affine/q3 route which is driver-sha gated."""

    def test_gather_qmm_sub_g18g_sha_gated(self):
        body = _gate_body("gather_qmm_sub_default_part")
        # Non-G18G devices still default on.
        self.assertIn('find("G18G") == std::string::npos', body)
        self.assertIn("return true", body.split('find("G18G") == std::string::npos')[1])
        # G18G defaults on only for a verified-fixed driver sha (mesa#737).
        self.assertIn("gather_qmm_sub_driver_fixed", body)
        fixed = _gate_body("gather_qmm_sub_driver_fixed")
        self.assertIn('"6f9c4c547a8"', fixed)

    def test_gdn_conv_delta_norm_still_off(self):
        body = _gate_body("gdn_conv_delta_norm_default_part")
        self.assertIn('find("G18G") != std::string::npos', body)
        self.assertIn("return false", body)

    def test_gdn_composed_still_forced(self):
        body = _gate_body("gdn_g18g_composed_default")
        self.assertIn('find("G18G") == std::string::npos', body)

    def test_forward_and_vjp_compose_on_g18g(self):
        self.assertGreaterEqual(PRIMITIVES.count("gdn_g18g_composed_default"), 2)


class EnabledGates(unittest.TestCase):
    def test_norm_apple_128_lists_g18g(self):
        self.assertIn('find("G18G")', _gate_body("norm_apple_128_default_part"))

    def test_wave_sched_default_on(self):
        body = _gate_body("wave_sched_default_part")
        self.assertTrue(body.rstrip().endswith("return true;"))  # no-gating default covers G18G

    def test_sdpa_split_threshold_default_on(self):
        body = _gate_body("sdpa_split_min_keys")
        self.assertIn("return 320", body)  # no-gating default covers unlisted G18G


class SuspectsStayOff(unittest.TestCase):
    """512/1024-lane workgroups span the mesa#737 lanes-128-255 window."""

    def test_resnorm_vec4_not_listed(self):
        self.assertNotIn("G18G", _gate_body("qmm_resnorm_vec4_default"))

    def test_multi_r2s16_not_listed(self):
        self.assertNotIn("G18G", _gate_body("qmm_g14c_multi_r2s16_default_part"))


class EnabledRoutesStayBelow128(unittest.TestCase):
    """The kernel->lane-width pin behind the gate->family map: every kernel a
    G18G-enabled gate can route must hold a DEC-45 table entry at <=128 lanes,
    below the mesa#737 lanes-128-255 uniform-load window. A wider variant
    added to either family fails here instead of inheriting the window
    silently; a variant missing from the table dispatches without the
    requiredSubgroupSize=32 pin and fails here too."""

    lanes = {}

    @classmethod
    def setUpClass(cls):
        cls.lanes = _kernel_lanes()

    def _route_family(self, prefix: str):
        names = _enum_names(prefix)
        self.assertTrue(names, f"no ComputeKernel enum entry matches {prefix}*")
        for name in names:
            self.assertIn(
                name,
                self.lanes,
                f"{name} missing from kernel_subgroup32_workgroup",
            )
            self.assertLessEqual(
                self.lanes[name],
                128,
                f"{name} is {self.lanes[name]} lanes, inside the defect window",
            )

    def test_word_r2s4_family(self):
        # qmm_word_r2s4_default routes the R2S4W2 vec builds.
        self._route_family("QmmVecQ4WordSubgroupBF16R2S4")

    def test_norm_apple_128_build(self):
        # norm_apple_128_default_part admits only the W-suffix 128-thread
        # builds; the base FastRopeNormAppleBF16 tree is a legit 256 lanes
        # and stays out of this pin.
        self._route_family("FastRopeNormAppleBF16W")


class HeaderTextSane(unittest.TestCase):
    """A pasted `(text` after a statement `;` broke the build once; regex gates do not see it."""

    def test_no_paren_text_trails_semicolons(self):
        self.assertEqual(re.findall(r";\s*\(", DEVICE_H), [])


if __name__ == "__main__":
    unittest.main()
