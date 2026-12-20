# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Wave32 pin coverage for the 128-lane int8/f32 coopmat and add+layernorm
kernels (Workbook #202 audit).

fast_add_layer_norm_f32_sg.comp, int8_matmul_f32coop(.comp|_direct.comp),
int8_matmul_s8coop16.comp and the gather twins all hardcode a 32-lane
subgroup map (tid >> 5 / tid & 31 / lane + 32*k / four 32-lane
subgroups). On a native-64 driver (RADV GFX1201) they are only correct
when create_pipeline applies the requiredSubgroupSize = 32 pin from
kernel_subgroup32_workgroup, and only when the device legally admits a
32-pin for a 128-lane workgroup. These tests pin both halves: the table
entries and the dispatch-gate admission clauses that keep unadmitted
devices on the fallback routes instead of throwing (or worse, dispatching
unpinned) at pipeline creation.
"""

import pathlib
import re
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
COMPUTE_CPP = (
    REPO / "overlay" / "mlx" / "backend" / "omarchy" / "compute.cpp"
).read_text(encoding="utf-8")
PRIMITIVES = (
    REPO / "overlay" / "mlx" / "backend" / "omarchy" / "primitives.cpp"
).read_text(encoding="utf-8")


def _kernel_lanes() -> dict:
    """case-label -> lanes map from kernel_subgroup32_workgroup (DEC-45)."""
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


def _bool_gate(name: str) -> str:
    """Source text of a `const bool <name> = ...;` gate in primitives.cpp."""
    m = re.search(
        rf"const bool {name} = (.*?)(?=\n  \w)",
        PRIMITIVES,
        re.S,
    )
    assert m, f"{name} gate not found in primitives.cpp"
    return m.group(1)


class Subgroup32PinTable(unittest.TestCase):
    """Every 32-lane-assuming 128-thread kernel needs a DEC-45 entry."""

    lanes = {}

    @classmethod
    def setUpClass(cls):
        cls.lanes = _kernel_lanes()

    def test_128_lane_32_assuming_kernels_pinned(self):
        for name in (
            "FastAddLayerNormF32Sg",
            "Int8MatmulF32CoopOp",
            "Int8MatmulF32CoopDirectOp",
            "Int8MatmulS8Coop16Op",
            "GatherInt8MatmulF32CoopOp",
            "GatherInt8MatmulS8Coop16Op",
        ):
            self.assertEqual(
                self.lanes.get(name),
                128,
                f"{name} must pin requiredSubgroupSize=32 at 128 lanes",
            )


class CoopRouteSubgroupGates(unittest.TestCase):
    """Dispatch gates must refuse the route when the 32-pin is not
    admitted for the kernel's 128-lane workgroup, so pipeline creation
    never sees an illegal requiredSubgroupSize."""

    def _assert_admission_clause(self, name: str):
        body = re.sub(r"\s+", " ", _bool_gate(name))
        self.assertIn(
            "subgroup_size == 32u",
            body,
            f"{name} must admit native-32 devices",
        )
        self.assertIn(
            "subgroup_size_32_admitted_max_wg >= 128u",
            body,
            f"{name} must require the 32-pin admitted for 128 lanes",
        )

    def test_int8_f32coop_base(self):
        self._assert_admission_clause("coop_f32_base")

    def test_int8_f32coop_direct(self):
        self._assert_admission_clause("coop_f32_direct")

    def test_int8_s8coop16_base(self):
        self._assert_admission_clause("coop_s8_16_base")

    def test_gather_int8_use_nax_s8(self):
        self._assert_admission_clause("use_nax_s8")

    def test_gather_int8_use_coop(self):
        self._assert_admission_clause("use_coop")


if __name__ == "__main__":
    unittest.main()
