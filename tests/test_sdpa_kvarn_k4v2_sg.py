# SPDX-License-Identifier: MIT
"""Static contract tests for the fused KVarN SDPA workgroup variants.

The kernel ships three SUBGROUPS builds of the same shader
(sdpa_decode_kvarn_k4v2.comp): Sg8 (256 lanes), Sg16 (512 lanes) and
Sg32 (1024 lanes). `kvarn_sdpa_sg` in primitives.cpp picks the first
variant that fits the device, defaulting to Sg8. Two regressions this
suite pins:

- Each variant must land in the kernel_subgroup32_workgroup block that
  returns its real lane count. Sg16 at 1024 lanes fails pipeline
  creation (workgroup size exceeds the shader's declared local_size).
- On a device whose native subgroup size is not 32 (RADV wave64, ANV
  wave16), the pin path is only admitted up to
  subgroup_size_32_admitted_max_wg; a variant above that bound must not
  be picked or create_pipeline throws instead of falling back.
"""

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SHADER_DIR = REPO / "overlay" / "mlx" / "backend" / "omarchy" / "shaders"
CMAKE = REPO / "overlay" / "mlx" / "backend" / "omarchy" / "CMakeLists.txt"
COMPUTE_H = REPO / "overlay" / "mlx" / "backend" / "omarchy" / "compute.h"
DEVICE_H = REPO / "overlay" / "mlx" / "backend" / "omarchy" / "device.h"
COMPUTE_CPP = REPO / "overlay" / "mlx" / "backend" / "omarchy" / "compute.cpp"
PRIMITIVES_CPP = REPO / "overlay" / "mlx" / "backend" / "omarchy" / "primitives.cpp"
PATCH = REPO / "patches" / "mlx-lm-0.32" / "mlx-lm-kvarn-kv.patch"

VARIANTS = {
    "SdpaDecodeKvarnK4V2Sg8BF16Hd128": ("sdpa_decode_kvarn_k4v2_sg8_bf16_hd128", 8, 256),
    "SdpaDecodeKvarnK4V2Sg16BF16Hd128": ("sdpa_decode_kvarn_k4v2_sg16_bf16_hd128", 16, 512),
    "SdpaDecodeKvarnK4V2Sg32BF16Hd128": ("sdpa_decode_kvarn_k4v2_sg32_bf16_hd128", 32, 1024),
}


def _workgroup_map(cpp):
    """Map each ComputeKernel case label to the lane count its
    fallthrough group returns in kernel_subgroup32_workgroup."""
    m = re.search(
        r"uint32_t kernel_subgroup32_workgroup\(ComputeKernel kernel\) \{"
        r"(.*?)\n  \}\n\}",
        cpp,
        re.S,
    )
    if m is None:
        return {}
    body = m.group(1)
    out = {}
    labels = []
    for tok in re.finditer(
        r"case ComputeKernel::(\w+):|return (\d+)u;|break;", body
    ):
        if tok.group(1):
            labels.append(tok.group(1))
        elif tok.group(2):
            for label in labels:
                out[label] = int(tok.group(2))
            labels = []
        else:
            labels = []
    return out


def _fn_body(src, sig):
    i = src.find(sig)
    if i < 0:
        return ""
    depth, j = 0, src.find("{", i)
    for k in range(j, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[j : k + 1]
    return ""


class KvarnSdpaSgWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cmake = CMAKE.read_text()
        cls.ch = COMPUTE_H.read_text()
        cls.cc = COMPUTE_CPP.read_text()
        cls.pc = PRIMITIVES_CPP.read_text()
        cls.dh = DEVICE_H.read_text()
        cls.patch = PATCH.read_text()

    def test_variants_wired(self):
        shader = SHADER_DIR / "sdpa_decode_kvarn_k4v2.comp"
        self.assertTrue(shader.is_file())
        for enum, (sym, sg, _lanes) in VARIANTS.items():
            self.assertIn(
                f"omarchy_shader({sym} shaders/sdpa_decode_kvarn_k4v2.comp"
                f" -DSUBGROUPS={sg})",
                self.cmake,
            )
            self.assertIn(f"{enum},", self.ch)
            self.assertIn(f'#include "{sym}.h"', self.cc)
            self.assertIn(f"ComputeKernel::{enum}", self.pc)

    def test_shader_bytes_cases(self):
        for enum, (sym, _sg, _lanes) in VARIANTS.items():
            self.assertIn(
                f"case ComputeKernel::{enum}:\n"
                f"      return {{{sym},\n"
                f"              {sym}_size}};",
                self.cc,
            )

    def test_workgroup_table_matches_variant_lanes(self):
        wg = _workgroup_map(self.cc)
        for enum, (_sym, _sg, lanes) in VARIANTS.items():
            self.assertEqual(
                wg.get(enum),
                lanes,
                f"{enum} must return {lanes}u in kernel_subgroup32_workgroup",
            )

    def test_picker_admits_native32_bound_per_variant(self):
        # The admission predicate lives in device.h as a pure *_part
        # function so capability simulation can call it; it must consult
        # the driver's admitted bound whenever the native subgroup size
        # is not 32, so an unadmitted variant is never picked (it would
        # throw inside create_pipeline).
        fit = _fn_body(
            self.dh,
            "inline uint32_t kvarn_sdpa_sg_fit_part(\n"
            "    const CapabilityReport& caps,\n"
            "    uint32_t sg)",
        )
        self.assertTrue(fit, "kvarn_sdpa_sg_fit_part not found in device.h")
        self.assertIn("caps.subgroup_size == 32u", fit)
        self.assertIn("caps.subgroup_size_32_admitted_max_wg >= threads", fit)
        self.assertIn("caps.max_compute_work_group_invocations >= threads", fit)
        self.assertIn("caps.max_compute_shared_memory_size >= sg * 131u * 4u", fit)
        # llvmpipe advertises subgroupSize 32 but reduces over the
        # aligned 16-lane half only, so the kernel is refused there.
        self.assertIn('caps.device_name.find("llvmpipe")', fit)
        # The picker delegates to the same predicate, so the env pick
        # and use_fallback can never disagree on admission.
        body = _fn_body(self.pc, "uint32_t kvarn_sdpa_sg(omarchy::Device& dev)")
        self.assertTrue(body, "kvarn_sdpa_sg not found")
        self.assertIn("omarchy::kvarn_sdpa_sg_fit_part(caps, sg)", body)
        # Order-stable env pick: explicit pin first, then 8, 16, 32.
        m = re.search(r"for \(uint32_t sg : \{([^}]+)\}\)", body)
        self.assertIsNotNone(m)
        order = [t.strip() for t in m.group(1).split(",")]
        self.assertEqual(order, ["want", "8u", "16u", "32u"])

    def test_admission_simulated_capability_shapes(self):
        # Python mirror of fits(): same constants, exercised across the
        # device shapes that distinguish the variants. Keep in step with
        # kvarn_sdpa_sg above; the static asserts pin the contract.
        def pick(caps, want=8):
            def fits(sg):
                threads = sg * 32
                shared = sg * 131 * 4
                admitted = (
                    (
                        caps.get("simulated", False)
                        or "llvmpipe" not in caps["device_name"]
                    )
                    and (
                        caps["subgroup_size"] == 32
                        or caps["subgroup_size_32_admitted_max_wg"] >= threads
                    )
                )
                return (
                    admitted
                    and caps["max_wg_inv"] >= threads
                    and caps["max_wg0"] >= threads
                    and caps["max_shared"] >= shared
                )

            for sg in (want, 8, 16, 32):
                if fits(sg):
                    return sg
            return 0

        apple = {
            "device_name": "Apple M4 Pro (G16S B0)",
            "subgroup_size": 32,
            "subgroup_size_32_admitted_max_wg": 0,
            "max_wg_inv": 1024,
            "max_wg0": 1024,
            "max_shared": 32768,
        }
        self.assertEqual(pick(apple), 8)
        # llvmpipe reports a 32-lane subgroup but reduces over 16-lane
        # halves; no variant is admitted there.
        lvp = dict(apple, device_name="llvmpipe (LLVM 15.0.6, 1024 bits)")
        self.assertEqual(pick(lvp), 0)
        # A simulated profile stands in for another device, so an
        # inherited llvmpipe name does not refuse under simulation.
        self.assertEqual(pick(dict(lvp, simulated=True)), 8)
        self.assertEqual(pick(apple, want=32), 32)
        # ANV wave16: no admitted 32 pin at all -> no variant -> fallback.
        anv = dict(apple, subgroup_size=16)
        self.assertEqual(pick(anv), 0)
        # RADV wave64 admitting the 32 pin only for small workgroups.
        radv = dict(apple, subgroup_size=64, subgroup_size_32_admitted_max_wg=256)
        self.assertEqual(pick(radv), 8)
        self.assertEqual(pick(radv, want=32), 8)
        radv512 = dict(radv, subgroup_size_32_admitted_max_wg=512)
        self.assertEqual(pick(radv512, want=32), 8)
        # Sg16 is tried before Sg8 only when pinned via env; a device
        # that fits Sg8 but not Sg16 falls through to Sg8.
        radv512_small = dict(radv512, max_wg_inv=256)
        self.assertEqual(pick(radv512_small, want=16), 8)
        tiny = dict(apple, max_wg_inv=128)
        self.assertEqual(pick(tiny), 0)
        # Shared-memory tight device: 16 KB fits Sg8+Sg16 but not Sg32;
        # with no pin the order lands on Sg8, with =16 on Sg16.
        tight = dict(apple, max_shared=16384)
        self.assertEqual(pick(tight, want=32), 8)
        self.assertEqual(pick(tight, want=16), 16)

    def test_dispatch_uses_picked_variant(self):
        m = re.search(
            r"const uint32_t sg = kvarn_sdpa_sg\(dev\);"
            r"(.{0,400}?dispatch_compute)",
            self.pc,
            re.S,
        )
        self.assertIsNotNone(m)
        for enum in VARIANTS:
            self.assertIn(f"ComputeKernel::{enum}", m.group(1))

    def test_patch_route_and_consumer_seams(self):
        # tile%2==0 is admitted by the constructor but _packed() needs
        # 8 nibbles per uint32 word; a non-8 tile must take the dense path.
        self.assertIn("and self.tile % 8 == 0", self.patch)
        # Every update_and_fetch consumer routes through the fused seam
        # so the residual-only return contract cannot leak to a direct
        # mx.fast.scaled_dot_product_attention call.
        self.assertIn("+++ b/mlx_lm/models/base.py", self.patch)
        self.assertIn("+++ b/mlx_lm/models/plamo2.py", self.patch)
        seams = re.findall(
            r'fused = getattr\(cache, "kvarn_fused_sdpa", None\)', self.patch
        )
        self.assertGreaterEqual(len(seams), 2)


if __name__ == "__main__":
    unittest.main()
