# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Tests for the Vulkan shaderstats parser and Qwen4/Llama parity gate anchors.

Stdlib unittest only; no GPU, no build.

The fixture samples are real capture shapes from the receipts:
- AGX/Honeykrisp ``shaderdb.log``
- RADV ``RADV_DEBUG=shaderstats`` block
- Intel ``INTEL_DEBUG=cs`` one-line dump
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import shaderstats

TABLE = ROOT / "overlay/tests/omarchy/fused_parity.json"
FUSED_CASE = ROOT / "overlay/tests/omarchy/test_fused_chain.cpp"
FAST_CASE = ROOT / "overlay/tests/omarchy/test_fast_ops.cpp"

AGX_SAMPLE = (
    "Capture: qwen4_router\n"
    "CS shader: 415 instrs, 266 alu, 266 fscib, 144 ic, 3334 code size, "
    "95 gprs, 50 uniforms, 0 scratch, 1024 threads, 2 loops, 0:0 spills:fills, "
    "0 preamble inst, 445 native, 8 native ldimm, 1 carriers, 0 cf drains, "
    "0 loop cf drains, 0 staging copies, 0 loop immediates, "
    "0 loop uniform copies, 0 texture operations\n"
)

RADV_SAMPLE = """Compute Shader:
*** SHADER STATS ***
Driver pipeline hash: 13379241925758674632
SGPRs: 108
VGPRs: 72
Spilled SGPRs: 0
Spilled VGPRs: 0
Code size: 8252
LDS size: 4096
Scratch size: 0
Subgroups per SIMD: 20
Hash: 2451576630
Instructions: 1595
Copies: 33
Branches: 13
********************

"""

INTEL_SAMPLE = (
    "CS SIMD32 shader: 1015 instrs, 14960 code size, 16 sends, 3 loops, "
    "46497 cycles, 0:0 spills:fills, 0 scratch memory size, 128 grf registers, "
    "128 vrt size, 4294967295 vrt threads, 0 push constant ranges, "
    "0 push constant registers, 0 max dispatch width, 0 max live registers, "
    "0 workgroup memory size\n"
)


class ParserFormatTests(unittest.TestCase):
    def test_agx_required_fields_are_numeric(self):
        records = shaderstats.parse(AGX_SAMPLE)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["driver"], "agx")
        self.assertEqual(
            [records[0][key] for key in ("instrs", "alu", "code_size", "gprs",
                                         "uniforms", "scratch", "threads",
                                         "loops", "spills")],
            [415, 266, 3334, 95, 50, 0, 1024, 2, 0])
        self.assertEqual(shaderstats.summary(records)["records"], 1)

    def test_radv_required_fields_are_numeric(self):
        records = shaderstats.parse(RADV_SAMPLE)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["driver"], "radv")
        self.assertEqual(
            [records[0][key] for key in ("sgprs", "vgprs", "spilled_sgprs",
                                         "spilled_vgprs", "code_size",
                                         "lds_size", "scratch_size",
                                         "subgroups_per_simd")],
            [108, 72, 0, 0, 8252, 4096, 0, 20])
        self.assertEqual(shaderstats.summary(records)["records"], 1)

    def test_intel_required_fields_are_numeric(self):
        records = shaderstats.parse(INTEL_SAMPLE)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["driver"], "intel")
        self.assertEqual(records[0]["kind"], "CS SIMD32")
        self.assertEqual(
            [records[0][key] for key in ("instrs", "code_size", "sends",
                                         "loops", "cycles", "spills_fills",
                                         "scratch_memory_size",
                                         "grf_registers")],
            [1015, 14960, 16, 3, 46497, "0:0", 0, 128])
        self.assertEqual(shaderstats.summary(records)["records"], 1)

    def test_mixed_capture_keeps_all_formats(self):
        records = shaderstats.parse(AGX_SAMPLE + RADV_SAMPLE + INTEL_SAMPLE)
        self.assertEqual([r["driver"] for r in records],
                         ["agx", "radv", "intel"])
        self.assertEqual(shaderstats.summary(records)["records"], 3)

    def test_statsless_radv_block_does_not_hide_next_record(self):
        text = ("Compute Shader:\njunk\n***\n" + RADV_SAMPLE + INTEL_SAMPLE)
        records = shaderstats.parse(text)
        self.assertEqual([r["driver"] for r in records],
                         ["radv", "intel"])
        self.assertEqual(shaderstats.summary(records)["records"], 2)


class ParserNegativeTests(unittest.TestCase):
    def test_truncated_radv_block_preserves_the_next_shader(self):
        truncated = "Compute Shader:\n*** SHADER STATS ***\nSGPRs: 108\n"
        for driver, sample in (("radv", RADV_SAMPLE), ("agx", AGX_SAMPLE.splitlines()[1]),
                               ("intel", INTEL_SAMPLE)):
            with self.subTest(driver=driver):
                records = shaderstats.parse(truncated + sample)
                self.assertEqual([r["driver"] for r in records], ["radv", driver])
                self.assertNotIn("vgprs", records[0])
                self.assertEqual(shaderstats.summary(records[1:])["records"], 1)
                with self.assertRaises(ValueError):
                    shaderstats.summary(records)

    def test_agx_handles_a_scalar_or_unreadable_spill_count(self):
        valid = shaderstats.parse(AGX_SAMPLE.replace("0:0 spills:fills", "spills: 2"))
        self.assertEqual(shaderstats.summary(valid)["totals"]["spills"], 2)
        for field in ("spills:", "spills: offline", "spills: -1", "spills_fills: 2"):
            with self.subTest(field=field):
                records = shaderstats.parse(AGX_SAMPLE.replace("0:0 spills:fills", field))
                with self.assertRaises(ValueError):
                    shaderstats.summary(records)

    def test_nonfinite_stats_do_not_serialize_as_json_numbers(self):
        for value in ("inf", "nan", "1e9999"):
            with self.subTest(value=value):
                records = shaderstats.parse(RADV_SAMPLE.replace("SGPRs: 108", f"SGPRs: {value}"))
                self.assertIsNone(records[0]["sgprs"])
                with self.assertRaises(ValueError):
                    shaderstats.summary(records)

    def test_a_pair_is_not_a_scalar_stat_and_intel_needs_a_pair(self):
        (radv,) = shaderstats.parse(RADV_SAMPLE)
        (intel,) = shaderstats.parse(INTEL_SAMPLE)
        for record in (dict(radv, sgprs="1:2"), dict(radv, sgprs=float("inf")),
                       dict(radv, sgprs=-0.25), dict(radv, sgprs=True),
                       dict(intel, spills_fills=1)):
            with self.subTest(driver=record["driver"]), self.assertRaises(ValueError):
                shaderstats.summary([record])
        self.assertEqual(shaderstats.summary([dict(radv, sgprs=0.0)])["totals"]["sgprs"], 0)

    def test_truncated_radv_block_has_nulls_and_is_refused(self):
        records = shaderstats.parse(
            "Compute Shader:\n*** SHADER STATS ***\nSGPRs: 108")
        self.assertEqual(records[0]["driver"], "radv")
        self.assertNotIn("vgprs", records[0])
        with self.assertRaises(ValueError):
            shaderstats.summary(records)

    def test_non_numeric_agx_field_is_refused(self):
        broken = AGX_SAMPLE.replace("95 gprs", "not-a-number gprs")
        records = shaderstats.parse(broken)
        self.assertNotIn("gprs", records[0])
        with self.assertRaises(ValueError):
            shaderstats.summary(records)

    def test_implicit_zero_is_never_added_for_missing_field(self):
        records = shaderstats.parse(AGX_SAMPLE.replace("2 loops", ""))
        self.assertNotIn("loops", records[0])
        with self.assertRaises(ValueError):
            shaderstats.summary(records)

    def test_negative_value_is_refused(self):
        broken = RADV_SAMPLE.replace("Scratch size: 0", "Scratch size: -1")
        records = shaderstats.parse(broken)
        self.assertEqual(records[0]["scratch_size"], -1)
        with self.assertRaises(ValueError):
            shaderstats.summary(records)


class ParityGateAnchorTests(unittest.TestCase):
    """The two model paths this PR pins stay in the merged parity gate."""

    def setUp(self):
        self.table = json.loads(TABLE.read_text())
        self.gates = self.table["gates"]
        self.fused_source = FUSED_CASE.read_text()
        self.fast_source = FAST_CASE.read_text()

    def test_qwen4_fused_router_case_is_gated(self):
        gate = self.gates["qwen4-router-fused-topk"]
        self.assertEqual(gate["binary"], "omarchy_fused_chain_tests")
        self.assertEqual(
            gate["case"], "qwen4 fused bf16 router topk fold is bit-exact")
        self.assertIn(gate["case"], self.fused_source)
        self.assertIn("Qwen4RouterFusedTopkRenormBF16", gate["kernels"])

    def test_rope_rms_norm_case_is_gated(self):
        gate = self.gates["rope-norm-llama-projection"]
        self.assertEqual(gate["binary"], "omarchy_fast_ops_tests")
        self.assertEqual(
            gate["case"],
            "fused rope_rms_norm matches composed at the Llama projection shape")
        self.assertIn(gate["case"], self.fast_source)
        self.assertIn("FastRopeNormBF16W128", gate["kernels"])

    def test_real_tree_passes_both_parity_gates(self):
        import subprocess

        for script, name in (
            (ROOT / "scripts/ci/fused_parity_gate.py", "fused"),
            (ROOT / "scripts/ci/quant_dispatch_parity.py", "quant"),
        ):
            with self.subTest(name=name):
                # The static check runs in a subprocess so import side effects
                # cannot leak between gates.
                result = subprocess.run(
                    [sys.executable, str(script), "check"],
                    cwd=ROOT, capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 0,
                                 msg=result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
