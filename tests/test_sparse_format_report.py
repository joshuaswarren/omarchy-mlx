# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""The sparse-format residency report gate rules (#2763).

Every rule in scripts/ci/sparse_format_report.py is exercised here against
synthetic reports and a synthetic header table, including the row
mutations the CI negative-control step plants: a report the gate must
accept passes, and every corruption is refused.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import sparse_format_report as gate

TABLE_TEXT = """
inline constexpr SparseFormatRow sparse_enabled_formats[] = {
    {"r8_uint", "VK_FORMAT_R8_UINT", VK_FORMAT_R8_UINT,
     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT},
};
"""


def table_row(name="r8_uint", symbol="VK_FORMAT_R8_UINT"):
    return {
        "name": name,
        "format": symbol,
        "format_value": 13,
        "usage": 6,
        "binding": 0,
        "residency": 0,
        "aliased": 0,
        "sparse_property_count": 0,
        "granularity": [0, 0, 0],
    }


def ok_report():
    return {
        "tool": "mlx-omarchy-info",
        "sparse_binding": 0,
        "sparse_binding_feature": 0,
        "sparse_formats": [table_row()],
    }


class SparseFormatReportTests(unittest.TestCase):
    def setUp(self):
        self.table = gate.parse_table_text(TABLE_TEXT)

    def report(self, **overrides):
        report = ok_report()
        report["sparse_formats"][0].update(overrides)
        return report

    def test_table_parser_reads_the_header_rows(self):
        self.assertEqual([row["name"] for row in self.table], ["r8_uint"])
        self.assertEqual(self.table[0]["symbol"], "VK_FORMAT_R8_UINT")
        self.assertIn("VK_IMAGE_USAGE_SAMPLED_BIT", self.table[0]["usage"])

    def test_a_conforming_report_passes(self):
        self.assertEqual(gate.check_report(ok_report(), self.table), [])
        self.assertEqual(
            gate.check_report(
                self.report(
                    binding=1,
                    residency=1,
                    sparse_property_count=2,
                    granularity=[64, 64, 1],
                ),
                self.table,
            ),
            [],
        )

    def test_every_named_rule_refuses_its_corruption(self):
        cases = {
            "report-contract": {"tool": "not-the-info-tool"},
            "row-coverage-rename": {"name": "drifted"},
            "row-coverage-symbol": {"format": "VK_FORMAT_R8G8B8A8_UINT"},
        }
        for label, overrides in cases.items():
            report = ok_report()
            if "tool" in overrides:
                report.update(overrides)
            else:
                report["sparse_formats"][0].update(overrides)
            errs = gate.check_report(report, self.table)
            self.assertTrue(errs, f"{label} was accepted")
            self.assertTrue(
                any(err.startswith(label.split("-")[0]) for err in errs),
                f"{label}: {errs}",
            )

        dropped = ok_report()
        dropped["sparse_formats"] = []
        errs = gate.check_report(dropped, self.table)
        self.assertTrue(errs, "an empty report was accepted")

        # Aliased without residency is a legal row (aliasing is probed on
        # its own flag set), so it belongs to the conforming cases above.
        for overrides in (
            {"binding": 0, "residency": 1, "sparse_property_count": 1,
             "granularity": [64, 64, 1]},
            {"binding": 1, "residency": 1, "sparse_property_count": 0,
             "granularity": [64, 64, 1]},
            {"binding": 1, "residency": 0, "sparse_property_count": 2,
             "granularity": [64, 64, 1]},
            {"binding": 1, "residency": 1, "sparse_property_count": 1,
             "granularity": [0, 0, 0]},
            {"binding": 1, "residency": 0, "sparse_property_count": 0,
             "granularity": [64, 64, 1]},
            {"binding": 1, "residency": 2},
        ):
            errs = gate.check_report(self.report(**overrides), self.table)
            self.assertTrue(errs, f"corruption {overrides} was accepted")

    def test_enable_pair_requires_the_feature_but_rows_do_not(self):
        # Row bits may stand while the raw feature bit is off (measured on
        # Mesa 22.3.6 lavapipe); only the enable pair implies the feature.
        report = ok_report()
        report["sparse_binding_feature"] = 0
        report["sparse_formats"][0]["binding"] = 1
        self.assertEqual(gate.check_report(report, self.table), [])

        report["sparse_binding"] = 1
        errs = gate.check_report(report, self.table)
        self.assertTrue(
            any(err.startswith("feature-implies") for err in errs), errs
        )

    def test_negative_control_refuses_every_planted_mutation(self):
        mutations = gate.mutated_reports(ok_report())
        self.assertTrue(mutations)
        for label, mutated in mutations:
            self.assertTrue(
                gate.check_report(mutated, self.table),
                f"mutation passed: {label}",
            )


if __name__ == "__main__":
    unittest.main()
