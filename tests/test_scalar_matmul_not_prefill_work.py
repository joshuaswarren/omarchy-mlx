# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""The un-tiled Matmul fallbacks are not prefill work (receipts/2026-12-18-scalar-matmul-not-prefill-work).

is_prefill_work_kernel_name decides which batch work budget a submission takes on a board whose prefill budget differs from its
dense one. MLA attention (DeepSeek-V2) dispatches the un-tiled MatmulF16 54 times per decode token, so counting every Matmul*
as prefill work put each decode submission under the prefill budget. The three un-tiled fallbacks are the small-shape path
and run in 1-token decode; tiled, direct and Coopmat Matmul kernels stay prefill work. The rule is scheduling only.
"""

import pathlib
import re
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
ENCODER_H = (REPO / "overlay" / "mlx" / "backend" / "omarchy" / "encoder.h").read_text(encoding="utf-8")
RUNTIME = (REPO / "overlay" / "tests" / "omarchy" / "test_runtime.cpp").read_text(encoding="utf-8")


def _classifier_body() -> str:
    i = ENCODER_H.index("inline constexpr bool is_prefill_work_kernel_name(")
    return ENCODER_H[i : ENCODER_H.index("\n}\n", i)]


class ScalarMatmulIsNotPrefillWork(unittest.TestCase):
    def test_fallback_names_are_listed_once(self):
        m = re.search(r"is_scalar_matmul_fallback_kernel_name\(\s*std::string_view name\)\s*\{\s*return([^;]*);", ENCODER_H)
        assert m, "the scalar fallback helper must exist"
        self.assertEqual(sorted(re.findall(r'"(\w+)"', m.group(1))), ["MatmulBF16", "MatmulF16", "MatmulF32"])

    def test_classifier_uses_the_helper_for_matmul(self):
        self.assertRegex(
            _classifier_body(),
            r'name\.starts_with\("Matmul"\)\s*&&\s*!name\.starts_with\("MatmulVec"\)\s*&&\s*!is_scalar_matmul_fallback_kernel_name\(name\)',
        )

    def test_prefill_families_are_still_listed(self):
        body = _classifier_body()
        for prefix in ("QmmPrefill", "GatherQmmTile", "SdpaCausalFlash", "GatedDeltaPrefill"):
            self.assertIn(f'name.starts_with("{prefix}")', body)
        for name in ("QmmF32", "QmmF16", "QmmBF16"):
            self.assertIn(f'name == "{name}"', body)

    def test_runtime_pins_both_sides(self):
        for name in ("MatmulF32", "MatmulF16", "MatmulBF16"):
            self.assertIn(f'CHECK_FALSE(omarchy::is_prefill_work_kernel_name("{name}"));', RUNTIME)
        self.assertIn('CHECK(omarchy::is_prefill_work_kernel_name("MatmulBF16CoopmatXe16T256"));', RUNTIME)
        self.assertIn('CHECK(omarchy::is_prefill_work_kernel_name("MatmulF16Coopmat16Nax"));', RUNTIME)

    def test_receipt_directory_exists(self):
        self.assertTrue((REPO / "receipts" / "2026-12-18-scalar-matmul-not-prefill-work").is_dir())


if __name__ == "__main__":
    unittest.main()
