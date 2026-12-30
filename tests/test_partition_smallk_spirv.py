"""Compile-and-validate test for all 10 partition_smallk Vulkan shader variants."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHADERS_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "shaders"

VARIANTS = [
    ("partition_smallk.comp", "f32", []),
    ("partition_smallk.comp", "f16", ["-DF16_IO=1"]),
    ("partition_smallk.comp", "bf16", ["-DBF16_IO=1"]),
    ("partition_smallk.comp", "i32", ["-DI32_IO=1"]),
    ("partition_smallk.comp", "u32", ["-DU32_IO=1"]),
    ("partition_smallk_arg.comp", "f32", []),
    ("partition_smallk_arg.comp", "f16", ["-DF16_IO=1"]),
    ("partition_smallk_arg.comp", "bf16", ["-DBF16_IO=1"]),
    ("partition_smallk_arg.comp", "i32", ["-DI32_IO=1"]),
    ("partition_smallk_arg.comp", "u32", ["-DU32_IO=1"]),
]


class PartitionSmallKSpirvTests(unittest.TestCase):
    def test_all_variants_compile_and_validate(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("no glslc or glslangValidator on PATH")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for fname, dtype, defs in VARIANTS:
                src = SHADERS_DIR / fname
                self.assertTrue(src.is_file(), f"missing shader {src}")
                if glslc:
                    spv = tmp_path / f"{src.stem}_{dtype}_glslc.spv"
                    subprocess.run(
                        [glslc, "-O", "--target-env=vulkan1.3", *defs, str(src), "-o", str(spv)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    if spirv_val:
                        subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            check=True,
                            capture_output=True,
                            text=True,
                        )
                if glslang:
                    spv = tmp_path / f"{src.stem}_{dtype}_glslang.spv"
                    subprocess.run(
                        [glslang, "-V", "--target-env", "vulkan1.3", *defs, str(src), "-o", str(spv)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    if spirv_val:
                        subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            check=True,
                            capture_output=True,
                            text=True,
                        )


if __name__ == "__main__":
    unittest.main()
