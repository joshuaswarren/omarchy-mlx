"""Dual-compiler SPIR-V, capability, shared-memory, and contract tests for scan_suffix_rows shaders."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHADERS_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "shaders"
CMAKE = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "CMakeLists.txt"

VARIANTS = [
    ("scan_rows_f32", "scan_suffix_rows.comp", []),
    ("scan_rows_f16", "scan_suffix_rows.comp", ["-DUSE_FP16=1"]),
    ("scan_rows_bf16", "scan_suffix_rows.comp", ["-DUSE_BF16=1"]),
    ("scan_rows_block_sum_f32", "scan_suffix_rows_chunk.comp", ["-DPASS_BLOCK_SUM=1"]),
    ("scan_rows_block_sum_f16", "scan_suffix_rows_chunk.comp", ["-DPASS_BLOCK_SUM=1", "-DUSE_FP16=1"]),
    ("scan_rows_block_sum_bf16", "scan_suffix_rows_chunk.comp", ["-DPASS_BLOCK_SUM=1", "-DUSE_BF16=1"]),
    ("scan_rows_block_emit_f32", "scan_suffix_rows_chunk.comp", ["-DPASS_BLOCK_EMIT=1"]),
    ("scan_rows_block_emit_f16", "scan_suffix_rows_chunk.comp", ["-DPASS_BLOCK_EMIT=1", "-DUSE_FP16=1"]),
    ("scan_rows_block_emit_bf16", "scan_suffix_rows_chunk.comp", ["-DPASS_BLOCK_EMIT=1", "-DUSE_BF16=1"]),
]

# Vulkan 1.0 guaranteed minimum is 16384 B; keep Workgroup memory <= 5461 B
# so up to 6 workgroups fit per 32 KiB Apple AGX threadgroup core.
MAX_SHARED_BYTES = 5461


def _workgroup_shared_bytes(disasm: str) -> int:
    consts: dict[str, int] = {}
    for m in re.finditer(r"(%\w+)\s*=\s*OpConstant\s+%\w+\s+(\d+)", disasm):
        consts[m.group(1)] = int(m.group(2))

    type_sizes: dict[str, int] = {}
    for m in re.finditer(r"(%\w+)\s*=\s*OpType(?:Int|Float)\s+(\d+)", disasm):
        type_sizes[m.group(1)] = int(m.group(2)) // 8
    for _ in range(4):
        for m in re.finditer(r"(%\w+)\s*=\s*OpTypeVector\s+(%\w+)\s+(\d+)", disasm):
            if m.group(2) in type_sizes:
                type_sizes[m.group(1)] = type_sizes[m.group(2)] * int(m.group(3))
        for m in re.finditer(r"(%\w+)\s*=\s*OpTypeArray\s+(%\w+)\s+(%\w+)", disasm):
            if m.group(2) in type_sizes and m.group(3) in consts:
                type_sizes[m.group(1)] = type_sizes[m.group(2)] * consts[m.group(3)]

    ptr_elem: dict[str, str] = {}
    for m in re.finditer(r"(%\w+)\s*=\s*OpTypePointer\s+Workgroup\s+(%\w+)", disasm):
        ptr_elem[m.group(1)] = m.group(2)

    total = 0
    for m in re.finditer(r"%\w+\s*=\s*OpVariable\s+(%\w+)\s+Workgroup", disasm):
        elem = ptr_elem.get(m.group(1))
        if elem is None or elem not in type_sizes:
            raise AssertionError(f"Unresolved Workgroup OpVariable type: {m.group(0)}")
        total += type_sizes[elem]
    return total


class ScanRowsSpirvTests(unittest.TestCase):
    def test_shader_and_cmake_contract(self) -> None:
        cmake_src = CMAKE.read_text()
        for name, fname, _ in VARIANTS:
            src_path = SHADERS_DIR / fname
            self.assertTrue(src_path.is_file(), f"missing {src_path}")
            src = src_path.read_text()
            self.assertNotIn("GL_KHR_shader_subgroup", src)
            self.assertIn(f"omarchy_shader({name} shaders/{fname}", cmake_src)

    def test_all_9_variants_compile_validate_and_fit_shared_budget(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        spirv_opt = shutil.which("spirv-opt")
        spirv_dis = shutil.which("spirv-dis")
        if not glslc and not glslang:
            self.skipTest("no glslc or glslangValidator on PATH")

        with tempfile.TemporaryDirectory(prefix="scan-rows-spv-") as tmp:
            tmp_path = Path(tmp)
            for name, fname, defs in VARIANTS:
                src = SHADERS_DIR / fname
                checked_spv: Path | None = None
                if glslc:
                    spv = tmp_path / f"{name}_glslc.spv"
                    res = subprocess.run(
                        [glslc, "-O", "--target-env=vulkan1.3", *defs, str(src), "-o", str(spv)],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(res.returncode, 0, f"glslc {name}: {res.stderr}")
                    if spirv_val:
                        vr = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True, text=True, check=False,
                        )
                        self.assertEqual(vr.returncode, 0, f"spirv-val(glslc) {name}: {vr.stderr}")
                    checked_spv = spv

                if glslang:
                    for env in ("vulkan1.1", "vulkan1.3"):
                        spv = tmp_path / f"{name}_glslang_{env}.spv"
                        res = subprocess.run(
                            [glslang, "-V", "--target-env", env, *defs, str(src), "-o", str(spv)],
                            capture_output=True, text=True, check=False,
                        )
                        self.assertEqual(res.returncode, 0, f"glslang({env}) {name}: {res.stderr}")
                        if spirv_val:
                            vr = subprocess.run(
                                [spirv_val, "--target-env", env, str(spv)],
                                capture_output=True, text=True, check=False,
                            )
                            self.assertEqual(vr.returncode, 0, f"spirv-val(glslang {env}) {name}: {vr.stderr}")
                        if env == "vulkan1.3" and checked_spv is None:
                            checked_spv = spv

                if checked_spv is not None and spirv_opt and spirv_dis:
                    opt_spv = tmp_path / f"{name}_opt.spv"
                    subprocess.run([spirv_opt, "-O", str(checked_spv), "-o", str(opt_spv)], check=True)
                    if spirv_val:
                        subprocess.run([spirv_val, "--target-env", "vulkan1.3", str(opt_spv)], check=True)
                    dis = subprocess.run(
                        [spirv_dis, str(opt_spv)],
                        capture_output=True, text=True, check=True,
                    ).stdout
                    shared_bytes = _workgroup_shared_bytes(dis)
                    self.assertLessEqual(
                        shared_bytes, MAX_SHARED_BYTES,
                        f"{name} uses {shared_bytes} B Workgroup memory > {MAX_SHARED_BYTES} B",
                    )
                    self.assertNotIn("OpCapability GroupNonUniform", dis,
                                     f"{name} must not require subgroup capabilities")


if __name__ == "__main__":
    unittest.main()
