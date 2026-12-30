#!/usr/bin/env python3
"""Dual-compiler SPIR-V validation, register-scalarization, and shared-memory
budget tests for the quantized KV-cache SDPA Vulkan shaders:
  - overlay/mlx/backend/omarchy/shaders/sdpa_decode_split_q8_ms_p1.comp (all 19 variants)
  - overlay/mlx/backend/omarchy/shaders/sdpa_decode_online_q4.comp
  - overlay/mlx/backend/omarchy/shaders/sdpa_decode_online_q8.comp
"""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
SHADERS = REPO / "overlay/mlx/backend/omarchy/shaders"
SPLIT_P1 = SHADERS / "sdpa_decode_split_q8_ms_p1.comp"
ONLINE_Q4 = SHADERS / "sdpa_decode_online_q4.comp"
ONLINE_Q8 = SHADERS / "sdpa_decode_online_q8.comp"

# All 19 Split-K P1 shader build variants wired in CMakeLists.txt, paired with
# the host shared-memory gates enforced in primitives.cpp.
SPLIT_VARIANTS: list[tuple[str, list[str], int]] = []
for _bits in (4, 8):
    for _r in (1, 2, 3, 4, 8):
        SPLIT_VARIANTS.append(
            (
                f"split_q{_bits}_r{_r}_hd128",
                [f"-DSPLIT_BITS={_bits}", f"-DSPLIT_R={_r}", "-DHEAD_DIM=128"],
                8192,
            )
        )
    for _r in (1, 2, 4, 8):
        SPLIT_VARIANTS.append(
            (
                f"split_q{_bits}_r{_r}_hd256",
                [f"-DSPLIT_BITS={_bits}", f"-DSPLIT_R={_r}", "-DHEAD_DIM=256"],
                12288,
            )
        )
SPLIT_VARIANTS.append(
    (
        "split_q8_r8_hd256_stage64",
        ["-DSPLIT_BITS=8", "-DSPLIT_R=8", "-DHEAD_DIM=256", "-DSTAGE_K64=1"],
        25088,
    )
)

ONLINE_VARIANTS: list[tuple[str, pathlib.Path, int]] = [
    ("online_q4", ONLINE_Q4, 16768),
    ("online_q8", ONLINE_Q8, 16768),
]


def _workgroup_shared_bytes(disassembly: str) -> int:
    """Compute total Workgroup storage-class bytes from spirv-dis output."""
    consts: dict[str, int] = {}
    type_bytes: dict[str, int] = {}
    ptr_elem: dict[str, str] = {}

    for raw in disassembly.splitlines():
        line = raw.strip()
        m = re.match(r"^(%\S+)\s*=\s*OpType(?:Int|Float)\s+(\d+)", line)
        if m:
            type_bytes[m.group(1)] = int(m.group(2)) // 8
            continue
        m = re.match(r"^(%\S+)\s*=\s*OpTypeVector\s+(%\S+)\s+(\d+)", line)
        if m and m.group(2) in type_bytes:
            type_bytes[m.group(1)] = type_bytes[m.group(2)] * int(m.group(3))
            continue
        m = re.match(r"^(%\S+)\s*=\s*OpConstant\s+%\S+\s+(\d+)", line)
        if m:
            consts[m.group(1)] = int(m.group(2))
            continue
        m = re.match(r"^(%\S+)\s*=\s*OpTypeArray\s+(%\S+)\s+(%\S+)", line)
        if m and m.group(2) in type_bytes and m.group(3) in consts:
            type_bytes[m.group(1)] = type_bytes[m.group(2)] * consts[m.group(3)]
            continue
        m = re.match(r"^(%\S+)\s*=\s*OpTypePointer\s+Workgroup\s+(%\S+)", line)
        if m:
            ptr_elem[m.group(1)] = m.group(2)
            continue

    total = 0
    for raw in disassembly.splitlines():
        line = raw.strip()
        m = re.match(r"^%\S+\s*=\s*OpVariable\s+(%\S+)\s+Workgroup\b", line)
        if m:
            elem = ptr_elem.get(m.group(1))
            if elem not in type_bytes:
                raise AssertionError(
                    f"unable to compute Workgroup variable size for {line}"
                )
            total += type_bytes[elem]
    return total


class TestSdpaQuantSpirv(unittest.TestCase):
    def test_shader_contracts_and_cmake_wiring(self) -> None:
        split_src = SPLIT_P1.read_text()
        for token in (
            "layout(local_size_x = 128",
            "SPLIT_R",
            "SPLIT_BITS",
            "HEAD_DIM",
            "HEAD_DIM == 256",
            "Q4_HD128_HALF",
            "Q4_HD256_WORD",
            "reduce_scatter_2x16",
            "reduce_scatter_2x32",
            "reduce_scatter_4x32",
            "uint q_row = gl_WorkGroupID.z;",
            "q_row * params.aux_size",
            "q_row * params.dims",
            "q_row * params.matrix_m + head",
        ):
            self.assertIn(token, split_src)
        self.assertNotIn("kw >> kshift", split_src)
        self.assertNotIn("vw >> vshift", split_src)

        q4_src = ONLINE_Q4.read_text()
        self.assertIn("reduce_scatter_2x16", q4_src)
        self.assertIn("layout(local_size_x = SUBGROUPS * 32", q4_src)
        self.assertNotIn("kw >> kshift", q4_src)

        q8_src = ONLINE_Q8.read_text()
        self.assertIn("reduce_scatter_4x32", q8_src)
        self.assertIn("layout(local_size_x = SUBGROUPS * 32", q8_src)

        cmake = (REPO / "overlay/mlx/backend/omarchy/CMakeLists.txt").read_text()
        self.assertEqual(len(SPLIT_VARIANTS), 19)
        self.assertIn("sdpa_decode_online_q4_mask_sinks_sg32_bf16_hd128", cmake)
        self.assertIn("sdpa_decode_online_q8_mask_sinks_sg32_bf16_hd128", cmake)

    def test_compile_validate_scalarize_and_shmem_budget(self) -> None:
        glslang = shutil.which("glslangValidator")
        glslc = shutil.which("glslc")
        spirv_opt = shutil.which("spirv-opt")
        spirv_val = shutil.which("spirv-val")
        spirv_dis = shutil.which("spirv-dis")

        if not glslang and not glslc:
            self.skipTest("neither glslangValidator nor glslc found in PATH")

        all_cases: list[tuple[str, pathlib.Path, list[str], int]] = [
            (name, SPLIT_P1, defs, limit) for name, defs, limit in SPLIT_VARIANTS
        ] + [
            (name, path, [], limit) for name, path, limit in ONLINE_VARIANTS
        ]

        with tempfile.TemporaryDirectory(prefix="sdpa_quant_spirv_") as td:
            tmp = pathlib.Path(td)
            for name, src, defs, shmem_limit in all_cases:
                with self.subTest(variant=name):
                    # 1. Compile with glslangValidator (vulkan1.1 and vulkan1.3).
                    spv_v13 = tmp / f"{name}.v13.spv"
                    if glslang:
                        for env in ("vulkan1.1", "vulkan1.3"):
                            out = spv_v13 if env == "vulkan1.3" else tmp / f"{name}.v11.spv"
                            r = subprocess.run(
                                [glslang, "-V", "--target-env", env, *defs, str(src), "-o", str(out)],
                                capture_output=True,
                                text=True,
                            )
                            self.assertEqual(
                                r.returncode, 0, f"glslangValidator ({env}) failed for {name}:\n{r.stdout}\n{r.stderr}"
                            )
                    # 2. Also compile with glslc -O when available.
                    spv_glslc = tmp / f"{name}.glslc.spv"
                    if glslc:
                        r = subprocess.run(
                            [glslc, "-O", "--target-env=vulkan1.3", *defs, str(src), "-o", str(spv_glslc)],
                            capture_output=True,
                            text=True,
                        )
                        self.assertEqual(
                            r.returncode, 0, f"glslc -O failed for {name}:\n{r.stderr}"
                        )
                        if not glslang:
                            spv_v13 = spv_glslc

                    # 3. Run spirv-opt -O when available to verify SSA scalarization.
                    spv_check = spv_v13
                    if spirv_opt:
                        spv_opt = tmp / f"{name}.opt.spv"
                        r = subprocess.run(
                            [spirv_opt, "-O", str(spv_v13), "-o", str(spv_opt)],
                            capture_output=True,
                            text=True,
                        )
                        self.assertEqual(
                            r.returncode, 0, f"spirv-opt -O failed for {name}:\n{r.stderr}"
                        )
                        spv_check = spv_opt

                    # 4. Validate SPIR-V with spirv-val.
                    if spirv_val:
                        r = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv_check)],
                            capture_output=True,
                            text=True,
                        )
                        self.assertEqual(
                            r.returncode, 0, f"spirv-val failed for {name}:\n{r.stderr}"
                        )

                    # 5. Verify zero Function-storage local arrays after -O and
                    #    verify shared-memory usage stays within host gate.
                    if spirv_dis and spirv_opt:
                        dis = subprocess.check_output([spirv_dis, str(spv_check)], text=True)
                        func_vars = [
                            l.strip()
                            for l in dis.splitlines()
                            if "OpVariable" in l and re.search(r"\bFunction\b", l)
                        ]
                        self.assertEqual(
                            func_vars,
                            [],
                            f"{name} has un-scalarized Function variables after spirv-opt -O: {func_vars}",
                        )
                        shmem_bytes = _workgroup_shared_bytes(dis)
                        self.assertGreater(shmem_bytes, 0)
                        self.assertLessEqual(
                            shmem_bytes,
                            shmem_limit,
                            f"{name} uses {shmem_bytes} B Workgroup memory, exceeding {shmem_limit} B host gate",
                        )


if __name__ == "__main__":
    unittest.main()
