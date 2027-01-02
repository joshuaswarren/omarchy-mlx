"""The 16x16x16 prefill matmul route (QmmPrefillCoopmat16BF16*): which build a device gets, and the grid.

These builds need a GPU that lists the fp16 16x16x16 matrix shape, which CI does not have. A wrong pick
still compiles. It then asks for more shared memory or lanes than the device has, or dispatches a grid for
another tile size and leaves rows or columns unwritten. Here the route code cut out of primitives.cpp runs
on the CPU over devices, limits and switches. Every pick is held against what the build behind it declares:
its tile, its lanes and its shared arrays, read from the preprocessed shader.

The 8x8 builds that declare more than the 16 KiB every Vulkan device has are held against the host's bounds
too. Needs Python and a C++ compiler. No MLX build, no Vulkan, no GPU.
"""

import re
import subprocess
from functools import cache
from typing import NamedTuple

import pytest

from tests.test_prefill_decode_kernel_contracts import (
    CMAKE,
    COOPMAT_SHADER,
    CPP,
    OMARCHY,
    PRIMITIVES,
    between,
    block,
    build_flags,
    edit,
    needs_cxx,
    run_cxx,
    subgroup_table,
    wiring,
)

pytestmark = needs_cxx

SELECT = (OMARCHY / "qmm_prefill_select.h").read_text(encoding="utf-8")
COMPUTE_H = (OMARCHY / "compute.h").read_text(encoding="utf-8")
SHIPPED = "QmmPrefillCoopmat16BF16"
VULKAN_MINIMUM = 16384  # maxComputeSharedMemorySize, Vulkan 1.3 required limits
BYTES = {"float": 4, "uint": 4, "float16_t": 2}


class Build(NamedTuple):
    rows: int
    cols: int
    step_k: int
    lanes: int
    shared: int


@cache
def declared(defines):
    """What one build of qmm_coopmat.comp declares, from its own preprocessor output."""
    source = re.sub(r"^#(version|extension)[^\n]*$", "", COOPMAT_SHADER, flags=re.MULTILINE)
    text = subprocess.run(
        ["c++", "-E", "-P", "-undef", "-x", "c++", *defines, "-"],
        input=source + "\nprobe TILE_N STEP_K\n", capture_output=True, text=True, check=True,
    ).stdout
    names = {}

    def number(expression):
        assert re.fullmatch(r"[\w\s()+*/-]+", expression), f"not a constant: {expression!r}"
        return eval(re.sub(r"\b(\d+)u\b", r"\1", expression).replace("/", "//"), {}, names)

    for name, value in re.findall(r"^const uint (\w+) = ([^;]+);", text, re.MULTILINE):
        names[name] = number(value)
    arrays = re.findall(r"^shared (\w+) \w+\[(.*)\];", text, re.MULTILINE)
    assert arrays and len(arrays) == len(re.findall(r"^\s*shared\b", text, re.MULTILINE))
    cols, step_k = between(text, "probe ", "\n").split()[1:]
    return Build(
        names["TILE_M"], number(cols), number(step_k), int(re.search(r"local_size_x = (\d+)", text)[1]),
        sum(BYTES[kind] * number(size) for kind, size in arrays),
    )


def builds(cpp=CPP, cmake=CMAKE):
    """Kernel -> Build, for every kernel that runs a build of qmm_coopmat.comp."""
    shared_flags = dict(re.findall(r"^set\((_QDQ_\w+) ([^)]*)\)", cmake, re.MULTILINE))
    flags = build_flags(re.sub(r"\$\{(_QDQ_\w+)\}", lambda name: shared_flags[name[1]], cmake))
    return {
        kernel: declared(tuple(f"-D{name}={value}" for name, value in flags[target][1].items()))
        for kernel, target in wiring.parse_switch(cpp)[0].items()
        if flags[target][0] == "shaders/qmm_coopmat.comp"
    }


PROBE = """
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <span>
#include <string>
namespace mlx::core::omarchy {
%(kernels)s;
inline const char* env_str(const char* name) { return std::getenv(name); }
struct CapabilityReport {
  std::string device_name;
  bool cooperative_matrix_f32_8{false};
  uint32_t subgroup_size{32};
  uint32_t max_compute_work_group_invocations{0};
  uint32_t max_compute_work_group_size[3]{};
  uint32_t max_compute_shared_memory_size{0};
  bool cooperative_matrix_f16_8{false};
  bool shader_float16{false};
  bool storage_buffer_16bit_access{false};
  bool shader_int16{false};
};
struct ComputeBinding {};
struct ComputeParams { uint32_t matrix_m; uint32_t matrix_n; };
constexpr uint32_t kMaxComputeGroupCountX = 65535;
}
%(select)s
namespace mlx::core {
const char* name_of(omarchy::ComputeKernel kernel) {
  using omarchy::ComputeKernel;
  switch (kernel) {
    %(names)s
    default: return "another kernel";
  }
}
struct Encoder {
  void dispatch_compute(omarchy::ComputeKernel kernel, std::span<const omarchy::ComputeBinding>,
                        const omarchy::ComputeParams&, uint32_t x, uint32_t y, uint32_t) {
    std::cout << name_of(kernel) << ' ' << x << ' ' << y;
  }
};
template <typename Fire>
void dispatch_qmm_out_rows(Encoder&, int, std::span<const omarchy::ComputeBinding> bindings,
                           const omarchy::ComputeParams& params, Fire&& fire) {
  fire(bindings, params);
}
void route(const omarchy::CapabilityReport& coopmat_caps, const omarchy::ComputeParams& params) {
  const auto& c16_hw = coopmat_caps;
  Encoder encoder;
  int out = 0;
  std::span<const omarchy::ComputeBinding> bindings;
  %(route)s
}
void set(const char* name, const char* value) {
  if (*value) { setenv(name, value, 1); } else { unsetenv(name); }
}
}
int main() {
  using namespace mlx::core;
  %(gate)s
  std::cout << "gate " << kQmmCoopmat16SharedBytes << "\\n";
  std::cout << "swiglu " << omarchy::kSg8SwigluSharedBytes << "\\n";
  for (auto [coopmat_rows, xbf16_step_k] : {std::pair{64u, 64u}, std::pair{128u, 32u}}) {
    std::cout << name_of(omarchy::qmm_g4_pad_staged_kernel(coopmat_rows, true, xbf16_step_k)) << ' '
              << (%(staged)s) << "\\n";
  }
  for (uint32_t rows : {32u, 64u, 128u}) for (uint32_t step_k : {16u, 32u, 64u}) for (uint32_t cols : {32u, 64u}) {
    std::cout << "table " << rows << ' ' << step_k << ' ' << cols << ' '
              << name_of(omarchy::qmm_cmat16_kernel(rows, step_k, cols)) << ' ' << omarchy::qmm_cmat16_lanes(rows)
              << ' ' << omarchy::qmm_cmat16_shared_bytes(rows, step_k, cols) << "\\n";
  }
  for (const char* device : {"GFX1201", "GFX1102", "RTX 5060 Ti"})
  for (const char* cols : {"", "32", "64", "48"}) for (const char* step_k : {"", "16", "32", "64", "8"})
  for (auto [lanes, width] : {std::pair{64u, 64u}, std::pair{255u, 256u}, std::pair{256u, 255u}, std::pair{256u, 256u}})
  for (uint32_t shared : {4096u, 7167u, 7168u, 12287u, 12288u, 16383u, 16384u, 22527u, 22528u, 32768u})
  for (auto [m, n] : {std::pair{64u, 32u}, std::pair{1023u, 4128u}, std::pair{1024u, 4096u}}) {
    set("MLX_OMARCHY_QMM_CMAT16_TILEN", cols);
    set("MLX_OMARCHY_QMM_CMAT16_STEPK", step_k);
    omarchy::CapabilityReport caps{device, false, 32u, lanes, {width, width, width}, shared};
    std::cout << "route " << (*cols ? cols : "-") << ' ' << (*step_k ? step_k : "-") << ' '
              << std::min(lanes, width) << ' ' << shared << ' ' << m << ' ' << n << ' ';
    route(caps, {m, n});
    std::cout << ' ' << device << "\\n";
  }
}
"""


def problems(tmp_path, primitives=PRIMITIVES, select=SELECT, cpp=CPP, cmake=CMAKE):
    """Every pick that does not fit its build. An empty list is a pass."""
    kernels = block(COMPUTE_H, "enum class ComputeKernel : uint16_t {")
    built = builds(cpp, cmake)
    route = between(primitives, "uint32_t c16_rows = omarchy::qmm_cmat16_rows_default();", "1u);\n            });")
    staged = between(primitives, "const bool xbf16_shared_ok =", "<=")
    lines = run_cxx(tmp_path, PROBE % {
        "kernels": kernels,
        "select": edit(select, '#include "mlx/backend/omarchy/device.h"\n', ""),
        "names": "\n".join(f'case ComputeKernel::{k}: return "{k}";' for k in built),
        "route": route,
        "gate": between(primitives, "constexpr uint32_t kQmmCoopmat16SharedBytes =", ";"),
        "staged": staged.removeprefix("const bool xbf16_shared_ok =").removesuffix("<="),
    }).splitlines()

    found, bounds, picked = [], {}, set()
    lanes_in_table = subgroup_table(cpp)
    for line in lines:
        kind, *rest = line.split(maxsplit=8)
        if kind == "table":
            rows, step_k, cols, kernel, lanes, shared = rest
            build = built[kernel]
            # 64 columns exist for (128, 32) only. The route asks for 32 everywhere else.
            if cols == "64" and (rows, step_k) != ("128", "32"):
                cols, shared = "32", None
            want = (int(rows), int(cols), int(step_k), int(lanes))
            if build[:4] != want or (shared and int(shared) != build.shared) or lanes_in_table[kernel] != build.lanes:
                found.append(f"{line}: the build is {build}")
        elif kind == "route":
            cols, step_k, lanes, shared, m, n, kernel, tail = rest
            x, y, device = tail.split(maxsplit=2)
            step_k = int(step_k) if step_k in ("16", "32", "64") else 32
            cols = int(cols) if cols in ("32", "64") else 64 if "GFX120" in device else 32
            wide = SHIPPED + "M128" + {16: "", 32: "K32N64" if cols == 64 else "K32", 64: "K64"}[step_k]
            fits = built[wide].lanes <= int(lanes) and built[wide].shared <= int(shared)
            build = built[kernel]
            picked.add(kernel)
            if kernel != (wide if fits else SHIPPED):
                found.append(f"{line}: expected {wide if fits else SHIPPED}")
            if (int(x), int(y)) != (-(-int(n) // build.cols), -(-int(m) // build.rows)):
                found.append(f"{line}: the grid does not match a tile of {build.rows} rows and {build.cols} columns")
        else:
            bounds[kind] = int(rest[0])
    assert len(lines) == 4 + 18 + 7200
    if picked != {SHIPPED, *(SHIPPED + tile for tile in ("M128", "M128K32", "M128K64", "M128K32N64"))}:
        found.append(f"the route only reaches {sorted(picked)}")
    if bounds.pop("gate") != built[SHIPPED].shared:
        found.append("the route's own gate is not the size of the 32-row build")
    swiglu = bounds.pop("swiglu")
    bounds |= {k: swiglu for k in built if "Swiglu" in k}
    for kernel, build in built.items():
        if not kernel.startswith(SHIPPED) and build.shared > VULKAN_MINIMUM and bounds.get(kernel) != build.shared:
            found.append(f"{kernel} declares {build.shared} bytes, the host checks for {bounds.get(kernel)}")
    return found


def test_every_pick_fits_the_device_and_its_grid_fits_the_build(tmp_path):
    assert problems(tmp_path) == []


@pytest.mark.parametrize("source, old, new", [
    # 64 columns asked for with a step that has no such build: every second column tile stays unwritten
    ("primitives", "if (c16_tile_n == 64u && (c16_rows != 128u || c16_step_k != 32u)) {", "if (false) {"),
    ("primitives", "c16_step_k = 16u;\n          c16_tile_n = 32u;", "c16_step_k = 16u;"),
    ("primitives", "std::min((cp.matrix_m + c16_rows - 1u) / c16_rows,", "std::min(cp.matrix_m / c16_rows,"),
    ("primitives", "if (c16_lanes > coopmat_caps.max_compute_work_group_invocations ||", "if ("),
    ("primitives", "c16_lanes > coopmat_caps.max_compute_work_group_size[0] ||", ""),
    ("primitives", "(32u * 16u + 16u * 32u) * 2u + 2u * 16u * 16u * 4u;", "(32u * 16u + 16u * 32u) * 2u;"),
    ("primitives", "coopmat_rows * xbf16_step_k * 4u + xbf16_step_k * 36u * 4u", "coopmat_rows * xbf16_step_k * 4u"),
    ("select", "(tile_n / 16u) * 16u * 16u * 4u;", "0u;"),
    ("select", "return rows == 128u ? 256u :", "return rows == 128u ? 128u :"),
    ("select", "step_k == 64u ? K::QmmPrefillCoopmat16BF16M128K64", "step_k == 64u ? K::QmmPrefillCoopmat16BF16M128K32"),
    ("select", "kSg8SwigluSharedBytes = 2 * 64 * 36", "kSg8SwigluSharedBytes = 64 * 36"),
    ("cpp", "return {\n          qmm_coopmat_c16_bf16_m128_k32_n64,", "return {\n          qmm_coopmat_c16_bf16_m128_k32,"),
    ("cmake", "-DSTEP_K_VAL=32 -DTILE_N_VAL=64)", "-DSTEP_K_VAL=32)"),
])
def test_the_check_sees_each_way_to_break_the_route(tmp_path, source, old, new):
    text = {"primitives": PRIMITIVES, "select": SELECT, "cpp": CPP, "cmake": CMAKE}[source]
    assert problems(tmp_path, **{source: edit(text, old, new)}) != []
