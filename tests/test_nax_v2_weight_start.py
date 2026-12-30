"""The fast 16x16x16 prefill tiles only get weights that start where they can read them.

These tiles read weights as vectors of one, two or four 32-bit words and shift the start down to a whole
vector. A start inside a vector reads the wrong weights without an error, so the host must send such a call to
another build. What a build reads is taken from its preprocessed shader. The two picks that have a TILE_K=64
build are cut out of primitives.cpp and run for every start. Needs a C++ compiler, no MLX build and no GPU.
"""

import re
import subprocess

import pytest

from tests.test_prefill_decode_kernel_contracts import (
    CMAKE,
    CPP,
    OMARCHY,
    PRIMITIVES,
    between,
    block,
    build_flags,
    edit,
    needs_cxx,
    run_cxx,
    wiring,
)

pytestmark = needs_cxx

FLAGS = build_flags(CMAKE)
FAST = sorted(name for name in FLAGS if re.search(r"^(gather_qmm_tile|qmm_prefill)_\w*coopmat16_(nax_)?v2_", name))


def weight_words(target):
    """The 32-bit words in one weight read of a build."""
    source, defines = FLAGS[target]
    text = (OMARCHY / source).read_text(encoding="utf-8")
    text = re.sub(r"^#(version|extension)[^\n]*$", "", text, flags=re.MULTILINE)
    plain = subprocess.run(
        ["c++", "-E", "-P", "-undef", "-x", "c++", *(f"-D{k}={v}" for k, v in defines.items()), "-"],
        input=text, capture_output=True, text=True, check=True,
    ).stdout
    [kind] = re.findall(r"buffer InputW \{\s*(\w+) values\[\];", plain)
    return {"uint": 1, "uvec2": 2, "uvec4": 4}[kind]


def test_each_build_reads_weights_in_the_unit_the_host_checks():
    """The host asks for whole 4-word units for 8 bits and TILE_K=64, whole 2-word units for the other 4-bit builds."""
    assert len(FAST) > 20
    for target in FAST:
        eight_bits = re.search(r"_(q8|mxfp8)_", target)
        low_bits = re.search(r"_q[236]_", target)
        expected = 4 if eight_bits or "k64" in target else 1 if low_bits else 2
        assert weight_words(target) == expected, target


HOST = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
namespace omarchy {
enum class ComputeKernel { Fallback, KERNELS };
const char* names[] = {"Fallback", NAMES};
struct Caps {
  std::string device_name;
  bool shader_int16 = false, cooperative_matrix_bf16 = true, cooperative_matrix_shapes = true;
  uint32_t subgroup_size = 32, subgroup_size_32_admitted_max_wg = 256;
  uint32_t max_compute_work_group_invocations = 1024, max_compute_work_group_size[3] = {1024, 1024, 1024};
  uint32_t max_compute_shared_memory_size = 65536;
};
struct Encoder { int device() { return 0; } };
bool qmm_prefill_coopmat16_bf16_shape() { return true; }
bool cooperative_matrix_advertises(bool, bool) { return true; }
bool gather_qmm_fp_tile_m64_part(const std::string&) { return true; }
bool gather_qmm_fp_tile_k64_part(const std::string&) { return true; }
bool qmm_prefill_q4_tile_m64_part(const std::string&, size_t) { return false; }
bool qmm_prefill_q4_nax_v2_radv_default_part(const std::string&) { return false; }
const char* env_str(const char* name) { return std::strcmp(name, "MLX_OMARCHY_QMM_NAX_V2_K64") ? nullptr : "1"; }
namespace capsim { template <typename... T> void require_backed(T&&...) {} }
}
struct Params { uint32_t lhs_offset = 0, rhs_offset = 0, matrix_m = 200, shape[4] = {1, 0, 0, 0}; };
omarchy::Encoder encoder;
omarchy::Caps coopmat_caps, tile_caps, nax_hw, coop_hw;
const bool nax_v2_enabled = true, v2_wg256_ok = true;
constexpr uint32_t kQmmV2SharedBytes = 26624, kGatherQmmV2SharedBytes = 29184;

omarchy::ComputeKernel matmul(Params params, int bits_, int k) {
QMM_PICK
  return qmm_nax_kernel;
}
omarchy::ComputeKernel gather(Params params, int bits, int group_size, int k) {
GATHER_PICK
      return v2_kernel;
    }
  return omarchy::ComputeKernel::Fallback;
}
int main() {
  for (int k : {64, 96, 128}) {
    for (uint32_t start = 0; start < 8; ++start) {
      Params params;
      params.rhs_offset = start;
      for (int bits : {2, 3, 4, 6, 8}) {
        printf("matmul %d %d %u %s\n", bits, k, start, omarchy::names[int(matmul(params, bits, k))]);
        // A batch whose weights lie `start` words further apart than a multiple of eight.
        Params batch;
        batch.shape[0] = 2;
        batch.shape[1] = 64 + start;
        printf("batch %d %d %u %s\n", bits, k, start, omarchy::names[int(matmul(batch, bits, k))]);
      }
      printf("nvfp4 4 %d %u %s\n", k, start, omarchy::names[int(gather(params, 4, 16, k))]);
      printf("mxfp4 4 %d %u %s\n", k, start, omarchy::names[int(gather(params, 4, 32, k))]);
      printf("mxfp8 8 %d %u %s\n", k, start, omarchy::names[int(gather(params, 8, 32, k))]);
    }
  }
}
"""


def picks(tmp_path, primitives=PRIMITIVES):
    """(call, bits, K, start, kernel) for every start of the weights."""
    qmm = between(
        block(primitives, "    if (use_qmm_nax_bf16) {"), "      const bool v2_align_ok =",
        "ComputeKernel::QmmPrefillQ8Coopmat16NaxV2M128K32BF16);",
    )
    gather = between(
        primitives, "    const bool v2_is_nvfp4 = (bits == 4 && group_size == 16);\n",
        "ComputeKernel::GatherQmmTileMxfp8Coopmat16V2M128K32BF16);",
    )
    names = sorted(set(re.findall(r"ComputeKernel::\s*(\w+)", qmm + gather)))
    source = HOST.replace("KERNELS", ", ".join(names)).replace("NAMES", ", ".join(f'"{name}"' for name in names))
    lines = run_cxx(tmp_path, source.replace("QMM_PICK", qmm).replace("GATHER_PICK", gather)).splitlines()
    return [(call, int(bits), int(k), int(start), kernel) for call, bits, k, start, kernel in map(str.split, lines)]


def misread(found):
    """Picks whose build would shift the start of the weights."""
    targets, _ = wiring.parse_switch(CPP)
    words = {kernel: weight_words(targets[kernel]) for kernel in {pick[-1] for pick in found}
             if targets.get(kernel) in FAST}
    return [pick for pick in found if pick[3] % words.get(pick[-1], 1)]


def test_no_pick_gets_weights_that_start_inside_a_read(tmp_path):
    found = picks(tmp_path)
    assert misread(found) == []
    # A start that the TILE_K=64 build can take still gets it, and a start of two words gets the TILE_K=32 build.
    for call, wide in (("matmul", "QmmPrefillQ4Coopmat16NaxV2M128K64BF16"),
                       ("nvfp4", "GatherQmmTileNvfp4Coopmat16V2M64K64BF16")):
        kernel = {(k, start): name for c, bits, k, start, name in found if c == call and bits == 4}
        assert {key for key, name in kernel.items() if name == wide} == {(k, s) for k in (64, 128) for s in (0, 4)}
        assert kernel[64, 2] == kernel[96, 0] == wide.replace("K64BF16", "K32BF16")


@pytest.mark.parametrize("old, new, call", [
    ("(k % 64 == 0) && (params.rhs_offset & 3u) == 0u &&\n          (params.shape[0]", "(k % 64 == 0) &&\n          (params.shape[0]", "matmul"),
    ("          (params.shape[0] <= 1u || (params.shape[1] & 3u) == 0u) &&\n          coopmat_caps", "          coopmat_caps", "batch"),
    ("v2_m64 && (k % 64 == 0) && (params.rhs_offset & 3u) == 0u &&", "v2_m64 && (k % 64 == 0) &&", "nvfp4"),
], ids=["matmul-start", "matmul-batch-stride", "gather-start"])
def test_the_check_sees_a_missing_guard(tmp_path, old, new, call):
    assert {pick[0] for pick in misread(picks(tmp_path, edit(PRIMITIVES, old, new)))} == {call}
