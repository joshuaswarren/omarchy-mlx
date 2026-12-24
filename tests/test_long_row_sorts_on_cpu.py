"""The radix sorts behind argsort, sort and argpartition on rows of 1025 to 2^20, run on the CPU.

Past 32,768 tokens Qwen4 picks its key blocks from rows of more than 8192, with argsort_radix_wide.comp.
CI cannot run that shader: it ranks with 32-lane ballots, and llvmpipe runs at most 16 lanes. Here the
shipped shaders run on the CPU (shader_on_cpu/), chosen and driven by the code of dispatch_sort_wide cut
out of primitives.cpp, against a stable sort on the host.

An access outside the bound array, a read of scratch that nothing wrote, an element written twice or
never, and a barrier that not every invocation reaches are failures too. Workgroups run last to first,
so nothing can count on their order. Needs Python and a C++ compiler on Linux. No MLX build, no GPU.
"""

import re

import pytest

from tests.shader_on_cpu.build import (
    OMARCHY,
    Driver,
    kernel_code,
    needs_cpu_runner,
    shader,
    with_fault,
)
from tests.test_prefill_decode_kernel_contracts import (
    PRIMITIVES,
    between,
    block,
)

pytestmark = needs_cpu_runner

HEAD_SELECT = (OMARCHY / "shaders/argpartition_head.comp").is_file()
DTYPES = ["f32", "f16", "bf16", "i32", "u32"]


def pieces():
    """The shaders by file name, and the host code, that the driver is built from."""
    end = block(PRIMITIVES, "if (radix_wide_shape_ok &&")
    compute = (OMARCHY / "compute.h").read_text(encoding="utf-8")
    out = {
        "argsort_radix": shader("argsort_radix.comp"),
        "argsort_radix_wide": shader("argsort_radix_wide.comp"),
        "radix_routes": between(PRIMITIVES, "constexpr uint32_t kArgSortRadixSharedBytes", end),
        "select_float_kernel": block(PRIMITIVES, "omarchy::ComputeKernel select_float_kernel("),
        "compute_params": block(compute, "struct ComputeParams {") + ";",
        "index_span": block(compute, "constexpr bool compute_index_span_fits("),
    }
    if HEAD_SELECT:
        end = block(PRIMITIVES, "if (head_shape_ok &&")
        out["argpartition_head"] = shader("argpartition_head.comp")
        out["head_route"] = between(PRIMITIVES, "constexpr uint32_t kHeadTile", end)
    return out


def build(directory, parts, only=None):
    """A driver with every kernel that the routes name, or only the one given."""
    shaders = {name: text for name, text in parts.items() if "void main()" in text}
    code = {name: text for name, text in parts.items() if name not in shaders}
    names = sorted(set(re.findall(r"ComputeKernel::(\w+)", parts["radix_routes"] + parts.get("head_route", ""))))
    header = "#define HEAD_SELECT 1\n" if "head_route" in parts else ""
    _, kernels = kernel_code(names, [only] if only else names, header)
    return Driver(directory, "sorts", shaders, {**code, **kernels})


@pytest.fixture(scope="module")
def shipped(tmp_path_factory):
    return build(tmp_path_factory.mktemp("shipped"), pieces())


def problems(driver, cases, dispatches):
    """Cases with a wrong element, a bad write, a fault, or another number of dispatches."""
    out = []
    for case, line in zip(cases, driver(cases), strict=True):
        ran, _, *bad = line.split() if line[0].isdigit() else (line, "", line)
        if ran != str(dispatches(case)) or any(word != "0" for word in bad):
            out.append(f"{case}: {line}")
    return out


# --- argsort and sort ---


def sort_dispatches(case):
    _, dtype, _, n, *_ = case.split()
    if int(n) <= (16384 if dtype in ("i32", "u32") else 8192):
        return 1
    return 6 if dtype in ("f16", "bf16") else 12


def sort_cases():
    # Tiles are 2048 elements in chunks of 256, and the scan takes 8 tiles at a time.
    cases = [f"sort f32 indices {n} 1 bits 1" for n in (8193, 10240, 16384, 16385, 18431, 20737)]
    cases += [f"sort {d} {w} {17000 + i} 1 bits {i}" for i, d in enumerate(DTYPES) for w in ("indices", "values")]
    cases += [f"sort {d} {w} 16641 1 special 0" for d in ("f32", "f16", "bf16") for w in ("indices", "values")]
    cases += [f"sort f32 indices 8449 1 {kind} 0" for kind in ("ties", "equal", "down", "scores", "nans")]
    cases += ["sort f32 indices 8705 3 ties 5", "sort bf16 values 8705 3 bits 7", "sort f32 indices 65537 1 scores 0"]
    # One workgroup per row up to 8192 floats or 16384 integers.
    cases += [f"sort {d} {w} {1025 + i} 2 bits {i}" for i, d in enumerate(DTYPES) for w in ("indices", "values")]
    cases += ["sort f32 indices 8192 1 scores 0", "sort f32 values 8191 1 special 1", "sort i32 indices 16384 1 ties 0"]
    return cases


def test_radix_sorts_match_a_stable_sort(shipped):
    assert problems(shipped, sort_cases(), sort_dispatches) == []


@pytest.mark.parametrize("case", ["sort f32 indices 8193 1 bits 0", "sort f32 indices 1025 1 bits 0"])
def test_the_routes_ask_for_the_shared_memory_that_the_shader_declares(shipped, case):
    [line] = shipped([case])
    size = int(line.split()[1])
    assert shipped([f"limit {size} {case}", f"limit {size - 1} {case}"]) == [line, "merge"]


SORT_FAULTS = {
    "source_start": ("argsort_radix_wide", "return LOAD_KEY(input_data.values[params.lhs_offset + row * N + pos]);", "return LOAD_KEY(input_data.values[row * N + pos]);"),
    "tail_chunk": ("argsort_radix_wide", "if (npos < N) {", "if (npos < N - 1u) {"),
    "scan_skips_tiles": ("argsort_radix_wide", "for (; t < tiles; ++t) {\n        total +=", "for (; t < tiles - 1u; ++t) {\n        total +="),
    "chunk_count_kept": ("argsort_radix_wide", "    s_run[tid] = off;\n", ""),
    "wrong_scratch": ("argsort_radix_wide", "uint sc_idx_base = sc_keys_base + N;", "uint sc_idx_base = sc_keys_base + N - 1u;"),
    "row_histogram": ("radix_routes", "rows * 256u * wide_tiles;", "256u * wide_tiles;"),
    "tiles_round_down": ("radix_routes", "(row_length + 2047u) / 2048u", "row_length / 2048u"),
    "pass_count": ("radix_routes", "? 2u : 4u;", "? 2u : 3u;"),
}
FAULT_CASES = ["sort f32 indices 10497 2 bits 3", "sort f32 indices 8449 1 ties 0"]


@pytest.mark.parametrize("fault", SORT_FAULTS)
def test_the_sort_check_sees_a_planted_fault(tmp_path, fault):
    driver = build(tmp_path, with_fault(pieces(), *SORT_FAULTS[fault]), "ArgSortRadixWideF32")
    assert problems(driver, FAULT_CASES, sort_dispatches)


# --- argpartition head select (MLX_OMARCHY_ARGPARTITION_HEAD=1) ---

needs_head_select = pytest.mark.skipif(not HEAD_SELECT, reason="this tree has no argpartition_head.comp")


def head_cases():
    cases = [f"head {n} 1 512 scores 1" for n in (8193, 10240, 16384, 16385, 65537)]
    cases += [f"head 8449 1 {k} {kind} 0" for k in (1, 2, 3, 255, 256, 257, 511, 512) for kind in ("bits", "ties")]
    cases += [f"head 12289 1 512 {kind} 3" for kind in ("equal", "down", "special")]
    # A NaN has the key that pads a head whose length is no power of two.
    cases += [f"head 8449 2 {k} nans 1" for k in (3, 255, 257, 300, 511, 512)]
    cases += ["head 8705 3 512 scores 5", "head 1048576 1 512 scores 0", "head 1048575 1 300 ties 1"]
    return cases


@needs_head_select
def test_head_select_matches_a_stable_sort(shipped):
    assert problems(shipped, head_cases(), lambda _: 4) == []
    assert shipped(["head 8192 1 512 bits 0", "head 8193 1 513 bits 0", "head 1048577 1 1 equal 0"]) == ["sort"] * 3


HEAD_FAULTS = {
    "state_not_cleared": ("head_route", "scratch(head_rows * kHeadStateWords, true)", "scratch(head_rows * kHeadStateWords, false)"),
    "histogram_of_one_tile": ("head_route", "head_rows * head_tiles * kHeadLastBins", "head_rows * kHeadLastBins"),
    "picks_without_indices": ("head_route", "head_rows * 2u * head_k", "head_rows * head_k"),
    "row_end": ("argpartition_head", "if (i >= N) {", "if (i > N) {"),
    "source_start": ("argpartition_head", "? key_of(input_data.values[params.lhs_offset + row * N + i])", "? key_of(input_data.values[row * N + i])"),
    "padding_before_nans": ("argpartition_head", "S_IDX(i) = i < k ? cand.values[cand_idx + i] : PAD;", "S_IDX(i) = i < k ? cand.values[cand_idx + i] : 0u;"),
    "ties_of_other_tiles": ("argpartition_head", "uint e = state.values[row_state + 4u + tile] + exclusive_scan", "uint e = exclusive_scan"),
}


@needs_head_select
@pytest.mark.parametrize("fault", HEAD_FAULTS)
def test_the_head_check_sees_a_planted_fault(tmp_path, fault):
    driver = build(tmp_path, with_fault(pieces(), *HEAD_FAULTS[fault]), "ArgPartitionHeadF32")
    cases = ["head 8449 2 512 ties 1", "head 8449 1 257 bits 1", "head 8449 1 257 nans 1"]
    assert problems(driver, cases, lambda _: 4)


@needs_head_select
def test_the_head_select_asks_for_the_shared_memory_that_the_shader_declares(shipped):
    case = "head 8193 1 512 bits 0"
    [line] = shipped([case])
    size = int(line.split()[1])
    assert shipped([f"limit {size} {case}", f"limit {size - 1} {case}"]) == [line, "sort"]
