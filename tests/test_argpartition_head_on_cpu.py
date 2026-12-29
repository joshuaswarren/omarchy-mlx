"""The head select for long ArgPartition rows, run on the CPU with every memory access checked.

The block of primitives.cpp that sizes the scratch arrays and makes the dispatches runs as it is, and so
does argpartition_head.comp (shader_on_cpu/). The first k indices are compared with a stable sort. An
access outside an array or outside workgroup memory, an output written twice or never, a row that is not a
permutation, and a barrier that not every invocation reaches are failures too.

tests/test_argpartition_head.py models the algorithm and proves its pick sort; this runs the shipped text.
Needs Python and a C++ compiler on Linux. No MLX build, no GPU.
"""

import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.shader_on_cpu.build import CPU, OMARCHY, as_cxx, shader  # noqa: F401
from tests.test_kslab_sandwich_edge_cases import between, block, pytestmark  # noqa: F401

PRIMITIVES = (OMARCHY / "primitives.cpp").read_text(encoding="utf-8")
COMPUTE_H = (OMARCHY / "compute.h").read_text(encoding="utf-8")
SHADER = shader("argpartition_head.comp")

# The flag, then the least a device needs: workgroup invocations, workgroup size, bytes of workgroup memory.
LEAST = (1, 256, 256, 10248)
KINDS = ("random", "descending", "equal", "few", "zeros", "subnormal", "qsa", "mostly_nan", "special")
# kind, rows, row length, k, first element of the input and of the output, seed
CASES = [
    *((kind, 1, n, k, 3, 5, k) for kind in KINDS for n in (8193, 10240) for k in (1, 2, 3, 255, 257, 511, 512)),
    *((kind, 3, 8193 + 2048, 512, 1, 0, 1) for kind in KINDS),
    # The Qwen4 block pick at 64K, 128K and 256K tokens, and the longest row, in several workgroup orders.
    *(("qsa", 1, n, 512, 0, 0, seed) for n in (16384, 32768, 65536) for seed in range(3)),
    ("qsa", 1, 1 << 20, 512, 0, 0, 0),
]
SMALL = ("random", 1, 8193, 8, 0, 0, 0)
# Calls that stay with the sort: a short row, k over 512, a row over 2^20, the flag off, a device just too small.
DECLINED = [
    ("random", 1, 8192, 512, 0, 0, 0), ("random", 1, 8193, 513, 0, 0, 0), ("random", 1, (1 << 20) + 1, 8, 0, 0, 0),
    (*SMALL, 0, 256, 256, 10248), (*SMALL, 1, 255, 256, 10248), (*SMALL, 1, 256, 255, 10248), (*SMALL, 1, 256, 256, 10247),
]


def build(directory, primitives=PRIMITIVES, glsl=SHADER):
    directory.mkdir(parents=True)
    host = between(primitives, "constexpr uint32_t kHeadTile = 2048u;", "omarchy::env_flag(\"MLX_OMARCHY_ARGPARTITION_HEAD\");")
    host += block(primitives, "\n  if (head_shape_ok &&")
    code = as_cxx(glsl.replace(" coherent buffer ", " buffer ").replace(", local_size_y = 1, local_size_z = 1)", ")"))
    code = re.sub(
        r"\bshared uint (\w+)([^;]*);",
        r"static uint \1\2; static const bool \1_shared = shader.share(&\1, sizeof(\1));", code,
    )
    pieces = {
        "host": host, "shader": code, "compute_params": block(COMPUTE_H, "struct ComputeParams {") + ";",
        "index_span": block(COMPUTE_H, "constexpr bool compute_index_span_fits("),
    }
    for name, text in pieces.items():
        (directory / f"{name}.inc").write_text(text, encoding="utf-8")
    built = subprocess.run(
        ["c++", "-std=c++20", "-O1", "-ffp-contract=off", "-fsanitize=bounds", "-fno-sanitize-recover=bounds",
         "-I", directory, "-I", CPU, CPU / "argpartition_head.cpp", "-o", directory / "program"],
        capture_output=True, text=True, check=False,
    )
    assert built.returncode == 0, built.stderr[:4000]
    return directory / "program"


def reports(program, cases):
    """One report for each case. The sanitizer stops the program at an access outside workgroup memory."""
    lines = [" ".join(map(str, case if len(case) > 7 else (*case, *LEAST))) for case in cases]
    ran = subprocess.run(
        [program], input="\n".join(lines) + "\n",
        capture_output=True, text=True, check=False, timeout=900,
    )
    lines = ran.stdout.splitlines()
    if ran.returncode != 0:
        lines.append(ran.stderr.strip() or f"exit code {ran.returncode}")
    return lines


@pytest.fixture(scope="module")
def shipped(tmp_path_factory):
    return build(tmp_path_factory.mktemp("head") / "shipped")


def test_the_head_matches_a_stable_sort(shipped):
    results = reports(shipped, CASES)
    assert len(results) == len(CASES)
    assert [(case, result) for case, result in zip(CASES, results, strict=True) if result != "ok"] == []


def test_other_calls_stay_with_the_sort(shipped):
    assert reports(shipped, DECLINED) == ["sort"] * len(DECLINED)


HEAD, OUTSIDE, ONCE = "the head differs", "outside its array", "not written once"
QSA, NANS = ("qsa", 1, 10240, 512, 3, 5, 0), ("mostly_nan", 1, 8193, 257, 0, 0, 0)
# What to break, how, on which case, and what must be reported.
FAULTS = {
    "state_too_small": ("host", "kHeadStateWords = 2052u", "kHeadStateWords = 2051u", QSA, OUTSIDE),
    "state_not_cleared": ("host", "head_rows * kHeadStateWords, true)", "head_rows * kHeadStateWords, false)", QSA, HEAD),
    "tile_counts_too_small": (
        "host", "head_rows * head_tiles * kHeadLastBins", "head_rows * (head_tiles - 1u) * kHeadLastBins", QSA, OUTSIDE),
    "picks_too_small": ("host", "head_rows * 2u * head_k", "head_rows * head_k", QSA, OUTSIDE),
    "last_partial_tile_dropped": (
        "host", "(static_cast<uint32_t>(row_length) + kHeadTile - 1u) / kHeadTile",
        "static_cast<uint32_t>(row_length) / kHeadTile", ("descending", 1, 8193, 8, 0, 0, 0), HEAD),
    "input_offset_ignored": ("shader", "params.lhs_offset + row * N", "row * N", QSA, OUTSIDE),
    "past_the_end_of_the_row": ("shader", "    if (i < N) {\n", "    if (true) {\n", ("equal", 1, 8193, 8, 0, 0, 0), OUTSIDE),
    "padding_before_nan_picks": ("shader", "cand.values[cand_idx + i] : PAD;", "cand.values[cand_idx + i] : 0u;", NANS, HEAD),
    "swap_moves_keys_only": ("shader", "          S_IDX(lo) = ib;\n          S_IDX(hi) = ia;\n", "", QSA, HEAD),
    "sort_step_without_a_barrier": (
        "shader", "        }\n      }\n      barrier();\n    }\n  }\n", "        }\n      }\n    }\n  }\n", QSA, HEAD),
    "scan_without_a_barrier": (
        "shader", "    s_scan[from + tid] = sum;\n    barrier();\n", "    s_scan[from + tid] = sum;\n", QSA, "out of bounds for type"),
    "ties_of_earlier_tiles_ignored": (
        "shader", "uint e = state.values[row_state + 4u + tile] + exclusive_scan(tid, equal);",
        "uint e = exclusive_scan(tid, equal);", ("equal", 1, 8193, 512, 0, 0, 0), HEAD),
    "pick_slots_past_the_end": ("shader", "    if (slot < k) {\n", "    if (slot <= k) {\n", QSA, OUTSIDE),
    "picked_position_kept": ("shader", "    } else if (i >= k) {\n", "    }\n    if (i >= k) {\n", QSA, ONCE),
    "workgroup_memory_over_the_limit_checked": (
        "host", "(2048u + 512u + 2u) * 4u", "(2048u + 512u) * 4u", (*SMALL, 1, 256, 256, 10240),
        "more workgroup memory than the device has"),
    "workgroup_memory_too_small": ("shader", "shared uint s_scan[512];", "shared uint s_scan[511];", QSA, "out of bounds for type"),
}


@pytest.fixture(scope="module")
def broken(tmp_path_factory):
    """What each planted fault is reported as. Built side by side."""
    root = tmp_path_factory.mktemp("faults")

    def one(item):
        name, (where, old, new, case, _) = item
        text = PRIMITIVES if where == "host" else SHADER
        assert old in text, f"control is stale: {old!r} not found"
        program = build(root / name, **{"primitives" if where == "host" else "glsl": text.replace(old, new)})
        return name, reports(program, [case])

    with ThreadPoolExecutor() as pool:
        return dict(pool.map(one, FAULTS.items()))


@pytest.mark.parametrize("name", FAULTS)
def test_a_planted_fault_is_reported(broken, shipped, name):
    *_, case, expected = FAULTS[name]
    assert reports(shipped, [case[:7]]) == ["ok"]
    assert broken[name] != ["ok"] and expected in broken[name][-1], broken[name]
