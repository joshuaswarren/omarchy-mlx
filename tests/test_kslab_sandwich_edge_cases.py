"""EXL3 K-slabs and the fused sandwich RMSNorm at their edges, run on the CPU.

CI cannot run the K-slab shader: it needs 32-lane subgroups, and llvmpipe runs at most 16 lanes. The
device test uses dense inputs that start at element 0. Here the shipped shaders run on the CPU
(shader_on_cpu/), driven by the push constant and dispatch code cut out of primitives.cpp, over:

- views that start at any element, with other numbers on both sides;
- short last slabs, odd rates and every row count;
- lm_head shapes above 600 MiB, where each dispatch must stay inside its own 512 MiB;
- sandwich rows that end anywhere in the 1024-element walk, more rows than workgroups, and inputs with
  infinities, NaNs, zeros and overflow.

An access outside the bound array, an element written twice or never, and a barrier that not every
invocation reaches are failures too. Needs Python and a C++ compiler on Linux. No MLX build, no GPU.
"""

import re
import shutil
import subprocess
import sys
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OMARCHY = ROOT / "overlay/mlx/backend/omarchy"
CPU = ROOT / "tests/shader_on_cpu"
MIB = 1 << 20

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("c++") is None, reason="requires Linux and a C++ compiler"
)


def between(text, start, end):
    """The text from start through end. Both must be there, or the source moved."""
    assert start in text, f"source moved: {start!r} not found"
    tail = text[text.index(start) :]
    assert end in tail, f"source moved: {end!r} not found after {start!r}"
    return tail[: tail.index(end) + len(end)]


def block(text, head):
    """The statement that starts with head, through the brace that closes it."""
    assert text.count(head) == 1, f"source moved: {head!r} found {text.count(head)} times"
    start = text.index(head)
    depth = 0
    for i in range(text.index("{", start), len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return text[start : i + 1]
    raise AssertionError(f"unbalanced braces after {head!r}")


def as_cxx(glsl):
    """A shader as C++ for glsl_on_cpu.h. The arithmetic and the indexing stay as they are."""
    glsl = re.sub(r"//[^\n]*", "", glsl)
    glsl = re.sub(r"^#(version|extension)[^\n]*$", "", glsl, flags=re.MULTILINE)
    glsl, sizes = re.subn(
        r"layout\(local_size_x = (\d+)\) in;",
        r"static_assert(::cpu::kLanes == \1);\nstatic ::cpu::Shader shader;", glsl,
    )
    assert sizes == 1, "one workgroup size expected"

    def buffer(match):
        slot = re.search(r"\bbinding = (\d+)", match[1])[1]
        element, member, instance = match[2], match[3], match[4]
        name = f"{instance}.{member}" if instance else member
        field = f'::cpu::Buffer<{element}> {member}{{shader, {slot}, "{name}"}};'
        return f"static struct {{ {field} }} {instance};" if instance else f"static {field}"

    glsl = re.sub(
        r"layout\(([^)]*)\)\s*(?:readonly |writeonly )?buffer \w+ \{\s*(\w+) (\w+)\[\];\s*\}\s*(\w*);",
        buffer, glsl,
    )
    glsl = glsl.replace("layout(push_constant) uniform Params {", "static struct Params {")
    assert "layout(" not in glsl, "a declaration that this translation does not know"
    glsl = re.sub(
        r"\bshared float (\w+)([^;]*);",
        r"static float \1\2; static const bool \1_shared = shader.share(&\1, sizeof(\1));", glsl,
    )
    glsl = re.sub(r"\b(float|uint) (\w+)\[4\] =", r"std::array<\1, 4> \2 =", glsl)
    glsl = re.sub(r"\b(float|uint)\[4\]\(([^()]*)\)", r"std::array<\1, 4>{\2}", glsl)
    glsl = re.sub(r"\binout float ", "float& ", glsl)
    glsl = re.sub(r"\bprecise ", "", glsl)  # the build never contracts
    glsl = glsl.replace("void main()", "static void shader_main()")
    return glsl + "\nstatic const bool defined = shader.define(&params, sizeof(params), shader_main);\n"


def shader(name):
    return (OMARCHY / "shaders" / name).read_text(encoding="utf-8")


def sources():
    """The pieces of the backend that the CPU driver is built from."""
    primitives = (OMARCHY / "primitives.cpp").read_text(encoding="utf-8")
    gemv = block(primitives, "void Exl3GemvMr::eval_gpu(")
    norm = block(primitives, "void RMSNormSandwich::eval_gpu(")
    patch = (ROOT / "patches/mlx-fast-exl3-decode.patch").read_text(encoding="utf-8")
    added = "\n".join(line[1:] for line in patch.splitlines() if line.startswith("+"))
    decoder = between(added, "constexpr uint32_t exl3_mcg_mult", "} // namespace")
    return {
        "exl3_gemv_mr": shader("exl3_gemv_mr.comp"),
        "rms_norm_sandwich": shader("rms_norm_sandwich.comp"),
        "reduce_row": shader("reduce_row.comp"),
        "bf16_store": block(shader("cast.comp"), "uint16_t bf16_store(float value) {"),
        "exl3_reference": decoder.removesuffix("} // namespace"),
        "compute_params": block((OMARCHY / "compute.h").read_text(encoding="utf-8"), "struct ComputeParams {") + ";",
        "gemv_geometry": between(gemv, "uint32_t packed_n = checked_u32(", "(in_features_) / 128, tag, out);"),
        "gemv_params": between(
            gemv, "omarchy::ComputeParams params;", 'omarchy::unsupported(tag + " trellis byte offset", out);\n  }'
        ),
        "gemv_slabs": block(gemv, "if (in_split == 1 && kslab.slabs > 1) {"),
        "gemv_single": block(gemv, "if (in_split == 1) {\n    std::array<omarchy::ComputeBinding, 5>"),
        "sandwich_dispatch": between(
            norm, "auto float_bits = [](float value) {", "omarchy::kMaxComputeGroupCountX));"
        ),
    }


class Driver:
    def __init__(self, directory, pieces):
        directory.mkdir(parents=True, exist_ok=True)
        for name, text in pieces.items():
            glsl = name in ("exl3_gemv_mr", "rms_norm_sandwich", "reduce_row")
            (directory / f"{name}.inc").write_text(as_cxx(text) if glsl else text, encoding="utf-8")
        self.program = directory / "edge_cases"
        built = subprocess.run(
            ["c++", "-std=c++20", "-O1", "-ffp-contract=off", "-I", directory, "-I", CPU, "-I", ROOT / "overlay",
             CPU / "edge_cases.cpp", "-o", self.program],
            capture_output=True, text=True, check=False,
        )
        assert built.returncode == 0, built.stderr

    def __call__(self, cases):
        """One line of output for each case."""
        ran = subprocess.run(
            [self.program], input="\n".join(cases) + "\n", capture_output=True, text=True, check=False, timeout=600
        )
        lines = ran.stdout.splitlines()
        assert ran.returncode == 0 and len(lines) == len(cases), f"{ran.returncode} after {lines[-1:]}: {ran.stderr}"
        return lines


@pytest.fixture(scope="module")
def shipped(tmp_path_factory):
    return Driver(tmp_path_factory.mktemp("shipped"), sources())


# --- EXL3 GEMV ---

# (input blocks, output blocks, rows, bits, window), blocks of 128. All row counts and rates.
SHAPES = [
    (2, 1, 1, 1, 16), (3, 2, 2, 2, 8), (5, 1, 3, 3, 15), (7, 2, 4, 4, 10),
    (4, 3, 1, 5, 15), (9, 1, 2, 6, 15), (5, 2, 4, 7, 13), (3, 1, 3, 8, 15),
]
# First element of trellis, suh, svh, x and output. A trellis word holds two elements, so its start is
# even; suh and svh start on either half of a word.
STARTS = [(0, 0, 0, 0, 0), (2, 1, 0, 1, 3), (6, 0, 1, 5, 1), (258, 3, 3, 128, 0)]


def gemv(shape, start):
    in_blocks, out_blocks, rows, bits, window = shape
    return " ".join(map(str, (in_blocks * 128, out_blocks * 128, rows, bits, window, *start)))


def gemv_problems(driver, shapes=SHAPES, starts=STARTS):
    """Runs that differ from the single pass over arrays that start at element 0."""
    runs = [(shape, start, slab) for shape, start in product(shapes, starts) for slab in range(shape[0])]
    lines = dict(zip(runs, driver([f"gemv {slab} {gemv(shape, start)}" for shape, start, slab in runs]), strict=True))
    problems = []
    for (shape, start, slab), line in lines.items():
        dispatches = -(-shape[0] // slab) if slab else 1
        output = lines[shape, starts[0], 0].split()[1]
        if line != f"{dispatches} {output} 0":  # no faults, and no element written twice or never
            problems.append(f"{shape} from {start} in slabs of {slab}: {line}, not {dispatches} {output} 0")
    return problems


@pytest.mark.parametrize("kernel", ["Exl3GemvMrF32", "Exl3GemvMrKslabF32"])
def test_the_gemv_kernels_are_pinned_to_32_lanes(kernel):
    """RADV runs compute shaders 64 lanes wide by default. These index by subgroup and lane."""
    compute = (OMARCHY / "compute.cpp").read_text(encoding="utf-8")
    table = block(compute, "uint32_t kernel_subgroup32_workgroup(ComputeKernel kernel) {")
    after = table.partition(f"case ComputeKernel::{kernel}:")[2]
    assert re.search(r"return (\d+)u;", after)[1] == "256"


def test_single_pass_matches_the_cpu_decoder(shipped):
    """The run on the CPU computes x @ W: all other checks compare it with itself."""
    errors = shipped([f"reference {gemv(shape, start)}" for shape in SHAPES for start in STARTS[:2]])
    assert all(float(error) < 1e-5 for error in errors), errors


def test_kslabs_match_the_single_pass_for_every_split_and_start(shipped):
    assert gemv_problems(shipped) == []


GEMV_FAULTS = {
    # name: (piece, old, new)
    "suh_half": ("exl3_gemv_mr", "uint w = g_suh[i >> 1];\n  return (i & 1u)", "uint w = g_suh[i >> 1];\n  return (index & 1u)"),
    "x_start": ("exl3_gemv_mr", "uint xoff = params.aux_size;", "uint xoff = 0u;"),
    "trellis_start": ("exl3_gemv_mr", "uint trellis0 = params.lhs_offset / 2u;", "uint trellis0 = params.lhs_offset;"),
    "tile_from_slab": ("exl3_gemv_mr", "((rb * 8u + tk)", "(((rb - params.shape[2]) * 8u + tk)"),
    "shared_accumulators": ("exl3_gemv_mr", "(cb * 256u + warp * 32u + lane)", "(warp * 32u + lane)"),
    "no_block_barrier": ("exl3_gemv_mr", "    }\n    barrier();\n  }\n\n#ifdef", "    }\n  }\n\n#ifdef"),
    "swapped_scales": ("gemv_slabs", "binding(shd),\n        binding(svd)", "binding(svd),\n        binding(shd)"),
    "small_accumulator": ("gemv_slabs", "256, rows, 2}", "128, rows, 2}"),
}


def planted(tmp_path, piece, old, new):
    """A driver built from sources with one fault. old must be there, or the fault tests nothing."""
    pieces = sources()
    assert pieces[piece].count(old) == 1, f"stale fault: {old!r} found {pieces[piece].count(old)} times"
    return Driver(tmp_path / "planted", {**pieces, piece: pieces[piece].replace(old, new)})


@pytest.mark.parametrize("fault", GEMV_FAULTS)
def test_the_kslab_check_sees_a_planted_fault(tmp_path, fault):
    assert gemv_problems(planted(tmp_path, *GEMV_FAULTS[fault]), SHAPES[1:3], STARTS[:3])


def test_a_trellis_that_starts_inside_a_word_is_refused(shipped):
    cases = [f"gemv {slab} {gemv(SHAPES[1], (start, 0, 0, 0, 0))}" for slab in (0, 1) for start in (1, 3)]
    assert shipped(cases) == ["refused: Exl3GemvMr trellis byte offset"] * len(cases)


# (input features, output features, bits, slabs): the sweep of exllamav3#813, the first size above the
# trigger, a prime number of blocks, and a trellis past 2 GiB.
LM_HEADS = [
    (2560, 245760, 8, 1), (2560, 245888, 8, 2), (2560, 248320, 8, 2), (4096, 248320, 6, 2),
    (4096, 248320, 8, 2), (3968, 248320, 8, 2), (8192, 248320, 8, 4), (12288, 262144, 7, 6),
]


@pytest.mark.parametrize("in_features,out_features,bits,slabs", LM_HEADS)
def test_auto_keeps_each_dispatch_of_an_lm_head_inside_512_mib(shipped, in_features, out_features, bits, slabs):
    [line] = shipped([f"wide {in_features} {out_features} 2 {bits} 15 2 1 1 1 0"])
    size, differing, *spans = line.split()
    size = int(size)
    spans = [tuple(map(int, span.split(":"))) for span in spans]
    assert "|" not in line and differing == "0"
    assert len(spans) == slabs and (slabs > 1) == (size > 600 * MIB)
    # The slabs cover the trellis in order, with no byte read by two of them.
    assert [first for first, _ in spans] == [0, *(last for _, last in spans[:-1])]
    assert spans[-1][1] == size
    if slabs > 1:
        assert max(last - first for first, last in spans) <= 512 * MIB


# --- sandwich RMSNorm ---

# One period of the walk is 1024 elements. Its ends, the ends of its 256-element steps, and widths that
# models use.
WIDTHS = [256, 257, 511, 512, 767, 768, 769, 1023, 1024, 1025, 1279, 1281, 1536, 1793, 2047, 2304, 3584, 6656]


def sandwich(n, rows=3, groups=65535, kind="plain", eps="1e-6", offsets=(1, 1), starts=(0,) * 6):
    return " ".join(map(str, ("sandwich", n, rows, groups, kind, eps, *offsets, *starts)))


def sandwich_cases():
    cases = [sandwich(n, starts=s) for n in WIDTHS for s in ((0,) * 6, (1, 2, 3, 4, 5, 7))]
    cases += [sandwich(n, offsets=o) for n in (256, 1000) for o in ((0, 0), (0, 1), (1, 0), (0.5, -1))]
    # More rows than workgroups: a workgroup takes every groups-th row.
    cases += [sandwich(n, rows=7, groups=g, starts=(3, 0, 1, 0, 1, 0)) for n in (257, 1025) for g in (1, 2, 3, 6, 7)]
    cases += [sandwich(n, rows=6, kind=k, eps=e) for n in (256, 1027) for k in ("zero", "special", "huge", "tiny")
              for e in ("1e-6", "0")]
    cases.append(sandwich(16384, rows=2))
    return cases


def sandwich_problems(driver, cases):
    problems = []
    for case, line in zip(cases, driver(cases), strict=True):
        r_differs, out_differs, nans, bad_writes, *faults = line.split()
        # An infinity or a NaN in a row, and a zero row without an eps, must reach the output as NaN.
        nan_expected = "special" in case or " zero 0 " in case
        if [r_differs, out_differs, bad_writes, *faults] != ["0"] * 3 or (nans != "0") != nan_expected:
            problems.append(f"{case}: {line}")
    return problems


def test_sandwich_matches_the_separate_operations(shipped):
    assert sandwich_problems(shipped, sandwich_cases()) == []


SANDWICH_FAULTS = {
    "residual_start": ("rms_norm_sandwich", "res_base = params.rhs_offset + row", "res_base = params.lhs_offset + row"),
    "pre_weight_start": ("rms_norm_sandwich", "w_pre.values[params.matrix_k + k]", "w_pre.values[k]"),
    "swapped_weights": ("sandwich_dispatch", "binding(post_w),\n      binding(pre_w)", "binding(pre_w),\n      binding(post_w)"),
    "row_stride": ("rms_norm_sandwich", "row += gl_NumWorkGroups.x", "row += 1u"),
    "no_scale_barrier": ("rms_norm_sandwich", "    s_inv_rms = inversesqrt(shifted);\n  }\n  barrier();", "    s_inv_rms = inversesqrt(shifted);\n  }"),
    "round_ties_up": ("rms_norm_sandwich", "(bits + 0x7fffu + ((bits >> 16) & 1u))", "(bits + 0x8000u)"),
}


@pytest.mark.parametrize("fault", SANDWICH_FAULTS)
def test_the_sandwich_check_sees_a_planted_fault(tmp_path, fault):
    cases = [
        sandwich(257, starts=(1, 2, 3, 4, 5, 7)),
        sandwich(1025, starts=(1, 2, 3, 4, 5, 7)),
        sandwich(257, rows=7, groups=3),
        sandwich(2304),
    ]
    assert sandwich_problems(planted(tmp_path, *SANDWICH_FAULTS[fault]), cases)
