"""Source contracts of the prefill and decode kernels that no GPU-free gate held before.

The bit-exact device tests of these kernels need 32-lane subgroups or an Apple GPU, so CI skips
them. The mistakes checked here still build, and most of them still return the right numbers:

- a kernel value wired to another variant's SPIR-V, or built with another variant's flags;
- a workgroup size in the subgroup table that is not the size the shader is built with;
- a K-slab dispatch loop and a shader that disagree about ranges or flags;
- a sandwich RMSNorm that adds in another order than reduce_row.comp, which it replaces;
- a prefill matmul, split because its output is too large for one binding, that reads the wrong
  activation rows after the first piece.

Every check also runs on a broken copy of the source. Needs Python, and a C++ compiler for the last
three groups. No MLX build, no Vulkan, no GPU.
"""

import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OMARCHY = ROOT / "overlay/mlx/backend/omarchy"
CPP = (OMARCHY / "compute.cpp").read_text(encoding="utf-8")
CMAKE = (OMARCHY / "CMakeLists.txt").read_text(encoding="utf-8")
PRIMITIVES = (OMARCHY / "primitives.cpp").read_text(encoding="utf-8")
KSLAB_SHADER = (OMARCHY / "shaders/exl3_gemv_mr.comp").read_text(encoding="utf-8")
SANDWICH_SHADER = (OMARCHY / "shaders/rms_norm_sandwich.comp").read_text(encoding="utf-8")
REDUCE_SHADER = (OMARCHY / "shaders/reduce_row.comp").read_text(encoding="utf-8")
COOPMAT_SHADER = (OMARCHY / "shaders/qmm_coopmat.comp").read_text(encoding="utf-8")
COOPMAT_Q236_SHADER = (OMARCHY / "shaders/qmm_coopmat_q236.comp").read_text(encoding="utf-8")
COOPMAT_F16C8_SHADER = (OMARCHY / "shaders/qmm_coopmat_f16c8.comp").read_text(encoding="utf-8")

_spec = importlib.util.spec_from_file_location(
    "check_compute_kernel_wiring", ROOT / "scripts/check_compute_kernel_wiring.py"
)
wiring = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wiring)

needs_cxx = pytest.mark.skipif(shutil.which("c++") is None, reason="requires a C++ compiler")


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


def edit(text, old, new):
    """A broken copy of the source. old must be there, or the control tests nothing."""
    assert old in text, f"control is stale: {old!r} not found"
    return text.replace(old, new)


def run_cxx(tmp_path, source):
    (tmp_path / "probe.cpp").write_text(source, encoding="utf-8")
    built = subprocess.run(
        ["c++", "-std=c++20", "-O1", f"-I{ROOT / 'overlay'}", "probe.cpp", "-o", "probe"],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert built.returncode == 0, built.stderr
    return subprocess.run(
        ["./probe"], cwd=tmp_path, capture_output=True, text=True, check=True, timeout=120
    ).stdout


# --- kernel value -> SPIR-V blob -> build flags -> subgroup table ---


def build_flags(cmake):
    """Target name -> (shader source, {define: value})."""
    out = {}
    for name, args in wiring.parse_shader_targets(cmake).items():
        source, *flags = args.split()
        out[name] = (
            source,
            dict((f.removeprefix("-D").split("=", 1) + ["1"])[:2] for f in flags),
        )
    return out


def subgroup_table(cpp):
    """Kernel value -> lanes, from kernel_subgroup32_workgroup()."""
    body = block(cpp, "uint32_t kernel_subgroup32_workgroup(ComputeKernel kernel) {")
    table, labels = {}, []
    for label, lanes in re.findall(r"case ComputeKernel::(\w+):|return (\d+)u;", body):
        if label:
            labels.append(label)
        else:
            table.update(dict.fromkeys(labels, int(lanes)))
            labels = []
    return table


# These four run 128 lanes and the table says 256. The table only decides whether the device may pin
# 32-lane subgroups, so a number that is too high can refuse a device but never run a kernel wrong.
OVERSTATED = {f"QmmVecQ4WordSubgroupBatch{n}{w}F32" for n in (4, 8) for w in ("", "W1")}


def lane_problems(cpp, cmake):
    """qmm_vec builds whose workgroup (qmm_vec.comp local_size_x) is not the one in the table."""
    covered, _ = wiring.parse_switch(cpp)
    flags, table = build_flags(cmake), subgroup_table(cpp)
    problems, checked = [], 0
    for kernel, target in covered.items():
        source, defines = flags[target]
        if source != "shaders/qmm_vec.comp" or "USE_SUBGROUP" not in defines:
            continue
        if defines.get("QMM_LANES", "32") != "32":
            continue  # 16-lane builds have their own pin
        checked += 1
        lanes = 32 * int(defines.get("SLOTS_PER_GROUP", "8"))
        listed = table.get(kernel, 0)
        if listed != lanes and not (kernel in OVERSTATED and listed > lanes):
            problems.append(f"{kernel}: built with {lanes} lanes, table says {listed}")
    assert checked > 100, f"only {checked} qmm_vec builds found"
    return problems


def test_subgroup_table_holds_the_built_workgroup_size():
    assert lane_problems(CPP, CMAKE) == []


def test_subgroup_table_check_sees_a_missing_and_a_wrong_row():
    row = "    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD4096Midsb:\n"
    table = block(CPP, "uint32_t kernel_subgroup32_workgroup(ComputeKernel kernel) {")
    assert lane_problems(CPP.replace(table, edit(table, row, "")), CMAKE) == [
        "QmmVecQ4ResNormVec4BF16R2S32W2FastD4096Midsb: built with 1024 lanes, table says 0"
    ]
    target = "qmm_vec_q4_resnorm_bf16_r2s19w2_vec "
    line = between(CMAKE, f"omarchy_shader({target}", ")")
    wider = CMAKE.replace(line, edit(line, "SLOTS_PER_GROUP=19", "SLOTS_PER_GROUP=20"))
    assert lane_problems(CPP, wider) == [
        "QmmVecQ4ResNormBF16R2S19W2Vec: built with 640 lanes, table says 608"
    ]


def flat(name):
    return name.replace("_", "").lower()


def resnorm_problems(cpp, cmake):
    """Q4 GEMV + RMSNorm kernels whose name, blob and build flags do not say the same thing."""
    covered, _ = wiring.parse_switch(cpp)
    flags = build_flags(cmake)
    problems, checked = [], 0
    for kernel, target in covered.items():
        if not re.match(r"QmmVec\w*ResNorm", kernel):
            continue
        checked += 1
        if flat(kernel) != flat(target):
            problems.append(f"{kernel}: runs {target}")
            continue
        _, have = flags[target]
        want = {"QMM_VEC_RESNORM"}
        for token, define in (
            ("W2", "QMM_W2"),
            ("Vec4", "QMM_RESNORM_VEC4"),
            ("W2Vec", "QMM_RESNORM_VEC"),
            ("Fast", "QMM_FAST_ONLY"),
            ("Midsb", "QMM_Q4_MIDSB"),
            ("Outgate", "QMM_VEC_OUTGATE"),
        ):
            if token in kernel:
                want.add(define)
        if re.search(r"P\d$", kernel):
            want.add("QMM_W2_PIPE")
        width = re.search(r"D(\d+)", kernel)
        if width:
            want.add(f"QMM_RESNORM_D{width[1]}")
        problems += [f"{kernel}: built without {d}" for d in sorted(want - set(have))]
        # A flag that picks another variant, on a kernel that does not name it.
        widths = {d for d in have if re.fullmatch(r"QMM_RESNORM_D\d+", d)}
        extra = widths | ({"QMM_W2_PIPE", "QMM_FAST_ONLY", "QMM_RESNORM_VEC4"} & set(have))
        problems += [f"{kernel}: built with {d}" for d in sorted(extra - want)]
        geometry = re.search(r"R(\d+)S(\d+)", kernel)
        built = (have["ROWS_PER_SLOT"], have["SLOTS_PER_GROUP"])
        if geometry and geometry.groups() != built:
            problems.append(f"{kernel}: built as R{built[0]}S{built[1]}")
    assert checked >= 26, f"only {checked} resnorm kernels found"
    return problems


def test_resnorm_kernels_run_the_variant_they_name():
    assert resnorm_problems(CPP, CMAKE) == []


def test_resnorm_check_sees_a_swapped_blob_and_a_wrong_width():
    slow, fast = (
        between(CPP, f"case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD{w}:\n      return", ";")
        for w in ("2048", "4096")
    )
    swapped = CPP.replace(fast, edit(fast, "_d4096", "_d2048"))
    assert swapped != CPP and slow in swapped
    assert resnorm_problems(swapped, CMAKE) == [
        "QmmVecQ4ResNormVec4BF16R2S32W2FastD4096: runs qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d2048"
    ]
    line = between(CMAKE, "omarchy_shader(qmm_vec_q4_resnorm_vec4_bf16_r2s16w2_fast_d4096 ", ")")
    wrong = CMAKE.replace(line, edit(line, "QMM_RESNORM_D4096", "QMM_RESNORM_D2048"))
    assert resnorm_problems(CPP, wrong) == [
        "QmmVecQ4ResNormVec4BF16R2S16W2FastD4096: built without QMM_RESNORM_D4096",
        "QmmVecQ4ResNormVec4BF16R2S16W2FastD4096: built with QMM_RESNORM_D2048",
    ]


# A twin is a second build of a kernel with one more flag and the same output bits: K-slabs of the
# EXL3 GEMV, load-ahead prefill tiles, prefill attention that reads K and V with plain indexing.
TWINS = {
    "Kslab": ("_kslab", "EXL3_KSLAB"),
    "Ahead": ("_ahead", "A_AHEAD"),
    "Early": ("_early", "EARLY_LOADS"),
    "PlainKv": ("_plainkv", "PLAIN_KV"),
}


def twin_problems(cpp, cmake):
    covered, _ = wiring.parse_switch(cpp)
    flags = build_flags(cmake)
    problems, seen = [], set()
    for kernel, target in covered.items():
        for word, (suffix, define) in TWINS.items():
            if define not in flags[target][1] and word not in kernel:
                continue
            seen.add(word)
            base = covered.get(kernel.replace(word, ""))
            if word not in kernel or base is None or target.replace(suffix, "") != base:
                problems.append(f"{kernel}: runs {target}, its plain kernel runs {base}")
                continue
            source, defines = flags[base]
            if flags[target] != (source, {**defines, define: "1"}) or define in defines:
                problems.append(f"{target}: is not {base} plus {define}")
    return problems, seen


def test_twin_kernels_are_the_plain_build_plus_one_flag():
    problems, seen = twin_problems(CPP, CMAKE)
    assert problems == []
    assert {"Kslab", "PlainKv"} <= seen


def _tree(rows, targets):
    """The smallest sources with these (kernel, blob) rows and (target, flags) builds."""
    cases = "".join(f"case ComputeKernel::{k}: return {{{t}, {t}_size}};\n" for k, t in rows)
    return (
        "ShaderBytes shader_bytes(ComputeKernel kernel) {\nswitch (kernel) {\n" + cases + "}\n}\n",
        "".join(f"omarchy_shader({t} shaders/tile.comp {flags})\n" for t, flags in targets),
    )


@pytest.mark.parametrize("word,suffix,define", [(w, *v) for w, v in TWINS.items()])
def test_twin_check_sees_each_way_to_wire_one_wrong(word, suffix, define):
    rows = [("Tile", "tile"), (f"Tile{word}", f"tile{suffix}"), ("Tail", "tail"), (f"Tail{word}", f"tail{suffix}")]
    plain, tail = "${_BASE} -DROWS=8", "${_BASE} -DROWS=8 -DTAIL=1"
    targets = [
        ("tile", plain), (f"tile{suffix}", f"{plain} -D{define}=1"),
        ("tail", tail), (f"tail{suffix}", f"{tail} -D{define}=1"),
    ]
    assert twin_problems(*_tree(rows, targets)) == ([], {word})

    crossed = [rows[0], (rows[1][0], rows[3][1]), rows[2], (rows[3][0], rows[1][1])]
    assert len(twin_problems(*_tree(crossed, targets))[0]) == 2
    unflagged = [targets[0], (targets[1][0], plain), *targets[2:]]
    assert twin_problems(*_tree(rows, unflagged))[0] == [f"tile{suffix}: is not tile plus {define}"]
    retuned = [*targets[:3], (targets[3][0], f"{plain} -D{define}=1")]
    assert twin_problems(*_tree(rows, retuned))[0] == [f"tail{suffix}: is not tail plus {define}"]


# --- K-slabs: the host's dispatch loop against the flags the shader reads ---

KSLAB_LOOP = "for (uint32_t slab = 0; slab < kslab.slabs; ++slab) {"
MIB = 1 << 20
# (MLX_OMARCHY_EXL3_KSLAB_MB, input blocks, trellis bytes): below, at and above the 600 MiB trigger,
# uneven splits, and a slab size smaller than one input block.
KSLAB_CASES = [
    (env, blocks, size)
    for env in ("auto", "1", "64", "511", "512")
    for blocks in (1, 2, 3, 7, 20, 40, 97)
    for size in (MIB, 600 * MIB, 600 * MIB + 2, 909 * MIB, 1213 * MIB + 6, 3001 * MIB)
]


def kslab_dispatches(tmp_path, loop):
    """Run the planner and the dispatch loop of Exl3GemvMr::eval_gpu for every case."""
    cases = ", ".join(f'{{"{env}", {blocks}u, {size}ull}}' for env, blocks, size in KSLAB_CASES)
    out = run_cxx(tmp_path, """
#include <algorithm>
#include <cstdio>
#include "mlx/backend/omarchy/exl3_kslab.h"
namespace omarchy {
using namespace mlx::core::omarchy;
enum class ComputeKernel { Exl3GemvMrKslabF32 };
}
struct Params { uint32_t shape[4]; uint32_t flags; };
struct Encoder {
  void dispatch_compute(omarchy::ComputeKernel, int, const Params& p, uint32_t) {
    std::printf(" %u:%u:%u", p.shape[2], p.shape[3], p.flags);
  }
};
struct Case { const char* env; uint32_t in_blocks; size_t bytes; };
int main() {
  for (auto [env, in_blocks, bytes] : {""" + cases.replace("{", "Case{") + """}) {
    auto kslab = omarchy::exl3_kslab_plan_from_env(env, bytes, in_blocks);
    std::printf("%u", kslab.slabs);
    if (kslab.slabs > 1) {
      Params params{};
      Encoder encoder;
      int sbindings = 0;
      uint32_t n_blocks = 1;
      """ + loop + """
    }
    std::puts("");
  }
}
""").splitlines()
    assert len(out) == len(KSLAB_CASES)
    return [
        (int(slabs), [tuple(map(int, d.split(":"))) for d in rest])
        for slabs, *rest in map(str.split, out)
    ]


def kslab_flags(shader):
    """The flag bits exl3_gemv_mr.comp resumes on, and stores and stops on."""
    code = re.sub(r"\s+", " ", re.sub(r"//[^\n]*", "", shader))
    assert "for (uint rb = params.shape[2]; rb < params.shape[3]; ++rb) {" in code
    resume = re.search(
        r"if \(\(params\.flags & (\d+)u\) != 0u\) \{ for \([^{]*\{ acc0\[m\] = g_acc\[", code
    )
    store = re.search(
        r"if \(\(params\.flags & (\d+)u\) != 0u\) \{ for \([^{]*\{ g_acc\[[^}]*\} return; \}", code
    )
    assert resume and store, "source moved: K-slab accumulator load or store not found"
    return int(resume[1]), int(store[1])


def kslab_problems(plans, resume, store):
    """Follow each chain as the shader does: which input blocks end up in the output, in order."""
    problems = []
    for (env, blocks, size), (slabs, chain) in zip(KSLAB_CASES, plans, strict=True):
        what = f"{env} {blocks} blocks {size} bytes"
        if slabs == 1:
            if chain:
                problems.append(f"{what}: single pass dispatched slabs")
            continue
        stored = output = None
        for first, last, flags in chain:
            summed = (stored if flags & resume else []) + list(range(first, last))
            if first >= last:
                problems.append(f"{what}: empty slab at {first}")
            if flags & store:
                stored = summed
            elif output is None:
                output = summed
            else:
                problems.append(f"{what}: output written twice")
        if len(chain) != slabs or output != list(range(blocks)):
            problems.append(f"{what}: output does not sum every input block once, in order")
        limit = (512 if env == "auto" else int(env)) * MIB
        block_bytes = -(-size // blocks)
        widest = max(last - first for first, last, _ in chain)
        if widest > max(1, limit // block_bytes):
            problems.append(f"{what}: a slab of {widest} blocks is over the {env} limit")
    return problems


@needs_cxx
def test_kslab_dispatch_chain_sums_every_input_block_once_in_order(tmp_path):
    plans = kslab_dispatches(tmp_path, block(PRIMITIVES, KSLAB_LOOP))
    assert kslab_problems(plans, *kslab_flags(KSLAB_SHADER)) == []
    slabbed = [slabs > 1 for slabs, _ in plans]
    limits = [600 if env == "auto" else int(env) for env, _, _ in KSLAB_CASES]
    assert slabbed == [
        blocks > 1 and size > limit * MIB
        for (_, blocks, size), limit in zip(KSLAB_CASES, limits, strict=True)
    ]


@needs_cxx
@pytest.mark.parametrize(
    "old,new",
    [
        ("(slab > 0 ? 1u : 0u)", "0u"),
        ("(slab + 1 < kslab.slabs ? 2u : 0u)", "2u"),
        ("std::min(in_blocks, params.shape[2] + kslab.blocks_per_slab)", "params.shape[2] + kslab.blocks_per_slab"),
        ("params.shape[2] = slab * kslab.blocks_per_slab", "params.shape[2] = 0"),
    ],
    ids=["never_resumes", "never_finishes", "past_the_end", "restarts"],
)
def test_kslab_check_sees_a_broken_dispatch_loop(tmp_path, old, new):
    plans = kslab_dispatches(tmp_path, edit(block(PRIMITIVES, KSLAB_LOOP), old, new))
    assert kslab_problems(plans, *kslab_flags(KSLAB_SHADER))


@needs_cxx
def test_kslab_check_sees_swapped_shader_flags(tmp_path):
    plans = kslab_dispatches(tmp_path, block(PRIMITIVES, KSLAB_LOOP))
    resume, store = kslab_flags(KSLAB_SHADER)
    assert (resume, store) == (1, 2)
    broken = KSLAB_SHADER.replace("flags & 1u", "flags & 4u").replace("flags & 2u", "flags & 1u")
    assert kslab_problems(plans, *kslab_flags(broken))


# --- sandwich RMSNorm: the order of additions against reduce_row.comp ---


def as_cxx(glsl):
    """The accumulator walk of a shader as C++, with float replaced by a record of the additions."""
    glsl = re.sub(r"float a\[4\] = float\[4\]\([^)]*\);", "std::array<Sum, 4> a{};", glsl)
    glsl = re.sub(r"\ba = float\[4\]\([^)]*\);", "a = {};", glsl)
    return re.sub(r"\b(float|uint16_t)\b", "Sum", glsl)


def walk_mismatches(tmp_path, sandwich, reduce_row):
    """Lanes and row lengths where a sum of the sandwich kernel is not reduce_row's sum."""
    walks = as_cxx(between(sandwich, "float a[4] =", "params.beta);"))
    reference = as_cxx(
        between(reduce_row, "float a0 = init_value(op);", "float acc = combine(combine(combine(a0, a1, op), a2, op), a3, op);")
    )
    out = run_cxx(tmp_path, """
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>
using uint = uint32_t;
// What was added, in which order and grouping. Zero is the empty sum.
struct Sum { uint64_t id = 0; };
static Sum add_exact(Sum a, Sum b) {
  if (a.id == 0) return b;
  if (b.id == 0) return a;
  uint64_t h = (a.id ^ (a.id >> 29)) * 0xbf58476d1ce4e5b9ull + b.id;
  h = (h ^ (h >> 32)) * 0x94d049bb133111ebull;
  return Sum{(h ^ (h >> 31)) | 1ull};
}
static Sum combine(Sum a, Sum b, uint) { return add_exact(a, b); }
static Sum init_value(uint) { return {}; }
static Sum square(Sum v) { return v; }
static Sum bf16_load(Sum v) { return v; }
static Sum bf16_store(Sum v) { return v; }
static Sum LOAD_VALUE(Sum v) { return v; }
static Sum scale_value(Sum x, Sum, Sum, uint, bool) { return x; }
struct Row { Sum* values; };
struct { uint aux_offset = 0; uint shape[4] = {}; Sum alpha, beta; } params;
static std::vector<Sum> published;
static void publish_inv_rms(uint, Sum acc, Sum) { published.push_back(acc); }

static void sandwich(uint tid, uint n, Row h_data, Row residual_data, Row w_post, Row r_out) {
  const uint h_base = 0, res_base = 0, r_base = 0;
  const bool post_off = false;
  Sum s_inv_rms;
""" + walks + """
}
static Sum reduce_row(uint tid, uint n, Row input_data) {
  const uint base = 0, op = 0;
""" + reference + """
  return acc;
}
int main() {
  // A lane's walk repeats every 1024 elements: every length over two periods from the shortest row
  // the kernel takes, then the widths that models use and the longest row.
  std::vector<uint> lengths;
  for (uint n = 256; n < 2304; ++n) lengths.push_back(n);
  for (uint n : {2304u, 2560u, 3072u, 4096u, 5120u, 6144u, 6656u, 16383u, 16384u}) lengths.push_back(n);
  std::vector<Sum> x(16384), none(16384), r(16384);
  for (uint i = 0; i < x.size(); ++i) x[i].id = 2ull * i + 3ull;
  uint first = 0, second = 0, elements = 0;
  for (uint n : lengths) {
    for (Sum& v : r) v = {};
    for (uint tid = 0; tid < 256; ++tid) {
      published.clear();
      sandwich(tid, n, {x.data()}, {none.data()}, {none.data()}, {r.data()});
      const uint64_t want = reduce_row(tid, n, {x.data()}).id;
      first += published.at(0).id != want;
      second += published.at(1).id != want;
    }
    for (uint i = 0; i < n; ++i) elements += r[i].id != x[i].id;
  }
  std::printf("%zu %u %u %u", lengths.size(), first, second, elements);
}
""")
    lengths, first, second, elements = map(int, out.split())
    assert lengths == 2057
    return first, second, elements


def tree(shader):
    """The shared-memory tree over the 256 lanes, with the addition spelled the same way."""
    loop = block(shader, "for (uint stride = 128u; stride > 0u; stride >>= 1u) {")
    return re.sub(r"\s+", " ", loop.replace("add_exact(", "combine(").replace(", op)", ")"))


@needs_cxx
def test_sandwich_norm_adds_in_the_order_of_reduce_row(tmp_path):
    assert walk_mismatches(tmp_path, SANDWICH_SHADER, REDUCE_SHADER) == (0, 0, 0)
    assert tree(SANDWICH_SHADER) == tree(REDUCE_SHADER)


@needs_cxx
@pytest.mark.parametrize(
    "old,new,broken",
    [
        ("i + 768u < n; i += 1024u", "i + 767u < n; i += 1024u", (True, False, False)),
        ("(n - tid - 769u) / 1024u + 1u", "(n - tid - 769u) / 1024u", (False, True, False)),
        ("((k - tid) >> 8u) & 3u", "((k - tid) >> 9u) & 3u", (False, True, False)),
        ("add_exact(add_exact(add_exact(a[0], a[1]), a[2]), a[3])", "add_exact(add_exact(a[0], a[1]), add_exact(a[2], a[3]))", (True, True, False)),
        ("k = tid; k < n; k += 256u) {\n      float y", "k = tid; k + 1u < n; k += 256u) {\n      float y", (False, True, True)),
    ],
    ids=["group_bound", "last_group", "slot", "final_order", "short_walk"],
)
def test_sandwich_check_sees_another_order(tmp_path, old, new, broken):
    counts = walk_mismatches(tmp_path, edit(SANDWICH_SHADER, old, new), REDUCE_SHADER)
    assert tuple(n > 0 for n in counts) == broken


def test_sandwich_check_sees_another_tree():
    flipped = edit(
        SANDWICH_SHADER,
        "add_exact(partial[tid], partial[tid + stride])",
        "add_exact(partial[tid + stride], partial[tid])",
    )
    assert tree(flipped) != tree(REDUCE_SHADER)


# --- prefill matmul split by output rows: each piece must read its own activation rows ---

# (bits, activation layout [0: default, 1: staged BF16, 2: F16C8], batch,
# weights per batch, M, N, K, maxStorageBufferRange). The small limits split
# the output. The last case is all logits of 8192 rows at vocabulary 248320.
SPLIT_CASES = [
    (bits, layout, batch, per_batch, 600, 32, 128, limit)
    for bits, layout in ((2, 0), (3, 0), (4, 0), (6, 0), (8, 0), (4, 1), (8, 1), (4, 2))
    for batch, per_batch in ((1, 0), (3, 0), (3, 1))
    for limit in (64 * 128, 64 * 200, 64 * 333, 2**31 - 1)
] + [(4, 0, 1, 0, 8192, 248320, 2560, 2**31 - 1)]

SPLIT_PROBE = """
#include <cstdio>
#include <cstdlib>
#include <span>
#include <vector>
#include "mlx/backend/omarchy/qmm_out_rows.h"
using uint = uint32_t;
namespace omarchy {
using namespace mlx::core::omarchy;
inline const char* env_str(const char* name) { return std::getenv(name); }
struct ComputeBinding { int buffer; uint64_t offset, range; const void* owner; };
struct ComputeParams {
  uint32_t count, output_size, lhs_offset, output_offset, matrix_m, matrix_n, matrix_k;
  uint32_t shape[4];
};
struct CapabilityReport {
  uint64_t min_storage_buffer_offset_alignment, max_storage_buffer_range;
};
struct Device { CapabilityReport caps; const CapabilityReport& capabilities() const { return caps; } };
struct CommandEncoder { Device dev; Device& device() { return dev; } };
}
struct array { size_t itemsize() const { return 2; } };
@SPLIT@
uint x_slice_f32(const omarchy::ComputeParams& params, uint b) {
#define X_F32
@TILE@
#undef X_F32
  return x_slice;
}
uint x_slice_bf16_words(const omarchy::ComputeParams& params, uint b) {
#define X_BF16
@TILE@
#undef X_BF16
  return x_slice;
}
uint x_slice_q236(const omarchy::ComputeParams& params, uint b) {
  const uint M = params.matrix_m, K = params.matrix_k;
  @Q236@
  return x_slice;
}
uint x_slice_f16c8(const omarchy::ComputeParams& params, uint b) {
  @F16C8@
  return x_slice;
}
int main() {
  const uint64_t cases[][8] = {@CASES@};
  for (const auto& c : cases) {
    const int bits_ = int(c[0]);
    const bool xbf16_staged = c[1] == 1;
    const bool use_cmat8_f16 = c[1] == 2;
    const uint batch = uint(c[2]), own = uint(c[3]), m = uint(c[4]), n = uint(c[5]), k = uint(c[6]);
    omarchy::CommandEncoder encoder{{{16, c[7]}}};
    omarchy::ComputeParams params{m * n, m * n, 0, 0, m, n, k, {batch, own, own, 0}};
    const uint coopmat_rows = 128;
    std::vector<omarchy::ComputeBinding> qmm_bindings{{0, 0, uint64_t(batch) * m * n * 2, nullptr}};
    std::vector<int> writes(size_t(batch) * m, 0);
    int pieces = 0, wrong = 0, not_once = 0;
    dispatch_qmm_out_rows(encoder, array{}, qmm_bindings, params, @ROUTE@
      (void)m_groups;
      ++pieces;
      for (uint b = 0; b < cp.shape[0]; ++b) {
        const uint64_t x0 = xbf16_staged ? 2ull * x_slice_bf16_words(cp, b)
            : use_cmat8_f16 ? x_slice_f16c8(cp, b)
            : bits_ == 4 || bits_ == 8 ? x_slice_f32(cp, b) : x_slice_q236(cp, b);
        const uint64_t out0 = cb.back().offset / 2 + cp.output_offset + uint64_t(b) * cp.matrix_m * n;
        for (uint r = 0; r < cp.matrix_m; ++r) {
          const uint64_t row = out0 / n + r;
          ++writes.at(row);
          wrong += x0 % k != 0 || x0 / k + r != row;
        }
      }
    });
    for (int w : writes) not_once += w != 1;
    std::printf("%d %d %d\\n", pieces, wrong, not_once);
  }
}
"""


def split_rows(tmp_path, primitives):
    """Run the real row split with the shaders' own x offset.

    Per case: (pieces, output rows that read another row's x, output rows not written once).
    """
    split = between(
        primitives, "inline omarchy::ComputeParams qmm_pack_batch_rows(", "template <typename Fire>"
    ) + block(primitives, "\nvoid dispatch_qmm_out_rows(")
    # The bf16 route's dispatch callback, up to its first kernel choice.
    route = between(primitives, "          qmm_bindings,\n          params,\n", "      if (xbf16_staged) {\n")
    route = route[route.index("[&]") : route.rindex("if (xbf16_staged)")]
    tile = between(COOPMAT_SHADER, "  uint x_batch_rows = params.matrix_m * params.matrix_k;\n", "#endif\n")
    q236 = re.search(r"const uint x_slice = [^;]*;", COOPMAT_Q236_SHADER)
    assert q236, "source moved: x_slice of qmm_coopmat_q236.comp not found"
    f16c8 = re.search(r"\buint x_slice = [^;]*;", COOPMAT_F16C8_SHADER)
    assert f16c8, "source moved: x_slice of qmm_coopmat_f16c8.comp not found"
    source = SPLIT_PROBE
    for name, text in {
        "@SPLIT@": split,
        "@TILE@": tile,
        "@Q236@": q236[0],
        "@F16C8@": f16c8[0],
        "@ROUTE@": route,
        "@CASES@": ", ".join("{" + ", ".join(f"{v}ull" for v in case) + "}" for case in SPLIT_CASES),
    }.items():
        source = source.replace(name, text)
    rows = [tuple(map(int, line.split())) for line in run_cxx(tmp_path, source).splitlines()]
    assert len(rows) == len(SPLIT_CASES)
    return rows


def split_problems(rows):
    return [
        f"{case}: {pieces} pieces, {wrong} rows read another row's x, {not_once} rows not written once"
        for case, (pieces, wrong, not_once) in zip(SPLIT_CASES, rows, strict=True)
        if wrong or not_once
    ]


@needs_cxx
def test_split_prefill_matmul_reads_its_own_activation_rows(tmp_path):
    rows = split_rows(tmp_path, PRIMITIVES)
    assert split_problems(rows) == []
    # The cases must cover both: a split, and a dispatch that stays whole.
    assert {pieces for pieces, _, _ in rows} >= {1, 2, 3}


@needs_cxx
@pytest.mark.parametrize(
    ("old", "new", "bits", "layout"),
    [
        ("cp.lhs_offset *= 2u;", "", {4, 8}, 0),
        ("!xbf16_staged && !use_cmat8_f16 && (bits_ == 4 || bits_ == 8)", "!xbf16_staged && !use_cmat8_f16", {2, 3, 6}, 0),
        ("!xbf16_staged && !use_cmat8_f16 && (bits_ == 4 || bits_ == 8)", "!use_cmat8_f16 && (bits_ == 4 || bits_ == 8)", {4, 8}, 1),
        ("!xbf16_staged && !use_cmat8_f16 && (bits_ == 4 || bits_ == 8)", "!xbf16_staged && (bits_ == 4 || bits_ == 8)", {4}, 2),
    ],
    ids=["elements_to_every_tile", "doubled_for_2_3_6_bits", "doubled_for_bf16_x", "doubled_for_f16c8"],
)
def test_split_check_sees_the_wrong_offset_unit(tmp_path, old, new, bits, layout):
    rows = split_rows(tmp_path, edit(PRIMITIVES, old, new))
    # Every split of the affected tiles goes wrong, and nothing else does.
    for case, (pieces, wrong, _) in zip(SPLIT_CASES, rows, strict=True):
        assert (wrong > 0) == (pieces > 1 and case[0] in bits and case[1] == layout), case
