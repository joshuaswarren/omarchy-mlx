"""The compiled Q4 GEMV + RMSNorm, K-slab, sandwich RMSNorm, norm-add and SDPA backward shaders against the host code.

Compiles each kernel with the flags in CMakeLists.txt and compares the SPIR-V with what the host
assumes about it: workgroup size, shared memory, bindings, which buffers it reads and writes, and
which optional device features it needs.
Needs glslc and the SPIR-V tools; no MLX build, no GPU.
"""

import math
import re
import shutil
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
    subgroup_table,
    wiring,
)

pytestmark = pytest.mark.skipif(
    not all(map(shutil.which, ("glslc", "spirv-val", "spirv-dis"))),
    reason="requires glslc, spirv-val and spirv-dis",
)

BLOBS = wiring.parse_switch(CPP)[0]
FLAGS = build_flags(CMAKE)
RESNORM = sorted(k for k in BLOBS if re.match(r"QmmVec\w*ResNorm", k))
# Vulkan guarantees this much shared memory. The route that picks a resnorm kernel does not ask the
# device for its limit, so no build may need more.
GUARANTEED_SHARED_BYTES = 16384


def reflect(asm):
    """Workgroup size, shared bytes, and {binding: access} from spirv-dis --raw-id text."""
    ops = {m[1]: m[2].split() for m in re.finditer(r"^\s*(%\d+) = (.*)$", asm, re.MULTILINE)}

    def constant(ref):
        return int(ops[ref][2])

    def size(ref):
        kind, *args = ops[ref]
        if kind in ("OpTypeInt", "OpTypeFloat"):
            return int(args[0]) // 8
        if kind == "OpTypeBool":
            return 4
        if kind == "OpTypeVector":
            return size(args[0]) * int(args[1])
        if kind == "OpTypeArray":
            return size(args[0]) * constant(args[1])
        assert kind == "OpTypeStruct", kind
        return sum(map(size, args))

    local = re.search(r"LocalSizeId (%\d+) (%\d+) (%\d+)", asm)
    lanes = (
        math.prod(map(constant, local.groups()))
        if local
        else math.prod(map(int, re.search(r"LocalSize (\d+) (\d+) (\d+)", asm).groups()))
    )
    pointee = {name: ops[op[1]][2] for name, op in ops.items() if op[0] == "OpVariable"}
    shared = sum(size(pointee[n]) for n in pointee if ops[n][2] == "Workgroup")
    access = {}
    for name, binding in re.findall(r"OpDecorate (%\d+) Binding (\d+)", asm):
        marks = set(re.findall(rf"OpMemberDecorate {pointee[name]} \d+ (Non\w+able)", asm))
        # The same reading as reflect_binding_access() in compute.cpp.
        access.setdefault(int(binding), set()).add(
            {"NonWritable": "r", "NonReadable": "w"}.get("".join(sorted(marks)), "rw")
        )
    return lanes, shared, {b: "rw" if len(a) > 1 else a.pop() for b, a in access.items()}


def assembly(kernel, tmp_path, text=None):
    source, defines = FLAGS[BLOBS[kernel]]
    path = OMARCHY / source
    if text is not None:
        path = tmp_path / "edited.comp"
        path.write_text(text, encoding="utf-8")
    spv = str(tmp_path / "kernel.spv")
    flags = [f"-D{name}={value}" for name, value in defines.items()]
    for command in (
        ["glslc", "-O", "--target-env=vulkan1.3", *flags, str(path), "-o", spv],
        ["spirv-val", "--target-env", "vulkan1.3", spv],
    ):
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        assert done.returncode == 0, done.stderr
    return subprocess.check_output(["spirv-dis", "--raw-id", spv], text=True)


def compile_kernel(kernel, tmp_path, text=None):
    return reflect(assembly(kernel, tmp_path, text))


def bound_buffers(kernel):
    """Length of the rn_bindings array that the route in primitives.cpp passes to this kernel."""
    if "Token4" in kernel:
        return 28  # kQmmVecMultiBindings + 3
    if "Vec4" in kernel or "Outgate" in kernel:
        return 13
    return 12 if "W2Vec" in kernel else 10


@pytest.mark.parametrize("kernel", RESNORM)
def test_resnorm_build_fits_what_the_route_checks(kernel, tmp_path):
    lanes, shared, access = compile_kernel(kernel, tmp_path)
    assert lanes == subgroup_table(CPP)[kernel]
    assert shared <= GUARANTEED_SHARED_BYTES
    assert max(access) < bound_buffers(kernel)


@pytest.mark.parametrize(
    "kernel", ["FastRmsNormAppleBF16", "FastRmsNormAppleBF16WG128", "FastAddRmsNormAppleBF16"]
)
def test_apple_rmsnorm_barriers(kernel, tmp_path):
    asm = assembly(kernel, tmp_path)
    # The only barrier after the second reduction protects reuse on another row.
    first, second, tail = asm.split("OpGroupNonUniformFAdd")
    assert "OpControlBarrier" not in first
    assert second.count("OpControlBarrier") == 1
    assert tail.count("OpControlBarrier") == 1
    assert "OpBranchConditional" in tail.split("OpControlBarrier")[0]


def test_kslab_accumulators_are_read_and_written(tmp_path):
    """The encoder orders the slabs of a chain only because binding 5 is both read and written."""
    lanes, shared, access = compile_kernel("Exl3GemvMrKslabF32", tmp_path)
    assert access == {0: "r", 1: "r", 2: "r", 3: "r", 4: "w", 5: "rw"}
    single = compile_kernel("Exl3GemvMrF32", tmp_path)
    assert single == (lanes, shared, {b: a for b, a in access.items() if b != 5})
    assert lanes == subgroup_table(CPP)["Exl3GemvMrKslabF32"] == 256
    assert shared <= GUARANTEED_SHARED_BYTES


def sandwich_limits():
    """(lanes, shared bytes, buffers) that RMSNormSandwich::use_fallback asks the device for."""
    gate = block(PRIMITIVES, "bool RMSNormSandwich::use_fallback(Stream s) {")
    return tuple(
        int(re.search(rf"{name} >= (\d+)u", gate)[1])
        for name in (
            r"max_compute_work_group_invocations",
            r"max_compute_shared_memory_size",
            r"binding_limit\(\)",
        )
    )


def test_sandwich_gate_asks_for_what_the_kernel_uses(tmp_path):
    lanes, shared, access = compile_kernel("RmsNormSandwichBF16", tmp_path)
    assert (lanes, shared, len(access)) == sandwich_limits()
    # Binding 4, the residual, is written and read back in one dispatch.
    assert access == {0: "r", 1: "r", 2: "r", 3: "r", 4: "rw", 5: "w"}



@pytest.mark.parametrize(
    "kernel,expected",
    [
        ("NormAddBF16", {0: "r", 1: "r", 2: "w", 3: "r"}),
        ("NormAddNormBF16", {0: "r", 1: "r", 2: "w", 3: "r", 4: "r", 5: "w"}),
    ],
)
def test_norm_add_gate_asks_for_what_the_kernels_use(kernel, expected, tmp_path):
    lanes, shared, access = compile_kernel(kernel, tmp_path)
    assert access == expected
    gate = block(PRIMITIVES, "bool norm_add_fold_enabled(")
    asked = [
        int(re.search(rf"{name} < (\d+)u", gate)[1])
        for name in (
            r"max_compute_work_group_invocations",
            r"max_compute_shared_memory_size",
            r"binding_limit\(\)",
        )
    ]
    assert asked[:2] == [lanes, shared]
    assert asked[2] >= len(access)


# What the host has to ask the device for before it dispatches a kernel with this SPIR-V capability.
# Every Vulkan 1.1 compute device has the two that are left out: Shader and GroupNonUniform.
FEATURES = {
    "Int16": "shader_int16",
    "StorageBuffer16BitAccess": "storage_buffer_16bit_access",
    "GroupNonUniformShuffle": "VK_SUBGROUP_FEATURE_SHUFFLE_BIT",
}


def feature_gates(primitives):
    """Kernel -> the conditions that must all hold before primitives.cpp dispatches it."""
    gemv = block(primitives, "void Exl3GemvMr::eval_gpu(")
    exl3 = [between(gemv, f"const bool {name} = ", ";") for name in ("sg32", "sg32_backed")]
    sandwich = [
        between(block(primitives, "bool RMSNormSandwich::use_fallback(Stream s) {"), "return !(", ";"),
        between(block(primitives, "void RMSNormSandwich::eval_gpu("), "hw.storage_buffer", ";"),
    ]
    norm_add = [
        block(primitives, "bool norm_add_fold_enabled("),
        between(block(primitives, "bool dispatch_norm_add_fold("), "hw.storage_buffer", ";"),
    ]
    gemvs = ("Exl3GemvMrF32", "Exl3GemvMrKslabF32", "Exl3GemvMrKsplitF32", "Exl3GemvMrKsplitReduceF32")
    # The SDPA backward dispatches these without asking for a feature.
    backward = ("SdpaVjpLseF32", "SdpaVjpWindowMaskF32", "SdpaVjpOdoF32", "SdpaVjpDsF32", "SdpaVjpAccumF32")
    return {
        "RmsNormSandwichBF16": sandwich,
        "NormAddBF16": norm_add,
        "NormAddNormBF16": norm_add,
        **{k: exl3 for k in gemvs},
        **{k: [""] for k in backward},
    }


def ungated(kernel, tmp_path, primitives=PRIMITIVES):
    """Capabilities the kernel declares that one of its gates does not ask for."""
    declared = set(re.findall(r"OpCapability (\w+)", assembly(kernel, tmp_path))) - {"Shader", "GroupNonUniform"}
    gates = feature_gates(primitives)[kernel]
    return sorted(c for c in declared if not all(FEATURES.get(c, c) in gate for gate in gates))


@pytest.mark.parametrize("kernel", feature_gates(PRIMITIVES))
def test_gates_ask_for_every_feature_the_kernel_declares(kernel, tmp_path):
    assert ungated(kernel, tmp_path) == []


@pytest.mark.parametrize(
    "kernel,old,missing",
    [
        ("RmsNormSandwichBF16", "caps.shader_int16 && caps.max_compute", "Int16"),
        ("RmsNormSandwichBF16", "hw.shader_int16 &&\n          hw.max_compute", "Int16"),
        ("NormAddNormBF16", "!caps.shader_int16 ||\n      (caps.subgroup_operations", "Int16"),
        ("NormAddNormBF16", "hw.shader_int16 &&\n          (hw.subgroup_operations", "Int16"),
        (
            "Exl3GemvMrKslabF32",
            "(rcaps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u;\n  const bool sg32_backed",
            "GroupNonUniformShuffle",
        ),
        (
            "Exl3GemvMrF32",
            "(rhw.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u;\n  // MLX_OMARCHY_EXL3_KSLAB_MB",
            "GroupNonUniformShuffle",
        ),
    ],
    ids=["sandwich-claimed", "sandwich-hardware", "norm-add-claimed", "norm-add-hardware", "gemv-claimed", "gemv-hardware"],
)
def test_feature_check_sees_a_dropped_condition(kernel, old, missing, tmp_path):
    broken = edit(PRIMITIVES, old, re.sub(r"\w*\.?(shader_int16|\w+ & VK_\w+)", "true", old))
    assert ungated(kernel, tmp_path, broken) == [missing]


@pytest.mark.parametrize(
    "kernel,old,new,lanes,shared,changed",
    [
        ("Exl3GemvMrKslabF32", "binding = 5) buffer Acc", "binding = 5) coherent buffer Acc", 256, 4096, {}),
        ("RmsNormSandwichBF16", "float partial[256]", "float partial[320]", 256, 1284, {}),
        ("RmsNormSandwichBF16", "local_size_x = 256", "local_size_x = 128", 128, 1028, {}),
        ("RmsNormSandwichBF16", "std430) writeonly buffer NormOut", "std430) buffer NormOut", 256, 1028, {5: "rw"}),
    ],
    ids=["coherent", "shared", "lanes", "access"],
)
def test_reflection_reads_the_compiled_shader(tmp_path, kernel, old, new, lanes, shared, changed):
    """The numbers above come from the SPIR-V: they follow an edit of the shader source."""
    text = (OMARCHY / FLAGS[BLOBS[kernel]][0]).read_text(encoding="utf-8")
    base = compile_kernel(kernel, tmp_path)
    assert compile_kernel(kernel, tmp_path, edit(text, old, new)) == (lanes, shared, {**base[2], **changed})
