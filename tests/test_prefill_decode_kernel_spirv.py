"""The compiled Q4 GEMV + RMSNorm, K-slab and sandwich RMSNorm shaders against the host code.

Compiles each kernel with the flags in CMakeLists.txt and compares the SPIR-V with what the host
assumes about it: workgroup size, shared memory, bindings, and which buffers it reads and writes.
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


def compile_kernel(kernel, tmp_path, text=None):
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
    return reflect(subprocess.check_output(["spirv-dis", "--raw-id", spv], text=True))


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
