"""The barriers of a translated Metal kernel order the memory the kernel names.

A barrier that forgets a memory is valid GLSL and valid SPIR-V, and most drivers
run it as if nothing were missing, so only the instruction shows the mistake.
This compiles overlay/mlx/backend/omarchy/msl_barrier.h, the text pass the
translator calls, puts its output into a shader and reads the operands of the
OpControlBarrier that glslc writes. No GPU and no MLX build.

overlay/tests/omarchy/test_custom_kernel_translate.cpp has the same spellings
in whole kernels.
"""

import shutil
import struct
import subprocess
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1] / "overlay/mlx/backend/omarchy"

# SPIR-V: Scope and Memory Semantics
WORKGROUP, SUBGROUP = 2, 3
ACQUIRE_RELEASE, UNIFORM_MEMORY, WORKGROUP_MEMORY = 0x8, 0x40, 0x100

DEVICE = "mem_flags::mem_device"
SHARED = "mem_flags::mem_threadgroup"
NONE = "mem_flags::mem_none"
MEMORY = {
    SHARED: WORKGROUP_MEMORY,
    NONE: WORKGROUP_MEMORY,  # ordered semantics have to name a memory
    DEVICE: UNIFORM_MEMORY,
    f"{DEVICE} | {SHARED}": UNIFORM_MEMORY | WORKGROUP_MEMORY,
    f"{SHARED}|{DEVICE}": UNIFORM_MEMORY | WORKGROUP_MEMORY,
    f"{NONE} | {DEVICE}": UNIFORM_MEMORY,
    f" {DEVICE}\n    | {SHARED} ": UNIFORM_MEMORY | WORKGROUP_MEMORY,
}

MAIN = """
#include <iostream>
#include <iterator>
#include "msl_barrier.h"
int main() {
  const std::string in(std::istreambuf_iterator<char>(std::cin), {});
  const std::string out = mlx::core::omarchy::lower_msl_barriers(in);
  std::cout << mlx::core::omarchy::uses_scoped_barrier(out) << out;
}
"""

SHADER = """#version 460
%s
layout(local_size_x = 32) in;
layout(set = 0, binding = 0, std430) buffer B { float b[]; };
shared float s[32];
void main() {
  uint i = gl_LocalInvocationID.x;
  b[i] = s[i] = float(i);
  %s;
  b[i + 32] = b[(i + 1) %% 32] + s[(i + 1) %% 32];
}
"""


@pytest.fixture(scope="module")
def lower(tmp_path_factory):
    cxx = shutil.which("c++") or shutil.which("g++")
    if not cxx:
        pytest.skip("no C++ compiler")
    exe = tmp_path_factory.mktemp("barrier") / "lower"
    subprocess.run(
        [cxx, "-std=c++17", "-Wall", "-Werror", f"-I{BACKEND}", "-x", "c++", "-", "-o", str(exe)],
        input=MAIN, text=True, check=True, timeout=120)

    def run(text):
        out = subprocess.run([str(exe)], input=text, capture_output=True, text=True, check=True, timeout=20).stdout
        return out[1:], out[0] == "1"
    return run


def control_barriers(spirv):
    """(execution scope, memory scope, semantics) of each OpControlBarrier."""
    words = struct.unpack(f"<{len(spirv) // 4}I", spirv)
    assert words[0] == 0x07230203
    constant, found, at = {}, [], 5
    while at < len(words):
        count, op = words[at] >> 16, words[at] & 0xFFFF
        if op == 43:  # OpConstant
            constant[words[at + 2]] = words[at + 3]
        elif op == 224:  # OpControlBarrier
            found.append(tuple(constant[w] for w in words[at + 1:at + 4]))
        at += count
    return found


def compiled(tmp_path, statement, scoped):
    glslc = shutil.which("glslc")
    if not glslc:
        pytest.skip("no glslc")
    source, module = tmp_path / "k.comp", tmp_path / "k.spv"
    source.write_text(SHADER % ("#extension GL_KHR_memory_scope_semantics : require" if scoped else "", statement))
    # the flags of the backend's own compiler call
    subprocess.run([glslc, "-O", "--target-env=vulkan1.3", str(source), "-o", str(module)], check=True, timeout=60)
    return control_barriers(module.read_bytes())


@pytest.mark.parametrize("flags", MEMORY)
@pytest.mark.parametrize("call, scope", [("threadgroup_barrier", WORKGROUP), ("simdgroup_barrier", SUBGROUP)])
def test_the_instruction_orders_the_named_memory(lower, tmp_path, call, scope, flags):
    text, scoped = lower(f"{call}({flags})")
    assert "mem_flags" not in text
    assert compiled(tmp_path, text, scoped) == [(scope, scope, ACQUIRE_RELEASE | MEMORY[flags])]


def test_plain_barrier_does_not_order_buffers(tmp_path):
    # Why the pass exists. If this ever fails, barrier() alone has become enough.
    assert compiled(tmp_path, "barrier()", False) == [(WORKGROUP, WORKGROUP, ACQUIRE_RELEASE | WORKGROUP_MEMORY)]


def test_a_threadgroup_barrier_keeps_its_text(lower):
    # Nearly every kernel has only these: its GLSL, and so its module, does not change.
    text = "s[i] = 1;\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  x = s[0];\n"
    assert lower(text) == (text.replace(f"threadgroup_barrier({SHARED})", "barrier()"), False)


def test_every_call_is_rewritten_and_nothing_else(lower):
    text, scoped = lower(f"a; threadgroup_barrier({SHARED}); b; threadgroup_barrier ({DEVICE}); c; simdgroup_barrier({NONE}); d")
    assert scoped
    assert text.count("arrier(") == 3 and "mem_flags" not in text
    assert [part.strip() for part in text.split(";")][::2] == ["a", "b", "c", "d"]


@pytest.mark.parametrize("call", [
    "threadgroup_barrier(flags)",
    "threadgroup_barrier(mem_flags::mem_texture)",
    f"threadgroup_barrier({DEVICE} | mem_flags::mem_texture)",
    f"my_threadgroup_barrier({DEVICE})",
])
def test_an_argument_it_does_not_know_is_left_for_the_refusal(lower, call):
    assert lower(call) == (call, False)
