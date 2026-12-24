"""Builds the drivers in this directory: shipped GLSL as C++, plus code cut out of the backend sources."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_prefill_decode_kernel_contracts import CMAKE, CPP, build_flags, wiring

CPU = Path(__file__).resolve().parent
ROOT = CPU.parents[1]
OMARCHY = ROOT / "overlay/mlx/backend/omarchy"

needs_cpu_runner = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("c++") is None, reason="requires Linux and a C++ compiler"
)


def shader(name):
    return (OMARCHY / "shaders" / name).read_text(encoding="utf-8")


def as_cxx(glsl):
    """A shader as C++ for glsl_on_cpu.h. The arithmetic and the indexing stay as they are."""
    glsl = re.sub(r"//[^\n]*", "", glsl)
    glsl = re.sub(r"^#(version|extension)[^\n]*$", "", glsl, flags=re.MULTILINE)
    glsl = re.sub(
        r"layout\(local_size_x = (\d+)(?:, local_size_y = 1, local_size_z = 1)?\) in;",
        r"static ::cpu::Shader shader{\1};", glsl,
    )
    # A plain global has one value per invocation.
    glsl = re.sub(
        r"^uint (g_\w+);$",
        r"static uint \1_of[::cpu::kLanes];\n#define \1 \1_of[::cpu::current]", glsl, flags=re.MULTILINE,
    )

    def buffer(match):
        slot = re.search(r"\bbinding = (\d+)", match[1])[1]
        element, member, instance = match[2], match[3], match[4]
        name = f"{instance}.{member}" if instance else member
        field = f'::cpu::Buffer<{element}> {member}{{shader, {slot}, "{name}"}};'
        return f"static struct {{ {field} }} {instance};" if instance else f"static {field}"

    glsl = re.sub(
        r"layout\(([^)]*)\)\s*(?:readonly |writeonly |coherent )?buffer \w+ \{\s*(\w+) (\w+)\[\];\s*\}\s*(\w*);",
        buffer, glsl,
    )
    glsl = glsl.replace("layout(push_constant) uniform Params {", "static struct Params {")
    assert "layout(" not in glsl, "a declaration that this translation does not know"
    glsl = re.sub(
        r"\bshared (\w+) (\w+)([^;]*);",
        r"static \1 \2\3; static const bool \2_shared = shader.share(&\2, sizeof(\2));", glsl,
    )
    glsl = re.sub(r"\b(float|uint) (\w+)\[4\] =", r"std::array<\1, 4> \2 =", glsl)
    glsl = re.sub(r"\b(float|uint)\[4\]\(([^()]*)\)", r"std::array<\1, 4>{\2}", glsl)
    glsl = re.sub(r"\binout float ", "float& ", glsl)
    glsl = re.sub(r"\bprecise ", "", glsl)  # the build never contracts
    glsl = glsl.replace("void main()", "static void shader_main()")
    macros = sorted(set(re.findall(r"^#define (\w+)", glsl, flags=re.MULTILINE)))
    return (
        glsl
        + "\nstatic const bool defined = shader.define(&params, sizeof(params), shader_main);\n"
        + "".join(f"#undef {name}\n" for name in macros)
    )


def expanded(cmake):
    """CMakeLists.txt with the flag sets it names, such as ${_QDQ_BASE}, written out."""
    sets = re.findall(r"^\s*set\((_\w+)\s+(shaders/[^)]*)\)", cmake, flags=re.MULTILINE)
    assert len({name for name, _ in sets}) == len(sets), "a flag set is defined twice"
    for name, value in sets:
        cmake = cmake.replace(f"${{{name}}}", " ".join(value.split()))
    return cmake


def kernel_code(names, built, header=""):
    """An enum of the kernel names, and each kernel in `built` with the shader and flags the backend gives it."""
    targets, _ = wiring.parse_switch(CPP)
    flags = build_flags(expanded(CMAKE))
    builds, cases, sources = header, "", {}
    for kernel in built:
        source, defines = flags[targets[kernel]]
        name = source.removeprefix("shaders/").removesuffix(".comp")
        sources[name] = shader(f"{name}.comp")
        builds += f"namespace {targets[kernel]} {{\n"
        builds += "".join(f"#define {k} {v}\n" for k, v in defines.items())
        builds += f'#include "{name}.inc"\n'
        builds += "".join(f"#undef {k}\n" for k in defines) + "}\n"
        cases += f"    case ComputeKernel::{kernel}: return ::{targets[kernel]}::shader;\n"
    labels = "".join(f'"{name}", ' for name in names)
    switch = (
        f"enum class ComputeKernel {{ {', '.join(names)} }};\n"
        f"inline const char* name_of(ComputeKernel kernel) {{\n  const char* names[] = {{{labels}}};\n"
        "  return names[static_cast<int>(kernel)];\n}\n"
        f"inline cpu::Shader& shader_of(ComputeKernel kernel) {{\n  switch (kernel) {{\n{cases}    default: break;\n  }}\n"
        '  throw std::invalid_argument(std::string("no CPU build of ") + name_of(kernel));\n}\n'
    )
    return sources, {"kernel_builds": builds, "compute_kernel": switch}


class Driver:
    """A driver of this directory. shaders and code map the name of each .inc file to its text."""

    def __init__(self, directory, program, shaders, code, flags=()):
        directory.mkdir(parents=True, exist_ok=True)
        for name, text in {**{name: as_cxx(text) for name, text in shaders.items()}, **code}.items():
            (directory / f"{name}.inc").write_text(text, encoding="utf-8")
        self.program = directory / program
        built = subprocess.run(
            ["c++", "-std=c++20", "-O1", "-ffp-contract=off", *flags, "-I", directory, "-I", CPU, "-I", ROOT / "overlay",
             CPU / f"{program}.cpp", "-o", self.program],
            capture_output=True, text=True, check=False,
        )
        assert built.returncode == 0, built.stderr

    def __call__(self, cases):
        """One line of output for each case."""
        ran = subprocess.run(
            [self.program], input="\n".join(cases) + "\n", capture_output=True, text=True, check=False, timeout=1800
        )
        lines = ran.stdout.splitlines()
        assert ran.returncode == 0 and len(lines) == len(cases), f"{ran.returncode} after {lines[-1:]}: {ran.stderr}"
        return lines


def with_fault(pieces, piece, old, new):
    """The pieces with one fault. old must be there once, or the fault tests nothing."""
    assert pieces[piece].count(old) == 1, f"stale fault: {old!r} found {pieces[piece].count(old)} times"
    return {**pieces, piece: pieces[piece].replace(old, new)}
