"""The fused SDPA backward, run on the CPU with every memory access checked.

overlay/tests/omarchy/test_sdpa_vjp_window.cpp checks the gradients on software
Vulkan. A mistake that leaves the values right passes there: a read of memory
nothing has written that happens to be harmless, a scratch buffer that grows
with the score plane, or a wrong limit in the refusal of a tile too large to
bind. This compiles the real eval_gpu body and the real shaders against
sdpa_vjp_replay/replay.cpp, which checks for those as well as the gradients.
It needs a C++20 compiler and no Vulkan, MLX build or GPU.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "overlay/mlx/backend/omarchy"
REPLAY = Path(__file__).resolve().parent / "sdpa_vjp_replay/replay.cpp"
SHADERS = ("sdpa_vjp_ds", "sdpa_vjp_accum", "sdpa_vjp_reduce", "sdpa_vjp_window_mask")

_TOKEN = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|[{}]', re.DOTALL)
_BUFFER = re.compile(
    r"layout\(set = 0, binding = (\d+), std430\)\s*(readonly |writeonly )?"
    r"buffer (\w+) \{ \w+ v\[\]; \} (\w+);"
)
_LOCAL = re.compile(
    r"layout\(local_size_x = (\d+), local_size_y = (\d+), local_size_z = (\d+)\) in;"
)
_ACCESS = {"readonly ": "ReadOnly", "writeonly ": "WriteOnly", None: "ReadWrite"}


def cut(text: str, start: str) -> str:
    """The one block that begins with `start`, through its closing brace."""
    if text.count(start) != 1:
        raise AssertionError(f"{text.count(start)} matches for {start!r}, want 1")
    begin = text.index(start)
    depth = 0
    for token in _TOKEN.finditer(text, begin):
        if token[0] == "{":
            depth += 1
        elif token[0] == "}":
            depth -= 1
            if depth == 0:
                return text[begin : token.end()]
    raise AssertionError(f"no closing brace after {start!r}")


def shader_to_cpp(source: str) -> str:
    """The shader as C++: only its declarations change, never a statement."""

    def once(pattern: str | re.Pattern, new, text: str) -> str:
        text, count = re.subn(pattern, new, text)
        if count != 1:
            raise AssertionError(f"{count} matches for {pattern!r}, want 1")
        return text

    source = re.sub(r"(?m)^#(version|extension)\b.*$", "", source)
    source = once(_LOCAL, r"constexpr uvec3 local_size{\1, \2, \3};", source)
    source = once(r"layout\(push_constant\) uniform Params", "struct Params", source)
    source = once(r"void main\(\)", "void shader_main()", source)
    source = _BUFFER.sub(
        lambda m: f'struct {m[3]} {{ Elements v{{buffers, {m[1]}, {_ACCESS[m[2]]}, "{m[4]}"}}; }} {m[4]};',
        source,
    )
    if "layout(" in source:
        raise AssertionError("a layout declaration was not translated")
    return "std::vector<Elements*> buffers;\n" + source


def write_sources(out: Path, backend: Path = BACKEND) -> None:
    primitives = (backend / "primitives.cpp").read_text(encoding="utf-8")
    compute = (backend / "compute.h").read_text(encoding="utf-8")
    allocator = (backend / "allocator.cpp").read_text(encoding="utf-8")
    sizes = re.findall(r"(?m)^constexpr size_t k\w+ = [^;]+;", allocator)
    parts = {
        "eval_gpu": cut(primitives, "void ScaledDotProductAttentionVJP::eval_gpu("),
        "window_mask_dispatch": cut(
            primitives, "if (window_active) {\n    // Training only."
        ),
        "lse_dispatch": cut(
            primitives, "if (outputs.size() > 1) {\n    // Training route"
        ),
        "use_fallback": cut(primitives, "bool ScaledDotProductAttention::use_fallback("),
        "compute_params": cut(compute, "struct ComputeParams {") + ";",
        "round_size": "\n".join(sizes)
        + "\n"
        + cut(allocator, "size_t round_size(size_t size) {"),
    }
    for name in SHADERS:
        shader = (backend / f"shaders/{name}.comp").read_text(encoding="utf-8")
        parts[name] = shader_to_cpp(shader)
    for name, text in parts.items():
        (out / f"{name}.inc").write_text(text + "\n", encoding="utf-8")


class SdpaVjpReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
        if compiler is None:
            raise unittest.SkipTest("no C++ compiler")
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        out = Path(tmp.name)
        write_sources(out)
        cls.binary = out / "replay"
        built = subprocess.run(
            [compiler, "-std=c++20", "-O2", f"-I{out}", f"-I{ROOT / 'overlay'}",
             str(REPLAY), "-o", str(cls.binary)],
            capture_output=True, text=True, timeout=300, check=False,
        )
        if built.returncode != 0:
            raise AssertionError(
                "the backward no longer builds against the replay shim; if it "
                "now calls another MLX helper, add that to replay.cpp\n"
                + built.stderr[-6000:]
            )

    def replay(self, group: str) -> None:
        done = subprocess.run(
            [str(self.binary), group], capture_output=True, text=True, timeout=300, check=False
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertRegex(done.stdout, r"^[1-9]\d* cases$")

    def test_gradients_for_every_window_and_tile_extent(self) -> None:
        self.replay("gradients")

    def test_tiles_on_both_sides_of_a_workgroup_edge(self) -> None:
        self.replay("workgroup_edges")

    def test_grouped_heads(self) -> None:
        self.replay("grouped_heads")

    def test_operands_that_are_views(self) -> None:
        self.replay("views")

    def test_default_tiles_skip_and_share_scratch(self) -> None:
        self.replay("default_tiles")

    def test_unbindable_tile_is_refused_before_allocation(self) -> None:
        self.replay("binding_range")

    def test_training_forward_window_mask(self) -> None:
        self.replay("window_mask")

    def test_more_rows_than_one_dispatch(self) -> None:
        self.replay("row_chunks")

    def test_which_training_shapes_are_fused(self) -> None:
        self.replay("training_gate")

    def test_masked_scores_ignore_nonfinite_gradient_inputs(self) -> None:
        self.replay("masked_nonfinite")


if __name__ == "__main__":
    unittest.main()
