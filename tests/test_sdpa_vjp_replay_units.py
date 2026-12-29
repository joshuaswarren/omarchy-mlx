"""WB #335: the pure-Python half of the SDPA VJP replay — the translator that turns the real
shaders into C++ for the replay shim, and the anchors it cuts out of the real backend. These
units run without a C++ build: the compile itself is SdpaVjpReplayTest's job."""

import re
import tempfile
import unittest
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_sdpa_vjp_replay as replay

ROOT = Path(__file__).resolve().parents[1]

MIN_SHADER = """#version 450
#extension GL_EXT_buffer_reference : require
layout(local_size_x = 8, local_size_y = 4, local_size_z = 2) in;
layout(push_constant) uniform Params { uvec2 n; } p;
layout(set = 0, binding = 0, std430) readonly buffer A { float v[]; } a;
layout(set = 0, binding = 1, std430) buffer B { float v[]; } b;
void main() { b.v[0] = a.v[0] + float(p.n.x); }
"""


class CutTests(unittest.TestCase):
    SOURCE = """void f() {
    // a brace { in a comment
    const char* s = "a brace { in a string";
    return g(1);
}

void other() {
    return;
}
"""

    def test_cut_returns_exactly_one_block(self):
        block = replay.cut(self.SOURCE, "void f() {")
        self.assertTrue(block.startswith("void f() {"))
        self.assertIn("g(1)", block)
        self.assertNotIn("void other", block)
        # the raw text keeps its comment and string braces; the tokenizer saw past them
        self.assertTrue(block.rstrip().endswith("return g(1);\n}"))

    def test_a_duplicate_or_unmatched_start_is_loud(self):
        with self.assertRaises(AssertionError):
            replay.cut(self.SOURCE + self.SOURCE, "void f() {")
        with self.assertRaises(AssertionError):
            replay.cut("void f() { never closed", "void f() {")
        with self.assertRaises(AssertionError):
            replay.cut(self.SOURCE, "void missing() {")


class ShaderToCppTests(unittest.TestCase):
    def test_the_shader_declarations_translate_and_no_layout_survives(self):
        out = replay.shader_to_cpp(MIN_SHADER)
        self.assertNotIn("#version", out)
        self.assertNotIn("#extension", out)
        self.assertNotIn("layout(", out)
        self.assertIn("constexpr uvec3 local_size{8, 4, 2};", out)
        self.assertIn("struct Params", out)
        self.assertIn("void shader_main()", out)
        self.assertIn('Elements v{buffers, 0, ReadOnly, "a"}; } a;', out)
        self.assertIn('Elements v{buffers, 1, ReadWrite, "b"}; } b;', out)
        self.assertTrue(out.startswith("std::vector<Elements*> buffers;\n"))

    def test_writeonly_maps_to_writeonly(self):
        out = replay.shader_to_cpp(MIN_SHADER.replace("buffer B", "writeonly buffer B"))
        self.assertIn('Elements v{buffers, 1, WriteOnly, "b"}; } b;', out)

    def test_an_untranslated_layout_is_loud(self):
        broken = MIN_SHADER.replace(
            "layout(push_constant) uniform Params { uvec2 n; } p;\n", ""
        )
        with self.assertRaises(AssertionError):
            replay.shader_to_cpp(broken)
        # what must be loud is a declaration shape the regex does not know
        weird = MIN_SHADER.replace("{ float v[]; } a;", "{ float v[4]; } a;")
        with self.assertRaises(AssertionError):
            replay.shader_to_cpp(weird)


class AnchorTests(unittest.TestCase):
    """The cuts write_sources makes against the real backend text: each must stay unique,
    or the replay suite can no longer assemble the harness."""

    def test_every_backend_anchor_is_exactly_one_match(self):
        primitives = (ROOT / "overlay/mlx/backend/omarchy/primitives.cpp").read_text()
        self.assertEqual(primitives.count("void ScaledDotProductAttentionVJP::eval_gpu("), 1)
        self.assertEqual(
            primitives.count("if (window_active) {\n    // Training only."), 1
        )
        compute = (ROOT / "overlay/mlx/backend/omarchy/compute.h").read_text()
        self.assertEqual(compute.count("struct ComputeParams {"), 1)
        allocator = (ROOT / "overlay/mlx/backend/omarchy/allocator.cpp").read_text()
        self.assertEqual(allocator.count("size_t round_size(size_t size) {"), 1)
        for name in replay.SHADERS:
            shader = (ROOT / f"overlay/mlx/backend/omarchy/shaders/{name}.comp").read_text()
            self.assertEqual(shader.count("void main()"), 1, name)
            self.assertEqual(shader.count("layout(push_constant)"), 1, name)


class GridTests(unittest.TestCase):
    def test_training_falls_back_when_the_final_key_grid_cannot_launch(self):
        backend = ROOT / "overlay/mlx/backend/omarchy"
        shader = (backend / "shaders/sdpa_vjp_reduce.comp").read_text()
        rows, = re.findall(r"local_size_y = (\d+)", shader)
        group = "kSdpaVjpReduceRowsPerGroup"
        self.assertIn(f"{group} = {rows};", (backend / "sdpa_vjp_tiles.h").read_text())
        primitives = (backend / "primitives.cpp").read_text()
        reduction = replay.cut(primitives, "auto gqa_reduce = [&](const array& tile, array& out, int dim) {")
        self.assertRegex(reduction, rf"\(checked_u32\(kL, tag, out\) \+ omarchy::{group} - 1\)\s*/\s*omarchy::{group}")
        fallback = replay.cut(primitives, "bool ScaledDotProductAttention::use_fallback(")
        self.assertIn("max_groups = omarchy::kMaxComputeGroupCountX;", fallback)
        self.assertRegex(fallback, rf"max_key_rows =\s*static_cast<int64_t>\(omarchy::{group}\) \* max_groups;")
        self.assertRegex(fallback, r"k\.shape\(2\) > max_key_rows\) \{\s*return true;")


class WriteSourcesTests(unittest.TestCase):
    def test_a_fake_backend_writes_every_part_and_shader(self):
        with tempfile.TemporaryDirectory() as td:
            backend = Path(td) / "backend"
            (backend / "shaders").mkdir(parents=True)
            (backend / "primitives.cpp").write_text(
                "void ScaledDotProductAttentionVJP::eval_gpu(int x) {\n    work(x);\n}\n"
                "if (window_active) {\n    // Training only.\n    dispatch();\n}\n"
                "if (outputs.size() > 1) {\n    // Training route\n    lse();\n}\n"
                "bool ScaledDotProductAttention::use_fallback(int x) { return x > 0; }\n"
            )
            (backend / "compute.h").write_text("struct ComputeParams {\n    int n;\n};\n")
            (backend / "allocator.cpp").write_text(
                "constexpr size_t kTile = 128;\n"
                "size_t round_size(size_t size) {\n    return size;\n}\n"
            )
            for name in replay.SHADERS:
                (backend / f"shaders/{name}.comp").write_text(MIN_SHADER)
            out = Path(td) / "inc"
            out.mkdir()  # write_sources writes into an existing directory
            replay.write_sources(out, backend=backend)
            written = {p.stem for p in out.glob("*.inc")}
            self.assertEqual(
                written,
                {"eval_gpu", "window_mask_dispatch", "lse_dispatch", "use_fallback",
                 "compute_params", "round_size", *replay.SHADERS},
            )
            self.assertIn("work(x);", (out / "eval_gpu.inc").read_text())
            self.assertIn("constexpr size_t kTile = 128;", (out / "round_size.inc").read_text())


if __name__ == "__main__":
    unittest.main()
