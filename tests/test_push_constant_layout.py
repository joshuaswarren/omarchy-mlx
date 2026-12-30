"""Shader push-constant blocks must agree with the C++ ComputeParams layout.

A shader that declares a ComputeParams field at another word reads a different
field without any error. logsumexp_suffix.comp and argreduce_suffix.comp read
`flags` at word 9 (aux_size) instead of word 14, so
MLX_OMARCHY_LSE_ARGREDUCE_PREFETCH had no effect.
"""

import re
import unittest
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1] / "overlay/mlx/backend/omarchy"
SIZES = {"uint": 1, "int": 1, "float": 1, "uvec2": 2, "ivec2": 2, "vec2": 2,
         "uvec4": 4, "ivec4": 4, "vec4": 4}


def strip_comments(text):
    return re.sub(r"//.*", "", text)


def compute_params_words():
    text = (BACKEND / "compute.h").read_text()
    start = text.index("struct ComputeParams {")
    body = strip_comments(text[start:text.index("\n};", start)])
    words, word = {}, 0
    for name, count in re.findall(
            r"^\s*(?:uint32_t|int32_t|float)\s+(\w+)(?:\[(\w+)\])?", body, re.M):
        words[name] = word
        # The array fields (shape, strides) all have four entries.
        word += int(count) if count.isdigit() else 4 if count else 1
    return words


def layout_errors(source, words):
    errors = []
    for block in re.findall(
            r"layout\(push_constant\)\s*uniform\s+\w+\s*\{(.*?)\}",
            strip_comments(source), re.S):
        if "#" in block:
            continue  # preprocessor-dependent layout, not checked here
        word = 0
        for kind, name, count in re.findall(
                r"(\w+)\s+(\w+)(?:\[(\d+)u?\])?\s*;", block):
            if words.get(name, word) != word:
                errors.append(f"{name}: shader word {word}, C++ word {words[name]}")
            word += SIZES.get(kind, 1) * int(count or 1)
    return errors


class PushConstantLayoutTest(unittest.TestCase):
    def test_reader_knows_the_struct(self):
        words = compute_params_words()
        self.assertEqual(words["count"], 0)
        self.assertEqual(words["output_offset"], 8)
        self.assertEqual(words["flags"], 14)

    def test_shader_fields_sit_at_the_cpp_word(self):
        words = compute_params_words()
        shaders = sorted((BACKEND / "shaders").glob("*.comp"))
        self.assertGreater(len(shaders), 100)
        wrong = {p.name: e for p in shaders if (e := layout_errors(p.read_text(), words))}
        self.assertEqual(wrong, {})

    def test_a_short_block_is_reported(self):
        source = ("layout(push_constant) uniform Params { uint count; uint operation;"
                  " uint lhs_size; uint rhs_size; uint reduce_size; uint output_size;"
                  " uint lhs_offset; uint rhs_offset; uint output_offset; uint flags; } params;")
        self.assertEqual(layout_errors(source, compute_params_words()),
                         ["flags: shader word 9, C++ word 14"])


if __name__ == "__main__":
    unittest.main()
