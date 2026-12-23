import pathlib
import re
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
PRIMITIVES = (
    REPO / "overlay" / "mlx" / "backend" / "omarchy" / "primitives.cpp"
).read_text(encoding="utf-8")


class TestSdpaSplitF16Fallback(unittest.TestCase):
    def test_split_wanted_has_f16_fallback_term(self):
        m = re.search(
            r"const bool split_wanted = split_env > 0 \|\|(.*?);",
            PRIMITIVES,
            re.S,
        )
        self.assertIsNotNone(m, "split_wanted not found")
        body = m.group(1)
        self.assertIn(
            "split_f16 && !decode_subgroup_ready",
            body,
            "f16 calls with an unreachable native F16 arm must default to "
            "Split-K; the only alternative is the composed scalar-gemv "
            "graph (RTX 5060 Ti measured +114% on Qwen1.5-MoE decode)",
        )
        self.assertIn("shader_int16", body)
        self.assertIn(
            "storage_buffer_16bit_access",
            body,
            "parts with subgroups but without 16-bit storage must not be "
            "routed at the f16 split kernels (pipeline-creation failure)",
        )

    def test_split_f16_caps_carries_16bit_guards(self):
        m = re.search(
            r"const bool split_f16_caps =(.*?);",
            PRIMITIVES,
            re.S,
        )
        self.assertIsNotNone(m, "split_f16_caps not found")
        body = m.group(1)
        self.assertIn("shader_int16", body)
        self.assertIn(
            "storage_buffer_16bit_access",
            body,
            "parts with subgroups but without 16-bit storage must not be "
            "routed at the f16 split kernels (pipeline-creation failure)",
        )

    def test_split_f16_caps_declared_before_split_wanted(self):
        f16_pos = PRIMITIVES.find("const bool split_f16_caps =")
        wanted_pos = PRIMITIVES.find("const bool split_wanted =")
        self.assertGreater(f16_pos, 0)
        self.assertGreater(wanted_pos, 0)
        self.assertLess(
            f16_pos,
            wanted_pos,
            "split_wanted reads split_f16_caps; it must be declared first",
        )

    def test_f16_verify_rows_gated_to_no_coopmat_parts(self):
        m = re.search(
            r"const bool split_f16_rows =(.*?);",
            PRIMITIVES,
            re.S,
        )
        self.assertIsNotNone(m, "split_f16_rows not found")
        body = m.group(1)
        self.assertIn("split_f16_caps", body)
        self.assertIn(
            "split_env > 0",
            body,
            "f16 verify rows are opt-in: measured a loss at every real "
            "verify shape on RTX 5060 Ti, so the default stays composed",
        )
        self.assertIn(
            "!decode_subgroup_ready",
            body,
            "f16 verify rows must stay composed on parts whose native "
            "F16 arm is reachable (unmeasured there)",
        )
        self.assertIn("split_rows_route", body)
        # f16 rows widen split_rows_route to the f16 probe.
        self.assertIn("decode_f16_probe", PRIMITIVES)
        rows = re.search(
            r"const bool split_rows_route =(.*?);",
            PRIMITIVES,
            re.S,
        )
        self.assertIsNotNone(rows)
        self.assertIn("decode_f16_probe", rows.group(1))
        # Both the dtype and rows admission terms name split_f16_rows.
        self.assertIn(
            "split_bf16 || split_f16 || split_f16_rows",
            PRIMITIVES,
        )
        self.assertIn(
            "(split_bf16 && split_rows_route) || split_f16_rows",
            PRIMITIVES,
        )

    def test_env_overrides_still_win(self):
        m = re.search(
            r"const bool split_wanted = split_env > 0 \|\|(.*?);",
            PRIMITIVES,
            re.S,
        )
        body = m.group(1)
        # MLX_OMARCHY_SDPA_DECODE_SPLIT=1 forces on, =0 forces off; both
        # take precedence over every default term.
        self.assertIn("split_env > 0", PRIMITIVES)
        self.assertIn("split_env < 0", body)


if __name__ == "__main__":
    unittest.main()
