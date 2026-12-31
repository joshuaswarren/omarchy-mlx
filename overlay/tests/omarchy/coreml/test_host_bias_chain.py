# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Host-side rel-pos bias chain for the split-island encoder.

Between island A (scores + content matmuls) and island B (the -inf mask
select) the encoder runs a short layout chain -- pad/reshape/slice/mul --
that turns the rel-pos scores into ``matrix_bd_*``.  On the device path
that chain is four dispatches plus an eval-readiness wait inside the
next submit's marshal, and the result drains right back to the host to
cross the wire.  The chain's inputs are all host-resident (island A's
wire output and consts), so it can run on numpy with identical fp16
semantics, letting island B marshal with zero device wait.

These tests cover the pure-python planner and numpy op implementations
in ``coreml.host_bias_chain`` -- no mlx, no ANE.  The planner is
fail-closed: any statement or operand it cannot prove host-safe leaves
the pass on the device path unchanged.
"""

import sys
import unittest
from types import SimpleNamespace

try:
    from _bootstrap import _TOOLS  # plain-script execution
except ImportError:  # package discovery (omarchy.coreml.*)
    from ._bootstrap import _TOOLS  # noqa: F401

import numpy as np

from coreml import host_bias_chain as hbc


def _stmt(index, name, op, kwargs=None, shape=None):
    return SimpleNamespace(
        index=index, names=[name], op=op, kwargs=kwargs or {},
        attrs="", dtype="fp16", shape=shape,
    )


def _tokens(*names):
    """operand_names shim: the tests' kwargs values are bare names."""
    table = {name: name for name in names}
    return lambda token: [table[t.strip()] for t in (token,) if t.strip() in table]


class _Graph:
    """Synthetic pad -> reshape -> slice -> mul chain over one layer."""

    def __init__(self):
        self.consts = {"scale_c", "ninf_c", "other_c", "m_c", "p_c",
                       "z_c", "s_c", "b_c", "e_c"}
        self.statements = [
            _stmt(0, "scale_c", "const", {}),
            _stmt(1, "ninf_c", "const", {}),
            _stmt(2, "other_c", "const", {}),
            _stmt(8, "attention_scores_5_cast_fp16", "matmul",
                  {"x": "q_v", "y": "pos_kT"}, shape=(1, 8, 375, 375)),
            _stmt(9, "matmul_0_cast_fp16", "matmul",
                  {"x": "q_scaled", "y": "k_headsT"}, shape=(1, 8, 375, 375)),
            _stmt(10, "padded_5", "pad",
                  {"x": "attention_scores_5_cast_fp16", "mode": "m_c",
                   "pad": "p_c", "constant_val": "z_c"}),
            _stmt(11, "reshaped_5", "reshape",
                  {"x": "padded_5", "shape": "s_c"}),
            _stmt(12, "sliced_5", "slice_by_index",
                  {"x": "reshaped_5", "begin": "b_c", "end": "e_c"}),
            _stmt(13, "matrix_bd_5_cast_fp16", "mul",
                  {"x": "sliced_5", "y": "scale_c"}, shape=(1, 8, 375, 375)),
            _stmt(14, "attention_mask_9_cast_fp16", "select",
                  {"a": "ninf_c", "b": "matrix_bd_5_cast_fp16",
                   "cond": "var_373"}, shape=(1, 8, 375, 375)),
            _stmt(15, "input_41_cast_fp16", "select",
                  {"a": "other_c", "b": "matrix_bd_5_cast_fp16",
                   "cond": "var_373"}, shape=(1, 1024, 375)),
        ]
        self.select = next(
            s for s in self.statements
            if s.names[0] == "attention_mask_9_cast_fp16"
        )
        self.operand_names = lambda token: [
            name for name in (
                "q_v", "pos_kT", "q_scaled", "k_headsT",
                "attention_scores_5_cast_fp16", "matmul_0_cast_fp16",
                "padded_5", "reshaped_5", "sliced_5",
                "matrix_bd_5_cast_fp16", "var_373", "scale_c",
                "ninf_c", "other_c", "m_c", "p_c", "z_c", "s_c",
                "b_c", "e_c",
            )
            if token.strip() == name
        ]

    def plan(self, **kw):
        return hbc.plan_bias_chain(
            self.statements,
            [self.select],
            {"attention_scores_5_cast_fp16"},
            lambda name: name in self.consts,
            self.operand_names,
            forbidden={8, 9, 14},
            **kw,
        )


class PlanTest(unittest.TestCase):
    def test_marks_the_whole_chain(self):
        host_indices, roots, consts = _Graph().plan()
        self.assertEqual(host_indices, {10, 11, 12, 13})
        # attention_scores has no consumer outside the chain.
        self.assertEqual(roots, {"attention_scores_5_cast_fp16"})
        # scale_c is consumed only by the host chain.
        self.assertIn("scale_c", consts)
        # ninf_c's only consumer is the island select's wire marshal.
        self.assertIn("ninf_c", consts)
        # other_c feeds input_41, a device statement.
        self.assertNotIn("other_c", consts)

    def test_root_stays_device_when_it_has_an_outside_consumer(self):
        graph = _Graph()
        graph.statements.append(
            _stmt(20, "extra", "relu",
                  {"x": "attention_scores_5_cast_fp16"})
        )
        host_indices, roots, _ = graph.plan()
        self.assertEqual(host_indices, {10, 11, 12, 13})
        self.assertEqual(roots, set())

    def test_refuses_an_unsafe_op(self):
        graph = _Graph()
        next(s for s in graph.statements
             if s.names[0] == "padded_5").op = "softmax"
        self.assertEqual(graph.plan(), (set(), set(), {"ninf_c"}))

    def test_refuses_a_computed_leaf(self):
        graph = _Graph()
        graph.consts.discard("scale_c")
        host_indices, _, _ = graph.plan()
        self.assertEqual(host_indices, set())

    def test_refuses_a_missing_producer(self):
        graph = _Graph()
        graph.select.kwargs["b"] = "ghost_tensor"
        # The chain refuses; ninf_c still qualifies on its own.
        self.assertEqual(graph.plan(), (set(), set(), {"ninf_c"}))

    def test_a_const_fed_to_a_device_statement_is_not_host(self):
        graph = _Graph()
        graph.statements.append(
            _stmt(21, "user", "relu", {"x": "scale_c"})
        )
        _, _, consts = graph.plan()
        self.assertNotIn("scale_c", consts)


class ApplyHostTest(unittest.TestCase):
    """The numpy ops mirror _apply_* dtype semantics bit-for-bit."""

    def test_pad_mirrors_trailing_pairs_and_fp32_fill(self):
        x = np.arange(8, dtype=np.float16).reshape(1, 2, 2, 2)
        stmt = _stmt(0, "out", "pad", {
            "x": "x", "mode": "constant", "pad": "p", "constant_val": "v",
        })
        out = hbc.apply_host(
            stmt,
            resolve=lambda n: {"x": x}[n],
            ints=lambda n: [0, 0, 1, 0, 0, 2],
            bools=lambda n: [],
            scalar=lambda n: {"constant": "constant"}.get(n, 0.5),
            dtype_map={"fp16": np.float16},
        )
        expected = np.pad(
            x.astype(np.float32),
            [(0, 0), (0, 0), (1, 0), (0, 2)],
            constant_values=0.5,
        ).astype(np.float16)
        np.testing.assert_array_equal(out, expected)
        self.assertEqual(out.dtype, np.float16)

    def test_mul_upcasts_to_fp32_and_rounds_back(self):
        rng = np.random.default_rng(7)
        x = rng.standard_normal((2, 3)).astype(np.float16)
        y = rng.standard_normal((2, 3)).astype(np.float16)
        stmt = _stmt(0, "out", "mul", {"x": "x", "y": "y"})
        out = hbc.apply_host(
            stmt,
            resolve=lambda n: {"x": x, "y": y}[n],
            ints=lambda n: [], bools=lambda n: [], scalar=lambda n: None,
            dtype_map={"fp16": np.float16},
        )
        expected = (x.astype(np.float32) * y.astype(np.float32)).astype(np.float16)
        np.testing.assert_array_equal(out, expected)
        self.assertEqual(out.dtype, np.float16)

    def test_mul_bool_is_logical_and(self):
        x = np.array([[True, False]], dtype=np.bool_)
        y = np.array([[True, True]], dtype=np.bool_)
        stmt = _stmt(0, "out", "mul", {"x": "x", "y": "y"})
        out = hbc.apply_host(
            stmt,
            resolve=lambda n: {"x": x, "y": y}[n],
            ints=lambda n: [], bools=lambda n: [], scalar=lambda n: None,
            dtype_map={"fp16": np.float16},
        )
        np.testing.assert_array_equal(out, np.array([[True, False]]))

    def test_slice_by_index_masks_and_squeeze(self):
        x = np.arange(16, dtype=np.float16).reshape(1, 4, 4)
        stmt = _stmt(0, "out", "slice_by_index", {
            "x": "x", "begin": "b", "end": "e",
            "begin_mask": "bm", "end_mask": "em", "squeeze_mask": "sm",
        })
        out = hbc.apply_host(
            stmt,
            resolve=lambda n: x,
            ints=lambda n: {
                "b": [0, 1, 0], "e": [0, 3, 0],
            }[n],
            bools=lambda n: {
                "bm": [True, False, True],
                "em": [True, False, True],
                "sm": [False, False, False],
            }[n],
            scalar=lambda n: None,
            dtype_map={"fp16": np.float16},
        )
        np.testing.assert_array_equal(out, x[:, 1:3, :])

    def test_reshape_transpose_cast(self):
        x = np.arange(6, dtype=np.float16).reshape(1, 2, 3)
        resolve = lambda n: {"x": x}[n]
        ints = lambda n: {"shape": [3, 1, 2], "perm": [2, 0, 1],
                          "axes": [0]}[n]
        for op, expected in (
            ("reshape", x.reshape(3, 1, 2)),
            ("transpose", np.transpose(x, (2, 0, 1))),
            ("squeeze", np.squeeze(x, 0)),
            ("expand_dims", np.expand_dims(x, 0)),
        ):
            kwargs = {"x": "x"}
            if op == "reshape":
                kwargs["shape"] = "shape"
            elif op == "transpose":
                kwargs["perm"] = "perm"
            else:
                kwargs["axes"] = "axes"
            out = hbc.apply_host(
                _stmt(0, "out", op, kwargs),
                resolve=resolve, ints=ints,
                bools=lambda n: [], scalar=lambda n: None,
                dtype_map={"fp16": np.float16},
            )
            np.testing.assert_array_equal(out, expected)


if __name__ == "__main__":
    unittest.main()
