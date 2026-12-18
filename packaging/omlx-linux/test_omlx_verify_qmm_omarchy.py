#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Contract tests for the Omarchy Vulkan kernel gates (patches 0024/0025).

The Omarchy MSL->GLSL translator refuses ``simdgroup_matrix`` outright and
rejects whole classes of device-pointer alias forms. Two patch families keep
the oMLX DFlash2/DSpark decode path on supported kernels:

* 0024 (``omlx/patches/qwen35_verify_qmm.py``): the armed verify-QMM router
  must not pick the sg8/mma/vk/m1_mma tile kernels on Omarchy — they all
  contain ``simdgroup_matrix`` — so verify-shaped ``nn.QuantizedLinear``
  calls fall back to the stock qmm path. The M1 qmv route and the row-exact
  route carry no simdgroup_matrix source and stay eligible.
* 0025 (``omlx/patches/inkling2/kernels.py``): the decode/flash attention,
  loop-message and qkv-post kernel families contain device-pointer forms the
  translator rejects (ternary/parenthesized alias initializers, ``uint4``
  vector dereferences, ``uintptr_t`` alignment probes, ``simdgroup_matrix``
  tiles). Their eligibility gates must return False on Omarchy so callers
  take the MLX reference paths.

These are source-level contract assertions: they run on any dev box with the
patched tree at /tmp/omlx-applied and do not need a GPU.
"""
from __future__ import annotations

import ast
import re
import sys
import unittest
from pathlib import Path

OMLX_SRC = Path("/tmp/omlx-applied")
if not OMLX_SRC.is_dir():
    raise unittest.SkipTest(
        "omlx src not at /tmp/omlx-applied; see test_compat_guards.py"
    )
sys.path.insert(0, str(OMLX_SRC))


def _tree(rel: str) -> ast.Module:
    return ast.parse((OMLX_SRC / rel).read_text())


def _func(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{name} not found")


def _calls_is_omarchy(node: ast.AST) -> bool:
    return any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "is_omarchy"
        for n in ast.walk(node)
    )


class TestVerifyQmmOmarchyGate(unittest.TestCase):
    """0024: simdgroup_matrix verify routes stay off on Omarchy."""

    @classmethod
    def setUpClass(cls):
        cls.tree = _tree("omlx/patches/qwen35_verify_qmm.py")

    def test_sg8_eligible_gated(self):
        self.assertTrue(_calls_is_omarchy(_func(self.tree, "sg8_eligible")))

    def test_mma_eligible_gated(self):
        self.assertTrue(_calls_is_omarchy(_func(self.tree, "mma_eligible")))

    def test_vk_eligible_gated(self):
        self.assertTrue(_calls_is_omarchy(_func(self.tree, "vk_eligible")))

    def test_sg8_group_eligible_gated(self):
        self.assertTrue(_calls_is_omarchy(_func(self.tree, "sg8_group_eligible")))

    def test_m1_mma_route_gated(self):
        # _m1_route may still return "m1" (m1_verify_qmv has no
        # simdgroup_matrix source) but must not return "m1_mma" on Omarchy.
        fn = _func(self.tree, "_m1_route")
        src = ast.get_source_segment(
            (OMLX_SRC / "omlx/patches/qwen35_verify_qmm.py").read_text(), fn
        )
        self.assertIn("is_omarchy()", src)
        self.assertIn('"m1_mma"', src)

    def test_is_omarchy_imported(self):
        names = {
            alias.name
            for node in ast.walk(self.tree)
            if isinstance(node, ast.ImportFrom) and node.module == "omlx._compat_gate"
            for alias in node.names
        }
        self.assertIn("is_omarchy", names)


class TestInkling2AttentionOmarchyGates(unittest.TestCase):
    """0025: decode-attention/loop/qkv-post kernels off on Omarchy."""

    @classmethod
    def setUpClass(cls):
        cls.tree = _tree("omlx/patches/inkling2/kernels.py")

    def test_flash_decode_gate(self):
        self.assertTrue(_calls_is_omarchy(_func(self.tree, "_use_flash_decode")))

    def test_flash_prefill_gate(self):
        self.assertTrue(_calls_is_omarchy(_func(self.tree, "_use_flash")))

    def test_loop_bf16_gate(self):
        self.assertTrue(_calls_is_omarchy(_func(self.tree, "loop_bf16_supported")))

    def test_loop_messages_gate(self):
        self.assertTrue(
            _calls_is_omarchy(_func(self.tree, "loop_messages_supported"))
        )

    def test_qkv_post_gate(self):
        self.assertTrue(_calls_is_omarchy(_func(self.tree, "qkv_post")))


class TestInkling2FusedRowsTemplate(unittest.TestCase):
    """0027: fused long-attention threadgroup extents must be literals.

    ``_ATTN_SOURCE`` declares ``threadgroup float ps[NSG][ROWS][32]``; the
    Omarchy translator hoists shared arrays to file scope, so ``ROWS`` must
    arrive as a template-substituted literal, not a kernel-local constexpr
    (the same failure class as patch 0019's ``NS``).
    """

    @classmethod
    def setUpClass(cls):
        cls.path = OMLX_SRC / "omlx/patches/inkling2/fused.py"
        cls.tree = _tree("omlx/patches/inkling2/fused.py")
        cls.src = cls.path.read_text()

    def test_no_rows_constexpr_in_source(self):
        m = re.search(r'_ATTN_SOURCE\s*=\s*r?"""(.*?)"""', self.src, re.S)
        self.assertIsNotNone(m)
        self.assertNotIn("constexpr int ROWS", m.group(1))
        self.assertIn("ps[NSG][ROWS][32]", m.group(1))

    def test_rows_template_arg_present(self):
        fn = _func(self.tree, "_attention_block")
        seg = ast.get_source_segment(self.src, fn)
        self.assertIn('("ROWS",', seg)


class TestInkling2VerifyAttentionOmarchyGate(unittest.TestCase):
    """0027: row-exact verify attention stays off on Omarchy.

    ``verify_attention.rows_attention`` builds the two-pass SDPA kernels,
    which carry constructs the Omarchy translator has not proven
    (preprocessor macro expansion, ``Limits<T>::`` qualified names,
    ``fast::`` calls inside macro bodies). On Omarchy it must return None so
    the caller keeps its per-row decode-attention loop.
    """

    @classmethod
    def setUpClass(cls):
        cls.tree = _tree("omlx/patches/inkling2/verify_attention.py")

    def test_rows_attention_gated(self):
        self.assertTrue(_calls_is_omarchy(_func(self.tree, "rows_attention")))

    def test_is_omarchy_imported(self):
        names = {
            alias.name
            for node in ast.walk(self.tree)
            if isinstance(node, ast.ImportFrom)
            and (node.module or "").endswith("_compat_gate")
            for alias in node.names
        }
        self.assertIn("is_omarchy", names)


class TestRowExactVerifyExpertsOmarchyGate(unittest.TestCase):
    """0028: row-exact verify matmuls and NVFP4/MXFP8 expert gather stay off
    on Omarchy.

    ``row_exact_qmv``/``row_exact_gemv`` ignore ``custom_kernels_available``
    and their headers carry a multi-parameter ``template <...>`` the
    Omarchy translator refuses ("unsupported user header declaration");
    ``verify_experts`` headers decode fp4/fp8 through ``as_type<half>``,
    which the translator rejects as ``as_type<float16_t>``. All three must
    fall back to stock MLX paths on Omarchy (and honor
    ``OMLX_LINUX_CUSTOM_KERNELS=0`` everywhere).
    """

    @classmethod
    def setUpClass(cls):
        cls.experts = _tree("omlx/patches/inkling2/verify_experts.py")
        cls.qmv = _tree("omlx/patches/row_exact_qmv.py")
        cls.gemv = _tree("omlx/patches/row_exact_gemv.py")

    def test_verify_experts_supported_gated(self):
        self.assertTrue(_calls_is_omarchy(_func(self.experts, "supported")))

    def test_row_exact_qmv_supported_gated(self):
        self.assertTrue(_calls_is_omarchy(_func(self.qmv, "_kernel_supported")))

    def test_one_row_qmv_gated(self):
        self.assertTrue(_calls_is_omarchy(_func(self.qmv, "one_row_qmv")))

    def test_rows_qmv_gated(self):
        self.assertTrue(_calls_is_omarchy(_func(self.qmv, "rows_qmv")))

    def test_row_exact_gemv_gated(self):
        self.assertTrue(_calls_is_omarchy(_func(self.gemv, "linear")))

    def test_cka_consulted(self):
        cases = (
            (self.experts, "omlx/patches/inkling2/verify_experts.py", ("supported",)),
            (
                self.qmv,
                "omlx/patches/row_exact_qmv.py",
                ("_kernel_supported", "one_row_qmv", "rows_qmv"),
            ),
            (self.gemv, "omlx/patches/row_exact_gemv.py", ("linear",)),
        )
        for tree, rel, names in cases:
            src = (OMLX_SRC / rel).read_text()
            for name in names:
                seg = ast.get_source_segment(src, _func(tree, name))
                self.assertIn("_cka()", seg, name)


class TestSamplingDflashOmarchyGates(unittest.TestCase):
    """0029: sampling and DFlash2-select custom kernels stay off on Omarchy.

    ``simd_prefix_inclusive_sum``/``simd_prefix_exclusive_sum`` have no
    Omarchy GLSL mapping (the translator rewrites ``simd_sum``/``simd_max``/
    ``simd_min``/``simd_shuffle*`` only), so every kernel source that calls
    them fails shader compilation. ``_dense_rescore`` additionally uses
    ``static_cast<T>``, a construct the translator refuses outright. The
    gates route each site to its stock-MLX fallback on Omarchy.
    """

    @classmethod
    def setUpClass(cls):
        cls.selection = _tree("omlx/speculative/dflash/selection.py")
        cls.sampling = _tree("omlx/utils/sampling.py")
        cls.bg = _tree("omlx/patches/mlx_lm_mtp/batch_generator.py")

    def test_fused_select_eligible_gated(self):
        self.assertTrue(
            _calls_is_omarchy(_func(self.selection, "fused_select_eligible"))
        )

    def test_metal_topk_gated(self):
        self.assertTrue(
            _calls_is_omarchy(_func(self.sampling, "_can_use_metal_topk"))
        )

    def test_fused_topk_sampler_gated(self):
        self.assertTrue(_calls_is_omarchy(_func(self.sampling, "make_sampler")))

    def test_candidate_sample_fused_gated(self):
        self.assertTrue(
            _calls_is_omarchy(_func(self.bg, "_sample_candidates_fused"))
        )

    def test_dense_rescore_gated(self):
        self.assertTrue(_calls_is_omarchy(_func(self.bg, "_dense_rescore")))


class TestOmarchyDetection(unittest.TestCase):
    def test_is_omarchy_true_on_linux(self):
        from omlx._compat_gate import is_omarchy

        # This dev box is Linux; the gate these patches key on must be True
        # here so the contract assertions above describe the live behavior.
        import platform

        self.assertEqual(is_omarchy(), platform.system() != "Darwin")


if __name__ == "__main__":
    unittest.main()
