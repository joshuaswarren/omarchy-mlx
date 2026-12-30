# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Offline policy and MLX call contracts. No MLX installation required."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

SOURCE = Path(__file__).resolve().parents[1] / 'overlay/python/mlx/omarchy_mixed.py'
spec = importlib.util.spec_from_file_location('omarchy_mixed', SOURCE)
mixed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mixed)
Layout, Plan = mixed.Layout, mixed.Plan


class TestPlan(unittest.TestCase):
    def test_moe_roles_and_exact_override(self):
        override = 'model.layers.0.mlp.switch_mlp.down_proj'
        plan = Plan(Layout(6, 64), roles={
            'expert': Layout(3, 64), 'attention': Layout(8, 128),
            'shared': Layout(6, 32), 'router': None,
        }, layers={override: Layout(4, 32)})
        self.assertEqual(plan.resolve(override), Layout(4, 32))
        self.assertEqual(plan.resolve('model.layers.1.mlp.switch_mlp.down_proj'), Layout(3, 64))
        self.assertEqual(plan.resolve('mlp.experts.2.gate_proj'), Layout(3, 64))
        self.assertEqual(plan.resolve('mlp.shared_experts.gate_proj'), Layout(6, 32))
        self.assertEqual(plan.resolve('self_attn.q_proj'), Layout(8, 128))
        self.assertEqual(plan.resolve('mlp.gate_proj'), Layout(6, 64))
        for name in ('mlp.gate', 'mlp.router', 'mlp.shared_expert_gate'):
            self.assertIsNone(plan.resolve(name))

    def test_oq3e_metadata_is_authoritative(self):
        q = {'bits': 3, 'group_size': 64, 'mode': 'affine',
             'layer.2.self_attn.q_proj': {'bits': 8, 'group_size': 128},
             'layer.3.mlp.experts': {'bits': 5}, 'mlp.gate': False}
        plan = Plan.from_mlx(q)
        module = SimpleNamespace(to_quantized=True)
        args = plan.predicate('layer.2.self_attn.q_proj', module)
        self.assertEqual(args, {'bits': 8, 'group_size': 128, 'mode': 'affine'})
        self.assertEqual(plan.resolve('layer.3.mlp.experts'), Layout(5, 64))
        self.assertEqual(plan.resolve('layer.4.mlp.experts'), Layout(3, 64))
        self.assertFalse(plan.predicate('mlp.gate', module))
        self.assertFalse(plan.predicate('layer', object()))
        module.scales = object()
        self.assertFalse(plan.predicate('layer', module))
        self.assertIn('bits', q)

    def test_invalid_layouts_and_unsupported_tables(self):
        for args in ((4, 16), (3.0, 64), (True, 32), (7, 128), (4, 128, 'stq'),
                     (4, 64, 'pair1-w16-v1'), (4, 128, 'pair1-w18-v3'),
                     (4, 128, 'spec1-w16'), (6, 128, 'pair1-w16-v1')):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Layout(*args)
        with self.assertRaises(ValueError):
            Plan(None, roles={'expet': Layout(4, 64)})
        with self.assertRaises(ValueError):
            Plan.from_mlx({'bits': 4, 'group_size': 128, 'mode': 'pair1-w16-v1'})
        plan = Plan(Layout(4, 128, 'pair1-w16-v1'))
        self.assertFalse(plan.predicate('proj', SimpleNamespace(to_quantized=True)))


class TestDispatch(unittest.TestCase):
    def setUp(self):
        self.mx = MagicMock()
        modules = {'mlx': SimpleNamespace(core=self.mx), 'mlx.core': self.mx}
        mock_import = patch.dict(sys.modules, modules)
        mock_import.start()
        self.addCleanup(mock_import.stop)
        self.x = SimpleNamespace(shape=(1, 256), dtype=self.mx.bfloat16)

    def test_affine_and_gather_dispatch(self):
        plan = Plan(Layout(8, 128), roles={'expert': Layout(3, 32)})
        w = SimpleNamespace(shape=(128, 64), dtype=self.mx.uint32)
        s = SimpleNamespace(shape=(128, 2))
        plan.matmul('attn', self.x, w, s, s)
        self.mx.quantized_matmul.assert_called_once_with(
            self.x, w, s, s, transpose=True, bits=8, group_size=128, mode='affine')
        w = SimpleNamespace(shape=(16, 128, 24), dtype=self.mx.uint32)
        s = SimpleNamespace(shape=(16, 128, 8))
        ids = object()
        plan.matmul('mlp.experts', self.x, w, s, s, indices=ids)
        self.mx.gather_qmm.assert_called_once_with(
            self.x, w, s, s, rhs_indices=ids, transpose=True, bits=3, group_size=32, mode='affine')
        self.mx.fast.stq_decode.assert_not_called()

    def test_reject_wrong_planes_before_dispatch(self):
        w = SimpleNamespace(shape=(128, 24), dtype=self.mx.uint32)
        s = SimpleNamespace(shape=(128, 4))
        for layout in (Layout(4, 64), Layout(3, 32), None):
            with self.assertRaises(ValueError):
                Plan(layout).matmul('proj', self.x, w, s, s)
        with self.assertRaises(ValueError):
            Plan(Layout(3, 64)).matmul('proj', self.x, w, s)
        self.mx.quantized_matmul.assert_not_called()

    def test_spec1_trunk(self):
        for table in ('spec1-w15', 'spec1-w16'):
            plan = Plan(Layout(6, 128, table))
            t = SimpleNamespace(shape=(12288,))
            u, v = SimpleNamespace(shape=(256,)), SimpleNamespace(shape=(128,))
            plan.matmul('trunk', self.x, t, u, v)
            self.mx.fast.stq_decode.assert_called_with(
                t, u, v, 256, 128, 6, table, out_dtype=self.x.dtype, stream=self.mx.gpu)
            self.mx.matmul.assert_called_with(self.x, self.mx.fast.stq_decode.return_value)
            with self.assertRaises(ValueError):
                plan.matmul('trunk', self.x, t, v, u)

    def test_packed_checkpoint_must_match_the_model_grid(self):
        layout = Layout(4, 128, 'pair1-w16-v1')
        shape = (3, 128, 256)
        t = SimpleNamespace(shape=(3, 16, 8, 64), dtype=self.mx.uint16)
        u = SimpleNamespace(shape=(3, 256), dtype=self.mx.float16)
        v = SimpleNamespace(shape=(3, 128), dtype=self.mx.float16)
        weights = {'bank.trellis': t, 'bank.suh': u, 'bank.svh': v}
        self.assertEqual(mixed._stq_planes(self.mx, 'bank', layout, shape, weights),
                         (t, u, v))
        for bad in (
            {'bank.weight': t}, {'bank.suh': v},
            {'bank.trellis': SimpleNamespace(shape=t.shape, dtype=self.mx.uint32)},
            # Same element count, different tile order.
            {'bank.trellis': SimpleNamespace(shape=(3, 8, 16, 64), dtype=t.dtype)},
            {'bank.svh': SimpleNamespace(shape=v.shape, dtype=self.mx.bfloat16)},
        ):
            with self.assertRaisesRegex(ValueError, 'bank'):
                mixed._stq_planes(self.mx, 'bank', layout, shape, {**weights, **bad})
        del weights['bank.suh']
        with self.assertRaisesRegex(ValueError, 'bank.suh'):
            mixed._stq_planes(self.mx, 'bank', layout, shape, weights)

    def test_prefill_reconstructs_at_most_one_matrix_per_expert(self):
        layout = Layout(4, 128, 'pair1-w16-v1')
        t = MagicMock(shape=(3, 8192))
        u, v = MagicMock(shape=(3, 256)), MagicMock(shape=(3, 128))
        ids = MagicMock(size=128, shape=(128,))
        mixed._stq_matmul(self.mx, layout, self.x, t, u, v, ids, True)
        self.assertEqual(self.mx.fast.stq_decode.call_count, 3)
        self.mx.take.assert_not_called()
        self.mx.gather_mm.assert_called_once_with(
            self.x, self.mx.stack.return_value, rhs_indices=ids, sorted_indices=True)

    def test_verify_reuses_complete_bank_but_reroutes_every_visit(self):
        stats = {}
        cache = mixed._VerifyCache(stats)
        layout = Layout(4, 128, 'pair1-w16-v1')
        t = MagicMock(shape=(3, 8192))
        u, v = MagicMock(shape=(3, 256)), MagicMock(shape=(3, 128))
        self.mx.stack.return_value.nbytes = 3 * 256 * 128 * 2

        def visit(count):
            ids = SimpleNamespace(size=count, shape=(1, count), reshape=MagicMock())
            mixed._stq_matmul(self.mx, layout, self.x, t, u, v, ids, cache=cache)
            return ids

        first, second = visit(6), visit(6)
        self.assertEqual(self.mx.fast.stq_decode.call_count, 3)
        self.assertEqual([c.kwargs['rhs_indices'] for c in self.mx.gather_mm.call_args_list],
                         [first, second])
        visit(2)
        visit(2)
        self.assertEqual(self.mx.fast.stq_decode.call_count, 7)
        self.assertEqual(stats, {'stq_projections': 4, 'stq_decodes': 7, 'stq_reuses': 1})

    def test_verify_cache_respects_byte_budget_and_dtype(self):
        cache = mixed._VerifyCache(None)
        layout = Layout(4, 128, 'pair1-w16-v1')
        t = SimpleNamespace(shape=(8192,))
        u, v = SimpleNamespace(shape=(256,)), SimpleNamespace(shape=(128,))
        self.mx.fast.stq_decode.return_value.nbytes = cache.remaining
        for dtype in (self.mx.bfloat16, self.mx.bfloat16, self.mx.float32, self.mx.float32):
            x = SimpleNamespace(shape=(1, 256), dtype=dtype)
            mixed._stq_matmul(self.mx, layout, x, t, u, v, None, cache=cache)
        self.assertEqual(self.mx.fast.stq_decode.call_count, 3)
        self.assertEqual(cache.remaining, 0)

    def test_pair1_only_decodes_selected_experts(self):
        for bits in (3, 4):
            self.mx.reset_mock()
            plan = Plan(Layout(bits, 128, 'pair1-w16-v1'))
            t = SimpleNamespace(shape=(64, 2048 * bits))
            u, v = SimpleNamespace(shape=(64, 256)), SimpleNamespace(shape=(64, 128))
            ids = MagicMock(size=2, shape=(1, 2))
            plan.matmul('bank', self.x, t, u, v, indices=ids)
            self.assertEqual(self.mx.take.call_args_list,
                             [call(a, ids.reshape.return_value, axis=0) for a in (t, u, v)])
            self.assertEqual(self.mx.fast.stq_decode.call_count, 2)
            self.mx.gather_mm.assert_called_once_with(
                self.x, self.mx.stack.return_value, rhs_indices=self.mx.arange.return_value.reshape.return_value)
            self.mx.gather_qmm.assert_not_called()
