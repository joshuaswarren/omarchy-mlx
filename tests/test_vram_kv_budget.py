"""VRAM KV budget (G27): the zero-OOM context cap arithmetic.

A 7B-13B FITQ model on a 6 GB discrete card keeps its KV cache in the
device-local heap next to the card-resident weights. A context sized past
the remainder dies mid-decode with an allocation error, so both callers
(bench_decode.py and the serve CLI) derive the cap from
serve/mlx_omarchy_serve/vram_kv.py. These tests pin that arithmetic: the
bytes-per-token formulas for plain and quantized KV, the cap subtraction,
the UNKNOWN-input behavior (skip loudly, never assume), and the serve
clamp helper's backend and missing-counter guards.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "serve"))

from mlx_omarchy_serve import vram_kv  # noqa: E402

GIB = 1024 ** 3


class StubArgs:
    num_hidden_layers = 36
    num_key_value_heads = 8
    head_dim = 128


class FullArgs(StubArgs):
    hidden_size = 4096
    num_attention_heads = 32
    num_key_value_heads = None  # falls back to attention heads


class KvBytesPerTokenTests(unittest.TestCase):
    def test_float16_kv_formula(self):
        # 36 layers x (K and V) x 8 kv heads x 128 head dim x 2 bytes.
        self.assertEqual(
            vram_kv.kv_bytes_per_token(StubArgs()), 36 * 2 * 8 * 128 * 2)

    def test_kv_heads_fall_back_to_attention_heads(self):
        self.assertEqual(
            vram_kv.kv_bytes_per_token(FullArgs()),
            36 * 2 * 32 * 128 * 2)

    def test_head_dim_falls_back_to_hidden_over_heads(self):
        class HiddenArgs:
            num_hidden_layers = 36
            num_key_value_heads = 8
            hidden_size = 4096
            num_attention_heads = 32

        self.assertEqual(
            vram_kv.kv_bytes_per_token(HiddenArgs()), 36 * 2 * 8 * 128 * 2)

    def test_quantized_kv_formula(self):
        # Payload at bits/8 per element plus f32 scale+bias per group,
        # for K and for V, across every layer.
        expected = int(36 * 2 * (8 * 128 * (8 / 8) + (8 * 128) / 64 * 8))
        self.assertEqual(
            vram_kv.kv_bytes_per_token(StubArgs(), kv_bits=8), expected)

    def test_quantized_requires_a_group_size(self):
        self.assertIsNone(
            vram_kv.kv_bytes_per_token(StubArgs(), kv_bits=8,
                                       kv_group_size=0))

    def test_unknown_config_is_none(self):
        self.assertIsNone(vram_kv.kv_bytes_per_token(object()))
        args = StubArgs()
        args.num_hidden_layers = 0
        self.assertIsNone(vram_kv.kv_bytes_per_token(args))


class KvContextCapTests(unittest.TestCase):
    KV = vram_kv.kv_bytes_per_token(StubArgs())

    def test_cap_subtracts_weights_and_reserve(self):
        cap = vram_kv.kv_context_cap(6 * GIB, 4 * GIB, self.KV)
        self.assertEqual(cap, (1 * GIB) // self.KV - 256)

    def test_no_room_returns_zero_never_negative(self):
        self.assertEqual(vram_kv.kv_context_cap(6 * GIB, 6 * GIB, self.KV), 0)
        self.assertEqual(
            vram_kv.kv_context_cap(4 * GIB, 5 * GIB, self.KV), 0)

    def test_remainder_smaller_than_a_growth_block_is_zero(self):
        # A positive remainder that holds fewer than the 256-token growth
        # block must cap at 0, never go negative (the serve clamp would
        # hand a negative context downstream).
        weights = 6 * GIB - vram_kv.DEFAULT_WORKSPACE_RESERVE_BYTES - 1000
        self.assertEqual(vram_kv.kv_context_cap(6 * GIB, weights, self.KV), 0)
        weights = (6 * GIB - vram_kv.DEFAULT_WORKSPACE_RESERVE_BYTES
                   - 200 * self.KV)
        self.assertEqual(vram_kv.kv_context_cap(6 * GIB, weights, self.KV), 0)

    def test_unknown_inputs_are_none(self):
        # No heap identity.
        self.assertIsNone(vram_kv.kv_context_cap(0, 0, self.KV))
        # Weights UNKNOWN (an older wheel without the counter).
        self.assertIsNone(vram_kv.kv_context_cap(6 * GIB, None, self.KV))
        # KV estimate UNKNOWN (config missing shapes).
        self.assertIsNone(vram_kv.kv_context_cap(6 * GIB, 0, None))


class BudgetReportTests(unittest.TestCase):
    def test_within_budget_is_ok(self):
        ok, line = vram_kv.budget_report(1024, 1000, 512, 488)
        self.assertTrue(ok)
        self.assertIn("cap 1000 tokens", line)

    def test_over_budget_refuses_with_the_cap(self):
        ok, line = vram_kv.budget_report(1024, 1000, 512, 489)
        self.assertFalse(ok)
        self.assertIn("REFUSED", line)
        self.assertIn("1001", line)


class FakeEntry:
    def __init__(self, kv_per_tok=147456):
        self.entry = {"memory": {"kv_bytes_per_token": kv_per_tok}}


class FakeResolvedNone:
    entry = None


class ApplyVramKvCapTests(unittest.TestCase):
    def setUp(self):
        from mlx_omarchy_serve import __main__ as serve_main
        self.serve_main = serve_main

    def test_non_mlxlm_backend_untouched(self):
        self.assertEqual(
            self.serve_main.apply_vram_kv_cap(FakeEntry(), 4096, "module"),
            4096)

    def test_no_entry_untouched(self):
        self.assertEqual(
            self.serve_main.apply_vram_kv_cap(FakeResolvedNone(), 4096,
                                              "mlx-lm"),
            4096)

    def test_no_kv_estimate_untouched(self):
        self.assertEqual(
            self.serve_main.apply_vram_kv_cap(FakeEntry(kv_per_tok=None),
                                              4096, "mlx-lm"),
            4096)

    def _patched_device_info(self, unified, heap, weights):
        info = {"unified_memory": unified}
        if heap is not None:
            info["device_local_memory"] = heap
        if weights is not None:
            info["device_local_weight_memory"] = weights
        return info

    def _call_with_device_info(self, info, context, entry=None):
        """Run apply_vram_kv_cap with a fake mlx.core module installed.

        The helper imports mlx lazily inside the call (planning must work
        without mlx), so the fake modules replace sys.modules entries for
        the duration.
        """
        import types

        fake_core = types.ModuleType("mlx.core")
        fake_core.device_info = lambda: info
        fake_mlx = types.ModuleType("mlx")
        fake_mlx.core = fake_core
        modules = {"mlx": fake_mlx, "mlx.core": fake_core}
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(self.serve_main, "warn") as warn:
            got = self.serve_main.apply_vram_kv_cap(
                entry or FakeEntry(), context, "mlx-lm")
        return got, warn

    def test_discrete_cap_clamps_the_context(self):
        kv = 147456
        # 6 GiB heap, 4 GiB weights, 1 GiB reserve: the cap the vram_kv
        # tests pin, applied to an over-budget served context.
        expected = (1 * GIB) // kv - 256
        info = self._patched_device_info(False, 6 * GIB, 4 * GIB)
        got, warn = self._call_with_device_info(info, 32768)
        self.assertEqual(got, expected)
        self.assertTrue(warn.called)
        self.assertIn("clamping context", warn.call_args[0][0])

    def test_larger_cap_leaves_the_context_alone(self):
        info = self._patched_device_info(False, 64 * GIB, 4 * GIB)
        got, warn = self._call_with_device_info(info, 4096)
        self.assertEqual(got, 4096)
        self.assertFalse(warn.called)

    def test_unified_memory_skips_the_cap(self):
        info = self._patched_device_info(True, 6 * GIB, 4 * GIB)
        got, warn = self._call_with_device_info(info, 4096)
        self.assertEqual(got, 4096)
        self.assertFalse(warn.called)

    def test_missing_weight_counter_skips_loudly(self):
        info = self._patched_device_info(False, 6 * GIB, None)
        info.pop("device_local_weight_memory", None)
        got, warn = self._call_with_device_info(info, 4096)
        self.assertEqual(got, 4096)
        self.assertTrue(warn.called)
        self.assertIn("UNKNOWN", warn.call_args[0][0])


if __name__ == "__main__":
    unittest.main()
