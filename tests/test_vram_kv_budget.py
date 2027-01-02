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


class Dense8BArgs:
    """7B-8B GQA dense shape (32 layers, 8 KV heads, 128 head dim)."""
    num_hidden_layers = 32
    num_key_value_heads = 8
    head_dim = 128


class Qwen9BArgs:
    """9B GQA dense shape (32 layers, 4 KV heads, 256 head dim)."""
    num_hidden_layers = 32
    num_key_value_heads = 4
    head_dim = 256


class Dense12BArgs:
    """12B-13B GQA dense shape (40 layers, 8 KV heads, 128 head dim)."""
    num_hidden_layers = 40
    num_key_value_heads = 8
    head_dim = 128


class OversizedKvArgs:
    """Pathological KV geometry whose cache alone overflows a 6 GB card."""
    num_hidden_layers = 128
    num_key_value_heads = 32
    head_dim = 128


class Fitq6GbQuantProfileTests(unittest.TestCase):
    def test_gtx_1660_super_profile_contract(self):
        profile = vram_kv.GTX_1660_SUPER_6GB_PROFILE
        self.assertEqual(profile.name, "gtx-1660-super-6gb-fitq")
        self.assertEqual(profile.quant, "FITQ")
        self.assertEqual(profile.fallback_quant, "IQ3_XS")
        self.assertAlmostEqual(profile.bits_per_weight, 3.75)
        self.assertEqual(profile.vram_bytes, 6 * GIB)
        self.assertEqual(
            profile.workspace_reserve_bytes,
            vram_kv.DEFAULT_WORKSPACE_RESERVE_BYTES,
        )
        self.assertEqual(
            profile.weight_heap_headroom_bytes,
            64 * vram_kv.MiB,
        )
        self.assertEqual(profile.kv_bits, 8)
        self.assertEqual(profile.kv_group_size, 64)
        self.assertEqual(profile.max_context_tokens, 8192)
        self.assertTrue(profile.allow_hybrid_offload)
        self.assertEqual(
            profile.usable_vram_bytes,
            6 * GIB - profile.workspace_reserve_bytes
            - profile.weight_heap_headroom_bytes,
        )

    def test_profile_for_vram_matches_6gb_discrete_cards_only(self):
        for vram in (11 * GIB // 2, 6_000_000_000, 6 * GIB):
            self.assertEqual(
                vram_kv.profile_for_vram(vram),
                vram_kv.GTX_1660_SUPER_6GB_PROFILE,
            )
        # Unified memory and non-6 GB discrete cards do not claim the 6 GB profile.
        self.assertIsNone(vram_kv.profile_for_vram(6 * GIB, unified_memory=True))
        self.assertIsNone(vram_kv.profile_for_vram(4 * GIB))
        self.assertIsNone(vram_kv.profile_for_vram(8 * GIB))
        self.assertIsNone(vram_kv.profile_for_vram(0))
        self.assertIsNone(vram_kv.profile_for_vram(-1))
        self.assertIsNone(vram_kv.profile_for_vram(True))

    def test_quant_profile_rejects_illegal_configurations(self):
        from dataclasses import replace

        base = vram_kv.GTX_1660_SUPER_6GB_PROFILE
        with self.assertRaises(ValueError):
            replace(base, quant="UNKNOWN")
        with self.assertRaises(ValueError):
            replace(base, fallback_quant="Q4_K_M")  # heavier than FITQ
        with self.assertRaises(ValueError):
            replace(base, vram_bytes=0)
        with self.assertRaises(ValueError):
            replace(base, workspace_reserve_bytes=6 * GIB)
        with self.assertRaises(ValueError):
            replace(base, kv_bits=0)
        with self.assertRaises(ValueError):
            replace(base, kv_group_size=0)
        with self.assertRaises(ValueError):
            replace(base, max_context_tokens=0)

    def test_quant_weights_bytes_ordering_and_validation(self):
        n = 9_000_000_000
        iq3 = vram_kv.quant_weights_bytes(n, "IQ3_XS")
        fitq = vram_kv.quant_weights_bytes(n, "FITQ")
        q3 = vram_kv.quant_weights_bytes(n, "Q3_K_M")
        q4 = vram_kv.quant_weights_bytes(n, "Q4_K_M")
        self.assertLess(iq3, fitq)
        self.assertLess(fitq, q3)
        self.assertLess(q3, q4)
        self.assertEqual(fitq, ((n + 31) // 32) * 15)
        with self.assertRaises(ValueError):
            vram_kv.quant_weights_bytes(0, "FITQ")
        with self.assertRaises(ValueError):
            vram_kv.quant_weights_bytes(n, "NO_SUCH_QUANT")

    def test_8b_and_9b_fitq_fit_whole_in_6gb_zero_oom_at_max_context(self):
        profile = vram_kv.GTX_1660_SUPER_6GB_PROFILE
        for args, params in ((Dense8BArgs(), 8_000_000_000),
                             (Qwen9BArgs(), 9_000_000_000)):
            plan = vram_kv.plan_vram_kv_budget(args, num_params=params)
            self.assertIsNotNone(plan)
            self.assertTrue(plan.fits)
            self.assertEqual(plan.quant, "FITQ")
            self.assertFalse(plan.hybrid_offload)
            self.assertEqual(plan.host_weight_bytes, 0)
            self.assertEqual(plan.card_weight_bytes, plan.total_weight_bytes)
            self.assertEqual(plan.max_context_tokens, 8192)
            self.assertGreaterEqual(plan.context_cap_tokens, 8192)
            self.assertGreaterEqual(plan.headroom_bytes, 0)
            self.assertLessEqual(plan.peak_vram_bytes, 6 * GIB)
            self.assertEqual(plan.hybrid_env(), {})
            # Verify directly against kv_context_cap + budget_report at max context.
            cap = vram_kv.kv_context_cap(
                6 * GIB - profile.weight_heap_headroom_bytes,
                plan.card_weight_bytes,
                plan.kv_bytes_per_token,
                workspace_reserve_bytes=profile.workspace_reserve_bytes,
            )
            self.assertEqual(cap, plan.context_cap_tokens)
            ok, _ = vram_kv.budget_report(
                plan.kv_bytes_per_token, cap, 6144, 2048)
            self.assertTrue(ok)

    def test_q4_k_m_9b_exceeds_whole_card_where_fitq_fits(self):
        from dataclasses import replace

        no_hybrid = replace(
            vram_kv.GTX_1660_SUPER_6GB_PROFILE, allow_hybrid_offload=False)
        fitq_plan = vram_kv.plan_vram_kv_budget(
            Qwen9BArgs(), profile=no_hybrid, num_params=9_000_000_000,
            quant="FITQ",
        )
        q4_plan = vram_kv.plan_vram_kv_budget(
            Qwen9BArgs(), profile=no_hybrid, num_params=9_000_000_000,
            quant="Q4_K_M",
        )
        self.assertTrue(fitq_plan.fits)
        self.assertFalse(q4_plan.fits)
        self.assertGreater(q4_plan.peak_vram_bytes, 6 * GIB)

    def test_12b_fitq_uses_hybrid_offload_and_stays_zero_oom_at_max_context(self):
        profile = vram_kv.GTX_1660_SUPER_6GB_PROFILE
        plan = vram_kv.plan_vram_kv_budget(
            Dense12BArgs(), num_params=12_000_000_000)
        self.assertIsNotNone(plan)
        self.assertTrue(plan.fits)
        self.assertEqual(plan.quant, "FITQ")
        self.assertTrue(plan.hybrid_offload)
        self.assertGreater(plan.card_weight_bytes, 0)
        self.assertGreater(plan.host_weight_bytes, 0)
        self.assertEqual(
            plan.card_weight_bytes + plan.host_weight_bytes,
            plan.total_weight_bytes,
        )
        # C++ inference_weights.h invariant: card weights + hybrid KV reserve
        # + 64 MiB headroom fit inside the 6 GiB device-local heap.
        self.assertLessEqual(
            plan.card_weight_bytes + plan.hybrid_kv_reserve_bytes
            + profile.weight_heap_headroom_bytes,
            6 * GIB,
        )
        self.assertLessEqual(plan.peak_vram_bytes, 6 * GIB)
        self.assertGreaterEqual(plan.context_cap_tokens, 8192)
        env = plan.hybrid_env()
        self.assertEqual(env["MLX_OMARCHY_HYBRID_OFFLOAD"], "1")
        self.assertEqual(
            int(env["MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES"]),
            plan.hybrid_kv_reserve_bytes,
        )
        # At max context (8192) budget_report passes; 1 token past cap refuses.
        ok_at_max, _ = vram_kv.budget_report(
            plan.kv_bytes_per_token, plan.context_cap_tokens, 8192, 0)
        ok_past_cap, _ = vram_kv.budget_report(
            plan.kv_bytes_per_token, plan.context_cap_tokens,
            plan.context_cap_tokens, 1)
        self.assertTrue(ok_at_max)
        self.assertFalse(ok_past_cap)

    def test_vram_pressure_steps_down_to_iq3_xs_before_hybrid_offload(self):
        # 5500 MiB free on a 6 GB card: 9B FITQ (~4023 MiB) would overflow
        # whole-card budget with 8192 Q8 KV, so fallback IQ3_XS (~3755 MiB)
        # stays wholly resident in VRAM without OOM.
        free_5500_mib = 5500 * vram_kv.MiB
        plan = vram_kv.plan_vram_kv_budget(
            Qwen9BArgs(),
            num_params=9_000_000_000,
            device_local_memory=free_5500_mib,
        )
        self.assertIsNotNone(plan)
        self.assertTrue(plan.fits)
        self.assertEqual(plan.quant, "IQ3_XS")
        self.assertFalse(plan.hybrid_offload)
        self.assertLessEqual(plan.peak_vram_bytes, free_5500_mib)
        self.assertGreaterEqual(plan.context_cap_tokens, 8192)

    def test_oversized_kv_cache_is_refused_before_oom(self):
        plan = vram_kv.plan_vram_kv_budget(
            OversizedKvArgs(), num_params=4_000_000_000)
        self.assertIsNotNone(plan)
        self.assertFalse(plan.fits)
        self.assertEqual(plan.card_weight_bytes, 0)
        self.assertLess(plan.context_cap_tokens, 8192)
        self.assertLess(plan.headroom_bytes, 0)
        self.assertEqual(plan.hybrid_env(), {})

    def test_zero_card_weight_room_is_refused_even_when_kv_alone_fits(self):
        profile = vram_kv.GTX_1660_SUPER_6GB_PROFILE
        kv_per_tok = vram_kv.kv_bytes_per_token(
            Dense8BArgs(), kv_bits=profile.kv_bits,
            kv_group_size=profile.kv_group_size)
        exact_kv_only_vram = (
            profile.workspace_reserve_bytes
            + profile.weight_heap_headroom_bytes
            + (profile.max_context_tokens + profile.growth_block_tokens)
            * kv_per_tok
        )
        plan = vram_kv.plan_vram_kv_budget(
            Dense8BArgs(),
            num_params=8_000_000_000,
            device_local_memory=exact_kv_only_vram,
        )
        self.assertIsNotNone(plan)
        self.assertEqual(plan.card_weight_bytes, 0)
        self.assertFalse(plan.fits)
        self.assertEqual(plan.hybrid_env(), {})

    def test_unknown_model_geometry_returns_none(self):
        self.assertIsNone(
            vram_kv.plan_vram_kv_budget(object(), num_params=8_000_000_000))

    def test_explicit_weights_bytes_override_and_missing_size_refusal(self):
        plan = vram_kv.plan_vram_kv_budget(
            Dense8BArgs(), weights_bytes=3_600_000_000)
        self.assertIsNotNone(plan)
        self.assertTrue(plan.fits)
        self.assertEqual(plan.total_weight_bytes, 3_600_000_000)
        self.assertLessEqual(plan.peak_vram_bytes, 6 * GIB)
        with self.assertRaises(ValueError):
            vram_kv.plan_vram_kv_budget(Dense8BArgs())


if __name__ == "__main__":
    unittest.main()
