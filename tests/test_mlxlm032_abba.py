"""Offline tests for the stock mlx-lm 0.32 ABBA guard runner.

Stdlib only, no mlx/mlx_lm import: the leg script imports mlx inside
main() only, so its pure helpers are testable anywhere. Covers the
observable contracts the harness relies on: exact-token prompt
construction, decode tok/s excluding TTFT and the initial token,
content-vs-final digests, per-request id echo, ABBA leg plan, arm->env
mapping, and identity/parity refusals on synthetic leg JSON.
"""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import mlxlm032_abba as harness  # noqa: E402
import mlxlm032_abba_leg as leg  # noqa: E402


class FakeTokenizer:
    """`<space>word` = 1 token, bare word = 1 token, like Qwen BPE."""

    def __init__(self):
        self.calls = 0

    def encode(self, text):
        self.calls += 1
        return text.split(" ") if text else []


class ExactPromptTests(unittest.TestCase):
    def test_lands_exactly_on_n_tokens(self):
        tok = FakeTokenizer()
        text = leg.build_exact_prompt(tok, 16, "Write a story.", " counter")
        self.assertEqual(len(tok.encode(text)), 16)
        self.assertTrue(text.startswith("Write a story."))

    def test_repeated_calls_stay_deterministic(self):
        tok = FakeTokenizer()
        a = leg.build_exact_prompt(tok, 32, "Write a story.", " counter")
        b = leg.build_exact_prompt(tok, 32, "Write a story.", " counter")
        self.assertEqual(a, b)

    def test_each_append_adds_one_token(self):
        tok = FakeTokenizer()
        text = leg.build_exact_prompt(tok, 4096 % 64 + 8, "seed", " x")
        self.assertEqual(len(tok.encode(text)), 4096 % 64 + 8)

    def test_refuses_seed_already_too_long(self):
        with self.assertRaises(leg.LegFailure) as ctx:
            leg.build_exact_prompt(FakeTokenizer(), 2, "a b c", " x")
        self.assertEqual(ctx.exception.code, 5)

    def test_refuses_multi_token_fill(self):
        with self.assertRaises(leg.LegFailure) as ctx:
            leg.build_exact_prompt(FakeTokenizer(), 6, "a", " long words")
        self.assertEqual(ctx.exception.code, 5)

    def test_refuses_noop_fill(self):
        with self.assertRaises(leg.LegFailure) as ctx:
            leg.build_exact_prompt(FakeTokenizer(), 6, "a", "")
        self.assertEqual(ctx.exception.code, 5)


class DecodeThroughputTests(unittest.TestCase):
    def test_excludes_ttft_and_initial_token(self):
        # 1s to first token (TTFT), then 9 more tokens in 2s -> 4.5 tok/s.
        rate = leg.decode_tok_s(10, 0.0, 2.0)
        self.assertEqual(rate, 4.5)

    def test_single_token_or_zero_window_has_no_rate(self):
        self.assertIsNone(leg.decode_tok_s(1, 0.0, 1.0))
        self.assertIsNone(leg.decode_tok_s(5, 1.0, 1.0))

    def test_aggregate_sums_decodes_over_union_window(self):
        # Two streams: 31 decoded tokens over 2s and 31 over 2s ending at
        # the same time, staggered starts: union window is 3s.
        reqs = [{"n_tokens": 32, "t_first": 0.0, "t_last": 2.0},
                {"n_tokens": 32, "t_first": 1.0, "t_last": 3.0}]
        # sum(n_i-1)=62 over [0,3] -> 62/3
        self.assertAlmostEqual(leg.aggregate_decode_tok_s(reqs), 62 / 3)

    def test_aggregate_single_request_matches_per_stream(self):
        reqs = [{"n_tokens": 32, "t_first": 5.0, "t_last": 7.0}]
        self.assertAlmostEqual(leg.aggregate_decode_tok_s(reqs),
                               leg.decode_tok_s(32, 5.0, 7.0))

    def test_aggregate_empty_or_degenerate_is_none(self):
        self.assertIsNone(leg.aggregate_decode_tok_s([]))
        self.assertIsNone(leg.aggregate_decode_tok_s(
            [{"n_tokens": 1, "t_first": 0.0, "t_last": 9.0}]))
        self.assertIsNone(leg.aggregate_decode_tok_s(
            [{"n_tokens": 32, "t_first": 1.0, "t_last": 1.0}]))


class CaptureDigestTests(unittest.TestCase):
    @staticmethod
    def _resp(**kw):
        base = dict(token=1, text="a", finish_reason=None, logprob=-0.5,
                    top_tokens=None, id=None, request_id=None)
        return SimpleNamespace(**{**base, **kw})

    @staticmethod
    def _cap(**kw):
        return leg.capture_response(CaptureDigestTests._resp(**kw))

    def test_final_digest_ignores_segment_boundaries(self):
        # Same token count, same final text; only the per-response text
        # chunking differs (async detok), so the final digest matches.
        a = [self._cap(text="hel"), self._cap(token=2, text="lo",
                                              finish_reason="stop")]
        b = [self._cap(text="hello"), self._cap(token=2, text="",
                                                finish_reason="stop")]
        self.assertEqual(leg.final_digest(a), leg.final_digest(b))
        self.assertNotEqual(leg.content_digest(a), leg.content_digest(b))

    def test_final_digest_moves_with_any_content(self):
        a = [self._cap(text="a", finish_reason="stop")]
        b = [self._cap(text="a", finish_reason="length")]
        self.assertNotEqual(leg.final_digest(a), leg.final_digest(b))
        c = [self._cap(token=9, text="a", finish_reason="stop")]
        self.assertNotEqual(leg.final_digest(a), leg.final_digest(c))

    def test_content_digest_is_boundary_sensitive(self):
        a = [self._cap(text="hel"), self._cap(token=2, text="lo",
                                              finish_reason="stop")]
        b = [self._cap(text="hello", finish_reason="stop")]
        self.assertNotEqual(leg.content_digest(a), leg.content_digest(b))

    def test_id_echo_is_compared(self):
        a = [self._cap(id=7)]
        b = [self._cap(id=8)]
        self.assertNotEqual(leg.content_digest(a), leg.content_digest(b))
        self.assertEqual(leg.ids_of(self._resp(id=7)),
                         leg.ids_of(self._resp(id=7)))

    def test_top_tokens_normalize_to_jsonable(self):
        cap = leg.capture_response(
            self._resp(top_tokens=[{"token": 5, "logprob": -1.0,
                                    "text": "x", "extra": 1}]))
        json.dumps(cap)
        self.assertEqual(cap["top_tokens"],
                         [{"token": 5, "logprob": -1.0, "text": "x"}])


class PlanAndEnvTests(unittest.TestCase):
    def test_abba_order_per_scenario(self):
        plan = harness.leg_plan([1, 4])
        self.assertEqual([p[0] for p in plan],
                         ["1A", "2B", "3B", "4A", "5A", "6B", "7B", "8A"])
        self.assertEqual([p[1] for p in plan], [1, 1, 1, 1, 4, 4, 4, 4])
        self.assertEqual([p[2] for p in plan],
                         ["A", "B", "B", "A", "A", "B", "B", "A"])

    def test_arm_env_mapping(self):
        self.assertEqual(
            harness.arm_env("A", {})["MLX_OMARCHY_SERVER_ROLLING_BATCH"], "0")
        self.assertEqual(
            harness.arm_env("A", {})["MLX_OMARCHY_SERVER_ASYNC_DETOKENIZE"],
            "0")
        self.assertEqual(
            harness.arm_env("B", {})["MLX_OMARCHY_SERVER_ROLLING_BATCH"], "1")
        self.assertEqual(
            harness.arm_env("B", {})["MLX_OMARCHY_SERVER_ASYNC_DETOKENIZE"],
            "1")


def synth_leg(arm, conc, final_sha, content_sha, ctx=None):
    return {
        "arm": arm,
        "env": {"MLX_OMARCHY_SERVER_ROLLING_BATCH": harness.ARMS[arm][0],
                "MLX_OMARCHY_SERVER_ASYNC_DETOKENIZE": harness.ARMS[arm][1]},
        "flags_wired": {"MLX_OMARCHY_SERVER_ROLLING_BATCH": True,
                        "MLX_OMARCHY_SERVER_ASYNC_DETOKENIZE": True},
        "provenance": "provenance: match",
        "wheel": {"dist": "mlx-omarchy", "version": "20.9",
                  "mx_version": "0.32.2"},
        "mlx_lm": {"version": "0.32.0",
                   "server_sha256": "abc",
                   "package_dir": "/site/mlx_lm"},
        "scenario": {"concurrency": conc, "prompt_sha256": "p"},
        "requests": [
            {"index": 0, "final_sha": final_sha[0],
             "ctx": ctx or {"ctx_id": None, "ctx_request_id": None}},
            {"index": 1, "final_sha": final_sha[1],
             "ctx": ctx or {"ctx_id": None, "ctx_request_id": None}},
        ],
        "content_digest": content_sha,
        "final_digest": final_sha[0] + final_sha[1],
        "rep_aggregate_decode_tok_s": [40.0 if arm == "A" else 80.0],
        "aggregate_decode_tok_s_mean": 40.0 if arm == "A" else 80.0,
        "decode_tok_s_mean": 40.0 if arm == "A" else 80.0,
        "ttft_s_mean": 0.5 if arm == "A" else 0.25,
        "tokens_total": 64,
        "rep_wall_s": [1.0, 1.0, 1.0],
    }


class RefusalTests(unittest.TestCase):
    def test_matching_legs_produce_no_refusals(self):
        rows = [synth_leg("A", 1, ("x", "y"), "c1"),
                synth_leg("B", 1, ("x", "y"), "c1"),
                synth_leg("B", 1, ("x", "y"), "c1"),
                synth_leg("A", 1, ("x", "y"), "c1")]
        self.assertEqual(harness.identity_refusals(rows), [])
        self.assertEqual(harness.parity_refusals(rows), [])

    def test_wheel_mismatch_refuses(self):
        rows = [synth_leg("A", 1, ("x", "y"), "c1"),
                synth_leg("B", 1, ("x", "y"), "c1")]
        rows[1]["wheel"]["version"] = "other-wheel"
        self.assertTrue(any("wheel" in r
                            for r in harness.identity_refusals(rows)))

    def test_installed_mlxlm_digest_mismatch_refuses(self):
        rows = [synth_leg("A", 1, ("x", "y"), "c1"),
                synth_leg("B", 1, ("x", "y"), "c1")]
        rows[1]["mlx_lm"]["server_sha256"] = "different"
        self.assertTrue(any("server.py sha256" in r
                            for r in harness.identity_refusals(rows)))

    def test_wrong_arm_env_refuses(self):
        rows = [synth_leg("A", 1, ("x", "y"), "c1")]
        rows[0]["env"]["MLX_OMARCHY_SERVER_ASYNC_DETOKENIZE"] = "1"
        self.assertTrue(any("env" in r
                            for r in harness.identity_refusals(rows)))

    def test_unwired_flags_refuse(self):
        rows = [synth_leg("A", 1, ("x", "y"), "c1"),
                synth_leg("B", 1, ("x", "y"), "c1")]
        rows[0]["flags_wired"] = {"MLX_OMARCHY_SERVER_ROLLING_BATCH": False,
                                  "MLX_OMARCHY_SERVER_ASYNC_DETOKENIZE": True}
        self.assertTrue(any("does not reference" in r
                            for r in harness.identity_refusals(rows)))

    def test_parity_mismatch_lists_conc_and_request(self):
        rows = [synth_leg("A", 4, ("x", "y"), "c1"),
                synth_leg("B", 4, ("z", "y"), "c1"),
                synth_leg("B", 4, ("z", "y"), "c1"),
                synth_leg("A", 4, ("x", "y"), "c1")]
        refusals = harness.parity_refusals(rows)
        self.assertTrue(any("conc 4" in r and "final digest" in r
                            for r in refusals))
        self.assertTrue(any("request 0" in r for r in refusals))
        self.assertFalse(any("request 1" in r for r in refusals))

    def test_id_echo_mismatch_refuses(self):
        rows = [synth_leg("A", 1, ("x", "y"), "c1",
                          ctx={"ctx_id": 1, "ctx_request_id": None}),
                synth_leg("B", 1, ("x", "y"), "c1",
                          ctx={"ctx_id": 2, "ctx_request_id": None}),
                synth_leg("B", 1, ("x", "y"), "c1",
                          ctx={"ctx_id": 2, "ctx_request_id": None}),
                synth_leg("A", 1, ("x", "y"), "c1",
                          ctx={"ctx_id": 1, "ctx_request_id": None})]
        self.assertTrue(any("id echoes" in r
                            for r in harness.parity_refusals(rows)))

    def test_stream_digest_difference_is_note_only(self):
        rows = [synth_leg("A", 1, ("x", "y"), "c1"),
                synth_leg("B", 1, ("x", "y"), "c1"),
                synth_leg("B", 1, ("x", "y"), "c2"),
                synth_leg("A", 1, ("x", "y"), "c2")]
        self.assertEqual(harness.parity_refusals(rows), [])


class LegArgvTests(unittest.TestCase):
    """The harness forwards leg knobs, prefill policy included."""

    @staticmethod
    def _args(**kw):
        base = dict(python="py", model="/m", outdir="/o", concurrencies="1,4",
                    reps=1, prompt_tokens=4096, max_tokens=32, min_tokens=32,
                    logprobs=False, expect_arch="honeykrisp,borealis",
                    prefill_step_size=512, request_timeout=600.0,
                    check_only=False)
        return SimpleNamespace(**{**base, **kw})

    def test_prefill_step_size_is_forwarded(self):
        argv = harness.leg_argv(self._args(), "1A", 1, "A")
        self.assertIn("--prefill-step-size", argv)
        self.assertEqual(argv[argv.index("--prefill-step-size") + 1], "512")

    def test_prefill_step_size_forwarded_value(self):
        argv = harness.leg_argv(
            self._args(prefill_step_size=256), "1A", 1, "A")
        self.assertEqual(argv[argv.index("--prefill-step-size") + 1], "256")

    def test_reps_and_tokens_forwarded(self):
        argv = harness.leg_argv(
            self._args(reps=1, max_tokens=32), "1A", 1, "A")
        self.assertEqual(argv[argv.index("--reps") + 1], "1")
        self.assertEqual(argv[argv.index("--max-tokens") + 1], "32")
        self.assertEqual(argv[argv.index("--concurrency") + 1], "1")

    def test_arm_positional_and_flag(self):
        argv = harness.leg_argv(self._args(), "2B", 4, "B")
        self.assertIn("--arm", argv)
        self.assertEqual(argv[argv.index("--arm") + 1], "B")
        self.assertIn("--concurrency", argv)
        self.assertEqual(argv[argv.index("--concurrency") + 1], "4")


class VulkanIdentityTests(unittest.TestCase):
    """Fail-closed proof: allowlisted arch + capability-report api_version;
    a literal 'vulkan' substring is NOT required (device_info.cpp may
    omit it for matching drivers)."""

    ALLOW = "honeykrisp,borealis"

    def test_arch_plus_api_version_is_proof(self):
        self.assertIsNone(leg.vulkan_identity_refusal(
            {"architecture": "borealis", "api_version": "1.3.6",
             "driver": "Borealis (Aurora)"}, self.ALLOW))

    def test_arch_plus_api_version_without_driver_is_proof(self):
        self.assertIsNone(leg.vulkan_identity_refusal(
            {"architecture": "honeykrisp", "api_version": "1.3"},
            self.ALLOW))

    def test_missing_api_version_fails_closed(self):
        refusal = leg.vulkan_identity_refusal(
            {"architecture": "borealis", "driver": "Borealis"}, self.ALLOW)
        self.assertIsNotNone(refusal)
        self.assertIn("api_version", refusal)

    def test_blank_api_version_fails_closed(self):
        self.assertIsNotNone(leg.vulkan_identity_refusal(
            {"architecture": "borealis", "api_version": "   "}, self.ALLOW))

    def test_cpu_architecture_fails_closed(self):
        refusal = leg.vulkan_identity_refusal(
            {"architecture": "cpu", "api_version": "1.3"}, self.ALLOW)
        self.assertIn("cpu", refusal)

    def test_missing_architecture_fails_closed(self):
        self.assertIsNotNone(leg.vulkan_identity_refusal(
            {"api_version": "1.3"}, self.ALLOW))

    def test_non_allowlisted_driver_fails_closed(self):
        refusal = leg.vulkan_identity_refusal(
            {"architecture": "borealis", "api_version": "1.3",
             "driver": "llvmpipe"}, self.ALLOW)
        self.assertIn("llvmpipe", refusal)

    def test_vulkan_substring_not_required(self):
        info = {"architecture": "borealis", "api_version": "1.3.6",
                "driver": "Borealis"}
        self.assertIsNone(leg.vulkan_identity_refusal(info, self.ALLOW))
        self.assertNotIn("vulkan", json.dumps(info).lower())

    def test_allowlist_is_configurable(self):
        self.assertIsNone(leg.vulkan_identity_refusal(
            {"architecture": "foo", "api_version": "1"}, "foo"))
        self.assertIsNotNone(leg.vulkan_identity_refusal(
            {"architecture": "foo", "api_version": "1"}, self.ALLOW))


class SummaryTests(unittest.TestCase):
    def test_decode_ratio_and_means_use_aggregate(self):
        rows = [synth_leg("A", 1, ("x", "y"), "c1"),
                synth_leg("B", 1, ("x", "y"), "c1"),
                synth_leg("B", 1, ("x", "y"), "c1"),
                synth_leg("A", 1, ("x", "y"), "c1")]
        summary = harness.summarize(rows)
        self.assertEqual(summary["1"]["decode_B_over_A"], 2.0)
        self.assertEqual(summary["1"]["per_arm"]["A"]["aggregate_decode_tok_s"],
                         40.0)
        self.assertEqual(summary["1"]["per_arm"]["B"]["ttft_s"], 0.25)

    def test_aggregate_differs_from_stream_mean_when_mixed(self):
        # Aggregate (rep-level) and per-stream means are distinct fields;
        # the ABBA ratio must come from the aggregate only.
        rows = [synth_leg("A", 4, ("x", "y"), "c1"),
                synth_leg("B", 4, ("x", "y"), "c1")]
        rows[0]["aggregate_decode_tok_s_mean"] = 100.0
        rows[1]["aggregate_decode_tok_s_mean"] = 150.0
        rows[0]["decode_tok_s_mean"] = 30.0
        rows[1]["decode_tok_s_mean"] = 40.0
        summary = harness.summarize(rows)
        self.assertAlmostEqual(summary["4"]["decode_B_over_A"], 1.5)


class FlagScanTests(unittest.TestCase):
    def test_scan_finds_flags_in_installed_tree(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "mlx_lm"
            pkg.mkdir()
            (pkg / "server.py").write_text(
                "x = os.environ.get('MLX_OMARCHY_SERVER_ROLLING_BATCH')")
            hits = leg.scan_installed_flags(pkg)
            self.assertTrue(hits[leg.FLAG_ROLLING])
            self.assertFalse(hits[leg.FLAG_ASYNC])

    def test_scan_empty_tree_refuses_nothing_wired(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            hits = leg.scan_installed_flags(Path(td))
            self.assertFalse(any(hits.values()))


class CliArgsTests(unittest.TestCase):
    def test_stock_defaults_and_none_fallback(self):
        ns = leg.make_cli_args("/models/m", 4, 10, 2048)
        self.assertEqual(ns.decode_concurrency, 4)
        self.assertEqual(ns.prompt_concurrency, 4)
        self.assertEqual(ns.model, "/models/m")
        self.assertIsNone(ns.some_patched_only_field)

    def test_greedy_defaults_are_stock(self):
        ns = leg.make_cli_args("/m", 1, 10, 2048)
        self.assertEqual((ns.temp, ns.top_p, ns.top_k, ns.min_p),
                         (0.0, 1.0, 0, 0.0))


if __name__ == "__main__":
    unittest.main()
