"""Model-free tests for the omarchy-mlx 13-gate planted-fault and float64 KL verification harness."""
from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest import mock as umock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.verify import cli, client, gates_core, gates_served, kl_eval  # noqa: E402
from tools.verify.mock_server import FAULTS, Mock  # noqa: E402


def _row(ids: list[int], logits: list[float], row_lse: float) -> kl_eval.TopKRow:
    return kl_eval.TopKRow(top_ids=ids, top_logits=logits, row_lse=row_lse)


class Float64KlTests(unittest.TestCase):
    def test_identical_reversed_and_missing_support_kl(self):
        ctrl = _row([1, 2], [math.log(0.9), math.log(0.1)], 0.0)
        same = kl_eval.row_top_and_kld(ctrl, ctrl, 16, 16)
        self.assertEqual((same.kl, same.missing_support, same.ref_support), (0.0, 0, 2))
        rev_row = _row([2, 1], [math.log(0.9), math.log(0.1)], 0.0)
        rev = kl_eval.row_top_and_kld(ctrl, rev_row, 16, 16)
        self.assertAlmostEqual(rev.kl, 1.7577797, places=3)
        lse = math.log(math.exp(2.0) + math.exp(1.0))
        miss_row = _row([3, 4], [2.0, 1.0], lse)
        miss = kl_eval.row_top_and_kld(ctrl, miss_row, 16, 16)
        self.assertEqual(miss.missing_support, 2)
        self.assertTrue(math.isfinite(miss.kl) and miss.kl > 0.5)

    def test_tail_mass_accounting_is_nonnegative_and_exact(self):
        ref = _row([1, 2], [math.log(0.5), math.log(0.3)], 0.0)
        cand = _row([1, 2], [math.log(0.4), math.log(0.2)], 0.0)
        sample = kl_eval.row_top_and_kld(ref, cand, 16, 16)
        expected = 0.5 * math.log(0.5 / 0.4) + 0.3 * math.log(0.3 / 0.2) + 0.2 * math.log(0.2 / 0.4)
        self.assertAlmostEqual(sample.kl, expected, places=10)

    def test_rejects_empty_width_mismatch_duplicate_oob_nan_inf_and_overflow(self):
        ctrl = _row([1, 2], [math.log(0.9), math.log(0.1)], 0.0)
        with self.assertRaises(ValueError):
            kl_eval.row_top_and_kld(_row([], [], 0.0), _row([], [], 0.0), 16, 16)
        bad_rows = [
            _row([1], [-0.1], 0.0),
            _row([1, 1], [-0.7, -0.7], 0.0),
            _row([1, 16], [-0.1, -2.3], 0.0),
            _row([-1, 2], [-0.1, -2.3], 0.0),
            _row([1, 2], [math.nan, 0.0], 0.0),
            _row([1, 2], [math.inf, 0.0], 0.0),
            _row([1, 2], [1e30, 0.0], 0.0),
            _row([1, 2], [0.0, 0.0], math.nan),
            _row([1, 2], [0.0, 0.0], -5.0),
        ]
        for bad in bad_rows:
            with self.assertRaises(ValueError):
                kl_eval.row_top_and_kld(ctrl, bad, 16, 16)

    def test_evaluate_kl_doc_enforces_documented_tolerances(self):
        at_bar = {"mean_kl": kl_eval.DEFAULT_MAX_MEAN_KL, "peak_kl": kl_eval.DEFAULT_MAX_PEAK_KL, "tokens_compared": 16}
        self.assertTrue(kl_eval.evaluate_kl_doc(at_bar).passed)
        over_mean = {"mean_kl": kl_eval.DEFAULT_MAX_MEAN_KL + 1e-6, "peak_kl": 0.1, "tokens_compared": 16}
        res_mean = kl_eval.evaluate_kl_doc(over_mean)
        self.assertFalse(res_mean.passed)
        self.assertIn("mean_kl", res_mean.line)
        over_peak = {"mean_kl": 0.01, "peak_kl": kl_eval.DEFAULT_MAX_PEAK_KL + 1e-6, "tokens_compared": 16}
        res_peak = kl_eval.evaluate_kl_doc(over_peak)
        self.assertFalse(res_peak.passed)
        self.assertIn("peak_kl", res_peak.line)
        for bad in (
            {"mean_kl": -0.01, "peak_kl": 0.0, "tokens_compared": 16},
            {"mean_kl": math.nan, "peak_kl": 0.0, "tokens_compared": 16},
            {"mean_kl": True, "peak_kl": 0.0, "tokens_compared": 16},
            {"mean_kl": 0.0, "peak_kl": 0.0},
            {"mean_kl": 0.0, "peak_kl": 0.0, "tokens_compared": True},
        ):
            self.assertFalse(kl_eval.evaluate_kl_doc(bad, min_tokens=16).passed)
        for bad_lim in (math.nan, math.inf, -0.01, True):
            self.assertFalse(kl_eval.evaluate_kl_doc(at_bar, max_mean_kl=bad_lim).passed)
            self.assertFalse(kl_eval.evaluate_kl_doc(at_bar, max_peak_kl=bad_lim).passed)
            self.assertTrue(kl_eval.enforce_kl_tolerances([gates_core.GateResult("kl_eval", True, "ok", metrics={"mean_kl": 0.0})], max_mean_kl=bad_lim))
            self.assertTrue(kl_eval.enforce_kl_tolerances([gates_core.GateResult("kl_eval", True, "ok", metrics={"peak_kl": 0.0})], max_peak_kl=bad_lim))
        self.assertTrue(kl_eval.evaluate_kl_doc({"mean_kl": 0.0, "peak_kl": 0.0}, min_tokens=0).passed)

    def test_kl_eval_command_and_trace_files_fail_closed_outside_tolerance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = {"vocab_size": 16, "rows": [{"top_ids": [1, 2], "top_logits": [math.log(0.9), math.log(0.1)], "row_lse": 0.0}]}
            cand_ok = ref
            cand_bad = {"vocab_size": 16, "rows": [{"top_ids": [2, 1], "top_logits": [math.log(0.9), math.log(0.1)], "row_lse": 0.0}]}
            ref_p, ok_p, bad_p = root / "ref.json", root / "ok.json", root / "bad.json"
            ref_p.write_text(json.dumps(ref))
            ok_p.write_text(json.dumps(cand_ok))
            bad_p.write_text(json.dumps(cand_bad))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["kl-eval", "--ref-trace", str(ref_p), "--cand-trace", str(ok_p)]), 0)
                self.assertEqual(cli.main(["kl-eval", "--ref-trace", str(ref_p), "--cand-trace", str(bad_p)]), 1)

    def test_kl_eval_self_check_cli_passes(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["kl-eval", "--self-check"])
        self.assertEqual(code, 0)
        self.assertIn("PASS kl-eval self-check", buf.getvalue())

    def test_kl_eval_custom_command_fails_on_nonzero_exit_and_high_kl(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "emit_kl.py"
            script.write_text(
                "import json, sys\n"
                "open(sys.argv[1], 'w').write(json.dumps({'mean_kl': float(sys.argv[2]), "
                "'peak_kl': float(sys.argv[3]), 'tokens_compared': 128}))\n"
            )
            py = shlex.quote(sys.executable)
            ok = kl_eval.kl_eval(f"{py} {shlex.quote(str(script))} {{out}} 0.01 0.08", "http://127.0.0.1:1")
            self.assertTrue(ok.passed)
            self.assertEqual(ok.metrics["mean_kl"], 0.01)
            bad = kl_eval.kl_eval(f"{py} {shlex.quote(str(script))} {{out}} 0.12 0.80", "http://127.0.0.1:1")
            self.assertFalse(bad.passed)
            self.assertIn("mean_kl", bad.line)
            self.assertIn("peak_kl", bad.line)
            bad_exit = kl_eval.kl_eval(f"{py} -c 'import sys; sys.exit(3)'", "http://127.0.0.1:1")
            self.assertFalse(bad_exit.passed)
            self.assertIn("exited 3", bad_exit.line)


class ThirteenGateHarnessTests(unittest.TestCase):
    def test_selftest_all_thirteen_gates_pass_clean_and_fail_planted(self):
        self.assertEqual(len(cli.ORDER), 13)
        self.assertEqual(len(FAULTS), 13)
        args = cli.parser().parse_args(["selftest"])
        clean, planted = cli.selftest(cli.inputs(args, samples=True))
        self.assertEqual(len(clean), 13)
        for res in clean:
            self.assertFalse(res.skipped, f"{res.gate} was skipped")
            self.assertTrue(res.passed, f"{res.gate} failed clean: {res.line}")
            self.assertFalse(planted[res.gate].passed, f"{res.gate} stayed green under planted fault")

    def test_selftest_cli_exits_zero_and_reports_all_thirteen_gates(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["selftest"])
        self.assertEqual(code, 0)
        out = buf.getvalue()
        self.assertIn("selftest: 13 gates, 0 problems, 0 skipped", out)
        for gate in cli.ORDER:
            self.assertIn(f"PASS {gate}:", out)
            self.assertIn(f"planted {gate}: FAIL {gate}:", out)

    def test_gate_mock_fails_when_kl_eval_fault_planted(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["gate", "--mock", "--only", "kl_eval", "--fault", "kl_eval"])
        self.assertEqual(code, 1)
        self.assertIn("FAIL kl_eval:", out.getvalue())

    def test_gate_enforces_kl_tolerance_across_any_gate_metrics(self):
        clean_res = gates_core.GateResult("hashes", True, "6/6 equal", metrics={"mean_kl": 0.001, "peak_kl": 0.01})
        self.assertEqual(kl_eval.enforce_kl_tolerances([clean_res]), [])
        bad_res = gates_core.GateResult("hashes", True, "6/6 equal", metrics={"mean_kl": 0.09, "peak_kl": 0.75})
        violations = kl_eval.enforce_kl_tolerances([bad_res])
        self.assertEqual(len(violations), 1)
        self.assertIn("hashes", violations[0])
        self.assertIn("mean_kl", violations[0])
        self.assertIn("peak_kl", violations[0])

    def test_gate_fails_closed_on_zero_executed_or_skipped_required_gate(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["gate", "--url", "http://127.0.0.1:1", "--only", "hashes"])
        self.assertEqual(code, 1)
        self.assertIn("0 gates executed", err.getvalue())
        self.assertIn("requested gate(s) skipped: hashes", err.getvalue())
        out2, err2 = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out2), contextlib.redirect_stderr(err2):
            code2 = cli.main(["gate", "--mock", "--only", "hashes", "--skip", "hashes"])
        self.assertEqual(code2, 2)
        self.assertIn("no gates selected", err2.getvalue())

    def test_omarchy_runtime_metadata_and_metrics_extracted(self):
        sha = "a" * 64
        doc = {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 4, "prompt_tokens": 8},
            "omarchy_mlx": {"token_sha256": sha, "token_sha": sha[:12]},
        }
        rep = client.reply_of(200, doc)
        self.assertEqual(rep.token_hash(), sha)
        with Mock(name="omarchy-sample") as m:
            status, body = client.http_get(m.url, "/metrics")
            self.assertEqual(status, 200)
            self.assertIn("omarchy_mlx:prefix_cache_hits_total", body)

    def test_hashes_topology_layering_and_seed_shift(self):
        table = gates_core.sample_table()
        alt = "0" * 64
        table["expected"]["tp2"] = {"fibonacci-raw": {"greedy": alt, "sampled": [alt, alt]}}
        resolved = gates_core.expected(table, profile="default", tp=2, pp=1)
        self.assertEqual(resolved["fibonacci-raw"]["greedy"], alt)
        self.assertEqual(resolved["gpu-chat-no-think"]["greedy"], table["expected"]["*"]["gpu-chat-no-think"]["greedy"])
        args = cli.parser().parse_args(["mock"])
        given = cli.inputs(args, samples=True)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hashes.json"
            p.write_text(json.dumps(table))
            with cli.stand_in(given) as server, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["gate", "--url", server.url, "--hashes", str(p), "--only", "hashes"]), 0)
            with cli.stand_in(given, fault="hashes") as bad, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["gate", "--url", bad.url, "--hashes", str(p), "--only", "hashes"]), 1)

    def test_parity_gates_fail_closed_without_cache_or_prompt_evidence(self):
        class _FakeClient:
            def __init__(self, replies):
                self._replies = list(replies)

            def post(self, *_args, **_kwargs):
                return self._replies.pop(0)

            def json(self, *_args, **_kwargs):
                return {}

        r_no_cache = client.Reply(200, sha="a" * 12, tokens=10, text="same", cached_tokens=None, prompt_tokens=200)
        res_cache = gates_core.cache_parity(_FakeClient([r_no_cache, r_no_cache, r_no_cache]), tokens=16)
        self.assertFalse(res_cache.passed)
        self.assertIn("cached_tokens", res_cache.line)
        r_short = client.Reply(200, sha="a" * 12, tokens=10, text="same", cached_tokens=200, prompt_tokens=32)
        res_short = gates_core.long_context_probe(_FakeClient([r_short, r_short]), sizes=(256,), tokens=16)
        self.assertFalse(res_short.passed)
        self.assertIn("prompt_tokens", res_short.line)

    def test_image_prefix_cache_text_only_fail_closed_and_stale_image_rejection(self):
        args = cli.parser().parse_args(["mock"])
        given = cli.inputs(args, samples=True)
        with Mock(name="text-only", supports_vision=False, delay=0.002, chunk_delay=0.0002, prefill_tps=4000.0) as m:
            res = cli.gates(given, m.url, ["image_prefix_cache"], echo=False)[0]
            self.assertTrue(res.passed, res.line)
            self.assertEqual(res.metrics["mode"], "text_only_fail_closed")
        with Mock(name="stale-img", supports_vision=True, ignore_image_content=True, delay=0.002, chunk_delay=0.0002, prefill_tps=4000.0) as m:
            res = cli.gates(given, m.url, ["image_prefix_cache"], echo=False)[0]
            self.assertFalse(res.passed, "stale image KV reuse must fail closed")

    def test_image_prefix_cache_rejects_missing_cache_evidence_and_identical_image_answers(self):
        # Deterministic real-server (mock=False) stubs with fixed ttft_s eliminate OS scheduling jitter.
        def _stub_reply(content: str, *, cached_tokens=None, prompt_tokens: int = 12, ttft_s: float = 0.005):
            return {
                "ok": True,
                "status": 200,
                "content": content,
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "ttft_s": ttft_s,
                "decode_tps": 100.0,
            }

        # 1. Fast blind-vision server omitting cached_tokens and returning identical replies for red/blue images.
        with umock.patch.object(gates_served, "http_get", return_value=(404, "")), umock.patch.object(
            gates_served, "chat_request", side_effect=[_stub_reply("Red, blue, and yellow.") for _ in range(6)]
        ):
            res = gates_served.image_prefix_cache_gate("http://stub", model="stub", mock=False)
            self.assertFalse(res.passed, f"blind no-cache vision server must fail: {res.line}")
            self.assertIn("identical or empty answers", res.line)
            self.assertIn("no TTFT speedup, cached_tokens, or /metrics prefix-cache evidence", res.line)

        # 2. Distinct image answers with fast TTFT (<0.02s), omitted cached_tokens, and only miss/eviction/uncached metrics must fail.
        metrics_seq = [
            (200, "omarchy_mlx:prefix_cache_misses_total 1\nomarchy_mlx:prefix_cache_evictions_total 0\nomarchy_mlx:prefix_cache_uncached_tokens_total 10\n"),
            (200, "omarchy_mlx:prefix_cache_misses_total 5\nomarchy_mlx:prefix_cache_evictions_total 2\nomarchy_mlx:prefix_cache_uncached_tokens_total 90\n"),
        ]
        replies_distinct = [
            _stub_reply("ack"),
            _stub_reply("ok"),
            _stub_reply("red"),
            _stub_reply("ok"),
            _stub_reply("blue"),
            _stub_reply("ok"),
        ]
        with umock.patch.object(gates_served, "http_get", side_effect=metrics_seq), umock.patch.object(
            gates_served, "chat_request", side_effect=replies_distinct
        ):
            res = gates_served.image_prefix_cache_gate("http://stub", model="stub", mock=False)
            self.assertFalse(res.passed, f"non-hit metrics must not satisfy prefix-cache evidence: {res.line}")
            self.assertIn("no TTFT speedup, cached_tokens, or /metrics prefix-cache evidence", res.line)

        # 3. cached_tokens=0 with prompt_tokens=0 must fail closed instead of bypassing the ratio guard.
        zero_cache_replies = [
            _stub_reply("ack", cached_tokens=0, prompt_tokens=0),
            _stub_reply("ok", cached_tokens=0, prompt_tokens=0),
            _stub_reply("red", cached_tokens=0, prompt_tokens=0),
            _stub_reply("ok", cached_tokens=0, prompt_tokens=0),
            _stub_reply("blue", cached_tokens=0, prompt_tokens=0),
            _stub_reply("ok", cached_tokens=0, prompt_tokens=0),
        ]
        with umock.patch.object(gates_served, "http_get", return_value=(404, "")), umock.patch.object(
            gates_served, "chat_request", side_effect=zero_cache_replies
        ):
            res = gates_served.image_prefix_cache_gate("http://stub", model="stub", mock=False)
            self.assertFalse(res.passed, f"zero cached_tokens with prompt_tokens=0 must fail closed: {res.line}")
            self.assertIn("cached_tokens=0", res.line)

        # 4. turn6 cached_tokens=0 must fail even when turn2 omitted cached_tokens; turn5 missing prompt_tokens must fail even when turn3 had it.
        t6_zero_replies = [
            _stub_reply("ack", cached_tokens=None, prompt_tokens=200, ttft_s=0.10),
            _stub_reply("ok", cached_tokens=None, prompt_tokens=220, ttft_s=0.02),
            _stub_reply("red", cached_tokens=None, prompt_tokens=260, ttft_s=0.02),
            _stub_reply("ok", cached_tokens=None, prompt_tokens=280, ttft_s=0.02),
            _stub_reply("blue", cached_tokens=100, prompt_tokens=0, ttft_s=0.02),
            _stub_reply("ok", cached_tokens=0, prompt_tokens=240, ttft_s=0.02),
        ]
        with umock.patch.object(gates_served, "http_get", return_value=(404, "")), umock.patch.object(
            gates_served, "chat_request", side_effect=t6_zero_replies
        ):
            res = gates_served.image_prefix_cache_gate("http://stub", model="stub", mock=False)
            self.assertFalse(res.passed, f"turn5 missing prompt_tokens and turn6=0 must fail closed: {res.line}")
            self.assertIn("turn5 reported cached_tokens without positive prompt_tokens", res.line)
            self.assertIn("turn6=0", res.line)

    def test_nondeterminism_fails_closed_without_load_telemetry(self):
        class _NoLoadClient:
            def together(self, calls, stream=False):
                return [client.Reply(200, sha="a" * 12, tokens=16, text="ok") for _ in calls], None

        res = gates_core.nondeterminism(_NoLoadClient(), gates_core.sample_table(), n=4)
        self.assertFalse(res.passed, f"nondeterminism must fail when /v1/load telemetry is missing: {res.line}")
        self.assertIn("concurrency telemetry", res.line)

    def test_mock_timing_gates_use_deterministic_cache_signals_while_real_servers_enforce_ttft(self):
        # With prefill_tps=0.0, cold and warm sleep identically; mock=True must still pass on deterministic cached_tokens.
        with Mock(name="jitter-mock", delay=0.005, chunk_delay=0.0, prefill_tps=0.0) as m:
            for gate_fn in (gates_served.readiness_gate, gates_served.image_prefix_cache_gate, gates_served.cold_warm_gate):
                res = gate_fn(m.url, model=m.name, mock=True)
                self.assertTrue(res.passed, f"{res.gate} should not flake on wall-clock jitter in mock mode: {res.line}")

        # On real-server mode (mock=False), inject deterministic ttft_s so wall-clock jitter cannot affect the threshold check.
        slow_warm = [
            {"ok": True, "status": 200, "content": "cold", "prompt_tokens": 200, "cached_tokens": 0, "ttft_s": 0.100, "decode_tps": 80.0},
            {"ok": True, "status": 200, "content": "warm1", "prompt_tokens": 220, "cached_tokens": 180, "ttft_s": 0.095, "decode_tps": 80.0},
            {"ok": True, "status": 200, "content": "warm2", "prompt_tokens": 220, "cached_tokens": 180, "ttft_s": 0.095, "decode_tps": 80.0},
        ]
        with umock.patch.object(gates_served, "http_get", return_value=(200, '{"status":"ok"}')), umock.patch.object(
            gates_served, "chat_request", side_effect=slow_warm
        ):
            real_cw = gates_served.cold_warm_gate("http://stub", model="stub", mock=False)
            self.assertFalse(real_cw.passed, "real-server cold_warm must fail when warm TTFT > 0.65x cold")
            self.assertIn("TTFT", real_cw.line)

        # Planted faults on readiness, image_prefix_cache, and cold_warm must still fail deterministically with prefill_tps=0.0.
        for gate_fn, fault_name in (
            (gates_served.readiness_gate, "readiness"),
            (gates_served.image_prefix_cache_gate, "image_prefix_cache"),
            (gates_served.cold_warm_gate, "cold_warm"),
        ):
            with Mock(name=f"fault-{fault_name}", fault=fault_name, delay=0.002, chunk_delay=0.0, prefill_tps=0.0) as m:
                res = gate_fn(m.url, model=m.name, mock=True)
                self.assertFalse(res.passed, f"{fault_name} planted fault stayed green without TTFT timing")

    def test_gate_never_counts_skipped_gates_as_pass(self):
        # Running `gate --url` without --only and without required --hashes/--kl-cmd inputs must fail closed (exit 1).
        with Mock(name="partial-url") as m:
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(["gate", "--url", m.url, "--skip", "readiness,image_prefix_cache,cold_warm,coding_acceptance"])
            self.assertEqual(code, 1)
            self.assertIn("requested gate(s) skipped:", err.getvalue())
            # Explicitly skipping the gates lacking inputs succeeds with 0 skipped.
            out2, err2 = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out2), contextlib.redirect_stderr(err2):
                code2 = cli.main(["gate", "--url", m.url, "--only", "canary,cache_parity"])
            self.assertEqual(code2, 0, out2.getvalue() + err2.getvalue())
            self.assertIn("0 skipped", out2.getvalue())


if __name__ == "__main__":
    unittest.main()
