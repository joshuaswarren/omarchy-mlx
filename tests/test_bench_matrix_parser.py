"""parse_bench_output: every field, the JSON-result precedence, and the gates.

The numbers every receipt quotes flow through this parser, yet it had no
direct tests - the bounds file covers manifest reads and atomic writes only.
One test per regex family, the JSON-result precedence rules (the monotonic
prefill override, the engine gate, first-line-wins), and the malformed-JSON
swallow. Stdlib only: the parser is pure text in, dict out.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_matrix

FULL_NONE = {
    "decode_tok_s": None, "decode_tokens": None, "requested_tokens": None,
    "prefill_s": None, "decode_mean_per_token_ms": None,
    "provenance_line": None, "generated_ids_sha256_16": None,
    "generated_ids_n": None, "prompt_tokens": None, "uclamp": None,
    "defer_tokens": None,
}


class ParseBenchOutput(unittest.TestCase):
    def test_empty_output_yields_all_none(self):
        self.assertEqual(bench_matrix.parse_bench_output(""), FULL_NONE)
        self.assertEqual(bench_matrix.parse_bench_output("\n\n"), FULL_NONE)

    def test_human_lines_fill_every_field(self):
        out = (
            "decode 41.3 tok/s over 128 tokens (128 requested\n"
            "prefill 0.123s\n"
            "decode mean per-token 24.2 ms\n"
            "provenance: qmm4 seed=42 rows=8\n"
            "uclamp: capped\n"
            "defer_tokens 32\n"
            "generated_ids sha256:abc123 n=128\n"
            "prompt_tokens 64"
        )
        m = bench_matrix.parse_bench_output(out)
        self.assertEqual(m["decode_tok_s"], 41.3)
        self.assertEqual(m["decode_tokens"], 128)
        self.assertEqual(m["requested_tokens"], 128)
        self.assertEqual(m["prefill_s"], 0.123)
        self.assertEqual(m["decode_mean_per_token_ms"], 24.2)
        self.assertEqual(m["provenance_line"], "qmm4 seed=42 rows=8")
        self.assertEqual(m["uclamp"], "capped")
        self.assertEqual(m["defer_tokens"], "32")
        self.assertEqual(m["generated_ids_sha256_16"], "abc123")
        self.assertEqual(m["generated_ids_n"], 128)
        self.assertEqual(m["prompt_tokens"], 64)

    def test_json_result_line_overrides_the_human_prefill(self):
        # The JSON carries the monotonic-ns prefill at 6 decimals; the human
        # line rounds at 3 - the JSON must win (bench_matrix's own comment).
        out = "\n".join([
            "prefill 0.123s",
            json.dumps({"engine": "bench_decode", "prefill_s": 0.123456}),
        ])
        m = bench_matrix.parse_bench_output(out)
        self.assertEqual(m["prefill_s"], 0.123456)

    def test_json_without_prefill_keeps_the_human_prefill(self):
        out = "\n".join([
            "prefill 0.123s",
            json.dumps({"engine": "bench_decode", "defer_tokens": 64}),
        ])
        m = bench_matrix.parse_bench_output(out)
        self.assertEqual(m["prefill_s"], 0.123)
        self.assertEqual(m["defer_tokens"], 64)

    def test_json_line_without_the_gate_is_ignored(self):
        # Neither prefill_s nor engine==bench_decode: not the instrument line.
        out = "\n".join([
            json.dumps({"hello": "world"}),
            "prefill 0.5s",
        ])
        m = bench_matrix.parse_bench_output(out)
        self.assertEqual(m["prefill_s"], 0.5)
        self.assertIsNone(m["decode_tok_s"])

    def test_a_falsy_prefill_s_does_not_open_the_gate(self):
        # prefill_s 0 is falsy: the line is not adopted as the result JSON.
        out = "\n".join([
            "prefill 0.9s",
            json.dumps({"prefill_s": 0}),
        ])
        m = bench_matrix.parse_bench_output(out)
        self.assertEqual(m["prefill_s"], 0.9)

    def test_malformed_json_line_is_swallowed(self):
        out = "\n".join([
            "{not json at all",
            "prefill 0.2s",
            json.dumps({"engine": "bench_decode", "prefill_s": 0.222222}),
        ])
        m = bench_matrix.parse_bench_output(out)
        self.assertEqual(m["prefill_s"], 0.222222)

    def test_first_json_gate_line_wins(self):
        out = "\n".join([
            json.dumps({"engine": "bench_decode", "prefill_s": 0.111111}),
            json.dumps({"engine": "bench_decode", "prefill_s": 0.999999}),
        ])
        m = bench_matrix.parse_bench_output(out)
        self.assertEqual(m["prefill_s"], 0.111111)

    def test_ids_line_needs_both_groups(self):
        m = bench_matrix.parse_bench_output("generated_ids sha256:deadbeef n=64")
        self.assertEqual(m["generated_ids_sha256_16"], "deadbeef")
        self.assertEqual(m["generated_ids_n"], 64)

    def test_malformed_decimals_are_ignored_not_crashed(self):
        # The trailing literal (s / tok/s / ms) keeps a doubled dot from
        # matching a partial prefix, so each field stays None.
        for line in ("decode 1.2.3 tok/s over 5 tokens (5 requested",
                     "prefill ..5s",
                     "prefill 1.2.3s",
                     "decode mean per-token 24.2.5 ms"):
            m = bench_matrix.parse_bench_output(line)
            self.assertEqual(m, FULL_NONE, line)

    def test_wellformed_lines_still_parse(self):
        m = bench_matrix.parse_bench_output(
            "decode 41 tok/s over 5 tokens (5 requested\nprefill 2s\n"
            "decode mean per-token 24 ms")
        self.assertEqual(m["decode_tok_s"], 41.0)
        self.assertEqual(m["prefill_s"], 2.0)
        self.assertEqual(m["decode_mean_per_token_ms"], 24.0)

    def test_nonnumeric_json_prefill_keeps_the_human_prefill(self):
        # The JSON line is well formed but its prefill_s cannot convert:
        # the override is skipped, never a crash.
        for bad in ("warm", {"ns": 123456}, [1], True):
            out = "\n".join(["prefill 0.7s", json.dumps({"prefill_s": bad})])
            m = bench_matrix.parse_bench_output(out)
            self.assertEqual(m["prefill_s"], 0.7, bad)


if __name__ == "__main__":
    unittest.main()
