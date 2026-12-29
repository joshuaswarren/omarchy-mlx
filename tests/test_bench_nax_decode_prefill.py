"""Tests for bench_nax_decode_prefill.py: prompt tiling, DISPATCH-trace NAX
split, kernel-name parsing, the bench_decode result-line parser and the
fail-closed device pin; plus the m5-macos-baseline summary run as code.

Stdlib unittest only, no network, no mlx import: every parser path runs
without a GPU.
"""

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "bench_nax_decode_prefill.py"

spec = importlib.util.spec_from_file_location("bench_nax_decode_prefill",
                                              SCRIPT)
nax = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nax)


class PromptTilerTests(unittest.TestCase):
    def test_tiler_grows_with_ctx_and_is_deterministic(self):
        p128 = nax.build_prompt(128)
        p512 = nax.build_prompt(512)
        self.assertEqual(nax.build_prompt(128), p128)
        self.assertGreater(len(p512), len(p128))
        self.assertGreater(len(p128), 100)

    def test_tiler_never_empty_for_tiny_ctx(self):
        self.assertTrue(nax.build_prompt(1).strip())


NAX_NAMES = ["ElementwiseF32", "QmmPrefillCoopmat16NaxBF16",
             "MatmulF16Coopmat16Nax", "CastBF16F32"]
NAX_LINES = [
        "[naxbench] DEV Apple M5 Max (G17C B1)",
        "[naxbench] MLXPKG /stub/mlx",
        "[naxbench] MARK load_start 1",
        "[rtmod] DISPATCH kernel=0 count=8 gx=1 gy=1 gz=1",
        "[naxbench] MARK prefill_start 2",
        "[rtmod] DISPATCH kernel=1 count=8 gx=4 gy=1 gz=1",
        "[rtmod]   bind[0] off=0 range=64 alloc=64",
        "[rtmod] DISPATCH kernel=2 count=8 gx=4 gy=1 gz=1",
        "[rtmod] DISPATCH kernel=1 count=8 gx=4 gy=1 gz=1",
        "[naxbench] MARK decode_start 3",
        "[rtmod] DISPATCH kernel=2 count=1 gx=1 gy=1 gz=1",
        "[rtmod] DISPATCH kernel=0 count=1 gx=1 gy=1 gz=1",
        "[rtmod] DISPATCH kernel=2 count=1 gx=1 gy=1 gz=1",
        "[naxbench] MARK decode_done 4",
        "[rtmod] DISPATCH kernel=0 count=1 gx=1 gy=1 gz=1",
    ]


class NaxTraceTests(unittest.TestCase):
    def test_split_counts_nax_per_window(self):
        r = nax.parse_nax_trace("\n".join(NAX_LINES), NAX_NAMES)
        self.assertEqual(r["nax_prefill_dispatches"], 3)
        self.assertEqual(r["nax_decode_dispatches"], 2)
        self.assertEqual(r["nax_kernel_counts"]["QmmPrefillCoopmat16NaxBF16"],
                         {"prefill": 2, "decode": 0})
        self.assertEqual(r["nax_kernel_counts"]["MatmulF16Coopmat16Nax"],
                         {"prefill": 1, "decode": 2})
        self.assertEqual(r["prefill_dispatches"], 3)
        self.assertEqual(r["decode_dispatches"], 3)
        self.assertEqual(r["device"], "Apple M5 Max (G17C B1)")

    def test_unknown_id_is_named_not_dropped(self):
        r = nax.parse_nax_trace(
            "[naxbench] MARK prefill_start 1\n"
            "[rtmod] DISPATCH kernel=99 count=1 gx=1 gy=1 gz=1\n",
            NAX_NAMES)
        self.assertEqual(r["prefill_dispatches"], 1)
        self.assertEqual(r["nax_prefill_dispatches"], 0)

    def test_empty_trace_has_zero_nax(self):
        r = nax.parse_nax_trace("", NAX_NAMES)
        self.assertEqual(r["nax_prefill_dispatches"], 0)
        self.assertEqual(r["nax_decode_dispatches"], 0)


class KernelNameTests(unittest.TestCase):
    def test_repo_compute_h_parses_and_has_nax(self):
        header = (REPO_ROOT / "overlay" / "mlx" / "backend" / "omarchy" /
                  "compute.h")
        if not header.is_file():
            self.skipTest("compute.h not present in this checkout")
        names = nax.parse_kernel_names(str(header))
        self.assertEqual(names[0], "ElementwiseF32")
        self.assertTrue(any(nax.is_nax_kernel(n) for n in names))


class DevicePinTests(unittest.TestCase):
    """--require-device is honoured only against a device name that was read."""

    def test_empty_request_disables_the_check(self):
        self.assertIsNone(nax.device_requirement_refusal("", None))
        self.assertIsNone(nax.device_requirement_refusal(None, "Apple M1"))

    def test_unread_device_never_passes_a_pin(self):
        refusal = nax.device_requirement_refusal("Apple M5 Max", None)
        self.assertIsNotNone(refusal)
        self.assertIn("could not be read", refusal)

    def test_matching_device_passes_and_mismatch_refuses(self):
        self.assertIsNone(
            nax.device_requirement_refusal("Apple M5 Max", "Apple M5 Max (G17C B1)"))
        refusal = nax.device_requirement_refusal("Apple M5 Max", "Apple M1")
        self.assertIn("does not contain", refusal)


class M5BaselineSummaryTests(unittest.TestCase):
    """The summary step of bench/macos/m5-macos-baseline.sh, run as code.

    A partial replicate run (nonzero harness exit, or a context with fewer
    rows than REPS) must write its JSON and still exit 1 with the flag that
    names it; only a complete, digest-matching run exits 0.
    """

    SCRIPT = REPO_ROOT / "bench" / "macos" / "m5-macos-baseline.sh"

    @classmethod
    def setUpClass(cls):
        text = cls.SCRIPT.read_text(encoding="utf-8")
        cls.body = text
        blocks = re.findall(r"<<'PY'\n(.*?)\nPY\n", text, re.DOTALL)
        # the second heredoc is the summary (the first downloads the model)
        cls.summary = blocks[1]
        cls.harness_loop = text[text.index("# --- 4."):text.index("# --- 5.")]

    def run_summary(self, rows, rcs, reps_wanted=1, digests=("d" * 16,)):
        with tempfile.TemporaryDirectory() as tmp:
            nd = Path(tmp) / "rows.ndjson"
            nd.write_text("".join(json.dumps(r) + "\n" for r in rows))
            rc = Path(tmp) / "rep.rc"
            rc.write_text("".join(f"{x}\n" for x in rcs))
            out = Path(tmp) / "result.json"
            proc = subprocess.run(
                [sys.executable, "-", str(nd), str(out), digests[0], digests[0],
                 str(rc), str(reps_wanted)],
                input=self.summary, capture_output=True, text=True, check=False)
            return proc, (json.loads(out.read_text()) if out.exists() else None)

    @staticmethod
    def row(ctx=128, digest="d" * 16):
        return {"engine": "bench_nax_decode_prefill", "ctx": ctx,
                "prompt_tokens": 107, "decode_tps": 50.0, "prefill_tps": 200.0,
                "ids_sha256_16": digest}

    def test_complete_run_exits_0(self):
        proc, res = self.run_summary([self.row()], [0])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(res["flags"], [])
        self.assertEqual(res["harness_rc"], [0])

    def test_nonzero_harness_exit_is_flagged_and_fails(self):
        proc, res = self.run_summary([self.row()], [0, 3], reps_wanted=2)
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(res["flags"], ["harness_exit_nonzero_rep2",
                                        "ctx128_reps_short"])
        self.assertEqual(res["harness_rc"], [0, 3])

    def test_short_replicates_fail_even_with_zero_exits(self):
        proc, res = self.run_summary([self.row()], [0, 0], reps_wanted=2)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("ctx128_reps_short", res["flags"])

    def test_digest_mismatch_is_flagged(self):
        proc, res = self.run_summary([self.row(digest="e" * 16)], [0])
        self.assertEqual(proc.returncode, 1)
        self.assertIn("ctx128_digest_differs_from_linux_reference", res["flags"])

    def test_no_rows_exit_1_without_json(self):
        proc, res = self.run_summary([], [1])
        self.assertEqual(proc.returncode, 1)
        self.assertIsNone(res)

    def test_harness_loop_records_the_pipeline_status_and_never_masks_it(self):
        self.assertNotIn("|| true", self.harness_loop)
        self.assertIn('|| rc=$?', self.harness_loop)
        self.assertIn('>> out/m5-macos-rep.rc', self.harness_loop)
        self.assertIn("set -euo pipefail", self.body.splitlines()[19:21]
                      or [""])  # pipefail is what makes rc the harness's own

    def test_baseline_pins_the_harness_content_it_runs(self):
        import hashlib
        pinned = re.search(r'M5BL_HARNESS_SHA:-([0-9a-f]{64})}', self.body).group(1)
        harness = REPO_ROOT / "scripts" / "bench_nax_decode_prefill.py"
        self.assertEqual(pinned, hashlib.sha256(harness.read_bytes()).hexdigest(),
                         "the baseline's content pin must match the harness in this tree")


class BenchDecodeLineTests(unittest.TestCase):
    def test_parses_last_bench_decode_json_line(self):
        payload = json.dumps({"engine": "bench_decode", "decode_tps": 67.97,
                              "prefill_tps": 611.36, "prefill_s": 0.209,
                              "prompt_tokens": 128})
        out = "provenance: ...\nnoise\n" + payload + "\nmore noise\n"
        got = nax.parse_bench_decode_line(out)
        self.assertEqual(got["decode_tps"], 67.97)
        self.assertEqual(got["prefill_tps"], 611.36)

    def test_missing_line_is_none(self):
        self.assertIsNone(nax.parse_bench_decode_line("no json here"))


if __name__ == "__main__":
    unittest.main()
