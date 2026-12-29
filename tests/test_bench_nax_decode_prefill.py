"""Tests for bench_nax_decode_prefill.py: prompt tiling, DISPATCH-trace NAX
split, kernel-name parsing and the bench_decode result-line parser.

Stdlib unittest only, no network, no mlx import: every parser path runs
without a GPU.
"""

import importlib.util
import json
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
