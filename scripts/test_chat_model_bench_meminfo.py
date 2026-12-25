#!/usr/bin/env python3
"""chat_model_bench's /proc parsers used to die with a raw AttributeError
('NoneType' has no attribute 'group') when MemAvailable or VmRSS is missing
from the pseudo-file - a lxcfs-style reduced meminfo, or a status read for a
process in a state that drops VmRSS. The crash lands mid-benchmark with no
diagnosis. They must refuse by name instead, like the rest of the receipt
discipline (refuse, never drop the figure silently)."""
import importlib.util
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "chat_model_bench", HERE / "bench" / "chat_model_bench.py")
cmb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmb)

MEMINFO_FULL = ("MemTotal:       16384000 kB\n"
                "MemFree:         8192000 kB\n"
                "MemAvailable:   12288000 kB\n"
                "Buffers:          512000 kB\n")
MEMINFO_REDUCED = "MemTotal:       16384000 kB\nMemFree:         8192000 kB\n"
STATUS_FULL = "Name:\tpython3\nVmRSS:\t  2048000 kB\nThreads:\t1\n"
STATUS_NO_RSS = "Name:\tpython3\nThreads:\t1\n"


class FakePath:
    def __init__(self, text):
        self._text = text

    def read_text(self):
        return self._text

    def __truediv__(self, other):
        return self


def with_fake(module, attr, text, fn):
    original = module.Path
    module.Path = lambda _path: FakePath(text)
    try:
        return fn()
    finally:
        module.Path = original


class MemInfoGuards(unittest.TestCase):
    def test_mem_available_reads_the_real_field(self):
        mib = with_fake(cmb, "Path", MEMINFO_FULL,
                        lambda: cmb.mem_available_mib())
        self.assertEqual(mib, 12288000 // 1024)

    def test_rss_reads_the_real_field(self):
        kib = with_fake(cmb, "Path", STATUS_FULL, lambda: cmb.rss_mib())
        self.assertEqual(kib, 2048000 // 1024)

    def test_reduced_meminfo_is_a_named_refusal_not_attributeerror(self):
        def boom():
            return cmb.mem_available_mib()
        with self.assertRaises(RuntimeError) as ctx:
            with_fake(cmb, "Path", MEMINFO_REDUCED, boom)
        self.assertIn("no MemAvailable line", str(ctx.exception))

    def test_status_without_rss_is_a_named_refusal_not_attributeerror(self):
        def boom():
            return cmb.rss_mib()
        with self.assertRaises(RuntimeError) as ctx:
            with_fake(cmb, "Path", STATUS_NO_RSS, boom)
        self.assertIn("no VmRSS line", str(ctx.exception))

    @unittest.skipUnless(pathlib.Path("/proc/meminfo").exists(),
                         "the /proc tree is Linux-only")
    def test_real_proc_files_still_parse(self):
        self.assertGreater(cmb.mem_available_mib(), 0)
        self.assertGreater(cmb.rss_mib(), 0)


if __name__ == "__main__":
    unittest.main()
