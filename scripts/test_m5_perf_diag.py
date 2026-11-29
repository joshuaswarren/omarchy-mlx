#!/usr/bin/env python3
"""Fixture tests for scripts/m5_perf_diag.py.

Asserts:
  * collect touches ONLY the five read-only probe surfaces (debugfs
    firmware_reports + power, *performance-controller*/status,
    apple-pmc/*/status, /proc/device-tree glob patterns) -- a recording
    reader fails on any other path and exposes no write verb.
  * the diff report extracts live pstate from tag 0x1b/0x19, flags a
    low under-load pstate, reports a missing apple,clpc link, and
    decodes PMC rail enables + agent1 DCS/SOC nibbles.
"""

import fnmatch
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import m5_perf_diag as diag  # noqa: E402


IDLE_REPORTS = """\
seq=1 tag=0x13 ts=100 words: 0x0 0x1
seq=2 tag=0x1b ts=101 words: 0x0 0x1 0x0 0x1 0x0
seq=3 tag=0x1b ts=102 words: 0x0 0x1 0x0 0x1 0x0
seq=4 tag=0x19 ts=103 words: 0x0 0x0 0x0 0x0 0x0 0x0 0x0 0x0 0x1 0x1
"""

LOAD_REPORTS = """\
seq=5 tag=0x1b ts=200 words: 0x0 0xd 0x0 0xd 0x0
seq=6 tag=0x1b ts=201 words: 0x0 0x2 0x0 0x2 0x0
seq=7 tag=0x1b ts=202 words: 0x0 0x2 0x0 0x2 0x0
seq=8 tag=0x19 ts=203 words: 0x0 0x0 0x0 0x0 0x0 0x0 0x0 0x0 0xd 0xd
"""

POWER_IDLE = "core_power: 0x0\neffort_full: false\npstate_status: unsupported\n"
POWER_LOAD = "core_power: 0x1\neffort_full: false\npstate_status: unsupported\n"

CLPC_STATUS = """\
rails: dcs soc
agent1 floor: 0x26
agent1 honoured: 0x00
"""
PMC_STATUS = """\
rail0 enable: 0x0000000a
rail1 enable: 0x0000000a
agent1 floor: 0x00000026
agent1 honoured: 0x00000020
"""


def fixture_tree(load):
    """Build a fake host root with the five probe surfaces populated."""
    root = tempfile.mkdtemp()
    dbg = Path(root) / "sys/kernel/debug"
    (dbg / "aurora-g17").mkdir(parents=True)
    (dbg / "aurora-g17/firmware_reports").write_text(
        LOAD_REPORTS if load else IDLE_REPORTS)
    (dbg / "aurora-g17/power").write_text(
        POWER_LOAD if load else POWER_IDLE)
    pc = dbg / "performance-controller@286704000"
    pc.mkdir(parents=True)
    (pc / "status").write_text(CLPC_STATUS)
    pmc = dbg / "apple-pmc/pmc0"
    pmc.mkdir(parents=True)
    (pmc / "status").write_text(PMC_STATUS)
    dt = Path(root) / "proc/device-tree/soc@235200000"
    dt.mkdir(parents=True)
    # No apple,clpc phandle: the K114c tree leaves sgx unlinked.
    (dt / "pmp@2350e0000").mkdir(parents=True)
    (dt / "pmp@2350e0000/status").write_text("disabled")
    (dt / "memory-controller@2220000000").mkdir(parents=True)
    (dt / "memory-controller@2220000000/status").write_text("disabled")
    return root


class SpyReader(diag.Reader):
    """Recording reader that refuses any path outside the allowlist."""

    ALLOW = (
        "/sys/kernel/debug/aurora-g17/firmware_reports",
        "/sys/kernel/debug/aurora-g17/power",
        "/sys/kernel/debug/*performance-controller*/status",
        "/sys/kernel/debug/apple-pmc/*/status",
        "/proc/device-tree/*",
    )

    def __init__(self, root):
        super().__init__(root)
        self.accessed = []

    def _check(self, pattern_or_path):
        self.accessed.append(pattern_or_path)
        assert any(fnmatch.fnmatch(pattern_or_path, pat)
                   for pat in self.ALLOW), \
            f"probe touched non-allowlisted path: {pattern_or_path}"

    def read(self, path):
        self._check(path)
        return super().read(path)

    def glob(self, pattern):
        self._check(pattern)
        return super().glob(pattern)

    def exists(self, path):
        self._check(path)
        return super().exists(path)


class TestReadOnlySurface(unittest.TestCase):
    def test_collect_only_touches_five_probe_surfaces(self):
        reader = SpyReader(fixture_tree(load=False))
        snap = diag.snapshot(reader)
        self.assertTrue(reader.accessed)
        for name, path in diag.PROBE_FILES:
            self.assertIn(path, snap["probes"])
        self.assertIn("/sys/kernel/debug/apple-pmc/*/status",
                      snap["probes"])

    def test_reader_has_no_write_verbs(self):
        self.assertFalse(hasattr(diag.Reader, "write"))
        self.assertFalse(hasattr(diag.Reader, "open"))
        self.assertFalse(hasattr(diag.Reader, "unlink"))
        self.assertFalse(hasattr(diag.Reader, "rmdir"))
        self.assertFalse(hasattr(diag.Reader, "rename"))


class TestParsing(unittest.TestCase):
    def test_pstate_rows_extracts_tag_word_positions(self):
        rows = diag.pstate_rows(LOAD_REPORTS)
        by_tag = {}
        for tag, idx, val in rows:
            by_tag.setdefault(tag, []).append(val)
        self.assertIn(0xD, by_tag["0x1b"])
        self.assertIn(0xD, by_tag["0x19"])
        # words[0] (the tag's own leading field) must not leak in
        self.assertNotIn(0x0, set(by_tag["0x1b"]) - {0x2, 0xd} | {0x2})

    def test_diff_reports_pstate_climb(self):
        idle = diag.snapshot(SpyReader(fixture_tree(load=False)))
        load = diag.snapshot(SpyReader(fixture_tree(load=True)))
        text = diag.diff(idle, load)
        self.assertIn("tag=0x1b", text)
        self.assertIn("P0x1 (338 MHz)", text)
        self.assertIn("P0xd (1620 MHz)", text)
        self.assertIn("WARNING", text)  # load side still shows P0x2 rows

    def test_diff_reports_power_lines_and_clpc_absent(self):
        idle = diag.snapshot(SpyReader(fixture_tree(load=False)))
        load = diag.snapshot(SpyReader(fixture_tree(load=True)))
        text = diag.diff(idle, load)
        self.assertIn("- core_power: 0x0", text)
        self.assertIn("+ core_power: 0x1", text)
        self.assertIn("ABSENT -- apple,clpc not linked", text)
        self.assertIn("NOT LINKED", text)

    def test_diff_decodes_pmc_agent1_nibbles(self):
        load = diag.snapshot(SpyReader(fixture_tree(load=True)))
        text = diag.diff({}, load)
        self.assertIn("DCS=0 SOC=2", text)

    def test_snapshot_json_round_trip(self):
        snap = diag.snapshot(SpyReader(fixture_tree(load=True)))
        loaded = json.loads(json.dumps(snap))
        self.assertEqual(loaded["version"], 1)
        self.assertIn("P0xd", diag.diff({}, loaded))


class TestCli(unittest.TestCase):
    def test_snapshot_and_diff_cli(self):
        import contextlib
        import io
        root = fixture_tree(load=True)
        reader = diag.Reader(root)
        snap = diag.snapshot(reader)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            # exercise main() diff path via temp files
            with tempfile.NamedTemporaryFile("w", suffix=".json",
                                             delete=False) as f:
                json.dump(snap, f)
                name = f.name
            rc = diag.main(["diff", name, name])
        self.assertEqual(rc, 0)
        self.assertIn("perf-state", out.getvalue())


if __name__ == "__main__":
    unittest.main()
