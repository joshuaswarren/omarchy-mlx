#!/usr/bin/env python3
"""M5 (K114c) read-only perf-state / CLPC / PMC diagnostic collector.

Executes exactly five read-only inspections on the running kernel and
diffs an idle capture against a load capture. No writes, no module
reloads, no tracefs toggles -- every host access goes through Reader,
which has no write verb.

Usage (on M5, under sudo for debugfs):

    sudo python3 scripts/m5_perf_diag.py snapshot > idle.json   # GPU idle
    # start the decode loop, then:
    sudo python3 scripts/m5_perf_diag.py snapshot > load.json
    python3 scripts/m5_perf_diag.py diff idle.json load.json

The five probes (receipts/2026-11-27-w8G-m5-gpu-perf-state-diff.md):

  1. /sys/kernel/debug/aurora-g17/firmware_reports -- raw firmware
     statistics tags; tag=0x1b words[1]/words[3] and tag=0x19
     words[8]/words[9] carry the live GPU core pstate
     (0x1 = 338 MHz .. 0xd = 1620 MHz).
  2. /sys/kernel/debug/aurora-g17/power -- firmware core_power and
     whether aurora believes effort_full is held.
  3. /sys/kernel/debug/*performance-controller*/status -- CLPC: the
     host_gpu link and live DCS (rail 0) / SOC (rail 1) floors.
  4. /sys/kernel/debug/apple-pmc/*/status -- PMC voter enables and
     honoured floors; agent1 nibble 0 = DCS (0..6), nibble 1 = SOC
     (0..3). Expected while GPU runs: rail enable 0xa (CLPC+AP only,
     PMP/GFX off) and agent1 DCS at or below the .gpu floor of 6.
  5. /proc/device-tree wiring -- whether sgx links apple,clpc and
     whether pmp*/mcc nodes are enabled.

snapshot is pure JSON on stdout; diff is the human report. A missing
debugfs file is captured as absent, never an error: the collector must
run on whatever the boot actually exposes.
"""

import argparse
import fnmatch
import glob
import json
import re
import sys
from pathlib import Path

VERSION = 1

# The five probes. `fixed` paths are read verbatim; `glob` paths expand
# under the reader; `dt` checks presence and, for status files, content.
PROBE_FILES = [
    ("firmware_reports", "/sys/kernel/debug/aurora-g17/firmware_reports"),
    ("power", "/sys/kernel/debug/aurora-g17/power"),
]
PROBE_GLOBS = [
    ("clpc_status", "/sys/kernel/debug/*performance-controller*/status"),
    ("pmc_status", "/sys/kernel/debug/apple-pmc/*/status"),
]
DT_PATTERNS = [
    "/proc/device-tree/soc@*/sgx*/apple,clpc",
    "/proc/device-tree/soc@*/gpu*/apple,clpc",
    "/proc/device-tree/soc@*/pmp@*/status",
    "/proc/device-tree/soc@*/pmp@*/pmp*_report*/status",
    "/proc/device-tree/soc@*/memory-controller@*/status",
    "/proc/device-tree/soc@*/mcc@*/status",
]

TAG_PSTATES = {"0x1b": (1, 3), "0x19": (8, 9)}
PSTATE_MHZ = {0x1: 338, 0xd: 1620}


class Reader:
    """Read-only host access surface. There is no write verb by design."""

    def __init__(self, root="/"):
        self.root = str(root).rstrip("/")

    def _host(self, path):
        return self.root + path

    def read(self, path):
        try:
            return Path(self._host(path)).read_text()
        except OSError:
            return None

    def glob(self, pattern):
        return sorted(
            p[len(self.root):] if p.startswith(self.root) else p
            for p in glob.glob(self._host(pattern)))

    def exists(self, path):
        return Path(self._host(path)).exists()


def snapshot(reader=None):
    """Run the five read-only probes; return the JSON-able capture."""
    reader = reader or Reader()
    files = {}
    for name, path in PROBE_FILES:
        files[path] = reader.read(path)
    for name, pattern in PROBE_GLOBS:
        for path in reader.glob(pattern):
            files[path] = reader.read(path)
        # Keep the glob itself in the capture so a total absence is
        # visible rather than a silent empty section.
        files.setdefault(pattern, None)
    dt = {}
    for pattern in DT_PATTERNS:
        matched = reader.glob(pattern)
        entry = {"matched": matched}
        for path in matched:
            if path.endswith("/status"):
                entry.setdefault("status", {})[path] = (
                    reader.read(path) or "").strip() or None
        dt[pattern] = entry
    return {"version": VERSION, "probes": files, "dt_wiring": dt}


_WORD = re.compile(r"0x[0-9a-fA-F]+|\d+")
_TAG = re.compile(r"tag=(0x[0-9a-fA-F]+)")


def _hex_words(line):
    return [int(w, 0) for w in _WORD.findall(line)]


def pstate_rows(text):
    """Extract (tag, index, value) pstate readings from firmware_reports."""
    rows = []
    if not text:
        return rows
    for line in text.splitlines():
        m = _TAG.search(line)
        if not m:
            continue
        tag = m.group(1)
        if tag not in TAG_PSTATES:
            continue
        # Parse only the payload after a `words` key when present --
        # seq/ts fields before it must not shift the word indices.
        wm = re.search(r"words\s*[:=]?\s*(.*)", line)
        words = _hex_words(wm.group(1) if wm else line)
        # The tag itself is word 0 of the line's hex run.
        for idx in TAG_PSTATES[tag]:
            if idx < len(words):
                rows.append((tag, idx, words[idx]))
    return rows


def _pstate_counts(text):
    counts = {}
    for tag, _idx, value in pstate_rows(text):
        counts.setdefault(tag, {}).setdefault(value, 0)
        counts[tag][value] += 1
    return counts


def _fmt_pstate(v):
    mhz = PSTATE_MHZ.get(v)
    return f"P{v:#x} ({mhz} MHz)" if mhz else f"P{v:#x}"


def _kv_lines(text):
    """Parse `key: value`/`key = value` lines out of a debugfs status file."""
    out = {}
    for line in (text or "").splitlines():
        m = re.match(r"\s*([A-Za-z0-9_ \-./]+?)\s*[:=]\s*(.+?)\s*$", line)
        if m:
            out[m.group(1).strip()] = m.group(2).strip()
    return out


def _nibble(val, n):
    try:
        return (int(str(val), 0) >> (4 * n)) & 0xF
    except ValueError:
        return None


def _diff_text(idle, load, limit=20):
    """Line-level diff of two captures, as (removed, added) line lists."""
    a = (idle or "").splitlines()
    b = (load or "").splitlines()
    import difflib
    removed, added = [], []
    for line in difflib.unified_diff(a, b, lineterm=""):
        if line.startswith("-") and not line.startswith("---"):
            removed.append(line[1:])
        elif line.startswith("+") and not line.startswith("+++"):
            added.append(line[1:])
    return removed[:limit], added[:limit]


def _section(out, title):
    out.append("")
    out.append(f"## {title}")


def diff(idle, load):
    """Human report: idle capture dict vs load capture dict."""
    out = ["# M5 perf-state / CLPC / PMC diff (idle -> load)"]
    probes = load.get("probes", {})

    _section(out, "1. GPU core pstate (firmware_reports)")
    idle_c = _pstate_counts(idle.get("probes", {}).get(
        "/sys/kernel/debug/aurora-g17/firmware_reports"))
    load_c = _pstate_counts(probes.get(
        "/sys/kernel/debug/aurora-g17/firmware_reports"))
    for tag in sorted(set(idle_c) | set(load_c)):
        for side, counts in (("idle", idle_c.get(tag, {})),
                             ("load", load_c.get(tag, {}))):
            dist = ", ".join(f"{_fmt_pstate(v)} x{n}"
                             for v, n in sorted(counts.items()))
            out.append(f"  tag={tag} {side}: {dist or 'no samples'}")
    lo = min(load_c.get("0x1b") or load_c.get("0x19") or {0: 0})
    if lo and lo <= 4:
        out.append("  WARNING: load pstate at or below P4 (~796 MHz) -- "
                   "GPU is not climbing the ladder under decode.")

    _section(out, "2. aurora-g17/power")
    rem, add = _diff_text(
        idle.get("probes", {}).get("/sys/kernel/debug/aurora-g17/power"),
        probes.get("/sys/kernel/debug/aurora-g17/power"))
    if rem or add:
        out.append("  changed lines:")
        out += [f"    - {l}" for l in rem] + [f"    + {l}" for l in add]
    else:
        out.append("  identical (or absent both sides)")

    def status_rows(which, pred):
        rows = {}
        for path, text in sorted(probes.items()):
            if text is None or not pred(path):
                continue
            kv = _kv_lines(text)
            host_gpu = [k for k in kv if "host_gpu" in k]
            floors = {k: v for k, v in kv.items()
                      if re.search(r"(dcs|soc|floor|honour|enable|agent)",
                                   k, re.I)}
            rows[path] = {"host_gpu": {k: kv[k] for k in host_gpu},
                          "floors": floors}
        return rows

    _section(out, "3. CLPC (*performance-controller*/status)")
    clpc = status_rows("clpc", lambda p: "performance-controller" in p)
    if not clpc:
        out.append("  no CLPC status files captured")
    for path, row in clpc.items():
        out.append(f"  {path}:")
        out.append(f"    host_gpu link: "
                   f"{row['host_gpu'] or 'ABSENT -- apple,clpc not linked'}")
        for k, v in sorted(row["floors"].items()):
            out.append(f"    {k}: {v}")

    _section(out, "4. PMC (apple-pmc/*/status)")
    pmc = status_rows("pmc", lambda p: "apple-pmc" in p)
    if not pmc:
        out.append("  no PMC status files captured")
    for path, row in pmc.items():
        out.append(f"  {path}:")
        for k, v in sorted(row["floors"].items()):
            note = ""
            if re.search(r"agent1", k, re.I):
                dcs, soc = _nibble(v, 0), _nibble(v, 1)
                if dcs is not None:
                    note = f"  -> DCS={dcs} SOC={soc}"
            out.append(f"    {k}: {v}{note}")

    _section(out, "5. DT wiring")
    dt = load.get("dt_wiring", {})
    for pattern, entry in sorted(dt.items()):
        matched = entry.get("matched", [])
        if not matched:
            out.append(f"  {pattern}: ABSENT")
            continue
        for path in matched:
            status = (entry.get("status") or {}).get(path)
            suffix = f" = {status!r}" if status else ""
            out.append(f"  {path}{suffix}")
    if not any(dt.get(p, {}).get("matched")
               for p in DT_PATTERNS if "apple,clpc" in p):
        out.append("  apple,clpc: NOT LINKED on sgx/gpu -- no CLPC "
                   "vote for DCS/SOC while the GPU runs.")

    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("snapshot", help="run the five read-only probes")
    d = sub.add_parser("diff", help="diff two snapshots")
    d.add_argument("idle")
    d.add_argument("load")
    args = ap.parse_args(argv)

    if args.cmd == "snapshot":
        json.dump(snapshot(), sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return 0
    with open(args.idle) as f:
        idle = json.load(f)
    with open(args.load) as f:
        load = json.load(f)
    sys.stdout.write(diff(idle, load))
    return 0


if __name__ == "__main__":
    sys.exit(main())
