#!/usr/bin/env python3
"""Selftest: pass JSON on success, propagated code on failure, arg checks."""
import json
import os
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
probe = os.path.join(here, "peak_rss_probe.py")

with tempfile.TemporaryDirectory() as d:
    ok = os.path.join(d, "ok.json")
    subprocess.run(
        [sys.executable, probe, "--label", "ok", "--out", ok, "--",
         sys.executable, "-c", "x = bytearray(50_000_000); print('ran')"],
        check=True,
    )
    r = json.load(open(ok))
    assert r["exit_code"] == 0, r
    assert r["peak_rss_kib"] > 40000, f"peak too small: {r}"

    bad = os.path.join(d, "bad.json")
    rc = subprocess.run(
        [sys.executable, probe, "--label", "bad", "--out", bad, "--", "false"]
    ).returncode
    assert rc == 1, rc
    assert json.load(open(bad))["exit_code"] == 1

    rc = subprocess.run(
        [sys.executable, probe, "--label", "x", "--", "true"],
        capture_output=True,
    ).returncode
    assert rc == 2, rc

print("PASS")
