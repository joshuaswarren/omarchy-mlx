#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ABBA bench: chunked-SDPA tile resolution, per-call file IO vs memoized.

``sdpa_prefill`` calls ``resolve_tiles`` on every eligible attention call -
every layer of every prefill step once the score buffer clears
CHUNK_MIN_BYTES (a 32K prompt at prefill_step 512 on a 60-layer model is
~3800 calls). Arm A is ``resolve_tiles`` as shipped: ``load_tile_cache``
opens, reads and json-parses the tile cache file and ``_device_label``
queries the driver on every call. Arm B is the patched module: the parsed
cache is keyed on (path, mtime_ns, ctime_ns, ino, size) so a call only
stats the file, and the device label is computed once (a failed query
returns "unknown" without pinning it).

Arm A is loaded from the module at the merge-base of HEAD and main (pass
``--base`` to pin another ref), arm B from the worktree, so the comparison
is the shipped diff, not a re-implementation — and the bench refuses to
run when both arms resolve to the same source. Every rep re-asserts the
tile pair is identical. ``device`` is passed explicitly so the bench needs
no mlx.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "scripts" / "omarchy_prefill_sdpa.py"


def load_module(source_text: str, label: str) -> types.ModuleType:
    mod = types.ModuleType(label)
    mod.__file__ = str(SOURCE)
    exec(compile(source_text, str(SOURCE), "exec"), mod.__dict__)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--calls", type=int, default=200)
    ap.add_argument("--base", default=None,
                    help="git ref arm A loads the module from "
                         "(default: merge-base of HEAD and origin/main)")
    args = ap.parse_args()

    if args.base is None:
        base_ref = "origin/main"
        chk = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--verify", base_ref],
            capture_output=True, text=True)
        if chk.returncode != 0:
            base_ref = "main"
        mb = subprocess.run(
            ["git", "-C", str(ROOT), "merge-base", "HEAD", base_ref],
            capture_output=True, text=True, check=True)
        args.base = mb.stdout.strip()
    base_text = subprocess.run(
        ["git", "-C", str(ROOT), "show",
         f"{args.base}:scripts/omarchy_prefill_sdpa.py"],
        capture_output=True, text=True, check=True,
    ).stdout
    work_text = SOURCE.read_text()
    if base_text == work_text:
        print(f"arm A ({args.base}) and the worktree module are identical "
              "- nothing to measure; pass --base <ref> for the pre-change "
              "version", file=sys.stderr)
        return 2
    a = load_module(base_text, "prefill_sdpa_base")
    b = load_module(work_text, "prefill_sdpa_memo")

    with tempfile.TemporaryDirectory() as td:
        cache = Path(td) / "tiles.json"
        key = a.tile_key("testdev", "bf16", 1, 16, 128, 8192, 8192)
        cache.write_text(json.dumps({key: {"entries": {"256x1024": 4.0},
                                           "best": [256, 1024]}}))
        import os
        os.environ["MLX_OMARCHY_PREFILL_TILE_CACHE"] = str(cache)

        want = a.resolve_tiles(1, 16, 128, 8192, 8192, "bf16", device="testdev")
        got = b.resolve_tiles(1, 16, 128, 8192, 8192, "bf16", device="testdev")
        assert got == want == (256, 1024), (want, got)

        # cache file rewritten between calls must be re-read (freshness).
        # A stat-keyed memo cannot see a same-size in-place rewrite inside
        # one mtime/ctime tick (record_tile sidesteps this by refreshing
        # the memo itself), so the check writes a different-size file.
        cache.write_text(json.dumps({key: {"entries": {"512x2048": 9.0},
                                           "best": [512, 2048]},
                                     "filler": {"best": [1, 1]}}))
        got = b.resolve_tiles(1, 16, 128, 8192, 8192, "bf16", device="testdev")
        assert got == (512, 2048), f"memo served stale data: {got}"
        cache.write_text(json.dumps({key: {"entries": {"256x1024": 4.0},
                                           "best": [256, 1024]}}))
        print("parity: cached + post-rewrite resolutions identical")

        a_ms, b_ms = [], []
        for rep in range(args.reps):
            for tag in "ab" if rep % 2 == 0 else "ba":
                mod = a if tag == "a" else b
                t0 = time.perf_counter()
                for _ in range(args.calls):
                    out = mod.resolve_tiles(
                        1, 16, 128, 8192, 8192, "bf16", device="testdev")
                ms = (time.perf_counter() - t0) * 1000.0
                assert out == want, f"parity break rep {rep} arm {tag}"
                (a_ms if tag == "a" else b_ms).append(ms)
                print(f"rep {rep} {tag}: {ms:10.2f} ms / {args.calls} calls")

        am, bm = statistics.median(a_ms), statistics.median(b_ms)
        print(f"\ncalls={args.calls} reps={args.reps}")
        print(f"per-call file IO median {am / args.calls * 1000:10.1f} us")
        print(f"memoized          median {bm / args.calls * 1000:10.1f} us")
        print(f"speedup {am / bm:8.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
