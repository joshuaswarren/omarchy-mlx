#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ABBA bench: _omarchy_prefill_headroom_bytes, per-call dist scan vs memoized.

``_omarchy_prefill_headroom_bytes`` (mlx-lm-prefill-step-memory.patch) probes
``importlib.metadata.version("mlx-omarchy")`` on every call. That call walks
the installed-distribution metadata index - ~28 ms on this host - and runs
once per ``generate_step`` plus once more through ``_omarchy_rechoose_step``
(kv-presize) at the prefill->decode boundary, i.e. ~56 ms of host time per
request on the serve path. The probe's answer cannot change inside a
process; the patch memoizes it in ``_omarchy_backend_packaged``.

Arm A is the function as shipped at HEAD (extracted from the patch's added
block), arm B the worktree patch with the memoized probe. Both are exec'd
with a stub ``mx`` so the bench needs no mlx; ``importlib.metadata`` is real.
Measured under two dist states: absent (PackageNotFoundError path) and
installed (a synthetic .dist-info on sys.path, matching the serve host).
"""
from __future__ import annotations

import argparse
import importlib.metadata
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATCH = "patches/mlx-lm-0.32/mlx-lm-prefill-step-memory.patch"


def patch_text(ref: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{ref}:{PATCH}"],
        capture_output=True, text=True, check=True,
    ).stdout


def helper_block(text: str) -> str:
    """All added lines of the first hunk (the module-level helper block)."""
    out, in_hunk = [], False
    for line in text.splitlines():
        if line.startswith("@@ "):
            if in_hunk:
                break
            in_hunk = True
            continue
        if in_hunk:
            if line.startswith("+"):
                out.append(line[1:])
            elif not line.startswith(" "):
                break
    return "\n".join(out)


class StubMX:
    @staticmethod
    def device_info():
        return {"unified_memory": True, "total_memory": 1 << 34}

    @staticmethod
    def get_active_memory():
        return 1 << 30


def load_arm(text: str, name: str):
    ns = {"mx": StubMX}
    exec(compile(helper_block(text), name, "exec"), ns)
    return ns["_omarchy_prefill_headroom_bytes"]


def make_distinfo(root: Path) -> None:
    d = root / "mlx_omarchy-1.0.0.dist-info"
    d.mkdir(parents=True)
    (d / "METADATA").write_text("Metadata-Version: 2.1\nName: mlx-omarchy\nVersion: 1.0.0\n")
    (d / "RECORD").write_text("")


def timed_calls(fn, n: int) -> float:
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--calls", type=int, default=40)
    args = ap.parse_args()

    base = patch_text("HEAD")
    work = (ROOT / PATCH).read_text()

    with tempfile.TemporaryDirectory() as td:
        fake_site = Path(td) / "site"
        make_distinfo(fake_site)

        for state, extra_path in (("absent", None), ("installed", str(fake_site))):
            if extra_path:
                sys.path.insert(0, extra_path)
                importlib.invalidate_caches()
            a_fn = load_arm(base, f"base_{state}")
            b_fn = load_arm(work, f"work_{state}")

            # parity: same return value, and B's probe truly ran once
            ra, rb = a_fn(), b_fn()
            assert ra == rb, (state, ra, rb)
            rb2 = b_fn()
            assert rb == rb2, (state, rb, rb2)

            a_t, b_t = [], []
            for rep in range(args.reps):
                arm = timed_calls(a_fn, args.calls) if rep % 2 == 0 else timed_calls(b_fn, args.calls)
                (a_t if rep % 2 == 0 else b_t).append(arm)
                arm = timed_calls(b_fn, args.calls) if rep % 2 == 0 else timed_calls(a_fn, args.calls)
                (b_t if rep % 2 == 0 else a_t).append(arm)

            am, bm = statistics.median(a_t), statistics.median(b_t)
            print(f"{state:>9}: base {am*1e6:9.1f} us/call  memo {bm*1e6:8.1f} us/call"
                  f"  speedup {am/bm:8.1f}x   (headroom={ra})")

            if extra_path:
                sys.path.remove(extra_path)
                importlib.invalidate_caches()
    return 0


if __name__ == "__main__":
    sys.exit(main())
