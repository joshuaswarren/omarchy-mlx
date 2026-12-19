#!/usr/bin/env python3
"""E2E probe for omarchy-mlx#2643: does a real eligible model dispatch the
KV8 stage64 kernel through bench_decode?

Runs bench_decode.py once under MLX_OMARCHY_TRACE_DISPATCH=1 with
MLX_OMARCHY_SDPA_KV8_STAGE64=1 forced on, parses the dispatched kernel
ids from stderr, and asserts the Stage64 id appears. Prints one PROBE
JSON line; exit 0 only when the run succeeded AND stage64 dispatched.

Usage:
    python3 scripts/stage64_e2e_probe.py --model /path/to/snapshot \
        [--tokens 32]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
from test_sdpa_split_qkv_hd256 import _compute_kernel_ids  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--kv-bits", type=int, default=8)
    ap.add_argument("--kv-group-size", type=int, default=64)
    args = ap.parse_args()

    ids = _compute_kernel_ids()
    stage = ids["SdpaDecodeSplitQ8MsP1R8Stage64BF16Hd256"]
    direct = ids["SdpaDecodeSplitQ8MsP1R8BF16Hd256"]

    env = dict(os.environ)
    env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    env["MLX_OMARCHY_SDPA_KV8_STAGE64"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "bench_decode.py"),
            "--model", args.model,
            "--prompt", args.prompt,
            "--tokens", str(args.tokens),
            "--kv-bits", str(args.kv_bits),
            "--kv-group-size", str(args.kv_group_size),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=3600,
    )
    disps = [int(x) for x in re.findall(r"DISPATCH kernel=(\d+)", proc.stderr)]
    row = None
    for line in proc.stdout.splitlines():
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if parsed.get("engine") == "bench_decode":
            row = parsed
    out = {
        "rc": proc.returncode,
        "stage64_id": stage,
        "direct_id": direct,
        "dispatched": disps,
        "stage64_seen": stage in disps,
        "direct_seen": direct in disps,
        "result": row,
        "stdout_tail": proc.stdout.splitlines()[-8:],
        "stderr_tail": proc.stderr.splitlines()[-12:],
    }
    print("PROBE " + json.dumps(out, sort_keys=True), flush=True)
    return 0 if proc.returncode == 0 and stage in disps else 1


if __name__ == "__main__":
    sys.exit(main())
