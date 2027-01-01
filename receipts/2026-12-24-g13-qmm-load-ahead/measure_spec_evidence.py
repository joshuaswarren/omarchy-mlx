#!/usr/bin/env python3
"""Measure one load-ahead qmm_coopmat.comp build for the Coreglass sidecar.

This uses the same CPU translation as tests/test_qmm_coopmat_tiles_on_cpu.py:
the shipped GLSL is compiled as C++, dispatch is the host route for an Apple M1
case, and the scalar reference is the one in tests/shader_on_cpu/coopmat_tile.cpp.
The output and reference words are the exact bf16 bits written by that run.

  python3 receipts/2026-12-24-g13-qmm-load-ahead/measure_spec_evidence.py OUT_DIR
"""

import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tests.test_qmm_coopmat_tiles_on_cpu import Case, M1, Route, Tiles


def bf16_values(raw):
    words = struct.unpack(f"<{len(raw) // 2}H", raw)
    return [struct.unpack("=f", struct.pack("=I", word << 16))[0] for word in words]


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".work/qmm-spec-evidence")
    out.mkdir(parents=True, exist_ok=True)
    work = out / "build"
    case = Case(M1, 256, n=32, k=64)
    route = Route(work / "route")
    dispatches = route([case])[0]
    if len(dispatches) != 1:
        raise SystemExit(f"expected one dispatch, got {len(dispatches)}")
    dispatch = dispatches[0]
    if not dispatch.kernel.endswith("FullMAhead"):
        raise SystemExit(f"expected the FullM load-ahead tile, got {dispatch.kernel}")

    # The same input-line contract as test_qmm_coopmat_tiles_on_cpu.problems().
    x_start = 0 if dispatch.x == "x_f32" else case.starts[0]
    row = 0
    line = " ".join(map(str, (
        case.bits, case.group, case.batch, case.own, case.m, case.n, case.k,
        x_start, *case.starts[1:4], row, *dispatch.grid, dispatch.push,
    )))
    tiles = Tiles(work / "tiles")
    program = tiles.build(dispatch.kernel)

    candidate_bin = out / "candidate.bf16"
    reference_bin = out / "reference.bf16"
    env = os.environ.copy()
    env["CPU_TILE_DUMP"] = str(candidate_bin)
    env["CPU_TILE_REFERENCE_DUMP"] = str(reference_bin)
    ran = subprocess.run(
        [str(program)], input=line + "\n", text=True, capture_output=True,
        env=env, timeout=120, check=False,
    )
    (out / "run.log").write_text(
        f"kernel={dispatch.kernel}\ncase={case}\nline={line}\nstdout={ran.stdout}\nstderr={ran.stderr}\nrc={ran.returncode}\n",
        encoding="utf-8",
    )
    if ran.returncode != 0 or ran.stdout.strip() != "ok":
        raise SystemExit(f"CPU tile run failed; see {out / 'run.log'}")

    candidate = candidate_bin.read_bytes()
    reference = reference_bin.read_bytes()
    if len(candidate) != 256 * 32 * 2 or len(reference) != len(candidate):
        raise SystemExit(f"unexpected output sizes: {len(candidate)} and {len(reference)}")
    first = 32
    doc = {
        "kernel": dispatch.kernel,
        "case": {"device": case.device, "m": case.m, "n": case.n, "k": case.k,
                  "bits": case.bits, "group": case.group},
        "elements": 256 * 32,
        "candidate_sha256": hashlib.sha256(candidate).hexdigest(),
        "reference_sha256": hashlib.sha256(reference).hexdigest(),
        "bit_identical": candidate == reference,
        "candidate_first32": bf16_values(candidate[: first * 2]),
        "reference_first32": bf16_values(reference[: first * 2]),
    }
    (out / "measurement.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: doc[key] for key in (
        "kernel", "elements", "candidate_sha256", "reference_sha256", "bit_identical")}, indent=2))
    return 0 if candidate == reference else 1


if __name__ == "__main__":
    raise SystemExit(main())
