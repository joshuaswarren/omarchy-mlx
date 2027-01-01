"""Assemble cast_vec.comp.spec-evidence.json from the three measured arms.

usage: w82-cast-evidence.py SHADER A1.json A2.json B.json OUT.json
A1/A2 = two runs of the default (vec4) dispatch, B = MLX_OMARCHY_CAST_V4=0
(scalar) run, all on the same seeded fixture. Each arm file also carries the
CPU `<<16` reference for its inputs. The emitted sidecar judges:
  NUM-BIT-DETERMINISM  vec4 run 1 vs vec4 run 2 (same bits)
  NUM-ULP-ACCURACY     vec4 run 1 vs CPU reference (0 ULP measured; bound is 1)
"""
import hashlib
import json
import sys
from pathlib import Path


def main():
    shader, a1p, a2p, bp, outp = sys.argv[1:6]
    a1 = json.loads(Path(a1p).read_text())
    a2 = json.loads(Path(a2p).read_text())
    b = json.loads(Path(bp).read_text())
    n = a1["n"]
    assert a2["n"] == b["n"] == n
    assert a1["inputs_hex"] == a2["inputs_hex"] == b["inputs_hex"], "fixtures differ"
    assert a1["outputs_hex"] == a2["outputs_hex"], "vec4 runs are not bit-identical"
    assert a1["outputs_hex"] == b["outputs_hex"], "vec4 and scalar kernels differ"
    assert a1["outputs_hex"] == a1["reference_hex"], "vec4 differs from CPU <<16"
    assert a1["reference_hex"] == b["reference_hex"] == a2["reference_hex"]
    head = 32  # sample window, as in the shipped sidecars
    doc = {
        "schema": "coreglass/spec-evidence/v1",
        "prov": "measured",
        "source_sha256": hashlib.sha256(Path(shader).read_bytes()).hexdigest(),
        "note": ("cast_vec.comp vec4 bf16->f32 cast, dispatched as ComputeKernel::CastBF16F32V4 "
                 "(kernel id 1765) on an Apple M2 AGX GPU under Asahi Linux through the omarchy "
                 "Vulkan backend, wheel +ea0db5d. Measured on the real GPU through "
                 "mx.array.astype(bfloat16 -> float32) on a 1533-element fixture (count%4 = 1, so "
                 "the ragged tail scalar path on invocation 0 also ran). The same run under "
                 "MLX_OMARCHY_CAST_V4=0 dispatched the scalar CastBF16F32 kernel; every one of the "
                 "1533 f32 output words matched bitwise between vec4, scalar and the CPU "
                 "shift-left-16 reference. Two vec4 runs had the same output sha256. The same "
                 "source's production receipt is receipts/2027-01-01-w82-ab-cast-bf16f32-v4/: five "
                 "interleaved ABBA pairs on Qwen3.8-2B-mlx-4Bit decode, token ids identical "
                 "(sha 78bee077563e2985), +1.46% median. Measurement driver: "
                 "w82-cast-measure.py + w82-cast-evidence.py."),
        "elements": n,
        "output_sha256": a1["output_sha256"],
        "backend": "Apple M2 AGX Vulkan GPU under Asahi Linux (omarchy-mlx wheel +ea0db5d), "
                   "corroborated by the scalar kernel and the CPU <<16 reference on the same fixture",
        "compile": "GLSL cast_vec.comp compiled to SPIR-V by glslc during the overlay build; "
                   "dispatched through ComputeKernel::CastBF16F32V4",
        "capture": {
            "shape": [n],
            "dtype": "bf16 -> f32",
            "order": "contiguous",
            "runs": 3,
            "output_bytes": n * 4,
            "first_sha256": a1["output_sha256"],
            "second_sha256": a2["output_sha256"],
            "scalar_sha256": b["output_sha256"],
            "reference_sha256": a1["output_sha256"],
        },
        "fixture": ("mx.random.uniform(-64, 64, n, f32) cast to bf16 under mx.random.seed(7), "
                    "position-dependent across the bf16 range; the CPU reference expands each bf16 "
                    "word to f32 by shifting the bits left 16, the exact cast semantics"),
        "observations": [
            {
                "invariant": "NUM-BIT-DETERMINISM",
                "dtype": "f32",
                "candidate": a1["outputs"][:head],
                "reference": a2["outputs"][:head],
            },
            {
                "invariant": "NUM-ULP-ACCURACY",
                "dtype": "f32",
                "candidate": a1["outputs"][:head],
                "reference": a1["reference"][:head],
            },
        ],
    }
    Path(outp).write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {outp}: {n} elements, all arms bitwise identical")


if __name__ == "__main__":
    main()
