#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "mlx.lock": "47fee8fa7eadbc47e06e57c30821c5029eeafb7bdb7a3bdca1391e0ddd8e44b5",
    "overlay/mlx/backend/omarchy/encoder.cpp": "4934dbc985824f31db534d6efb092991c100236ae187ad71159b4f895446487b",
    "overlay/mlx/backend/omarchy/encoder.h": "d26fcec98b265d57e6697e6d92a456e76b7568303b91b6b58ae39ff90ec70033",
    "overlay/mlx/backend/omarchy/dep_tracker.h": "b3d452557e305f938b38a48628e7455e49e4d5dcef1c351cc9d89d0f4ada0768",
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "5afd512ca14d598917197d7e74231d81bf2090da3f789c417cc8a9b3d87eb6ce",
    "overlay/mlx/backend/omarchy/fused_chain.h": "58eb49bf4be87b54356bf8d8490083a8f1c0f9d15b29a9f25656e05546e2b6ef",
    "overlay/mlx/backend/omarchy/allocator.cpp": "a83ebf7deeb0d429f3d5feac524c69a92121e68371e46afa2c4ccea44e07e564",
    "overlay/mlx/backend/omarchy/primitives.cpp": "08281984a7a460d1fa597508b039c3725322d21af1f20711b5406a3f6a31f41d",
    "overlay/mlx/backend/omarchy/device.h": "a88e22095aebaaad9b25caa03d31c154ad4732183715f89c42527526e3fcce17",
    "overlay/mlx/backend/omarchy/qmm_prefill_select.h": "12a4081a5a1894250ddad335b15a67a388627b7faecaa60bb1bae4c1194d33df",
    "overlay/mlx/backend/omarchy/shaders/qmm_coopmat.comp": "920d3cc7d6f0cbcbb9af3fa430bde229fc68728a50f48af697215a4e4857a951",
    # Barrier.lean: shared-memory blocks of the #2481 SDPA path and the QMM tiles.
    "overlay/mlx/backend/omarchy/shaders/sdpa_decode_native_rope.comp": "d13ab4730022bfa9d8993a049c74f2bd282db4b53f927a0bbb6d57e919044290",
    "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp": "78eb7bd6b9c546287e0cb8c32377906c5afb059220ee3713c772cbb34449e7b3",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")