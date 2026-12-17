#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "mlx.lock": "0c3506e0f74e2cde32f39ecdd8b6904eafd2131dc4fe228b82d3a9aaf38e8638",
    "overlay/mlx/backend/omarchy/encoder.cpp": "d4f852675ec2257744deda6012fbad085b0f96b28ca24a92cfeb829a125c0798",
    "overlay/mlx/backend/omarchy/encoder.h": "c6d57a5d50e1052fecee171c48e204da7bf34703fe3e70fa8cf907bab8363306",
    "overlay/mlx/backend/omarchy/dep_tracker.h": "b3d452557e305f938b38a48628e7455e49e4d5dcef1c351cc9d89d0f4ada0768",
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "aed92d90d514d24970c578edd9427215e6d4c311ed1f20013d00efde4f260cfb",
    "overlay/mlx/backend/omarchy/fused_chain.h": "46c3282d189d85e864a1215bf29debe9f854fd65f3af76c14f60125ecad34db6",
    "overlay/mlx/backend/omarchy/allocator.cpp": "cfb9b98b6fb799b5f6ac4bf3caf21f7a1ea843028246de02f62e0b81b371c414",
    "overlay/mlx/backend/omarchy/primitives.cpp": "70f5c9aa51ec0e5ba71b2e0229b076aa7aa928bc7bc888da2e430e84bf387a0d",
    "overlay/mlx/backend/omarchy/device.h": "d477eb13f941cba2ba0089c3b85b8526280b226ea12085ff482f9e8f8eb08c4f",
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
