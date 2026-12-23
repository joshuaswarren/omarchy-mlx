#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "mlx.lock": "47fee8fa7eadbc47e06e57c30821c5029eeafb7bdb7a3bdca1391e0ddd8e44b5",
    "overlay/mlx/backend/omarchy/encoder.cpp": "9e43ccb71d3a6cded15fcd2e57c182e0907f664c039246b53e14ec62f04817e7",
    "overlay/mlx/backend/omarchy/encoder.h": "dec7e7330857b9ad35b74b500d2a8633f9b44b0d64e537dd9ebe5733c9bec6dd",
    "overlay/mlx/backend/omarchy/dep_tracker.h": "a74d735e1125c836652ce92d36357e4463c32ed81f82a1a17e0264e428ec353d",
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "eb4505454f08ed6bb89ebfb80bf0e527357079441bbf04eb3e5af12cc89c2d30",
    "overlay/mlx/backend/omarchy/fused_chain.h": "58eb49bf4be87b54356bf8d8490083a8f1c0f9d15b29a9f25656e05546e2b6ef",
    "overlay/mlx/backend/omarchy/allocator.cpp": "1598aa79e36295d7df06a4c5daecd06149b15a6c457a4675329236038f9bfc99",
    "overlay/mlx/backend/omarchy/primitives.cpp": "ab3d5037b55d4347c8f4ba4d6e52b114593207c83e640e3a57b22367e7d9d284",
    "overlay/mlx/backend/omarchy/device.h": "036558e66e23337eb40ffa2e54d5b15a87db0e498fc6a91d6eb1dbe72b13acd2",
    "overlay/mlx/backend/omarchy/qmm_prefill_select.h": "459125598683da49728255752476497e5be1fdfdd5d1faa18e95317e71a6f2f3",
    "overlay/mlx/backend/omarchy/shaders/qmm_coopmat.comp": "4b75ef6a7ea376debe0172ac457274aad99c2afd436a021b0fc69f80820f2ceb",
    "overlay/mlx/backend/omarchy/shaders/sdpa_decode_native_rope.comp": "d13ab4730022bfa9d8993a049c74f2bd282db4b53f927a0bbb6d57e919044290",
    "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp": "95f5293b2c77998c72751677923c60d082877262a245330e44c9c93803b52a52"
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
