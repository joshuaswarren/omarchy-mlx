#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "mlx.lock": "47fee8fa7eadbc47e06e57c30821c5029eeafb7bdb7a3bdca1391e0ddd8e44b5",
    "overlay/mlx/backend/omarchy/encoder.cpp": "9e43ccb71d3a6cded15fcd2e57c182e0907f664c039246b53e14ec62f04817e7",
    "overlay/mlx/backend/omarchy/encoder.h": "dec7e7330857b9ad35b74b500d2a8633f9b44b0d64e537dd9ebe5733c9bec6dd",
    "overlay/mlx/backend/omarchy/dep_tracker.h": "ab44842f7372f8a664a1b426b9b90318fcdb6ddce0ee331992ab27642b3c5bce",
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "eb4505454f08ed6bb89ebfb80bf0e527357079441bbf04eb3e5af12cc89c2d30",
    "overlay/mlx/backend/omarchy/fused_chain.h": "58eb49bf4be87b54356bf8d8490083a8f1c0f9d15b29a9f25656e05546e2b6ef",
    "overlay/mlx/backend/omarchy/allocator.cpp": "1598aa79e36295d7df06a4c5daecd06149b15a6c457a4675329236038f9bfc99",
    "overlay/mlx/backend/omarchy/primitives.cpp": "c128885c56a297ca10b104be3fee9e008109026bc71f0e0c9fe0ec421562ba03",
    "overlay/mlx/backend/omarchy/device.h": "5efe51e9d6bd806f09b69b737b4326d6cc9fe1644fd6ddaad5d05af432b3dda0",
    "overlay/mlx/backend/omarchy/qmm_prefill_select.h": "12a4081a5a1894250ddad335b15a67a388627b7faecaa60bb1bae4c1194d33df",
    "overlay/mlx/backend/omarchy/shaders/qmm_coopmat.comp": "920d3cc7d6f0cbcbb9af3fa430bde229fc68728a50f48af697215a4e4857a951",
    "overlay/mlx/backend/omarchy/shaders/sdpa_decode_native_rope.comp": "d13ab4730022bfa9d8993a049c74f2bd282db4b53f927a0bbb6d57e919044290",
    "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp": "78eb7bd6b9c546287e0cb8c32377906c5afb059220ee3713c772cbb34449e7b3"
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
