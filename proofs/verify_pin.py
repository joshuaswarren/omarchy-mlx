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
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "b497029e04b33e50295c82807f8979565bf66953aa649fb6c1f5a420242ea12a",
    "overlay/mlx/backend/omarchy/fused_chain.h": "58eb49bf4be87b54356bf8d8490083a8f1c0f9d15b29a9f25656e05546e2b6ef",
    "overlay/mlx/backend/omarchy/allocator.cpp": "1598aa79e36295d7df06a4c5daecd06149b15a6c457a4675329236038f9bfc99",
    "overlay/mlx/backend/omarchy/primitives.cpp": "4e0e737b9af3c76a016cc9de158aea1a0ac960924b06052ced4c28cd0b1ac63c",
    "overlay/mlx/backend/omarchy/device.h": "036558e66e23337eb40ffa2e54d5b15a87db0e498fc6a91d6eb1dbe72b13acd2",
    "overlay/mlx/backend/omarchy/qmm_prefill_select.h": "c2b0a25f1c5fcb578894db0cb71e1847ad6ca0aa60eefcd60d7c01d991fd6de3",
    "overlay/mlx/backend/omarchy/shaders/qmm_coopmat.comp": "4c4a63d5515a303a8c136ea50bc107445911677e8c74ae9523521871c1741fa6",
    "overlay/mlx/backend/omarchy/shaders/sdpa_decode_native_rope.comp": "d13ab4730022bfa9d8993a049c74f2bd282db4b53f927a0bbb6d57e919044290",
    "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp": "95f5293b2c77998c72751677923c60d082877262a245330e44c9c93803b52a52"
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
