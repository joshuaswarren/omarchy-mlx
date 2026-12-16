#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "mlx.lock": "0c3506e0f74e2cde32f39ecdd8b6904eafd2131dc4fe228b82d3a9aaf38e8638",
    "overlay/mlx/backend/omarchy/encoder.cpp": "a170c9279a08a122de07328249c1a9cc2a910351e5f3a5cb31c20e6572e0876c",
    "overlay/mlx/backend/omarchy/encoder.h": "1e247ab4c18e4624ac717ef95154580715719c15b61a61214011b5de62f3314f",
    "overlay/mlx/backend/omarchy/dep_tracker.h": "b3d452557e305f938b38a48628e7455e49e4d5dcef1c351cc9d89d0f4ada0768",
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "6c73dc386756a9e742a1868f0c7f6318745ee07b1ec133436e38406ace460e35",
    "overlay/mlx/backend/omarchy/fused_chain.h": "cfde696f709ad0ac79024fe8ac360deaf2cd5780672a579e5ff46fa3f8997d59",
    "overlay/mlx/backend/omarchy/allocator.cpp": "cfb9b98b6fb799b5f6ac4bf3caf21f7a1ea843028246de02f62e0b81b371c414",
    "overlay/mlx/backend/omarchy/primitives.cpp": "670b7202d22572beb2775d4f81640d4e6363e1ae551d33303ceb88648fdb5daa",
    "overlay/mlx/backend/omarchy/device.h": "7a41c176daa3844143955fa1fd9af8029da8bd40dc54be1276cd23f50979e4bc",
    "overlay/mlx/backend/omarchy/qmm_prefill_select.h": "246114d7ec21d6d15c3eed90b1a9d4ec530812c332b67159ba5ead61c9fad04b",
    "overlay/mlx/backend/omarchy/shaders/qmm_coopmat.comp": "920d3cc7d6f0cbcbb9af3fa430bde229fc68728a50f48af697215a4e4857a951",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
