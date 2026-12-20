#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "mlx.lock": "47fee8fa7eadbc47e06e57c30821c5029eeafb7bdb7a3bdca1391e0ddd8e44b5",
    "overlay/mlx/backend/omarchy/encoder.cpp": "4934dbc985824f31db534d6efb092991c100236ae187ad71159b4f895446487b",
    "overlay/mlx/backend/omarchy/encoder.h": "56a07720931a9809f2510d1a70ec767bcbb9bf2ef62f393ed2491efaa3e67487",
    "overlay/mlx/backend/omarchy/dep_tracker.h": "b3d452557e305f938b38a48628e7455e49e4d5dcef1c351cc9d89d0f4ada0768",
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "50e0c5fa36acaa3e78b85dea225851ac7fc57c50c2976132226686814af11f3c",
    "overlay/mlx/backend/omarchy/fused_chain.h": "58eb49bf4be87b54356bf8d8490083a8f1c0f9d15b29a9f25656e05546e2b6ef",
    "overlay/mlx/backend/omarchy/allocator.cpp": "3cdec75543dbd488c0592ae098441cb441af2df8ab05ef3306f7a1f7f07756f3",
    "overlay/mlx/backend/omarchy/primitives.cpp": "541daa4222e12911bbebfca47905168adc886eedd61444e08e11c423b8f57515",
    "overlay/mlx/backend/omarchy/device.h": "310ee04c200a9eac031a3298370dea48aabed7a76255e525b38c6f2bf232c8b7",
    "overlay/mlx/backend/omarchy/qmm_prefill_select.h": "12a4081a5a1894250ddad335b15a67a388627b7faecaa60bb1bae4c1194d33df",
    "overlay/mlx/backend/omarchy/shaders/qmm_coopmat.comp": "920d3cc7d6f0cbcbb9af3fa430bde229fc68728a50f48af697215a4e4857a951",
    "overlay/mlx/backend/omarchy/shaders/sdpa_decode_native_rope.comp": "d13ab4730022bfa9d8993a049c74f2bd282db4b53f927a0bbb6d57e919044290",
    "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp": "79140e616c5852626e602de7604f55f11c4ea43ac3976c0244ee2b18d17d6e1e"
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")