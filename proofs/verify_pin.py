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
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "8b1066d864f30877e7dc5ae09a0c7c718b4843448aacad486cd913592515688a",
    "overlay/mlx/backend/omarchy/fused_chain.h": "c39b4cbc4984b4d5067d2e10719edcd059b0a3655639079d79354a84dcb94aaf",
    "overlay/mlx/backend/omarchy/allocator.cpp": "7fa9e5b704729bd58e89176a740d32e8fbce98acc1b0a46a20bdeb3c7bbe3fe3",
    "overlay/mlx/backend/omarchy/primitives.cpp": "f0a8c3675ac1478ba2ea27756e543a27d12dc15153bb726d6e0f4d4db84194d2",
    "overlay/mlx/backend/omarchy/device.h": "72f5f70c9b4a279e912652ac3110184104bbc6f3ee0a81d164942c003b435b01",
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