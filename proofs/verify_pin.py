#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "mlx.lock": "4715d37c044b8aff5b27ef65f816e82abdfad508147c42f80a94780cbbdf5483",
    "overlay/mlx/backend/omarchy/encoder.cpp": "fcdb4d4751ea259a9bcd92244c022d5d7def27d3bd256e589e01301f3eb0142d",
    "overlay/mlx/backend/omarchy/encoder.h": "7f5a00f16e29fa6da1649895364dd1a3d5166f6b3aa60261d361a51e732682b9",
    "overlay/mlx/backend/omarchy/dep_tracker.h": "a74d735e1125c836652ce92d36357e4463c32ed81f82a1a17e0264e428ec353d",
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "3f46e66dd0a25f8020baee9901e27ce2af3ef037057563ac4a31c51260c52e68",
    "overlay/mlx/backend/omarchy/fused_chain.h": "479c3fa180fb3a7724742181482b7911dfc81d5fd260ac59cd308b446c70c33b",
    "overlay/mlx/backend/omarchy/allocator.cpp": "e5089ad313c0c13583316cd0111503f92ea419b977d4e6f821a4b69576063b59",
    "overlay/mlx/backend/omarchy/primitives.cpp": "711fddc4cd88bcb95b2cfe0df839f38fd85c75209746c5f3d13e251b216d79f5",
    "overlay/mlx/backend/omarchy/device.h": "3a23753f204f361b60bff6131fe0895559747cbf7487f847e5f5faf43f95a580",
    "overlay/mlx/backend/omarchy/gather_qmm_prefill_select.h": "55a628c0e824e80460af699c9b2657959dd339511dcbf0e795e017cedef3e948",
    "overlay/mlx/backend/omarchy/qmm_prefill_select.h": "1e1a5469b3c23689494d7f49d58acf2a8e2337e0cb67d52fce24d91713e29fb4",
    "overlay/mlx/backend/omarchy/shaders/qmm_coopmat.comp": "920d3cc7d6f0cbcbb9af3fa430bde229fc68728a50f48af697215a4e4857a951",
    "overlay/mlx/backend/omarchy/shaders/sdpa_decode_native_rope.comp": "d13ab4730022bfa9d8993a049c74f2bd282db4b53f927a0bbb6d57e919044290",
    "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp": "23c268db5b7d5a6c95606bb0fe017710205f26618f987f521abd6adb4f97ed98"
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
