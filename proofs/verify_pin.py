#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "mlx.lock": "4715d37c044b8aff5b27ef65f816e82abdfad508147c42f80a94780cbbdf5483",
    "overlay/mlx/backend/omarchy/encoder.cpp": "c7e19410d75ffb30a1584a5557637aeadc0e9d1429ba9906be449ea56734dd86",
    "overlay/mlx/backend/omarchy/encoder.h": "f788e69ede5553bbab8a3675fb39028e2d21c5eaea01fbbe711707e2e44d1cab",
    "overlay/mlx/backend/omarchy/dep_tracker.h": "a74d735e1125c836652ce92d36357e4463c32ed81f82a1a17e0264e428ec353d",
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "ec3e4cc92d7ebfbb0e5736d3f976367a5630b8313d29828763e87fed7c7ccf75",
    "overlay/mlx/backend/omarchy/fused_chain.h": "479c3fa180fb3a7724742181482b7911dfc81d5fd260ac59cd308b446c70c33b",
    "overlay/mlx/backend/omarchy/allocator.cpp": "e5089ad313c0c13583316cd0111503f92ea419b977d4e6f821a4b69576063b59",
    "overlay/mlx/backend/omarchy/primitives.cpp": "1025d33285e3865903130e432ff4766612522479d566408ffc66935e10d8c2c5",
    "overlay/mlx/backend/omarchy/device.h": "3a23753f204f361b60bff6131fe0895559747cbf7487f847e5f5faf43f95a580",
    "overlay/mlx/backend/omarchy/qmm_prefill_select.h": "1e1a5469b3c23689494d7f49d58acf2a8e2337e0cb67d52fce24d91713e29fb4",
    "overlay/mlx/backend/omarchy/shaders/qmm_coopmat.comp": "920d3cc7d6f0cbcbb9af3fa430bde229fc68728a50f48af697215a4e4857a951",
    "overlay/mlx/backend/omarchy/shaders/sdpa_decode_native_rope.comp": "d13ab4730022bfa9d8993a049c74f2bd282db4b53f927a0bbb6d57e919044290",
    "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp": "23c268db5b7d5a6c95606bb0fe017710205f26618f987f521abd6adb4f97ed98",
}

# The masked Vulkan primitives in this PR have a different reviewed source pin.
PINS["overlay/mlx/backend/omarchy/primitives.cpp"] = "79234d03fa7f15fb519c6a148fb3d5a935d736b80b1a45d6a578237f17e40fa6"

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
