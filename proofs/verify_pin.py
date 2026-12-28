#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "mlx.lock": "4715d37c044b8aff5b27ef65f816e82abdfad508147c42f80a94780cbbdf5483",
    "overlay/mlx/backend/omarchy/encoder.cpp": "70be2af50e06ed61af0c374e9142cd877f131fcb24b7f24761af35baf2a57132",
    "overlay/mlx/backend/omarchy/encoder.h": "c689913612d4b3bd1e94b6c4d24c2dd49bea7efddabb2e0a45d53d9416f3d01c",
    "overlay/mlx/backend/omarchy/dep_tracker.h": "a74d735e1125c836652ce92d36357e4463c32ed81f82a1a17e0264e428ec353d",
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "8f550d57aad7ebd66f988da1dc9ba03fbcfbf9775ff00d6706ec9aed991ebf76",
    "overlay/mlx/backend/omarchy/fused_chain.h": "479c3fa180fb3a7724742181482b7911dfc81d5fd260ac59cd308b446c70c33b",
    "overlay/mlx/backend/omarchy/allocator.cpp": "e8ff0f22cb837aa507028e60066b056e5d8117496c098654be9264ff4b4c61b0",
    "overlay/mlx/backend/omarchy/primitives.cpp": "1025d33285e3865903130e432ff4766612522479d566408ffc66935e10d8c2c5",
    "overlay/mlx/backend/omarchy/device.h": "b0f07d98cd43645b6a06135cd7969ab8aa7b5419f8434a0cc7b5791d1f450ceb",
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
