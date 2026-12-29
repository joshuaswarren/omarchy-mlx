#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "mlx.lock": "4715d37c044b8aff5b27ef65f816e82abdfad508147c42f80a94780cbbdf5483",
    "overlay/mlx/backend/omarchy/encoder.cpp": "c7e19410d75ffb30a1584a5557637aeadc0e9d1429ba9906be449ea56734dd86",
    "overlay/mlx/backend/omarchy/encoder.h": "34293c20ed7f76b0910aefcb5ff2ebae83ec93f9f7539c8c3370795d9b0f94b0",
    "overlay/mlx/backend/omarchy/dep_tracker.h": "a74d735e1125c836652ce92d36357e4463c32ed81f82a1a17e0264e428ec353d",
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "8f550d57aad7ebd66f988da1dc9ba03fbcfbf9775ff00d6706ec9aed991ebf76",
    "overlay/mlx/backend/omarchy/fused_chain.h": "479c3fa180fb3a7724742181482b7911dfc81d5fd260ac59cd308b446c70c33b",
    "overlay/mlx/backend/omarchy/allocator.cpp": "ddddd7eb5c7b9c4d5944c84a4246f0537bf36b2e7aeb78cd2b027c9840772927",
    "overlay/mlx/backend/omarchy/primitives.cpp": "6511e2359af31b72ff33c604d8049b454dca5d23ea48312109be178962cd8a7e",
    "overlay/mlx/backend/omarchy/device.h": "b78bdeeeddf1c2ca10f665e348db2fa89b58136be53699ad455d83f91fc9b080",
    "overlay/mlx/backend/omarchy/qmm_prefill_select.h": "1e1a5469b3c23689494d7f49d58acf2a8e2337e0cb67d52fce24d91713e29fb4",
    "overlay/mlx/backend/omarchy/shaders/qmm_coopmat.comp": "920d3cc7d6f0cbcbb9af3fa430bde229fc68728a50f48af697215a4e4857a951",
    "overlay/mlx/backend/omarchy/shaders/sdpa_decode_native_rope.comp": "d13ab4730022bfa9d8993a049c74f2bd282db4b53f927a0bbb6d57e919044290",
    "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp": "3a8751ce8ebe435cbd7ad6df645af257716bf28d325556d5504bd87733934aaf"
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
