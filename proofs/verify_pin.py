#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "mlx.lock": "4715d37c044b8aff5b27ef65f816e82abdfad508147c42f80a94780cbbdf5483",
    "overlay/mlx/backend/omarchy/encoder.cpp": "9e43ccb71d3a6cded15fcd2e57c182e0907f664c039246b53e14ec62f04817e7",
    "overlay/mlx/backend/omarchy/encoder.h": "dec7e7330857b9ad35b74b500d2a8633f9b44b0d64e537dd9ebe5733c9bec6dd",
    "overlay/mlx/backend/omarchy/dep_tracker.h": "a74d735e1125c836652ce92d36357e4463c32ed81f82a1a17e0264e428ec353d",
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "8013bfdf42da25b8f9597bf69026006a4f13a708ebba1fe3982503427b2654c0",
    "overlay/mlx/backend/omarchy/fused_chain.h": "8150ec83de160506c312262f7bff592625765b487fc9147b8abc2546a8042f70",
    "overlay/mlx/backend/omarchy/allocator.cpp": "1598aa79e36295d7df06a4c5daecd06149b15a6c457a4675329236038f9bfc99",
    # The slab dequant branch reads three existing buffers and writes a fresh
    # output through the tracked encoder; it does not change the replay model.
    "overlay/mlx/backend/omarchy/primitives.cpp": "5babb491aa890dd2de3d700499ad1086b0166ab45f1fc35952b6209981816cbf",
    "overlay/mlx/backend/omarchy/device.h": "b0f07d98cd43645b6a06135cd7969ab8aa7b5419f8434a0cc7b5791d1f450ceb",
    "overlay/mlx/backend/omarchy/qmm_prefill_select.h": "031bf943ad5365075e0dd90ea39bd81afeff08af4b3f8f15a8aa7df83a98f060",
    "overlay/mlx/backend/omarchy/shaders/qmm_coopmat.comp": "920d3cc7d6f0cbcbb9af3fa430bde229fc68728a50f48af697215a4e4857a951",
    "overlay/mlx/backend/omarchy/shaders/sdpa_decode_native_rope.comp": "d13ab4730022bfa9d8993a049c74f2bd282db4b53f927a0bbb6d57e919044290",
    "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp": "95f5293b2c77998c72751677923c60d082877262a245330e44c9c93803b52a52"
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
