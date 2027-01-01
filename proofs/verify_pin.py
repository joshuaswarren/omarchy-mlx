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
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "f601f198280e35d856c8d422b47d6121c826812931782934ee5b83ea7faa5ca0",
    "overlay/mlx/backend/omarchy/fused_chain.h": "479c3fa180fb3a7724742181482b7911dfc81d5fd260ac59cd308b446c70c33b",
    "overlay/mlx/backend/omarchy/allocator.cpp": "d64e6d9c25ca8bb912df071c6a7bb47db3c8e151d546c7d568f8fbf31030024d",
    "overlay/mlx/backend/omarchy/primitives.cpp": "3da4f22db160d8efd2ebd17e4ceb541a613795f77a7893903643213e315b3e6d",
    "overlay/mlx/backend/omarchy/device.h": "ef89b4825622fcd7f55f498523af9820b9211657b38700ab27df619c97e11f07",
    "overlay/mlx/backend/omarchy/qmm_prefill_select.h": "97181a6303751adf019ef26e8c38ea015f9033df104cdeece71ef2feffcf2c3b",
    "overlay/mlx/backend/omarchy/shaders/qmm_coopmat.comp": "ff061cfc739abd3bd7684eb244ac6305f0dabab83bcf29bd9235dfcb78a41ef9",
    "overlay/mlx/backend/omarchy/shaders/sdpa_decode_native_rope.comp": "d13ab4730022bfa9d8993a049c74f2bd282db4b53f927a0bbb6d57e919044290",
    "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp": "23c268db5b7d5a6c95606bb0fe017710205f26618f987f521abd6adb4f97ed98"
}

# The masked Vulkan primitives in this PR have a different reviewed source pin.
PINS["overlay/mlx/backend/omarchy/primitives.cpp"] = "e0e14570cd2ecc2bf5afd12bccbdc0af594a1c28444417c0ba04ed0ad225c386"
if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
