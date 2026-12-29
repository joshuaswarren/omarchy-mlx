#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "mlx.lock": "4715d37c044b8aff5b27ef65f816e82abdfad508147c42f80a94780cbbdf5483",
    "overlay/mlx/backend/omarchy/encoder.cpp": "c7e19410d75ffb30a1584a5557637aeadc0e9d1429ba9906be449ea56734dd86",
    "overlay/mlx/backend/omarchy/encoder.h": "49d0d1ac6c51c33dd2caf09a26c3233717d44b83e2f70a72266eb2c1945a1a45",
    "overlay/mlx/backend/omarchy/dep_tracker.h": "a74d735e1125c836652ce92d36357e4463c32ed81f82a1a17e0264e428ec353d",
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "59ceac555bfb030c40fcde8a1a2f5b56d573b630a736530677fd3225811dfec2",
    "overlay/mlx/backend/omarchy/fused_chain.h": "479c3fa180fb3a7724742181482b7911dfc81d5fd260ac59cd308b446c70c33b",
    "overlay/mlx/backend/omarchy/allocator.cpp": "d64e6d9c25ca8bb912df071c6a7bb47db3c8e151d546c7d568f8fbf31030024d",
    "overlay/mlx/backend/omarchy/primitives.cpp": "399fba3b160b7dfdd195ce2acb433578aa93ee646dacdf2227eb106ca141e690",
    "overlay/mlx/backend/omarchy/device.h": "ef89b4825622fcd7f55f498523af9820b9211657b38700ab27df619c97e11f07",
    "overlay/mlx/backend/omarchy/gather_qmm_prefill_select.h": "2b3678c8f375810028f9aded5feb9bb49349bef6fa1ac4182826f8c6a5fd3d89",
    "overlay/mlx/backend/omarchy/qmm_prefill_select.h": "cdb6887febe5ace0e26057c33ac4aedea7f35afec5b1cd463b5f33f22ef9ad0a",
    "overlay/mlx/backend/omarchy/shaders/qmm_coopmat.comp": "ff061cfc739abd3bd7684eb244ac6305f0dabab83bcf29bd9235dfcb78a41ef9",
    "overlay/mlx/backend/omarchy/shaders/sdpa_decode_native_rope.comp": "d13ab4730022bfa9d8993a049c74f2bd282db4b53f927a0bbb6d57e919044290",
    "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp": "23c268db5b7d5a6c95606bb0fe017710205f26618f987f521abd6adb4f97ed98"
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
