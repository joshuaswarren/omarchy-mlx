#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "mlx.lock": "4715d37c044b8aff5b27ef65f816e82abdfad508147c42f80a94780cbbdf5483",
    "overlay/mlx/backend/omarchy/encoder.cpp": "9e43ccb71d3a6cded15fcd2e57c182e0907f664c039246b53e14ec62f04817e7",
    "overlay/mlx/backend/omarchy/encoder.h": "59c9b82dcda43d3fdb203c91629b1a8b5bcca3f10dab0422803329515bb278de",
    "overlay/mlx/backend/omarchy/dep_tracker.h": "a74d735e1125c836652ce92d36357e4463c32ed81f82a1a17e0264e428ec353d",
    "overlay/mlx/backend/omarchy/fused_chain.cpp": "86e0cfb89e00b4deba6c9de6d312eefd63d055b104607a2a4e2872f50236e9b3",
    "overlay/mlx/backend/omarchy/fused_chain.h": "c1bd2ddaad44b86c4f6defae62fe078f0b37424a84275cb681cc43d59f9e5713",
    "overlay/mlx/backend/omarchy/allocator.cpp": "4f85c92a2b1f03ad617f15732a45eee95eb4271eac4cde69af41fadf024345dc",
    "overlay/mlx/backend/omarchy/primitives.cpp": "ee399967e051cdf52b4b5f788845cb7bb91207c8e427769c27f8a0f758764748",
    "overlay/mlx/backend/omarchy/device.h": "01df70676b6eb7e2cbdab5ba8277885fa968e6843ab45b707d483672efc75c0d",
    "overlay/mlx/backend/omarchy/qmm_prefill_select.h": "12a4081a5a1894250ddad335b15a67a388627b7faecaa60bb1bae4c1194d33df",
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
