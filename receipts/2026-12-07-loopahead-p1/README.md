# LoopAhead v1 gate: Inkling-2-Mini-4bit, 64 greedy tokens, three prompts

`loopahead_generate_step` emits the same 64 tokens as `generate_step` on all three
prompts, on the real model.

- Hardware: 16-inch M1 Max MacBook Pro (Apple M1 Max, G13C), 64 GB.
- Kernel 7.3.0-2-20261110.1-lab-ARCH. Driver: Borealis, mesa-aurora / vulkan-aurora
  1:26.3.0_devel.20261201.234660.a47a8a6766b-1, system ICD
  (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`).
- Wheel: mlx-omarchy `0.32.4.dev202612072043+0eb8e3ca4ab`, provenance printed by
  the gate before any result:

      provenance: mlx-omarchy 0.32.4.dev202612072043+0eb8e3ca4ab mx=0.32.4.dev202612072043+0eb8e3ca4ab verified=match harness=7e24bfa5 core.cpython-314-aarch64-linux-gnu.so=sha256:8f82f3d3900a206a libmlx.so=sha256:7f3575a81d7b3a62

- Model: `mlx-community/Inkling-2-Mini-4bit` @ `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`.
- Command, from a checkout of this branch at `7e24bfa5`, GPU lock held, another
  lane's model server paused for the run:

      HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json \
        PYTHONPATH=<patched mlx_lm tree> flock /tmp/m1-gpu.lock \
        python -u receipts/2026-12-07-loopahead-p1/loopahead_gate.py

## The mlx_lm tree

The pip mlx-lm 0.32.0 tree with this series cannot load this checkpoint: the
vendored inkling2 has no `global_scale` for the NVFP4 experts, and `load` stops with
`ValueError: Received 40 parameters not in model: model.language_model.layers.0.mlp.experts.down_proj.global_scale, ...`.
The gate therefore ran on a copy of a newer mlx-lm fork tree
(`0.1.dev986+gb568d00c1`) that carries the inkling2 series and loads the
checkpoint. This patch applied to it at fuzz 0. That tree has no omarchy serve
helpers (`_greedy_head`, `_omarchy_prefill_*`), so its `generate_step` is
upstream's (argmax over the logits, prefill step 2048) and the engine follows it.
The engine that ran (`loopahead.py` sha256 `1edc1bc52550026d`) differs from this
branch's only in how it imports those helpers; this branch's version selects the
same code path when they are absent. Other files: `model.py` `2dffcfdfbaa86b23`,
`layers.py` `be6d993ec016c85f`.

## Result (2026-12-07T22:21:30Z to 22:21:59Z)

Prompts are in `loopahead_gate.py` (chat-templated, `add_generation_prompt=True`).
Drafts kept: tokens whose row was started from an early-exit draft that the full
model then confirmed. Rows rolled back: draft rows dropped when a deeper exit or the
full model disagreed. Times include prefill; v1 runs the rows of a step one by one,
so its time is not a speed result.

| Prompt | Prompt tokens | Identical (64 tokens) | Drafts kept | Rows rolled back | Steps | Early exits | generate_step s | LoopAhead s |
|---|---|---|---|---|---|---|---|---|
| chat | 52 | yes | 53 | 27 | 93 | 135 | 2.56 | 3.89 |
| code | 199 | yes | 58 | 15 | 81 | 132 | 3.09 | 4.80 |
| eng | 55 | yes | 46 | 44 | 108 | 136 | 2.17 | 3.94 |

Token id hashes (`ids_sha256_16`): chat `020187255bdac75e`, code `2c3efdb159679cb2`,
eng `bdaaaa8c483610c6`. The gate printed `GATE PASS`.

- Thermal: hwmon maximum 73.6 C before and 82.6 C after.
- Device reopen in a fresh process afterwards:
  `REOPEN_OK mx=0.32.4.dev202612072043+0eb8e3ca4ab val=64.0`.
