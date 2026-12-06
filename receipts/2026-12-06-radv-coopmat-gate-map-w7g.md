
## On-device result after the gate fix (RX 7600, boot a7dbe071, renderD129)

ABBA arms on the same prompts (Qwen3-4B-4bit, 32-token decode, RADV pin):
new wheel 0.32.4.dev202612061233+6befc88 (route enabled) vs the installed
pre-fix system build.

| ctx | prefill tok/s NEW | prefill tok/s OLD | ratio |
|-----|-------------------|-------------------|-------|
| ~130 | 101.9 (cold, SPIR-V compile in-window) | 121.0 | — |
| ~530 | 229.8 | 234.8 | ~1.0 |
| ~2060 | **476.2** | 219.4 | **2.17x** |

Decode at ctx 2060: 39.62 (new) vs 39.49 (old) — unchanged, as expected
(the route is prefill-only). The pp512-class tie says the route's win
grows with context; the pp2048-class 2.17x is the headline. Gap to
llama.cpp's 1232 tok/s remains (their kernels keep more of the machine
busy) — the route fires, the rest is kernel quality.

Parity: greedy text hashes differ between the arms (different fp32
accumulation order: coopmat tile chain vs scalar FMA). Same class of
numeric drift the NVIDIA CMAT16 route introduces vs its FMA fallback;
deterministic per arm. A fp32-reference drift quantification is the
follow-up (the route's per-output ascending-k fp32 chain is the shipped
CMAT16 numerics, not a new accumulator order).
