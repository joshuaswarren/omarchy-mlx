# w99: G17S (Apple M5 Pro) -> greedy-word QMM route

## Claim

G17S falls through `greedy_word_over_staged_part` to the 8-stage
K=2048 `QmmVecGreedyBF16` path inside `GreedyQuantizedArgmax::eval_gpu`.
Measured on the real part, the 3-dispatch `QmmVecGreedyWordBF16` word
route is **+11.38% decode** on Qwen3.8-2B-4bit, 4-pair interleaved
ABBA with identical greedy ids on every leg.

Admission: `G17S -> greedy_word_over_staged_part`.
`MLX_OMARCHY_GREEDY_WORD` unchanged as the override.

## Environment

- Board: Apple M5 Pro (G17S B1), MacLab V2 m5pro14
  (`mx.device_info().device_name` = "Apple M5 Pro (G17S B1)",
  chip_compatible `apple,j714s apple,t6050`)
- Kernel: 7.3.0-17.v272-28-ARCH
- Mesa: Borealis 78d870ebcc (`Mesa 26.3.0-devel`, api 1.4.363)
- Wheel: `mlx_omarchy-0.32.4.dev202612112302+51ee0bd3c5`
- mlx-lm: vendored patched 0.31.3
- Model: SiddhJagani/Qwen3.8-2B-mlx-4Bit
- Harness: `/home/g17s/g17p-stage/audit/abba.py` (stream_generate,
  warm-up legs excluded, interleaved A-B-B-A ordering),
  `prompts.jsonl`, `HF_HUB_OFFLINE=1`, GPU serialized under
  `flock -x /tmp/m5pro14-gpu.lock` (exclusive — the screen below first
  ran contended against lane w7X's Round 5 ABBA; every verify leg ran
  uncontended after w7X released)

Exact arm command (B arm adds `MLX_OMARCHY_GREEDY_WORD=1`):

    python3 abba.py --model SiddhJagani/Qwen3.8-2B-mlx-4Bit \
      --prompts prompts.jsonl --outdir /home/g17s/verify/gw \
      --pairs 4 --arm "base:" --arm "gw:MLX_OMARCHY_GREEDY_WORD=1"

## Numbers (decode tok/s, 4-pair interleaved ABBA, warm legs)

`verify/gw/summary.json`, decode ctx ~512+64:

- A base: 171.976, 171.180, 172.151, 171.366 — median 171.671
- B gw:   191.171, 190.871, 191.239, 191.285 — median 191.205
- median 171.671 -> 191.205 tok/s = **+11.38%**, min-B (190.871) >
  max-A (172.151); decode sha
  `8134db97b141f1be5ddb5cdb4a72b01f71e885ba0882464bd6c0c4c5a6c8d39f`
  identical on all 8 legs.
- Prefill flat: 1536.6 -> 1540.8 tok/s (+0.27%).

Same-direction as G16S (+14.9%, receipts/2026-12-11-g16s-greedy-word.md)
and the opposite sign of the G17P (A18 Pro) regression — the word
route wins on the big dies.

## Contention note and falsified siblings

The 2-pair screen ran while w7X's Round 5 ABBA shared the GPU; the
interleaved design kept digests honest but inflated several decode
deltas. The uncontended 4-pair verify falsified every other screen
signal — **do not admit**:

| arm | env | screen dec | verify dec | verdict |
|---|---|---|---|---|
| gdn-recur32 | `MLX_OMARCHY_GDN_RECUR32=1` | +8.82% | -0.15% | artifact |
| lm-midsb | `MLX_OMARCHY_LM_R2S16_MIDSB=1` | +6.35% | +0.03% | artifact |
| mult32 | `MLX_OMARCHY_MULTI_R2S32=1` | +6.22% | -0.22% | artifact |
| mult3w | `MLX_OMARCHY_MULTI_3W_R2S19=1` | +5.03% | -0.21% | artifact |
| gdn-coal-dv | `COALESCED=1,DVSPLIT=1` | +3.30% | +0.15% | artifact |
| gdn-cd2 | `MLX_OMARCHY_GDN_CONV_DELTA=2` | +3.37% | -0.12% | artifact |
| sw-16 | `MLX_OMARCHY_SWIGLU_R2S16=1` | +3.03% | +0.11% | artifact |
| gw | `MLX_OMARCHY_GREEDY_WORD=1` | +18.37% | **+11.38%** | admitted |

All verify arms digest-identical to base. Prefill numbers in the
contended screen are unusable (+-22% leg spread); verify prefill for
every arm landed within +-2%.

## Test

`test_capability_simulation.cpp`: "G17S takes the greedy-word QMM
route" pins `greedy_word_over_staged_part` and
`greedy_word_preferred` true for `Apple M5 Pro (G17S B1)`.
