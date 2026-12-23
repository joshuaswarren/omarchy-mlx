# G14C (Apple M2 Max, Borealis): causal-flash tail twins up to k_len 2048

2026-12-13, lane w7W (H14), host the 14-inch M2 Max lab machine (kernel 7.3.0-6-1-egpu-ARCH). Device: Apple M2 Max (G14C B1),
driver "Borealis" Mesa 26.3.0-devel, sole MLX GPU. RX 9070 untouched.

## Finding

ctx2048 causal prefill on G14C ran the composed f32 route
(MatmulF32CoopmatQkBF16 + SoftmaxF32 + MatmulF32CoopmatPvBF16, 70
dispatches across 2 chunk-masks, 512 MiB f32 score buffer per layer)
because mlx-lm prefills prompt[:-1] -> k_len = 2047 is ragged
(k_len % 8 != 0) and `sdpa_causal_flash_tail_default` admitted the
ragged-tail twins on G14C only for k_len <= 1024. The bound came from
the BEY-06 ABBA measured under Honeykrisp (-2.8% at ctx 2048).

## Re-measurement under Borealis (interleaved ABBA, warm)

Qwen3-4B-4bit, prompt-tokens 2048, 32 generated tokens, arms toggled by
MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL unset (A = composed) vs =1 (B = tail
twins). Same process, same box, same hour:

| arm | run 1 | run 2 | median |
|-----|-------|-------|--------|
| A composed | 7.03 | 6.93 | 6.98 |
| B tail twins | 8.66 | 8.21 | 8.44 |

+21% whole-run tok/s. Greedy toksha identical in every arm:
1ba8bbe3811ae143. Decode ms_tok_med flat (~24 ms) as expected - the
route only touches prefill.

Profiler cross-check (MLX_OMARCHY_GPU_PROFILE): with the env forced,
prettier dispatch is `SdpaCausalFlashCoopmatBF16Qchunk8Tail` x70 - the
fused flash twin covers the whole ragged prefill; zero composed
QK/Softmax/PV dispatches.

## Change

`sdpa_causal_flash_tail_default`: G14C admitted up to
k_len <= 4096 (the verified range). G13D keeps
the <=1024 bound pending its own re-measurement.
supersession note in test comment, matching the G13C precedent.

## ctx4096 follow-up (interleaved A/B, warm, 14-inch M2 Max Borealis)

Same harness, prompt-tokens 4096, 32 generated tokens, TAIL=0 (A =
composed) vs TAIL=1 (B = tail twins), legs interleaved in order
A,B,A,B,A/B (2/3 adjacent pairs positive):

| arm | runs (whole-run tok/s) | median |
|-----|----------------------|--------|
| A composed | 2.40, 3.33, 2.50 | 2.50 |
| B tail twins | 2.66, 3.18, 3.69 | 3.18 |

+27% median composite tok/s. Greedy toksha f6cde5bace9b8f87 identical
on all 6 arms - token-exact greedy IDs at ragged k_len 4095. The bound
moves to k_len <= 4096 (the verified range).

Legs ran in order A,B,A,B,A,B:
2.40, 2.66, 3.33, 3.18, 2.50, 3.69 tok/s (2/3 adjacent pairs positive).

## Exact-head env-unset verification (wheel +diag.b4b1aaf29)

Built wheel from this head, installed on the 14-inch M2 Max, ran
prompt-tokens 4096 / tokens 32 with no SDPA env set:

- Dispatch: SdpaCausalFlashCoopmatBF16Qchunk8Tail x70 +
  SdpaCausalFlashCoopmatBF16Qchunk8 x70 (per-layer chunked flash pair);
  zero composed MatmulF32CoopmatQk / Softmax / Pv dispatches.
- Greedy toksha f6cde5bace9b8f87 - identical to all 6 ABBA arms
  (token-exact greedy IDs).
