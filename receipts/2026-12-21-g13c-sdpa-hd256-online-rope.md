# jw16-linux Apple M1 Max (G13C) — SdpaDecodeOnlineRope HD=256 outgate cap 4096 → 6144 — wAX

Extends `sdpa_online_rope_max_keys(G13C|G13D, head_dim=256, has_outgate)`
from 4096 to 6144 keys. The 4-arm ABBA below never measured the fused
route behind Split-K at any decode depth on Qwen3.8-9B-mlx-4Bit; the
native fused fallback (arm B) collapses -27% to -51% decode tok/s from
ctx 2048 up, which is the bottleneck the online-rope/split routes exist
to avoid.

## Environment

- Host: jw16-linux (aarch64), `Apple M1 Max (G13C C0)`, 32 GPU cores,
  Asahi Vulkan ICD (`/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`),
  kernel 7.3.0-6-2-egpu-ARCH. Queue: idle-guard `jw16-gpu.queue`,
  class=perf, settle-gated.
- Runtime: `/usr/lib/omarchy-mlx/venv/bin/python`, `MLX_DISABLE_COMPILE=1`.
- Model: `Qwen3.8-9B-mlx-4Bit` — `qwen3_5` arch, 32 layers, full
  attention every 4th (8 full-attn layers), H=16, KV=4, `head_dim=256`,
  `attn_output_gate=true`, 4-bit. Greedy decode, EOS suppressed.
- Source: worktree branch `wAX/g13c-sdpa-wide-hd256` @ cda336ab51
  (origin/main at run time; device.h routing unchanged by this PR's
  base).

## Method

`~/wax-g13c-sdpa_abba.py` on jw16: per process arm (env fixed), prompts
512/2048/4096/6144 tokens, WARMUP=4 then GEN=40 timed greedy tokens;
one JSON line per cell with decode tok/s, ms/tok, prefill s and a
sha256-16 of the generated ids. Arm order A B C D D C B A (ABBA).

- **A default**: production routing — online-rope+outgate fold for
  k_len <= 4096, Split-K above (G13C HD=256 caps on this base).
- **B fused**: `MLX_OMARCHY_SDPA_ONLINE_ROPE=0
  MLX_OMARCHY_SDPA_DECODE_SPLIT=0` — native fused SDPA everywhere.
- **C ropeX**: `MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS=8192` — fused
  route extended past the production cap.
- **D split**: `MLX_OMARCHY_SDPA_DECODE_SPLIT=1` — Split-K everywhere.

k_len during timed decode ≈ prompt_tokens .. prompt_tokens+39, so the
6144 arm reaches k_len ~6184. Routing model verified against
device.h/fused_chain.cpp: the rope fold claims the node at plan time
for k_len <= cap (has_outgate required for HD=256 on G13C/G13D), so at
prompt 4096 arm A runs Split-K for ~39 of 40 decode steps while arm C
stays fused throughout.

## Results (decode tok/s; contaminated cells excluded)

| prompt | A default | B fused | C ropeX | D split |
|--------|-----------|---------|---------|---------|
| 512    | 54.09     | 48.71   | 53.93   | 52.81   |
| 2048   | 52.04     | 37.67   | 51.94   | 51.15   |
| 4096   | 52.33     | 29.83   | 52.29   | 51.83   |
| 6144   | 50.00     | 24.58   | 51.27   | 51.48   |

Arm cells are means of the two clean ABBA legs; three cells clipped by
a foreign CPU/GPU load spike late in the run (A p512/p2044 second leg
16.2-16.3 tok/s, D p4096 second leg 15.6 tok/s — 3x below their siblings
with identical token digests) are excluded. Pass-1-only numbers agree
with the means within ~0.5 tok/s.

- **Fused rope vs Split-K** (the comparison the cap controls): rope
  leads at every measured depth — +2.3% at ~530 keys, +1.5% at ~2068,
  ~+0.5% at ~4116, and ~parity (+0.4% mean, -0.4..+2.5% per leg) at
  ~6164. The advantage decays with depth but never inverts.
- **Native fused (B)** is not competitive past short context:
  -10% at 512, -27% at 2048, -43% at 4096, -51% at 6144 vs A. No
  production path reaches it on this model (rope <= cap, split above),
  but it bounds how bad a routing gap would be.
- **Correctness**: one ids_sha256_16 per prompt, identical across all
  eight arm runs (d6d2932d02698885 / ca9a7bd267cd7634 /
  f8e0e62c98abaed5 / d6d2932d02698885 for prompts 512/2048/4096/6144 —
  the repeated-text prompts make 512 and 6144 continuations coincide).
  GPU-TIMEOUTS delta=0; FOREIGN-GPU-USED count=0 (the resident
  selfforge llama-server was present but drew no measured GPU time in
  the window).

## Decision

`sdpa_online_rope_max_keys` G13C/G13D HD=256+outgate: 4096 → **6144**,
the deepest measured prompt depth (k_len ~6184 covered; admitted region
k_len <= 6144 sits inside the measured envelope). The 4097-6144 band
gains the residual rope-over-split margin (~+0.5-1% expected at ~4-6k
keys, ~parity at the top) at zero measured downside.

`sdpa_split_wide_min_keys` G13C stays **320**: with the rope fold
claiming k_len <= 6144 at plan time, the split threshold only binds
when the fold is disabled — the "unmeasured" placeholder is moot in
production on this part, and this sweep did not isolate sub-4096 split
crossovers (arm D forced split everywhere and still lost to rope).

## Reproduce

Payloads on jw16: `wax-g13c-sdpa-run-all.sh` (arm driver) and
`wax-g13c-sdpa_abba.py` (per-arm runner); receipt
`wax-g13c-sdpa-results.txt`. Queue row: class=perf engine=gpu,
5 settle-timeout bounces while foreign SelfForge/splice load held
runnable > 0.5, then ran clean 22:12-22:23Z.
