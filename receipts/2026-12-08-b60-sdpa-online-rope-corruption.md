# B60 (BMG G21) defect: SdpaDecodeOnlineRopeSg32BF16Hd128 stores divergent KV — deterministic corruption

2026-12-08. Lane w80. Status: **defect found + isolated to stored cache data; root cause open.**

## Environment

- Lab box (name withheld); kernel `7.3.0-2-20261110.1-lab-ARCH`
- Intel Arc Pro B60 (BMG G21), PCI 0001:05:00.0, ANV Mesa `26.3.1-arch1.3`, deviceID `0xe211`
- Wheel `mlx-0.32.4.dev202612072250+diag.9da1812` (PR #1929 head; BMG default QMM 2x8w2)
- Isolation: `flock /tmp/b60-gpu.lock` + `VK_ICD_FILENAMES=intel_icd.json` (B60 only)
- Model: Qwen3-4B-4bit affine-g64, `model.safetensors` sha256 `e240c0bdc0ebb0681bf0da0f98d9719fd6ebe269a3633f81542c13e81345651d`
- Route forced: `MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS=8448` (BMG has no default)

## Finding

The fused single-dispatch kernel (`SdpaDecodeOnlineRopeSg32BF16Hd128`,
shaders/sdpa_decode_online_rope.comp) produces **deterministically wrong
output** on BMG for some KV positions, versus the separate
`FastRopeNormAppleBF16W128` + `SdpaDecodeOnlineSg32BF16Hd128` pair:

- 5-prompt probe (ctx 322-502, 64 decode steps, fp32 logit dumps per step):
  - `online` vs split/native default: max|dlogit| 1.41, mean KL 3.05e-4,
    **0/325 argmax flips** — online-softmax itself is numerically sound
  - `rope` vs `online`: prompt ctx502 corrupts from decode step ~20
    (k_len ~522): max|dlogit| **49.30**, KL 3.4, 45/64 token mismatches;
    prompt ctx487 single-step blip at k~546 (|d| 1.38); other prompts clean
  - At ctx~2000 a full 128-token generation matched plain-online exactly —
    corruption is sporadic/position-dependent, not universal
- **Deterministic**: two identical rope runs are bit-identical including
  the corruption (not a race)
- **`MLX_OMARCHY_SDPA_KV_COHERENT=1` does not heal it** — the G13G
  writeonly-to-readonly `Coh` twin (omarchy-mlx#1365) produces identical
  corruption, so it is a different mechanism
- **Write-vs-read discriminator**: fused-rope for 25 decode steps then
  mid-process env flip to plain online — post-flip logits remain
  bit-identical to the all-rope run (vs-rope 0.000 at steps 26..64),
  while diverging from the all-online run by ~30. Reading the
  rope-written cache through the healthy online kernel reproduces the
  corruption exactly => **the fused kernel stores different KV cache data
  than the separate path**; the defect lives in the write payload
  (rotated K from `s_k_words` / leader-WG write at
  `head == kv_head * repeats`), not in same-dispatch read visibility
- Small diffs (<=0.25) appear from step ~15 — bf16 store rounding
  (`rope_round`) vs FastRopeNorm — then jump to defect scale at ~k=522

## Candidate root cause (unverified)

The leader-WG cache-write guard `head == kv_head * repeats` (subgroup 0
of one workgroup stores rotated K via uvec2) may select the wrong
writer or wrong head-offset under BMG's grid on some alignments, so a
given KV position receives wrong-head or wrongly-rotated K. Once
stored, every later step attends to it — matching the sustained
corruption and its sporadic visibility (a bad key only shows when
attended).

## Data on bench host

`~/scratch/w80-b60-runs/lg-{split,online,rope,ropecoh,rope2}/logp-*.logits.npy`,
`lg-midflip.npy`, prompts `logp-{0..4}.txt`, `dump_logits.py`, `midflip.py`.

## Performance context (why this matters)

If fixed, the fused route measured -21% decode GPU busy vs split at
ctx~2k (1980.6 vs 2510.9 ms, 19.65 vs 23.94 ms/tok). Plain
online-softmax (`SdpaDecodeOnlineSg32BF16Hd128`, no fused write) is
numerically clean and worth -10% (2261.6 ms, 21.91 ms/tok) pending the
bit-exactness policy call.

## Boundary data (added later same session)

- 40-step dump on the ctx502 prompt: EVERY position >=521 corrupt
  (max|dK| 17-178 per position, all 8 kv_heads); <=520 clean.
- 60-step dump on a ctx479 prompt (writes positions 479-538, crossing
  521 at step 42): ZERO corrupt positions -> the >=521 boundary is not
  universal; the defect is prompt/content-dependent, not positional.
- Corrupt-position K norms are NOT outliers vs neighbors (155-283 vs
  typical 94-283 range) - not a magnitude edge case.
- corrupt values: same sign/direction as correct K (cos ~0.996) but
  ~13% inflated norm + scattered per-dim errors - consistent with a
  slightly-wrong RMSNorm factor or rotation angle, stored persistently.

## CORRECTION — teacher-forced probe (replaces the write-payload hypothesis)

Re-ran both routes on the SAME ctx502 prompt with identical forced input
tokens (teacher forcing, 40 steps, token 9707 at every step) via
dump_kv3.py -> kvf-{rope,online}.npy: ZERO differing positions across
all 768 seq x 8 kv_heads. The stored-K "corruption" in the original
argmax-driven dumps was an artifact: the fused-rope leg's logits flipped
an argmax at decode step ~19 (k_len ~= 522), after which it stored
legitimately different tokens' K vectors (same semantic direction,
cos ~0.996 — near-tied continuations).

Also tested the same prompt truncated to ctx500, argmax-driven, 25
steps (writes positions 500-524, crossing k_len 522 at step 21): clean.
So the trigger is NOT absolute position, NOT decode-step ordinal, NOT
k_len alone — it is prompt/shape-dependent and first manifests as a
LOGIT divergence at a single step while cache contents are still
identical between routes.

Revised defect statement: the fused SdpaDecodeOnlineRopeSg32BF16Hd128
read/compute path diverges from SdpaDecodeOnlineSg32BF16Hd128 +
FastRopeNorm (max|dlogit| 49.3, deterministic, sporadic/prompt-
dependent, onset observed at k_len ~= 522 on one of five prompts).
The KV write payload is CLEAN. The attention-path read/compute is the
remaining suspect — candidates: just-written key tail handling, the
shared-memory last_key register copy, or a key-block tail-boundary
condition near the split threshold.
