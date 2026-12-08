# B60 (BMG G21) defect: SdpaDecodeOnlineRopeSg32BF16Hd128 divergent logits — did not reproduce on +diag.06a23b8

2026-12-08. Lane w80. Status: **defect observed and isolated on
`+diag.9da1812`; NOT reproduced on `+diag.06a23b8` (merged main +
PR #1935 entry). Root cause unconfirmed.**

## Environment

- Lab box (name withheld); kernel `7.3.0-2-20261110.1-lab-ARCH`
- Intel Arc Pro B60 (BMG G21), PCI 0001:05:00.0, ANV Mesa `26.3.1-arch1.3`, deviceID `0xe211`
- Original observation: wheel `mlx-0.32.4.dev202612072250+diag.9da1812`
  (#1929 head, base `9787309bc`)
- Reproduction attempt: wheel `mlx-0.32.4.dev202612080200+diag.06a23b8`
  (#1935 head, base `55544889d`) — provenance below
- Isolation: `flock /tmp/b60-gpu.lock` + `VK_ICD_FILENAMES=intel_icd.json` (B60 only)
- Model: Qwen3-4B-4bit affine-g64, `model.safetensors` sha256 `e240c0bdc0ebb0681bf0da0f98d9719fd6ebe269a3633f81542c13e81345651d`
- Rope route forced: `MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS=100000`;
  legacy route: `MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS=0`; online: env unset
  (the PR's new default)

## Provenance (scripts/mlx_provenance.py, `~/.venvs/w80-b60`)

```json
{"dist": "mlx-omarchy", "verified": "match", "mismatch": null,
 "dist_version": "0.32.4.dev202612080200+diag.06a23b8",
 "mx_version": "0.32.4.dev202612080200+diag.06a23b8", "version_match": true,
 "files": [
  {"path": "mlx/core.cpython-314-aarch64-linux-gnu.so", "match": true,
   "sha256": "150fba977f3b3c13788127aa3a603dbbbd7d355299edb769c52bfb921300523d"},
  {"path": "mlx/lib/libmlx.so", "match": true,
   "sha256": "28806a1c6652956a7bc85a97bf0290780beee2a956c9f116b4e19e91993be400"}]}
```

## Original observation (+diag.9da1812)

5-prompt probe (ctx 322-502, 64 decode steps, fp32 logit dumps per step):

- `online` vs legacy route: max|dlogit| 1.41, mean KL 3.05e-4, 0/325
  argmax flips — plain online-softmax numerically sound
- `rope` vs `online`: prompt ctx502 diverged from decode step ~19
  (k_len ~522): max|dlogit| **49.30**, 45/64 token mismatches;
  prompt ctx487 single-step blip at k~546 (|d| 1.38); other prompts clean
- Deterministic: identical rope reruns bit-identical including the
  divergence
- `MLX_OMARCHY_SDPA_KV_COHERENT=1` did not heal it (rules out the
  omarchy-mlx#1365 writeonly-to-readonly mechanism)

## Isolation chain on +diag.9da1812

- Mid-run env flip (fused-rope for 25 steps, then plain online):
  post-flip logits stayed bit-identical to the all-rope run — first read
  as "stored KV differs", later shown to be downstream-token artifact
- KV dump diff (argmax-driven): K at positions >=521 diverged ~13%
  inflated norm, all 8 kv_heads — appeared to implicate the write payload
- **Teacher-forced probe** (dump_kv3.py, identical forced token 9707 at
  all 40 steps, same ctx502 prompt): stored K **bit-identical** across
  all 768 positions x 8 heads => the KV write path is CLEAN; the earlier
  divergent K was legitimately different sampled tokens after an argmax
  flip, not corruption
- Conclusion on that wheel: the fused kernel's READ/compute path produced
  a different attention output at one step (k_len ~522) with identical
  cache contents and inputs — sporadic/prompt-dependent, deterministic
  within a session

## Reproduction attempt on +diag.06a23b8 — CLEAN

6-prompt probe (ctx 242..502 incl. the original ctx502 prompt plus a
ctx500 truncation, 64 steps, fp32 logits, same harness):

- `rope` vs `online`: **max|dlogit| = 0.00 on all 6 prompts, 0 token
  mismatches** — bit-identical, including past k_len 522
- `online` vs legacy: max|dlogit| <= 1.41, 0/390 argmax flips, mean KL
  1.2e-4..6.6e-4

The defect did not reproduce. Two candidate explanations:

1. An intervening merge between `9787309bc` and `55544889d` healed it
   (the merged set touches Inkling MoE fused kernels and mlx-lm loaders,
   not the SDPA rope path — no obvious candidate)
2. The trigger is session/allocation-layout dependent: deterministic
   within a session on +diag.9da1812, absent in this session's memory
   layout on +diag.06a23b8 — i.e. a latent bug that is flaky at the
   coarse level

Treat the defect as OPEN until either a second clean-wheel sighting
confirms healing or a reoccurrence gives a live reproducer. If the fused
route is ever proposed as a BMG default, re-run this probe on the exact
candidate wheel first.

## Data on bench host

`~/scratch/w80-b60-runs/lg-{split,online,rope,ropecoh,rope2}/` (original),
`lg2-{off,online,rope}/` (+diag.06a23b8 re-run),
`kv{,f}-{rope,online}{,40}.npy`, `lg-midflip.npy`, prompts `logp-{0..4}.txt`,
`logp-1t.txt`, `dump_logits.py`, `dump_kv{,2,3}.py`, `midflip.py`.

## Performance context (why this matters)

The fused route measured -21% decode GPU busy vs split at ctx~1300
(1980.6 vs 2510.9 ms on +diag.9da1812). Plain online-softmax is
numerically clean and shipped in #1935 (cap 3071).
