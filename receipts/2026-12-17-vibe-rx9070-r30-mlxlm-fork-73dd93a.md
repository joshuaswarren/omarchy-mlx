# 2026-12-17 — vibe-rx9070-r30b-finish (Run #30): mlx-lm fork-with-patch-set vs upstream-with-patch-set on RADV GFX1201 — gate NOT met (no measurable decode difference: median +0.80%, mean -0.79%, one outlier baseline leg; prefill +10.63% with unattributed cause), token-identical 256 greedy x 13 legs, receipts-only

Run: vibe-rx9070-r30 (finished by vibe-rx9070-r30b-finish) on RX 9070 lab host,
AMD Radeon RX 9070 (RADV GFX1201) ONLY —
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json` +
`MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/radeon_icd.json` +
`MLX_OMARCHY_ALLOW_NON_APPLE=1` + `MESA_VK_DEVICE_SELECT=1002:7550`;
the asahi (M2 iGPU) ICD is never loaded. Every leg reports
`device = "AMD Radeon RX 9070 (RADV GFX1201)"`.
No wt-* worktrees created on RX 9070 lab host.

Model: nvythong/Qwen3.8-4B-Distill-mlx-4Bit
(snapshot d3ac95d42bdc150af78561857c7236b3d8520d14). The staged
35B (mlx-community/Qwen4-35B-A3B-oQ4e-mtp, /dev/shm/r30-hf) cannot load on
the 16 GB RX 9070 — weight load dies with `VK_ERROR_DEVICE_LOST`
(radv/amdgpu buffer alloc failure); the run fell back to the 4B distill
used by Runs #25-#29 on this host.
Prefill prompt: deterministic 16-distinct-sentences cycle trimmed to
exactly N=2048 tokens, prompt_ids_sha256_16 = ef8093ed4af50f4d on every leg
(prompt_tokens 2048 in every result line).
Decode: 256 greedy tokens per ABBA leg, EOS suppressed, seed 0.

## Candidate (never committed to main; stays default-OFF)

mlx-lm Python-only delta: joshuaswarren/mlx-lm fork commit
`73dd93aae840232e5eaafd9b2f54c6c26c2428e4` ("perf(qwen4_exp,generate):
fused GDN verify checkpoints + greedy/follower fast paths (#16)", lineage
bc83fb9 #15 + e8f1416 #14) vs upstream ml-explore/mlx-lm
`94cdcae13b266c337bcaca09b97b9c5a9c0e2cde`. Same omarchy patch series (scripts/apply-mlx-lm-patches.sh) applied
to both arms, but this is **not** a single-variable fork commit test:
per-arm skips are version-gated on **different mlx-lm versions** (base skips
mlx-lm-inkling2-loop on upstream 0.31.4.dev…; candidate skips
mlx-lm-gated-delta-fast-route on fork 0.32.1.dev…). The table compares
**fork-with-its-patch-set vs upstream-with-its-patch-set**. No C++/libmlx
change, so this PR is receipts-only.

## Venv fix (the stale-metadata blocker Run #30 hit)

The copied venv's `bin/pip` shebang still pointed at
`~/venvs/r28-base/bin/python3.14`, so `pip install` silently landed in
r28-base's site-packages instead of the copy — the "stale mlx_lm metadata".
Fixed by repairing the shebang and using `bin/python -m pip`; mlx-lm
uninstalled + reinstalled cleanly, `direct_url.json` verified, installed
tree diffed clean against `git archive 73dd93aae8` (only generated
`_version.py` differs). r28-base was restored to upstream
`94cdcae13` afterwards.

## Wheels / provenance

- base arm /tmp/r30/venv-base: mlx-lm 0.31.4.dev132+g94cdcae13 (upstream),
  libmlx.so md5 fe7e27b290a1a7fc4a1efc538428cd14
- cand arm /tmp/r30/venv-cand: mlx-lm 0.32.1.dev25+g73dd93aae (fork),
  libmlx.so md5 fe7e27b290a1a7fc4a1efc538428cd14 — identical to base by
  design (Python-only candidate; distinct from the C++-patched r29-cand
  libmlx 308e09d272d42ffb2a69622f39a35880)
- tiktoken 0.14.0 added to both arms only for the 35B probe; unused by the
  4B tokenizer path.

## Strict interleaved ABBA — 1 warmup + B A A B x3 (A = cand, B = base), N=2048, 256 decode tokens

Raw ndjson: receipts/2026-12-17-vibe-rx9070-r30-mlxlm-fork-73dd93a/abba-N2048.ndjson
(13 legs complete) + abba.log (runner output).

| leg | arm | prefill_tps | decode_tps | ids_sha256_16 |
|---|---|---|---|---|
| warmup | A | 3128.2206 | 94.2976 | ae4229720976724c |
| b1a | B | 2837.3069 | 88.8286 | ae4229720976724c |
| a1x | A | 3237.7858 | 88.9937 | ae4229720976724c |
| a1y | A | 3154.9520 | 89.7718 | ae4229720976724c |
| b1b | B | 2852.2689 | 88.3412 | ae4229720976724c |
| b2a | B | 2565.7448 | 88.8222 | ae4229720976724c |
| a2x | A | 3191.7823 | 89.7369 | ae4229720976724c |
| a2y | A | 3252.0361 | 90.6806 | ae4229720976724c |
| b2b | B | 2900.1453 | 87.5469 | ae4229720976724c |
| b3a | B | 2884.4377 | 89.6153 | ae4229720976724c |
| a3x | A | 3017.9013 | 89.3278 | ae4229720976724c |
| a3y | A | 3125.3756 | 88.4937 | ae4229720976724c |
| b3b | B | 2975.7214 | 98.1185 | ae4229720976724c |

Timed legs (12: 6 A + 6 B): decode median A=89.5324 vs B=88.8254 tok/s →
+0.80%; mean A=89.50 vs B=90.21 → -0.79% (baseline leg b3b 98.12 tok/s sits
~8 tok/s above the other five at 87.5–89.6) → **no measurable decode
difference** for the gate. Prefill median A=3173.37 vs B=2868.35 tok/s →
+10.63%; every candidate leg exceeds every baseline leg, but patch sets differ
and baseline spread is 14.3% vs candidate 7.4%, so the cause is
unattributed. Parity: **token-identical over 256 greedy tokens x 13 legs**
(single ids_sha256_16 ae4229720976724c; no logits or hidden-state digest).

## Gate decision

Default-ON requires >= +3.0% real decode speedup with 0-ULP parity and
zero prefill regression. Decode median +0.80% < +3.0% → **gate not met →
receipts-only PR; no code change lands on main** (the candidate lives only
in the mlx-lm fork and the r30 venv).

- `python3 scripts/ci/fused_parity_gate.py check` → exit 0 (51 gated kernels, 4 tolerances) on origin/main
- `python3 proofs/verify_pin.py` → 13 source pins match, exit 0 on origin/main
