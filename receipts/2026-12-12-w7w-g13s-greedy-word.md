# w7W: G13S (Apple M1 Pro) kernel-gate audit — greedy_word admission + moe_q4 dose

## Claim

G13S was absent from `greedy_word_over_staged_part`, so greedy decode
on the M1 Pro ran the 8-stage K=2048 `QmmVecGreedyBF16` path where
G14C, G13G, G13C/D, G16G, G16S, G17C and G18G all run the 3-dispatch
`QmmVecGreedyWordBF16` route. Measured on MacLab V2 `m1-pro`
("Apple M1 Pro (G13S)", asahi_icd, Borealis mesa-aurora): the word
route wins on this part too — same direction as every measured G13/G16
sibling.

## Numbers (SiddhJagani/Qwen3.8-2B-mlx-4Bit, hk = hv = 16, greedy)

Env-forced interleaved ABBA on one wheel
(`mlx_omarchy-0.32.4.dev202612120109+f7c556d`, arm off = defaults /
explicit `=0`, arm on = `MLX_OMARCHY_GREEDY_WORD=1`), via
`scripts/g17_gate_sweep.py` + `scripts/defer_commit_abba.py`,
`--tokens 64`, decode ctx ~512+64:

- Gate-sweep row (3 cycles): default 74.91 -> word 85.93 tok/s
  median = **+14.7% decode**, greedy ids identical.
- Dedicated verify (`--a 0 --b 1`, 4 cycles, 16 legs): A 75.12 ->
  B 86.32 tok/s median = **+14.9% decode**, per-leg rates A
  74.75-75.45 / B 86.12-86.57 (zero overlap), greedy ids
  `c5e14963e85862bd` identical on all 16 legs, provenance
  `verified=match`.

Parity: identical greedy `ids_sha256_16` on every leg — bit-exact
against the staged path, same as every prior admission.

Restore: `MLX_OMARCHY_GREEDY_WORD=0` brings back the staged path.

## Audit sweep (env-forced, 3-cycle ABBA each, same model/wheel)

| arm                     | decode x | ids    | verdict |
|-------------------------|----------|--------|---------|
| GREEDY_WORD=1           | +14.7%   | same   | admitted (above) |
| QMM_FAST_ONLY=1         | 1.00x    | same   | flat |
| Q4_UPFRONT=1            | 1.00x    | same   | flat |
| GREEDY_FUSE=1           | -1.3%    | same   | flat/regressive |
| GDN_G18G_FUSED=1        | +0.5%    | same   | below bar |
| GDN_SG32_FAST=1         | FAILED   | -      | arm OOMs: vkAllocateMemory 192MB with ~1GB active — the sg32 path over-allocates on 16 GB |
| GDN_CONV_DELTA=1        | +3.3%    | same   | inconclusive — arm-A baseline drifted 45.5 vs 54.2 tok/s between the two conv-delta rows, so the mode-1-vs-2 read is unverified; rerun needed before touching `gdn_conv_delta_resolved_mode` |
| GDN_CONV_DELTA=2        | -6.3%    | same   | same baseline drift — unverified |

## moe_q4_decode_budget

Unmeasurable on this board: the only `GatherQmmQ4*` model small enough
to consider, Qwen1.5-MoE-A2.7B-Chat-4bit (~8.5 GB of weights, no
smaller quant exists in mlx-community), exceeds the kernel's
per-client GPU-memory cap — `client_limit 8075018240` in
`/sys/class/drm/renderD128/device/gpu_memory` (the lab kernel's
client_mem_limit_pct, 50% of 15 GB RAM). Model load aborts with
`VK_ERROR_OUT_OF_DEVICE_MEMORY` at ~6.97 GB active even under
HK_SYSMEM=12884901888 (the env raises the driver's advertised heap but
cannot lift the kernel cap; G16G only escaped this because its kernel
reports client_limit 0). The field inherits the dense budget (10000).

## moe_decode_budget

Unmeasurable on this board: Inkling-2-Mini-4bit (~19 GB of nvfp4/affine
weights) exceeds the 16 GB unified memory — same outcome as G16G
(VK_ERROR_OUT_OF_DEVICE_MEMORY) and G15S. The field inherits the dense
budget (10000).

## Provenance

- Wheel: `mlx_omarchy-0.32.4.dev202612120109+f7c556d0e36fd5ab80515633997d1e6257d31e66`,
  built on-box from main `f7c556d`; gate-only admission, so env-forced
  arms on one wheel are the matched arms (precedent:
  receipts/2026-12-11-g16s-greedy-word.md).
- `mlx_lm` 0.31.3 venv at ~/g13s/venv on the box.
- Harness: `scripts/g17_gate_sweep.py` (per-knob interleaved ABBA with
  ids divergence checks) + `scripts/defer_commit_abba.py`,
  `MLX_DISABLE_COMPILE=1`, EOS suppressed.
- Models: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (snapshot
  `0867d98bfb174b042d88461c0e7c97b86b34b381`),
  `mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` (snapshot
  `cf116003d120c4216cf008eba169f98b95bdf3ee`).
