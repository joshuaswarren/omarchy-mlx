# Receipt: G16S Wave-2 transfer audit — G16C MoE budgets and G16G recur32 mode-1 do not transfer to M4 Pro

Date: 2026-12-11. Hardware: Apple M4 Pro (`Apple M4 Pro (G16S B1)`,
20 GPU cores, 46 GB unified), Linux `7.3.0-11-1-ARCH`, Borealis driver
`mesa 26.3.0-devel (git-78d870ebcc)`. Host is a lab placeholder
(MacLab V2 `m4pro`); all bench legs ran one-at-a-time.

## Claim

No `kBatchWorkCalibration` or `gdn_recur32_default_mode` change for
G16S. All three transfer candidates from the Wave-2 ticket were
measured and rejected:

- **G16C `moe_decode_budget` 80000 → G16S**: Inkling-2-Mini-4bit
  (nvfp4 gather-MoE) env-proxy dose is a flat plateau at
  60000–80000 (54.38 vs 54.44 tok/s median, <0.2%); G16C's +30%
  knee at 80000 does not exist on this board. The existing
  G16S `moe_decode=60000` is re-confirmed optimal: +5–7% over the
  15000 budget fallback (51.4/50.4/52.9 at 15000/15000/25000), equal
  to 80000, and 120000 falls back to 53.63.
- **G16C `moe_q4_decode_budget` 40000 → G16S**: matched-wheel
  interleaved ABBA on Qwen1.5-MoE-A2.7B-Chat-4bit (affine-Q4
  `GatherQmmQ4*`), candidate row `{15000, 0, 60000, 30000}` vs the
  merged row's 60000 fallback: A median 119.53 tok/s, B median
  119.22 tok/s — **+0.26%, under the +3% bar**. The env-proxy dose
  that suggested ~+2% (30000→119.66, 40000→119.29 vs 60000→117.0)
  was confounded: `MLX_OMARCHY_BATCH_WORK` flattens *all* budget
  fields, so the 60000 legs also raised the dense budget 15000→60000;
  the matched-wheel A/B isolating the q4 field shows zero delta.
- **G16G `gdn_recur32` mode-1 → G16S**: mode 1 **diverges greedy
  `ids_sha256_16` from the mode-0 chunked path at both prompt
  lengths** on Qwen3.8-2B-mlx-4Bit — pf512 `e0585271` vs `89f8093b`,
  pf2048 `a8b4c626` vs `b7c90071` — and gives no speedup (pf512
  ~1188 vs ~1195 tok/s, −0.6%; pf2048 ~1191 vs ~1190, wash).
  Same reject outcome as the G15-family audits; #2177's mode-1
  transfer does not apply.

Greedy `ids_sha256_16` matched on every leg of every dose cell and
every matched-wheel leg (11/11 Inkling, 16/16 Qwen1.5-MoE).

## Parity caveat found (existing default, not this change)

On Qwen3.8-2B-mlx-4Bit at ptok≈2117, the current G16S default
**mode 2 diverges from mode 0** (`4c7e39bb` vs `b7c90071`) while
matching it at ptok≈537 (`89f8093b` both). The 2026-12-05 admission
receipt verified exact greedy16 SHAs on Qwen3.5-4B / Qwen3.6-35B at
T=4..4096, so mode-2 parity on G16S is prompt/model-dependent — same
shape as the documented H392 model-dependence caveat. Flagging for
Main, not treated as a Wave-2 regression: mode 2 remains +5.9% /
+4.7% prefill over mode 0 at 512/2048 and holds platform parity at
512 on this model.

## Recur32 numbers (Qwen3.8-2B-mlx-4Bit, ptok≈537 / ptok≈2117, greedy 32 tok)

| cell | arms | ids_sha256_16 | prefill tok/s med | decode tok/s med |
|------|------|---------------|-------------------|------------------|
| pf512 | mode2 ×8 (default) | `89f8093b4a6ac29c` | 1195.2 | 175.9 |
| pf512 | mode1 ×8 | `e05852713a590b6b` | 1187.7 | 174.9 |
| pf512 | mode0 ×3 | `89f8093b4a6ac29c` | 1126.8 | 174.9 |
| pf2048 | mode2 ×6 | `4c7e39bb7132b72f` | 1190.4 | 171.8 |
| pf2048 | mode1 ×6 | `a8b4c626f142dd9b` | 1191.3 | 172.1 |
| pf2048 | mode0 ×3 | `b7c90071bde77c6d` | 1136.7 | 172.6 |

## MoE dose tables (env-proxy `MLX_OMARCHY_BATCH_WORK`, A wheel)

### Inkling-2-Mini-4bit moe_decode dose (~54 t/s decode plateau)

| budget | decode tok/s (legs) | ids_sha256_16 |
|--------|---------------------|---------------|
| 15000  | 51.36, 50.35        | `89beb5d782a885ef` |
| 25000  | 52.90               | `89beb5d782a885ef` |
| 40000  | 53.56, 53.58        | `89beb5d782a885ef` |
| 60000  | 54.42, 54.34        | `89beb5d782a885ef` |
| 80000  | 54.45, 54.29, 54.44 | `89beb5d782a885ef` |
| 120000 | 53.63               | `89beb5d782a885ef` |

### Qwen1.5-MoE-A2.7B-Chat-4bit moe_q4 matched-wheel ABBA

A = wheel from unmodified `f7c556d` (q4 budget falls back to
moe_decode 60000); B = same tree + `{"G16S",15000,0,60000,30000}`.
4 ABBA pairs, fresh process per leg, 64 generated tokens:

- A decode: 119.81, 119.48, 119.04, 119.54, 119.64, 119.12,
  119.52, 119.60 → med 119.53
- B decode: 119.38, 119.23, 119.08, 119.52, 119.21, 119.01,
  119.19, 119.36 → med 119.22
- ids `deb79feff4d9d397` on all 16 legs. Δ +0.26% → rejected.

## H16 ANE probe (m4pro, `/dev/accel/accel0`)

- Node present, driver `ane_t6021` bound, OF compatible
  `apple,t6041-ane` (H16). Firmware boot log: `H16 26.6.2 (25G83)`,
  ABI 3, program window staged, idle-parked. `mlx-omarchy-info`
  reports `ane fdt node: yes`, `ane accel0: yes`,
  `ane available: yes`.
- Kernel uapi `ane_accel.h`: H16 (T6041) implements **ABI v3**
  (`GET_CAPS`, `H16_LOAD`, `H16_EXEC`), a different ioctl set than
  H14's ABI v2 (`PROG_LOAD`/`PROC_CREATE`/`EXEC`).
- Execution probe: every shipped `libane-strict.so` is ABI-2-only
  (no `H16_LOAD`/`H16_EXEC` strings, header has no H16 entries);
  `ane_init` fails with `failed to find device with dev_id 0`.
  All shipped `.anec` bundles are also `compiler.target: h13`.
- **Conclusion**: H16 ANE on G16S is live and bound, but execution
  is blocked in userspace — needs an ABI-v3 libane plus
  H16-targeted bundle compilation. Not a driver gap.

## Provenance

- A wheel: `mlx_omarchy-0.32.4.dev202612120110+f7c556d`, built on
  the box from unmodified `f7c556d`; repacked from site-packages
  for the provenance check after dist/ rotated.
- B wheel: `mlx_omarchy-0.32.4.dev202612120152+f7c556d`, same tree
  plus the `{"G16S",15000,0,60000,30000}` row candidate.
- Harness `scripts/bench_decode.py`, fresh process per leg,
  `installed_provenance(expect_wheel=...)` before any numbers;
  `mlx_lm 0.31.4.dev132+g94cdcae13` + `patches/mlx-lm-0.32/`.
- Models: `mlx-community/Inkling-2-Mini-4bit` (`9c0e2960…`),
  `mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` (`cf116003…`),
  `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (`0867d98b…`).
- Leg env: `MLX_DISABLE_COMPILE=1 HF_HUB_OFFLINE=1
  TRANSFORMERS_OFFLINE=1 MLX_OMARCHY_DEFER_TOKENS=0`; dose legs add
  `MLX_OMARCHY_BATCH_WORK=<groups>`; recur32 legs add
  `MLX_OMARCHY_GDN_RECUR32={0,1}` (default arm unset).

## Rejected levers summary

- `moe_decode 80000` (G16C value): plateau-equal to 60000 (<0.2%).
- `moe_q4_decode 30000` (and 40000 by proxy): +0.26% matched-wheel.
- `gdn_recur32` mode 1: greedy divergence at both lengths, −0.6%/wash.
