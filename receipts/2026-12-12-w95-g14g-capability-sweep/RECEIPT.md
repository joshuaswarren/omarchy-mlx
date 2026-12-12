# G14G (Apple M2) capability + hill-climbing sweep

- Host: Omarchy Mac Lab `m2air15` (MacBook Air 13-inch, M2), lab-owned, exclusive lease during measurement
- Chip: `Apple M2 (G14G B0)`, deviceID `0x8112` (`apple,agx-t8112` / `apple,agx-g14g`), 8 GPU cores, 8 GB unified
- Driver: Borealis `Mesa 26.3.0-devel (git-a47a8a6766)`, api 1.4.363, subgroupSize 32, maxComputeWorkGroupInvocations 1024, `VK_KHR_cooperative_matrix` rev 2 (compute stage)
- Kernel: 7.3.0-11-1-ARCH
- Wheel: `mlx_omarchy-0.32.4.dev202612112136+5caa93e7ca` (Dec-11 build, cp314), venv sha of wheel `b95f8858745b…`
- mlx-lm 0.31.3 with the omarchy patch set (gdn, gdn-raw, gdn-raw-repeat, qwen35-gdn-conv-delta, qwen35-gdn-conv, qwen3next-qgate-split, qwen3-eager-swiglu, qwen3-rope-norm, adapter-switch; convring skipped — it reorders `conv_state` after the conv-delta insertion and breaks the module; kv-maskless/kv-host-offset do not apply to 0.31.3)
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit`, snapshot `0867d98b`, weights 1,059,404,429 B, tokenizer.json 19,989,343 B
- Harness: fresh process per leg, 4-pair warm interleaved ABBA (A,B,B,A x4 after 2 cold-JIT warmups), prompt `hist`, greedy (`MLX_OMARCHY_DEFER_TOKENS=0`), digest = sha256[:16] of generated token ids
- Env: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MLX_OMARCHY_DEFER_TOKENS=0 MLX_OMARCHY_NO_MLXLM_WARNING=1`

## Result: two admissions

### 1. `gdn_recur32_default_mode` → mode 1 (maskless)

| prompt | A (mode 0) pp_tps | B (mode 1) pp_tps | delta | digest |
|---|---|---|---|---|
| pf512 | 601.8 (med) | 627.4 (med) | **+4.3%** | `b529cd7195979009` both arms |
| pf2048 | 577.4 (med) | 612.5 (med) | **+6.0%** | `f93cd323486bf108` both arms |

All 8 B legs > all 8 A legs at both prompt lengths; decode tps unchanged. Bit-exact at >512 tokens — the admission criterion the Dec-11 wheel requires.

### 2. batch_work row `{"G14G", 8000, 30000}` — prefill_budget=30000

Dose ladder via `MLX_OMARCHY_BATCH_WORK` (uniform env proxy, Qwen3.8-2B-4bit pf512):

| dose | pp_tps med | delta vs row-8000 |
|---|---|---|
| 15000 | 617 | +2.8% |
| 30000 | 625 | **+4.1%** |
| 60000 | 621 | +3.4% |
| 120000 | 604 | +0.6% |
| 200000 | 575 | −4.3% |

pf2048 at 30000: 601.5 vs 577.4 = **+4.2%**, digest `f93cd323486bf108` both arms. Knee at 30000.

Decode stays 8000: the existing row exists for the issue-19 stutter cap (10000 already pushed submission p99 to 48.3 ms on this board). The uniform env proxy also ran decode at 30000 and showed +1.6% (gen32) / +2.1% (gen128) — sub-gate and against the p99 bound, so the decode field keeps 8000.

Stacked (recur32 + prefill_budget=30000, pf2048): 635.7 vs 577.9 pp_tps = **+10.0%**, digest `f93cd323486bf108` both arms — no interaction.

## Measured and rejected (all bit-exact, all within ±0.5%)

GDN decode family: `GDN_COALESCED`, `GDN_SG32_FAST`, `GDN_DVSPLIT`, `GDN_DECODE_COALESCED`, `GDN_CONV_DELTA=1`, `GDN_CONV_DELTA=2` — all flat.

QMM/SDPA/resnorm/swiglu env levers (all absent for G14G): `QMM_FAST_ONLY`, `G14C_FAST_ONLY`, `WORD_R2S4`, `SWIGLU_R1`, `SWIGLU_R1S4`, `SWIGLU_R2S32`, `RESNORM_VEC`, `RESNORM_VEC4`, `RESNORM_R2S32`, `RESNORM_SPEC`, `MULTI_R2S16`, `SDPA_G13C_FAST`, `SDPA_HD256_FAST`, `QMM_MMA_ROWS`, `GATHER_QMM_ROWS=4` — all flat.

Prefill axis: `QMM_TWON`, `QMM_RASTER=swap`, `QMM_RASTER=8`, `QMM_PERSIST=256`, `QMM_CHUNK=1`, `QMM_LDSPAD=1` — all flat.

NAX coopmat family (extension present on this part): `QMM_NAX_BF16`, `MATMUL_NAX_F16`, `SDPA_FLASH_NAX_BF16`, `GDN_PREFILL_NAX_BF16` — all flat at pf512/gen8.

## Limits

- 8 GB unified memory: `Inkling-2-Mini-4bit` (~4.3 GB device need) is near the ceiling; not attempted after the G17P OOM data point. `moe_decode_budget` / `moe_q4_decode_budget` fields unmeasured (Qwen1.5-MoE not staged).
- HF Xet-stored files needed direct `resolve/` curl on this box (no `hf_xet` in the venv).
