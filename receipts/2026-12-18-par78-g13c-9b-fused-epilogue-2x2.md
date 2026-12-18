# PAR-78 / R7 — G13C 9B: PAR-49 winner (`FUSED_GEMV=0`) × epilogue-only (`QMM_EPILOGUE_GEMV`)

- **Lane:** `wAQ` (`Author-Model: cursor/composer-2.5-fast`)
- **Date:** 2026-12-18 (GPU `2026-12-18T18:38:34Z`, `flock /tmp/m1-gpu.lock`)
- **Host:** `jw16-linux` (`16m1mbp`, G13C, boot `99295d7e-7006-426f-a357-29c3fa2e08e6`)
- **Model:** `mlx-community/Qwen3.5-9B-4bit` @ `8b2b98c00a6b4d291155e4890773ca8f769aee53`
- **Wheel:** `mlx-omarchy` **0.32.4.dev202612052121+6d50a472c** (`/usr/lib/omarchy-mlx/venv`)
- **Protocol:** ctx512, greedy 64 tokens; profile dispatch counters in `~/scratch/wAQ-par78-r7/`
- **Cross:** 2×2 `FUSED_GEMV` {unset,0} × `QMM_EPILOGUE_GEMV` {0,1}; 5-pair ABBA FG=0 vs unset
- **Log:** `/tmp/wAQ-par78-rerun.log` on jw16 (`PAR78_R7_DONE`, no FOREIGN-GPU)

## Digests

All 14 cells: `fcd1899189b0c3056a90e5eeca5c6d184f089928283360e9aeb06c25406f6267`

## 2×2 tok/s

| FUSED_GEMV | EPI=0 | EPI=1 |
|---|---:|---:|
| 0 | 30.51 | 32.36 |
| unset | 37.67 | 37.59 |

## ABBA

5/5 pairs: unset beats FG=0 (~37.5 vs ~31.0 tok/s).

## Verdict

**No carryover** — do not ship PAR-49 `FUSED_GEMV=0` on G13C 9B; epilogue-only irrelevant at default. Receipt-only, no PR.
