# RX 9070: `sdpa_g13c_fast_default_part(name, k_len)` scope evidence (w71 / w7Y)

Date: 2026-12-19. PR: `wg3/radv-gfx1201-coreglass-p0` (#2616).

## Policy

On `RADV GFX1201`, default G13C HD=128 family admission uses **`k_len >= 1024`**
(same breakpoint as `sdpa_g13c_default_blk` long-context split in `device.h`).
`MLX_OMARCHY_SDPA_G13C_FAST=0/1` still overrides on any `k_len`.

Checked-in regression: `test_vocab_tail.cpp` + `test_capability_simulation.cpp`
assert `CHECK_FALSE(1023)` and `CHECK(1024)` for GFX1201 (off-by-one guard).

## Prompt depth → typical decode `k_len` (HD=128 online-rope)

During `bench_decode.py --tokens 128`, SDPA sees `matrix_k` ≈ prompt_len +
generated index. Max `k_len` in a run is roughly **prompt_len + 127**.

| Prompt tokens | Approx max `k_len` | GFX1201 default G13C admission |
|---------------|-------------------|--------------------------------|
| ~128 (9B bench) | ~255 | **off** (< 1024) |
| 451 (4B P451) | ~578 | **off** (< 1024); opt-in via env |
| 1341 (4B P1341) | ~1468 | **on** (>= 1024) |

## RoPE-fixed FAST=0 vs FAST=1 (same wheel, SDPA only)

Harness (both arms identical except `MLX_OMARCHY_SDPA_G13C_FAST`):

```bash
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
MLX_OMARCHY_ALLOW_FOREIGN_ICD=1 MLX_DISABLE_COMPILE=1 MLX_OMARCHY_DEFER_TOKENS=0 \
MLX_OMARCHY_ROPE_NORM_SG128=1 MLX_OMARCHY_SDPA_G13C_BLK=2 \
MLX_OMARCHY_SDPA_G13C_FAST=<0|1> \
python scripts/bench_decode.py --model <model> --raw-prompt --tokens 128 --temp 0 ...
```

### Measured — ctx ~128, Qwen3.8-9B-4bit (wg3, 2026-12-18)

RoPE Sg128 left at fleet default on **both** arms; only `SDPA_G13C_FAST` toggled.
Source: `receipts/2026-12-18-wg3-radv-gfx1201-coreglass-p0.md`, ids digest
`8ca0538fe0323f1b` identical all legs.

| Arm | Median tok/s |
|-----|-------------|
| `SDPA_G13C_FAST` off (default at k<1024) | 68.7713 |
| `SDPA_G13C_FAST=1` | 68.4618 |

**ratio 0.9955 (−0.45%)** — falsifies blanket default-on at short `k_len`.

### Depths 451 / 1341 (Qwen3-4B) — rdx9070 wheel caveat

`receipts/2026-12-19-rx9070-rdna4-sdpa-g13c-rope-sg128.md` compares **full**
candidate wheels (`+diag.b78ef82`: G13C BLK=2 + RoPE Sg128 + wiring) vs base
at P451/P1341. That is **not** an isolated FAST-only ABBA; it validates the
**combined** default-on stack at long ctx (bit-exact greedy digests + +prefill/+
decode). Scoped default maps **P1341** to `k_len>=1024` admission; **P451**
stays default-off unless env forces FAST=1 (isolated FAST@451 not re-run on
jw14m2 in this change — queue when `/tmp/m2-gpu.lock` free).

## Conclusion

- **1023/1024** boundary is regression-tested in-tree.
- **1024** threshold ties to existing `sdpa_g13c_default_blk` split, with wg3
  short-ctx FAST falsification and rdx9070 long-ctx combined-wheel validation.
- Follow-up (optional): isolated FAST=0/1 @ P451 with RoPE fixed per harness
  above when GPU lock allows.
