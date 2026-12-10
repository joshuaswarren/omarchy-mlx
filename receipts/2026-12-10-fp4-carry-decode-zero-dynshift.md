# 8-Bit Carry FP4/FP8 Decode + Zero-Dynamic-Shift `uint16_t` Scale Loads

## Summary
First-principles audit and optimization of the hot Apple Silicon Vulkan NVFP4/MXFP4 gathered matvec shaders (`gather_qmm_nvfp4_lanes.comp`, `gather_qmm_nvfp4_group4_lanes.comp`, `gather_qmm_fp4_w2.comp`, and `gather_qmm_mxfp4_lanes.comp`):

1. **8-bit carry FP4 E2M1 -> FP16 unpack** (`-31.25%` FP4 unpack instructions, `16 -> 11` AGX instructions per 32-bit word, `9 -> 4` uniform mask constants, **0-bit identical** proven exhaustively over all `65,536` 16-bit halfword patterns):
   ```glsl
   uint _o = ((_w >> 3u) & 0x1E1E1E1Eu) + 0x70707070u;
   uint _e = ((_w & 0x0F0F0F0Fu) << 1u) + 0x70707070u;
   vec2 _p37 = unpackHalf2x16(_o & 0x8E008E00u);
   vec2 _p26 = unpackHalf2x16(_e & 0x8E008E00u);
   vec2 _p15 = unpackHalf2x16((_o << 8u) & 0x8E008E00u);
   vec2 _p04 = unpackHalf2x16((_e << 8u) & 0x8E008E00u);
   ```
2. **Carry FP8 E4M3 scale decode** (**0-bit identical** proven exhaustively over all `256` scale bytes including negative `>= 0x80` bytes):
   ```glsl
   float fp8_decode_scaled(uint bits) {
     return unpackHalf2x16((bits + (bits & 0x80u)) << 7u).x * 4194304.0;
   }
   ```
3. **Zero-dynamic-shift `uint16_t` scale loads**: Uses already-required `GL_EXT_shader_16bit_storage` (`uint16_t values[]` in binding 1) with a lane-invariant `bool s_hi_byte` predicate (`s_hi_byte ? (sw_u >> 8u) : (sw_u & 0xFFu)`), eliminating **all** per-lane dynamic `bfeil` shifts (`s_shift`) from the inner K-loop (`3 -> 0` dynamic shifts on Apple M1 Max). Zero new Vulkan extensions, zero new shader files, zero new enum IDs.

## Apple Silicon AGX Machine Instruction Audit (Apple M1 Max, Mesa Borealis)
Measured via `MESA_SHADER_CACHE_DISABLE=true AGX_MESA_DEBUG=shaders` on live Apple M1 Max (`G13C C0`, `Mesa 26.3.0-devel (git-a47a8a6766), Borealis, derived from Honeykrisp`):

| Kernel | Baseline AGX asm | New AGX asm | Delta | Loop IR lines | Peak reg | Dynamic `bfeil` shifts |
|---|---:|---:|---:|---:|---:|---:|
| `GatherQmmNvfp4L8S8R2BF16` (`G13C` default L=1) | 529 | 440 | **-89 (-16.8%)** | `153 -> 134` (**-12.4%**) | `r42 -> r40` | `3 -> 0` |
| `GatherQmmNvfp4W2R2S8BF16` (variant of `gather_qmm_fp4_w2.comp`; the NVFP4 LANES=32 W2 route dispatched at these shapes — the M5 Max `G17C` default L=1 W2 family) | 405 | 325 | **-80 (-19.8%)** | `145 -> 126` (**-13.1%**) | `r40 -> r39` | `3 -> 0` |
| `GatherQmmMxfp4L16S8BF16` (`G13C`/`G17C` L=1) | 351 | 341 | **-10 (-2.8%)** | — | — | `1 -> 0` |

## Hardware & Runtime Provenance
- **Platform**: `Linux 7.3.0-6-2-egpu-ARCH aarch64`
- **Active MLX GPU / Driver (`mx.device_info(mx.gpu)`)**: `Apple M1 Max (G13C C0)` | `Vulkan 1.4.363` | `Borealis` (`Mesa 26.3.0-devel (git-a47a8a6766), Borealis, derived from Honeykrisp`)
- **Baseline Wheel (`fc8690473`, byte-identical to `origin/main` `39216993f` on all 5 updated shaders)**:
  `provenance: mlx-omarchy 0.32.4.dev202612101334+fc8690473 mx=0.32.4.dev202612101334+fc8690473 verified=match harness=944d52d6b core.cpython-314-aarch64-linux-gnu.so=sha256:f5a270542b87d815 libmlx.so=sha256:d0ac0a62f3a4eba0`
- **New Wheel (`944d52d6b`, byte-identical to final PR head on all 5 retained shaders; final commit only reverted `gather_qmm_fp4_w2_group4.comp` and added this receipt)**:
  `provenance: mlx-omarchy 0.32.4.dev202612101420+944d52d6b mx=0.32.4.dev202612101420+944d52d6b verified=match harness=944d52d6b core.cpython-314-aarch64-linux-gnu.so=sha256:f5a270542b87d815 libmlx.so=sha256:9e45c07b2efaf9ed`

## 0-ULP Bit-Exact Parity & Post-Workload Reopen Verification
- `python3 tests/test_fp4_carry_decode.py --require-runtime --expected-rev <rev>`: PASS. Every `measure()` hashes **every output array** (not just the first); the harness compares the full digest set on **every one of the 12 ABBA legs** (not just the last leg of each arm).
- `python3 tests/test_gather_fp_group4_swiglu.py --require-runtime`: `PASS GatherQmmFpGroup4Swiglu runtime parity` (`9/9` routes).
- Fail-closed `--expected-rev badcafe`: `BADCAFE_FAIL_CLOSED_OK`.
- Provenance gate (harness + child, identical helper): each arm is pinned to its **own** installed wheel revision and must match in **both** the `provenance:` `dist_version` and the loaded `mx.__version__` — the `harness=` field is deliberately excluded from the wheel-identity check, the two arms must be distinct interpreters with distinct wheel revisions, and a unit test proves a wheel naming the desired rev only in `harness=` is rejected.
- Traced preflight per arm before any timed leg: verifies the intended device (`--expect-device`) and that the exact expected kernel ids dispatched (`GatherQmmNvfp4L8S8R2BF16` + `GatherQmmMxfp4L16S8BF16` for `mode=default`, `GatherQmmNvfp4W2R4S8BF16` + `GatherQmmMxfp4W2R4S8BF16` for `mode=w2`; ids accepted from either the base or the PR wheel's enum so additive enum shifts from merged PRs cannot mask a route).
- **Combine-fold route DEFERRED (wB4 option B)**: the `gather_qmm_nvfp4_combine_lanes.comp` change is reverted byte-identical to `origin/main` in this PR. The `GatherQmmNvfp4L8S8CmbBF16` fold is default-OFF (`MLX_OMARCHY_GATHER_FP_COMBINE=1`) and, on this wheel, the eager python path (`mx.fast.inkling_moe_combine`) never dispatched the Cmb kernel in any traced env combo (fold planner did not claim the pair), so no honest traced baseline comparison was possible. The shader's scale-read change will land in a follow-up with a real traced Cmb route (C++-level or post-fix wheel).
- 2-wheel live parity: `mode=default` = **11 digest keys x 12 legs** (22 output arrays/leg incl. exhaustive `neg_scale_256` over all 256 FP8 scale bytes), `mode=w2` = **4 digest keys x 12 legs** (`w2_nv_L1_gu`, `w2_nv_L1_dn`, `w2_mx_L1_gu`, `neg_scale_256` — the checked-in command reports exactly these four) — **every leg compared**, 0-ULP uint16 SHA-256 match.
- Post-workload Vulkan device reopen (fresh subsequent process after parity and all bench modes):
  `REOPEN_OK: {'device_name': 'Apple M1 Max (G13C C0)', 'driver_info': 'Mesa 26.3.0-devel (git-a47a8a6766), Borealis, derived from Honeykrisp', 'api_version': '1.4.363', 'sum': 32.0}`

## 2-Wheel Clock-Anchored Repeated-Routing ABBA (Apple M1 Max, G13C C0)
Checked-in harness command (12 interleaved `base,new,new,base,...` subprocess legs = 6 pairs, 4 distinct weight tables per projection, `2048x2048` bf16 matmul clock anchor):
```bash
python3 tests/test_fp4_carry_decode.py --bench --mode default \
  --base-python /path/to/base/python --new-python /path/to/new/python --expected-rev 944d52d6b
python3 tests/test_fp4_carry_decode.py --bench --mode w2 \
  --base-python /path/to/base/python --new-python /path/to/new/python --expected-rev 944d52d6b
```

### Mode `default` (G13C default lanes kernels: `nvfp4_lanes`, `nvfp4_group4_lanes`, `mxfp4_lanes`)
| Case | Base (us) | New (us) | Delta (us) | Speedup | 48x extrap (ms) | Paired wins | Raw base / new legs (us) |
|---|---:|---:|---:|---:|---:|---:|---|
| `nv_L1_gu_swiglu` | 106.3 | 105.7 | +0.6 | **1.005x** | +0.03 | 2/6 | `[106.15, 108.14, 106.39, 102.50, 106.76, 105.84]` / `[103.42, 109.96, 106.98, 103.40, 104.46, 110.11]` |
| `nv_L1_dn_plain` | 83.4 | 83.0 | +0.5 | **1.006x** | +0.02 | 5/6 | `[82.47, 86.81, 84.93, 81.79, 83.85, 83.00]` / `[82.15, 83.10, 82.82, 81.30, 83.52, 86.26]` |
| `mx_L1_gu_plain` | 104.4 | 102.8 | +1.5 | **1.015x** | +0.07 | 5/6 | `[103.09, 105.09, 105.31, 103.69, 104.46, 104.30]` / `[100.71, 101.14, 102.88, 104.78, 102.81, 104.03]` |
| `mx_L1_dn_plain` | 90.5 | 87.8 | +2.6 | **1.030x** | +0.13 | 4/6 | `[87.10, 90.77, 90.17, 87.90, 90.75, 91.14]` / `[87.46, 88.17, 87.24, 89.39, 87.30, 89.84]` |
| `nv_L4_gu_swiglu` | 176.1 | 172.3 | +3.8 | **1.022x** | +0.18 | 6/6 | `[176.08, 180.95, 173.29, 176.14, 177.10, 175.79]` / `[169.83, 173.00, 172.88, 171.81, 169.62, 175.28]` |
| `nv_L4_dn_plain` | 130.2 | 128.1 | +2.1 | **1.016x** | +0.10 | 4/6 | `[129.26, 132.88, 129.25, 132.42, 130.72, 129.72]` / `[134.42, 127.04, 128.29, 125.82, 127.93, 132.81]` |
| `nv_L6_gu_swiglu` | 208.1 | 203.6 | +4.5 | **1.022x** | +0.22 | 5/6 | `[207.97, 211.58, 206.06, 208.28, 209.64, 206.34]` / `[205.50, 204.01, 201.04, 203.26, 202.48, 209.04]` |
| `nv_L6_dn_plain` | 153.4 | 150.1 | +3.3 | **1.022x** | +0.16 | 4/6 | `[152.87, 155.82, 151.64, 152.73, 155.66, 154.02]` / `[154.60, 150.61, 149.68, 149.59, 147.79, 155.08]` |
| `nv_L8_gu_swiglu` | 241.5 | 236.2 | +5.4 | **1.023x** | +0.26 | 5/6 | `[241.44, 246.35, 239.49, 241.65, 244.86, 239.11]` / `[236.59, 237.01, 233.02, 235.51, 235.74, 240.00]` |
| `nv_L8_dn_plain` | 175.6 | 172.8 | +2.8 | **1.016x** | +0.13 | 5/6 | `[175.55, 178.11, 173.78, 175.48, 177.94, 175.70]` / `[173.16, 171.93, 172.50, 174.48, 172.35, 177.08]` |

- **10/10 faster medians (`1.005x–1.030x`)**, zero regressions (strict provenance + traced-preflight run vs `origin/main` `93c3b25ad`, base wheel `93c3b25ad`, new wheel `236793e30`). `nv_L1` is DRAM-bandwidth-saturated on M1 Max (`~1.005x–1.006x`) while cutting `-16.8%` AGX instructions and eliminating all `3` dynamic `bfeil` shifts; `mx_L1_dn_plain` (`1.030x`), `nv_L4_gu_swiglu` (`1.022x`, `6/6` pairs) and `nv_L6/L8_gu_swiglu` (`1.022x–1.023x`) show direct ALU/instruction-issue gains.

### Mode `w2` (`gather_qmm_fp4_w2.comp`, **forced route on M1 Max via `MLX_OMARCHY_GATHER_*_LANES=32` — NOT an M5 Max measurement**; the M5 Max `G17C` default L=1 W2 route runs this same shader family)
4 digest keys per leg (`w2_nv_L1_gu`, `w2_nv_L1_dn`, `w2_mx_L1_gu`, `neg_scale_256`), all compared every leg. Preflight traced the actual dispatch: nvfp4 = `GatherQmmNvfp4W2R2S8BF16` (edited shader), mxfp4 = `GatherQmmFp4WordBF16` (NOT edited — its `w2_mx_L1_gu` row is therefore an unedited-kernel control arm, not an optimization claim).
| Case | Base (us) | New (us) | Delta (us) | Speedup | 48x extrap (ms) | Paired wins | Raw base / new legs (us) |
|---|---:|---:|---:|---:|---:|---:|---|
| `w2_nv_L1_gu` | 106.2 | 104.2 | +2.0 | **1.019x** | +0.10 | 5/6 | `[107.09, 105.28, 107.84, 104.72, 113.89, 104.58]` / `[101.27, 100.46, 105.62, 103.97, 104.40, 106.26]` |
| `w2_nv_L1_dn` | 91.8 | 90.3 | +1.4 | **1.016x** | +0.07 | 5/6 | `[90.08, 89.13, 93.25, 92.17, 93.87, 91.33]` / `[88.70, 86.75, 89.06, 91.58, 91.86, 98.92]` |
| `w2_mx_L1_gu` (control: unedited `GatherQmmFp4WordBF16` route) | 108.2 | 108.9 | -0.6 | 0.994x | -0.03 | 3/6 | `[108.45, 107.41, 112.90, 107.84, 111.85, 108.04]` / `[108.47, 106.78, 107.52, 114.63, 109.85, 109.25]` |

- **2/3 faster medians** — the two edited-shader cases (`w2_nv_L1_gu` `1.019x` `5/6` pairs, `w2_nv_L1_dn` `1.016x` `5/6` pairs) win with `-19.8%` AGX machine instructions (`405 -> 325`) and `3 -> 0` dynamic `bfeil` shifts; `w2_mx_L1_gu` dispatches the **unedited** `GatherQmmFp4WordBF16` route (preflight-traced) and is flat `0.994x` — a control arm, not a claim.

## Counter-Finding Tested & Dropped Before PR
- **`gather_qmm_fp4_w2_group4.comp` (`ROWS_PER_SG=4, CNT=4`)**: while `w2_nv_L6_gu_sw` measured `+1.019x` (`230.3 -> 226.1 us`, `5/6` pairs), `L=8` measured a consistent regression (`w2_nv_L8_gu_sw` `273.5 -> 277.8 us`, `0.985x`, `1/6` pairs; `w2_nv_L8_dn` `216.1 -> 219.9 us`, `0.982x`, `0/6` pairs) due to higher live register pressure in the 4-row x 4-token loop. Reverted `gather_qmm_fp4_w2_group4.comp` cleanly to `origin/main` so zero kernel regresses.
