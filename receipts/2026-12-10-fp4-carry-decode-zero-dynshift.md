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
| `GatherQmmNvfp4W2R4S8BF16` (`G17C` default L=1) | 405 | 325 | **-80 (-19.8%)** | `145 -> 126` (**-13.1%**) | `r40 -> r39` | `3 -> 0` |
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
| `nv_L1_gu_swiglu` | 102.8 | 102.0 | +0.8 | **1.008x** | +0.04 | 3/6 | `[110.64, 105.40, 100.79, 99.83, 101.18, 104.49]` / `[106.83, 102.11, 101.93, 100.65, 101.71, 103.61]` |
| `nv_L1_dn_plain` | 80.7 | 80.4 | +0.3 | **1.003x** | +0.01 | 3/6 | `[81.63, 91.07, 88.41, 72.30, 79.74, 76.91]` / `[80.11, 81.17, 79.67, 76.66, 80.71, 80.78]` |
| `mx_L1_gu_plain` | 99.8 | 98.8 | +1.0 | **1.010x** | +0.05 | 4/6 | `[100.24, 100.78, 115.52, 94.25, 99.27, 99.31]` / `[100.22, 96.35, 98.68, 98.21, 100.81, 98.90]` |
| `mx_L1_dn_plain` | 87.1 | 84.0 | +3.1 | **1.037x** | +0.15 | 5/6 | `[88.02, 85.68, 92.48, 90.21, 86.12, 85.48]` / `[82.91, 83.39, 88.55, 82.91, 86.46, 84.54]` |
| `nv_L4_gu_swiglu` | 171.8 | 166.3 | +5.5 | **1.033x** | +0.26 | 4/6 | `[172.41, 171.29, 187.46, 182.11, 164.79, 169.71]` / `[168.01, 164.65, 164.34, 164.05, 171.52, 170.88]` |
| `nv_L4_dn_plain` | 125.7 | 125.7 | +0.0 | **1.000x** | +0.00 | 4/6 | `[125.96, 124.19, 140.08, 126.95, 119.92, 125.51]` / `[124.64, 123.06, 128.72, 121.32, 132.34, 126.74]` |
| `nv_L6_gu_swiglu` | 204.2 | 202.4 | +1.8 | **1.009x** | +0.09 | 6/6 | `[204.04, 203.25, 219.83, 204.38, 212.73, 202.64]` / `[202.21, 199.40, 210.88, 198.43, 210.04, 202.61]` |
| `nv_L6_dn_plain` | 149.1 | 148.3 | +0.7 | **1.005x** | +0.04 | 2/6 | `[145.41, 147.35, 150.26, 151.03, 157.16, 147.89]` / `[146.91, 147.52, 149.44, 144.85, 167.73, 149.17]` |
| `nv_L8_gu_swiglu` | 237.8 | 234.1 | +3.7 | **1.016x** | +0.18 | 4/6 | `[242.38, 236.18, 234.69, 239.37, 244.18, 235.91]` / `[233.86, 234.24, 242.21, 230.97, 247.47, 228.22]` |
| `nv_L8_dn_plain` | 171.7 | 171.1 | +0.6 | **1.003x** | +0.03 | 3/6 | `[170.71, 172.22, 173.15, 171.19, 175.35, 170.65]` / `[167.10, 177.48, 175.20, 166.65, 185.30, 165.81]` |

- **10/10 faster-or-equal medians (`1.000x–1.037x`)**, zero regressions. `nv_L1` is DRAM-bandwidth-saturated on M1 Max (`~1.003x–1.008x`) while cutting `-16.8%` AGX instructions and eliminating all `3` dynamic `bfeil` shifts; `mx_L1_dn_plain` (`1.037x`, `5/6` pairs) and `nv_L4..L8_gu_swiglu` (`1.009x–1.033x`, `6/6` pairs at `L=6`) show direct ALU/instruction-issue gains.

### Mode `w2` (`gather_qmm_fp4_w2.comp`, **forced route on M1 Max via `MLX_OMARCHY_GATHER_*_LANES=32` — NOT an M5 Max measurement**; this kernel is the default L=1 NVFP4 kernel on Apple G17C / M5 Max)
4 digest keys per leg (`w2_nv_L1_gu`, `w2_nv_L1_dn`, `w2_mx_L1_gu`, `neg_scale_256`), all compared every leg.
| Case | Base (us) | New (us) | Delta (us) | Speedup | 48x extrap (ms) | Paired wins | Raw base / new legs (us) |
|---|---:|---:|---:|---:|---:|---:|---|
| `w2_nv_L1_gu` | 101.1 | 97.6 | +3.6 | **1.036x** | +0.17 | 5/6 | `[100.76, 106.11, 100.48, 101.48, 103.07, 100.11]` / `[101.17, 97.50, 97.29, 97.64, 97.14, 98.91]` |
| `w2_nv_L1_dn` | 88.0 | 84.8 | +3.2 | **1.038x** | +0.15 | 4/6 | `[90.65, 88.85, 84.88, 84.80, 90.32, 87.15]` / `[84.78, 88.34, 87.70, 84.82, 84.30, 84.69]` |
| `w2_mx_L1_gu` | 105.3 | 105.1 | +0.2 | **1.002x** | +0.01 | 3/6 | `[107.89, 105.43, 104.67, 104.87, 110.26, 105.14]` / `[117.28, 106.66, 104.15, 103.68, 104.15, 106.10]` |

- **3/3 faster medians (`1.002x–1.038x`)** with `-19.8%` AGX machine instructions (`405 -> 325`) and `3 -> 0` dynamic `bfeil` shifts.

## Counter-Finding Tested & Dropped Before PR
- **`gather_qmm_fp4_w2_group4.comp` (`ROWS_PER_SG=4, CNT=4`)**: while `w2_nv_L6_gu_sw` measured `+1.019x` (`230.3 -> 226.1 us`, `5/6` pairs), `L=8` measured a consistent regression (`w2_nv_L8_gu_sw` `273.5 -> 277.8 us`, `0.985x`, `1/6` pairs; `w2_nv_L8_dn` `216.1 -> 219.9 us`, `0.982x`, `0/6` pairs) due to higher live register pressure in the 4-row x 4-token loop. Reverted `gather_qmm_fp4_w2_group4.comp` cleanly to `origin/main` so zero kernel regresses.
