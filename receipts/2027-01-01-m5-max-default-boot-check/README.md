# M5 Max cold-boot default-boot check (G04): peripherals and NAX pass under system ICD; clean-env ICD discovery and M5 ANE remain open

Date: 2027-01-01 (UTC).

First hardware run of `scripts/ci/m5_boot_check.py` (merged in #3176) on an
Apple M5 Max (`G17C B1`, 128 GB, 40-core GPU) following an external cold power
cycle (`2027-01-01T18:26:33Z`, after a clean power-off; kernel Thunderbolt
router firmware reported `lane init action 0 (a cold start)`).

- Source commit: `d809b99670e2e8259fe260ca02a6eb28b25e8665` (`origin/main`)
- Host: `m5_max` (placeholder; Apple M5 Max, `G17C B1`, 128 GB, 40-core GPU)
- Kernel: `Linux 7.3.0-k114c-ARCH-m5-3in1r2 #5 SMP PREEMPT_DYNAMIC aarch64 GNU/Linux`
- Mesa / Vulkan: `Mesa 27.0.0-devel (git-d3ab9bb2a0), Borealis` (`mesa-aurora` /
  `vulkan-aurora 1:27.0.0_devel.20261220.243657.d3ab9bb2a08-3`), Vulkan API
  `1.4.370`, vendor `0x10005`, device `0x6050`
- Installed MLX package: `omarchy-mlx 0.7.56-1`, Python 3.14 venv,
  `mlx-omarchy 0.32.4.dev202612031906+9a89fad90`
- Installed ANE package: `omarchy-ane 0.5.14-1`; in-tree kernel driver
  `ane_t6021` bound to `508000000.neural-processor` (`apple,t6050-ane`),
  node `/dev/accel/accel0`

Provenance line beside every number below:

```text
provenance: mlx-omarchy 0.32.4.dev202612031906+9a89fad90 mx=0.32.4.dev202612031906+9a89fad90 verified=match harness=d809b9967 core.cpython-314-aarch64-linux-gnu.so=sha256:394de24066e5d6d7 libmlx.so=sha256:8b9cf42841721799
```

## Summary

| Check | Status | Measured facts |
| --- | --- | --- |
| Cold boot | Observed (external) | `boot_hash=1a9b23756a0e0130`, `boot_time_utc=2027-01-01T18:26:33+00:00`, probed at `uptime_s=4054.4` (`method=external`, `commanded_by_ci=false`) |
| Wi-Fi | **PASS** | `phy_count=1`, `wlan0` (`driver=apple_centauri_t6050`, `up=true`, `operstate=up`, `carrier=1`) |
| Wired Ethernet | **PASS** | `enP1p7s0` (`driver=atlantic`, `10000 Mb/s`, `full` duplex, `operstate=up`, `carrier=1`); plus `thunderbolt0` (`driver=thunderbolt-net`, `40000 Mb/s`) |
| Studio Display 5K | **PASS** | `card2-DP-7` (`status=connected`, `enabled=enabled`, `preferred_mode=5120x2880`, EDID `APP`, model year `2022`); internal panel `card2-eDP-1` also active (`3024x1986`) |
| MLX/NAX (system aurora ICD in env, zero `*NAX*` flags) | **PASS** | `Apple M5 Max (G17C B1)`, `MatmulBF16Coopmat16Nax` x `1,048,576`, `nax_env_knobs={}`, numerical sum `-53337.5078125` (1024x1024 bf16, seed 0) |
| MLX/NAX (clean env, `VK_ICD_FILENAMES` unset) | **FAIL** | `VK_ERROR_INCOMPATIBLE_DRIVER` on installed `omarchy-mlx 0.7.56-1` (Dec-3 wheel predates `aurora_icd` matcher; bundled ICD fails to load) |
| ANE default-enabled (`t6050`) | **FAIL** | `/dev/accel/accel0` bound to `ane_t6021` (`firmware_stage=probe`, `wedged=0`, `busy_ns=0`, `jobs=0`); `tools/ane_smoke.py` exits `1` (`unavailable`: `t6050: no omarchy-ane driver for this chip`); MLX does not default-place graph regions on ANE for M5 Max |

## Commands and gate verdicts

1. Probe with the default session's system Vulkan ICD (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json`, zero `*NAX*` env knobs):

```sh
python3 scripts/ci/m5_boot_check.py probe \
  --reboot-method external \
  --out receipts/2027-01-01-m5-max-default-boot-check/boot-check-aurora-icd.json
```

Gate verdicts on `boot-check-aurora-icd.json`:

- Default 1800 s window (`python3 scripts/ci/m5_boot_check.py gate --receipt boot-check-aurora-icd.json`): **FAIL (exit 5)** — `reboot: uptime 4054.4 s exceeds 1800 s` (all 4 detections true; privacy check clean).
- Extended window (`python3 scripts/ci/m5_boot_check.py gate --receipt boot-check-aurora-icd.json --max-uptime-seconds 7200`): **PASS (exit 0)** — `wifi detected, ethernet detected, display detected, mlx_nax detected`, `privacy_findings=[]`.

2. Probe with Vulkan and MLX environment variables stripped:

```sh
env -u VK_ICD_FILENAMES -u MLX_OMARCHY_RECOGNITION_BACKEND -u MESA_LOADER_DRIVER_OVERRIDE \
  python3 scripts/ci/m5_boot_check.py probe \
    --reboot-method external \
    --out receipts/2027-01-01-m5-max-default-boot-check/boot-check-clean-env.json
```

Gate verdict (`--max-uptime-seconds 7200`): **FAIL (exit 4)** — `mlx_nax: not detected` (`RuntimeError: [omarchy] the Vulkan loader found no usable driver (vkCreateInstance returned VK_ERROR_INCOMPATIBLE_DRIVER)`). This confirms that the installed `omarchy-mlx 0.7.56-1` release package still requires `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json` until a wheel built after the `aurora_icd` matcher change is installed.

3. ANE status (`ane-status.json`):

```sh
python3 tools/ane_smoke.py
/usr/bin/omarchy-ane-check
```

Both exit `1` on `t6050` with installed `omarchy-ane 0.5.14-1`; `/sys/class/accel/accel0/device/ane_stats` reads `busy_ns 0`, `jobs 0`.

## Backend dispatch trace and numerical result

From `boot-check-aurora-icd.json` (`1024x1024` bf16 matmul under `MLX_OMARCHY_TRACE_DISPATCH=1`, `mx.random.seed(0)`, mapped through the installed wheel's `compute.h`):

- Numerical result (`float(mx.sum((a @ b).astype(mx.float32)))`): `-53337.5078125`
- NAX dispatches: `1,048,576` (`MatmulBF16Coopmat16Nax`)
- Full kernel counts: `BinarySimpleF32=8388610`, `CastBF16F32=1048576`, `CastF32BF16=2097152`, `CastU32F32=2097152`, `ElementwiseF32=4194308`, `MatmulBF16Coopmat16Nax=1048576`, `RandomBitsU32=2097160`, `ReduceRowChunkF32=64`, `ReduceRowCombineF32=1`.

## Vulkan device reopen

2/2 fresh Python processes after the probes opened `Apple M5 Max (G17C B1)` on
`Mesa 27.0.0-devel (git-d3ab9bb2a0), Borealis` (API `1.4.370`).

## Open gaps to close Goal G04 completely

1. Install an updated `omarchy-mlx` release wheel on the M5 Max host so default Vulkan ICD discovery finds `aurora_icd.aarch64.json` with zero `VK_ICD_FILENAMES` override.
2. Enable and verify `t6050` ANE userspace + default MLX ANE speedup path (currently `omarchy-ane 0.5.14-1` rejects `t6050`, and `origin/main` does not default-place LLM/general graph regions on M5 ANE).
3. Register the `m5-max` self-hosted runner (or run `m5_boot_check.py probe` within 1800 s of a fresh cold boot with a pre-reboot `boot_id` label) so `m5_boot_check.py gate` passes with its default 1800 s bound.

`SHA256SUMS` covers every file in this directory.
