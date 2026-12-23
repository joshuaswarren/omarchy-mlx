# w9d: G15S (Apple M3 Pro) fence-step cap 64 -> 512 for the mlx-lm prefill chunk

## Claim

`_OMARCHY_FENCE_STEP_CAP = 64` was calibrated on G13G (13-inch M1); the
device table already lifts G17S/G15G/G16S to the ladder top (receipts
2026-12-12-w95-g17s-fence-cap.md, -w9d-g15g-fence-cap.md,
-w9d-g16s-fence-cap.md). G15S is fence-free too - zero fence events on
every leg of the matched ABBA cap ladder - but its optimum is NOT the
ladder top: a single-2048 eval regresses ~22% vs 4x512 chunks on this
part. The measured best cap is 512, so `("G15S", 512)` joins the device
table. Every unmeasured part keeps 64.

Measured on the real part, matched ABBA cap ladder (order
64->256->512->1024->2048 then reversed, 3 reps per cap), greedy:

| model | shape | cap64 pp tps | best-cap pp tps | delta |
|---|---|---|---|---|
| Qwen3.8-2B-4bit | pf512/gen16 | 871.4 med | 1149.8 med (cap 1024) | +31.9% |
| Qwen3.8-2B-4bit | pf2048/gen16 | 917.2 med | 1246.7 med (cap 512) | +35.9% |

## Environment

- Board: Apple M3 Pro (`device_name`: `Apple M3 Pro (G15S B1)`),
  MacLab V2 host (m3pro14), heap `total_memory` 9124708352
- Kernel: 7.3.0-14-1-ARCH
- Mesa: Borealis 78d870ebcc (`Mesa 26.3.0-devel (git-78d870ebcc)`)
- Wheel: `mlx_omarchy-0.32.4.dev202612112302+51ee0bd3c5`, vendored
  patched mlx-lm 0.31.3
- Model: SiddhJagani/Qwen3.8-2B-mlx-4Bit snapshot
  `0867d98bfb174b042d88461c0e7c97b86b34b381`
- Harness: `run_leg.py` / `ladder.py` (same scripts as the G15G/G16S
  receipts); `MLX_OMARCHY_DEFER_TOKENS=0`, `HF_HUB_OFFLINE=1`; cap set
  per leg via module-global `_OMARCHY_FENCE_STEP_CAP`
- Fence events: `dmesg` grepped for fence/timeout/hang/reset lines per
  leg and across the whole ladder - zero on every leg
  (`fence_grep=0`)

## Numbers

Qwen3.8-2B-4bit pf512/gen16 (3 legs per cap, medians):

    cap  64: 239.6* 871.4 872.3   -> 871.4   (*cold first leg)
    cap 256: 1037.5 1134.6 1140.4 -> 1134.6
    cap 512: 1091.8 1150.8 1155.0 -> 1150.8
    cap1024: 1149.7 1149.8 1157.5 -> 1149.8
    cap2048: 1149.4 1149.4 1157.5 -> 1149.4
    sha 5113329fddf42932 on all 15 legs

Qwen3.8-2B-4bit pf2048/gen16 (3 legs per cap, medians):

    cap  64: 889.9 917.2 917.3   -> 917.2
    cap 256: 1175.3 1176.8 1178.7 -> 1176.8
    cap 512: 1212.4 1246.7 1249.0 -> 1246.7
    cap1024: 1128.0 1158.1 1161.8 -> 1158.1
    cap2048: 974.7 975.2 976.1   -> 975.2   <-- REGRESSION

At pf2048, cap 512 wins (+35.9%) and cap 2048 is the *worst* non-64
result (+6.3%): a single-2048 eval on this 12-core-class part loses
~22% to 4x512 chunks. The single-eval path is not free even when it is
fence-safe - GPU occupancy at the submit granularity differs from the
bigger parts. Cap 512 is the measured admission, not the ladder top.

pf2048/gen128 divergence check (2 legs per side): cap64 sha
2d3400e59af62864, cap512 sha 2d3400e59af62864 - identical greedy
outputs at 128 tokens; gen tps flat (~94 both).

Device-table emulation leg (installed generate.py edited to the
patch's exact table code with `("G15S", 512)` added, no env overrides,
then restored): pf2048 pp 1245.1 sha cb47e3f407fe8083; pf512 pp
1153.3 sha 5113329fddf42932 - identical digests to the cap-512 arm,
so the `G15S` tag resolves on the real `device_name` and the default
path lands on cap 512.

## Decode delta

None observed: gen tps flat at ~82-95 across caps and shapes.

## Boundaries

- `MLX_OMARCHY_FENCE_CAP=0` still disables the cap entirely.
- An explicit `prefill_step_size` still wins over everything.
- `headroom_bytes is None` (off the omarchy Vulkan heap) still returns
  the old default; Metal behavior unchanged.
- The serve path is untouched.
- Devices not in the table get byte-identical logic to before.
- The cap is per-device-table only at ladder granularity; pf-vs-gen
  shape is not modeled. cap512 is the best *joint* choice for G15S.

## Verification

- `pytest tests/test_mlxlm_prefill_step.py`: new
  `test_g15s_peaks_at_cap_512_not_the_ladder_top` pins the 512 entry
  and device_name resolution; prior chip tests kept green.
- On-device emulation leg above confirms the tag resolves on real
  `mx.device_info()` output.
