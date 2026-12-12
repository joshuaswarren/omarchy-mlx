# w9d: G16G (Apple M4) fence-step cap 64 -> 512 for the mlx-lm prefill chunk

## Claim

`_OMARCHY_FENCE_STEP_CAP = 64` was calibrated on G13G (13-inch M1); the
device table already lifts G17S/G15G/G16S to the ladder top and seats
G15S at its 512 knee (receipts 2026-12-12-w95-g17s-fence-cap.md,
-w9d-g15g-fence-cap.md, -w9d-g16s-fence-cap.md,
-w9d-g15s-fence-cap.md). G16G is fence-free too - zero fence events on
every leg of the matched ABBA cap ladder - and it knees early like
G15S: cap 512 is the measured best on both shapes and the plateau is
flat after 256. The measured admission is `("G16G", 512)`. Every
unmeasured part keeps 64.

Measured on the real part, matched ABBA cap ladder (order
64->256->512->1024->2048 then reversed, 3 reps per cap), greedy:

| model | shape | cap64 pp tps | best-cap pp tps | delta |
|---|---|---|---|---|
| Qwen3.8-2B-4bit | pf512/gen16 | 660.2 med | 804.1 med (cap 512) | +21.8% |
| Qwen3.8-2B-4bit | pf2048/gen16 | 697.1 med | 876.2 med (cap 512) | +25.7% |

## Environment

- Board: Apple M4 (`device_name`: `Apple M4 (G16G B0)`), MacLab V2
  host (m4base14), heap `total_memory` 15939403776
- Kernel: 7.3.0-11-1-ARCH
- Mesa: Borealis 78d870ebcc (`Mesa 26.3.0-devel (git-78d870ebcc)`)
- Wheel: `mlx_omarchy-0.32.4.dev202612112302+51ee0bd3c5`, vendored
  patched mlx-lm 0.31.3
- Model: SiddhJagani/Qwen3.8-2B-mlx-4Bit snapshot
  `0867d98bfb174b042d88461c0e7c97b86b34b381`
- Harness: `run_leg.py` / `ladder.py` (same scripts as the
  G15G/G16S/G15S receipts); cap set per leg via module-global
  `_OMARCHY_FENCE_STEP_CAP`
- Fence events: `dmesg` grepped for fence/timeout/hang/reset lines per
  leg and across the whole ladder - zero on every leg
  (`fence_grep=0`)

## Numbers

Qwen3.8-2B-4bit pf512/gen16 (3 legs per cap, medians):

    cap  64: 658.3 662.8 660.2  -> 660.2
    cap 256: 802.8 802.6 803.7  -> 802.8
    cap 512: 805.2 804.1 803.2  -> 804.1   <-- best
    cap1024: 802.9 802.4 801.7  -> 802.4
    cap2048: 802.2 797.2 801.2  -> 801.2
    sha 5113329fddf42932 on all 15 legs

Qwen3.8-2B-4bit pf2048/gen16 (3 legs per cap, medians):

    cap  64: 697.3 697.1 695.8  -> 697.1
    cap 256: 857.8 856.5 853.4  -> 856.5
    cap 512: 874.1 876.4 876.2  -> 876.2   <-- best
    cap1024: 874.7 874.3 873.7  -> 874.3
    cap2048: 871.2 870.9 871.7  -> 871.2
    sha cb47e3f407fe8083 on all 15 legs

G16G saturates like G15G (all the win arrives by cap 256) and shares
the G15S knee: cap 512 edges out 1024/2048 by ~0.3-0.6% on pf2048, so
512 is the measured-best joint choice. Unlike G15S there is no
hard regression at the top (+25.0% at cap 2048) - the plateau is
flat - but the ladder still does not justify the top.

pf2048/gen128 divergence check: cap64 sha 2d3400e59af62864, cap512
sha 2d3400e59af62864 - identical greedy outputs at 128 tokens; gen
tps flat (~93 both).

Device-table emulation leg (installed generate.py edited to the
patch's exact table code with `("G16G", 512)` added, no env
overrides, then restored): chooser resolves `G16G` -> 512 on the
real `device_name`; pf2048 pp 849.0 sha cb47e3f407fe8083 - identical
digest to the ladder legs, lands in the cap-512 band vs 697.1 at the
true stock cap 64.

## Decode delta

None observed: gen tps flat at ~85-93 across caps and shapes.

## Boundaries

- `MLX_OMARCHY_FENCE_CAP=0` still disables the cap entirely.
- An explicit `prefill_step_size` still wins over everything.
- `headroom_bytes is None` (off the omarchy Vulkan heap) still returns
  the old default; Metal behavior unchanged.
- The serve path is untouched.
- Devices not in the table get byte-identical logic to before.
- The cap is per-device-table only at ladder granularity; pf-vs-gen
  shape is not modeled. cap512 is the best *joint* choice for G16G.

## Verification

- `pytest tests/test_mlxlm_prefill_step.py`: new
  `test_g16g_peaks_at_cap_512` pins the 512 entry and device_name
  resolution; prior chip tests kept green.
- On-device emulation leg above confirms the tag resolves on real
  `mx.device_info()` output.
