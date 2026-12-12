# w9d: G16S (Apple M4 Pro) fence-step cap 64 -> ladder top for the mlx-lm prefill chunk

## Claim

`_OMARCHY_FENCE_STEP_CAP = 64` was calibrated on G13G (13-inch M1);
receipts/2026-12-12-w95-g17s-fence-cap.md and
receipts/2026-12-12-w9d-g15g-fence-cap.md lifted G17S and G15G to the
ladder top via `_OMARCHY_FENCE_STEP_CAP_BY_DEVICE`. G16S does not hold
the wall either - whole-2048-token prefill evals complete with zero
fence events across every matched ABBA ladder leg, and the win is the
largest measured: +57.8% pf512, +86.0% pf2048. `("G16S", 2048)` joins
the device table. Every unmeasured part keeps 64.

Measured on the real part, matched ABBA cap ladder (order
64->256->512->1024->2048 then reversed, 3 reps per cap), greedy:

| model | shape | cap64 pp tps | best-cap pp tps | delta |
|---|---|---|---|---|
| Qwen3.8-2B-4bit | pf512/gen16 | 1149.4 med | 1813.5 med (cap 2048) | +57.8% |
| Qwen3.8-2B-4bit | pf2048/gen16 | 1178.8 med | 2192.8 med (cap 2048) | +86.0% |

## Environment

- Board: Apple M4 Pro (`device_name`: `Apple M4 Pro (G16S B1)`),
  MacLab V2 host, heap `total_memory` 25082986496
- Kernel: 7.3.0-11-1-ARCH
- Mesa: Borealis 78d870ebcc (`Mesa 26.3.0-devel (git-78d870ebcc)`)
- Wheel: `mlx_omarchy-0.32.4.dev202612112302+51ee0bd3c5`, vendored
  patched mlx-lm 0.31.3
- Model: SiddhJagani/Qwen3.8-2B-mlx-4Bit snapshot
  `0867d98bfb174b042d88461c0e7c97b86b34b381`
- Harness: `run_leg.py` / `ladder.py` (same scripts as the G15G
  receipt); `MLX_OMARCHY_DEFER_TOKENS=0`, `HF_HUB_OFFLINE=1`; cap set
  per leg via module-global `_OMARCHY_FENCE_STEP_CAP`
- Fence events: `dmesg` grepped for fence/timeout/hang/reset lines per
  leg and across the whole ladder - zero on every leg
  (`fence_grep=0`)

## Numbers

Qwen3.8-2B-4bit pf512/gen16 (3 legs per cap, medians):

    cap  64: 644.6 1149.4 1159.1   -> 1149.4
    cap 256: 1393.7 1622.8 1627.5  -> 1622.8
    cap 512: 1581.9 1810.2 1812.4  -> 1810.2
    cap1024: 1807.1 1808.8 1815.2  -> 1808.8
    cap2048: 1799.0 1813.5 1821.5  -> 1813.5
    sha 5113329fddf42932 on all 15 legs

Qwen3.8-2B-4bit pf2048/gen16 (3 legs per cap, medians):

    cap  64: 1164.4 1178.8 1179.7  -> 1178.8
    cap 256: 1752.6 1754.6 1758.6  -> 1754.6
    cap 512: 1896.7 1951.6 1953.1  -> 1951.6
    cap1024: 2112.5 2113.5 2119.3  -> 2113.5
    cap2048: 2188.8 2192.8 2193.9  -> 2192.8
    sha cb47e3f407fe8083 on all 15 legs

Unlike G15G the ladder does not saturate: each cap level gains at
pf2048 (32->8->4->2->1 chunks). The per-chunk submit overhead costs
more on the faster part - the G13G cap wastes ~86% of achievable
pf2048 throughput here. One cold-start leg (cap64, 644.6) sits in the
pf512 first-leg slot; the median is unaffected.

pf2048/gen128 divergence check (2 legs per side): cap64 sha
2d3400e59af62864, cap2048 sha 2d3400e59af62864 - identical greedy
outputs at 128 tokens; gen tps flat (~172-173 both).

Device-table emulation leg (installed generate.py edited to the
patch's exact table code with `("G16S", 2048)` added, no env
overrides, then restored): pf2048 pp 2195.3 sha cb47e3f407fe8083;
pf512 pp 1800.6 sha 5113329fddf42932 - identical digests to the
cap-2048 arm, so the `G16S` tag resolves on the real `device_name`
and the default path lands on the ladder top.

## Decode delta

None observed: gen tps flat at ~172-176 across every cap and shape.

## Why the fence does not trip on G16S

A single 2048-token eval runs ~0.93 s at the lifted rate (and 4x512
chunks each ~1.05 s) - even single-eval prefill stays inside or
straddles the 1000 ms drm_sched window, and no fence event fired on
any leg. Borealis on G16S, like G17S and G15G, does not present the
G13G submit-cost wall. The kill switch and the 64-token default for
unlisted devices keep the escape paths.

## Boundaries

- `MLX_OMARCHY_FENCE_CAP=0` still disables the cap entirely.
- An explicit `prefill_step_size` still wins over everything.
- `headroom_bytes is None` (off the omarchy Vulkan heap) still returns
  the old default; Metal behavior unchanged.
- The serve path is untouched.
- Devices not in the table get byte-identical logic to before.

## Verification

- `pytest tests/test_mlxlm_prefill_step.py`: new
  `test_g16s_lifts_the_cap_to_the_ladder_top` pins the table entry and
  device_name resolution; G17S/G15G/unlisted tests kept green.
- On-device emulation leg above confirms the tag resolves on real
  `mx.device_info()` output.
