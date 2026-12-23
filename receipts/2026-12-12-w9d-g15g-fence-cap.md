# w9d: G15G (Apple M3) fence-step cap 64 -> ladder top for the mlx-lm prefill chunk

## Claim

`_OMARCHY_FENCE_STEP_CAP = 64` was calibrated on G13G (13-inch M1);
receipts/2026-12-12-w95-g17s-fence-cap.md lifted G17S to the ladder top via
`_OMARCHY_FENCE_STEP_CAP_BY_DEVICE`. The same wall does not hold on G15G:
whole-2048-token prefill evals complete with zero fence events across every
matched ABBA ladder leg, so `("G15G", 2048)` joins the device table. Every
unmeasured part keeps 64.

Measured on the real part, matched ABBA cap ladder (order
64->256->512->1024->2048 then reversed, 3 reps per cap), greedy:

| model | shape | cap64 pp tps | best-cap pp tps | delta |
|---|---|---|---|---|
| Qwen3.8-2B-4bit | pf512/gen16 | 244.8 med | 285.2 med (cap 2048) | +16.5% |
| Qwen3.8-2B-4bit | pf2048/gen16 | 258.0 med | 302.0 med (cap 2048) | +17.1% |

## Environment

- Board: Apple M3 (`device_name`: `Apple M3 (G15G C0)`), MacLab V2 host,
  heap `total_memory` 8207204352
- Kernel: 7.3.0-11-1-ARCH
- Mesa: Borealis 78d870ebcc (`Mesa 26.3.0-devel (git-78d870ebcc)`)
- Wheel: `mlx_omarchy-0.32.4.dev202612112302+51ee0bd3c5`, vendored patched
  mlx-lm 0.31.3
- Model: SiddhJagani/Qwen3.8-2B-mlx-4Bit snapshot
  `0867d98bfb174b042d88461c0e7c97b86b34b381`
- Harness: `run_leg.py` / `ladder.py`; `MLX_OMARCHY_DEFER_TOKENS=0`,
  `HF_HUB_OFFLINE=1`; cap set per leg via module-global
  `_OMARCHY_FENCE_STEP_CAP` (the chooser reads it at call time)
- Fence events: `dmesg` grepped for fence/timeout/hang/reset lines per leg
  and across the whole ladder - zero on every leg (`fence_grep=0`)

## Numbers

Qwen3.8-2B-4bit pf512/gen16 (3 legs per cap, medians):

    cap  64: 244.5 244.8 245.1   -> 244.8
    cap 256: 282.3 284.8 285.7   -> 284.8
    cap 512: 284.0 284.0 285.5   -> 284.0
    cap1024: 284.3 285.1 285.2   -> 285.1
    cap2048: 284.9 285.2 285.2   -> 285.2
    sha 5113329fddf42932 on all 15 legs

Qwen3.8-2B-4bit pf2048/gen16 (3 legs per cap, medians):

    cap  64: 257.8 258.0 258.1   -> 258.0
    cap 256: 296.1 296.3 296.5   -> 296.3
    cap 512: 303.1 303.6 304.2   -> 303.6
    cap1024: 295.2 296.0 296.3   -> 296.0
    cap2048: 301.6 302.0 302.2   -> 302.0
    sha cb47e3f407fe8083 on all 15 legs

The ladder saturates at cap >= 256 (2048/256 = 8 chunks vs 32 at cap 64);
caps 512/1024/2048 all land inside +-2% of each other - the win is chunk
count, not single-eval size. cap 2048 chosen for the table to match the
G17S row and keep single-eval prefill the default path.

pf2048/gen128 divergence check (2 legs per side):
cap64 sha 2d3400e59af62864, cap2048 sha 2d3400e59af62864 - identical
greedy outputs at 128 tokens too; gen tps identical (18.6 both). The
G17S gen128 near-tie argmax flip did not reproduce on this prompt set.

Device-table emulation leg (installed generate.py edited to the patch's
exact table code with `("G15G", 2048)` added, no env overrides, then
restored): pf2048 pp 302.2 sha cb47e3f407fe8083; pf512 pp 284.4 sha
5113329fddf42932 - identical digests to the cap-2048 arm, so the `G15G`
tag resolves on the real `device_name` and the default path lands on the
ladder top.

## Decode delta

None observed: gen tps flat at ~18.5-18.8 across every cap and shape
(the single ~6.7 s pf2048 eval does not leave the first decode tokens
clock-dipped on this part).

## Why the fence does not trip on G15G

A single 2048-token eval runs ~6.7 s on this part - past the 1000 ms
drm_sched window - and completes leg after leg with zero fence events.
Borealis on G15G, like G17S, does not present a multi-second job to
drm_sched. If a future driver changes that, the kill switch and the
64-token default for unlisted devices keep the escape paths.

## Boundaries

- `MLX_OMARCHY_FENCE_CAP=0` still disables the cap entirely.
- An explicit `prefill_step_size` still wins over everything.
- `headroom_bytes is None` (off the omarchy Vulkan heap) still returns
  the old default; Metal behavior unchanged.
- The serve path is untouched.
- Devices not in the table get byte-identical logic to before.
- Ladder ran pp-side only; the env-gate screen earlier today
  (receipts/2026-12-12-w9d-g15g-env-screen.md) covers decode arms.

## Verification

- `pytest tests/test_mlxlm_prefill_step.py`: new
  `test_g15g_lifts_the_cap_to_the_ladder_top` pins the table entry and
  device_name resolution; existing G17S/unlisted tests updated+kept.
- On-device emulation leg above confirms the tag resolves on real
  `mx.device_info()` output.
