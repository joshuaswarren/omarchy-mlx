# w7W: G13S (Apple M1 Pro) fence-step cap ladder — knee at 1024, +75.3% pf2048

## Claim

On G13S the G13G-calibrated 64-token fence cap leaves large prefill
headroom — the same mechanism w95 measured on G17S — and the M1 Pro's
submit wall sits between the M4's (knee 512) and the M5 Pro's (ladder
top 2048): the dose-response peaks at **1024**, and the whole-eval
2048 dose already regresses. Admission:
`_OMARCHY_FENCE_STEP_CAP_BY_DEVICE` gains `("G13S", 1024)`, keyed on
`mx.device_info()["device_name"]` like the sibling entries. Every
unmeasured part keeps 64.

## Environment

- Board: `m1-pro` (MacLab V2, Apple M1 Pro G13S C0, Borealis driver
  `78d870ebcc`, 8.07 GB client heap)
- Wheel: `mlx_omarchy-0.32.4.dev202612120109+f7c556d0e…` (cp314,
  fetched from the `w7x-g15s-kit` release assets)
- mlx-lm: `0.32.0` + full `patches/mlx-lm-0.32` series applied
  on-box (`apply-mlx-lm-patches.sh`); the venv's
  `_OMARCHY_FENCE_STEP_CAP` base assignment was env-widened to
  `W7W_FENCE_CAP` for the dose legs (cap arithmetic otherwise
  untouched; G13S is untagged in the device table so the env dose is
  exact)
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (snapshot 0867d98b,
  HF-offline cache)
- Harness: `/root/calib/run_leg.py` per leg (fresh process),
  `MLX_OMARCHY_DEFER_TOKENS=0`, prompt-id `hist`, 3 rounds of
  round-robin doses {64, 256, 512, 1024, 2048} at pf512/gen16 and
  pf2048/gen16 — every leg's greedy `sha` identical within a shape

## Numbers (pp_tps, median of 3 legs)

| dose | pf512 pp | pf2048 pp |
|------|----------|-----------|
| 64 (default) | 518.3 | 537.2 |
| 256 | 831.4 | 861.5 |
| 512 | 911.0 | 927.6 |
| **1024** | **910.4** | **941.5** |
| 2048 | 913.0 | 914.6 |

- **pf512**: 518.3 → 910.4 = **+75.7%** (1024), plateau ~910–913
- **pf2048**: 537.2 → 941.5 = **+75.3% at 1024**; the 2048
  whole-eval dose drops to 914.6 (+70.2%)
- Greedy ids: `ce5f2e59381084df` (pf512) / `aa5ac613a30f9ba9`
  (pf2048) identical on every leg — byte-identical to the m4base14
  (G16G) digests, cross-box consistent; zero leg errors
- Decode (gen16) flat across doses: 88.8–89.6 tok/s
- **dmesg fence sweep: zero fence/drm/gpu-reset lines** over all 30
  ladder legs including the 2048-token whole-eval submissions

## Disclosure

Parity here is measured at gen16 only, same scope as #2246: a larger
cap changes prefill chunk boundaries, which reorders FP accumulation
in the low bits, and at pf2048/gen128 a near-tie argmax can flip
(#2240's disclosed mechanism). No kernel or graph change. A gen128
reassociation check was not run on m1-pro.

## Dose choice

1024, not the ladder top: it is the pf2048 argmax and at pf512 within
noise of every dose ≥512 (910.4 vs 913.0 = −0.3%), while avoiding the
whole-eval 2048 regression and keeping 2× margin against the 1000 ms
drm_sched fence. The per-part knee ordering so far: G16G 512 < G13S
1024 < G17S 2048 — submit-cost walls scale with part class, not the
calibration host's model.

Author-Model: devin/swe-2
