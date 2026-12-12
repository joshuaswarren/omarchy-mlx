# w7W: G16G (Apple M4) fence-step cap ladder — knee at 512, +26.4% pf2048

## Claim

On G16G the G13G-calibrated 64-token fence cap leaves the same headroom
w95 found on G17S — but the M4's submit-cost wall sits below the M5
Pro's: the dose-response peaks at **512**, and the whole-eval 2048 dose
already regresses. Admission: `_OMARCHY_FENCE_STEP_CAP_BY_DEVICE` gains
`("G16G", 512)`, keyed on `mx.device_info()["device_name"]` like the
G17S entry. Every unmeasured part keeps 64.

## Environment

- Board: `m4base14` (MacLab V2, Apple M4 G16G B0, 7.42 GiB client heap)
- Wheel: `mlx_omarchy-0.32.4.dev202612120152+f7c556d`
  (`verified=match` leg provenance on the parallel sweep runs)
- mlx-lm: vendored `0.31.4.dev132+g94cdcae13` with the shipped
  mlx-lm-fence-step-cap patch; the venv copy's
  `_OMARCHY_FENCE_STEP_CAP` was env-widened to
  `W7W_FENCE_CAP` for the dose legs (cap arithmetic otherwise untouched)
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (snapshot 0867d98b)
- Harness: `/root/calib/run_leg.py` per leg (fresh process),
  `MLX_OMARCHY_DEFER_TOKENS=0`, prompt-id `hist`, 3 rounds of
  round-robin doses {64, 256, 512, 1024, 2048} at pf512/gen16 and
  pf2048/gen16 — every leg's greedy `sha` identical within a shape

## Numbers (pp_tps, median of 3 legs)

| dose | pf512 pp | pf2048 pp |
|------|----------|-----------|
| 64 (default) | 685.6 | 718.4 |
| 256 | 840.1 | 888.1 |
| **512** | **857.0** | **908.5** |
| 1024 | 855.2 | 904.9 |
| 2048 | 859.8 | 867.6 |

- **pf512**: 685.6 → 857.0 = **+25.0%** (512), top dose 859.8 (+25.4%)
- **pf2048**: 718.4 → 908.5 = **+26.4% at 512**; the 2048 whole-eval
  dose drops to 867.6 (+20.7%) — the M4 cannot sustain the single
  2048-token submission the M5 Pro prefers.
- Greedy ids: `ce5f2e59381084df` (pf512) / `aa5ac613a30f9ba9` (pf2048)
  identical on every leg, zero leg errors.
- Decode (gen16) flat across doses: 93.6–96.6 tok/s, no arm separation.
- **dmesg fence sweep: zero fence/drm/gpu-reset lines** over all 30
  ladder legs including the 2048-token whole-eval submissions.

## Disclosure

Parity here is measured at gen16 only. #2240 documents the boundary
mechanism: a larger cap changes prefill chunk boundaries, which
reorders FP accumulation in the low bits, and at pf2048/gen128 a
near-tie argmax can flip partway through generation — the same
variance the memory ladder already produces between hosts with
different headroom. No kernel or graph change. On G16G every dose
arm in this ladder, including the whole-eval 2048 dose, produced an
identical digest at both pf512/gen16 and pf2048/gen16; a gen128
reassociation check was not run on m4base14 and remains open like
every other admitted part's.

## Dose choice

512, not the ladder top: it is the pf2048 argmax and within noise of
top at pf512 (857.0 vs 859.8 = −0.3%), while avoiding the 2048
regression and keeping 4× margin against the 1000 ms drm_sched fence
on a part whose submit wall is unmeasured at whole-eval size.

Author-Model: devin/swe-2
