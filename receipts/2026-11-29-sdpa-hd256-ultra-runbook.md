# Runbook: head-width-256 split/default sweep on the Ultra (issue #482)

Machines: G13D (M1 Ultra) and G14D (M2 Ultra), Omarchy Linux, the packaged
wheel. One paste per machine; the harness matches
`receipts/2026-10-23-sdpa-split-decode` and
`receipts/2026-11-13-sdpa-split-g13s-g14g` (median microseconds per call,
chain and independent, exactness and nll gates, pins quoted into the logs).

## What to paste (one block, on the Ultra)

    cd <omarchy-mlx checkout>
    bash scripts/sdpa-hd256-ultra-sweep.sh G13D   # on the M1 Ultra
    bash scripts/sdpa-hd256-ultra-sweep.sh G14D   # on the M2 Ultra

The script:
1. pins the environment into `…/pins.txt` (mlx version, default device,
   device info, libmlx sha256s, kernel, route knob state);
2. runs `receipts/2026-10-28-sdpa-split-hd256/scripts/sdpa-decode-bench.py`
   (the HD-256 shapes 9B H16/Hkv4/D256, 2B H8/Hkv2/D256, 4B H32/Hkv8/D128)
   over lengths 128…4096, both arms: `MLX_OMARCHY_SDPA_DECODE_SPLIT=0`
   (fused/default) and `=1` (split forced at every length — unset would
   follow the shipped per-part threshold and still run fused below it, so
   a crossover under the current default could never be observed), median
   microseconds per call single and 8-chained;
3. runs the exactness gate (`scripts/check-sdpa-decode-exact.py`) and the
   nll comparison (`…/nll-compare.py`) when present;
4. extracts the threshold per the rule in
   `receipts/2026-10-23-sdpa-split-decode`: the smallest measured length
   where the split route is at least as fast as fused — held across chain
   and independent forms — and prints it.

## What to record (the receipt)

- the whole `…/` log directory (pins, both bench tees, exact, nll,
  threshold), with a SHA256SUMS;
- the device identity line from pins.txt (the Ultra's Vulkan device name
  and the driver ID as printed);
- the THRESHOLD line per machine;
- the exactness and nll gate results (both must be clean before any
  default change).

## Decision rule (unchanged from the prereg)

Change `sdpa_split_min_keys` (or the width-256 default) only where the
measured threshold plus a clean exactness and nll gate support it; no
threshold is presumed by issue #482. If the two machines disagree, record
both and leave the default unchanged.

## Done

Commit the log directory under
`receipts/2026-11-29-sdpa-hd256-ultra-<machine>/` and link it from
issue #482 (both machines' THRESHOLD lines are the closing evidence).
