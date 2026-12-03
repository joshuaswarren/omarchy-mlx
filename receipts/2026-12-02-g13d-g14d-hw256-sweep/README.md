# G13D/G14D head-width-256 SDPA sweep — runbook (issue #482)

Everything the owner lane needs to run the deferred Ultra sweep in one paste. The script
measures the same ledger stack as `receipts/2026-10-23-sdpa-split-decode` and
`receipts/2026-11-13-sdpa-split-g13s-g14g`, at head width 256: single-query grouped attention,
q (1, 32, 1, 256) against K and V (1, 8, KV, 256), bf16, 36 independent calls and a 36-call
chain, median of REPEATS (default 7). Arms: default (fused or the part's current split
default), split (`MLX_OMARCHY_SDPA_DECODE_SPLIT=1`), pv (split plus
`MLX_OMARCHY_SDPA_SPLIT_PV=1`). A numerics gate compares greedy generations fused vs split
vs a float32 reference.

## One paste per machine

Run on the Ultra Mac itself (G13D = M1 Ultra, G14D = M2 Ultra), desktop session, `schedutil`
governor, no other GPU work, release wheel installed:

```bash
export MODEL=/path/to/model   # 32 q heads / 8 kv heads of width 256; unset = the paste exits at the guard line
bash <(curl -fsSL https://raw.githubusercontent.com/joshuaswarren/omarchy-mlx/main/tools/sdpa_hw256_sweep.sh)
```

The driver fetches the bench if it is not already at `~/scratch/sdpa_bench_hw256.py`, captures
device/OS/driver/wheel identity, runs the three arms (`.tee` files under `sweeps/`), the
numerics gate (`numerics/gencmp.out`), the threshold extraction (`threshold.txt`), and writes
`SHA256SUMS`. The gate is `GATE fused-vs-split`: PASS requires identical greedy token ids between
the fused and split arms; any first-divergence index is a FAIL. The float32-reference divergences
are reported alongside for context and do not gate. To pin a different ref, override `BENCH_URL`.

## Threshold rule (unchanged from #418's receipts)

The smallest measured key length where the split route beats fused in **both** shapes of work,
subject to the numerics gate finding no divergence. Only then does `device.h`'s
`sdpa_split_min_keys` gain a G13D/G14D row; otherwise record the zero/default-off result in
#418 and leave the defaults alone. No threshold is presumed.

## After both machines

Commit each machine's receipt directory here (`receipts/YYYY-MM-DD-hw256-g13d/` and
`...-g14d/`), record the crossover table in #418, and close #482 (then #418 if both sweeps
landed or both parts are explicitly deferred with a reason).

Scripts: `tools/sdpa_bench_hw256.py` (the bench), `tools/sdpa_hw256_sweep.sh` (this driver).
