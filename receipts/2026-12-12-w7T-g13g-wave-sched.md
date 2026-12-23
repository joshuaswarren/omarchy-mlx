# G13G wave_sched ABAB (13-inch Apple M1, Asahi ICD)

Gap closed: `wave_sched_default_part` (device.h) is no-gating default-on, but the
measured list (G16S +1.4%, G14C flat, G17C +3.8%) never included G13G.

## Setup
- Host: 13-inch Apple M1 (G13G B1), Linux, Asahi system ICD
  (`/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`; packaged Honeykrisp ICD
  found no supported device on this host).
- Loaded runtime: installed wheel `mlx-omarchy 0.32.4.dev202612051204+6313140cd`
  (bench_decode.py imports the installed runtime, not the checkout).
  `mlx/core.cpython-314-aarch64-linux-gnu.so` sha256
  `4a103f8fda3d9dbfa6741fac636b8de345304190f74f436808a58906afeb36a8`,
  verified `match` against the wheel RECORD by `scripts/mlx_provenance.py`.
- Kernel: `7.3.0-6-1-ARCH`. Mesa: `mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1`.
- Repo checkout for harness scripts: main @ 3b71ca00a.
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit`.
- Command per leg (flock /tmp/m1-gpu.lock):
  `MLX_OMARCHY_WAVE_SCHED=<0|1> python3 scripts/bench_decode.py --model
  SiddhJagani/Qwen3.8-2B-mlx-4Bit --tokens 64 --temp 0 --prompt "The history
  of the omarchy project began with a small set of scripts."`

## Result (chronological legs, interleaved ABAB, same prompt)

| leg | arm | decode tok/s | ids sha256 (64 tok) | note |
|-----|-----|--------------|---------------------|------|
| 0 | (default, no env) | 44.70 | 035d68ceeccfee39 | cold: first-ever model load, cold page cache — excluded from delta |
| 1 | WAVE_SCHED=0 | 45.14 | 035d68ceeccfee39 | warm |
| 2 | WAVE_SCHED=1 | 46.30 | 035d68ceeccfee39 | warm |
| 3 | WAVE_SCHED=0 | 44.46 | 035d68ceeccfee39 | warm |
| 4 | WAVE_SCHED=1 | 46.13 | 035d68ceeccfee39 | warm |

- wave ON mean 46.21 vs OFF mean 44.80: **+3.2% decode, token ids identical**.
- Ordering note: arms ran 0,1,0,1 — ABAB, not ABBA (label corrected per review).

## Route evidence (each arm took the intended path)
- `wave_sched()` reads `MLX_OMARCHY_WAVE_SCHED` once per process; the env was
  set on every leg's command line.
- `MLX_OMARCHY_WAVE_DIAG=1` run with `WAVE_SCHED=1` (16-token probe, prompt
  "hi") printed per-flush `[wave-diag] nodes=231 waves=126 levels_sum=12073
  class none=40 raw=191 waw=0 war=0` lines — nodes batched into fewer waves
  than nodes, i.e. the wave scheduler engaged.
- The same probe with `WAVE_SCHED=0` decoded normally (46.28 tok/s) and printed
  **zero** `[wave-diag]` lines — `emit_pending()` early-returns because
  `pending_` only accumulates when `wave_sched()` is on. Absence of diag
  output under DIAG=1 is the bypass signature.

## Verdict
The no-gating wave_sched default is correct on G13G: +3.2% with identical
ids. This was the one part the measured list in `wave_sched_default_part`
(G16S, G14C, G17C) had never covered.
