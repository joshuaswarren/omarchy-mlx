# G13G wave_sched ABBA (13-inch Apple M1, Asahi ICD)

Gap closed: `wave_sched_default_part` (device.h) is no-gating default-on, but the
measured list (G16S +1.4%, G14C flat, G17C +3.8%) never included G13G.

## Setup
- Host: 13-inch Apple M1 (G13G B1), Linux, Asahi system ICD
  (`/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`; packaged Honeykrisp ICD
  found no supported device on this host).
- Checkout: main @ 3b71ca00a.
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit`.
- Command per leg (flock /tmp/m1-gpu.lock):
  `MLX_OMARCHY_WAVE_SCHED=<0|1> python3 scripts/bench_decode.py --model
  SiddhJagani/Qwen3.8-2B-mlx-4Bit --tokens 64 --temp 0 --prompt "The history
  of the omarchy project began with a small set of scripts."`

## Result (interleaved ABBA, same prompt)

| arm | decode tok/s | ids sha256 |
|-----|----------------|------------------|
| WAVE_SCHED=0 | 45.14 | 035d68ceeccfee39 |
| WAVE_SCHED=1 | 46.30 | 035d68ceeccfee39 |
| WAVE_SCHED=0 | 44.46 | 035d68ceeccfee39 |
| WAVE_SCHED=1 | 46.13 | 035d68ceeccfee39 |

- wave ON mean 46.21 vs OFF mean 44.80: **+3.2% decode, token ids identical**.
- A cold baseline leg (first-ever model load, cold page cache) measured 44.70;
  excluded from the delta — the interleaved warm legs carry the signal.

## Verdict
The no-gating wave_sched default is correct on G13G: +3.2% with identical
ids. This was the one part the measured list in `wave_sched_default_part`
(G16S, G14C, G17C) had never covered.
