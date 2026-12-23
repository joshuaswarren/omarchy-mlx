# G13G maskless GDN prefill takes Recur32 (mode 1)

Date: 2026-12-11. Lane: w92. Author-Model: devin/swe-2-high.

## Change

`gdn_recur32_default_mode`: maskless prefill on G13G takes mode 1
(`GatedDeltaPrefillRecur32BF16`, per-token subgroup recurrence, T >= 64),
matching the proven G14C/G13C defaults. Masked G13 prefill keeps mode 2;
T < 64 stays on the chunked/exact path.

## Hardware / software

- Host: 13-inch Apple M1 laptop (j293 / t8103, G13G), Omarchy Linux aarch64,
  kernel 7.3.0-6-1-ARCH.
- Device: internal iGPU via asahi_icd.aarch64.json (Borealis, mesa-aurora
  26.3.0-devel.20261201.234660.a47a8a6766b-1).
- Wheel: mlx_omarchy 0.32.4.dev202612092351+d01f14f787 (env-screen method:
  MLX_OMARCHY_GDN_RECUR32=1 selects the identical kernel the new default
  admits; same binary both arms).
- Model: qwen35-0.8b-4bit (GDN arch; linear_attn.A_log dtype F32 — the same
  A_log dtype family as the model that flipped under recur32 in H392).

## Method

bench_decode.py in the rsi venv; raw text prompt ~1600 tokens, 8 decode
tokens, greedy, MLX_DISABLE_COMPILE=1, /tmp/m1-gpu.lock held for all legs.
4-pair ABBA, legs alternating A(=0) B(=1) B(=1) A(=0):

- leg0 arm=0 pf=930.2  dec=103.6 ids=ccd9e3dab3e8025b
- leg1 arm=1 pf=1048.4 dec=100.1 ids=ccd9e3dab3e8025b
- leg2 arm=1 pf=1019.1 dec=91.9  ids=ccd9e3dab3e8025b
- leg3 arm=0 pf=946.2  dec=104.9 ids=ccd9e3dab3e8025b
- leg4 arm=0 pf=943.2  dec=102.0 ids=ccd9e3dab3e8025b
- leg5 arm=1 pf=1036.2 dec=99.6  ids=ccd9e3dab3e8025b
- leg6 arm=1 pf=1028.5 dec=103.0 ids=ccd9e3dab3e8025b
- leg7 arm=0 pf=919.7  dec=91.6  ids=ccd9e3dab3e8025b

A med 936.7 tok/s, B med 1032.3 tok/s = +10.21% prefill. Every B leg above
every A leg. Greedy ids identical on all 8 legs (parity).

Second prompt (~330 tokens, seed 7, 16 decode tokens): arm=0 pf=279.1 /
arm=1 pf=280.2, ids ccb5a95d7d7525ff on both — parity holds; no speedup at
this length (prefill at this size is not recurrence-bound).

## Notes

- H392 caveat stands: recur32 flipped Qwen3.5-9B greedy tokens on G13G at
  pf512 (mode-2 measurement, 2026-10-09). The kernel under that measurement
  is the same one mode 1 admits at T>=64, so the divergence is
  model-dependent, not mode-dependent. The local GDN model (f32 A_log)
  holds parity, but a 9B-class check should gate any broader claim.
- Env-screen evidence only: a built-vs-built run proves the table edit end
  to end but was not run in this window; the table change is a verbatim
  device-name admission matching the G14C/G13C rows.
- recur32 outputs are not bit-identical to the chunked scan internally
  (subgroup reduction trees); the parity claim is the greedy token digest.
