# G13C one-dispatch decode SDPA re-engagement (issue #985) — the silent veto is resolved upstream; the kernel fires but is a structural regression vs the fused default

Date: 2026-12-21. Receipt for omarchy-mlx#985 follow-up: after PR #2653 added
`MLX_OMARCHY_SDPA_ONEDISP_DEBUG` refusal reasons, this run captures which gate
clause declined real Qwen3-4B decode — and finds none.

## Host and provenance

- G13C: 16-inch MacBook Pro, Apple M1 Max (G13C C0), Linux aarch64,
  kernel `7.3.0-6-2-egpu-ARCH`. Decode runs on the system Borealis ICD
  (`/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`, Mesa 26.3.0-devel,
  derived from Honeykrisp): `subgroupSize=32`, `shaderInt16=true`,
  `storageBuffer16BitAccess=true`.
- Wheel `mlx-omarchy 0.33.0.dev202612212033+cda336ab5`, built on the host from
  `origin/main` at `cda336ab5`.
- Model: `mlx-community/Qwen3-4B-Instruct-2507-4bit`, snapshot
  `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`. Decode legs: prompt 512 tokens,
  8 warmup, 16–32 greedy tokens; k_len ~519..551, inside the kernel's
  512..640 window. Every leg ran as a jw16 GPU-queue guard ticket
  (`guard-receipt*.log`).

## Result 1: the gate accepts every real decode call

`MLX_OMARCHY_SDPA_ONEDISP=1 MLX_OMARCHY_SDPA_ONEDISP_DEBUG=1` on one decode leg
(`leg.err`, 9,673 bytes):

- 70 `SDPA-ONEDISP refuse=` lines, **all `refuse=q_len` on `q_len=511`** — the
  prefill calls, correctly refused.
- **Zero refusal lines during decode**: every decode-shaped call
  (bf16, batch 1, q_len 1, 32Q/8KV, hd128, k_len in-window, inputs=3) passed
  the gate.

The earlier "kernel never fires on real decode" report was measured on wheel
`0.32.4.dev202612010628` — before PR #1897 (merged 2026-12-07) made the
outgate / transpose / online_rope folds defer to an explicit
`MLX_OMARCHY_SDPA_ONEDISP` request. At current main the veto is gone: the
fold machinery was consuming the SDPA node, not a gate clause.

## Result 2: kernel=664 dispatches on real decode

`MLX_OMARCHY_TRACE_DISPATCH=1`, 32-token legs (kernel-histograms.txt):

- Arm B (`MLX_OMARCHY_SDPA_ONEDISP=1`): **1,512 × kernel=664**
  (`SdpaDecodeOnedispBF16Hd128`, gx=32) — one dispatch per layer per
  decode-shaped call.
- Arm A (default): 0 × kernel=664; 1,440 × kernel=804
  (`SdpaDecodeOnlineRopeSg32BF16Hd128G13C`).

## Result 3: identical greedy output

Arm A and arm B produced the same 32 greedy token ids
(`ids_sha=727ff80373df9188…` on both `leg-*.err`).

## Result 4: it is a structural regression, not a speedup

The opt-in's dispatch bookkeeping per layer-token:

| route | dispatches per layer-token | kernels |
|---|---|---|
| default (A) | **1** | `SdpaDecodeOnlineRopeSg32…G13C` (rope folded into attention) |
| onedisp (B) | **3** | `SdpaDecodeOnedisp` ×1 + `FastRopeNormAppleBF16W128` ×2 |

Opting in defers the `online_rope` fold (by design, #1897), so rope falls back
to two standalone `FastRopeNorm` dispatches while the attention call becomes
one dispatch. Total per-decode-step dispatches: 13,053 (B) vs 10,173 (A).

Timing on the untraced pair (`leg-*.ndjson`, per-token `t1-t0` medians):
A **9.825 ms/tok** vs B **25.8 ms/tok** on a single clean pair — consistent
with +2,880 extra dispatches; direction is structural, magnitude should be
treated as indicative only.

## Verdict

`MLX_OMARCHY_SDPA_ONEDISP` now works as designed on real Qwen3-4B decode at
current main — the silent veto that motivated the debug flag was the
fold-consumption fixed by #1897, not a gate clause. On G13C the default
route carries the rope fold and wins on dispatch count; the flag stays a
measurement tool, not a speedup. The kernel patch adds an `engaged` line to
`MLX_OMARCHY_SDPA_ONEDISP_DEBUG` (once per process, first accept) so a future
run can distinguish "kernel fired" from "gate never evaluated" without a
dispatch trace, and documents the fold tradeoff on the opt-in comment.
