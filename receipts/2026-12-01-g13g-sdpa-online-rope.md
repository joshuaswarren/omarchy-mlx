# 2026-12-01: G13G (Apple M1, 13-inch) `MLX_OMARCHY_SDPA_ONLINE_ROPE` default off — issue #1365

## Change

- `sdpa_online_rope_max_keys` (device.h): removed `G13G` from the row it
  shared with `G18G` — the fused online-rope SDPA route defaults off on
  G13G for both HD=128 and HD=256+outgate. `G18G` is unmeasured and
  keeps the route on.
- Explicit overrides still admit it on G13G:
  `MLX_OMARCHY_SDPA_ONLINE_ROPE=1` and
  `MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS` are unchanged.
- Pinned in `test_fused_chain.cpp` ("sdpa online rope default: G13G is
  off").
- `docs/kernel-flags.md`: `SDPA_ONLINE_ROPE` default row updated.

## Why

Issue omarchy-mlx#1365: on G13G, sequential 1-token decode corrupts once
the KV offset passes ~166 — the model emits a wrong token and decode
derails. Bisection (issue comments 7265744686, 7265803483, 7265906218,
7266071712):

- ~15-line plain sequential `model()` reproducer corrupts —
  `generate_step`, stream, defer, async_eval, logprobs and KV reserve
  are not required.
- Absolute KV offset ~166 triggers it; step count, prompt length and
  `max_tokens` do not.
- In-loop logits diverge from clean replay at the same position
  (max|d|=18.6); fed tokens are identical — the forward itself is
  corrupted.
- `MLX_OMARCHY_KV_DIRECT=0` heals — but so does the narrower
  `MLX_OMARCHY_SDPA_ONLINE_ROPE=0`, while `MLX_OMARCHY_ROPE_EPI=0` does
  not. The defect is the fused `sdpa_decode_online_rope.comp` kernel
  (Q/K RMSNorm + half-split RoPE + direct `k_cache` write + attention
  in one dispatch): its direct `k_cache` store loses the write->read
  edge against the same-dispatch attention read on G13G.
- `KV_INPLACE=0`, `KV_HOST_OFFSET=0`, `KV_MASKLESS=0`, `ROTKV_MASKLESS=0`,
  `COMPUTE_BARRIER=1`, `GATED_BARRIERS=0` have no effect — unconditional
  per-dispatch barriers already serialize dispatches, so the missing
  edge is intra-kernel, not inter-dispatch.
- Producer-direct KV windows (`MLX_OMARCHY_KV_DIRECT`) are not
  themselves defective: with `SDPA_ONLINE_ROPE=0` they stay armed and
  decode is healed.

## Environment

- **Hardware:** jwm1, 13-inch MacBook Air-class M1 (`Apple M1 (G13G B1)`,
  T8103), Omarchy Linux.
- **Wheel:** `0.32.4.dev202611271621+aeb462a` (the shipped wheel the
  issue reported on).
- **Model:** Qwen3-4B-Instruct-2507-4bit (hidden 2560, HD=128).
- **Probe kit:** jwm1 `~/scratch/w7W-1365/` (`kv_env.py`, `rope_kernel.py`,
  `kvd_gs.py`); prompt `"git commit -m 'update'\ngit push origin main\n" * 10`,
  47 sequential decode steps, `seq[46]` is the canary (correct = 1887,
  corrupt = 198).

## Evidence

`rope_kernel.py` on jwm1 (gpu-turn serialized):

```
baseline            : 198 [4484, 6238, 198, 13874]
SDPA_ONLINE_ROPE=0: 1887 [4484, 6238, 1887, 198]
ROPE_EPI=0: 198 [4484, 6238, 198, 13874]
SDPA_ONLINE=0: 1887 [4484, 6238, 1887, 198]
```

`kv_env.py` (earlier, same harness):

```
baseline       : 198 [4484, 6238, 198, 13874]
KV_DIRECT=0: 1887 [4484, 6238, 1887, 198]
KV_INPLACE=0 / KV_HOST_OFFSET=0 / KV_MASKLESS=0 / ROTKV_MASKLESS=0: 198
```

`kvd_gs.py` — the real `generate_step` path under `KV_DIRECT=0`:

```
baseline: seq[46]=198 tail=[4484, 6238, 198, 13874]
KV_DIRECT=0: seq[46]=1887 tail=[4484, 6238, 1887, 198]
```

## Scope

Mitigation only: the fused route defaults off on the measured broken
part. The intra-kernel ordering fix in `sdpa_decode_online_rope.comp`
(store->read edge between the direct `k_cache` write and the attention
walk) stays open on #1365; the G18G row is unmeasured and unchanged.
