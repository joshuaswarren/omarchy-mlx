# Dead ends and verified wins banked from WB #359 (DeeStiz/quench)

Research notes, 2026-12-25. Source: Cross-Pollination Workbook #359 —
a code-verified audit of [DeeStiz/quench](https://github.com/DeeStiz/quench)
(HEAD `99447b5` / v0.3.5), Derek Stiles' native C23 / Metal 4 Apple
Silicon inference engine.

**Every number below is an external receipt.** It was measured on
hardware this repository does not operate (an M5 Max 48 GiB on macOS
27.2.1/27.3, plus two community M1 Max 64 GiB machines on macOS
27.2/27.3.1), by a project with different kernels and a different
driver stack. **Nothing in this file was reproduced on Omarchy
hardware, and no claim in this repository depends on it.** The
offline unit tests in `tests/` verify the ported *contracts and
policies*, not the measurements. Treat every row as a hypothesis with
somebody else's evidence until an Omarchy receipt says otherwise.

## Why bank someone else's dead ends

Quench's author documents losses and unverified chips as candidly as
wins, and the engine overlaps our stack closely enough (tile
qualification, block matmul, MoE decode, KV pooling) that his
negative results are cheap negative results for us: each row below
either saves us a sweep we would otherwise run or warns us about a
trap that only shows up end-to-end. Porting a falsified lever here
would need a *new* mechanism, not a retry of this one.

## Dead ends (do not port without a new mechanism)

| Lever | Quench's measured result (WB #359) | Policy for this repo |
|---|---|---|
| **Error-interval K-slice reordering** (reorder K-slice accumulation with per-interval error screening to skip repair) | All 315.1M Q4 values (100%) and 93.7% of Q8 values (132.7M / 141.6M) triggered repair anyway; decode got **-29.2% to -48.9% slower**. The screening pass costs more than it saves on both quantizations. | Do not implement. Any future "skip the repair pass" idea must first show, offline, that its screening predicate fires on a *minority* of values for the quantization it targets; Q4 fires on 100% of values, so the shape of the idea is falsified, not just the tuning. |
| **Chunkwise WY Gated DeltaNet with C=64** (fused chunkwise state update) | Ran 1.05-1.09x *faster in isolation*, then lost end-to-end: total 420 -> 438 ms, TTFT 1,274 -> 1,326 ms. Cause: 48 MiB/layer of intermediate DRAM traffic evicted the 48 MiB SLC. | Do not implement chunkwise GDN state expansion without a per-layer SLC-residency budget in the same design review. A kernel-level win that adds 48 MiB/layer of DRAM traffic is an end-to-end loss at this cache size. G13C/G14C parts carry smaller SLCs, so the same trap is *more* likely here, not less. |
| **Compact unique-expert MoE dispatch (4-dispatch dedup) at R<=8** | 0.73-0.93x (slower) cold-SLC at R=2..8: M5 Max L2/SLC already deduplicates repeated experts, so the explicit dedup re-reads what the cache already collapsed. Only won (-13%) at R=16. | Do not implement expert dedup for router depths R<=8. If we ever try it, gate it on measured R>=16 behavior and compare against the SLC-dedup baseline, not against a no-cache model of expert reuse. |
| **`MTL4PipelineDataSetSerializer` disk archive of compute-only serializers** | Returns `NO` with `error == nil` on macOS 27.3 — silent, unrecoverable, no diagnostic. | Do not build pipeline-archive caching on this API for compute-only pipelines. If we ever cache compiled pipeline state, it must be via a path that distinguishes "unsupported" from "failed" — this one does not. |

## Verified wins (ported as contracts in this change; kernels not ported)

| Lever | Quench's measured result (WB #359) | What this repo banks |
|---|---|---|
| **Startup poisoned-buffer tile qualification** (3 tiers, `0xff` sentinels, exact integer/half matches) | Caught a real silent-corruption/fallback path (wrong tokens at `--chunk 5`, nonfinite logits at `--chunk 9` on M1 Max); 128/128 exact-match cases after switching tiers. | `_omarchy_tile_qualification.py` — the full selection/cache/report contract, verified offline against a CPU emulator. |
| **Direct 8x8 block kernels replacing emulated 16x32 tiles** | 217,636 B / 128 regs / 2,928 B spill -> 6,638 B / 100 regs / **0 spill** (M1-M5); M1 Max 32-core prefill 10.04 s -> 0.98 s (512 tok) and 23.72 s -> 3.03 s (2,048 tok). | `_omarchy_tile_block_policy.py` — zero-spill envelope and fallback rules for the M1-M4 family, with the cliff constants pinned in tests. |
| **Fused `pool_normalize_bank`** (32-lane xor-8 pooling, banked storage) | 0 / 131,072 BF16 bit diffs; -81.25 MiB at 131K context (89.375 MiB with MTP); dispatches 20 -> 10. | `_omarchy_pool_normalize_bank.py` — bit-exact offline reference layouts, parity checker, dispatch and memory accounting. |
| **Depth-2 MTP residual correction + parallel down** (automatic `rows-mtp`) | +3.6% to +7.4% decode on 256-ID code/reasoning; +4.5% on identical-output pairs across 32 wider workloads. | `_omarchy_mtp_residual.py` — margin-gated correction with identical-output parity and A/B alternation determinism contracts. |

## Explicitly out of scope here

- The **ANE decode-offload** receipt (8-row Qwen4/DFlash2 decode
  3.7-6.9x slower on ANE than Metal 4; 20-fractional-bit precision
  cliff) belongs to `joshuaswarren/omarchy-ane`, not this repo — it
  is not banked in this file.
- The **tuning/autotune** design (8-weight-buffer rotation,
  thermal-gated saves) is Coreglass/RSI-1 scope per the WB #359
  transfer plan.
- Anything **Darkhorse / metal2vk** is out of scope for this change
  entirely.

## Honesty checklist for future ports of these rows

1. Name the WB #359 receipt in the PR; never imply an Omarchy
   measurement that does not exist.
2. Keep the ported *contract* unit-tested offline (this change's
   pattern) before any hardware work.
3. First live run of any ported lever goes through a receipt file
   with the usual fields (source commit, chip, OS, exact command,
   numbers) — no exceptions, per `AGENTS.md`.
