# 2026-12-30 — G25: VRAM/RAM expert placement for MoE (software legs; heap topology on the 64 GB M1 Max host)

Goal G25: load a 95B MoE on a 64 GB unified-memory machine with hot experts in
VRAM and cold experts in RAM, peak unified-memory usage below 60 GB, no OOM.

**Status: software complete and verified; the hardware acceptance is not met.**
The Apple GPU is not a two-heap device: under Borealis it reports one unified
31.14 GiB heap, so "hot experts in VRAM, cold experts in RAM" cannot occur
there. On the two-heap device present on the host (an Intel Arc Pro B60 eGPU)
the first card leg showed that **evaluation order, not shard order, decides
placement**: without a loader hook the fill ran in parameter-tree order and
placed cold banks into VRAM ahead of hot ones. The loader now evaluates the
dense weights and every hot bank first (verified on the CPU wheel on both
patch series); its card proof is queued behind a preflight that waits for the
card's memory to be free of another lane's resident server. The 95B leg was
not run. No speed claim.

## What changed (branch `cez/g25-moe-expert-placement`)

- `omarchy_mlx/moe_expert_placement.py`: planner (per-layer proportional VRAM
  shares from a router hotness table, hottest first within a share, leftover on
  the globally hottest remaining experts, budget = device-local heap − dense −
  64 MiB headroom − activation reserve; emits `MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES`
  = heap − dense − hot banks − 64 MiB so G27's hybrid budget refuses VRAM to
  everything evaluated after the hot banks). Bank-aware checkpoint discovery
  from safetensors headers only. Standard library.
- `patches/mlx-lm-moe-expert-banks.patch` (0.31.3 and 0.32 variants):
  `BankedQuantizedSwitchLinear` (two `QuantizedSwitchLinear` banks,
  `weight_placement`, `bank_index`); `load_model` detects a banked checkpoint
  from its shard headers, sorts the shard list, and **evaluates every tensor
  that is not a `banks.ram` tensor before anything else**. Unsorted calls
  gather both banks with the other bank's rows masked to slot 0; sorted calls
  re-sort rows bank-major and gather each bank once. No backend change.
- `scripts/moe_expert_stats.py` (router counts from live decode),
  `scripts/moe_expert_banks.py` (`plan` / streaming `materialize` / banked
  `fixture` with a planted router), `scripts/moe_expert_placement_check.py`
  (loads a banked checkpoint under its plan and classifies every tensor's heap
  from the backend's own `[omarchy-weights]` log).
- Pre-existing main break fixed on the way: the 0.32 patch series stopped
  applying on a pristine 0.32.0 wheel (#3095's hunk 8 context was rewritten by
  #2953, merged after it).
- Comment corrections in `inference_weights.h` and
  `device_local_activations.h` (neither digest-pinned): the 23.66 GiB /
  46.71 GiB heap pair they attribute to the M1 Max is the B60's (below).

## Software checks (this session)

Stock `mlx` 0.32.5 CPU wheel on an x86 dev box; provenance line
`verified=match` printed by every patched run (`evidence/cpu-tests.log`):

```
tests/test_moe_expert_placement.py           26 passed
tests/test_mlx_lm_moe_expert_banks.py         2 passed  (0.31.3 and 0.32.0 series on pristine wheels)
  materialized banks bit-exact vs unbanked at 1, 7, 31, 32 and 200 tokens (both call paths),
  identical greedy decode, the first mx.eval after the loads carries exactly the non-ram
  tensors (as a multiset of sizes), live profile, empty-bank fixtures
tests/test_apply_mlx_lm_patches.py test_apply_mlxlm_series.py test_mlx_lm_moe_mixed_experts.py
tests/test_patch_recount.py test_vram_kv_budget.py test_install_sh_contract.py
                                            126 passed, 1 xfailed, 30 subtests passed
```

One failure in the combined run, `test_stream_generate_rates_survive_deferred_yield`,
is `mlx_provenance.py`'s 5 s `git status --porcelain` timeout on this
`blob:none` worktree (18.2 s when idle); it passes alone (2 passed) and passed
in the earlier combined run. Not touched by this change.

## Hardware (jw16, M1 Max 64 GB laptop, placeholder host)

- Boot `c554f3b6-1c8e-4eff-898e-957d4f617029`, kernel `7.3.0-6-2-egpu-ARCH`,
  MemTotal 62.27 GiB.
- Apple GPU: `Apple M1 Max (G13C C0)`, INTEGRATED_GPU, Borealis
  `Mesa 26.3.0-devel (git-a47a8a6766)`.
- eGPU: `Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)`, DISCRETE_GPU, ANV
  `Mesa 26.3.1-arch1.3`.
- Wheel `mlx_omarchy-0.34.0.dev202612281009+8b19bc7` (main at `8b19bc7`,
  after G27 #3062; `inference_weights.h` and `mlx-io-device.patch` byte-identical
  to this branch, `allocator.cpp`/`primitives.cpp` differ only by #3075's texture
  page uploads — zero diff lines touch the weight fill). `evidence/wheel-SHA256SUMS`.
- `mlx-lm==0.31.3` with this branch's full patch series in a private venv.
- Guard tickets (class=validation) through the idle-guard queue; commands in
  `evidence/ticket-*.tsv` (home paths replaced by `/home/<user>`), harness in
  `evidence/run_leg.sh`.

### Heap topology per ICD (`evidence/vulkaninfo-per-icd.txt`)

| ICD | device | heaps |
|---|---|---|
| `asahi_icd.aarch64.json` (system) | Apple M1 Max, Borealis 26.3.0-devel | **1**: 31.14 GiB, DEVICE_LOCAL \| HOST_VISIBLE |
| `honeykrisp_icd.aarch64.json` (packaged) | Apple M1 Max, Borealis 26.3.0-devel | **1**: 31.14 GiB, DEVICE_LOCAL \| HOST_VISIBLE |
| `intel_icd.json` | Intel Arc Pro B60, ANV 26.3.1 | **3**: 23.66 GiB DEVICE_LOCAL (budget 7.08 GiB), 46.71 GiB sysmem (budget ~26 GiB), 256 MiB DEVICE_LOCAL \| HOST_VISIBLE |
| `lvp_icd.json` | llvmpipe | 1: 62.27 GiB |

The 23.66 GiB / 46.71 GiB pair that `inference_weights.h`,
`device_local_activations.h` and the 2026-12-05 G13C OOM analysis gave to the
M1 Max is the B60's (sizes match to the byte: 25400705024 / 50149982208);
`vulkaninfo` lists the discrete card first. The Apple GPU has no host-only heap,
so `staging_memory_type` finds nothing and the card-memory weight route returns
`UINT32_MAX` there: every Apple-UMA weight is mapped. The 2026-12-05 OOM
(`request=10737418240 active=16119173120`) was the Apple heap capped at
`HK_SYSMEM=28000000000` = 26.08 GiB with 26.1 GiB live.

### Apple leg (`evidence/apple-armA.json`, `leg-apple.log`)

Fixture `fx3`: 12 layers × 128 experts × (4096 → 1216) at 4-bit, 24.08B params,
14.45 GB in 5 shards, 36 hot experts per layer planted, planned against the Apple
GPU's own 31.14 GiB heap (plan reserve 28.19 GB). Series with the first-evaluation
hook. Environment: `MLX_OMARCHY_VRAM_WEIGHTS=<fx3> MLX_OMARCHY_HYBRID_OFFLOAD=1
MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES=28193914880 MLX_OMARCHY_VRAM_WEIGHTS_LOG=1`.

| measure | value |
|---|---|
| load | 4.778 s |
| device-local weight lines | **0**; `device_local_weight_memory` = 0 |
| banks.vram tensors / in heap 0 | 108 / **0** |
| banks.ram tensors / out of heap 0 | 108 / 108 (all mapped) |
| dense tensors / in heap 0 | 278 / 0 |
| decode (32 tokens) | 0.882 tok/s, random-weight model, routed ids finite |
| prefill 512 | 3.61 tok/s, logits finite |
| `mx.get_peak_memory()` | 20.68 GB; `ru_maxrss` 24.51 GB; min MemAvailable 10.23 GB |

An earlier Apple run on a fixture planned against the B60's heap size gave the
same counts (0 device-local lines); it is superseded by this one.

Verdict from the script: FAIL — "placement counts differ from the plan". This
is the expected result for a one-heap device and is the evidence for the
paragraph above: the model loads and runs, and nothing can take VRAM because
there is no VRAM heap to take.

### Card leg, first attempt (`evidence/card-armA.json`, `card-armA.weights.log`, `leg-card.log`)

Fixture `fx2`: 12 layers × 128 experts × (4096 → 1216) at 4-bit, vocab 32768,
23.60B params, 13.47 GB in 4 shards, 24 hot experts per layer planned against
the B60's 23.66 GiB heap (plan reserve 22.35 GB); `MLX_OMARCHY_VRAM_ACTIVATIONS=0`
so general buffers take host-visible sysmem; `VK_DRIVER_FILES=intel_icd.json`.
This attempt ran the series **before** the first-evaluation hook existed, and
the harness read the Apple fixture's plan, so the reserve in force was
20.16 GB (`leg-card.log`) rather than fx2's 22.35 GB.

What the weight log shows (`card-armA.weights.log`, staging lines removed):
185 `placement=device-local heap=0` lines totalling 5,151,689,728 bytes, in
the order 16384, 512, 512, 16187392, 16187392, 258998272, 3735552, 3735552,
59768832, … — the parameter tree's sorted-key order (placement vectors, then
`banks.ram` scales/biases/weight, then `banks.vram`), not the shard order.
Sizes that exist only on `banks.ram` tensors account for 44 of the 185 lines
(30 × 16,187,392 and 14 × 258,998,272 bytes): the fill placed **cold** banks in
VRAM ahead of hot ones. On this wheel `mx.load` returns lazy arrays and the
fill runs at the final `mx.eval(model.parameters())`, so the checkpoint's
shard layout never controlled placement. The load then failed:
`vkAllocateMemory failed: VK_ERROR_OUT_OF_DEVICE_MEMORY (request=268435456
bytes; active=4096 ...)` — the 256 MiB mapped fallback on a card whose VRAM
and GTT another lane's resident `llama-server` holds; the control arm (env
unset) failed the same way (`active=33583104`).

The loader fix (first evaluation of the dense weights and every `banks.vram`
tensor) follows from this log and is verified on the CPU wheel on both series
(`evidence/cpu-tests.log`). Its card proof is queued: ticket `ff17089781dd`
(lane-b60 queue, class=validation, cap 20) is held by `preflight_card.sh`
until that server has exited and the card's heap budgets are at least
5e9 / 12e9 bytes; the harness now asserts the card fixture's own plan and
writes `out-card/armA.json`, `armB.json`, `summary.json` and `leg-card.log`
beside itself when it runs.

### Not run

- The 95B leg. A 95B-class 4-bit fixture needs ~49 GiB resident; the host had
  ~27–30 GiB available (resident serving processes of other lanes), and on the
  Apple GPU the single 31.14 GiB heap cannot hold it at any placement.
- A completed card run on the corrected loader (see the trigger above).

## Not claimed

- Any tok/s or bandwidth difference between VRAM-resident and sysmem-resident
  experts. The decode/prefill numbers above are a random-weight fixture's, for
  the run record only.
- That the Apple GPU has, or can expose, a device-local carveout heap. Both
  Borealis ICDs on this host report one unified heap; `HK_SYSMEM` sizes it.
- A wheel built from this branch. The branch changes no C++ beyond comments; the
  hardware legs ran on main's `8b19bc7` wheel with this branch's mlx-lm series.

## Artifacts

`evidence/` (SHA256SUMS inside, over every file but itself): per-ICD vulkaninfo,
both legs' vulkaninfo, arm JSONs, weight logs (staging lines removed from the
card log), leg logs, tickets, harness, fixture shard digests, wheel digest, CPU
test log. Local home paths are replaced by `/home/<user>`, `$G`, `<worktree>`,
`<venv>`, `<scratch>` and `<repo>`.
