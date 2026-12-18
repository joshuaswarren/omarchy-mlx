# G18G (M6) decode: per-kernel attribution via opt-in submission timestamps

**Lane:** w7Y · **Date:** 2026-12-18 · **Host:** m6 lab host, Apple M6 (G18G B1)
**Driver:** PR #97 head code (`5be91cdb6`, cap-256 `libvulkan_asahi.so`, ICD `~/scratch/w7y-b256/icd/icd-b256.json`)
**Kernel:** `7.3.0-m6-union+` (#1 SMP PREEMPT_DYNAMIC Sat Dec 5 17:38:27 CST 2026)
**Wheel:** `mlx_omarchy 0.32.4.dev202612011702+diag.fa7101c` (diag build, `~/scratch/w9c-dt-dtc/venv`)
**Model:** mlx-community Qwen3-4B-Instruct-2507-4bit · greedy · ctx 512 and 2048
**Artifacts (m6):** `~/scratch/w7Y-g18g-prof/{prof-full,prof-2048,prof-optin}.ndjson`, `win-*.jsonl`, `table-full.json`, vkbw `results/m6-b256-run1.csv`

## 1. Per-dispatch GPU timestamps are unblocked on this kernel

`kBoardsWithoutSubmissionTimestamps` carries `G18G` (device.cpp) because an
older kernel/firmware refused timestamp-bearing submits (#526: `-EINVAL`
surfaced as `VK_ERROR_DEVICE_LOST`). On the Dec-5 m6-union kernel the refusal
does not reproduce: `MLX_OMARCHY_SUBMIT_TIMESTAMPS=1` gives clean
per-dispatch timestamp streams:

- 16-token probe, stock 7.3.0-6 ICD: **7,703 d-records**, no device-lost
- 80-token run, cap-256 head ICD: **26,351 d-records**, no device-lost
- 48-token ctx2048 run: **15,991 d-records**, no device-lost

The blocklist entry is stale for this kernel. `MLX_OMARCHY_SUBMIT_TIMESTAMPS=1`
is an explicit opt-in; removing `G18G` from the table is a separate claim that
wants a device-lost sweep across load states — not made here.

## 2. Decode dispatch census (counts are exact, not timing-dependent)

Steady decode, Qwen3-4B-4bit (36 layers), both ctx512 and ctx2048:

| kernel | dispatches/token | per |
|---|---:|---|
| `QmmVecQ4MultiSubgroupBF16R2S8W2Fast3w` | 108 | 3/layer |
| `FastRmsNormAppleBF16` | 72 | 2/layer |
| `QmmVecQ4SwigluBF16R2S8W2Fast` | 36 | 1/layer |
| `SdpaDecodeOnlineRopeSg32BF16Hd128G13C` | 36 | 1/layer |
| `QmmVecQ4WordSubgroupBF16R2S8W2Fast` (lm_head) | 1 | token |
| `GatherDequantNormBF16`, `LogSumExpChunkBF16`, `LogSumExpCombineBF16`, `BinarySimpleBF16`, `ArgReduceChunkBF16`, `ArgReduceCombine` | 6 | token |

**259 dispatches/token exactly** — min = max = median = 259 over the last 40
steady submissions — and **1 submission/token** at cap 256 (barrier batching
packs the whole token into one submit).

## 3. Per-dispatch timing is drain-dominated — caveat quantified

The profiler isolates each dispatch with a timestamp bracket
(`end.barriers = 26,034` vs `dispatches = 26,610`), so `t1-t0` measures
drain+kernel latency, not in-stream kernel cost. Measured floor: every
dispatch family lands at ~1.4–1.9 ms/dispatch isolated — including kernels
whose real cost is microseconds. Consequences:

- `top_kernels_by_gpu_ms` shares ≈ dispatch-count weights, **not real GPU
  shares**. (An early read of the same table named `SdpaVjpLseF32` at 28%;
  that is a mislabel — the analyzer names by `--compute-h` enum while the
  wheel emits its own `kn` list; regrouping on `kn` shows `SdpaVjpLseF32`
  has **zero** dispatches in steady decode.)
- Only `QmmVecQ4WordSubgroupBF16R2S8W2Fast` (lm_head) sits clearly above the
  drain floor: **p50 4.33 ms/dispatch isolated** — the single largest
  per-call kernel. With `tie_word_embeddings`, the head re-reads the
  151,936 × 2,560 4-bit g64 table: ≈ 194.5 MB packed + 24.3 MB scales/biases
  ≈ **219 MB** (≈ 51 GB/s even at the drain-inflated duration).
- Buffer mode (`MLX_OMARCHY_GPU_PROFILE_DISPATCH=0`) emits no d-records but
  gives real submission spans: `s.dur` median **25.78 ms/token**, matching
  the unprofiled rate (~24.4 ms at 40.9 tok/s) — profiled overhead in buffer
  mode is small; submission busy fraction stays honest.

## 4. ctx2048 changes nothing structurally

Same kernel set, same shares within noise. `SdpaDecodeOnlineRope` per-dispatch
grows 1.54 → 1.65 ms (+7%) for 4× KV — drain floor again masks the true delta,
but there is no regime change at 2K context.

## 5. Achievable stream bandwidth (vkbw, cap-256 driver)

| dispatches × tile | GB/s |
|---|---:|
| 2 × any | 114–115 |
| 4 × 32–512 | 129–132 |
| 16 × 32–512 | 129–136 |

Ceiling ≈ **136 GB/s**. Bytes actually moved per token (dense model — every
weight read once; `tie_word_embeddings` means there is no separate lm_head
tensor: the tied table inside the file is read exactly once per token, by
the lm_head matmul itself — the decode-time embedding lookup reads one row):

- weights: `model.safetensors` = **2,263,022,417 B ≈ 2.26 GB** (the tied
  output table is included and read once — the lm_head kernel's own 4.33 ms
  at ~51 GB/s is that read, per section 3)
- KV at ctx512: 147.5 KB/position × 512 ≈ 75 MB
- total ≈ **2.34 GB/token** in ~25.0 ms (40.0 tok/s unprofiled) →
  **~93.5 GB/s effective = ~69% of the measured wall.**

## 6. Lever verdict

Decode is **not** bandwidth-saturated — ~31% of token time is non-stream
time. If the weight-streaming QMMs run at the ceiling for their duration,
the residual is ~7.8 ms/token spent on launch/serialization gaps and the
small aux kernels; if they run slower, the headroom is larger still. (An
earlier revision of this receipt claimed ~95–99% saturation from an
incorrect 3.06 GB weight estimate; the measured file is 2.26 GB, which
already includes the tied output table — one basis for both numbers.) The lever
classes, in order:

1. **Dispatch-count reduction** — 252 of 259 dispatches/token are tiny
   per-layer ops (108 QMM + 72 norm + 36 SDPA + 36 swiglu). Norm-into-QMM
   epilogue fusion and smaller-kernel merging attack the ~8 ms residual.
2. **KV access pattern** — at ctx≥2k the SDPA KV stream runs ~34 GB/s
   (section 8), far below stream rate; a real kernel-level lever.
3. **Bytes/token** — KV traffic grows with ctx; CACHED-leaf bindings (bug
   below) could trim TLB pressure on the weight stream.

## 7. Bug filed for the next m6 kernel spin

`DRM_IOCTL_ASAHI_VM_BIND failed: Invalid argument (vm=1, ops=1):
{addr=0x5bfffcc000 range=0x4000 offset=0 handle=5 flags=0x22}` — once per
process at init, stock and head drivers alike. `flags=0x22` = READ|CACHED;
the running kernel predates `75ba30cbbf58` ("add opt-in
DRM_ASAHI_BIND_CACHED user mappings", Dec 7) which added CACHED to the valid
flag mask, so a mesa that sends it (mesa#1631 pair) gets EINVAL. Non-fatal —
driver probes fall back to uncached — but it means **no cached leaf mappings
on m6 until the kernel is respun**.

Signed-off-by: Joshua Warren <816217+joshuaswarren@users.noreply.github.com>

## 8. Context-length cost curve (unprofiled, same rig, cap-256 ICD)

Greedy decode, 64 tokens/round, fresh prompt cache per round, median of
rounds; Qwen3-4B-4bit on the cap-256 head ICD:

| ctx | median decode tok/s | ms/token | Δt vs ctx512 |
|----:|--------------------:|---------:|-------------:|
|  512 | 40.0 (39.0–41.2, 5r) | 25.0 | — |
| 2048 | 35.5 (35.3–36.0, 5r) | 28.2 | +3.2 ms |
| 4096 | 27.0 (26.1–27.5, 4r) | 37.0 | +12.0 ms |
| 8192 | **fails** — see below | — | — |

The slope **steepens** with context: 2.1 µs/position (512→2048) then
4.3 µs/position (2048→4096). KV reads per position are ≈147.5 KB
(36 layers × 8 KV heads × 128 × K+V × BF16); at 4.3 µs/pos the SDPA
decode path streams KV at only **~34 GB/s** — a quarter of the 136 GB/s
ceiling. Two implications:

- Weights dominate at short ctx (~2.5 GB/token vs ~75 MB KV at ctx512) but
  the KV drag grows ~147.5 KB/position: past ~ctx2k the KV stream is the
  lever and it runs far below stream rate. The SDPA decode kernel's KV
  access pattern (not bytes) is the candidate lever at long ctx.
- **ctx8192 is impossible on this path**: `ScaledDotProductAttention`
  dispatch binds 4,294,967,296 B at storage-buffer binding 2 vs
  `maxStorageBufferRange` 2,147,483,632 — the wheel sizes one SDPA
  buffer ∝ ctx² or with a fixed 4 GiB arena that crosses the Vulkan
  limit between ctx4096 and ctx8192. Long-ctx decode needs a tiled or
  multi-binding KV/scores path before it can run at all.

Prefill also degrades with ctx (170 → 110 → 85 tok/s at 512/2048/4096)
— prefill self-attention is O(ctx²), consistent.

Signed-off-by: Joshua Warren <816217+joshuaswarren@users.noreply.github.com>
