# SDPA composed paths: refuse unbindable score matrices before allocating

CloudRift Wave-3 (RTX 5090) flagged `mlx_vulkan` SDPA at sequence lengths
>=64k: `native crash rc=-11` inside the compiled executor where seq=16384
produced a clean `ValueError`. Sweep data
(`~/scratch/cloudrift-grant/results-wave3-rtx5090/sweep-all.json` on the
bench host) brackets the failure identically across all probed families
(gqa kv1/kv4/kv8, mla ckv512):

| seq | fp32 score bytes | observed |
|---|---|---|
| <=4096 | <=0.5 GiB | correct |
| 16384 | 8 GiB | `ValueError: compute dispatch binds 8589934592 bytes ... maxStorageBufferRange` |
| >=65536 | >=128 GiB | **SIGSEGV (rc=-11)** |

## Root cause

The composed SDPA paths materialize the whole `B*H*Q*K` score matrix and
bind it as one storage-buffer range. Past `maxStorageBufferRange` the
encoder refuses the dispatch — but the score buffer is allocated first.
At seq=16384 the 8 GiB fp32 score alloc succeeds, then the encoder's
binding check produces the catchable `invalid_argument`. At seq>=64k the
128 GiB `vkAllocateMemory`/`vkMapMemory` request itself never returns a
catchable result on the proprietary NVIDIA stack: the process dies inside
the driver call. Same shape on B60 (Intel ANV): `vkAllocateMemory`
returns `VK_ERROR_OUT_OF_DEVICE_MEMORY` and the allocator throws —
clean error, no crash. The defect is platform-dependent behavior of an
allocation the code should never request.

Fix: `ScaledDotProductAttention::eval_gpu` computes the materialized
score size against `caps.max_storage_buffer_range` before allocating, in
both composed branches (f16/bf16 `BF16_FAST` and the generic f32 route)
and in the VJP score rebuild (S/dP/P). Throws `std::invalid_argument`
naming the byte count — the same error class the encoder produces.

The chunked arm gets the same bound (wB4 review, #1941): the chunk cap
was a fixed 1 GiB (or the env knob) with no intersection against the
device's binding limit, and the 64-row floor meant the smallest tile —
`batch*heads*k_len*4*64` bytes — could exceed `maxStorageBufferRange`
and bind an undispatchable buffer. The effective cap is now
`min(cap, max_storage_buffer_range)`, and the route refuses when the
minimum tile cannot fit, naming both byte counts. The minimum prices
`min(64, q_len)` rows — a query shorter than one tile binds a
`denom*q_len` plane, not the 64-row worst case (wB4 follow-up).

## Repro shape (wave-3, exact)

`F.scaled_dot_product_attention(q=(1,8,S,64), k=v=(1,1,S,64), f32,
enable_gqa=True)`, S=65536:

- elements = 8*65536*65536 = 2^35; bytes = 137438953472 (128 GiB)
- q/k/v inputs total 160 MiB — the crash is the score alloc, not inputs

## Test

`omarchy_sdpa_prefill_flash_tests` case "fp32 prefill refuses an
unbindable score matrix before allocating": runs the exact repro shape,
asserts a catchable refusal naming
`materializes a 137438953472-byte score matrix`, and verifies the stream
keeps working. The byte-count phrasing discriminates the pre-allocation
guard from both the allocator's OOM text (`request=137438953472`) and the
encoder's post-alloc binding refusal (`binds 137438953472 bytes`).

## Amended contract tests

Two tests in the file predated routes that now serve their shapes
without ever materializing a score buffer:

- `big causal bf16 keeps the named storage-binding refusal`: its
  8 x 16384^2 causal shape is `causal_fast` (k_len >= q_len), so on
  coopmat devices the chunked route serves it — the call completes and
  no refusal exists to keep. Now uses q_len=20480 over k_len=16384:
  causal with k_len < q_len cannot join the chunked route, so the
  materializing branch — the only path that can produce this refusal —
  is reached on every device. Asserted literal moves to the new bf16
  score size, 5368709120 bytes, same f32 discriminator (10737418240).
- `chunked composed causal prefill is bit-identical to the whole pass`:
  the causal flash twins sit ahead of the composed route and served
  both arms in one dispatch on B60, failing the `chunked > whole`
  engagement check (`1 > 1`). `MLX_OMARCHY_SDPA_CAUSAL_FLASH=0` keeps
  the comparison inside the composed family; the bit-identity
  assertion is unchanged.

## Provenance

- **Source commit:** the doctest build ran on the bench worktree's copy
  of this branch; its source files are byte-identical to the pushed
  head `ea4105c8b` on `w80/sdpa-score-binding-guard`, verified by
  sha256 on both sides:
  `overlay/mlx/backend/omarchy/primitives.cpp`
  `fdd1fb94b2583530d446f70f9344485c3808bcd652a15f78041c74faf1d751e2`,
  `overlay/tests/omarchy/test_sdpa_prefill_flash.cpp`
  `aaf7a7bf4ce6261f39102e3fcd0c5b679bac4cbdac78c1b70176d1e301f8b23e`.
- **Kernel:** `7.3.0-2-20261110.1-lab-ARCH` (bench Linux host).
- **Vulkan device:** Intel(R) Arc(TM) Pro B60 Graphics (BMG G21),
  vendorID 0x8086, deviceID 0xe211, discrete GPU; ANV —
  `Intel open-source Mesa driver`, Mesa `26.3.1-arch1.3`, Vulkan
  apiVersion 1.4.363, conformance 1.4.0.0.
  `maxStorageBufferRange` = 4294967295.
- **Dispatch trace** (`MLX_OMARCHY_TRACE_DISPATCH=1`): refusals fire
  before any score-plane dispatch — the short-query leg's binds stop
  at input/alloc sizes (`bind[2] range=16777216` = the bf16 K plane);
  no binding ever approaches the 4294967295 limit on the refused arms.
- **Device reopen:** after the suite the device reopens and evaluates
  cleanly in a fresh process (`mx.sum([1,2,3]) -> 6`); the new fp32
  test additionally asserts the same stream still computes after the
  refusal.
- `omarchy_sdpa_prefill_flash_tests` (full file): **23/23 cases,
  409/409 assertions pass** — including
  `chunked sdpa refuses when the minimum tile cannot bind` (env cap
  131072 below the 8388608-byte minimum tile on an 8-head 128x4096
  bf16 call) and `chunked sdpa prices a short query's smaller first
  tile` (q_len=24: cap 8388608 admits the 6291456-byte tile the old
  denom*64 pricing would have refused as 16777216; cap 4194304 refuses
  naming both byte counts). Pre-amendment the same binary failed the
  two stale tests above on B60 — verified device-specific and
  pre-existing: the square-causal shape completes on the unfixed
  installed wheel, and the chunked engagement failure is a dispatch
  count the guard diff cannot affect.
- New-test detail: the 128 GiB fp32 shape throws
  `std::invalid_argument: [omarchy] ScaledDotProductAttention
  materializes a 137438953472-byte score matrix; this device's
  maxStorageBufferRange is 4294967295 bytes` and the stream keeps
  working afterwards.
- Pre-fix control on the same shape: `VK_ERROR_OUT_OF_DEVICE_MEMORY`
  (request 137438953472) — clean on B60; the SIGSEGV is specific to the
  wave-3 RTX 5090 driver stack, which is why the guard refuses before
  ever requesting the allocation.
- Pre-fix control for the amended causal test: same shape on the
  installed wheel refuses via the encoder (`compute dispatch binds
  5368709120 bytes ... maxStorageBufferRange`); post-fix it refuses via
  the new guard one step earlier. Both messages name the byte count
  the test pins.
- Chunked-arm verification: `CAUSAL_FLASH=0` on a 200x200 GQA causal
  call gives 42 dispatches chunked vs 37 unchunked — engagement is
  real, and the amended test asserts byte-identical output across all
  six shapes.
