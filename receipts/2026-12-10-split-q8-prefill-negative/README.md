# split-q8 SDPA for prefill-length q_len — closed negative (B60 + G13C)

RSI-1 exploration of the llama.cpp#34246 Intel `xe_fa` pattern: stream
quantized K/V through attention for prefill-length `q_len` by looping the
existing decode split-q8 two-phase kernels over q-row chunks. PR
joshuaswarren/omarchy-mlx#2053 (branch `w7W/q8-prefill-sdpa`, head
`d3469b4e3`) closed unmerged.

## Verdict

Do not route prefill through the chunked split-q8 path. It is correct but
uniformly slower than the existing dequantize+dense fallback on both lab
GPUs at every measured shape. Reusing a decode-tuned kernel over q-chunks
is not the xe_fa win; the upstream pattern needs a purpose-built
single-pass flash kernel over quantized KV.

## Correctness (route verified before timing)

`omarchy_sdpa_split_tests` case "sdpa decode split q8 multi-row chunks
match the float64 reference": 338,959 assertions, 0 failures, on both:

- Apple M1 Max (G13C C0), Borealis driver — default device
- Intel Arc Pro B60 (BMG G21), Mesa anv — dev-only admission via
  `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json
  MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_OMARCHY_FOREIGN_ICD=1`

Note: on this Arch install the BMG-capable ICD is `intel_icd.json`, not
`intel_icd.x86_64.json`; the backend pins the Borealis ICD so the B60 is
invisible to enumeration without the `VK_DRIVER_FILES` override.

## Matched speed A/B

Same build `d3469b4e3`. Before = `MLX_OMARCHY_SDPA_SPLIT_Q8=0` (makes
`q_len_ok` false for `q_len >= 2`, routing to the in-op
dequantize+dense fallback — the pre-PR path). After = default route.
Median of 10 iterations after 3 warmups per side, serialized under the
lab GPU lock. `heads=24 kv_heads=8 keys=2048 width=128` unless noted.

| rows | B60 fallback | B60 split-q8 | M1 Max fallback | M1 Max split-q8 |
|---|---|---|---|---|
| 512  | 5.1 ms  | 6.9 ms (0.74x)  | 7.3 ms  | 17.6 ms (0.41x) |
| 1024 | 8.9 ms  | 13.7 ms (0.65x) | 14.1 ms | 35.2 ms (0.40x) |
| 2048 | 16.3 ms | 26.7 ms (0.61x) | 27.3 ms | 70.2 ms (0.39x) |
| 4096 | 34.2 ms | 54.0 ms (0.63x) | 53.7 ms | 140.1 ms (0.38x) |
| 512 @ keys=8192, heads=32 | 27.8 ms | 40.7 ms (0.68x) | 41.5 ms | 87.7 ms (0.47x) |

Variants tried, all still slower:

- Fold scratch 32 -> 512 MiB (whole q block in one chunk, 2 dispatches,
  one K/V sweep): no recovery — B60 rows=512 regressed to 30.0 ms
  (0.19x), M1 Max unchanged ~0.4x. The kernel loses per row, not per
  sweep or per dispatch.

## Secondary finding (carried forward as next RSI-1 axis)

The B60's ANV dense-SDPA path is erratic: identical work measured
5–941 ms across runs (early runs far slower — clock/pipeline-state
ramping suspected, per-run medians settled by the 3rd process run).
Split-q8 timings on the same card were stable across runs. Root-causing
the dense-path variance is the follow-up axis; if the cliff is
fixable it is a large B60 prefill win.

## Environment

- Host: lab box (M1 Max + Arc Pro B60), Release build
  (`MLX_BUILD_OMARCHY=ON`), source `d3469b4e3`.
- Kernel `7.1.12-2-20261013.18-sep-ARCH`, Mesa 26.3.1-arch1.3 (anv) /
  Mesa 26.3.0-devel Borealis.
- Exact probe: appended TEST_CASE "sdpa split-q8 prefill chunked route
  timing vs dequant fallback" to
  `.work/mlx/tests/omarchy/test_sdpa_split.cpp` in the remote worktree
  (uncommitted; probes stay out of the tree).
  Command per device:
  `flock /tmp/m1-gpu.lock .work/build/tests/omarchy/omarchy_sdpa_split_tests
  -tc="sdpa split-q8 prefill chunked route timing vs dequant fallback" -s`
  (B60 with the env flags above).
