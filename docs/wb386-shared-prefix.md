# WB #386: single-read shared-prefix decode

The Vulkan backend ports the eight-agent matrix tile from
[Hemant's `llama.blood` `attn_prefix.metal`](https://github.com/Heman10x-NGU/llama.blood/blob/7b631963649440ad8382ad71b7a0b7a385910938/src/kernels/attn_prefix.metal)
to `VK_KHR_cooperative_matrix` 8×8×8. Use
`mx.fast.scaled_dot_product_attention_two_segment(q, prefix_k, prefix_v, tail_k, tail_v, scale)`
with prefix batch **1** and query/private-tail batch **8** or **16**. The API
broadcasts the prefix as a view. Set `MLX_OMARCHY_SDPA_SHARED_PREFIX=1` to opt in.
The initial shapes are `(head width, Q heads per KV head) = (64,4), (128,3),
(128,4)` with FP16 or BF16 inputs and FP32 matrix products and accumulation.
The route requires native FP32 8×8×8 cooperative matrices and 32-lane subgroups.
Other layouts, disabled routes and unsupported devices keep the ordinary
attention fallback. It does not change how a serving scheduler groups agents.

Each `(eight agents, KV head, 64 prefix tokens)` workgroup stages K and V once
for all `8 × R` query rows. Every tile has eight active agent rows and stores
partials directly in agent/head order. Sixteen agents launch two adjacent
workgroups per head/block against identical prefix addresses, permitting L2
reuse without assuming that a driver guarantees it. The private tails run in
one batched split-K pass without mixing agents; the existing split-K merge
combines the prefix and tail maxima, sums and weighted values. A prefix-only
step skips the tail pass. The last incomplete prefix tile is bounded by the
logical prefix length, not the backing cache's capacity.

## Verification and throughput

GitHub's software Vulkan job covers the broadcast contract and fallback
against a float64 per-agent oracle. It cannot validate actual 8×8 matrix
execution on devices that do not advertise it. On a qualifying Vulkan runner,
use the existing `omarchy_sdpa_split_tests` target:

```sh
WB386_REQUIRE_COOPMAT=1 .work/build/tests/omarchy/omarchy_sdpa_split_tests \
  --test-case='multi-agent shared prefix:*'
MLX_OMARCHY_SDPA_SHARED_PREFIX=1 WB386_BENCH=1 \
  .work/build/tests/omarchy/omarchy_sdpa_split_tests \
  --test-case='WB386 shared-prefix throughput*'
```

The benchmark compares with independent two-segment decode calls over the
**same** prefix and private tails, not with concatenated KV buffers emitted
inside the timed loop. It checks numerical parity and that both arms dispatched
the intended split-K merge, warms both paths, alternates their measurement order,
and reports median wall time and agent rows/s for batch 8 and 16 at 256, 3,072
and 8,192 prefix tokens. These are attention-only measurements; no model-level
speedup or physical DRAM-read count is assumed.

## Upstream license

MIT License

Copyright (c) 2026 Hemant

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
