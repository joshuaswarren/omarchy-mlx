# RX 9070 / RX 7600 flash schedule: policy match, not a GPU re-measure

This lane has no RX 9070 or RX 7600. No omarchy tok/s are claimed.

Upstream reference is tinygrad#19921 at `22a9e792`, measured by that PR on a 9070 XT (Muse-Glimmer-1.5-30B-UD-IQ3_XXS, tok/s):

| shape | master | PR |
|---|---:|---:|
| prefill (4096, 64) | 298.34 | 1612.86 |
| decode (4096, 64) | 9.07 | 36.43 |
| shard=2 prefill (4096, 64) | 278.10 | 1610.33 |
| shard=2 decode (4096, 64) | 10.02 | 54.39 |

Those numbers are not reproduced here. The port is the admission policy that made them possible, expressed for the Vulkan scheduler:

- GQA groups 1..16 stay on the fast decode path when the head is a 64-wide multiple and the KV length is 64-aligned. Group 17 is refused.
- Causal prefill with a sliding window of at most 65536 stays on the fast kernel and receives the window and ring. A larger window leaves that path.
- On RDNA4 (GFX1201 / RX 9070) a window does not disable the head-split tile. Relative attention still does. A short head and a query of at least 512 with no window uses the wide tile.
- On RDNA3 (NAVI33 / RX 7600) a GQA-8 wave count does not take the 4-wide KV tile. A small head with no window does.
- IQ3_S and IQ2_S join the RDNA3 fast quant set. The AMD dequant kernels are not copied.
- A ring cache reuses a prefix only while the cached tail still covers the window. A window of at most 65536 keeps the 256-token prefill chunk.

The live decode dispatch in `ScaledDotProductAttention::eval_gpu` now calls `rdna_decode_fast_admitted` before `sdpa_g13c_fast_default_part`, `sdpa_g14c_hd256_fast_default_part`, and `sdpa_native_rope_hd256_part`. Group 17 and a window above 65536 leave those kernels. ctx=1341 on RX 9070 stays admitted: the shipping kernel already serves that unaligned length, and the gate probes the next 64-wide length only for the route check.

A prefix longer than the cached length is not reused.

Local check: `g++ -std=c++20 -Wall -Wextra -Werror` built `overlay/tests/omarchy/test_rdna_fa_select.cpp` and the binary returned 0. That is a schedule test, not a device benchmark. No token-level GPU parity was measured on this lane.
