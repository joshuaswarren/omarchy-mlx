# Apple M6 G18G lm_head GEMV is at the memory rate; the "~52 GB/s plateau" is a per-eval fixed cost

Date: 2026-12-17 (UTC). Hardware: Apple M6 Mac mini, internal GPU `Apple M6 (G18G B1)`,
packaged Honeykrisp ICD (the Vulkan loader was held to that one ICD for every run),
kernel `7.3.0-m6-union+`. Wheel: release build of `origin/main` at `47ffc6d7f5`
(`mlx_omarchy-0.32.4.dev202612170448+47ffc6d7f5`, sha256 `5747da01…e768`), mlx-lm 0.31.3.
No kernel, driver or source change. Every GPU run went through the lab's GPU queue.

## Question

The G18G decode profile receipt in #2519 named the lm_head GEMV (M=1, K=4096, N=151936,
affine q4 g64, bf16) as a ~52 GB/s plateau costing 15-17% of every decode token, and put
~+9% decode on the table if it reached 100 GB/s. This receipt checks that premise before any
kernel work.

## 1. Every existing lm_head route is bit-identical and equally fast on G18G

`lmhead_probe.py`, one fresh process per arm, 100 timed calls after 20 warm-up calls,
random weights quantized with `mx.quantize` (seed 7). Kernel and grid read from
`MLX_OMARCHY_TRACE_DISPATCH` on a separate traced call. Two passes, forward then reverse.

| Env | Kernel (enum at 47ffc6d7f5) | gx | median ms, pass 1 / 2 | logits sha256_16 |
|---|---|---|---|---|
| (none) - the G18G default | QmmVecQ4WordSubgroupBF16R2S8W2Fast (799) | 9496 | 6.040 / 5.697 | 9671ea1171af64a1 |
| `MLX_OMARCHY_LM_R2S32=1` | QmmVecQ4WordSubgroupBF16R2S32W2FastB1 (821) | 2374 | 5.758 / 5.756 | 9671ea1171af64a1 |
| `MLX_OMARCHY_LM_R2S32=1 MLX_OMARCHY_LM_B1=0` | QmmVecQ4WordSubgroupBF16R2S32W2Fast (809) | 2374 | 6.071 / 5.667 | 9671ea1171af64a1 |
| `MLX_OMARCHY_LM_R2S16=1` | QmmVecQ4WordSubgroupBF16R2S16W2FastMidsbB1 (831) | 4748 | 6.067 / 5.664 | 9671ea1171af64a1 |
| `MLX_OMARCHY_WORD_R2S4=1` | QmmVecQ4WordSubgroupBF16R2S4W2FastB1 (820) | 18992 | 6.000 / 6.025 | 9671ea1171af64a1 |
| `MLX_OMARCHY_WORD_B1=0` (same kernel as default) | 799 | 9496 | 6.049 / 5.660 | 9671ea1171af64a1 |
| `MLX_OMARCHY_G14C_FAST_ONLY=0` (same kernel as default) | 799 | 9496 | 6.068 / 6.066 | 9671ea1171af64a1 |

All five kernels produce the same bf16 logits. The default kernel's own spread across
repeats (5.66-6.07 ms) covers every other arm, so no route default flip is available on G18G.
Raw rows: `route-sweep.jsonl`.

The bytes the kernel must read are 350.1 MB (311.2 MB packed weights + bf16 scales and biases),
not the 311 MB used in #2519, so the probe-level rate is 58-62 GB/s, matching the review note on
that PR.

## 2. The time is a fixed cost plus a near-roofline stream

`lmhead_diag.py`: the default route at K=4096 for growing N, then the full head split into 8
row-slice calls inside one eval, then a plain `mx.sum` read for scale. Median of 60 calls.

| Work | Bytes | Median ms | Bytes / time |
|---|---|---|---|
| GEMV N=12288 | 28.3 MB | 3.789 | 7.5 GB/s |
| GEMV N=24576 | 56.6 MB | 3.547 | 16.0 GB/s |
| GEMV N=49152 | 113.2 MB | 3.936 | 28.8 GB/s |
| GEMV N=98304 | 226.5 MB | 4.708 | 48.1 GB/s |
| GEMV N=151936 | 350.1 MB | 5.664 | 61.8 GB/s |
| same head as 8 calls in one eval | 350.1 MB | 5.688 | 61.5 GB/s |

A 28 MB GEMV costs almost as much as a 113 MB one: each call carries a fixed ~3.3-3.5 ms. The
marginal cost between the larger sizes is 1.72 ms for 237 MB (N=49152 to 151936) and 0.95 ms
for 124 MB (98304 to 151936), i.e. the GEMV streams at about 130-140 GB/s, the same rate #2519
measured for the rest of the decode token. Eight calls in one eval cost the same as one, so the
fixed cost is paid per eval, not per dispatch. Raw rows: `bandwidth-vs-n.jsonl`.

## 3. Where the fixed cost comes from

`eval_latency.py` and `barrier_cost.py` on 4-element float32 arrays (median of 200 and 100
evals; dispatch counts from `MLX_OMARCHY_TRACE_DISPATCH`, `dispatch-counts.jsonl`):

| Graph in one eval | Dispatches | Median ms |
|---|---|---|
| one op | 1 | 3.37 (3.40 on a second run) |
| 100 x (mul, add), dependent | 200 | 6.86 (7.27 on a second run) |
| 400 x (mul, add), dependent | 800 | 19.53 |
| 100 independent (mul, add) pairs | 200 | 7.48 |

- One eval round trip costs ~3.4 ms on this board however little it does.
- Each further dispatch costs 17-20 us, and independent dispatches cost the same as dependent
  ones (7.48 vs 7.27 ms for 200), so this is per-dispatch launch or encode cost, not barrier or
  drain time between dependent kernels.

## 4. What this means for decode

Qwen3-8B-4bit has the same lm_head shape (hidden 4096, vocab 151936, q4 g64, untied). On this
wheel it decodes at 25.85 tok/s (38.7 ms per token, 64 greedy tokens,
`MLX_OMARCHY_DEFER_TOKENS=0`, ids `23e27240da41aaa5`) with 187 dispatches per token (the
difference between traced 8- and 16-token runs).

- In decode the lm_head is one dispatch inside the token's single submit, so it pays the
  stream, not the per-eval fixed cost: about 350 MB at ~135 GB/s = ~2.6 ms, ~6.7% of the token,
  not 15-17%.
- A perfect lm_head kernel at 150 GB/s would save about 0.3 ms (<1%), below the standing +2.0%
  default-on bar. No lm_head kernel change is proposed.
- The 187 dispatches per token at 17-20 us each are 3.2-3.7 ms (8-10% of the token), larger
  than anything left in the lm_head. Section 5 shows this cost is GPU-side launch latency, so
  decode pays it on its critical path.

## 5. The per-dispatch cost is launch latency, not host work and not barriers

`dispatch_split.py` (`host-vs-wait.jsonl`): `mx.async_eval` return time (graph build, encode,
submit) vs the wait that follows, with process CPU time for each:

| Graph | Host ms | Wait ms | CPU during wait ms |
|---|---|---|---|
| 1 tiny dispatch | 0.004 | 3.04 | 0.02 |
| 200 independent tiny dispatches | 0.25 | 6.51 | 0.37 |
| 400 independent tiny dispatches | 0.53 | 11.11 | 0.73 |
| one 64 MB elementwise op | 0.008 | 5.10 | 0.02 |
| the 64 MB op + 200 tiny dispatches | 0.27 | 8.45 | 0.39 |

Host encode is ~1.3 us per dispatch. The 17-20 us per dispatch is spent while no host thread
is busy, so it is on the GPU/driver side, and 200 tiny dispatches after a long kernel add the
same 3.35 ms as on their own: they do not hide behind real work.

Barriers do not explain it. The trace counters (`mlx_omarchy_trace_snapshot`,
`launch-vs-barrier.jsonl`): 200 dependent dispatches emit 200 compute-scoped barriers and 1
full barrier and take 6.53 ms; 200 independent dispatches emit 1 + 1 (199 skipped) and take
6.67 ms. Compute-scoped barriers cost nothing measurable on this board. Full barriers are
expensive: with `MLX_OMARCHY_GATED_BARRIERS=0` (a full barrier per dispatch) the same 200
dispatches take 124.7-129.3 ms, ~0.6 ms per full barrier (`barrier-arms.jsonl`).

Decode per token (`decode-counters.jsonl`, tokens 8-24 of a greedy mlx-lm run): 1 submission,
0 copies, 0 fills, 187 dispatches, 187 compute-scoped barriers, 1 full barrier. The dispatch
mix (`decode-kernel-census.tsv`) is already about 5 fused dispatches per layer over 36 layers
(2 ResNorm GEMVs, 1 fused QKV, 1 SDPA with RoPE, 1 SwiGLU GEMV) plus 7 for the embedding,
lm_head and mlx-lm's logprob/argmax tail.

So on G18G each token pays ~3.2 ms of dispatch launch latency (187 x ~17 us) and one full
barrier (at most ~0.6 ms). The first is in the dispatch path below this repository (Honeykrisp
driver or GPU firmware), since host encode is cheap and barriers are not the cost; the decode
graph leaves little to fuse short of cross-layer kernels. The second is at most ~1.5% of the
token, under the +2.0% bar on its own.

## What would re-open lm_head kernel work

A decode measurement on this board showing the lm_head GEMV itself above ~4 ms per token, or a
board where the N sweep above shows a marginal rate well below the rest of decode.

## What the next step needs

The ~17 us launch latency per dispatch on G18G is the largest fixed cost per decode token
measured here. Attributing it needs the driver side: whether the Honeykrisp compute launch
path adds a cache flush or a firmware round trip per dispatch, and how the same 200-dispatch
probe (`indep_counters.py`) compares on other Apple GPUs running the same ICD.

## Files

- `lmhead_probe.py` - single-shape GEMV timing and logits digest
- `lmhead_diag.py` - GB/s vs N, split head, read rate
- `eval_latency.py`, `barrier_cost.py` - eval round trip and per-dispatch cost
- `dispatch_split.py` - host encode vs GPU wait
- `decode_counters.py`, `indep_counters.py` - trace counters per decode token and per graph
- `route-sweep.jsonl`, `bandwidth-vs-n.jsonl`, `eval-latency.jsonl`, `dispatch-cost.jsonl`,
  `dispatch-counts.jsonl`, `host-vs-wait.jsonl`, `barrier-arms.jsonl`, `decode-counters.jsonl`,
  `launch-vs-barrier.jsonl`, `decode-kernel-census.tsv` - raw rows
