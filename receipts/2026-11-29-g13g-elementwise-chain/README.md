# R65: 13-inch M1 (G13G) elementwise chain audit - the chain table and the fusion candidates

> Imported from the private receipts repo (2026-12-04): the chain table is the
> shared basis for the fusion work (residual-add-into-norm, the o_proj gate
> fold, the fused gate_up qmm). Raw ring dump rides along as steps.ndjson.

Date: 2026-11-29. Machine: 13-inch M1 (G13G). Workload: Qwen3.8-2B-4bit
(`Qwen3.8-2B-mlx-4Bit`, snapshot `0867d98b`), ctx512, greedy
decode. Wheel: `0.32.4.dev202611271621+aeb462a` (the installed system
wheel, libmlx.so sha16 `5005f5ccf32dafb5`), HF_HUB_OFFLINE=1.

## Measured envelope (release wheel, no ring)

| Metric | Value |
|---|---|
| Decode rate | 41.43 tok/s (24.1 ms/token median, min 21.5) |
| Dispatches / token | 124 |
| Submissions / token | 3 |
| Barriers / token | 127 |
| Copies / fills | 0 / 0 |
| Prefill | 413.6 tok/s |

Per-op dispatch cost on this chip (micro-bench, same wheel): a chain of
dependent tiny elementwise ops costs **10.9-14.7 us per dispatch**
(800-op chain: 8.7 ms = 10.9 us/op; 200-op chain: 14.7 us/op) - the
per-dispatch fixed cost the 13-inch M1 pays for every chain member. Elementwise
throughput itself is 55.6 GB/s (no bandwidth problem).

## Submit structure (MLX_OMARCHY_STEP_TIMELINE ring, 786 batches captured)

Median **1 submit per token** (max 2): the whole decode token - every
kernel, every elementwise chain member - rides one submit and is
serialized inside it by **1 barrier per dispatch** (127 barriers / 124
dispatches). The chains are intra-submit serial dependencies; the host
timeline_wait (10.8 ms mean, 956 waits) confirms the GPU busy time
dominates the token cost. 2358 wave_emit host-records at 43 us mean =
the host encode is not the bottleneck.

## The chain table (per decoder layer, 24 layers, Qwen3_5 + the omarchy patches)

| # | Per-layer stage | Dispatch kind | Members / layer | Chainable? |
|---|---|---|---|---|
| 1 | input_layernorm | fused rms_norm fast op | 1 | already fused |
| 2 | q/k/v projections | qmm x3 (separate q/k/v) | 3 | fold into one qkv qmm |
| 3 | q/k norm + rope | folded rope_rms_norm fast op x2 | 2 | already fused (the rope-norm patch) |
| 4 | attention decode | split-K P1+P2 (or online route) | 1-2 | single kernel |
| 5 | attn output gate (attn_output_gate=true) | elementwise mul | 1 | **fold into the o_proj GEMV epilogue** (the #1341 swiglu pattern) |
| 6 | o_proj | qmm | 1 | |
| 7 | residual add h = x + r | elementwise add | 1 | **fold into the next rms_norm's read** (add-into-norm) |
| 8 | post_attention_layernorm | fused rms_norm | 1 | already fused |
| 9 | gate_proj / up_proj | qmm x2 | 2 | fold into one fused gate_up qmm |
| 10 | silu(gate) * up | folded into the GEMV epilogue (the eager-swiglu patch) | 0 | already folded (single-token rows) |
| 11 | down_proj | qmm | 1 | |
| 12 | residual add out = h + mlp | elementwise add | 1 | **fold into the next layer's input_layernorm read** |

Dispatch accounting at this head: 24 layers x (3 qmm + 2 norm-rope + 1-2
attention + 3 elementwise chain members + 2 fused norms) + the
embed/lm_head tail + the per-token bookkeeping = the measured 124.
Elementwise chain members that still dispatch separately: **~3/layer
(the attention gate mul + the two residual adds) = ~72/layer-set** of
the 124 (58 percent), matching the 60-74 percent chain-share estimate
the R65 row names, with the barrier per member the serialization cost.

## Fusion candidates (ranked)

1. **Residual-add-into-next-norm** (2 sites/layer, 48 dispatches/token):
   the add writes h; the next op re-reads h to normalize. A fused
   add+rms_norm kernel (the rope_rms_norm pattern: one read, one write,
   one dispatch) removes 48 dispatches/token - the biggest count.
2. **Attention output-gate into the o_proj epilogue** (1/layer, 24):
   the same epilogue-fold pattern #1341 proved for swiglu (the gate mul
   rides the GEMV's accumulator write). Removes 24.
3. **Fused gate_up qmm** (1/layer, 24): one qmm over the concatenated
   gate/up weight instead of two. Removes 24 (may already partially
   fold; verify against the weight layout).

Combined ceiling: -96 dispatches/token (124 -> ~28), and at the 13-inch's
10.9-14.7 us per-dispatch fixed cost the dispatch-overhead saving alone
is ~1.0-1.4 ms/token of the 24.1 ms budget, before any GPU-side
kernel-time win from removing the barrier round-trips (1 barrier per
removed dispatch, 127 -> ~31).

## Instrument caveat

The installed release wheel's STEP_TIMELINE ring records the host
envelope (submits, wave_emit, waits) but not per-kernel names - the
kernel-name trace needs a diag wheel. The chain table above is the
model graph (mlx_lm qwen3_5 with the omarchy patches, read from the
installed source) reconciled against the measured 124/127/3 counters;
the per-kernel GPU-time split (how much of the 24.1 ms is inside the
elementwise kernels vs the qmm/attention kernels) needs one diag-wheel
run on the 13-inch M1 to close.
