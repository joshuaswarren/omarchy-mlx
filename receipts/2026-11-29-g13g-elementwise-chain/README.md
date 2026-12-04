# R65: 13-inch (G13G, the 13-inch M1) elementwise chain audit — the chain table and the fusion candidates

Date: 2026-11-29. Host: the 13-inch M1 (13-inch M1, G13G). Workload: Qwen3.8-2B-4bit
(``Qwen3.8-2B-mlx-4Bit``, snapshot `0867d98b`), ctx512, greedy
decode. Wheel: `0.32.4.dev202611271621+aeb462a` (the installed system
wheel, libmlx.so sha16 `5005f5ccf32dafb5`), HF_HUB_OFFLINE=1.

## Measured envelope (release wheel, no ring)

| Metric | Value | Source |
|---|---|---|
| Decode rate | 41.43 tok/s (24.1 ms/token median, min 21.5) | decode probe |
| Prefill | 413.6 tok/s | decode probe |
| Submits / token batch | 1.008 (792 submits / 786 batches) | STEP_TIMELINE ring |
| wave_emit / batch | 1 (786/786) | STEP_TIMELINE ring |
| Dispatches / token | NOT MEASURED by this capture | the release ring has no per-kernel events |
| Barriers / token | NOT MEASURED by this capture | the release ring has no barrier events |

Per-op dispatch cost on this chip (micro-bench, same wheel): a chain of
dependent tiny elementwise ops costs **10.9-14.7 us per dispatch**
(800-op chain: 8.7 ms = 10.9 us/op; 200-op chain: 14.7 us/op) - the
per-dispatch fixed cost the 13-inch M1 pays for every chain member. Elementwise
throughput itself is 55.6 GB/s (no bandwidth problem).

## Submit structure (MLX_OMARCHY_STEP_TIMELINE ring, 786 batches captured)

Median **1 submit per token batch** (792 vk_queue_submit over 786
batch_open events = 1.008/batch; one wave_schedule + one wave_emit per
batch): the whole decode token rides one submit. The chains are
intra-submit serial dependencies; the host timeline_wait (10.8 ms mean,
956 waits, p95 46.5 ms) confirms the GPU busy time dominates the token
cost. The ring counts no dispatch or barrier events (see the caveat),
so the per-token dispatch total and the barrier count are NOT measured
here.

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

Dispatch accounting (model-graph read, not a ring measurement): 24
layers x (7 qmm + 2 norm-rope + 2 fused norms + 1-2 attention + 1 gate
mul + 2 residual adds) + the embed/lm_head tail = roughly 400
dispatches/token by the graph. The only WHEEL-MEASURED dispatch count on
record is the 2026-11-21 batch-work audit's 867/token (older wheel,
pre-budget-fix route); this capture's ring cannot measure dispatches at
all, so the true count at this head is open until one diag-wheel run.
The graph reads **~3 chainable elementwise members/layer (the attention
gate mul + the two residual adds) = ~72 of the ~400 (~18 percent)**; the
R65 row's 60-74 percent chain-share figure is a TIME-share estimate that
needs that same diag run to confirm or correct.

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

Combined ceiling: -96 dispatches/token by the graph read (72 chainable
elementwise members + the 24 gate_up folds). At the measured 10.9-14.7 us
per-dispatch fixed cost (the 200/800-op chain micro-bench, independent of
the token total), the dispatch-overhead saving alone is ~1.0-1.4 ms/token
of the 24.1 ms budget, before any GPU-side kernel-time win from removing
the barrier round-trips. Both the saving and the post-fusion total
sharpen once the diag-wheel run pins the real per-token dispatch count.

## Instrument caveat

The installed release wheel's STEP_TIMELINE ring records the host
envelope only: batch_open, vk_queue_submit, wave_schedule/wave_emit,
timeline_wait, pipeline_lookup/desc_write, readback. It records NO
dispatch events, NO barrier events, and NO per-kernel names - the
earlier draft's "124 dispatches / 127 barriers / 3 submissions per
token" was not derivable from this dump and is retracted. The chain
table above is the model graph (mlx_lm qwen3_5 with the omarchy patches,
read from the installed source) - structure only. One diag-wheel run on
the 13-inch M1 closes the real per-token dispatch count, the per-kernel
GPU-time split, and the chain time-share together.
