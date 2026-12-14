# Receipt: f16 verify rows on Split-K — falsified on RTX 5060 Ti

2026-12-14, lane w7X, jw16mbp1-linux (aarch64 Asahi + RTX 5060 Ti 16GB eGPU,
Vulkan `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`).

## Hypothesis

f16 causal verify rows (q_len 2..16, speculative decode) on no-coopmat
parts decompose to the composed attention graph — the same admission
miss #2343 fixed for q_len==1 decode (+114% on RTX MoE decode).
Extend `split_rows_route` to f16 → Split-K per-row should win as it
does for bf16 (~10x over composed at 8K keys on Apple).

## Implementation (branch `w7x/sdpa-split-f16-rows`)

`split_f16` factored into `split_f16_caps` (dtype + shader_int16 +
storage_buffer_16bit_access + group) and `q_len == 1`; `decode_f16_probe`
added to `split_rows_route`; `split_f16_rows` admission scoped to
`!decode_subgroup_ready`. Kernel selects ride `split_f16_caps` — reuses
existing `SdpaDecodeSplitP1R{1,2,4,8}F16Hd{128,256}` + `SplitP2F16*` builds
and the shared per-row dispatch loop. pv/bk64/merge/qrope/outgate all
remain `split_bf16`-gated; zero new shaders, zero Apple/bf16 delta.

Wheel: `mlx_omarchy-0.32.4.dev202612140257+diag.6e4e063` (build:
`scripts/build-wheel.sh --diagnostics`,
`MLX_OMARCHY_WHOLE_BUNDLE_DIR=$HOME/.local/share/coreglass/whole-bundle`,
`TMPDIR` on root fs — /tmp is a 3G tmpfs).

## Dispatch + parity (proven working)

`MLX_OMARCHY_GPU_PROFILE` census on `/tmp/probe_f16_rows.py --q_len 4
--kv 8192`: `SdpaDecodeSplitP1R1F16Hd128` ×28 + `SplitP2F16Hd128` ×28
(one P1+P2 pair per row, Qwen1.5-MoE MHA 16/16 shape).

`/tmp/f16rows_parity.py`: each verify row bit-identical to decoding that
row alone on its key prefix — **maxdiff 0.0 on all 4 rows** (the same
bit-equality the bf16 rows route claims).

## Falsification (matched ABBA, same wheel, same inputs)

`probe_f16_rows.py` ms/call, 20-30 iters, RTX:

| q_len | keys | split rows | composed (SPLIT_ROWS=0) | delta |
|------:|-----:|-----------:|----------------------:|------:|
| 4     | 2048  | 0.708 | 0.820 | **+16%** |
| 4     | 8192  | 1.507 | 1.526 | ~1% |
| 4     | 16384 | 2.162 | 1.935 | -10% |
| 8     | 8192  | 2.166 | 1.613 | **-25%** |
| 16    | 8192  | 3.290 | 1.637 | **-50%** |
| 8     | 16384 | 3.207 | 2.231 | -30% |

Root reason: the rows loop dispatches q_len serial P1+P2 pairs
(O(q_len × S/blocks)), while the composed path batches all verify rows
into ONE M=4..16 `MatmulF16` that already parallelizes on NVIDIA. The
degeneracy #2343 fixed exists only at M=1 (decode); f16 verify rows
were never sick on RTX.

## Resolution

Default stays composed. Head `f1749724b` gates `split_f16_rows` behind
`split_env > 0` — `MLX_OMARCHY_SDPA_DECODE_SPLIT=1` keeps the route
reachable for spec-decode experiments on no-coopmat parts; default path
byte-identical to merged #2343. Source test
`tests/test_sdpa_split_f16_fallback.py` 5/5 PASS.

Correction to the 2026-12-13 lane report that flagged this as the
"same disease class": the composed f16 path at q_len ≥ 2 is healthy
on RTX; verify rows are NOT the degenerate gemv.
