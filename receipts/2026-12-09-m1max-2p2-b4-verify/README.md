# qwen3_5_ragged_sdpa_2p2_bf16_v256_b4 — AOT module verification on G13C

Verification of the shipped AOT artifact for the last "unverified" gate-table
row. The module binds only `out`: at its pinned template shape
(BLOCKS=4 < BN=32) the combine loop provably runs zero passes, so the
spec-correct output is all bf16(0) — what the reference simulates literally
and what the module must write.

- Source commit: this PR's parent on main
- Module: `overlay/mlx/backend/omarchy/m2v_aot/5ed831cf52cf43c246429c3563c099b291583e23a6af3ed20102d9168a8e2823.spv`
- Entry: `custom_kernel_qwen3_5_ragged_sdpa_2p2_bf16_v256_b4__bfloat16_t_256_4_bfloat16_t_float_float_bfloat16_t`
- Chip: Apple M1 Max (G13C C0), 16-inch, Omarchy Linux
- Driver: Borealis (Honeykrisp lineage), Mesa 26.3.0-devel; subgroup 32
- Harness: `metal2vk` `m2v-run` + `sweep/refs_moe_attn.py::ref_qwen35_ragged_sdpa_2p2`
- Corpus spec: `qwen35_ragged_sdpa_2p2` (sweep/parity_common.py), grid
  (1024,32,1) threads x (1024,1,1) threadgroup = (1,32,1) threadgroups

## Command

```
out.bin = 0xAB * 16384   # poison: zeros below are written, not leftover
M2V_DEV=1 M2V_RUN_REQ_SG=32 m2v-run <spv> <entry> 1 32 1 \
    --iters 1 --local 1024 1 1 --timeout-ms 15000 --no-timestamps \
    --buf out.bin --dump 0:dump.bin
```

`run.log` holds the device banner and the runner's JSON result.

## Result

- Dispatch: ok, exit 0, wall 1.5 ms, 0 fallbacks (the only storage binding is
  `out`).
- Dump: 8192 bf16 elements, `np.unique == [0]` — every element bf16(0).
- Reference: `ref_qwen35_ragged_sdpa_2p2` returns bf16(0) over the same
  8192 elements (the `blocks // bn` loop is empty; the sum==0 guard stores 0).
- Verdict: bit-exact at the only output this pinned shape can produce. The
  combine arithmetic is unexercised at every shape production emits; same
  class as canonical-parity match `qwen3_5_ragged_sdpa_2p2_fp16_v64_b8`
  (BLOCKS=8 < 32).
