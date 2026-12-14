# G14C (M2 Max): row-blocked sorted-expert Q4 gather prefill (0-ULP)

Branch `wFW/g14c-gather-q4-rows`. Device: Apple M2 Max (G14C B1), Mesa 26.3.0-devel (Borealis,
derived from Honeykrisp), Linux 7.3.0-6-1-egpu-ARCH. Wheel `mlx-omarchy 0.32.4.dev202612142207+951f69c`
(`libmlx.so` sha256 prefix `3af11497a9739285`). That head carries the same production sources as the
PR head 5eb8740: 5eb8740 is the squash of 951f69c's commits rebased onto main 897feb83d9b, and the
rebase touched no file in this diff. Author-Model: anthropic/claude-opus-5-5 (lane wFW).

## Where the time went

Qwen3.8-35B-A3B (Qwen3.5-MoE family, 40 layers, 256 experts, top-8, D=2048, I=512, affine Q4 g64, bf16)
on main 509e8b9:

| pf512 prefill knockout (median of 3, fresh cache each) | ms | tok/s |
|---|---|---|
| model as shipped | 1086.5 | 471.2 |
| routed experts removed (shared expert kept) | 296.9 | 1724.7 |
| whole MoE block removed | 264.4 | 1936.7 |
| GDN mixers removed | 886.3 | 577.7 |

The routed experts are 73% of pf512 prefill. A per-dispatch GPU profile of the same prefill puts
`GatherQmmQ4W2R4S8BF16` first at 34.9% of GPU time (120 dispatches per prefill: gate, up, down x 40
layers). At pf512 the router gives 16 rows per expert, below the coopmat8 tile's 24-row floor on G14C,
so every expert matmul ran the per-row decode kernel: each workgroup takes one sorted row and decodes
every weight nibble again for every row of the same expert. That kernel runs at about 300 GB/s
equivalent and is bound by the nibble decode, not memory.

## Change

`shaders/gather_qmm_q4_w2_rows.comp` (`GatherQmmQ4W2RowsT3C4{BF16,F16}`): each subgroup takes 3 sorted
rows x 4 columns (32 columns per workgroup, as before) and walks each K pair one quad at a time, decoding
the quad's nibbles once per column and unpacking x once per row, then accumulating the 3x4 outer product.
Each row runs the per-row kernel's arithmetic op for op (lane-strided K pairs, quad FMA chain, input_sum,
`fma(scale, dot, input_sum * bias)`, `subgroupAdd`), so output bytes equal the per-row kernel's. A block
whose rows use more than one expert falls back to the per-row loop inside the kernel.

- Dispatch: sorted affine Q4 group-64 `gather_qmm` on the g64 W2 route, `index_count >= 64` and at least
  4 rows per expert. The coopmat8 tile still takes G14C shapes at 24+ rows per expert.
- Default on G14C only (`gather_qmm_q4_rows_enabled`). `MLX_OMARCHY_GATHER_Q4_ROWS=0` keeps the per-row
  kernel; any other value forces the rows kernel on any part.
- Tile shape picked by measurement on G14C (pf512, us, gate / down): per-row 5520 / 7610; T4C4 4618 / 6575;
  T2C4 4489 / 6146; T3C4 4356 / 5944; T2C2 5353 / 7228; T8C4 7683 / 9921; T4C8 6358 / 8765.

## Op-level 4-pair interleaved ABBA at 951f69c (default vs `MLX_OMARCHY_GATHER_Q4_ROWS=0`)

Fresh process per leg, 2 warm-ups, median of 9 timed calls. Pairs alternate (new, old) / (old, new).
Kernel names come from `MLX_OMARCHY_TRACE_DISPATCH` on a separate traced process per arm. "identical"
means the 16-bit output bytes hashed the same in all 8 legs.

| case (rows per expert) | old kernel | old us | new kernel | new us | speedup | paired wins | bytes |
|---|---|---|---|---|---|---|---|
| q35 gate pf128 (4) | GatherQmmQ4W2R4S8BF16 | 1560.0 | GatherQmmQ4W2RowsT3C4BF16 | 1578.2 | 0.99x | 1/4 | identical |
| q35 down pf128 (4) | GatherQmmQ4W2R4S8BF16 | 2258.4 | GatherQmmQ4W2RowsT3C4BF16 | 1964.5 | 1.15x | 4/4 | identical |
| q35 gate pf256 (8) | GatherQmmQ4W2R4S8BF16 | 2831.2 | GatherQmmQ4W2RowsT3C4BF16 | 2534.4 | 1.12x | 4/4 | identical |
| q35 down pf256 (8) | GatherQmmQ4W2R4S8BF16 | 3984.5 | GatherQmmQ4W2RowsT3C4BF16 | 3250.9 | 1.23x | 4/4 | identical |
| q35 gate pf512 (16) | GatherQmmQ4W2R4S8BF16 | 5521.6 | GatherQmmQ4W2RowsT3C4BF16 | 4330.0 | 1.28x | 4/4 | identical |
| q35 down pf512 (16) | GatherQmmQ4W2R4S8BF16 | 7604.0 | GatherQmmQ4W2RowsT3C4BF16 | 5928.2 | 1.28x | 4/4 | identical |
| q35 gate pf512 f16 (16) | GatherQmmQ4W2R4S8F16 | 5012.5 | GatherQmmQ4W2RowsT3C4F16 | 3990.8 | 1.26x | 4/4 | identical |
| q35 down pf512 f16 (16) | GatherQmmQ4W2R4S8F16 | 6906.0 | GatherQmmQ4W2RowsT3C4F16 | 5496.9 | 1.26x | 4/4 | identical |
| q15 gate pf128 (8.5) | GatherQmmQ4W2R4S8BF16 | 2030.9 | GatherQmmQ4W2RowsT3C4BF16 | 1825.3 | 1.11x | 4/4 | identical |
| q35 gate pf768 (24, tile) | GatherQmmTileAffineCoopmat8BF16 | 6016.2 | same | 6006.4 | 1.00x | 3/4 | identical |
| q35 down pf768 (24, tile) | GatherQmmTileAffineCoopmat8BF16 | 5587.4 | same | 5590.8 | 1.00x | 2/4 | identical |
| q15 gate pf512 (34, tile) | GatherQmmTileAffineCoopmat8BF16 | 4645.3 | same | 4636.5 | 1.00x | 3/4 | identical |
| q15 down pf512 (34, tile) | GatherQmmTileAffineCoopmat8BF16 | 4492.2 | same | 4521.0 | 0.99x | 1/4 | identical |
| pf61 (1.9, below floor) | GatherQmmQ4W2R4S8BF16 | 932.5 | GatherQmmQ4W2R4S8BF16 | 920.9 | 1.01x | 3/4 | identical |

Every row with the new kernel gives the same bytes as the per-row kernel. Rows where both arms dispatch
the same kernel are controls and sit within noise. At exactly 4 rows per expert the gate shape is
neutral (0.99x, 1/4) while down wins 1.15x: 3818 -> 3543 us for the pair, 1.08x per MoE layer. Before
the floor existed, pf61 (1.9 rows per expert) measured 0.93x (0/4) on the rows kernel, so it now keeps
the per-row kernel.

Raw per-leg medians (us, old then new):

```
q35_gate_pf128   old=[1552.9, 1549.0, 1582.1, 1567.0] new=[1568.7, 1579.5, 1578.2, 1578.1]
q35_down_pf128   old=[2261.2, 2274.6, 2242.6, 2255.6] new=[1958.3, 1944.5, 1970.8, 1974.9]
q35_gate_pf256   old=[2831.2, 2824.1, 2831.3, 2837.3] new=[2512.0, 2534.8, 2539.1, 2533.9]
q35_down_pf256   old=[3977.0, 3990.9, 3978.1, 4011.6] new=[3249.9, 3251.8, 3247.0, 3256.8]
q35_gate_pf512   old=[5512.5, 5528.6, 5527.8, 5515.5] new=[4327.7, 4320.8, 4332.4, 4350.7]
q35_down_pf512   old=[7594.0, 7625.8, 7603.6, 7604.4] new=[5930.2, 5926.2, 5912.6, 5950.5]
q35_gate_pf768   old=[6046.8, 6026.0, 6006.5, 6006.4] new=[6006.5, 6028.3, 6006.2, 6001.6]
q35_down_pf768   old=[5608.5, 5579.3, 5572.9, 5595.5] new=[5546.0, 5606.6, 5625.7, 5574.9]
q35_gate_pf512_f16 old=[5010.8, 5014.0, 5011.0, 5019.3] new=[3995.0, 3986.7, 3995.2, 3983.2]
q35_down_pf512_f16 old=[6907.4, 6904.6, 6901.7, 6926.2] new=[5503.0, 5480.7, 5504.7, 5490.9]
q15_gate_pf128   old=[2025.5, 2032.5, 2029.3, 2054.0] new=[1833.2, 1817.5, 1838.1, 1810.0]
q15_gate_pf512   old=[4618.6, 4689.7, 4611.9, 4672.0] new=[4548.7, 4649.1, 4673.7, 4623.8]
q15_down_pf512   old=[4502.3, 4498.9, 4485.5, 4465.1] new=[4487.5, 4541.1, 4500.8, 4552.1]
odd_rows_pf61    old=[936.8, 932.0, 903.0, 933.0] new=[923.0, 925.4, 918.8, 914.6]
```

## End-to-end 4-pair interleaved ABBA at 951f69c (Qwen3.8-35B-A3B Q4 g64, bf16)

Fresh process per leg: 1 warm prefill, median of 3 timed prefills, then a 24-token greedy decode whose
token-id digest is compared across all 8 legs.

| prefill | old tok/s | new tok/s | change | paired wins | greedy digest (all 8 legs) |
|---|---|---|---|---|---|
| pf256 | 455.3 | 540.7 | +18.7% | 4/4 | `85f160801d22c62c` |
| pf512 | 472.0 | 573.5 | +21.5% | 4/4 | `c11d3f40e786da72` |
| pf1024 | 778.4 | 778.4 | +0.0% (tile route, control) | 2/4 | `99aedf81573d7ed1` |

```
pf256  old=[455.7, 455.5, 455.1, 455.0] new=[540.0, 540.7, 540.8, 540.6]
pf512  old=[471.9, 472.1, 471.9, 472.2] new=[574.0, 573.4, 572.7, 573.6]
pf1024 old=[778.8, 778.2, 778.1, 778.5] new=[778.1, 778.4, 779.8, 778.4]
```

pf1024 gives 32 rows per expert, which the coopmat8 tile already takes, so it is the control.
Decode (8 rows per token) is below `index_count >= 64` and does not change.

## Tests

- `tests/test_gather_qmm_q4_rows.py --require-runtime` on this M2 Max: 4/4 OK. It builds the shader with
  glslc or glslangValidator (+ spirv-val), checks both kernels sit before `Count`, compares output bytes
  with the per-row kernel on 6 ragged cases (bf16 and f16; experts 3/7/64; N 256/512/520/2048; K
  512..2048) with the dispatch trace naming the kernel per arm, and checks a 1.9-rows-per-expert case
  keeps the per-row kernel even when forced.
- `overlay/tests/omarchy/test_matmul_family.cpp`: part gate and env override.
- `kvarn-k4v2-decode-sg` G14C parity receipt re-run at 5eb8740 (device.h is one of its sources): exit 0,
  9252/9252 assertions, same 66 kvarn dispatches; `fused_parity_gate.py check` exits 0.

## Not measured

RX 9070 (RADV) and other Apple parts: the default stays off there. The forced route on RX 9070 was
not measured.
