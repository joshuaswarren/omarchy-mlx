# M1 Max iGPU (G13C) Qwen3.8-9B-4bit decode profile and falsification receipts

Date: 2026-12-18. Host: M1 Max 64 GB, Borealis Vulkan, wheel built from
origin/main 56636e1824 (MLX_BUILD_OMARCHY=ON, profiler on, shared libs).
Model: Qwen3.8-9B-mlx-4Bit (fp4 affine, K=4096, N=12288 swiglu), eager decode,
mlx_lm generate --temp 0 --seed 0, prompt "The quick brown fox".

## Baseline

128-token greedy: 59.5-59.9 tok/s, peak 5.2 GB. 64-token: 63.4 tok/s.

## GPU kernel table (dispatch profile, whole run, analyzer dt1 timing)

    QmmVecQ4SwigluBF16R2S16W2Fast        n=1952  408.7ms  29.4%  mean 209us
    QmmVecQ4ResNormVec4BF16R2S32W2FastD4096Midsb n=3904 406.4ms 29.2% mean 104us
    QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M n=1464 182.8ms 13.1% mean 125us
    GatedDeltaDecodeConvNormBF16PfGqa    n=1464  127.5ms   9.2%  mean  87us
    QmmVecQ4WordSubgroupBF16R2S32W2FastB1 n=61   112.4ms   8.1%  mean 1.84ms

GPU busy 39.4% of wall. GPU work is ~4 ms/token; wall is ~16 ms/token.

## Host phase table (MLX_OMARCHY_STEP_TIMELINE, decode window)

Per token, 714 tape nodes (196 GPU dispatches, ~518 CPU/view prims):

    tape_iter     38.6us/node  -> ~30.1 ms/token (overlapped)
    eval_node     38.1us/node  -> ~29.8 ms/token (overlapped)
    fusion_check  16.4us/node  -> ~12.8 ms/token
    dispatch block (FOLD_TIMING): 14.5 ms/token, cache=HIT, plan 250us

The fold-plan cache is healthy (cache=hit every step). The wall is the eager
per-node interpreter cost itself, not re-planning.

## Falsifications (all wall-clock, greedy digest unchanged at temp 0)

1. Swiglu R2S32W2Fast at N=12288 (MLX_OMARCHY_SWIGLU_R2S32=1, 3x3): parity
   59.7/59.5/59.9 vs 59.5/59.8/59.9. The existing R2S16 pick is already optimal
   on G13C at this shape. Matches the recorded R2S32 falsification on Multi.
2. ResNorm P2 variant (MLX_OMARCHY_RESNORM_D4096_P2=1, 3x): parity (59.9 x3).
   RADV-only default stands.
3. ResNorm SPEC=0 (drops the Midsb specialization, 3x): 60.26/60.38/60.23, a
   +0.6% delta within run noise; not a >=3% lever.
4. Downgrade control (MLX_OMARCHY_SWIGLU_R1=1, the pre-tuned slower kernel):
   57.96 vs 59.92 (-3.3%). GPU time IS partially exposed through the host
   wall, so a genuine >=20% kernel win on the 29%+29% pair would yield about
   +2-4% wall — under the +3% bar unless combined with a host-side win.

## Conclusion

On M1 Max G13C, Qwen3.8-9B decode is host-interpreter bound: ~12-15 ms/token
of eager per-node dispatch cost vs ~4 ms/token of GPU work. Kernel-route
tuning is exhausted here (the top four kernels are already the tuned Fast
variants; four env A/Bs falsified the remaining candidates). The next real
step is a host-side one: lower per-node interpreter cost (518 view-prim
evals/token at ~20us each) or per-token node-count reduction (fusing the
196-dispatch eager chain, e.g. compile or graph capture) — both outside a
0-ULP kernel PR.

Artifacts: scratch/wEM-m1max/{p.ndjson,steps.ndjson,fold.log} on this host;
the identical run environment and every command are quoted above.
