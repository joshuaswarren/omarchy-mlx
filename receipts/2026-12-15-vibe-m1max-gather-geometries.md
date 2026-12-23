# jw16 M1 Max (G13C) Inkling-2-Mini decode: nvfp4 gather geometry sweep — all variants falsified

Lane: vibe-m1max (RSI-1 #12799 mandatory pre-change profiling). Host: jw16mbp1-linux
(Apple M1 Max G13C C0, 32 GPU cores, 64 GB), Borealis/asahi ICD (system
Honeykrisp-lineage driver), Linux 7.3.0-6-2-egpu-ARCH. All runs under
`flock /tmp/m1-gpu.lock`, `VK_DRIVER_FILES`/`VK_ICD_FILENAMES` unset (native
Apple ICD), `MLX_DISABLE_COMPILE=1`, model `mlx-community/Inkling-2-Mini-4bit`
@ `9c0e2960`, prompt `w7b-ab-prompt-ctx512.txt`, 128 greedy tokens,
`scripts/bench_decode.py`.

## Profile (mandatory first step)

Diagnostics wheel (`scripts/build-wheel.sh --diagnostics`,
`0.32.4.dev202612160414+diag.3b0e814ec6`) + `MLX_OMARCHY_GPU_PROFILE` NDJSON +
`scripts/profile_generate.py` + `scripts/profile_analyze.py`:

- decode window: 876 dispatches/tok, 4 submissions/tok, 55,188 dispatches
  over 63 inter-token intervals.
- Top GPU-time clusters per token (decode window, diag):
  nvfp4 expert gathers `GatherQmmNvfp4L8S8R2BF16` + `...R2ConvResEpiBF16` +
  `GatherQmmMxfp8W4R4S8BF16` = 7.44 ms/tok (~33% of decode GPU time);
  dense Q4 word GEMVs = 4.43 ms/tok (~19%); message gates (GDN loop core)
  2.37 ms/tok; MoE router fused 1.38 ms/tok; SDPA 1.52 ms/tok;
  lm_head 0.88 ms/tok.
- The top kernel `GatherQmmNvfp4L8S8R2BF16` runs grid (288,1,1), mean 86.3 us
  -> ~246 GB/s against the ~400 GB/s M1 Max 64 GB peak (weight-bandwidth-bound
  expert gather, 8 index rows x N=2304 x K=2304).

## Variants built and A/B'd (all exact-token parity: generated_ids sha256
## b77cbabfdb89897f on every leg of every arm)

| arm | wheel commit | legs | tok/s (median) | vs base |
|---|---|---|---|---|
| base (origin/main 3b0e814ec6) | `3b0e814ec6` | 12 (two ABBA runs) | 49.4-49.5 | — |
| ROWS_PER_LANE=4 (`L8S8R4`) | `d31bde1f1` | 6+6 interleaved | 48.20 | **-2.5%** |
| SUBGROUPS=16 (`L8S16R2`) | `d2677379a` | 6+6 interleaved | 48.75 | **-1.5%** |
| PREFETCH_DEPTH=2 (`L8S8R2Pf2`) | `afe76da17` | 6+6 interleaved | 46.60 | **-5.8%** |
| lanes-16 forced (`MLX_OMARCHY_GATHER_NVFP4_LANES=16`) | `3b0e814ec6` | single | 45.66 | **-7.8%** |
| descriptor pool 2048->8192 | `2b16520c7` | 6+6 interleaved | 49.41 | wash |

(R2-with-4-subgroups "2s4" and "4s4" were already falsified in
receipts/2026-12-09-nvfp4-gather-two-rows-per-lane.)

## Conclusion

The nvfp4 lanes-8 / 256-lane / 1-deep-prefetch R2 gather is at a local
optimum on G13C: every wider/deeper geometry loses to register pressure and
occupancy, and the kernel is weight-bandwidth-bound. Qwen4-35B-A3B-4bit does
not fit the ~32 GB Vulkan heap on this host even at ctx512
(VK_ERROR_OUT_OF_DEVICE_MEMORY at 32.1 GB active), so Inkling-2-Mini-4bit is
the profiling vehicle. No default-ON speedup shipped from this lane; the
profile and falsification table above are the receipt.
