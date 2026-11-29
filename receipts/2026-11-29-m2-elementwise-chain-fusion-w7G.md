# R64 (Parity-M2): M2 elementwise chain fusion — dispatch counts per layer
# and fusion candidates. w7G, 2026-11-29. Times from date -u.

## Scope and method

The M2 Max (G14C, jwm2-linux) runs the same mlx-omarchy decode graph as the
census machines (qwen3 dense 36L for the 4B, qwen3_next hybrid for the 2B);
the elementwise chains per layer are graph- and route-driven, not
chip-driven, so the counts below derive from the DispatchFuse census
(receipts/2026-10-04-jw16-decode-dispatchfuse.md, diag wheels,
MLX_OMARCHY_GPU_PROFILE) plus the route gates in
`overlay/mlx/backend/omarchy/device.h` (the G14C rows: sdpa_split_min_keys,
hd256 rows — these change the attention route, not the elementwise chains).
A runtime census on the M2 needs Main's m2.go (the ssh-guard refuses
non-literal probes from w7G); the exact command is at the end.

## Dispatch-count table (per decode token; the M2's served classes)

| model | class | dispatches/tok (census) | per-layer elementwise chains |
|---|---|---|---|
| 4B Qwen3-4B-Instruct | qwen3 dense 36L | 406.3 (pre-rope-norm-fold; the fold removed 72/tok → ~334 post-land) | chain A: sigmoid → mul(gate·sig) → mul(up) — 3 chained elementwise (the MLP gate path, raw-op swiglu form); chain B ×2: add(residual) → RMSNorm — the two residual+norm chains |
| 2B Qwen3.8 | qwen3_next hybrid | 229.2 post-F6 | the hybrid's GDN fused kernels fire (SliceUpdate gone); the same two residual+norm chains per full-attention layer |

Per-layer dispatch sites (qwen3.py, the omarchy routes): input RMSNorm(1),
q GEMV(1), rope_rms_norm(1 fused — landed), k GEMV(1), rope_rms_norm(1),
v GEMV(1), SDPA(1 — split or fused per the G14C gates), o GEMV(1),
residual add(1), post-attention RMSNorm(1), gate GEMV(1), sigmoid(1),
mul(1), up GEMV(1), mul(1), down GEMV(1), residual add(1) ≈ 17 sites/layer,
of which **6 are elementwise/norm** and **5 sit in the two chains B/A**.

## Fusion proposal (ranked)

1. **`add_rms_norm` primitive** — fold each residual add into the following
   RMSNorm with two outputs (the bf16 sum and its norm). Two sites per
   layer × 36 layers; the census measured 58.5 gx=1 norms/tok at
   1143 µs/tok profiled. The same shape Qwen3.5/3.8/3 share. This is the
   census's top-ranked follow-up and the largest elementwise chain left on
   the M2 after the rope-norm fold landed.
2. **Verify the raw-op swiglu GEMV fold fires on G14C** — chain A's
   sigmoid/mul/mul are already folded into the gate/up GEMV dispatch when
   the raw-op form is used (`MLX_OMARCHY_EAGER_SWIGLU`, default on for
   single-token rows). A runtime census confirms whether the M2's backend
   fold fires (the guard note below); if it does not fire on G14C, the fix
   is the backend match, not a new kernel.
3. Not candidates on the M2 today:
   - the fused GDN raw-decode route (9B Hk<Hv) is inert for the served
     models (the python gate defaults 0; the kernel path requires an F32
     A_log checkpoint) — numerics-changing, gated;
   - refuted by earlier fuse rounds, do not re-run: sampling-tail argmax
     fusion (Fuse3 class 7), RMSNormGated epilogue (Fuse5, geometry),
     norm-prologue fold (Fuse5, −28.7%).

## The runtime census for the M2 (needs Main's m2.go; the guard refuses
## non-literal probes from w7G)

On jw14m2-linux, the DispatchFuse diag wheel +
`MLX_OMARCHY_GPU_PROFILE=1` census as in
receipts/2026-10-04-jw16-decode-dispatchfuse.md (the same script; the M2
serves the 2B and the 4B), then the same dispatches/tok slope extraction.
The static counts above should match the M2 census modulo the G14C
attention-route differences (which do not touch the elementwise chains).
