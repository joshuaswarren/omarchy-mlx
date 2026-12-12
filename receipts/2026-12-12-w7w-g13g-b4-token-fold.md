# w7W — G13G B=4 broadcast-batch token-fold (Route a): implemented, fired, flat

Branch: w7w/batch-token-fold @ 74870f5c7 (primitives.cpp dispatch_quantized_gemv_group)
Build: m5pro14 /root/calib/repo (prepare-mlx + cmake, BUILD_SHARED_LIBS=ON,
-DMLX_OMARCHY_GPU_PROFILING=ON); libmlx.so 48,433,576 B ferried to jwm1 venv-b63
(xz -9e 6.9MB, 10x1MiB lab-exec chunks).

Mechanism: batch_generate x=[B,1,K] has shape(-2)==1 -> token_route never fires.
Patch folds leading-dim product (outer = x.size()/K, 2..8) into the token
column when TOKEN_MULTI env is on, dtype bf16, row-contiguous.

jwm1 B=4 pf512/gen64, same-wheel A/B (new libmlx both arms):
- env OFF: agg_tps 36.88, sha 4d003989111aec6d, 31540 dispatches
- env ON : agg_tps 36.69, sha 4d003989111aec6d, 27994 dispatches (-11.2%)
Verdict: fold FIRES (dispatch histogram drops uniformly ~11%), BIT-EXACT ids,
but wall FLAT (-0.5%, noise). G13G B=4 decode is not dispatch-emit-bound;
the multi-token column GEMV trades the saved overhead ops for similar GPU
time. Consistent with the AGX off-default note for this route.

Caveat: MLX_OMARCHY_GPU_PROFILE produced no file on this build (profiler
may gate differently); kernel= enum indices are this build's, name-table
positional mapping was not re-verified for every index.

Next candidates if pursued: gate profile of where B=4 wall actually goes
(dominant kernel ~11K dispatches is the GEMV column itself — wall is real
GPU work, not glue); try fold on dispatch-bound parts (G16G/G17S where the
chain saw bigger unfused overhead). Patch is env-gated and bit-exact on
G13G — safe to keep for cross-part measurement.
