# SDPA -> inkling_gated_mul outgate fold — route-contract + e2e receipt

Folds the Inkling-2 `out * sigmoid(gate)` attention tail
(`fast::inkling_gated_mul`) into the SDPA kernel epilogue. The fused
sdpa writes `x * sigmoid(gate)` directly into the tail output, deleting
one `InklingGatedMulBF16` dispatch per attention layer per token.

- Source commit: `20037b72d` (rebased onto post-#1806 `main`,
  `31ca10914`)
- New kernel: `SdpaDecodeSingleMsOutgateBF16Hd128` (trace id 1066);
  existing outgate epilogues on online / online-rope / split-p2 sdpa
  gained a two-round `InklingGatedMul` formula arm selected by a
  formula bit in `flags` (rope bit 3, online/single_ms bit 2,
  split-p2 bit 2 — disjoint from mask/sinks bits 0-1).
- Scan: `fused_chain.cpp` claims `InklingGatedMul` tails whose x input
  is the sdpa node or a single-use Transpose/Reshape of it (model
  transposes attn output to `{1,1,H,D}` before the tail). The view
  chain is composed with the same `map_shape`/`map_strides` rule as
  the Multiply/Sigmoid scanner and must end head-major
  (`strides[h]==D`, `strides[3]==1`); a non-head-major transpose such
  as `(0,3,2,1)` on `(1,128,1,128)` is declined (Arm C below). Gate is the
  flat row-contiguous `H*D` source behind the model
  `gate.reshape(attn.shape)` identity reshape, or a strided
  `{1,1,H,D}` head view. Reuses `SdpaOutgateFold`/`SdpaOutgatePlan`/
  `SdpaOutgateTmpl`; serialization is generic.
- Veto: `MLX_OMARCHY_SDPA_OUTGATE=0`, rechecked at instantiate time so
  cached plans cannot bypass it.
- Chip: Intel Arc Pro B60 (BMG G21), Mesa 26.3.1, Vulkan 1.4.363,
  kernel 7.3.0-2-20261110.1-lab-ARCH, binding limit 28.

## Unit tests

`omarchy_sdpa_split_tests` — new case
"omarchy single_ms sdpa + inkling_gated_mul outgate fold route
contract" (2058 assertions): Arm A maskless sdpa -> online-og kernel,
Arm B mask+sinks -> single_ms-og kernel, veto arm restores 2
dispatches, bit-parity fused vs unfused tail. Arm C: `(0,3,2,1)` transpose
view with H == D — passes the coarse shape gate but fails the
composed head-major stride check — is declined (tail dispatches
unfused). 2060 assertions, green at binding budgets 28 / 7 / 6.

`omarchy_fused_chain_tests` — rope-arm case (rope_dims=128, expects
`SdpaDecodeOnlineRopeOutgateSg32BF16Hd128G13C` on this host): 3 cases,
3,189,814 assertions green.

Note: `omarchy_sdpa_split_tests` full sweep on post-#1806 main shows 4
pre-existing failures in upstream convres dispatch-count CHECKs
(`dc == (convres_split ? 2u : 1u)`) — code paths this change does not
touch (zero convres diff lines); same class as earlier G16S stale
expectations on this host.

## Real-model e2e (Inkling-2 Mini 4bit)

Venv: production `mlx-omarchy` venv, `inkling2/layers.py` calls
`mx.fast.inkling_gated_mul(attn_output, gate.reshape(attn_output.shape))`
on a `{1,1,H,D}` transpose view; model always passes mask + sinks, so
the production route is the single_ms-og arm.

Commands (under the host GPU lock):

    python -m mlx_lm generate --model w85-xbf16/inkling-mini-trimmed \
        --prompt "Write a haiku about autumn rain" --max-tokens 32
    MLX_OMARCHY_SDPA_OUTGATE=0 MLX_OMARCHY_TRACE_DISPATCH=1 <same>

Results:

- Generated text token-identical between fused and vetoed arms
  (greedy, 32 tokens).
- Dispatch trace: `SdpaDecodeSingleMsOutgateBF16Hd128` (1066) x 1584;
  `InklingGatedMulBF16` (874) reduced 1632 -> 48 (remaining 48 are
  non-decode-shape tails that correctly decline the fold).
- Total run dispatches 48882 -> 47351 (-1531; #1806 changed unrelated
  kernel ids/dispatch counts vs the pre-rebase baseline of 47298).
- Decode throughput matched-build ABBA (n=3 fused, n=3 vetoed):
  fused 62.1/63.1/62.2, vetoed 63.6/61.4/61.4 tok/s — parity within
  noise (dispatch deletion offset by epilogue gate reads), same
  profile as prior outgate arms.
- Fresh VkInstance per run; device reopen clean on both arms.

## Binary provenance

Measured lib: `.work/build-shared/libmlx.so` (ninja, BUILD_SHARED_LIBS=ON,
same overlay tree as commit `20037b72d`), copied over the venv
site-packages lib. `scripts/mlx_provenance.py` output under the
production venv:

    dist_version 0.32.4.dev202612050953+fdcdf7643, mx.__version__ 0.32.4
    mlx/lib/libmlx.so sha256 b302814e3e423c9c54849975de5610eacd5929e893b69c4bc4a87631b680eeb6
    -> matches .work/build-shared/libmlx.so byte-for-byte (sha256 identical)
    RECORD mismatch vs the installed wheel is expected: the lib was
    installed by file copy, not by wheel; every other packaged file
    verifies match:true.

The e2e numbers above were collected with this exact binary; the
earlier matched ABBA (pre-composition-check build, same accepted-fold
behavior) is the throughput reference.
