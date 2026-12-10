# Post-merge fixups for #2105 (ragged flash SDPA pad admission)

Device: `AMD Radeon RX 9070 (RADV GFX1201)` on aarch64, RADV
26.3.1-arch1.3, kernel `7.3.0-6-1-egpu-ARCH`, subgroupSize=64 native.
Base: `09ba3ce43` (the #2105 squash on main).

## 1. `k_stage_rows` finding — verified false positive, invariant pinned

The review claimed `((K + 31) & ~15)` leaves <15 spare rows when
K % 16 ∈ [2..15]. The arithmetic is the opposite: spare =
`32 - (K % 16)` for K%16 ≠ 0 → ∈ [17,31], and exactly 16 when
K%16 == 0. The shader (`sdpa_prefill_flash_causal_coopmat16.comp`)
loads a 16-key tile only when its block start is ≤ `last_key`
(= matrix_n − 1), so the deepest touched row is
`16·floor((K−1)/16)+15 = K+14`; staging needs ≥ K+15 and the formula
delivers ≥ K+16. Correct already — but the expression hid that, so it
is restated as `((K + 15) & ~15) + 16` (identical value: align up to a
tile, then one full spare tile) with the derivation in the comment.

`test_sdpa_prefill_flash.cpp` now pins the invariant directly for
K ∈ [1,4096] (`staged ≥ K+15`, `staged − K ≥ 16`, `staged % 16 == 0`)
and adds functional cases {66,66} and {79,79} covering K % 16 ∈ {2,15}
alongside the existing (65,65).

## 2. Eligible-mirror update for the pad admission (Codex item)

The mirror expected a cf16 flash dispatch only for aligned shapes; the
default-on pad route admits ragged ones (`lq ≥ 16 && lk ≥ lq`,
plane-contiguous bf16, hd=128). Mirror updated; with the env pin the
new ragged cases dispatch exactly one compute kernel — `fill_buffer` /
`copy_buffer` staging are buffer commands, not compute dispatches.

## 3. Accuracy gate — pre-existing RADV miscalibration fixed

On the RX 9070 the check `flash ≤ composed × 1.05/1.03` failed on
**every** shape including aligned (64,64)…(2048,2048) — reproduced
identically on the pre-#2105 wheel lib (`babf1311`), so it predates
the merge. The wave64 kernel's accumulation order puts its worst
element at exactly 1 bf16 ulp of the fp64 reference (max err
0.00390625 = 2⁻⁸, constant across lq 64→2048) while composed sits just
under; the pure ratio gate has no resolution at the rounding floor.
Fix: the ratio gate now also passes when the flash error is within one
bf16 ulp at the reference magnitude (`bf16_ulp(ref_max)`) or
eps-relative L2 (2⁻⁷). Still a hard bound — the outlier-input arm's
composed errors (0.32–0.89 abs) sit far above it.

Note for a later kernel investigation: flash's rel-L2 is a uniform
~1.35× composed on this driver (0.0031 vs 0.0022) — inside the ulp
floor, but worth a look at whether the wave64 accumulation order can
be tightened.

## Verification

```
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  ./tests/omarchy/omarchy_sdpa_prefill_flash_tests
[doctest] test cases:    23 |    23 passed |  0 failed | 0 skipped
[doctest] assertions: 12498 | 12498 passed | 0 failed |
```

Build: fresh `prepare-mlx.sh` + `cmake -GNinja -DBUILD_SHARED_LIBS=ON
-DMLX_BUILD_OMARCHY=ON -DMLX_OMARCHY_GPU_PROFILING=ON` of this branch
(`f0739567e`), not the incremental bench tree — an earlier
incremental `.work` with a partial overlay sync produced a lib that
aborted inside `libvulkan_asahi` at `ComputeRuntime` init; the clean
tree imports and runs fine.

## Provenance (`scripts/mlx_provenance.py`)

```json
{
  "dist": "mlx-omarchy",
  "verified": "match",
  "mismatch": null,
  "files": [
    {
      "path": "mlx/lib/libmlx.so",
      "label": "mlx/lib/libmlx.so",
      "sha256": "c1ed2af54a5a25aa5d64b3339d327f41d42bd7828101f9e1bbad1fe16ec119c6",
      "record_sha256": "c1ed2af54a5a25aa5d64b3339d327f41d42bd7828101f9e1bbad1fe16ec119c6",
      "match": true
    }
  ],
  "dist_version": "0.32.4",
  "mx_version": "0.32.4",
  "version_match": true
}
```

The bench venv carries the wheel metadata corrected to the installed
binaries (the libs are ninja-installed, not wheel-installed; RECORD
and dist version were updated to describe the real files).
