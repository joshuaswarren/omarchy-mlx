# omlx_verify_attn_wide_partial — AOT module verification on G13C

Re-verification of PR #1988's shipped AOT artifact after the first evidence
claim failed the kernel's own `judge_o_part` criterion (255/256 rows, worst
5.9e-4 on one input realization). This run dispatches the committed module
through `m2v-run` on the production device with the sweep corpus's seeded
inputs and runs the corpus judge and negative controls.

- Source commit: `332aaf7eacb93c0331d49c4b3d79cfc23564503b`
- Module: `overlay/mlx/backend/omarchy/m2v_aot/cab5891104ae2edc8e13ba327114f96a0ffac07ce6148a065fb330cc64a3d87f.spv`,
  sha256 `98895845abf733ab47c27f5991d95fd09c9f42331ca9598c817064d7a91030df`
  (byte-equal to the module the wheel's m2v compile cache built under wheel
  `fd29903eb5` — the production `mx.fast.metal_kernel` route dispatched this
  exact artifact with 0 fallbacks)
- Entry: `custom_kernel_omlx_verify_attn_wide_partial__bfloat16_t_8_16_bfloat16_t_bfloat16_t_bfloat16_t_uint32_tc_float_float`
- Chip: Apple M1 Max (G13C C0), 16-inch, Omarchy Linux, kernel
  7.3.0-2-20261110.1-lab-ARCH
- Driver: Borealis (Honeykrisp lineage), Mesa 26.3.0-devel; subgroup 32;
  cooperative matrix supported
- Harness: `metal2vk/sweep` (`m2v-run` + `parity_common.gen_input` +
  `refs_attention`), corpus spec grid `(2048,4,1)` threads x
  `(128,1,1)` threadgroup = `(16,4,1)` threadgroups
- Input seed: 1234 (harness default); inputs bf16-as-uint16
- Runner script and full log in this directory (`run_wp.py`, `run.log`)

## Command

```
M2V_DEV=1 m2v-run cab58911...d87f.spv <entry> 16 4 1 --iters 1 \
  --local 128 1 1 --push push.bin --buf b0.bin ... --buf b7.bin \
  --dump 6:dump_o_part.bin --dump 7:dump_ml_part.bin --timeout-ms 15000
```

## Result

- `judge_o_part(got, ref)`: **True** — all 1024 output rows within
  `5e-4 * max|want|` per row. 512 rows carry data (max err/row-max ratio
  **2.224e-4**, p99 5.95e-7); 512 rows are fully masked by the causal
  structure — reference and kernel both produce exact zeros there.
- `self_check(dump_dir, mlx_dir)`: **pass_real true, controls_fail true,
  ml_match true** — the skip-one-32-key-block and one-row causal-shift
  negative controls both fail judgment as required; `ml_part` matches the
  reference at max rel 4.64e-7 (table tolerance rel 1e-5).
- Dispatch completed rc 0, no validation errors, wall 10.8 ms.

The artifact directory on the run host holds the raw dumps
(`dump_o_part.bin`, `dump_ml_part.bin`) and the `.npy` staging inputs for
reproduction; the verification script is committed here so the numbers are
reproducible end to end.
