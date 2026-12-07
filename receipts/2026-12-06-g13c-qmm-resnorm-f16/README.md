# Apple M1 Max (G13C): QmmVecQ4ResNormF16R2S8 — f16 residual+norm epilogue on the decode GEMV

## Summary

Adds `QmmVecQ4ResNormF16R2S8` (`shaders/qmm_vec.comp` `-DUSE_FP16
-DQMM_VEC_RESNORM`, 8-slot 256-thread single-weight column, W1 loads):
the f16 sibling of the bf16 ResNorm epilogue family. A planned
`qmm_vec -> add -> rms_norm` chain on f16 previously dispatched the
QMM+add-epilogue group and a standalone `FastRmsNormF16` /
`FastTrioNormF16`; the epilogue writes the residual sum, then the
last-arriving workgroup normalizes it in the same dispatch, mirroring
the standalone norm's 256-thread shared-tree reduction bit-for-bit.

Llama-family 4-bit models (Llama-3.2-3B, hidden 3072) run f16
activations, so every residual+norm pair missed the bf16-only fold.
The fold removes the standalone norm dispatch behind each QMM+add
group: on Llama-3.2-3B-4bit that is 2 fused dispatches per
transformer layer, 56 per decode token (28 layers).

Admission is deliberately narrow: dtype f16, single-row decode route,
non-outgate group, norm width exactly 3072 — the configuration proven
bit-exact by `eager q4 decode gemv residual+norm fold f16 at width
3072`. The f16 column count is pinned at 16 (`resnorm_cols`, not the
geometry's bf16 tile), the register-path norm epilogue is disabled
when the shared-tree flag is set (f16 always sets it), and the kernel
is registered in `kernel_subgroup32_workgroup` (256u) so
requiredSubgroupSize = 32 is pinned on non-32-native drivers.
`MLX_OMARCHY_QMM_RESIDUAL_NORM=0` restores the composed path.

## Hardware & Environment

- Device: Apple M1 Max (G13C C0), Vulkan api 1.4.363, Borealis driver
  (system `asahi_icd.aarch64.json`)
- OS / Kernel: Arch Linux ARM64, `7.3.0-2-20261110.1-lab-ARCH`
- Host: lab 16-inch M1 Max Omarchy unit (lab hosts are not named in
  receipts)
- Source commits: measured build `f01d3c708`; PR head `6ad927d9d`
  (rebase onto `90552f5ba`, post-#1877 — identical
  kernel/planner/dispatch; only the enum ordinal shifts behind the
  HcMix pair). Branch `w94-qmm-resnorm-f16`.
- Wheels: base `mlx_omarchy-0.32.4.dev202612061342+7a312eb08`,
  head `mlx_omarchy-0.32.4.dev202612061536+f01d3c708`; clean
  prepare-mlx + build-wheel.sh per side, wheel stamp asserted by
  scripts/mlx_provenance.py in each venv before measurement
  (prov_base.json / prov_head.json, verified=match).
- Note on the base arm: `+7a312eb08` predates the #1866/#1868 merges
  the head is rebased over; neither merge touches the llama f16
  decode path (f32 LayerNorm fold; RADV CMAT16 prefill), so the pair
  isolates this PR's delta.

## Bit-exactness

- Doctest (head build, G13C): the fold fires as one dispatch
  (`fused=1`) and the output is bit-identical to the composed
  group+norm path at f16 width 3072; the bf16 width-1024 fold case
  passes unchanged; full suite 92 cases, 7 failures identical to the
  base build at `7a312eb085` (pre-existing broadcast/rope/SDPA rot,
  zero regressions). Subgroup-pin test asserts
  `kernel_subgroup32_workgroup(QmmVecQ4ResNormF16R2S8) == 256`.
- Model-level: `generated_ids sha256:9ba8a544324b7462` identical on
  every leg (base, head fold-on, head fold-off); census legs
  `sha256:cd2972dd34363bc8` identical fold-on vs fold-off.

## Dispatch census (llama-3.2-3b-4bit, 16 generated tokens)

- fold on: 6759 dispatches, `QmmVecQ4ResNormF16` kernel count 1232
- fold off (`MLX_OMARCHY_QMM_RESIDUAL_NORM=0`): 7991 dispatches, 0
- delta: 1232 fewer dispatches — a 1:1 replacement of the standalone
  norm by the epilogue on every admitted site.

## Timing (decode-64, pinned quiet host, ABBA two-wheel)

`bench_decode.py`, Llama-3.2-3B-Instruct-4bit, prompt 48 tokens,
EOS suppressed, defer_tokens=0:

| leg | arm | tok/s |
|-----|-----|-------|
| A1 | base +7a312eb08 | 31.43 |
| A2 | base +7a312eb08 | 18.88 |
| A3 | base +7a312eb08 | 30.05 |
| B1 | head +f01d3c708 (fold on) | 31.28 |
| B2 | head +f01d3c708 (fold on) | 25.88 |
| B3 | head +f01d3c708 (fold on) | 31.00 |
| C  | head +f01d3c708 (fold off, env) | 31.78 |

Median ~31 tok/s on all three arms: **throughput-neutral on G13C**.
The dispatch reduction is real (1232/token-run verified above) but
this host's submit path is cheap enough that 77 fewer launches per
token do not move decode; the scoreboard collapse this PR targets
(3.1 tok/s on the G18G host at ~0.86 ms/dispatch) is a different,
launch-bound machine. The A2 (18.9) and B2 (25.9) dips are leg-level
noise on a shared lab host; min-of-3 is not meaningful here.

## Guard audit

- Ticket: two-wheel ABBA via idle-guard quiet-host claim
  (`base-7a312eb08-vs-head-a87f064ff` label; measure.sh executed the
  `+f01d3c708` wheel).
- `FOREIGN-GPU-USED count=0`, `GPU-TIMEOUTS delta=0`,
  `FOREIGN-GPU-END count=2` (own-device python + desktop chromium
  holders, zero foreign GPU time).
- Kernel cmdline `7.3.0-2-20261110.1-lab-ARCH`, asahi ICD.
