# G25: per-expert mixed-precision (4/8-bit) quantization pass for MoE blocks

- **Date**: 2026-12-27 (worker-p1-2 LXC guest, kernel 7.0.14-35-pve; no MLX runtime)
- **Code**: `tools/moe_mixed_quant.py` + `tools/test_moe_mixed_quant.py`
- **Tests**: 17 passed, 1 skipped (`pytest.txt`; the skip is the mx-quantize bit-parity test, which needs an MLX runtime)
- **Reports**: `report-tail.json`, `report-uniform4.json`, `report-uniform8.json`

## What the pass does

`tools/moe_mixed_quant.py` transforms an mlx-lm MoE checkpoint expert-by-expert:
each expert is scored by a heavy-tail sensitivity metric (`amax(|W|)/rms(W)`, no
calibration data); the most sensitive fraction (`--frac8`, default 0.25) of
experts per MoE block keeps 8-bit affine weights while the rest drop to 4-bit.
Routers, shared experts, attention, norms and embeddings are copied verbatim.

The quantization math is a NumPy mirror of the pinned MLX v0.34.0 affine path
(`mlx/ops.cpp` 5318-5437 @ `73ceb3b00d35aea6b4ce85bef5d9c0da127bed66`): per-group
float32 extrema, sign-corrected scales toward the dominant edge, edge/bias
correction, `rint` (ties-to-even, matching `mlx/backend/cpu/unary_ops.h` Round),
little-endian uint32 packing. A test asserts bit-parity with `mx.quantize`
where MLX is importable (skipped on this guest).

Loader contract (mlx-lm `class_predicate`/`infer_quant_config` in
`mlx_lm/utils.py`): per-expert mixed bits require per-expert keys
(`mlp.experts.<i>.<proj>`); a batched `switch_mlp` key is one module with one
uniform width, so this pass quantizes it at LOW bits by default
(`--batched-bits max` gives the conservative alternative). Every quantized key
is enumerated in `config.json["quantization"]` with its own `bits`/`group_size`/
`mode`, and the tests verify `infer_quant_config` would derive the same values
from the tensor shapes even without those entries.

## Done-when evidence

### Size: >50% reduction — VERIFIED (exact byte accounting)

Synthetic expert-dominated MoE checkpoint (81% expert bytes, 2 blocks x 4
experts, one split-layout and one batched-layout block, fp16):

| policy | out_bytes / src_bytes | reduction |
|---|---|---|
| `tail` (default mixed, frac8=0.25) | 214400 / 484736 | **55.8%** |
| `uniform4` | 202112 / 484736 | **58.3%** |
| `uniform8` (control) | 300416 / 484736 | 38.0% |

Accounting is exact per-tensor packed-word + fp16 scale/bias arithmetic, and
the written safetensors file sizes reproduce it (`test_end_to_end_dir_transform`
also checks file-level reduction > 50%). For real MoE checkpoints experts are
>=90% of bytes, so the same 4x expert compression extrapolates to ~65-70%
total reduction even with a quarter of experts at 8-bit.

Note: `quantized_bytes` here computes exact aligned packing
(`rows * (in_dim*bits//32) * 4`); the same-named estimator in
`tools/qwen38_distill_quant.py` multiplies rows before the floor division and
overestimates slightly (~0.1%). Left as-is there — out of scope.

### Inference without dequantization errors — VERIFIED at tensor level

- Every quantized tensor round-trips through dequantization: correct shapes,
  all finite, zero non-finite counts across all three policies
  (`roundtrip.nonfinite == 0` in every report).
- Error is bounded by one scale step per group (edge clipping is inherent MLX
  affine behavior, pinned in `test_quantize_error_within_one_step`; worst
  measured ratio over 20 seeds: 0.92x scale at 4-bit).
- The mixed policy demonstrably protects the sensitive expert: worst-tensor
  error is 0.0108 (`tail`, heavy expert at 8-bit) vs 0.0791 (`uniform4`, same
  expert at 4-bit) — a 7x reduction on the tensor that needs it.
- File-level readback: written checkpoint re-parses, dtypes are u32/f16/f16,
  and packed shapes infer the same bits/group as the config entries.

### Perplexity degradation <1% on validation set — NOT VERIFIED HERE (recorded, not claimed)

This guest has no MLX runtime and 1.5 GiB free disk; no trained model weights
are available, and a random-weights proxy cannot evidence perplexity
degradation (noise is symmetric on untrained structure — measured NLL deltas
fluctuate in sign). What is verified instead: relative logit drift of the
output checkpoint on a synthetic validation set (`nll_proxy.logit_drift` in
each report — 2e-5..3e-5 here, and 8-bit strictly below 4-bit, confirming the
measurement is discriminative). The host-side validation command is:

```bash
python3 tools/moe_mixed_quant.py transform <model-dir> <out-dir> --policy tail --frac8 0.25
python3 -m mlx_lm.evaluate --model <out-dir> --tasks perplexity   # vs the fp/bf16 source
```

The pytest skip (`test_mx_bit_parity`) and this gap are both recorded in every
report under `untested_on_this_host`, and in the fleet notebook entry
`entries/cez-g25/2026-12-28T025810Z-worker-p1-2-g25-moe-mixed-quant-pass.md`.

## Reproduce

```bash
python3 tools/moe_mixed_quant.py make-fixture /tmp/g25fix
python3 tools/moe_mixed_quant.py transform /tmp/g25fix /tmp/g25out --policy tail --frac8 0.25 --nll-proxy --report report.json
python3 -m pytest tools/test_moe_mixed_quant.py -q   # 17 passed, 1 skipped here
```
