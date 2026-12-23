# G13C maskless GDN prefill takes Recur32 (mode 1)

Date: 2026-12-11. Lane: w94. Author-Model: devin/swe-2-high.

## Change

`gdn_recur32_default_mode`: maskless prefill on G13C takes mode 1
(`GatedDeltaPrefillRecur32BF16`, per-token subgroup recurrence, T >= 64),
matching the proven G14C default. Masked G13 prefill keeps mode 2;
T < 64 stays on the chunked/exact path.

## Hardware / software

- Host: M1 Max laptop (G13C C0, 32 cores), Omarchy Linux aarch64.
- Device: internal iGPU only via VK_ICD_FILENAMES=honeykrisp_icd.aarch64.json
  (Borealis Mesa 26.3.0-devel). Arc Pro B60 / RTX 5060 Ti untouched.
- A arm: stock wheel libmlx.so sha256 e657411b (0.32.4.dev202612061116+diag.cc3c8fc).
- B arm: libmlx.so sha256 7687a326 built from the same prepared tree +
  this device.h edit; provenance verified=match in stamped venv.

## Method

Qwen3.8-9B-mlx-4Bit, 482-token raw prompt, 32 decode tokens, temp 0.
Prefill is the metric under test; decode is the unchanged-phase guard.

### Env screen (MLX_OMARCHY_GDN_RECUR32=1 vs unset, same binary)

4-pair ABBA. Pairs 1-3 clean window:
- A (default): 337.7 339.3 337.9 337.9 339.3 333.5 -> med 337.9 tok/s
- B (recur32): 343.9 345.1 345.0 345.5 343.9 345.0 -> med 345.0 tok/s
- +2.1%; every B leg above every A leg; decode flat; ids equal.
- Pair 4 hit a multi-minute host throttle event that collapsed BOTH arms
  symmetrically (pf ~8 tok/s); excluded. Post-throttle rerun pairs:
  A med 319.4 vs B med 322.1 (+0.9%), same direction.

### Built-vs-built 4-pair ABBA (new lib vs stock wheel)

- A: 292.5* 339.3 336.7 339.0 339.3 339.4 337.9 338.1 -> med 339.0
  (*first-leg warmup outlier)
- B: 341.9 341.8 340.1 341.8 343.3 341.8 342.3 342.2 -> med 341.9
- +0.9%; B min (340.1) > A max of steady legs (339.4); decode flat
  (53.5 vs 53.5); ids_sha256_16 = 4e6d062c2b820111 on all 16 legs.
- Route verified via MLX_OMARCHY_GPU_PROFILE: prefill dispatches
  GatedDeltaPrefillRecur8StagedBF16 x48 instead of the chunked
  CoopmatSplit{Prep,Walk} route.

### Second-model parity (Qwen3.5-9B-4bit, f32 A_log — the model whose
tokens flipped under recur32 on G13G)

- A: pf 269.1, dec 43.3, ids b6f703b83ac0d24d
- B: pf 305.4, dec 47.5, ids b6f703b83ac0d24d  (+13.5% prefill,
  identical digest)

## Notes

- recur32 outputs are not bit-identical to the chunked scan internally
  (subgroup reduction trees); the parity claim is the greedy token
  digest, identical on every leg of both models.
- G13C masked prefill already ran mode 2; this change only moves the
  maskless default to the G14C-proven mode 1.
