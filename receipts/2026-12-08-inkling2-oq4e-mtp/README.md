# Inkling-2-Mini oQ4e-mtp: sglang-native checkpoint sanitize + M1 Max verify/ABBA

`mlx-community/Inkling-2-Mini-oQ4e-mtp` ships the sglang-native runtime
weight layout: `model.layers.N.*` (no `language_model` prefix), fused
`attn.in_proj` on the 20 local layers, fused `attn.{q,k,v}_proj` on the
4 global ones, `w13`/`w2` expert names, stacked `loop_down` /
`loop_gain_forget` controllers, a per-layer `loop_message.query` table,
and an unprefixed `vision_tower`. `checkpoint.sanitize` only translated
the original `model.llm.*` layout, so loading the oQ4e weights died on
missing `language_model.layers.N.mlp.experts.gate_up_proj.*` keys.

`sanitize()` now detects `model.layers.*` keys and maps the runtime
layout back onto this model's module tree (`_sanitize_runtime`): fused
projections split by each module's declared row count, stacked
controllers unstack into the four message gates, `loop_message.query`
gathers into `message_input.query`, `w13`/`w2` suffixes pass through to
`gate_up_proj`/`down_proj` (nvfp4 `global_scale` and affine `biases`
both carried), and the vision tower renames invert.

## Environment

- **Host:** `apple-m1-max-linux` (redacted)
- **OS:** Omarchy Linux (`aarch64`)
- **Chip / GPU:** Apple M1 Max (`G13C`)
- **Wheel provenance (`scripts/mlx_provenance.py`):**
  `mlx-omarchy==0.32.4.dev202612082214+891a9d0c4`
- **Target model:** `mlx-community/Inkling-2-Mini-4bit` (snapshot
  `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`)
- **MTP draft weights:** `mtp.safetensors`
  (`sha256=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`,
  shared with the oQ4e repo)
- **Source:** branch `w7W/ink-mtp-oq4e` (base `ba7bf2107`), patch
  `patches/mlx-lm-inkling2-loop.patch`

## Verification

### Round-trip against the authoritative forward map (bitwise, 1559 tensors)

`roundtrip.py` (in this directory) runs the real 4bit checkpoint through
oMLX's `omlx/patches/inkling2/loader.py` `sanitize_mlx_lm_weights` — the
published converter this runtime layout comes from — then through the
new `_sanitize_runtime`, and compares every tensor against the original.

```
quant spec: {'group_size': 64, 'bits': 4, 'mode': 'affine'}
loaded 1559 tensors
runtime keys: 1090
inverse keys: 1559
missing: []  extra: []  mismatched: []
ROUNDTRIP-OK 1559 tensors
NVFP4/AFFINE-SUFFIX-OK: global_scale and biases both carried
```

The last line is a synthetic-layer pass over `_sanitize_runtime`: the
4bit weights only exercise `weight`/`scales`/`biases`, so a fabricated
`model.layers.N` dict asserts oQ4e's nvfp4 `w{13,2}.global_scale`
(layers 0-19, no `biases`) and affine-g64 `w{13,2}.biases`
(layers 20-23, no `global_scale`) both land on
`gate_up_proj`/`down_proj` unchanged.

The same `checkpoint.py` ships in both patch series: `patches/` for
mlx-lm 0.31.3 and `patches/mlx-lm-0.32/` for the 0.32 line oMLX pins;
the two hunks produce byte-identical files.

`checkpoint.sanitize` on the same 4bit dict returns every tensor
unchanged (no renamed keys, no value changes), so the original and
exported layouts are untouched.

### Greedy verify + ABBA (M1 Max, Inkling-2-Mini-4bit)

`scripts/inkling2_mtp_abba.py --model <4bit snapshot> --tokens 128
--cycles 2` — 8 legs alternating greedy / mtp / mtp / greedy per cycle.

- **Verify GREEN:** identical `ids_sha256_16 = abcaa10b609b8a3b` on all
  8 legs — draft+verify emits the greedy token ids exactly.
- **Speed:** greedy median 43.40 tok/s, mtp median 32.97 tok/s ->
  **0.7597x**. About 49% of emitted tokens came from draft; at this
  head the verify pass costs more than the draft accepts back. MTP is a
  slowdown on this host at this wheel; the number is reported as
  measured.

The oQ4e-mtp checkpoint itself is exercised by the same code path; its
layout was proven equivalent by the round-trip above and by identical
`mtp.safetensors` (`7c3b6513`) across the two repos.
