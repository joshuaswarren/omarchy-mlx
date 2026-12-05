# GDN decode conv+delta 4-way Dv-split occupancy pair (G13C)

## Claim

`fast::gdn_conv_delta_update` decode (mode 2, conv + delta + gated norm) dispatches
`GatedDeltaDecodeConvNormSplit4BF16Sg32Fast` + `GatedDeltaNormApplyBF16Sg32` instead
of the single `GatedDeltaDecodeConvNormBF16Sg32Fast` when `MLX_OMARCHY_GDN_DVSPLIT`
is unset or nonzero on parts where `gdn_conv_dvsplit_default` is true (G13C, G13G).

- Output is **bit-identical** to the fused kernel (normed output, recurrent
  state, conv carry-out): the norm-apply kernel replays the fused epilogue's
  exact stride-64..1 `subgroupAdd` reduction order over the same bf16-rounded
  row outputs, and each row's conv/delta arithmetic is unchanged.
- The pair is one extra dispatch per call and ~1.3-1.6x faster on the isolated
  op; end-to-end decode gains ~1.6% on Qwen3.5-2B-4bit.

## Environment

- Host: a lab Apple M1 Max laptop (chip `Apple M1 Max (G13C C0)`).
- OS/kernel: `7.3.0-2-20261110.1-lab-ARCH`.
- Vulkan driver: Borealis (Mesa `26.3.0_devel.20261201.234660.a47a8a6766b-1`,
  `mesa-aurora`/`vulkan-aurora` arch packages), apiVersion 1.4.363,
  deviceID 0x6001 integrated GPU.
- Wheel: `mlx_omarchy-0.32.4.dev202612051500+8791288e2-cp314-cp314-linux_aarch64.whl`
  (built from the PR branch head plus working-tree changes on top of merge
  commit `8791288e2`; shaders compiled with `glslc --target-env=vulkan1.3`).
- Binary provenance (`scripts/mlx_provenance.py` against the loaded
  `libmlx.so`): `sha256 f36f10b15c1cec2f1c39c6ae157c3f3b48d91fbdab0334a703b41dea3b7ed75f`
  matches the installed wheel's RECORD entry; `dist_version ==
  0.32.4.dev202612051500+8791288e2 == mx.__version__`, `version_match: true`.
  All measurements below are from this exact binary.
- Model: `mlx-community/Qwen3.5-2B-4bit` (HF snapshot, 4-bit group-64 affine),
  decode through the omarchy mlx-lm gdn-conv-delta serve patch
  (`patch-mlx-lm-qwen35-gdn-conv-delta.py`).

## Correctness

Python-level check (`~/dvsplit_verify.py`, B=1, Hk=Hv=16, Dk=Dv=128, taps=4,
bf16 inputs, f32 state — the Qwen3.5-2B GDN decode shape):

    MLX_OMARCHY_GDN_CONV_DELTA=2 python dvsplit_verify.py
    BIT-IDENTICAL: True          # out / recurrent state / conv_state_out
    fused:  7.6-8.4 us/call      # MLX_OMARCHY_GDN_DVSPLIT=0
    split:  5.3-6.0 us/call      # MLX_OMARCHY_GDN_DVSPLIT=1
    speedup: 1.27-1.59x

C++ battery (`omarchy_gdn_conv_delta_tests`, 17 cases / 644 assertions, all
pass): the new Dv-split case asserts byte-identical outputs vs the fused
kernel across seeds and state scales, plus the 2-dispatch contract verified
through `last_dispatched_kernel` (fused 802, split tail 1150).

## Dispatch trace (real decode, patched mlx-lm)

`MLX_OMARCHY_TRACE_DISPATCH=1` during a 4-token generate of
`mlx-community/Qwen3.5-2B-4bit`:

    72 kernel=1149   # GatedDeltaDecodeConvNormSplit4BF16Sg32Fast
    72 kernel=1150   # GatedDeltaNormApplyBF16Sg32

= 18 GDN layers x 4 tokens: the split pair engages on every decode step.

## Timing

Same model, prompt, tokenizer, wheel; only `MLX_OMARCHY_GDN_DVSPLIT` toggles.
Two reps per side under the host GPU lock, 64 generated tokens after an
8-token warmup:

    DVSPLIT=0: 139.80, 140.33 tok/s   (7.15, 7.13 ms/tok)
    DVSPLIT=1: 142.08, 142.55 tok/s   (7.04, 7.02 ms/tok)

+1.6% decode tok/s, consistent direction across reps. The per-op win is
larger (~1.3-1.6x on the isolated call); end-to-end it is diluted by the
rest of the decode graph.

## Device reopen

The verification and bench processes above each opened the device in a fresh
process (10+ clean opens across the session); no device resets or hangs were
observed.
