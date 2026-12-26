# Ling-3.3-flash text inference (#17939)

This transfer targets the text decoder from inclusionAI's [release config](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/dc830a57e4d00d675978946b7a48f33115a6af6c/config.json) and [reference model](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/dc830a57e4d00d675978946b7a48f33115a6af6c/modeling_bailing_moe_v3_3.py). The mlx-lm 0.32 installer registers it under the release's `bailing_moe_v3_vl` type without executing remote model code. It does not overwrite an unrelated upstream implementation. The older 0.31 installer lacks the Bailing KDA model and does not register this port.
The source-derived CSA implementation preserves the reference model's [Apache 2.0 notice](../omarchy_mlx/ling33-csa-license.txt).

- The nested text config selects **63 KDA and 9 CSA** layers; CSA is at zero-based layers 7, 15, …, 71. KDA keeps a fixed FP32 recurrence state and three short-convolution histories per layer. The bounded log gate is `−5 × sigmoid(exp(A_log) × (f_proj(x) + dt_bias))`, not a clamp of a softplus gate. Single-token per-channel decay uses the Vulkan scan rather than the scalar-only decode kernel.
- CSA pools index keys in four-token blocks, scores them with learned head weights, and retains up to 512 complete blocks (2,048 tokens) plus the causal portion of an unfinished block. The attention values still come from the selected **original** tokens’ MLA latent cache, not the pooled index features.
- The text MoE keeps the first four layers dense, the grouped FP32 router, a shared expert, and the published late-layer SwiGLU limits. The loader understands per-expert checkpoint names and 128×128 E4M3 weight scales. Dequantizing the original release is a conversion path, not a low-memory FP8 serving path. Use prepared MLX weights sized for the target GPU's allocation and binding limits.

This is an unpadded text path, not the original vision/video wrapper, ragged-batch serving, a new draft model, or a measured deployment of the 560B checkpoint. There is no documented `RePAC` inference operation in the pinned config or model code. The available workbook ends before WB #387; the port does not infer or claim separate RePAC behavior without that source.

## Parity and timing

GitHub CI checks tiny models against a NumPy KDA oracle, tests the index selection and full/chunked/token decode, and smokes the timing harness on CPU. A software Vulkan case pins the single-step vector-gate dispatch and its FP32 state on nonuniform decay. For synthetic Vulkan throughput on a target device with the built MLX backend:

```sh
python -m tools.ling33_flash_bench --device gpu --prefix 64 512 4096 --steps 16
```

The harness builds an 8-layer 7:1 fixture without weights from the public checkpoint, warms it, and reports separate median prefill and cached decode tokens/s. Its output is not a full-model or hardware result until run on the target.
