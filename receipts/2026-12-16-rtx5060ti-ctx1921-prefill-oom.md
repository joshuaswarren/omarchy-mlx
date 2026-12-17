# 2026-12-16 — RTX 5060 Ti: Qwen3-4B ctx1921 prefill OOM + `--prefill-step` bound

Date: 2026-12-16 (UTC). Supports `scripts/bench_decode.py`'s
retained-workspace estimate and `--prefill-step` flag.

## Identity

- GPU: NVIDIA GeForce RTX 5060 Ti 16 GB (Blackwell, PCI `0001:09:00.0`,
  renderD129, USB4 eGPU on a Linux host)
- Driver: NVIDIA proprietary 620.73.04; kernel `7.3.0-6-2-egpu-ARCH`
- Env: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json` plus
  `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json`
  (the EGL vendor pin is required; without it the NVIDIA ICD fails device
  creation on this host)
- Model: `mlx-community/Qwen3-4B-4bit` (36 layers, 32 attention heads,
  head_dim 128)
- Wheel for the fix-verification leg: `0.32.4.dev202612162247+diag.b15af79`
- Command shape: `bench_decode.py --model <model> --ctx 2048 --tokens 128
  --prefill-step <N>` (greedy; a 1921-token pinned prompt)

## Finding — composed-route prefill retains the whole workspace in one eval

NVIDIA has no flash-SDPA route for bf16 causal head_dim=128 on this build
(the coopmat flash arms are gated out and `composed_ready` needs f32-8x8
coopmat), so prefill falls to the composed route, which materializes a
`[q_heads,T,L]` f32 score plane per layer plus a probs twin. mlx-lm evals
the whole 36-layer prefill in ONE graph eval, and inside an eval a
temporary's buffer is never released back to the reuse pool
(`MLX_OMARCHY_ALLOC_STATS`: `releases=0` for the whole run).

Instrumented (step-wise `mx.eval` after each layer): a per-layer eval peaks
at 4.68 GB and completes; the same forward as one graph peaks at
**17.7 GB** — ~640 MB/layer x 36 layers, against a ~15.5 GB device-local
heap. Every leg died at warmup with
`VK_ERROR_OUT_OF_DEVICE_MEMORY (request=240MB; active=15.5GB)`.

## Workaround verified — `--prefill-step 512`

Chunked prefill (stock mlx-lm `prefill_step_size`, one eval per chunk)
frees the planes between chunks. On the identical leg that OOM'd at
step 2048: rc=0, prefill 2.74 s (1921-token prompt), decode 78.38 tok/s,
greedy ids `37f4374d0a3c5261`.

## Fix verified — retained-layer charge picks a fitting step

With the prefill-step ladder charging `n_layers x q_heads x T x L x 4`
bytes of retained planes and headroom read from the device-local heap,
the same 1921-token prompt at ctx2048 picks step **1024** automatically
and completes: prefill 2.103 s, decode 91.57 tok/s, provenance
`verified=match`, greedy ids `c2bb8ab73d6b76e3`.
