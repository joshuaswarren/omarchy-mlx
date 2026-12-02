# Inkling-2 prefill attention: fused relative-bias kernel (`InklingRelAttentionPrefillCoopmat16BF16`)

Date: 2026-12-02 (UTC)

## Scope

On Linux `mx.metal.is_available()` is False, so the vendored inkling2 model never runs its fused
Metal `relative_attention` kernel: every prefill chunk with L > 16 runs `_attention_reference`,
which materializes about ten float32 (1, 24, L, S) tensors per layer visit (259 MB each at
L = S = 1643) for 48 layer visits. `fast::inkling_relative_attention` replaces it with one
dispatch per layer visit on parts that advertise {BF16, BF16, F32} 16x16x16 coopmat; elsewhere the
op computes `_attention_reference` op for op.

## Op check on NVIDIA GB10 (real 16x16x16 bf16 coopmat)

- Host: `<host-gb10>` (NVIDIA GB10, driver 580.178.04, Linux 7.0.0-1019-nvidia), ICD `nvidia_icd.json`.
- Candidate wheel: `mlx_omarchy-0.32.4.dev202612021610+162227f67-cp314-cp314-linux_aarch64.whl`,
  sha256 `e24f41b45ffb05884ba2c570aeef9d7bd045e145443731df1741d7e8f2b44b66`,
  `libmlx.so` sha256 `75a49c2946e413b93a123aa0ac8f053898d24534ccdbe9705592bcd6563eb373`
  (`scripts/mlx_provenance.py`: `version_match: true`).
- Command: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json PYTHONPATH=<wheel dir> python3.14 relattn_check.py --bench`
  (`relattn_check.py` beside this receipt). Fused (`MLX_OMARCHY_INKLING_REL_ATTN=1`) against the
  composed route (`=0`); the composed route is also compared with a verbatim copy of mlx-lm's
  `_attention_reference`. Hq 24, Hkv 8, D 128, bf16 inputs, `mx.random.seed(i)` per shape.

| L | S | window | key_start | R | strided q | rel_l2 | max_abs | composed == `_attention_reference` |
|---:|---:|---:|---:|---:|---|---:|---:|---|
| 40 | 40 | 0 | 0 | 32 | no | 0.00262 | 0.0156 | bit-identical |
| 100 | 130 | 48 | 10 | 64 | yes | 0.00274 | 0.0156 | bit-identical |
| 17 | 17 | 0 | 0 | 1024 | no | 0.00266 | 0.0156 | bit-identical |
| 402 | 402 | 1024 | 0 | 1024 | yes | 0.00270 | 0.0156 | bit-identical |
| 1643 | 1643 | 1024 | 0 | 1024 | yes | 0.00270 | 0.0156 | bit-identical |
| 1643 | 1643 | 0 | 0 | 1024 | yes | 0.00269 | 0.0156 | bit-identical |
| 600 | 2100 | 1024 | 0 | 1024 | yes | 0.00267 | 0.0156 | bit-identical |

0.0156 is one bf16 ulp of an output in [2, 4).

GQA coverage (`gb10-check-reps.log`, same command without `--bench`, Hq / Hkv as listed):

| L | S | Hq / Hkv | window | key_start | R | rel_l2 | max_abs | composed == reference |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 33 | 33 | 8 / 8 (rep 1) | 0 | 0 | 128 | 0.00264 | 0.0156 | bit-identical |
| 33 | 50 | 8 / 4 (rep 2) | 0 | 3 | 128 | 0.00270 | 0.0156 | bit-identical |
| 48 | 80 | 16 / 4 (rep 4) | 32 | 5 | 256 | 0.00419 | 0.0156 | bit-identical |

C++ doctest `inkling_relative_attention prefill matches the composed float32 reference`
(`omarchy_sdpa_split_tests` sha256 `ae733184...7eba`, built from 162227f67): GB10 1/1 passed,
24/24 assertions. Under `lvp_icd.json` it passes with 0 assertions because the backend refuses
software ICDs (`compute_available()` is false). Log: `cpp-tests.log`.

Median of 5 calls after one warmup, ms per call, composed / fused, in three separate processes.
The GB10 is shared with two resident llama-server processes and a wheel build ran on its CPU
during window 1, so absolute times move between windows; fused is faster in every window.

| L | S | window | window 1 | window 2 | window 3 |
|---:|---:|---:|---:|---:|---:|
| 402 | 402 | 1024 | 10.48 / 3.71 | 4.54 / 2.39 | 10.25 / 3.26 |
| 1643 | 1643 | 1024 | 47.12 / 6.49 | 52.03 / 15.29 | 43.87 / 15.83 |
| 1643 | 1643 | 0 | 48.72 / 6.85 | 43.69 / 9.53 | 99.26 / 6.03 |
| 600 | 2100 | 1024 | 22.57 / 5.64 | 56.83 / 8.79 | 22.51 / 4.43 |

Logs: `gb10-check-v2.log` (window 1) and `gb10-v1v2.log` (windows 2 and 3) beside this receipt.

## Apple M1 (G13G B1), idle-guard GPU queue

- Kernel `7.3.0-2-20261110.1-lab-ARCH`, boot `3fe16d6d`, Honeykrisp system ICD. First kernel shape
  (3f9846f93, one 32-lane workgroup per 16 rows of one query head), wheel `+3f9846f93`,
  `libmlx.so` sha256 `481aacd4...6ac4`. Same `relattn_check.py --bench` command; the default
  route is off on G13G, `MLX_OMARCHY_INKLING_REL_ATTN=1` forced it on (the driver advertises the
  bf16 16x16x16 shape). Log: `jwm1-relattn.log`.
- All 7 shapes pass: rel_l2 0.0026-0.0027, max_abs 0.0156; the composed route equals the Python
  `_attention_reference` bit for bit on all 7.
- Forced fused vs composed, ms per call: L=402 17.5 / 19.3; L=S=1643 window 1024 275.7 / 241.0;
  L=S=1643 full 274.4 / 276.9; L=600 S=2100 118.4 / 128.5 (composed / fused). No gain on G13G
  with this shape, which is why the default stays G17C only.
