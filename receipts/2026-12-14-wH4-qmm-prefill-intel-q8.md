# Arc Pro B60 default-on Q8 prefill (8x16x16 bf16 coopmat)

Q8 joins the Q2/Q3/Q6 prefill family from #2394 as a default-on route
(PR #2410, head c034882fdd). Kill switch is
`MLX_OMARCHY_NO_QMM_INTEL_Q8=1`; with the env unset the B60 dispatched
`QmmPrefillIntelQ8BF16` and with the kill switch set every case fell
back to the tile path.

## Device identity

Arc Pro B60 (BMG G21), driver "Intel open-source Mesa driver"
(vulkaninfo --summary), Vulkan via ANV. Enumeration matters on this
host: mlx otherwise picks the NVIDIA RTX 5060 Ti first and the intel
routes never fire, so every run pins
`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json` (with the pin,
`mx.default_device()` = the B60). Wheel built from the branch head
(rebased over main `d3a85a5ae2` from #2409), BMG advertises
`shaderBFloat16CooperativeMatrix = true`, subgroup size 32.

## QuantizedMatmul op-level A/B (N=K=4096, bf16 operands)

Per-case A/B (tile arm first, then the Q8 kernel, fresh process per
arm), 7-rep median, 3 warm reps. Digests are uint16 views of the output.
Kill switch `=1` is the tile arm. Every case dispatched the Q8 kernel
on the default-on arm.

| case | tile ms | Q8 ms | speedup | tile digest | Q8 digest |
|---|---:|---:|---:|---|---|
| M=512 g64 | 17.59 | 5.06 | 3.47x | 5212003992ab786d | 13fa6af25e139b87 |
| M=512 g32 | 18.37 | 5.44 | 3.37x | e3a580b65a306f1a | 010c0711568523bb |
| M=512 g128 | 18.29 | 5.07 | 3.61x | 482d37506d1db8a2 | f6640d71b6f648cb |
| M=1793 g64 | 60.88 | 16.33 | 3.73x | 52c396c37da157dd | e5679bb56973b6e3 |
| M=1793 g32 | 63.42 | 17.47 | 3.63x | d3cdf50b69893179 | 8119db5606e6fd10 |
| M=1793 g128 | 63.42 | 16.39 | 3.87x | 23e53dd3150ad4a0 | 3f9bb3bc435b7e39 |

Range 3.37x-3.89x, in family with #2394 (their Q6 measured 3.4x; Q8
moves two words per lane so the ceiling is Q6-class). Q8 digests differ
from tile by design: the bf16 product rounds the dequantized weight,
the same documented non-0-ULP property as the sibling routes. Tile
digests are unchanged with the kill switch set, so no existing path
moved.

## Generated-id parity contract (24/24, before the rebase)

8-bit Qwen3-4B (q8 g64, `~/scratch/qwen3-4b-8bit`, converted with
`mlx_lm convert`), greedy sampling (`make_sampler(temp=0.0)`),
`stream_generate(max_tokens=24)` on the B60, prompt "The theory of
general relativity predicts that":

- default-on ids and `MLX_OMARCHY_NO_QMM_INTEL_Q8=1` ids are identical:
  **24/24 tokens match** (ids [279, 15494, 374, 23175, ... 576, 2518],
  text " the universe is expanding, and this is supported by the
  observation of the redshift of light from distant galaxies. The").
- Measured with `~/scratch/wH4_q8_ids.py` on the branch-head wheel, both
  arms in fresh processes on the same device.

## Accuracy against a float64 reference (w71's request)

Measured on the B60 with a wheel built from `d80ea7daab`
(`mlx_omarchy-0.32.4.dev202612150028+d80ea7daab`), Mesa ANV pinned with
`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json`. N = K = 4096.
The reference is `x_f64 @ dequantize(w).astype(f64).T`, the same
reference for both arms; each arm runs in a fresh process and the env
picks the route. `p99 rel` is the 99th percentile of
`|err| / (|ref| + 0.01 * rms(ref))`. The plain `max_rel` is not reported:
it is dominated by outputs whose reference is near zero.

| case | tile max_abs | tile mean_abs | tile p99 rel | Q8 max_abs | Q8 mean_abs | Q8 p99 rel |
|---|---|---|---|---|---|---|
| M=512 g64 | 0.04615 | 0.005611 | 0.05866 | 0.03125 | 0.003602 | 0.003379 |
| M=512 g32 | 0.04707 | 0.005580 | 0.05846 | 0.03581 | 0.003595 | 0.003380 |
| M=512 g128 | 0.04978 | 0.005649 | 0.05972 | 0.03125 | 0.003593 | 0.003381 |
| M=1793 g64 | 0.04869 | 0.005597 | 0.05892 | 0.03125 | 0.003590 | 0.003382 |
| M=1793 g32 | 0.05192 | 0.005581 | 0.05857 | 0.03125 | 0.003594 | 0.003382 |
| M=1793 g128 | 0.04796 | 0.005647 | 0.05980 | 0.03914 | 0.003595 | 0.003380 |

The Q8 route is closer to the float64 product than the tile route on
every metric in every case. Its p99 rel (~0.0034) is below one bf16
half-ULP (2^-8 = 0.0039), i.e. the output rounding; the tile route's is
about 17x larger. The earlier 0.0625 figure was the difference between
the two arms, not either arm's error.

Commands (author scratch scripts): `wH4_ref_prep.py M gs`, then `wH4_q8_arm.py`
once per arm, then `wH4_ref_stats.py M gs`.

## Model contract at the PR head

Same wheel, 8-bit Qwen3-4B, both arms in fresh processes:

- Perplexity on a fixed 2000-token text (sha256 of the decoded text
  `400e5a80ff68f01bcd71de5079a1687f5456bf18cc3b1e58dd0e0af1a044e790`):
  mean NLL 0.03616150841116905 on both arms, identical to every printed
  digit. The text is repetitive on purpose (perplexity 1.0368), so this is
  an equality check between the arms, not a quality benchmark.
  `wH4_ppl.py`.
- 128-token greedy ids, identical 128/128 on both arms at both prompt
  lengths, no divergence:
  - 8-token prompt: ids sha256
    `94802eaefbe6bce523a00f2119e160f46ea11b69bb1147a7f4b6d2a65c8a426b`
  - 253-token prompt: ids sha256
    `d247b71625f80729e78e05aec5e7a8d3ba018ee020ff31a682749d6120baa577`
  - `wH4_gen128.py short|long`.

## CI test on hardware

`tests/test_qmm_prefill_intel_q8.py --require-runtime -v` on the B60 with
the same wheel: 3/3 OK (wiring, compile at QBITS 2/3/6/8, default arm
dispatches `QmmPrefillIntelQ8BF16` while the kill-switch arm does not,
both within tolerance of the float64 reference), rc 0.

## Shader compile surface

`glslc -O --target-env=vulkan1.3` compiles QBITS 2, 3, 6 and 8 variants
of `shaders/qmm_intel_q236_bf16.comp` clean (the Q8 branch touches only
the unpack section; the Q2/Q3/Q6 codegen is unchanged).
