# Inkling-2 decode attention computes its own head norm: 40 fewer waves per token, bit-identical

Date: 2026-12-10. Machines: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-6-2-egpu-ARCH` (`linux-aurora
7.3.0.aurora6-1`), firmware OS 13.5, system firmware 26.6.2, m1n1 1.0.0b18-g3f0fcc9d; 13-inch M1 MacBook Pro (G13G),
kernel `7.3.0-6-1-ARCH` (`linux-aurora 7.3.0.aurora6-1`). Both run the Vulkan driver `vulkan-aurora
1:26.3.0_devel.20261207.236187.ea19aab59df4-3` (Borealis, API 1.4.363). Model: `mlx-community/Inkling-2-Mini-4bit`.
mlx-lm 0.32.0 with each tree's patch series.

## Change

On each of the 40 sliding-layer passes of an Inkling-2-Mini decode token, attention ran as a chain: the Q/K/V/rel
head norm with the K/V short conv (`InklingQkvrNormSg32KvConvBF16`) and the rel-logits mask in one wave, then the
single-ms decode SDPA with the sigmoid gate in the next. The SDPA waited one wave for the head norm.

`mx.fast.inkling_conv_sdpa_decode` takes the raw projections, the conv operands and the cache rows before the token.
Its kernel `SdpaDecodeSingleMsSelfNormBF16Hd128` is the single-ms decode SDPA with a prologue that forms the
normalized q head, the current key and value, and the rel head, with the head norm's lanes and expressions; every
key adds its rel-logits mask value. The model still runs the head norm and the cache update for the token's cache
row and conv states, but nothing in the token's graph waits for them.

## The first build (8b17dcf) and its two defects

`cs-ab.sh`, `cs-ab.log`: waves per decode token 709 to 669 and the logits of a whole-prompt prefill and 24 decode
steps bit-equal, but decode ran 3.4 to 4.6% slower (d 19.146, 18.968 against e 18.455, 18.398 ms per token on chat)
and the chat token digest differed between the arms.

- Tokens. Chat token 38 differed only when the prompt was prefilled the way mlx-lm's `generate_step` does it, all
  prompt tokens but the last, then the last as a one-token step (`cs-dbg2.log`: sync-split and generate_step differ,
  sync-whole and pipe-argmax do not). One fused call differed from the unfused step, offset 32 (`cs-dbg3.log`), and
  a one-ulp search matched it to the normalized q, head 16, dim 1, one bf16 ulp apart (`cs-dbg4.log`). The NIR of
  the two kernels (`cs-dump.sh`, `nir-excerpt.txt`) shows why: the head norm computes the sum of squares of a lane's
  8 products as one reassociated fma chain (w0, z0, y0, x0, w1, z1, y1, x1), while in the fused kernel the same
  source is marked exact (glslang propagates `precise` backward from the SDPA tail) and keeps x, y, z, w per dot
  product. That product sat on a bf16 tie, so the two orders rounded apart.
- Speed. Dispatch-mode GPU profile (`cs-prof.sh`, `cs-prof.log`): the self-norm SDPA took 67.2 us per call against
  34.3 us for the outgate SDPA it replaces and 30.0 us for the mask. Its key loads sat behind a per-key branch on
  the current key, and the inline rel mask loaded one projection value per fma step.

## Fixes

- 4093d9dc: `shaders/inkling_sum_sq.h`, `inkling_sum_sq8(v0, v1)`, the sum of squares as one `precise` fma chain in
  the head norm's compiled order. The head norm (q, k, v) and the self-norm prologue both use it, so both kernels
  form the same bits. `tests/test_inkling_conv_sdpa_decode.py` adds the head-16 tie row as a case.
- 4c66f6a1: the current key loads cache row 0 and drops it, so every key load issues without a branch; the warp that
  owns the current value adds it after its cache rows, in the same order; the rel width 16 loads all projection
  values before the first add. The plain and outgate SPIR-V stay byte-identical.

## Builds

Release wheels built on the 13-inch M1 by `rb-build.sh` (`rb-cs2.log`, `rb-cs3.log`):

| Side | Commit | Wheel |
|---|---|---|
| m (main) | 66561d4d | `mlx_omarchy-0.32.4.dev202612102311+66561d4` (`4c8c6fcc94ffe559`) |
| d, e (#2114) | 4c66f6a1 | `mlx_omarchy-0.32.4.dev202612102323+4c66f6a` (`8482f1ef3873953f`) |

d is the default; e sets `MLX_OMARCHY_INKLING_CONV_SDPA=0`, which keeps the chain. The first build's wheel was
`mlx_omarchy-0.32.4.dev202612102212+8b17dcf` (`8d23a1b1b1e2117d`).

## Results

13-inch M1 (`cs-test.sh`, `cs-test.log`): `tests/test_inkling_conv_sdpa_decode.py` fails on 8b17dcf on the q tie
case only (`{'S': 33, ..., 'q_tie': True, 'equal': False, 'differ': 2, ...}`, the q value still 0xbeb6) and passes
on 4c66f6a1; `tests/test_inkling_relmask_norm.py` passes on 4c66f6a1; the captured 16-inch call replays with no
head differing (`cs_repro.py`).

16-inch M1 Max (`cs-ab2.sh`, `cs-ab2.log`):

- Waves per decode token (`c3-waves-*.log`): d 669, e 709; dispatches 966 and 1006. d runs the self-norm SDPA on all
  40 sliding layers.
- d against e along mlx-lm's prefill split, in one process, for the three decode prompts, the last prompt token and
  64 decode steps each (`probe_flag3.py`, `c3-flag3.log`): 0 of 65 logits steps differ on every prompt.
- e and d against m (`probe_sbits.py`): 0 of 162 op cases and 0 of 25 logits steps differ, tokens equal
  (`c3-bits-me.log`, `c3-bits-md.log`). The shared sum-of-squares order leaves main's logits unchanged.
- The call that differed at 8b17dcf replays with no head differing (`c3-repro.log`).
- Decode, one process per arm, 3 prompts x 3 rounds x 64 tokens, the die cooled to 80 C before each process. Process
  medians in ms per token, first in the order d, e, m, m, e, d (`c3-i-*.log`), then d, e, e, d, d, e, e, d
  (`cs-ab3.sh`, `cs-ab3.log`, `c4-i-*.log`):

| Prompt | d (6 processes) | e (6 processes) | m (2 processes) | d / e |
|---|---|---|---|---|
| chat | 18.374, 18.317, 18.337, 18.337, 18.206, 18.420 | 18.563, 18.508, 18.600, 18.575, 18.388, 18.392 | 18.728, 18.531 | 0.9907 |
| code | 18.411, 18.318, 18.332, 18.386, 18.200, 18.369 | 18.567, 18.522, 18.648, 18.469, 18.373, 18.351 | 19.522, 18.517 | 0.9918 |
| eng | 18.405, 18.323, 18.349, 18.360, 18.219, 18.428 | 18.629, 18.524, 18.968, 18.498, 18.369, 18.368 | 19.059, 18.554 | 0.9886 |

d / e is the ratio of the means: 152 to 212 us per token less. Main's second process ran as e does; its first ran
slow on code and eng. All 14 processes of each prompt produce one token digest (`check_digests.py`,
`digests-all.log`).

## Files

- `cs-ab.sh`, `cs-ab.log`: the first build on the 16-inch M1 Max.
- `cs-dbg.sh`, `cs_dbg.py`, `cs-dbg.log`, `cs-dbg2.sh`, `cs_dbg2.py`, `cs-dbg2.log`, `cs-dbg3.sh`, `cs_dbg3.py`,
  `cs-dbg3.log`, `cs-dbg4.sh`, `cs_dbg4.py`, `cs-dbg4.log`: the token divergence traced to one call and one value.
- `cs-dump.sh`, `nir-excerpt.txt`: the two kernels' NIR for the sum of squares on the 13-inch M1.
- `cs-prof.sh`, `cs-prof.log`: the first build's GPU profile.
- `rb-build.sh`, `rb-cs2.log`, `rb-cs3.log`: the wheel builds.
- `cs-test.sh`, `cs-test.log`, `cs_repro.py`: the tests and the replay on the 13-inch M1. The guard row checked the
  sha256 of the replay input before the run; its sha256 line in the log used the wrong directory.
- `cs-ab2.sh`, `cs-ab2.log`, `c3-waves-*.log`, `probe_flag3.py`, `c3-flag3.log`, `c3-bits-*.json`,
  `c3-bits-me.log`, `c3-bits-md.log`, `c3-repro.log`, `c3-i-*.log`, `cs-ab3.sh`, `cs-ab3.log`, `c4-i-*.log`,
  `check_digests.py`, `digests-all.log`: the 16-inch M1 Max runs of 4c66f6a1.
- `decode_steady.py`, `wave_count.py`, `probe_sbits.py`: the decode, wave-count and bits probes the runs call.
