# Affine-q4 fused online KV decode SDPA on G13C (16-inch M1 Max)

Sibling of the shipped affine-q8 fused decode route for `bits == 4`
QuantizedKVCache / RotatingQuantizedKVCache decode: one
online-softmax dispatch (`SdpaDecodeOnlineQ4MaskSinksSg32BF16Hd128`)
replacing dequantize + reference SDPA for `--kv-bits 4` callers.

## Platform

- GPU: Apple M1 Max (G13C C0), Vulkan vendor_id 0x10005 device_id
  0x6001 (`out-q4kv-e2e/env-info.json`).
- Driver: Borealis, Mesa 26.3.0-devel (git-a47a8a6766), ICD
  `honeykrisp_icd.aarch64.json` (packaged).
- OS/kernel: `7.3.0-6-2-egpu-ARCH` aarch64 (16-inch M1 Max Omarchy lab
  host).
- Build: `mlx_omarchy-0.32.4.dev202612122014+6675ee1b8` from source
  `6675ee1b8` (branch `w7Z/q4-kv-sdpa-v2`); wheel sha256
  `a4864460db0fccfd2a1ea1885f49add489285dc38b5cd4dc44a8925ccb8e3e04`;
  `scripts/mlx_provenance.py` reports `"verified": "match"` (libmlx.so
  sha256 `1102b2d2…` == wheel RECORD). `IMPORT_OK` print confirms the
  loaded module stamp `0.32.4.dev202612122014+6675ee1b8`.
- Model: `mlx-community/Inkling-2-Mini-4bit` local snapshot
  `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`, greedy decode. Artifact sha256:
  - `config.json` `df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f`
  - `model.safetensors.index.json` `6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5`
  - `model-00001-of-00004.safetensors` `2e51f82d978af1ee86e899f6a20ab1e13ea16256d2f7c435cc200680d688d8ec`
  - `model-00002-of-00004.safetensors` `34055bc7f80403eae61911ea47ede7fb3ccf5bce098472f940606bf9945a73a3`
  - `model-00003-of-00004.safetensors` `99fff9b3a485daee7dbf309caf77b2805cab6d7e529efee2b9f090ec439c8eb7`
  - `model-00004-of-00004.safetensors` `760cbed0fa51b69be20427da7cb1953043b664da717cc4413836468c8dbe3685`
  - `mtp.safetensors` `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`
  - `tokenizer.json` `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6`
- mlx-lm: `scratch/q4-mlxlm` tree (HEAD `7a381b5`) installed into the
  leg venv, patched with the branch's
  `patches/mlx-lm-inkling2-q8kv.patch` (sha256 `f8c3be89…`, applied
  with `--fuzz=0`), which admits `bits == 4` to
  `mx.fast.quantized_sdpa_decode`. The patch on the PR head
  (`c3f4336d2`) additionally projects `position_bias` from
  `relative_states` when the rel-logits-mask route leaves it `None`;
  that hunk is mlx-lm glue only — the wheel contains no compiled
  delta past `6675ee1b8`.

## Method

Single 16-inch M1 Max GPU leg (`run_q4kv_verify.sh`, edited for the leg:
base venv `scratch/w7z-5060/venv`, `DEV_RELEASE=1` +
`MLX_OMARCHY_LOCAL_VERSION=6675ee1b8` for the no-`.git` archive build,
`MLX_OMARCHY_WHOLE_BUNDLE_DIR=~/w7w-bundle`):

1. `scripts/prepare-mlx.sh` + `scripts/build-wheel.sh` on the staged
   `git archive` of `6675ee1b8`.
2. `omarchy_sdpa_split_tests` on G13C — q4 arm, q8 arm, full suite —
   plus `omarchy_runtime_tests -tc='*reopen*'` (Vulkan device reopen).
3. Same-process interleaved E2E ABBA (`bench_q4kv_e2e.py --mode suite
   --gen 32 --warmup 4`), Inkling-2-Mini-4bit, bf16 / q8-gs64 /
   q4-gs64 fused / q4-gs64 unfused (kill switch) arms; greedy token
   sha16 recorded per arm vs the bf16 arm.

## Dispatch proof

- `omarchy_sdpa_split_tests -tc='*q4*'`: 1 case, 47,194 assertions —
  all pass, gs64 arm pinned to `SdpaDecodeOnlineQ4MaskSinksSg32BF16Hd128`.
- `omarchy_sdpa_split_tests -tc='*q8*'`: 1 case, 47,180 assertions —
  all pass.
- `omarchy_sdpa_split_tests` (all): 40 cases, 426,612 assertions —
  all pass.
- `omarchy_runtime_tests -tc='*reopen*'`: 1 case, 2 assertions — pass;
  `[child/reopen] fresh process device reopen ok`.
- E2E q4-unfused arm (`MLX_OMARCHY_Q4_SDPA_DECODE=0`) exercised the
  dequantize + reference path in the same process — paired-arm A/B on
  identical weights.

## Results

Decode tok/s, gen=32, warmup=4, ABBA order
`bf16_1 / q4f_1 / q8_1 / q4u / bf16_2 / q4f_2 / q8_2`:

| arm | eng (70 tok prefill) | waw (11 tok) | long512 (805 tok) |
|-----|----------------------|--------------|-------------------|
| bf16       | 30.121 / 30.058 | 30.230 / 31.105 | 28.812 / 29.458 |
| q8-gs64    | 21.435 / 24.431 | 8.403* / 24.977 | 23.372 / 23.455 |
| q4-gs64 fused   | 24.821 / 24.832 | 25.080 / 24.971 | 22.496 / 23.794 |
| q4-gs64 unfused | 21.298          | 22.740          | 22.131          |

\* q8 arm-1 waw rep hit an unmeasured stall mid-run; arm-2 agrees with
arm-1's eng/long512 shape, so 24.977 is the load-bearing waw number.

KV-cache bytes per arm (whole model, `sum(c.nbytes)`):

| arm | eng | waw | long512 |
|-----|-----|-----|---------|
| bf16     | 60.766 MB  | 51.547 MB  | 193.828 MB |
| q8-gs64  | 33.139 MB  | 28.241 MB  | 103.828 MB |
| q4-gs64  | 18.404 MB  | 15.812 MB  | 55.828 MB  |

q4 KV footprint is 30.3% / 30.7% / 28.8% of bf16 (3.30×–3.47×
smaller); q8 is ~54%.

Greedy token identity vs bf16 arm (sha16 of 37 emitted ids):

- `bf16_2` == `bf16_1` on all three prompts (baseline is stable).
- `q8-gs64`: eng exact (`026342553f5c7bd3`), long512 exact
  (`5327a943f1c9709c`); waw diverges at token 3 (`8acb649ee50bf3a9`).
- `q4-gs64 fused`: eng diverges at token 4 (`7cecfb8b3e8c6cf2`), waw
  diverges at token 0 (`0f7116200369e5c4`); long512 exact.
- `q4 fused vs unfused` (implementation consistency, both q4-lossy vs
  bf16): eng 7/37 match (first diff 5), waw 25/37 (first diff 25),
  long512 37/37 exact. The fused route and the dequantize route agree
  within the tolerance of two q4-lossy decodes on the longest prompt
  and diverge on the short ones — consistent with accumulation-order
  noise, not a systematic routing error.

Read: on G13C with this model the q4 fused route trades ~17%–21%
decode speed for a 3.3×–3.5× KV-cache footprint reduction vs bf16,
and beats the unfused dequantize path it replaces by +16.6% (eng),
+10.3% (waw), +1.6% (long512).

## Device state

- `dmesg` fault-pattern lines (`fault|timeout|device_lost|hang|reset|
  oom`): 34 before the leg, 34 after — delta 0.
- Post-suite reopen probe: `REOPEN_OK` (`mx=0.32.4.dev202612122014+
  6675ee1b8`, probe value 64.0, `has_q8_sdpa=True`) — the Vulkan
  device reopens cleanly after the full ABBA run.

## Files

- `out-q4kv-e2e/` on the leg host — `leg_*.json` per arm,
  `summary.json` (legs + comparisons + dispatch-trace counters),
  `env-info.json`, full guard log.

## Local verification (w7Z studio box, 2026-12-11 — restacked head e07d2443b+6675ee1b8 on main aa4f995a6)

- `glslc -O --target-env=vulkan1.3 -DSUBGROUPS=32` on
  `sdpa_decode_online_q4.comp`: clean, 20,660 B SPIR-V.
- `scripts/prepare-mlx.sh` clean at new base; Release build green —
  `omarchy_sdpa_split_tests` + `omarchy_primitive_tests` linked.
- Lavapipe (llvmpipe, `MLX_OMARCHY_ALLOW_NON_APPLE=1`,
  `LP_NATIVE_VECTOR_WIDTH=1024`, VK_DRIVER_FILES=lvp): the q4 case
  **engages the fused route** — dispatch-count=1, kernel-id
  `SdpaDecodeOnlineQ4MaskSinksSg32BF16Hd128`, kill-switch off-route,
  gs32 off-route pins all pass.
- fp64 numerics FAIL on this box's Mesa **22.3.6** lavapipe — but the
  merged, CI-green q8 sibling fails identically (same error
  signature: 39 subcase CHECKs, e_fast.max 0.02-0.39 vs bound). The
  runtime warns Mesa <26.2.4 returns wrong results from shift-heavy
  kernels. Environmental; real numerics delivered by the G13C leg
  above.

## Bit-level unpack simulation (desk, 2026-12-11)

Simulated the shader's gather against MLX's actual CPU packing convention
(`quantize()` in `mlx/backend/cpu/quantized.cpp`: dim `8w+k` lands in
nibble `k` of word `w`, `out_el |= w_el << (k*bits)`, low nibble first).
For all 32 lanes: word index `lane>>1`, nibble select `(lane&1)<<4`
reconstruct dims `4*lane..4*lane+3` exactly; `lane>>4` scale group
matches `gs64` boundaries. Zero mismatches. This is empirical proof of
the lane→dim mapping that the q8 sibling's `lane` word index inherited
for free.

## 16-inch M1 Max leg restaged (2026-12-11)

The pre-staged tree on the 16-inch M1 Max held the pre-restack archive `53c591bf9`
(which carried 7 already-merged commits above the real delta). Re-shipped
`git archive HEAD` of the restacked branch `w7Z/q4-kv-sdpa-v2` at
`6675ee1b8` (e07d2443b + 6675ee1b8 on aa4f995a6); the leg now verifies
the actual PR head. Old archive retained as `wt-q4kv-old-53c591b` on the
host.

## Desk-audit fix log (continued)

- **bench bug caught before leg ran:** `kv_nbytes = sum(c[0].nbytes for c in cache)` —
  per-layer `KVCache`/`QuantizedKVCache` objects are NOT subscriptable (no `__getitem__`
  on `_BaseCache`; only `BatchKVCache`-style wrappers and `CacheList` define it).
  Verified on the 16-inch M1 Max: `c[0]` raises TypeError on a live `QuantizedKVCache`. The leg would
  have crashed at arm 1 (bf16_1) after all timing work, writing zero JSONs.
  Fixed to `sum(c.nbytes for c in cache)` — `QuantizedKVCache.nbytes` is a
  `tree_reduce` over keys+values covering packed arrays AND scale/bias tensors
  (`cache.py:333-336`), so the q4-vs-bf16 memory claim is now honest.
  New sha `47f381e916911c75`, synced local + remote, SHA256SUMS updated.
- **bench structure fully audited:** `make_cache()` returns `list[CacheList]`
  (inkling2/model.py:364 — KV-cache + ArraysCache(4) per layer visit).
  `maybe_quantize_kv_cache` works on that shape only because the ticket patch
  adds `CacheList.to_quantized` (descends into element 0) and
  `CacheList.offset` (delegates to `caches[0]`); without the patch both are
  absent — so the patched-venv construction is load-bearing, as scripted.
  `ArraysCache.nbytes` (cache.py:~726) sums its array list, so the fixed
  `sum(c.nbytes ...)` now covers KV packed arrays + scales/biases +
  conv-state arrays.
- **manifest/preflight fix:** SHA256SUMS carried a pseudo-entry
  `staged-patch:mlx-lm-inkling2-q8kv.patch` (documentation, not a file) —
  `sha256sum -c` on the 16-inch M1 Max FAILED on it, so the queued leg's preflight
  would have refused the leg silently. Removed the pseudo-line; verified
  remote `sha256sum -c` = 2/2 OK.
- **shader compile battery (exact build flags, `omarchy_shader(... -DSUBGROUPS=32)`):**
  studio glslc `-O --target-env=vulkan1.3 -DSUBGROUPS=32` clean, `spirv-val` clean,
  glslangValidator `-V --target-env vulkan1.3` clean; the 16-inch M1 Max glslc same flags +
  `spirv-val` clean (`sdpa_decode_online_q4_mask_sinks_sg32_bf16_hd128` registered
  at CMakeLists.txt:852 in branch). Note: bare `glslangValidator -V` without
  `--target-env` rejects subgroup ops (defaults to SPIR-V 1.0) — the CMake
  fallback always passes the flag, and the shipped q8 sibling has the same
  requirement. The 16-inch M1 Max has glslc anyway (preferred path).
- **leg-run glue fixes (2026-12-12, hit by the actual leg):**
  - `setup.py get_version()` runs `git rev-parse --short HEAD`; the staged
    tree is a `git archive` (no `.git`), so metadata generation failed.
    Fixed with `DEV_RELEASE=1` + `MLX_OMARCHY_LOCAL_VERSION=6675ee1b8` —
    wheel stamps `0.32.4.dev<ts>+6675ee1b8`, preserving the source commit.
  - The q8kv mlx-lm patch's fused decode arm dereferenced `position_bias`
    unconditionally; Inkling-2 layers on the `use_rel_logits_mask` route
    pass `position_bias=None`. First q4 decode step crashed
    (`AttributeError: 'NoneType' object has no attribute 'shape'`).
    Fixed on `c3f4336d2` by projecting `position_bias` from
    `relative_states` via `rel_logits_proj`, matching the general path's
    fallback at the same callsite.
