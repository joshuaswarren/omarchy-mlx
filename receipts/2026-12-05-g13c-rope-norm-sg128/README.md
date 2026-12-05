# Apple M1 Max (G13C): single-input FastRopeNormSg128BF16 — zero-barrier subgroup twin of FastRopeNormBF16W128

## Summary

Adds `FastRopeNormSg128BF16` (`shaders/fast_rope_norm_sg128_bf16.comp`), the
single-input fused bf16 RMSNorm + full-width half-split RoPE twin of the
paired `FastRopeNormPairSg128BF16` recipe: a 256-thread workgroup = 8 x
subgroup-32, one 128-element row per subgroup, the same exact
`subgroupShuffleXor` 128-element butterfly tree reduction (0-ULP
bit-identical to `FastRopeNormBF16W128`), zero barriers, zero shared
memory, eight rows per workgroup.

The shipped `FastRopeNormBF16W128` runs one 128-thread workgroup per row
with an ~8-barrier shared-memory tree; at prefill row counts it also hits
the 65535-workgroup dispatch cap and splits (65536 q-rows -> two
dispatches). Sg128 cuts the grid /8 (8192 workgroups, one dispatch) and
removes every barrier.

Admitted at the fused `rope_rms_norm` dispatch only when `dims == 64`
(full rotary, head_dim 128), non-traditional, non-passthrough,
`count > 64` (decode row counts keep the measured Apple path),
`BASIC|SHUFFLE` subgroup ops, and every word-indexed offset/stride is
element-even. `MLX_OMARCHY_ROPE_NORM_SG128=0/1` overrides; default on for
G13C via `rope_norm_sg128_default_part`.

## Hardware & Environment

- Device: Apple M1 Max (G13C C0), Vulkan api 1.4.363, Mesa/Borealis
  driver 26.2.99 (system `asahi_icd.aarch64.json`)
- OS / Kernel: Arch Linux ARM64, `7.3.0-2-20261110.1-lab-ARCH`
- Host: Apple M1 Max (G13C)
- Wheel: `mlx_omarchy-0.32.4.dev202612051228+c2612c308`, built from
  branch `w9D/rope-sg128` @ `c2612c308` (scripts/build-wheel.sh);
  install verified per arm by `mlx.core.__version__` stamp assert
  (run_abba.sh fails closed on a mismatched wheel)
- Python: `3.14.10`, `mlx_lm 0.31.3` (`stream_generate`, greedy)
- Model: `mlx-community/Qwen3-4B-Instruct-2507-4bit`, snapshot
  `50d427756c6b`, index sha256
  `388d811b8b7c2608dd04cce1bcb04a8bf715d19b42790894e6d3427ff429a777`
- GPU serialized under `/tmp/m1-gpu.lock`

## Interleaved ABBA x3 (`MLX_OMARCHY_ROPE_NORM_SG128=1` vs `=0`, greedy 12-token text sha identical every arm)

| bench | Sg128 on | off (`=0`) | delta |
|---|---:|---:|---:|
| prefill2048 | 641.05–643.20 tok/s (med 641.4) | 636.61–640.35 (med 638.8) | **+0.4%** |
| prefill512  | 653.31–657.36 (med 655.0) | 650.57–651.28 (med 651.0) | **+0.6%** |
| decode      | med ~90 tok/s | med ~90 tok/s | neutral (count<=64 keeps the Apple path) |

shas: pf2048 `df2507606165abbc` (all 6 arms), pf512
`7be82017cd268757` (all 6 arms).

## Routing (release-visible `MLX_OMARCHY_TRACE_DISPATCH`, pf512 run)

- `=1`: 71 dispatches of `kernel=1139` (`FastRopeNormSg128BF16`), zero
  `kernel=770`. Sample: `DISPATCH kernel=1139 count=3944 gx=493` —
  `3944/8 = 493`, grid /8 confirmed live in the model path.
- `=0`: 71 dispatches of `kernel=770` (`FastRopeNormBF16W128`), zero
  `kernel=1139`. Sample: `DISPATCH kernel=770 count=3944 gx=3944`.
- Enum values in the measured wheel: `FastRopeNormSg128BF16` = 1139,
  `FastRopeNormBF16W128` = 770. Post-rebase onto `ab5ab9652`:
  `FastRopeNormSg128BF16` = 1143, `Count` = 1144. Values shift on
  rebases; the kernel-name table is emitted from the loaded binary.

## Honest read on magnitude

The earlier pf2048 stratum map placed `FastRopeNormBF16W128` at ~18.9% of
prefill via inter-dispatch host-stamp deltas on the diag wheel. The ABBA
shows the true e2e win is ~+0.5%: those deltas counted GPU-queue
backpressure at the dispatch boundary, not kernel execution — the
rope+norm traffic is ~1.5 GB of bf16 per prefill, DRAM-bound at ~6 ms
total, not ~700 ms. The kernel is still a strict improvement: identical
bits, fewer launches, no barriers, no 65535-cap split.

## Verification

- Doctest `FastRopeNormSg128BF16 is bit-identical to
  FastRopeNormBF16W128` (T=64, 32 heads, D=128, fused single-input
  call): asserts `last_dispatched_kernel` = W128 under `=0` and Sg128
  under `=1`, then `expect_bit_exact`. Passed on G13C hardware
  (262,147 assertions).
- Bit-identity by construction: `tree_sum_128` performs the identical
  association as the shared-memory tree at every stride; rope output
  math ported line-for-line from `fast_rope_norm.comp` incl. the
  flag-16 unit-weight path; x stays in registers across the reduction
  with `precise` on the multiply chain (same recipe as the proven pair
  kernel).
- Shader compiles clean under both `glslc` and `glslangValidator`.

## Commands

Exact bench invocation (per arm, run under the GPU lock):

```bash
exec 9>/tmp/m1-gpu.lock && flock 9
export MLX_OMARCHY_NO_MLXLM_WARNING=1
# arm arm={on,off} -> MLX_OMARCHY_ROPE_NORM_SG128={1,0}
MLX_OMARCHY_ROPE_NORM_SG128=1 PF_TOK=2048 GEN_TOK=12 python3 bench.py
# bench.py: mlx_lm.load("mlx-community/Qwen3-4B-Instruct-2507-4bit"),
#   then mlx_lm.stream_generate(prompt, max_tokens=12, greedy);
#   prints ARM_RESULT pf_tps gen_tps sha.
# Prompt construction (exact, from bench.py):
#   base = "The history of the apple orchard spans centuries of
#     careful cultivation, grafting, and selection of cultivars
#     suited to the local climate. "
#   ids = tk.encode(base); while len(ids) < PF_TOK: ids += ids
#   prompt = tk.decode(ids[:PF_TOK])
```

Full ABBA loop: for `pf in 2048 512`, 3 reps of `on off` (ABBA
interleaved), each arm a fresh process (fresh model load, fresh Vulkan
device open/close) — 12 runs total.

Routing trace: `MLX_OMARCHY_TRACE_DISPATCH=1 ... 2>trace.err` emits
`[rtmod] DISPATCH kernel=<enum> count=N gx=G` per dispatch.

### Thermal procedure

- Arms interleaved on the same wall clock (on off on off ...), so slow
  thermal drift averages into both arms equally; deltas are arm-vs-arm,
  not cold-vs-hot.
- `/tmp/m1-gpu.lock` held for the whole run — no other GPU job on the
  host for the duration.
- Host idle-thermal baseline before the run: SoC thermal zones
  57–66 °C (linux `thermal_zone*/temp`, no GPU zone exposed on this
  driver — CPU zones are the ambient proxy; under load they rise
  equally in both arms).
- Each arm is a separate process (model load + 12-token generate); the
  ~90 s per-arm cycle keeps sustained die temperature out of the
  thermal-throttle band on the M1 Max.

### Device reopen result

Vulkan device close/reopen verified clean on the measured wheel: a
`matmul` probe ran `7.0` both before and after `mx.clear_cache() +
gc.collect()` in-process, and every ABBA arm (12 process launches, 12
device open/close cycles) completed with zero Vulkan errors. The
packaged Honeykrisp ICD reported no supported device and fell back to
the system `asahi_icd.aarch64.json` (recorded at line 1 of every arm's
stderr).
