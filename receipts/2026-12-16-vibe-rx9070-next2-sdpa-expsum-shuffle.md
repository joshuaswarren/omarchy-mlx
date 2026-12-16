# Receipt: GFX1201 (RX 9070) SDPA decode softmax barrier elimination — exp-sum tree hybrid (shared x3 + subgroupShuffleDown x5), 0-ULP

Date: 2026-12-16. Hardware: AMD Radeon RX 9070 (RDNA4 GFX1201, 56 CU) on
jwm2-linux, RADV via `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`,
greedy, EOS suppressed. Worked from a fresh branch `vibe/rx9070-next2` off
origin/main (f40b56153) on jw14m2-linux. Shader-only change in
`overlay/mlx/backend/omarchy/shaders/sdpa_decode_native_rope.comp` (the
`SdpaDecodeNativeRopeOutgateBF16Hd256` decode kernel, default-on for RADV
GFX1201 hd256 with k_len <= 7168). No pinned header touched:
`python3 proofs/verify_pin.py` 11/11 match (exit 0),
`python3 scripts/ci/fused_parity_gate.py check` exit 0.

## Change

The denominator (exp-sum) tree in the fused rope+SDPA decode kernel ran all
eight binary-tree levels (strides 128..1) in shared memory, one `barrier()`
per level plus two trailing barriers (after the row-max read and after the
normalizer read) = 10 barriers. New shape, bit-exact by construction:

- The tree runs on `s_qrow` (dead after the score loop) instead of `s_tree`,
  so the max tree's result stays intact and the barrier after the `row_max`
  read drops.
- On 32-lane devices (`apple` flag): cross-subgroup levels (strides
  128/64/32) stay in shared memory with one barrier each; the five
  in-subgroup levels (16..1) run as `subgroupShuffleDown`, called
  unconditionally by every lane (only the add is guarded) so lane t
  always receives lane t+stride's current value. Pairing and operand
  order are identical to the shared tree (lane t with lane t+stride,
  own value on the left) and the shuffle moves bits verbatim, so the
  total is bit-identical (float32 simulation of both reductions over
  random data: bit-identical; first build with guarded shuffle calls
  diverged — collective ops must not be predicated off, fixed before
  shipping). Non-32-lane devices (llvmpipe) keep the full eight-level
  shared-memory tree.
- Lane 0 writes the total to `s_qrow[0]`, one barrier, all lanes read it;
  the trailing barrier after the normalizer read drops because the probs
  loop touches only per-lane-owned `s_stream` slots.

Barriers per SDPA dispatch: 10 -> 5 in the denominator phase, minus 2
trailing = 7 fewer per workgroup. The max phase is untouched (that is
#2474's arm). The value/output phase has no internal barriers; the probs
barrier stays. Adds `GL_KHR_shader_subgroup_shuffle(_relative)`.

## 0-ULP parity (RX 9070, Qwen3.8-9B-Distill-mlx-4Bit)

- `scripts/token_parity_digest.py` greedy 64 ids: ctx 512
  `96dbd4421361af4643f9de49a10dff7bcd893fc2016ca48c29af118d58ee905f` and
  ctx 2048 `4107274daa809d635b0c1d5ab5586a006937929a21736b11d82437c608c4ad55`
  — identical before/after (diag wheels `diag.251b4a3` [code-identical to
  origin/main f40b56153] vs `diag.f40b561`).
- 64-token profile leg `ids_sha256_16` `deea6e6347ce531d` before and after.
- 16 interleaved 256-token ABBA legs: `ids_sha256_16` `b09e484e74f4037d` on
  every leg.

## Numbers (RX 9070, 64-token decode profile window, 122 steps)

| kernel | before | after |
|--------|--------|-------|
| ScaledDotProductAttention (602 calls) | 7.90 ms (13.1 us/call) | 6.40 ms (10.6 us/call) |
| window total | 129.2 ms | 123.4 ms |

SDPA kernel -19% per-call ticks; window -4.5% (other rows moved with ambient
noise between processes).

Interleaved ABBA, 8 cycles x (before, after), 256-token legs, Qwen3.8-9B:

| cycle | before | after | B/A |
|-------|--------|-------|------|
| 1 | 71.64 | 73.64 | 1.028 |
| 2 | 67.36 | 74.69 | 1.109 |
| 3 | 74.66 | 74.72 | 1.001 |
| 4 | 68.65 | 70.80 | 1.031 |
| 5 | 73.85 | 73.45 | 0.994 |
| 6 | 71.61 | 73.75 | 1.030 |
| 7 | 74.33 | 73.18 | 0.985 |
| 8 | 74.38 | 74.96 | 1.008 |

Means 72.06 -> 73.65 tok/s (+2.2%), medians 72.74 -> 73.69 (+1.3%), 6/8
cycles positive. Profile leg decode_tps 56.95 -> 59.14 (+3.8%).
