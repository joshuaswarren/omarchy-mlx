# GDN tiled decode: hoist the dead `mlx_order` runtime branch behind the `GDN_COMPOSED_ORDER` compile-time split, bit-identical, -20 instrs / -8 GPRs on G18G

`gated_delta_decode.comp` evaluated `params.flags & 512u` (raw_gates order) at
**runtime** inside two 128-iteration element loops, in both compiled variants of
the shader. The host sets bit 9 exactly when it dispatches the
`GDN_COMPOSED_ORDER` build of the same file, so each build carries one branch it
can never take: the default (tiled) build always sees `mlx_order == false`, the
composed build always sees `true`. The sibling decode shaders already split this
walk signature per build (`gated_delta_decode_perrow_pf.comp` takes no `g`/
`mlx_order` in its default `gdn_kv_walk`); this file was the outlier.

## Change

`overlay/mlx/backend/omarchy/shaders/gated_delta_decode.comp`: the two element
loops now carry the order select under `#ifdef GDN_COMPOSED_ORDER`, matching the
`_perrow_pf` convention. The default build keeps the false branch body; the
composed build keeps the runtime check as the numerics reference. Same
ascending dot order, same rounding sites, same dispatch rules and params ABI.
`overlay/tests/omarchy/gdn_decode_bench/` gains the standalone harness
(`gdn_decode_bench.c` + `run_bench.sh`) that drove the numbers below.

Compiled output on the bench's define set:

- `bf16` (default) build: SPIR-V shrinks; shaderdb on Apple M6 (G18G) reads
  **415 -> 395 instrs, 266 -> 255 alu, 3334 -> 3204 code size, 95 -> 87 gprs,
  445 -> 423 native** (`MESA_SHADER_CACHE_DISABLE=1
  AGX_MESA_DEBUG=shaderdb`).
- `composed` build: **byte-identical SPV** (sha256
  `c46cb29927594d9d495c398757b549312a9b2195ca2a85370e8585ff153461e8` before
  and after) — the transform is provably exact on that arm.
- `state_bf16` / `gqa` builds: same class of shrinkage.
- `spirv-val --target-env vulkan1.3` clean on all eight SPVs.

## Why it is bit-exact by construction

Host-side, `params.flags` bit 9 is set iff the Composed kernel entry is
dispatched; compile-side, `GDN_COMPOSED_ORDER` is defined iff that same entry is
built. The predicate is therefore a compile-time constant per build, so deleting
the untaken arm removes instructions without touching any value the surviving
arm computes. No rounding site, no accumulation order, no buffer layout moves.

## Evidence

- **Standalone parity**: `gdn_decode_bench` AB/BA, 6 blocks per config,
  argument order alternating, on Apple M6 (G18G B1): every leg reports
  `mismatches: y=0 hf=0` across bf16 (heads=16/64 x flags=0/8), statebf16,
  and gqa. The composed build is verified by SPV byte-identity plus a
  composed+raw dispatch leg (flags=8|512, exercises the f32 A_log path);
  the timing table below is bf16 only. stock-bf16 SPV sha256 `7d17a8c0`
  matches the decode.spv recorded in `receipts/2026-12-21-m1-gdn-scan` (#2685).
- **Live fused route**: `mx.fast.gated_delta_update` (T=1) and
  `mx.fast.gated_delta_update_raw` digests under the installed wheels are
  bit-identical stock vs cand (`y=f0aeabe1f088d4f6`, `s=dda8dcd1b53816f5`;
  raw `y=4a63239512995856`, `s=71ebede093262931`).
- **Model level**: `bench_decode.py` greedy 64-token run on
  mlx-community/Qwen3.5-4B-4bit (GDN hybrid; every GDN layer decode walks
  this kernel per token): `ids_sha256_16=6f127f2c7f5706d4` identical on both
  wheels, provenance `verified=match` on both arms.
- **Contract tests**: `tests/test_gdn_bitwise_parity.py` 4/4 offline legs on
  both wheels. Its runtime legs do not apply on G18G:
  `gdn_g18g_composed_default` composes the fused forward there on purpose
  (documented miscompute workaround), so legs 1-4 observe eager dispatches
  on stock and cand alike; the decode legs are covered by the fused-route
  digests above.

## Timing (informative — voided)

The only completed queue run (m6-host, Apple M6 G18G) was VOID-FOREIGN: a
resident inference server touched the host GPU during the window, so the µs
numbers below are directional, not receipt-grade. All four measured configs
landed consistent with a ~10–14% dispatch-time reduction:

| config | stock med µs | cand med µs | delta | wins |
|---|---|---|---|---|
| bf16 heads=16 flags=8 | 138.9 | 121.7 | -12.4% | 8/12 |
| bf16 heads=64 flags=8 | 227.1 | 196.9 | -13.3% | 12/12 |
| bf16 heads=16 flags=0 | 58.1 | 52.2 | -10.1% | 12/12 |
| bf16 heads=64 flags=0 | 226.1 | 196.9 | -12.9% | 12/12 |

A clean lab-queue timing leg on m1-host (G13G) was queued at receipt time;
the parity, shaderdb and SPV-identity results above do not depend on it. A
RADV row could not run: the bench selects an Apple/Intel adapter and the
guard's foreign check is host-wide regardless of the card the row claims.

## NOT CHECKED

- A non-voided ABBA wall-time table (see Timing above).
- Metal, T>1 prefill, recur32 and the coalesced/bf16a-untiled decode arms:
  untouched by the patch and out of scope.
