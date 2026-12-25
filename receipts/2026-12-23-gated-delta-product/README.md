# Fused Gated DeltaProduct with a rectangular state

2026-12-23. `mx.fast.gated_delta_update` takes any number of (k, v, beta) steps
per query token and a state of `Dk x Dv`, with `Dk` 64 or 128 and `Dv` any
multiple of 32. One shader source covers NemoChonk-Nano (128 x 64, 3 steps, 24
heads) and Dory 2.0 4B (64 x 32, 3 steps, 96 heads).

Kernel commit `123a5fac1`. Measured builds: `123a5fac1` and `3139ebea9` (the same
commit merged with main at `1e0d29b1c`). Both compile the two product shaders to
the same bytes. Later merges with main change no line of this kernel or its route.

| Host | GPU | Kernel | Driver |
|---|---|---|---|
| 16-inch M1 Max | G13C C0, 32 cores | 7.3.0-6-2-egpu-ARCH | Mesa 26.3.0-devel git-a47a8a6766, `libvulkan_asahi.so` sha256 `e3f6055c...` |
| 13-inch M1 | G13G B1, 8 cores | 7.3.0-6-1-ARCH | `libvulkan_aurora.so` sha256 `c45a3a68...` |

## Recurrence

Per head and token, with state `S` [Dv, Dk]:

    S = g S
    for i in 0 .. R-1:   S = S + beta_i (v_i - S k_i) k_i^T
    y = S q

`q` arrives already scaled by `1/sqrt(Dk)`, as it does for one-step GDN.

## Bit parity

The reference is a scalar f32 loop on the host. Dot products are ascending-`Dk`
chains with each product rounded on its own; the state update is one fused
multiply-add. Vulkan lets a device round `fma()` once or twice, so the test takes
an exact match to either form and no tolerance. Apple GPUs round once, lavapipe
twice.

Twelve shapes: R = 1, 2, 3; T = 1, 4, 5, 70; states 128 x 64, 64 x 32, 128 x 128
and 64 x 64; shared key heads; batches of 2. Output and final state are compared.

| Device | Build | Bits different |
|---|---|---:|
| M1 Max (G13C) | `123a5fac1`, `3139ebea9` | 0 |
| M1 (G13G) | `123a5fac1`, `3139ebea9` | 0 |
| lavapipe, aarch64 | `123a5fac1` | 0 |

The dispatch trace names the product kernel in every unbatched case. Five
hand-made faults each fail the test: decay on every step, readout after the first
step, a fixed four row blocks, the one-step backward taking a three-step call, and
the raw-gate route keeping several steps.

## Unchanged paths

- The two shipped builds of `gated_delta_prefill.comp` compile to the same SPIR-V
  before and after the change.
- The GDN correctness suite passes 13 of 13 cases (2019 checks) on both machines.
- Other suites have failing checks on these machines. Main at `29fcbe5af`, built and
  run the same way, fails the same checks with the same values:

| Suite | M1 Max, branch and main | M1, branch and main |
|---|---:|---:|
| `gdn_gqa_bf16a` | 7 of 208 | 0 of 208 |
| `gdn_decode_batch` | 2 of 76 | 4 of 76 |
| `fast_ops` | 3 of 76 cases throw | 3 of 76 cases throw |

- `gdn_conv_delta` fails one case (10 of 717 checks) at `3139ebea9` on both machines.
  It was not run on main. The checks read a default mode from `device.h`, which this
  branch does not change.

## Speed on the 13-inch M1, as ratios

One wheel (`3139ebea9`). Composed is `MLX_GATED_DELTA_FALLBACK=1`, the separate
operations these shapes used before. Each leg is a new process; 8 pairs in
alternating order; each value is the median of the calls after the first.

The host was not idle: load average 2.2 to 3.2, no settle. Only the ratios are
reported. They time this one operation, not a model.

| Shape | Tokens | Median speedup | Lowest and highest pair | Pairs won |
|---|---:|---:|---:|---:|
| NemoChonk, 24 heads, 128 x 64 | 1 | 4.7x | 3.7 to 6.6 | 8 of 8 |
| NemoChonk | 32 | 14.5x | 12.4 to 22.4 | 8 of 8 |
| NemoChonk | 256 | 38.8x | 32.5 to 39.6 | 8 of 8 |
| Dory 2.0, 96 heads, 64 x 32 | 1 | 5.3x | 5.2 to 5.5 | 8 of 8 |
| Dory 2.0 | 256 | 33.7x | 28.4 to 36.7 | 8 of 8 |

At 2048 tokens (6144 steps in one dispatch) both shapes finish with no GPU timeout.

Each arm gives one digest per shape across all pairs. The two arms' digests differ:
the composed operations sum the dot products in another order. Against the same host
reference they stay within 0.02 on the output and 2e-4 on the state, and the kernel
is exact.

Three earlier attempts at an idle-host run recorded nothing: load stayed above the
start limit.

`ratios-g13g.json` holds every leg. Command: `python gdp_bench.py ratios-g13g.json 8`.

## Not measured

Speed on M1 Max and every other part, whole-model speed, and quality on a real
checkpoint. Apple M6 keeps the composed operations.
