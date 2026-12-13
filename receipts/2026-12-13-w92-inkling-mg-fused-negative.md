# InklingMessageGate pre_down→post single-dispatch fold: bit-exact, −4.9% on B60 (falsified)

Lane: w92. Commit: `d1b1df4ba` (`w92/inkling-mg-fused`), on `a12e4a03e` +
`7bd0680d2` (main). Gate: `MLX_OMARCHY_INKLING_MG_FUSED` — **default OFF
everywhere; stays off** (this measurement is the reason).

## Hypothesis

The `InklingMessageGatePreDownR2Vec4Sg32BF16 →
InklingMessageGatePostR64Vec2Sg32F32` pair is the largest same-producer
serial adjacency in Inkling-2-Mini decode (~106 pairs/token on B60). Post
reads all 64 bf16 states the pre writes — an all-to-all edge inside the
pair, so fusing needs either a cross-WG order or redundant recompute.
Fusing them into one dispatch removes ~106 serial positions/token and
their dependency barriers.

## Implementation

`inkling_message_gate_fused_sg32.comp`: 32 WGs × 256 threads. Phase A =
verbatim R2Vec4Sg32 pre body (expression-identical; packed bf16x2 state
writes); Release ticket; **bounded** device-scope Acquire spin
(~0x400000); a WG that cannot observe all 32 slices recomputes all 64
states into shared memory with identical math — no cross-WG
forward-progress guarantee exists in Vulkan, so the spin must not be
required for correctness. Phase B = verbatim R64Vec2 post body.
Fold/matcher/dispatch in `fused_chain.cpp` mirror `inkling_mg_batch`'s
conventions (any pre→post pair where post is the sole consumer;
`post_in[3]==h`, `post_in[4]==msg`).

## Parity

`ids_sha256_16 = c89364b42406e815` on **all five** bench legs (fused and
unfused), `bench_decode.py --tokens 16 --warmup-tokens 4`, greedy,
Inkling-2-Mini-4bit. Bit-exact.

## Dispatch census (GPU profile, 16 tok + 4 warmup)

| kernel | unfused run | fused run |
|---|---:|---:|
| `InklingMessageGateFusedSg32` (1536) | 0 | **2,112** |
| `PreDownR2Vec4Sg32` (1077) | 2,112 | **0** |
| `PostR64Vec2Sg32` (1079) | 2,112 | **0** |
| all dispatches | 30,558 | 28,446 (−6.9%) |
| pre+post GPU busy | 2,880,874 ns | 3,078,407 ns (+7%) |
| total kernel GPU busy | 43,538,915 ns | 44,078,301 ns (+1.2%) |

The fold engaged fully: every decode pair went fused, zero stragglers.
The fused kernel costs ~1.46 µs vs the pair's ~1.36 µs — the ticket
spin + atomics add ~0.1 µs on top of conserved phase math.

## Matched ABBA (same wheel `+diag.d1b1df4`, fresh process per leg, B60)

| arm | legs (tok/s) | mean |
|---|---|---|
| A unfused | 17.04, 17.09, 17.12 | **17.08** |
| B fused | 16.29, 16.31, 16.15 | **16.25** |

**Δ = −4.9%. Hypothesis falsified.**

## Reading

The removed serial position was already cheap. The inter-dispatch
dependency barrier between pre and post costs less than an in-dispatch
device-scope spin: the ticket poll holds all 32 workgroups resident until
the slowest publishes, and the barrier the fusion removed was already
amortized inside the dispatch window (B60 decode is GPU-busy-bound —
total busy rose +1.2% while wall fell 4.9%; the spin also blocks
co-scheduling of the next dispatch's WGs). Consistent with the
transfer-scoped-barrier wash (`a12e4a03e`): on B60 the ~658 wave drains
per token are structural, but the boundaries adjacent to heavyweight
custom kernels are not where the remaining time hides.

Follow-up if this family is revisited: a gx=1 single-WG variant (barrier
only, no ticket/atomics) would remove the spin entirely at the cost of
phase parallelism — worth one leg if the serial-depth hunt continues.
