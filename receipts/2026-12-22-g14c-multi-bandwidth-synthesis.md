# G14C multi-matvec bandwidth gap: mechanism synthesis + falsified-arm table (CARD-QUEUE G14C)

Receipts-only close-out of the card-queue row "G14C multi-matvec kernel
efficiency — R2S8W2/R2S16 bandwidth gap". No code changes. This page ties
together the per-dispatch profile evidence, the falsified-arm record from
receipts #2601/#2603 and the sibling stream's occupancy findings, and
names the only direction still unexplored.

## Question

On the M2 Max (G14C, Asahi Vulkan/Honeykrisp), the fused multi-weight
decode matvecs (`QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast{,3M}` — the
G14C default pick) run ~146 GB/s effective weight bandwidth, while the
single-weight word tile at lm_head scale reaches ~272 GB/s on the same
box. Multi*+QMM dispatches are ~84-93% of GPU-busy on the 2B decode, so
closing even part of the gap was the largest identified decode lever.

## Answer: grid-starved memory parallelism, capped from both directions

The gap is structural, not a schedule defect:

1. **The fused grid is small.** A multi dispatch launches
   `sum_i ceil(n_i / cols_per_WG)` workgroups member-after-member. The 2B's
   3-member groups (total_n 5120-8192, 32 cols/WG at R2S16) yield
   ~160-256 WGs per dispatch vs lm_head's ~9400 at N=248320. The same
   shader's N-scaling curve is measured on B60
   (receipts/2026-12-14-b60-word-gemv-occupancy): 68.7 GB/s at gx=160
   rising to 320.9 at gx=2048 — identical mechanism, different part.

2. **Residency is thread-capped, not WG-capped.** w7S's G14C geometry
   sweep (2026-12-11, falsification record `below-wall-geometry-sweep`,
   Qwen3-4B-4bit):
   ResNorm R2S19→R2S10/R2S8 and Multi3M R2S31→R2S16 all ≤ base.
   Splitting the same threads over more/smaller workgroups adds no
   in-flight bytes — the resident-thread ceiling binds first, so
   shrinking the tile cannot buy bandwidth back.

3. **Deeper per-lane prefetch hits the register cliff.** The shipped
   upfront tile already issues all 8 per-iter loads (2 weight + 4
   scale/bias + 2 x-prefetch) before the fma block. Adding a second
   iteration of weight buffers (QMM_W2_PIPE, `MULTI_UPFAST_P2=1`) costs
   **-4.2%** (10-pair ABBA, bit-identical) — the extra registers push
   past the AGX half-reg residency cliff this shader family sits under
   (see the "104 half-reg" note in qmm_vec.comp). The ResNorm UP2
   prefetch twin measured -1.0% for the same reason (w7S 2026-12-11 falsification record
   `resnorm-r2s19-up2-prefetch`, same model): the chain is latency-bound, not
   load-depth-bound.

4. **Split-K violates the bit-identity bar.** w7S's QMM_SK2 probe
   (grid.y=2 half-K chains) is worth ~+2% marginal but reassociates the
   fp32 sum — not 0-ULP, and a fixed-order combine only bounds the win at
   the same margin. KCONT is excluded from every default for the same
   reason. Wider per-lane word ownership (uvec4 weights) likewise changes
   the lane↔word map and the reduction order — unavailable at 0 ULP.

5. **Dispatch order is measured neutral.** DEC-44's flag-19 64-wide WG
   remap: ±0.64% across 40 ABBA legs on G13C+G14C
   (receipts/2026-11-26-dec44-qkv-dispatch-order).

## Falsified-arm table (every schedule tried on the G14C multi tile)

| Arm | Mechanism | Result | Source |
|---|---|---|---|
| `MULTI_UPFAST_P2` (W2_PIPE multi twins) | 2 iters of loads in flight | **-4.2%** (10-pair, bit-identical) | receipts/2026-12-18-g14c-multi-upfast-p2-falsified |
| `MULTI_3M_R4S8` | 4 rows/slot, 32 cols/WG | **-2.0%** | receipts/2026-12-18-g14c-decode-variant-sweep-falsified |
| `MULTI_3M_R2S32` | 64 cols/WG, 1024 thr | **-1.1%** (non-native shapes) | same |
| `MULTI_3M_R2S31` | 62 cols/WG, 992 thr | **-1.0%** (non-native shapes) | same |
| `MULTI_R2S16=0` | fall back to R2S8W2 upfront | wash — default confirmed | receipts/2026-12-18-g14c-multi-r2s31-r2s16off-falsified |
| `MULTI_R2S32=1` | 4-member R2S32 | **wrong results** (all-zero tokens; never-verified GFX1201 probe arm — recorded as correctness hazard) | same, #2601 |
| `QMM_GEOM=2x16w2` / `2x16` | wide word+multi geometry | **-5%** / **-7.7%** | sibling sweep receipt |
| `QMM_GEOM=1x8w2` | R1 word tail geometry | wash | same |
| `QMM_GEOM=2x4am` / `2x4` | serial tiles | wash / **-7.1%** | same |
| `MLX_OMARCHY_QMM_ORDER=stride` (DEC-44 bit 19) | 64-wide WG dispatch remap | ±0.64% — noise | receipts/2026-11-26-dec44-qkv-dispatch-order |
| Multi3M R2S31→R2S16 fallback sweep | smaller WGs for latency hiding | ≤ base — residency thread-capped | w7S 2026-12-11 record |
| `QMM_SK2` split-K probe | halved serial iter chain | ~+2% marginal, **not bit-exact** | w7S 2026-12-11 record |
| `MULTI_MEMBER` member-specialized dispatch | per-member compile-time `which` | unreachable on G14C (requires base R2S8W2 pick) | upfast-p2 receipt |

No schedule arm moves the tile; the residual gap needs a structural
change (a different lane↔work decomposition, which breaks 0-ULP, or a
fundamentally different memory path).

## One unexplored direction (deferred, needs the M2 GPU)

All tried arms push per-lane state *up* or reshuffle workgroups. The
untested direction is *down*: an `R1` multi build
(`ROWS_PER_SLOT=1`, 1 row/lane — halving wp/sp/bp/dot/acc/wv register
arrays per lane) to test whether per-lane register relief moves the
residency cliff far enough to win back resident threads. No bf16 R1
multi variant exists on main (every multi build is R2); the shader's
R1 path is legal (`ROWS_PER_SLOT>1` gate only requires subgroup+packed-x
for >1). Predicted wash-to-negative if residency is thread-capped rather
than register-capped — but it is the only mechanism-backed arm left.
Second pending arm: `MULTI_3W_R2S19` (env trio `MULTI_R2S16=0
Q4_UPFRONT=0 MULTI_3W_R2S19=1`, serial 608-thread tile) — reachable but
conflates serial-vs-upfront; low expected value given S31/S32 both lost.
Both queued behind the M2 Max bench host.

## Done-when

This entry is the receipts/ falsified-variant record the card requires;
the per-arm receipts are in omarchy-mlx#2601 (merged) and #2603. The
row's remaining GPU arms are named above with exact env invocations for
whoever next holds the M2.

Lane: w7W | Model: devin/swe-2-high
