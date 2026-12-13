# B60 NVFP4 Group4 lanes-16: falsified — site does not dispatch in decode

Date: 2026-12-13. Machine: Intel Arc Pro B60 Graphics (BMG G21), ANV on
xe, Omarchy Linux. Model: `mlx-community/Inkling-2-Mini-4bit`, snapshot
`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`. mlx-lm 0.32.0 with the
repository's patch series, `MLX_DISABLE_COMPILE=1`, greedy decode
(temp 0), `VK_ICD_FILENAMES` pinned to the Intel ICD.

## Question

An Inkling-2-Mini decode profile (64-token run) attributed
`GatherQmmNvfp4W2Group4BF16` p50 ~2269 us/dispatch at grid 8640
workgroups — pathological per-dispatch cost, and the shipped
`Group4L16S8` kernel halves the workgroup count. Does pinning the
Group4 site (`fp4_g4_lanes_mode`) to lanes-16 on BMG win like the G17C
draft-verify pin did?

## Result: negative

**The Group4 site does not dispatch in plain Inkling-2-Mini decode.**
Kernel-name-indexed dispatch counts from `MLX_OMARCHY_GPU_PROFILE`
runs (48 tokens, both arms) show **zero** `*Group4*` records — the
model's routed top-k stays below the site's `index_count 16-128`
band, which only fires on MTP draft-verify shapes. The earlier
profile's ~2 Group4 calls came from a different phase/model run, and
MTP on B60 is already a measured 2.6x loss (6.5 vs 17.1 tok/s) so the
band it would help is off the decode path.

The original same-wheel ABBA (`dev202612131819+diag.9f97339`) had
scored `GROUP4_LANES=16` at 17.49/17.47/17.53 vs W2 17.19/16.59
(+3.6% on clean legs). On the confirmation wheel
(`dev202612131903+diag.9f97339`) with the pin built in, the ABBA
re-ran as a wash: A (env-forced W2) 17.36, B (pin) 17.35/17.34 —
consistent with B-side legs being flat ~17.35-17.53 across both
wheels while A-side legs drift 16.6-17.4, i.e. the original delta was
machine drift, not a kernel effect. No BMG pin is landed.

| Wheel | leg | tok/s | ids_sha256_16 |
|---|---|---|---|
| 1819 (env arms) | W2 default | 6.26* / 17.19 / 16.59 | dc67c47723c4e601 |
| 1819 (env arms) | lanes-16 | 17.49 / 17.47 / 17.53 | dc67c47723c4e601 |
| 1903 (pin in) | env unset (pin) | 17.32 / 17.35 / 17.34 | 356d58a90e743ca5 |
| 1903 (pin in) | `GROUP4_LANES=32` | 17.36 / 12.25* | 356d58a90e743ca5 |

*Contended legs (Thunderbolt chain shared with another bench GPU) —
prefill equally degraded; excluded.

Caveat on ids: generated-ids sha256 differs across runs of identical
configurations on this benchmark (`db5864247a25dd46`, `dc67c47723c4e601`,
`356d58a90e743ca5` observed across legs and wheels), so ids equality is
not a usable bit-exactness gate here.

## What did land

`gather_qmm fp4 Group4 lanes kernels match a host reference in the
16-128 index band`: the env-unset default-resolution guard expected
`W2` on every non-G13x part, which is stale — the merged G17C pin
dispatches `Group4L16S8` there and the suite would fail on G17C
hardware. The guard now expects lanes-16 on G17C (verified site
resolution unchanged everywhere else; on the B60 the case passes
72/72 assertions).

## Follow-up targets (profile, same run)

Decode is GPU-bound (62ms busy / 71ms wall), ~961 dispatches/token,
clocks at max 2400MHz. The remaining Amdahl-share leaders:

| kernel | share | note |
|---|---|---|
| `SdpaDecodeSingleMsSelfNormBF16Hd128` | 15.4% | p50 186us vs min 42us — bimodal convoy, not compute |
| `GatherQmmNvfp4W2R2S8BF16` | 12.3% | ~88 GB/s effective, ~10x under bandwidth |
| `QmmVecQ4WordSubgroupBF16R2S8W2` | 10.7% | ~176 calls/token |
| `InklingMoeRouterFusedVec4Sg32F32` | 6.0% | 88us/call x ~49/token |

Every kernel runs ~10-100x under its memory-traffic bound and `bar=1`
dispatches run 2-3x slower than identical `bar=0` ones — a systemic
serialization/L2-cold pattern worth a dedicated lane before per-kernel
tuning.

Strongest evidence for the serialization model: unfusing the SelfNorm
SDPA (`MLX_OMARCHY_INKLING_CONV_SDPA=0`, same wheel, 48-token profile)
did not remove the ~200us bimodal cost — it moved it. The fused arm
shows `SdpaDecodeSingleMsSelfNormBF16Hd128` at mean 272us (15.4%); the
unfused arm shows `InklingQkvrNormSg32KvConvBF16` at mean 174us (7.7%)
plus plain `SdpaDecodeSingleMsBF16Hd128` at mean 85us (4.5%) — the
convoy sits on whichever kernel occupies that serial position, and the
two arms total the same GPU busy (~540ms/profile). Fusing is roughly
break-even; the win would need to remove serial positions, not shave
kernel bodies. `MLX_OMARCHY_SDPA_ONLINE=1` has no effect on this path:
the Inkling SelfNorm eval never reaches the standard SDPA route (the
trace still shows `SdpaDecodeSingleMs`, never `SdpaDecodeOnline*`), and
BMG already defaults the standard-path online kernel below 3071 keys
(receipts/2026-12-08-b60-sdpa-online).
