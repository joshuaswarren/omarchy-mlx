# Inkling-2-Mini: all 48 decode SDPA visits take the out-gate kernel

Inkling-2-Mini-4bit decode runs 48 attention visits per token: 6 prefix layers, the 12 core layers 3 times,
and 6 suffix layers. On main, 32 of the 48 ran `SdpaDecodeSingleMsOutgateBF16Hd128` and 16 ran
`SdpaDecodeSingleMsBF16Hd128` plus a separate `InklingGatedMulBF16`. Now all 48 run the out-gate kernel:
16 fewer dispatches per token, the same tokens, and 0.27 percent less time per token on the 16-inch M1 Max.

## What was wrong

The planner planned all 48 visits. `outgate-diag.patch` (in this directory, not merged) adds env-gated traces
(`MLX_OMARCHY_OUTGATE_DIAG=1`) to the planner and to `resolve_sdpa_outgate`. A 6-token decode on the 16-inch
M1 Max printed 144 planned decode visits (3 fresh plans of 48) and, per decode token, 32 `resolved` and 16
`declined: gate has no data yet`. The declined visits are the sliding layers on loop passes 2 and 3. Visit
order for one token (`r` resolved, `d` declined):

```
1-19 r | 20 d 21 d 22 r 23 d 24 d 25 r 26 d 27 d 28 r 29 d 30 d 31 r 32 d 33 d 34 r 35 d 36 d 37 r 38 d 39 d
40 r 41 d 42 d | 43-48 r
```

On those passes the sliding layer projects q, r, gate and sinks with one packed QMV over its own q row, and
the gate is a `Slice` of that QMV output. The eval-order trace (`MLX_OMARCHY_TRIO_TRACE=1`) shows that the
planner put the tail at tape position 1909 and the SDPA at 1912, but the eval ran the SDPA ten evals ahead of
the tail and the gate `Slice` after the SDPA:

```
run prim=ScaledDotProductAttention
[og-dispatch] gate_prim=Slice gate_status=0
[og-dispatch] declined: gate has no data yet
run prim=Transpose
run prim=Slice                  (the gate)
run prim=Reshape
...
run prim=InklingGatedMul
```

## Change

- `fused_chain.cpp`, InklingGatedMul out-gate planner: a `Slice` gate qualifies when its input runs before
  the SDPA, wherever the view itself sits in the tape.
- `primitives.cpp`, `resolve_sdpa_outgate`: a pending `Slice` gate over a resident input is materialized in
  place before the gate checks. A slice is a view and records no dispatch.
- `fused_chain.cpp`, MessageGate batch settle walk: a node whose SDPA out-gate fired counts as settled. The
  fired out-gate writes the tail and leaves the SDPA output unmaterialized by design. The walk retried such a
  node, and the retry ran the plain single-ms kernel a second time: 16 extra dispatches per token at
  `31a08e8`, whose ABBA legs measured 21.43 to 21.74 ms/token against 21.14 to 21.21 for main.
- `test_sdpa_split.cpp`, arm D of the single_ms out-gate route contract: the gate is a `Slice` of a projection
  row and two transposes sit between the SDPA and the tail, so the tape orders the `Slice` after the SDPA. The
  fold must fire in one dispatch and match the veto path bit for bit.

## Tests on the 16-inch M1 Max

| Case or suite | Test commit `9e96c39` | Fix `31a08e8` | Fix `8f4c8e0` | Main `49409e4` |
|---|---|---|---|---|
| out-gate fold route contract, Borealis | 2 of 3,089 assertions fail | 3,089 pass | 3,089 pass | not run |
| out-gate fold route contract, lavapipe | not run | 14 pass | 14 pass | not run |
| `omarchy_sdpa_split_tests`, failing cases | | | 1 | 1 |
| `omarchy_runtime_tests`, failing cases | | | 1 | 1 |
| `omarchy_fused_chain_tests`, failing cases | | | 8 | 8 |

The test commit fails at the two assertions that need the fold to fire (`dc_def == 1u` and
`last_def == kFusedMs`). The full-suite failures are the same test cases on `8f4c8e0` and on main
(`inkling_relative_attention prefill ...`, `dependency-gated barriers ...`, and 8 fused-chain cases). The
capability-simulation profiles fail one or two random-input cases on both commits, and the set changes from
run to run.

## Census and speed on the 16-inch M1 Max

Kernel census per decode token, from the dispatch trace of the first leg of each arm:

| Kernel | Main `49409e4` | This change `8f4c8e0` |
|---|---|---|
| `SdpaDecodeSingleMsOutgateBF16Hd128` | 32 | 48 |
| `SdpaDecodeSingleMsBF16Hd128` | 16 | 0 |
| `InklingGatedMulBF16` | 16 | 0 |
| All dispatches | 1,030 | 1,014 |

Inkling-2-Mini-4bit greedy decode, 64 tokens per prompt after an evaluated prefill, the first 8 token intervals
dropped, 4 scored rounds per leg. The legs ran A B B A A B B A, each with its wheel pair installed into one venv.
The ms/token column is the median of the leg's 12 round-prompt values, and each prompt column is the median of
its 4 rounds:

| Leg | Arm | ms/token | chat | code | eng |
|---|---|---|---|---|---|
| 1 | A: main | 21.673 | 21.666 | 21.666 | 21.692 |
| 2 | B: this change | 21.578 | 21.578 | 21.583 | 21.578 |
| 3 | B: this change | 21.633 | 21.618 | 21.630 | 21.654 |
| 4 | A: main | 21.684 | 21.696 | 21.667 | 21.686 |
| 5 | A: main | 21.673 | 21.646 | 21.651 | 21.681 |
| 6 | B: this change | 21.648 | 21.657 | 21.630 | 21.657 |
| 7 | B: this change | 21.598 | 21.590 | 21.604 | 21.599 |
| 8 | A: main | 21.663 | 21.654 | 21.652 | 21.709 |

The A legs average 21.673 and the B legs 21.614 ms/token: 0.059 ms/token (0.27 percent) less. Each adjacent
A-B pair has B lower, by 0.095, 0.051, 0.025 and 0.066 ms/token. Every leg of both arms produces the same tokens
(digests `5b7cd87b36ab6458` chat, `0e200c619aa46e3f` code, `562158fd0c94d9c1` eng). The hottest sensor read
67.6 C before leg 1 and 100.2 C after leg 8; the 1-minute load average was 0.44 to 2.18.

## Device reopen

Each leg ran in a new process that opened the Vulkan device after the previous leg closed it. The guard counted
0 GPU timeouts before and after the ABBA run. After the run, on the same boot, a new process with the
`8f4c8e0` wheel opened the device again and ran a 64x64 matmul plus 1 on the GPU: the maximum absolute
difference from numpy was 0, and the GPU-timeout counter stayed at 0.

## Run identity

- Host: 16-inch M1 Max MacBook Pro. Vulkan device `Apple M1 Max (G13C C0)`, Borealis driver
  (`vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`).
- Kernel: `Linux 7.3.0-2-20261110.1-lab-ARCH #2 SMP PREEMPT_DYNAMIC Thu Nov 12 03:29:12 UTC 2026 aarch64`.
- Firmware: OS firmware 13.5, system firmware 26.6.2, iBoot1 `mBoot-18000.161.10`, iBoot2 `iBoot-8422.141.2`,
  m1n1 stage 1 `v1.6.1-dirty`, stage 2 `1.0.0b18-g3f0fcc9d`. All runs on one boot.
- Wheels: `mlx-omarchy 0.32.4.dev202612082116+49409e4` (sha256
  `28aea54398f8eeacd764285533b156f612bb24d95478147206474aee8c8be424`) and `0.32.4.dev202612082212+8f4c8e0`
  (sha256 `82f9651a5c4d14ae8d3ebb519987a17fc241dcecbf69cfe1ae9880b440f3444e`). Each leg printed `verified=match`
  from `scripts/mlx_provenance.py` for its own wheel before any number.
- mlx-lm 0.32.0 with `patches/mlx-lm-0.32` applied by `scripts/apply-mlx-lm-patches.sh`.
- Model: `mlx-community/Inkling-2-Mini-4bit` snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`.
- lavapipe on the 16-inch: `vulkan-swrast 1:26.2.4-1`, no Apple GPU opened.

## Commands

On the 16-inch with `VK_ICD_FILENAMES` set to the Borealis ICD and `HF_HUB_OFFLINE=1`, per leg, after installing
that leg's wheel pair (the first leg of each arm adds `--trace` for the census):

```
python3 -u ../2026-12-08-inkling-rel-view/decode_steady.py --rounds 4 --tokens 64 --warm 8 \
  --provenance ../../scripts/mlx_provenance.py
```

Tests, from the build tree of each commit:

```
omarchy_sdpa_split_tests '-tc=omarchy single_ms sdpa + inkling_gated_mul outgate fold route contract'
VK_DRIVER_FILES=<lvp_icd.json> LP_NATIVE_VECTOR_WIDTH=1024 MLX_OMARCHY_ALLOW_NON_APPLE=1 \
  omarchy_sdpa_split_tests '-tc=omarchy single_ms sdpa + inkling_gated_mul outgate fold route contract'
omarchy_sdpa_split_tests; omarchy_fused_chain_tests; omarchy_runtime_tests
omarchy_capability_sim_tests <profile>   # each profile the suite lists
```
