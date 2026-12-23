# G13C (16-inch M1 Max): SDPA split-ms P1 single-barrier value-phase fold falsified — AGX barrier ops 17 -> 8, kernel -2.6..-3.2% (noise band), wall-clock wash, 0-ULP

Lane: vibe-jw16-m1max-next2 (RSI-1 #12799). Host: jw16mbp1-linux (Apple M1 Max, G13C C0, 32 GPU cores, 64 GB), Borealis/asahi ICD, Linux `7.3.0-6-2-egpu-ARCH`. All runs under `flock /tmp/m1-gpu.lock`, `MLX_DISABLE_COMPILE=1`, model `mlx-community/Inkling-2-Mini-4bit` @ snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`, greedy, raw 506-token prompt, 128 decode tokens for ABBA / 24 tokens for profiles.

Source: origin/main `4f23a77c91` (fresh worktree `~/wt-g13c-p0-next2`). Wheels built on jw16:
- base release `mlx_omarchy-0.32.4.dev202612161150+4f23a77c91-cp314-cp314-linux_aarch64.whl`
- base diag `mlx_omarchy-0.32.4.dev202612161208+diag.4f23a77-...whl`
- patched release `mlx_omarchy-0.32.4.dev202612161239+3d543a7007-...whl` (branch `vibe/g13c-ms-fold`)
- patched diag `mlx_omarchy-0.32.4.dev202612161335+diag.a1009bf-...whl`
- venv `~/.venvs/g13c-p0-next2` (mlx-lm 0.31.3 + `scripts/apply-mlx-lm-patches.sh` RECORD-OK, pytest)

## Hypothesis and change (tested on branch `vibe/g13c-ms-fold`, NOT shipped)

`sdpa_decode_split_ms_p1.comp` phase 5 folded the 4 warp partials per query head through a reused `s_vred[4*128]` slice with a barrier per head (2*SPLIT_R barriers; 9 source barriers per dispatch, 5 at SPIR-V, 17 AGX `barrier` ops at SPLIT_R=3). Candidate: stage one slice per head (`s_vred[SPLIT_R*4*128]`, 6 KiB) and fold all heads after a single barrier — 4 source barriers, 4 at SPIR-V. Bit-identical by construction (same values, same `precise` add order per head); kill-switch twins compiled with `-DMS_FOLD_SINGLE_BARRIER=0` (SPIR-V byte-identical to base, verified with `cmp`), selected by `MLX_OMARCHY_SDPA_MS_FOLD=0`; no subgroup ops added, so llvmpipe/16-lane paths are untouched. RX 9070's #2476 won -19% kernel / +3.5% wall with -7 barriers; the question was whether the same lever pays on AGX G13C.

## Mandatory first profile (base diag wheel, `MLX_OMARCHY_GPU_PROFILE` + `AGX_MESA_DEBUG=shaders,shaderdb`, 24-token decode window @ 506-token prompt)

20 steady tokens, 959 dispatches/token. Top kernels (ms per 20 steady tokens): GatherQmmNvfp4L8S8R2BF16 83.5 (excluded per lane rules, #2468), GatherQmmNvfp4...ConvResEpi 49.5, InklingMessageGatePreDownR2Vec4Sg32BF16 45.2, **SdpaDecodeSplitMsP1R3BF16Hd128 42.8 (2.14 ms/tok)**, InklingRmsNormCastVec4Sg32BF16 38.8 (1.94 ms/tok), InklingMoeRouterFusedVec4Sg32F32 37.6, InklingMessageGatePostR64Vec2Sg32F32 34.9 (1.75 ms/tok). AGX `CS shader:` for P1R3: **1646 instrs (1601 alu) / 111 gprs / 896 thr / 11.9 KB / 0:0 spills / 17 barrier ops**. RmsNormCastVec4 and MessageGatePost are already zero-spill, zero/one-barrier register kernels — no lever found there (RmsNorm has exactly 1 barrier for the 8-subgroup sum; MGPost R64Vec2 has 0 barriers, pure subgroupAdd).

## 0-ULP parity

Every ABBA leg (8/8) and both profile runs: `ids_sha256_16 = 713d57d4e88b94ca` on base and patched alike. The legacy-twin differential C++ case (`omarchy_sdpa_split_tests`, groups 1/2/3/4/8) compares default vs `MLX_OMARCHY_SDPA_MS_FOLD=0` bitwise; `fused_parity_gate.py check` passes with the 5 legacy kernels gated (56 gated kernels).

## Patched profile vs base (two independent 24-token profile pairs, diag wheels)

| kernel | base ms | patched ms | delta |
|---|---:|---:|---:|
| SdpaDecodeSplitMsP1R3 (pair 1) | 42.787 | 41.416 | -3.2% |
| SdpaDecodeSplitMsP1R3 (pair 2) | 42.663 | 41.548 | -2.6% |

AGX stats patched P1R3: 1642 instrs / 111 gprs / 896 thr / 11.9 KB / 0 spills / **8 barrier ops** (was 17). Untouched kernels swing +/-3-5% between runs (RmsNormCastVec4 -3.7%/-2.8% with no code change), so the -2.6..-3.2% kernel delta is inside the ambient noise band; the kernel is ALU-bound (1601 of 1642 instrs), so halving barrier ops does not translate.

## Matched 8-leg interleaved ABBA (release wheels, ABBAABBA, 128 tokens, 506-token raw prompt)

| leg | A (base `+4f23a77c91`) | B (patched `+3d543a7007`) |
|----|--------|--------|
| 1/2 | 49.6381 | 49.5121 |
| 3/4 | 49.4913 | 49.5920 |
| 5/6 | 49.4365 | 49.5543 |
| 7/8 | 49.7929 | 49.7145 |

A median 49.5647 / mean 49.5897; B median 49.5732 / mean 49.5932 -> **wash (+0.02% median, +0.01% mean; 2/4 cycles positive)**. Every leg `ids_sha256_16 = 713d57d4e88b94ca` -> 0-ULP. (A first attempt lost 4 legs to transient box instability — QNAP NFS stall + shared-lane memory pressure killed GPU jobs mid-run; those legs were rerun in the clean 8/8 pass.)

## Verdict

The single-barrier fold is bit-exact and does cut AGX barrier ops 17 -> 8 in SdpaDecodeSplitMsP1R3, but on G13C the kernel is ALU-bound, not barrier-bound: isolated kernel delta is -2.6..-3.2% (inside the +/-3-5% run-to-run noise of untouched kernels) and the matched 8-leg wall-clock ABBA is a wash. Per the shipping gate (>= +1.0% wall or >= +10% isolated kernel required for a code PR), this is **falsified — no code change ships**; this receipt banks the dead end. `MLX_OMARCHY_SDPA_MS_FOLD` is not introduced. Remaining G13C P0 targets from the profile are the gather cluster (#2468 local optimum), word-GEMV cluster (#2472 wash), and the already-optimal GDN/router/resnorm/message-gate kernels — no default-on 0-ULP lever found this round.

## Gates (clean origin/main `4f23a77c91` + this receipt only)

- `python3 proofs/verify_pin.py` -> 11 source pins match (exit 0)
- `python3 scripts/ci/fused_parity_gate.py check` -> exit 0 (51 gated kernels, 4 tolerances, 151 unverified)
- `python3 scripts/check_compute_kernel_wiring.py` -> ok
- `python3 -m pytest tests/test_fused_parity_gate.py tests/test_omarchy_syntax_check.py -q` -> 30 passed
