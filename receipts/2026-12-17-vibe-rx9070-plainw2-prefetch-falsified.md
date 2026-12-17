# 2026-12-17 vibe-rx9070: profile-first on current main + plain-W2 R2S8W2 prefetch levers — both FALSIFIED (receipts-only, no code change) (RSI-1 #12799/#13295)

Date: 2026-12-17 (UTC). Host: jw14m2-linux (Asahi Linux, AMD Radeon RX 9070
Navi 48 `0001:05:00.0` 1002:7550 rev c3, RADV GFX1201, Mesa 26.3.1,
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`, USB4 eGPU).
Model: `models--nvythong--Qwen3.8-9B-Distill-mlx-4Bit`, greedy via
`scripts/bench_decode.py --raw-prompt`, `MLX_DISABLE_COMPILE=1`. Base wheel:
diag build of current `origin/main` `29d65d04b4`
(`0.32.4.dev202612170028+diag.29d65d04b4`); candidates built from the same
tree plus one shader edit (`+diag...0058` cand1, `+diag...0113` cand2).
Venvs `rx9070-d2-base` / `rx9070-d2-cand` / `rx9070-d2-cand2` on the host.
All GPU runs under `flock /tmp/m1-gpu.lock`. Host kept >= 15G free (21G at
end). No worktree named `wt-*` on jw14m2-linux; no kernel/driver/boot
changes — userspace shader experiment only.

## Step 1 — mandatory profile-first (Coreglass xray / shaderstats equivalent)

`MLX_OMARCHY_GPU_PROFILE` timeline + `RADV_DEBUG=shaders,shaderstats` on the
base wheel, 64-token decode. Steady-decode window (last 700 submissions =
52 tokens, 9600 dispatches, 21.60 ms/tok kernel time):

| kernel | share | grid |
|---|---|---|
| QmmVecQ4SwigluBF16R2S8W2 | 24.1% | (768,1,1) |
| QmmVecQ4MultiSubgroupBF16R2S8W2 | 23.9% | (640/772,1,1) |
| QmmVecQ4ResNormBF16R2S8W2 | 17.5% | (256,1,1) |
| GatedDeltaDecodeConvNormBF16PfGqa | 10.1% | (32,1,1) |
| CopyGeneralBF16 | 5.6% | (16,1,1) |
| SdpaDecodeNativeBF16Hd256 | 5.2% | (16,1,1) |
| QmmVecQ4WordSubgroupBF16R2S8W2 (lm_head) | 4.1% | (15520,1,1) |
| FastRopeNormAppleBF16 | 3.7% | (4/16,1,1) |
| QmmVecQ4OutgateResNormBF16R2S8W2 | 3.0% | (256,1,1) |

RADV shader stats: no VGPR/SGPR spills in any compute shader; the wg=256
R2S8W2 tiles sit at VGPR 48-96 (one VGPR=192/LDS=30720 kernel), i.e. the
plain 2x8w2 tiles are NOT register-locked (unlike the 1024-lane R2S32 tiles
the 2026-12-16 receipts mined). Profile note: current main dispatches the
plain R2S8W2 "2x8w2" family on GFX1201 — 64-token bench measures 26.9 tok/s
vs 65.3 tok/s on the `0a3b6511d1`-era diag wheel (which dispatched the
R2S32W2FastD4096P2 family); dispatch-selection code is identical between the
two commits, so the delta is a runtime gate input, recorded here as an open
question, not chased further in this receipts-only PR.

Prior falsified RX 9070 levers checked and NOT repeated: #2486 wall-time /
buffer-scoped barriers, #2498 role-tag fusion, #2499 weight-upload staging
ring, #2501 ResNorm-D4096P2 pipe-depth, #2503 2-WG/CU occupancy twins,
SDPA out-dim split / uvec4 K loads, GDN dvsplit, x-row LDS staging
(QMM_X_LDS), all-R2S16, early-kick, DEF_TOKENS pipelining.

## Step 2 — candidate 1: full software-pipelined plain-W2 loop — FALSIFIED

Shader-only edit in the plain-W2 `Q4_ROWS` fast-tile loop
(`overlay/.../shaders/qmm_vec.comp`, the `#else` non-UPFRONT branch): prime
iteration 0's weight/scale/bias/x loads, then issue iteration p_+32's loads
before the p_ FMA block (same pattern as the proven QMM_W2_PIPE macro).
Load-order only, prime/prefetch guarded by the serial loop's own lane/pair
bounds (K<512 safe). 0-ULP by construction — confirmed: all 12 ABBA legs
`ids_sha256_16 = b09e484e74f4037d` on both arms.

Matched 12-leg interleaved ABBA (b1 a1 .. b6 a6, 256 tokens, flock):
- B: 48.12, 52.33, 50.50, 52.39, 52.26, 52.35 (median 52.30, mean 51.33)
- A: 41.62, 48.07, 41.82, 42.14, 49.35, 41.64 (median 41.98, mean 44.11)
- pair deltas: -13.52, -8.15, -17.19, -19.57, -5.56, -20.47 %
- **median -19.73%, mean -14.07%** — the extra live registers (cwv/cs/cb/
  cxa/cxb) push the wg=256 tiles over the 2-WG/CU register bound and halve
  occupancy. FALSIFIED; not shipped.

## Step 3 — candidate 2: weight-only next-iteration prefetch — FALSIFIED

Same loop, but only the next iteration's `W.values` uvec2 pairs are
prefetched (x and scale/bias stay inline); +2 live registers only.
Matched 12-leg ABBA (b1 a1 .. b6 a6, 256 tokens):
- B: 52.76, 46.10, 46.03, 47.27, 46.78, 45.49 (median 46.44, mean 47.40)
- A: 49.16, 47.45, 13.91, 42.00, 49.43, 43.30 (median 45.38, mean 40.88)
- pair deltas: -6.82, +2.92, -69.78, -11.14, +5.66, -4.80 %
- median -2.29%, mean -13.77%; **parity BROKEN** on some legs
  (ids set {b09e484e74f4037d, e184b8d9630ac120} — the variant is not even
  0-ULP). FALSIFIED on both axes; not shipped.

## Decision

Receipts-only. Tree is code-identical to `29d65d04b4`; no kernel, dispatch,
or default changes. The plain-W2 R2S8W2 tiles on GFX1201 lose from both
full and weight-only load pipelining (register pressure / occupancy on the
256-lane tile), joining the 2026-12-16 falsified list.

## Gates (clean tree)

- `python3 proofs/verify_pin.py`: 13 source pins match (exit 0).
- `python3 scripts/ci/fused_parity_gate.py check`: 51 gated kernels, 4
  tolerances — pass (exit 0).
- `pytest tests/test_defer_tokens_guard.py tests/test_mlx_provenance.py
  tests/test_bonsai2_admission_pin.py` (jw14m2-linux, base venv): 23 passed,
  15 subtests passed.
- `bench_decode.py --self-test`: OK.
- Lean: `lake build` in `proofs/` — Build completed successfully (7 jobs)
  with the candidate shader applied (register-only change; shared-memory
  model unaffected), pin regenerated during the experiment and reverted with
  the tree since nothing ships.
