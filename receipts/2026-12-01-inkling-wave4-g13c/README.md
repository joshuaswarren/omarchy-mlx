# Inkling-2-Mini-4bit Track A Wave 4 — Apple M1 Max (G13C) Measurement

- **Date (UTC)**: 2026-12-01 (`22:34:14Z` – `22:37:07Z`)
- **Hardware**: 16-inch MacBook Pro, Apple M1 Max (`G13C`), Arch Linux ARM (`7.1.12-2-20261103.2-lab-ARCH`), `mesa 1:26.2.4-1`, `vulkan-asahi-omarchy 1:26.2.4.git69bde15340-2`
- **Model**: `mlx-community/Inkling-2-Mini-4bit` (`nvfp4` + `mxfp8` experts, `affine` 4-bit `gs=64` dense weights, `mlx-lm==0.31.3`)
- **PR Commit Tested**: `a7289fad4d909835c78225158d9f2f516cd4647c` (stacked on `origin/main` `b9ebe893d`)
- **Design**: Matched 1-venv interleaved ABBA (`A1_main -> B1_wave4(split=0,1) -> B2_wave4(split=1,0) -> A2_main`) in one isolated Python 3.14 virtualenv.

## Binary Provenance (`verified: match`)

| Artifact | Role | SHA-256 |
|---|---|---|
| `mlx/core.cpython-314-aarch64-linux-gnu.so` | Baseline (`origin/main` `a4a4d5b` + `#1464`) | `abd9ac101693185b1d4987b2574a11da15489db02f03dd67df326e57509aae1a` |
| `mlx/lib/libmlx.so` | Baseline shared runtime | `030fa7b282623cd82cec3404d75a29cb9b3be34f169764fd6b0537d7723ad9cc` |
| `mlx/core.cpython-314-aarch64-linux-gnu.so` | Wave 4 (`a7289fad4`, static `libmlx.a`) | `bb94354b35f97fbce7a3ce60c12111ae07e296012d3b9a49974cc454fc82c667` |
| `omarchy_sdpa_split_tests` | Wave 4 G13C C++ test binary (`a7289fad4`) | `af0ab240216527411dae27bdc4861a9fbc852f3b7c8d2cbf7c9f0bc8cd362e64` |

## Matched 1-Venv ABBA Results (Greedy Decode, 100% Bit-Identical Tokens)

| Prompt | `A1` `main` | `A2` `main` | `main` Mean | `B1`/`B2` Wave 4 (`ROUTER_SPLIT=0`) | `B1` Wave 4 (`ROUTER_SPLIT=1`) | `B2` Wave 4 (`ROUTER_SPLIT=1`) | Wave 4 (`ROUTER_SPLIT=1`) Mean | Speedup vs `main` | Token SHA-256 (16-hex) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `waw` (32 tok) | `12.841 tok/s` (`77.14 ms`) | `12.906 tok/s` (`77.10 ms`) | `12.874 tok/s` (`77.12 ms`) | `13.140` / `13.028` (`13.084`, `+1.6%`) | `15.556 tok/s` (`63.96 ms`) | `15.761 tok/s` (`63.01 ms`) | **`15.659 tok/s` (`63.49 ms`)** | **`+21.6%` (`-13.6 ms`)** | `aa73087c1b191b37` (exact all 6 arms) |
| `eng` sync (32 tok) | `12.802 tok/s` (`77.80 ms`) | `12.807 tok/s` (`77.84 ms`) | `12.805 tok/s` (`77.82 ms`) | `13.071` / `12.846` (`12.959`, `+1.2%`) | `15.592 tok/s` (`63.85 ms`) | `15.626 tok/s` (`63.77 ms`) | **`15.609 tok/s` (`63.81 ms`)** | **`+21.9%` (`-14.0 ms`)** | `bec577a80a37fbef` (exact all 6 arms) |
| `eng` `async_eval` (32 tok) | `12.785 tok/s` (`78.21 ms`) | `12.762 tok/s` (`78.36 ms`) | `12.774 tok/s` (`78.29 ms`) | `13.035` / `12.964` (`13.000`, `+1.8%`) | `15.535 tok/s` (`64.37 ms`) | `15.606 tok/s` (`64.08 ms`) | **`15.571 tok/s` (`64.23 ms`)** | **`+21.9%` (`-14.1 ms`)** | `ident=True` to sync all 6 arms |
| `long512` (37 tok) | `12.484 tok/s` (`79.55 ms`) | `12.495 tok/s` (`79.44 ms`) | `12.490 tok/s` (`79.50 ms`) | `12.786` / `12.747` (`12.767`, `+2.2%`) | `15.094 tok/s` (`65.77 ms`) | `15.219 tok/s` (`65.20 ms`) | **`15.157 tok/s` (`65.49 ms`)** | **`+21.4%` (`-14.0 ms`)** | `a039ed47d2ceadc0` (exact all 6 arms) |
| `chat` plain (64 tok) | `12.79 tok/s` (`77.89 ms`) | — | `12.79 tok/s` (`77.89 ms`) | — | `15.66 tok/s` (`63.60 ms`) | — | **`15.66 tok/s` (`63.60 ms`)** | **`+22.4%` (`-14.3 ms`)** | `6b9120f0b01d60d5` (exact 64/64) |

## Dispatch-Trace Summary (`Inkling-2-Mini-4bit`, `MLX_OMARCHY_TRACE_DISPATCH=1`)

| Mode | Query Length `L` | Total GPU Dispatches | Unique Kernels | `MatmulBF16` | Key Wave 4 Kernels Observed |
|---|---:|---:|---:|---:|---|
| Wave 4 (`ROUTER_SPLIT=0`) | `L=1` | `1,320` | `28` | `0` | `96x InklingMessageGatePreDownBF16`, `48x InklingRelLogitsMaskBF16`, `48x InklingMoeRouterSg32F32` |
| Wave 4 (`ROUTER_SPLIT=1`, default) | `L=1` | `1,368` | `29` | `0` | `96x InklingMessageGatePreDownBF16`, `48x InklingRelLogitsMaskBF16`, `48x InklingMoeRouterScoresSg32F32`, `48x InklingMoeRouterTopKF32` |
| Wave 4 (`ROUTER_SPLIT=0`) | `L=4` | `3,044` | `35` | `0` | `96x InklingMessageGatePreDownBF16`, `48x InklingRelLogitsMaskBF16`, `48x SdpaDecodeOnlineMaskSinksSg32BF16Hd128` |
| Wave 4 (`ROUTER_SPLIT=1`, default) | `L=4` | `3,092` | `36` | `0` | `96x InklingMessageGatePreDownBF16`, `48x InklingRelLogitsMaskBF16`, `48x InklingMoeRouterScoresSg32F32`, `48x InklingMoeRouterTopKF32` |

## Stability & Unit Verification

| Check | Device | Result |
|---|---|---|
| `omarchy_sdpa_split_tests -tc="*depth_attention*,*inkling*,*Wave 3*,*shape guards*"` | Apple M1 Max (G13C) | `4/4` cases, **`45,568/45,568` assertions PASS**, exit `0` |
| Full `omarchy_sdpa_split_tests` suite (independent review run) | Apple M1 Max (G13C) | `24/24` cases, **`326,515/326,515` assertions PASS**, exit `0` |
| `omarchy_sdpa_split_tests` Inkling/Wave 3/Wave 4 cases | Lavapipe (software Vulkan) | `4/4` cases, `45,566/45,566` assertions PASS |
| `omarchy_sdpa_split_tests` Inkling/Wave 3/Wave 4 cases | Discrete `subgroupSize=32` GPU | `4/4` cases, `45,568/45,568` assertions PASS |
| `tests/test_mlx_lm_inkling2_mtp.py` | CPU (`mlx-lm 0.32.0`) | `7/7` PASS |
| `scripts/ci/omarchy_syntax_check.py` | `g++` and `clang++` | `33/33` PASS on both |
| GPU fault / timeout / isolation counters | Apple M1 Max (G13C) | `GPU-TIMEOUTS delta=0`, `FOREIGN-GPU-USED count=0`, `kmsg` clean |
