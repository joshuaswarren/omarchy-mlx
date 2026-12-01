# Inkling-2-Mini-4bit Fast DSpark MTP Verification Receipt (Apple M1 Max, G13C)

## Environment

- **Host:** `apple-m1-max-linux` (redacted)
- **Chip / GPU:** Apple M1 Max (G13C), Borealis / Honeykrisp Vulkan ICD
- **Kernel:** `Linux 7.1.12-2-20261103.2-lab-ARCH aarch64`
- **Target model:** `mlx-community/Inkling-2-Mini-4bit` (snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`)
- **MTP draft weights:** `mtp.safetensors` (`sha256=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`)
- **Baseline wheel provenance (`verified: match`):**
  - `mlx-omarchy==0.32.4.dev202612011518+29dcc1a20`
  - `mlx/core.cpython-314-aarch64-linux-gnu.so`: `1b611ac52216026f7130b2bd4faa2db027748ffff85383c01098da1fbd33e1e7`
  - `mlx/lib/libmlx.so`: `deecd8206a3ebda3322eab1c320ddaaa49958485ea6e11e4dc7b73039ce56919`
- **Track A Wave 2 combo wheel provenance (`verified: match`):**
  - `mlx-omarchy==0.32.4.dev202612011744+b412bbe07`
  - `mlx/core.cpython-314-aarch64-linux-gnu.so`: `ade392b59becc1b75d17d571aa92599acdd92dd57d42ce785ce2141fb0925b4d`
  - `mlx/lib/libmlx.so`: `b452c787cafb97229233b71c424ca90bb7a13925d9ce6e92195af6e83035b98e`

## Matched Before / After on Baseline Wheel (`+29dcc1a20`, 64 tokens greedy)

| Prompt (len) | Mode | Decode tok/s | Speedup vs Plain | Token IDs vs Plain | Mean Accepted / 7 | Draft med (ms) | Verify med (ms) |
|---|---|---:|---:|---|---:|---:|---:|
| `chat` (52) | Plain greedy (`sha=edfcbd71f9bbd8ee`) | 5.35 | 1.00x | ref | — | — | — |
| `chat` (52) | Previous MTP (`main`, `gamma=7`) | 8.41 | 1.57x | **diverged** | 3.00 | 46.8 | 419.7 |
| `chat` (52) | Fast MTP (`bf16` fold, `row_sdpa`) | 10.90 | 2.04x | **64/64 identical** | 3.92 | 28.0 | 421.3 |
| `chat` (52) | Fast MTP (`q8` fold, `row_sdpa`) | 11.14 | 2.08x | **64/64 identical** | 3.92 | 18.4 | 421.9 |
| `chat` (52) | **Fast MTP (`q4` fold default, `row_sdpa`)** | **11.13** | **2.08x** | **64/64 identical** | **3.92** | **18.3** | **421.8** |
| `chat` (52) | Fast MTP (`q4` fold, `qb4` layers, `row_sdpa`) | 10.48 | 1.96x | **64/64 identical** | 3.57 | 12.6 | 422.3 |
| `code` (250) | Plain greedy (`sha=2c3efdb159679cb2`) | 5.27 | 1.00x | ref | — | — | — |
| `code` (250) | Previous MTP (`main`, `gamma=7`) | 10.24 | 1.94x | 64/64 identical | 3.85 | 47.9 | 422.5 |
| `code` (250) | **Fast MTP (`q4` fold default, `row_sdpa`)** | **10.83** | **2.05x** | **64/64 identical** | **3.85** | **18.9** | **425.4** |
| `eng` (70) | Plain greedy (`sha=4cc9fe38a971ba0a`) | 5.29 | 1.00x | ref | — | — | — |
| `eng` (70) | Previous MTP (`main`, `gamma=7`) | 6.96 | 1.31x | 64/64 identical | 2.15 | 44.8 | 417.4 |
| `eng` (70) | **Fast MTP (`q4` fold default, `row_sdpa`)** | **7.33** | **1.39x** | **64/64 identical** | **2.15** | **18.2** | **421.0** |
| `eng` (70) | Fast MTP (`q4` fold, `qb4` layers, `row_sdpa`) | 7.85 | 1.48x | **64/64 identical** | 2.32 | 12.8 | 421.1 |

### Gamma Sweep (`chat`, `q4` fold + `qb4` layers, `row_sdpa`)

- `gamma=3`: `9.49 tok/s` (`1.77x`), `ident=True`, `accept=2.20/3`, `draft=7.4 ms`, `verify=322.1 ms`
- `gamma=4`: `9.82 tok/s` (`1.84x`), `ident=True`, `accept=2.56/4`, `draft=9.1 ms`, `verify=348.9 ms`
- `gamma=5`: `9.73 tok/s` (`1.82x`), `ident=True`, `accept=2.77/5`, `draft=10.2 ms`, `verify=370.8 ms`
- `gamma=7`: `10.48 tok/s` (`1.96x`, `11.13 tok/s` at `qb0`), `ident=True`, `accept=3.57/7` (`3.92/7` at `qb0`)

## Verify `L`-Scaling Sweep (ms/call, `eng`)

| Mode / Context | `L=1` | `L=2` | `L=4` | `L=6` | `L=8` |
|---|---:|---:|---:|---:|---:|
| Baseline (`+29dcc1a20`) `ctx70` (`row_sdpa`) | 186.9 | 280.7 | 319.0 | 370.3 | 416.1 |
| Baseline (`+29dcc1a20`) `ctx512` (`row_sdpa`) | 194.5 | 282.8 | 327.3 | 381.7 | 428.7 |
| Track A Wave 2 (`+b412bbe07`) `ctx70` (`row_sdpa`) | 86.0 | 143.2 | 171.6 | 212.4 | 246.5 |
| Track A Wave 2 (`+b412bbe07`) `ctx512` (`row_sdpa`) | 87.3 | 151.3 | 177.0 | 220.5 | 256.6 |

## Dispatch Trace Summary (`MLX_OMARCHY_TRACE_DISPATCH=1`, 0 CPU tensor dispatches)

- `draft` (`main`): **597 GPU dispatches** (`0` CPU)
- `draft` (Fast MTP `q4`/`qb4`): **257 GPU dispatches** (`0` CPU, **2.32x fewer**)
- `verify(L=8)` (baseline `+29dcc1a20`): **12,062 GPU dispatches** (`0` CPU)
- `verify(L=8)` (Track A Wave 2 `+b412bbe07`): **6,504 GPU dispatches** (`0` CPU)

## Track A Wave 2 Combo (`+b412bbe07`, 64 tokens greedy)

- `chat` (`gamma=5`, `q4`/`qb4`, `row_sdpa`): **`11.50 -> 16.43 tok/s`** (**`1.43x`** on top of Track A Wave 2, **`3.07x`** vs 5.35 baseline), **64/64 identical** (`sha=edfcbd71f9bbd8ee`), `draft=10.1 ms`, `verify=215.6 ms`
- `code` (`gamma=4`, `q4`/`qb4`, `row_sdpa`): **`11.29 -> 17.99 tok/s`** (**`1.59x`** on top of Track A Wave 2, **`3.41x`** vs 5.27 baseline), **64/64 identical** (`sha=2c3efdb159679cb2`), `draft=9.4 ms`, `verify=195.7 ms`

## Stability & Recovery

- `GPU-TIMEOUTS before=0 after=0 delta=0`
- `FOREIGN-GPU-USED count=0`
- Vulkan device reopen: `REOPEN_OK mx=0.32.4.dev202612011518+29dcc1a20 val=64.0`
- Local CPU test matrix: fresh + idempotent `scripts/apply-mlx-lm-patches.sh` and `pytest tests/test_mlx_lm_inkling2_mtp.py tests/test_mlx_lm_inkling2_load.py` **8/8 passed** on both `mlx-lm 0.31.3` and `0.32` series.
