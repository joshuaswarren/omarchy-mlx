# G25: tool-call pass rate on a 99.3B banked sparse-MoE decode with mixed-precision expert quantization

2026-12-30, lane cez/0877e9c0 (branch `cez/g25-frontier-tool-calls`, PR #3168).
First frontier-class run of `tools/moe-decode-bench --checkpoint`: a 48-layer ×
128-expert Qwen3-MoE-shaped checkpoint declaring **99,297,525,760 parameters**, every
layer's experts packed affine at that layer's own bit width (cycling 2,2,2,3,
group 64) and loaded as **144 `BankedQuantizedSwitchLinear` modules** (vram/ram
banks, 32 planted hot experts per layer), decoded live through
`mlx_lm.generate.generate_step`. The receipt's headline field is
**`tool_call_pass_rate == 1.0`** — all four tool-call cases (get_weather,
set_timer, search_documents, get_weather with a multi-byte city) produced exactly
the scripted well-formed `<tool_call>` body through the production parser contract
(`mlx_lm.tool_parsers.json_tools`) and schema validation, one `generate_step`
forward per token through all 48 MoE layers.

**Scope: seeded random weights.** Like every checkpoint this harness writes,
`scripts/moe_expert_banks.py fixture` built it from seeded random weights with a
planted router (the repo's documented stand-in for machines without a real
checkpoint). The pass rate proves the decode/parse/validate pipeline at frontier
scale and the mixed-width banked decode path; it is not a pretrained model's
agentic quality, and the tok/s fields are harness numbers for this block on this
machine, not a served model's speed.

## Provenance

- Apple Mac Studio (Mac13,2, **Apple M1 Ultra**, 128 GB unified), macOS **26.6.2
  build 25G83**, arm64. macOS: no Vulkan/Mesa — the decode ran on **Metal 4**
  through upstream `mlx==0.32.4` (PyPI wheel, cp313); the patched banked loader is
  a pure mlx-lm patch and is backend-independent. `env.device = Device(gpu, 0)`.
- Provenance line: `mlx 0.32.4 mx=0.32.4 verified=match harness=fae59f6
  core.cpython-313-darwin.so=sha256:2e098722a444c9b5` — the loaded extension
  matched its wheel RECORD (`verified: match` in the receipt).
- mlx-lm `0.31.3` with this tree's full `patches/` series applied by
  `scripts/apply-mlx-lm-patches.sh` (the banked loader,
  `mlx-lm-moe-expert-banks.patch`, applies after `mlx-lm-moe-mixed-experts.patch`).
  Harness, `omarchy_mlx` and patch series from commit `fae59f624` (the branch
  head; the only later branch commit, `CI: the patched 0.32.0 tree is a
  --no-deps download`, touches `.github/workflows/` alone).
- Scratch venv under `/tmp` (python 3.13.18), pip cache inside the scratch; the
  pinned build oracle's system was not modified. `omlx-server` (another lane's
  resident Metal server, ~30 GB) shared the GPU and the memory throughout — the
  tok/s fields record that contention, the pass rate does not.
- Host names and local paths outside `/tmp/g25` are not recorded (the harness
  itself refuses a receipt that carries the host name).

## What the checkpoint is

`scripts/moe_expert_banks.py fixture /tmp/g25/ckpt` (receipt
`evidence/fixture-build.json`, started 2026-12-30T23:47:20Z, rc=0 after ~105 s):

- `--layers 48 --experts 128 --hidden 4096 --moe-inter 1280 --heads 32
  --kv-heads 8 --head-dim 128 --vocab 151936 --top-k 8 --seed 25`
- `--expert-bits 2,2,2,3` — 36 layers' experts at affine 2-bit group 64, 12 at
  affine 3-bit group 64 (`expert_bits.json`; the widths travel in the packed
  shapes, and the loader rebuilds each bank at its own width from headers alone).
- `--hot-experts 32 --device-local-heap-bytes 103079215104` — 32 planted hot
  experts per layer (router weights 10× on the hot rows), banks 7.75 GiB vram /
  23.2 GiB ram, 33.2 GiB on disk over 9 shards.
- `model.checkpoint_sha256 = 733de50043968b2dd9893033d13b86b2a2672ce594ba7a2b05af35b0c7ab6bcd`
  (sha256 over the config bytes, the weight map and every header entry).

## Command (the measured leg)

`HF_HUB_OFFLINE=1 venv/bin/python tools/moe-decode-bench/moe_decode_bench.py
--checkpoint /tmp/g25/ckpt --out /tmp/g25/receipt.json --min-model-params
95000000000 --warmup 1 --rounds 3 --prompt-tokens 64 --require-m-series`
(transcript: `evidence/run.log`); began 2026-12-30T23:50Z, exited 0 at
23:52:25Z. Gate, run on the same host immediately after and re-run in CI on the
pinned bytes:

```
python3 tools/moe-decode-bench/validate_receipt.py receipt.json \
  --expect-checkpoint --min-model-params 95000000000 --min-tool-pass 1.0 \
  --require-m-series    # accepted, exit 0
```

## Results (`receipt.json`, schema `moe-decode-bench/1`)

| field | value |
|---|---:|
| **tool_call_pass_rate** | **1.0** (4/4 cases, `violations: []`) |
| ttft_ms (median of 3) | 2184.94 |
| decode_tok_s (median of 3) | 9.56 |
| peak_vram_bytes (`mx.get_peak_memory`) | 39,264,570,956 |
| peak_ram_bytes (`ru_maxrss`) | 18,984,228,256 |
| decode_tokens | 64 (pinned; cold start kept apart) |
| declared params / banked modules | 99,297,525,760 / 144 |

`--require-m-series` held: the host is macOS arm64 on an Apple M chip, and the
provenance is a strict RECORD match. Per-case tool-call decode ran at
8.0–8.7 tok/s under the shared-GPU contention noted above.

## Receipt pin

`evidence/SHA256SUMS` covers `receipt.json`, `run.log` and
`fixture-build.json`. `receipt.json` pins at
`dc13f284cedf12bc20a5c2eda1751be9db362b7c66bd69c56cc15bc0e2b3a17b`; the CI job
`frontier-receipt-pin` (added with this receipt) holds those bytes and re-checks
the frontier contract — banked sparse MoE, affine expert quantization at two or
more bit widths, ≥ 95e9 declared parameters, `tool_call_pass_rate == 1.0`,
provenance `match`, no host name — on every PR that touches the harness, the
fixture writer or the placement module.

## Cleanup

The scratch tree (`/tmp/g25`: the 33 GiB checkpoint, the venv and the clone) is
removed from the host after this receipt lands; nothing outside `/tmp/g25` was
created, installed or modified.
