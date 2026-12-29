# moe-decode-bench: live sparse-MoE decode benchmark

One run decodes through a sparse mixture-of-experts block on the
accelerator and writes a JSON receipt with the five numbers a decode
change moves:

| field | meaning |
|---|---|
| `ttft_ms` | time to the first token in hand, prompt processing included (median of the timed rounds) |
| `decode_tok_s` | `(tokens - 1) / decode window`, prefill and first token excluded (median of the timed rounds) |
| `peak_vram_bytes` | `mx.get_peak_memory()`: peak MLX-managed accelerator buffers over the run |
| `peak_ram_bytes` | the process's peak resident set (`ru_maxrss`), tokenizer and framework included |
| `tool_call_pass_rate` | share of tool-call cases whose live decode produced one well-formed call that names an offered tool and satisfies its schema |

On Apple Silicon both memory numbers draw from one unified memory pool;
they overlap and are not additive.
The `memory` block also records a post-decode snapshot of every expert's
weights and peak system-wide pressure on Apple Silicon.

## Requirements

- macOS on Apple Silicon (arm64), or Linux with the `mlx-omarchy` wheel
- Python 3.9+, `mlx`, `mlx-lm` (0.31.3 and the 0.32 line)
- No model download: the fixture is built from seeded random weights

## Run

```bash
python3 tools/moe-decode-bench/moe_decode_bench.py \
    --out receipts/<date>/moe-decode.json --require-m-series
python3 tools/moe-decode-bench/validate_receipt.py receipts/<date>/moe-decode.json \
    --require-m-series --min-tool-pass 1.0
```

The harness prints the provenance line (`scripts/mlx_provenance.py`: the
loaded mlx binary against its wheel RECORD, plus the harness commit), then
one JSON result line, and writes the receipt. `validate_receipt.py` is the
gate CI uses: it fails closed on a missing or non-positive field, a pass
rate below the minimum, counts that disagree with the pass rate, a
missing round, a `provenance.verified` other than `match`, or (with
`--require-m-series`) a host that is not macOS arm64 on an Apple M chip.

Options: `--experts` (32), `--top-k` (4), `--layers` (2), `--dim` (128),
`--heads` (4), `--kv-heads` (2), `--ffn` (256), `--seed` (0),
`--prompt-tokens` (128), `--tokens` (64 pinned decode tokens),
`--warmup` (2), `--rounds` (5), `--tool-cases` (4).

Exit codes: 0 measured; 1 pinned-length violation (no receipt); 2 bad
invocation or unusable environment; 3 provenance or capability-simulation
refusal; 4 memory refusal; 5 `--require-m-series` on a host that is not
Apple Silicon.

## The fixture

`moe_fixture.py` builds a two-layer decoder whose feed-forward blocks are
sparse MoE: 32 routed experts, top-4 per token, through
`mlx_lm.models.switch_layers.SwitchGLU` (`mx.gather_mm` with per-token
expert indices), the same path the served MoE checkpoints take. Attention
is RoPE GQA with `mlx_lm.models.cache.KVCache`, and the decode loop is
`mlx_lm.generate.generate_step`, so the benchmark times the production
prefill, KV growth, routing and expert gather, with about 6.5M parameters.

The tokenizer is byte-level with a fixed chat template, so any tool-call
body encodes without a tokenizer download. Weights are random: the perf
numbers are the harness's numbers for this block on this machine, not a
served model's. To benchmark a real checkpoint use `scripts/bench_decode.py`
or the `score_bench.py` protocol in `docs/BENCHMARKS.md`.

## What `tool_call_pass_rate` measures here

Each of the four cases (`get_weather`, `set_timer`, `search_documents`,
`get_weather` with a multi-byte city) runs a live prefill and one forward
per token through the MoE block, with token selection constrained to a
known-good `<tool_call>` JSON body through `generate_step`'s
`logits_processors` hook. The decoded text goes through the production
parser contract (`mlx_lm.tool_parsers.json_tools`: one `<tool_call>`
body, JSON object with `name` and `arguments`) and a schema check
(required properties, declared types, enums, no undeclared arguments). A
case passes only when the emitted ids equal the script, the body parses,
and the schema check is clean. On the fixture the expected rate is 1.0;
the rate proves the decode, parse and validation pipeline. A model's own
tool-call reliability is a different measurement and needs that model.

## Receipt

Top level carries `schema` (`moe-decode-bench/1`), the five fields, the
full per-round `ttft` and `decode` distributions, `decode_tokens`,
`cold_start` (first round before warm-up, kept apart from the warm
median), `decode_digest` (sha256 over the exact generated ids of every
timed round), `ids_sha256` (one digest per timed round) and `first_ids`
(first eight ids of each round), so greedy identity between two builds is
decided on the ids; `tool_calls` (per-case pass, violations, tokens,
timings, ids digest), `memory`, `fixture`, `prompt`, `provenance` and
`env`. The env block is an allowlist of nine keys (platform, system,
machine, chip, python, mlx, mlx_lm, device, load1), each with a declared
value shape; the harness and the validator both reject an undeclared key
or a wrong shape, and both refuse the host name of the machine they run
on. The receipt never carries a host name.

### Apple Silicon memory

`memory.expert_residency` has one row per zero-based `(layer, expert)`
(64 rows by default). After the last timed decode and before tool calls,
the harness queries Darwin `mincore` on the live gate, up and down weight
buffers. Each row counts only the bytes intersecting that expert's slices,
including when two experts share a page. `resident_bytes` plus
`paged_out_bytes` equals `weight_bytes`; router and KV bytes are excluded.

- `VRAM`: resident in an MLX Metal shared buffer (DLPack device Metal).
- `RAM`: resident in a CPU buffer.
- `swap`: at least one byte is on a page Darwin marks `MINCORE_PAGED_OUT`.
  This includes the compressor pager and does not imply a disk write.

These are logical tiers on one pool, not separate physical VRAM and RAM.
The fixture keeps all experts in its stacked projections, including experts
not selected by the last token. Neither `vm_stat` nor `system_profiler`
identifies experts. An indeterminate page fails the run instead of turning
a system-wide swap counter into an expert assignment.

`memory.peak_unified_memory_pressure` records two independent sampled
maxima from weight materialization through the tool leg. The harness
samples at both boundaries and waits 50 ms between background probes:

- `peak_level` is the worst kernel pressure level (`normal`, `warning`,
  `critical`) from `sysctl -n kern.memorystatus_vm_pressure_level`.
- `peak_bytes` is the largest observed working set: the sum of `Pages
  active`, `Pages wired down` and `Pages occupied by compressor` in **one**
  `vm_stat` snapshot, times its page size. `peak_vm_stat` retains those
  counters. `peak_percent` is this working set divided by `physical_bytes`
  (`sysctl -n hw.memsize`), as a percentage, not the kernel pressure level.

To enforce the 48 GB configuration, run the validator with
`--require-m-series --require-memory-gib 48`. The gate checks the capacity
(51,539,607,552 bytes), recomputes the peak from the captured counters and
checks each expert's tier and byte totals. CI takes the expected capacity
from `system_profiler SPHardwareDataType`.

## Tests

```bash
python3 tools/moe-decode-bench/moe_decode_bench.py --self-test
python3 tools/moe-decode-bench/validate_receipt.py --self-test
python3 -m pytest -q tools/test_moe_decode_bench.py
```

All three run on a machine without mlx: the measurement loop, perf leg
and tool leg are driven with a stub `generate_step` and a stub logits
processor, and the tool modules import `mlx` only inside their live
functions.

CI: `.github/workflows/moe-decode-bench.yml` runs the unit tests on
ubuntu and the live 32-expert run on `macos-15` (Apple Silicon), gates
the receipt with `validate_receipt.py --require-m-series`, and uploads it
as the run artifact.
