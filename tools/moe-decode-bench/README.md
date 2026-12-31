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

## Requirements

- macOS on Apple Silicon (arm64), Linux with the `mlx-omarchy` wheel, or
  the upstream `mlx[cpu]` oracle for host-only checks
- Python 3.9+, `mlx`, `mlx-lm` (0.31.3 and the 0.32 line)
- The default fixture uses seeded random weights. Checkpoint modes read local files.

## Run

```bash
python3 tools/moe-decode-bench/moe_decode_bench.py \
    --out receipts/<date>/moe-decode.json --require-m-series
python3 tools/moe-decode-bench/validate_receipt.py receipts/<date>/moe-decode.json \
    --require-m-series --min-tool-pass 1.0
```

## Checkpoint mode (frontier-class, G25)

`--checkpoint DIR` runs the same perf and tool-call legs against a banked
sparse-MoE checkpoint as `scripts/moe_expert_banks.py` writes it
(`fixture`, or `materialize` of a real checkpoint), instead of the small
in-memory fixture:

```bash
python3 tools/moe-decode-bench/moe_decode_bench.py \
    --checkpoint /path/to/banked-model --out receipts/<date>/moe-decode-checkpoint.json \
    --min-model-params 95000000000
python3 tools/moe-decode-bench/validate_receipt.py receipts/<date>/moe-decode-checkpoint.json \
    --expect-checkpoint --min-model-params 95000000000 --min-tool-pass 1.0
```

The checkpoint's receipt carries the run as a `model` block instead of a
`fixture` block: the declared parameter count, the per-layer expert bit
widths from `expert_bits.json`, the banked-module count and bank sizes,
and a digest over the config, the weight map and every header. The banked
loader keeps ram banks lazy (never blanket-eval the tree), the scripted
tool-call selection is pinned within the checkpoint's own vocabulary, and
the loaded banks' bit widths are cross-checked against the headers before
any number is emitted. `--expect-checkpoint` gates exactly that contract:
banked sparse MoE, affine expert quantization at two or more bit widths
(mixed precision), and, with `--min-model-params`, a declared parameter
bar — 95000000000 pins the 95B+ frontier line.

## Trained model tool calls (G25)

`--trained-checkpoint DIR` uses the nine text shards, index, configs,
tokenizer and chat template of `mlx-community/Qwen3.5-122B-A10B-OptiQ-2bit`
at `8284ab1029a2b0114824175aa7f04740ff318934`. The harness checks their
digest and counts the loaded routed gate, up and down projections: 113
at 2 bits and 31 at 4 bits, with 8 of 256 experts active per token.
The upstream CPU run uses `mlx[cpu]==0.32.4`, `mlx-lm==0.31.3` and FP32
floating parameters with packed expert weights.

```bash
python3 tools/moe-decode-bench/moe_decode_bench.py --trained-checkpoint DIR \
    --warmup 1 --rounds 2 --out trained.json
python3 tools/moe-decode-bench/validate_receipt.py trained.json --expect-trained
```

Generation is greedy with thinking off and no scripted tokens. Each of
the four prompts requires one call that the model's `qwen3_coder` parser
can read, with the requested tool, schema and argument values. CI regrades
the normalized calls in `receipts/g25-moe-decode.json` without weights.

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

## Scripted tool calls (default and banked fixtures)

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
timings, ids digest), `memory`, `fixture` or `model`, `prompt`, `provenance` and
`env`. The env block is an allowlist of nine keys (platform, system,
machine, chip, python, mlx, mlx_lm, device, load1), each with a declared
value shape; the harness and the validator both reject an undeclared key
or a wrong shape, and both refuse the host name of the machine they run
on. The receipt never carries a host name.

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
ubuntu, drives the checkpoint leg on the CPU oracle through the patched
mlx-lm series (a scaled banked mixed-bits checkpoint: the code path, not
the performance), and gates the live 32-expert run on `macos-15` (Apple
Silicon) with `validate_receipt.py --require-m-series`. CI checks the
SHA-256 and tool-call scores of the banked and trained frontier receipts
on every PR that touches the harness.
