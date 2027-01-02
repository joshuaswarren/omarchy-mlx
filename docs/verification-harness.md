# 13-Gate Planted-Fault and Float64 KL Verification Harness

`tools/verify/` implements a 13-gate planted-fault and fail-closed float64 top-K KL verification harness for OpenAI-compatible inference servers, validated in CI via `.github/workflows/verify-harness.yml`.

## Provenance and License

The 13-gate planted-fault layout, stand-in server pattern, and top-K truncated KL estimator are adapted from [`jayleaton/subframe`](https://github.com/jayleaton/subframe) (Apache License 2.0, Copyright 2026 Jay Leaton), modified for `omarchy-mlx` runtime metadata (`omarchy_mlx` / `mlx_omarchy` / `omarchy`), Prometheus metric prefixes, and fail-closed CLI enforcement. Legacy compatibility keys (`subframe`, `recipe_kit`, and `rk:`) remain accepted so traces and servers using either naming convention can be checked.

## Design

Every gate proves two things before it is trusted:

1. **Honest control (PASS):** passes against a compliant server or the built-in stand-in (`tools/verify/mock_server.py`).
2. **Planted fault (FAIL):** fails when its corresponding fault is planted in the stand-in server (`selftest`), preventing vacuous checks.

Skipped gates never count as a pass: both `selftest` and `gate` exit non-zero if any selected gate is skipped. To check a subset of gates, select them explicitly with `--only` or exclude unsupported gates with `--skip`.

The harness uses the Python standard library only and runs without a GPU.

## Server Contract Requirements

The built-in stand-in (`tools/verify/mock_server.py`) implements the full contract below for harness self-testing. External servers must expose the endpoints and fields required by the selected gates; this repository does not bundle an `omarchy-mlx` HTTP server implementing the hash, load, or teacher-force extensions.

| Gate(s) | Required Server Endpoints and Fields |
| --- | --- |
| `canary`, `mmlu`, `grounded`, `tools` | `POST /v1/chat/completions` |
| `readiness`, `image_prefix_cache`, `cold_warm` | `POST /v1/chat/completions`, `GET /health` (or `/healthz`), plus prefix-cache proof via `usage.prompt_tokens_details.cached_tokens`, TTFT speedup, or `GET /metrics` prefix-cache counters; `image_prefix_cache` also requires distinct answers for distinct images (or a 4xx/501 text-only refusal) |
| `hashes`, `cache_parity`, `long_context`, `nondeterminism` | `POST /v1/chat/completions` and `POST /v1/completions` emitting `token_sha256` or `token_sha` under `omarchy_mlx`, `mlx_omarchy`, `omarchy`, `subframe`, `recipe_kit`, `rk`, `runtime`, `x_runtime`, `metadata`, or top-level; `cache_parity` and `long_context` require `usage.prompt_tokens_details.cached_tokens`; `long_context` uses `POST /tokenize`; `nondeterminism` reads `GET /v1/load` for concurrency overlap |
| `coding_acceptance` | Streaming `POST /v1/chat/completions`, `GET /health`, `GET /v1/models`, and `GET /metrics` exposing Prometheus series prefixed with `omarchy_mlx:`, `mlx_omarchy:`, `omarchy:`, or `rk:` |
| `kl_eval` | `POST /v1/internal/teacher_force` returning `{vocab_size, rows: [{top_ids, top_logits, row_lse}]}`, offline trace files (`--ref-trace` / `--cand-trace`), or a custom `--kl-cmd` emitting `{mean_kl, peak_kl, tokens_compared}` JSON |

## Documented Float64 KL Tolerances

`tools/verify/kl_eval.py` implements the fail-closed IEEE-754 float64 top-K truncated KL approximation (`estimator: "topk_truncated_kl_approx"`):

- Reference and candidate rows supply `(top_ids, top_logits, row_lse)`.
- Log-probabilities are evaluated in float64 as `log_p = logit - row_lse`, `p = exp(log_p)`.
- Missing candidate support uses `fallback_policy: "cand_min_log_prob_minus_2"` (`min(cand_log_probs) - 2.0`).
- Residual tail mass outside top-K is accounted for when `p_tail = max(0, 1 - sum(p)) > 1e-12`:
  `p_tail * (ln(p_tail) - ln(max(1e-12, 1 - q_sum)))`.
- Invalid inputs fail closed: empty rows, mismatched top-K widths, duplicate or out-of-vocab token IDs, non-finite or overflowing logits, `prob_sum > 1.0 + 1e-2`, zero reference mass, negative KL (`< -1e-4`), or insufficient `tokens_compared`.

| Metric | Documented Tolerance | Constant |
| --- | --- | --- |
| `mean_kl` | `<= 0.05` | `DEFAULT_MAX_MEAN_KL = 0.05` |
| `peak_kl` | `<= 0.50` | `DEFAULT_MAX_PEAK_KL = 0.50` |
| Self-reference (`ref == cand`) | `0.0` | `mean_kl == 0.0`, `peak_kl == 0.0` |

Any gate producing a `mean_kl` or `peak_kl` outside these documented tolerances fails closed (`enforce_kl_tolerances`) and exits non-zero.

## The 13 Gates and Planted Faults

| # | Gate | What It Verifies | Planted Fault |
| --- | --- | --- | --- |
| 1 | `hashes` | Greedy + seeded token SHA-256 parity (`omarchy_mlx.token_sha256` / `token_sha`) with topology layering and seed-shift negative check | `hashes`: recorded replies return mismatched token hashes |
| 2 | `cache_parity` | Salted fresh prompt (`cached_tokens == 0`) vs resumed repeat (`cached_tokens > 0`), exact token-hash match | `cache_parity`: resumed cached prompt returns different tokens |
| 3 | `long_context` | Long-context probe calibrated via `/tokenize`, `prompt_tokens` floor, `cached_tokens > 0`, resumed == fresh | `long_context`: resumed long prompt returns different tokens |
| 4 | `nondeterminism` | Concurrent barrier batch (greedy + sampled), `/v1/load` overlap (`peak >= 2`), identical output per mode | `nondeterminism`: concurrent requests diverge |
| 5 | `canary` | Nonce-prefixed probes (capital, count 1..12, Python `add`), rejecting empty, `U+FFFD`, and repetition loops | `canary`: probes return wrong answers |
| 6 | `mmlu` | Multiple-choice A-D accuracy above threshold (default `0.7`) | `mmlu`: returns wrong choice letter |
| 7 | `grounded` | Answerable fact accuracy (`>= 0.8`) and unanswerable abstention (`NOT STATED`, `0` fabricated) | `fabricate`: invents values for unanswerable prompts |
| 8 | `tools` | Multi-step OpenAI tool-call chain (`finish_reason == "tool_calls"`, JSON object arguments, final answer) | `tools`: emits malformed JSON arguments |
| 9 | `readiness` | Streaming/non-streaming tool-call matrix (zero leaked control tokens), prefix-cache retention across side requests, cold prefill depth scaling | `readiness`: leaks `[TOOL_CALLS]` and disables prefix cache |
| 10 | `image_prefix_cache` | Multimodal `image_url` PNG prefix reuse, distinct-image KV invalidation and answer divergence, text-only fail-closed 4xx, and post-image text prefix preservation | `image_prefix_cache`: `image_url` request wipes prefix cache |
| 11 | `cold_warm` | `/health` probe, cold miss vs warm shared-prefix cache hit speedup and steady decode tok/s | `cold_warm`: warm follow-ups miss cache and pay cold TTFT |
| 12 | `coding_acceptance` | Gates A-D: streaming tool round-trip, concurrent multi-slot needle recall + disconnect recovery, hot/cold KV parity, `/health` + `/v1/models` + `/metrics` | `coding_acceptance`: drops metrics series and corrupts needle recall |
| 13 | `kl_eval` | Float64 top-K truncated teacher-forced KL divergence (`POST /v1/internal/teacher_force` or custom `--kl-cmd`) within documented tolerances | `kl_eval`: perturbs candidate top-K logits so float64 KL exceeds tolerance |

## Usage

```sh
# Run all 13 gates clean (PASS) and with planted faults (FAIL)
python3 -m tools.verify selftest

# Run float64 KL math, boundary tolerance, and fail-closed self-checks
python3 -m tools.verify kl-eval --self-check

# Compare recorded teacher-forced top-K trace files
python3 -m tools.verify kl-eval --ref-trace ref.json --cand-trace cand.json

# Gate a compliant OpenAI-compatible server implementing the required contract
python3 -m tools.verify gate --url http://127.0.0.1:8080 --model local-model \
  --hashes hashes.json \
  --kl-cmd "python3 -m tools.verify kl-eval --url {url} --ref-url http://127.0.0.1:8081 --out {out}"

# Run unit and negative-control tests
python3 -m unittest discover -s tests -p "test_verify_harness.py" -v
```

## CI Workflow

`.github/workflows/verify-harness.yml` runs on every pull request (`opened`, `synchronize`, `reopened`), push to `main`, `workflow_dispatch`, and nightly schedule. It validates the verification harness itself against the built-in stand-in server (not model weights or `omarchy-mlx` backend outputs): it runs `selftest` (confirming all 13 honest-control gates pass, all 13 planted faults fail, and 0 gates are skipped), `kl-eval --self-check` (confirming float64 KL math and tolerance enforcement), and `tests/test_verify_harness.py`.
