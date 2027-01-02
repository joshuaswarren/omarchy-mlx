# 13-Gate Planted-Fault and Float64 KL Verification Harness

`omarchy-mlx` ports the 13-gate planted-fault and float64 top-K KL verification harness pattern under `tools/verify/` and runs it in CI via `.github/workflows/verify-harness.yml`.

## Design

Every gate proves two things before it can be trusted:

1. **Green clean:** passes against a compliant OpenAI-compatible server or stand-in.
2. **Red planted:** fails when its corresponding fault is planted in the stand-in server (`selftest`), preventing vacuous checks.

The harness uses the Python standard library only and runs without a GPU.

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

Any gate producing a `mean_kl` or `peak_kl` outside these documented tolerances fails closed (`enforce_kl_tolerances`) and exits non-zero, failing the pull request in CI.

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
| 10 | `image_prefix_cache` | Multimodal `image_url` PNG prefix reuse, distinct-image KV invalidation, text-only fail-closed 4xx, and post-image text prefix preservation | `image_prefix_cache`: `image_url` request wipes prefix cache |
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

# Gate a running OpenAI-compatible omarchy-mlx server
python3 -m tools.verify gate --url http://127.0.0.1:8080 --model local-model \
  --hashes hashes.json \
  --kl-cmd "python3 -m tools.verify kl-eval --url {url} --ref-url http://127.0.0.1:8081 --out {out}"

# Run unit and negative-control tests
python3 -m unittest discover -s tests -p "test_verify_harness.py" -v
```

## CI Workflow

`.github/workflows/verify-harness.yml` runs on every pull request (`opened`, `synchronize`, `reopened`), push to `main`, `workflow_dispatch`, and nightly schedule. It runs `selftest`, `kl-eval --self-check`, and `test_verify_harness.py`, failing the pull request if any gate fails, any planted fault stays green, or any gate produces a KL divergence outside the documented tolerance.
