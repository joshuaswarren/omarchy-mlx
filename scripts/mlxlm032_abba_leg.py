#!/usr/bin/env python3
"""One leg of the stock mlx-lm 0.32 ABBA guard (4K/1 and 4K/4, local model).

Loads the INSTALLED mlx_lm (0.32.x) through the real ``mlx_lm.server``
code path - ``ModelProvider`` + ``LRUPromptCache`` + ``ResponseGenerator``
- and serves exact-4096-token prompts at a fixed concurrency. The leg is
one independent process: arm A must be launched with
``MLX_OMARCHY_SERVER_ROLLING_BATCH=0 MLX_OMARCHY_SERVER_ASYNC_DETOKENIZE=0``
and arm B with both ``=1``, so each build reads its configuration from the
environment exactly once. The A and B processes run the SAME installed
sources and the SAME wheel; the harness
(``scripts/mlxlm032_abba.py``) proves that identity and the ABBA output
parity. This script refuses to measure when any of these fail:

- the loaded mlx-omarchy binary does not match the installed wheel
  (``scripts/mlx_provenance.py`` refusal, exit 3),
- the default device is not ``mx.gpu`` under a Borealis/Honeykrisp
  (Vulkan) architecture - i.e. CPU fallback identity, exit 6,
- the installed mlx_lm is not 0.32.x, or does not reference the ABBA
  env flags anywhere in its installed sources, exit 7,
- a request produced fewer than ``--min-tokens`` measured tokens
  (model hit EOS early), exit 4,
- the prompt does not tokenize to exactly ``--prompt-tokens`` tokens,
  exit 5.

Everything numeric is printed as ONE final JSON line (last line of
stdout). No model, cache, or user paths are baked in: the model and the
interpreter arrive via argv.

Pure helpers (prompt builder, timing math, capture, digests) are
importable without mlx for offline tests.
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

FLAG_ROLLING = "MLX_OMARCHY_SERVER_ROLLING_BATCH"
FLAG_ASYNC = "MLX_OMARCHY_SERVER_ASYNC_DETOKENIZE"
DEFAULT_EXPECT_ARCH = "honeykrisp,borealis"
# Stock `mlx_lm.server` cli defaults the generation path reads.
STOCK_CLI_DEFAULTS = {
    "temp": 0.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "max_tokens": 256,
    "num_draft_tokens": 3,
    "kv_bits": None,
    "kv_group_size": 64,
    "quantized_kv_start": 0,
    "prompt_cache_bytes": None,
    "prompt_cache_size": 10,
    "prefill_step_size": 512,
    "decode_concurrency": 32,
    "prompt_concurrency": 8,
    "pipeline": False,
    "trust_remote_code": False,
    "chat_template": "",
    "use_default_chat_template": False,
    "chat_template_args": None,
    "adapter_path": None,
    "draft_model": None,
    "alias": "",
    "api_key": "",
    "allowed_origins": "",
}


class LegFailure(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class _CliArgs(SimpleNamespace):
    """Stock defaults plus a None fallback for fields only the patched
    install reads, so the same script serves baseline and patched trees."""

    def __getattr__(self, name):  # only called for missing attributes
        return None


def build_exact_prompt(tokenizer, n_tokens, seed_text, fill):
    """Tokenize-exact prompt: seed plus repeated `fill`, each append
    verified to add exactly one token, stopping at exactly n_tokens."""
    text = seed_text
    count = len(tokenizer.encode(text))
    if count >= n_tokens:
        raise LegFailure(
            5, f"seed_text already tokenizes to {count} >= {n_tokens} tokens")
    while count < n_tokens:
        text += fill
        new = len(tokenizer.encode(text))
        if new == count:
            raise LegFailure(
                5, f"fill {fill!r} stopped adding tokens at {count}")
        if new > n_tokens:
            raise LegFailure(
                5,
                f"fill {fill!r} added {new - count} tokens (>1); "
                "cannot land exactly on "
                f"{n_tokens}; pass a different --fill-word",
            )
        if new != count + 1:
            raise LegFailure(
                5,
                f"fill {fill!r} added {new - count} tokens at once; "
                "pass a single-token --fill-word",
            )
        count = new
    assert count == n_tokens
    return text


def decode_tok_s(n_tokens, t_first, t_last):
    """Decode throughput with TTFT and the initial token excluded:
    the remaining n_tokens-1 tokens over the first->last window."""
    if n_tokens < 2 or t_last <= t_first:
        return None
    return (n_tokens - 1) / (t_last - t_first)


def aggregate_decode_tok_s(requests):
    """Per-rep AGGREGATE decode throughput, the 4K/4 baseline number:
    sum(n_i - 1) over concurrent requests divided by the union decode
    window (max t_last - min t_first). TTFT and one initial token per
    request are excluded. `requests` are dicts with n_tokens, t_first,
    t_last (absolute times)."""
    spans = [(int(r["n_tokens"]), r["t_first"], r["t_last"])
             for r in requests]
    if not spans:
        return None
    decoded = sum(max(n - 1, 0) for n, _, _ in spans)
    t_first = min(t for _, t, _ in spans)
    t_last = max(t for _, _, t in spans)
    if decoded <= 0 or t_last <= t_first:
        return None
    return decoded / (t_last - t_first)


def ids_of(obj):
    """Echo per-request/response identifiers when the installed build
    carries them (stock 0.32 has none: fields stay None)."""
    return {
        "ctx_id": getattr(obj, "id", None),
        "ctx_request_id": getattr(obj, "request_id", None),
    }


def capture_response(v):
    """Content that must be identical across arms for the same request."""
    top = v.top_tokens
    if top is not None:
        top = [
            {k: t.get(k) for k in ("token", "logprob", "text") if k in t}
            if isinstance(t, dict)
            else t
            for t in top
        ]
    return {
        "token": v.token,
        "text": v.text,
        "finish_reason": v.finish_reason,
        "logprob": v.logprob,
        "top_tokens": top,
        **ids_of(v),
    }


def content_digest(captures):
    """Order-exact digest over full per-request streams (token ids,
    segment text, finish, logprobs, echoed ids)."""
    return hashlib.sha256(
        json.dumps(captures, sort_keys=True, default=str).encode()
    ).hexdigest()


def final_digest(captures):
    """Digest over what a consumer keeps: token id sequence, final text,
    finish reason, logprobs. Segment-boundary changes (async detok)
    must not move this."""
    text = "".join(c["text"] for c in captures)
    return hashlib.sha256(
        json.dumps(
            {
                "tokens": [c["token"] for c in captures],
                "final_text": text,
                "finish_reason": captures[-1]["finish_reason"],
                "logprobs": [c["logprob"] for c in captures],
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()


def scan_installed_flags(package_dir):
    """Which ABBA env flags any installed mlx_lm source references."""
    hits = {FLAG_ROLLING: False, FLAG_ASYNC: False}
    for path in sorted(Path(package_dir).rglob("*.py")):
        try:
            blob = path.read_text(errors="replace")
        except OSError:
            continue
        for flag in hits:
            if flag in blob:
                hits[flag] = True
    return hits


def installed_mlxlm_facts(server_file):
    import mlx_lm

    package_dir = Path(server_file).parent
    return {
        "version": mlx_lm.__version__,
        "package_dir": str(package_dir),
        "server_sha256": hashlib.sha256(
            Path(server_file).read_bytes()).hexdigest(),
    }


def vulkan_identity_refusal(info, expect_arch):
    """None when device_info proves a Vulkan device, else the refusal.

    overlay device_info.cpp derives `driver` (Borealis/Honeykrisp),
    `api_version` and `architecture` from the actual Vulkan capability
    report and may omit a literal `vulkan` substring. Proof is therefore:
    allowlisted architecture + a reported api_version, and - when the
    report carries a driver id - that id must itself be allowlisted.
    Anything else fails closed."""
    arch = str(info.get("architecture", "")).lower()
    allowed = [a.strip().lower() for a in expect_arch.split(",") if a.strip()]
    if arch not in allowed:
        return (
            f"device architecture {arch!r} is not a Vulkan driver id "
            f"({', '.join(allowed)}); refusing to measure (CPU fallback?)"
        )
    api_version = str(info.get("api_version", "")).strip()
    if not api_version:
        return (
            "device_info carries no api_version: an allowlisted "
            f"architecture ({arch!r}) without a capability-report "
            "api_version does not prove accelerator execution; refusing "
            "to measure"
        )
    driver = str(info.get("driver", "")).strip().lower()
    if driver and driver not in allowed \
            and not any(a in driver for a in allowed):
        return (
            f"device driver {driver!r} is not an allowlisted Vulkan "
            f"driver id ({', '.join(allowed)}); refusing to measure"
        )
    return None


def assert_device(expect_arch):
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    if mx.default_device() != mx.gpu:
        raise LegFailure(6, f"default device is {mx.default_device()}, not gpu")
    info = mx.device_info()
    if not hasattr(info, "get"):
        info = {"architecture": str(getattr(info, "architecture", info))}
    blob = json.dumps(info, default=str).lower()
    refusal = vulkan_identity_refusal(dict(info), expect_arch)
    if refusal is not None:
        raise LegFailure(6, f"{refusal} device_info={blob}")
    x = mx.arange(16, dtype=mx.float32)
    mx.eval(x)
    if (x * x).sum().item() != 1240.0:
        raise LegFailure(6, "gpu smoke evaluation wrong")
    return {
        "device": str(mx.default_device()),
        "device_info": info,
        "architecture": str(info.get("architecture", "")).lower(),
        "driver": str(info.get("driver", "")) or None,
        "api_version": str(info.get("api_version", "")) or None,
        "vulkan_string": "vulkan" in blob,
        "gpu_smoke": True,
        "mx_version": getattr(mx, "__version__", None),
    }


def make_cli_args(model, concurrency, cache_size, prefill_step_size):
    values = dict(STOCK_CLI_DEFAULTS)
    values.update(
        model=model,
        decode_concurrency=concurrency,
        prompt_concurrency=concurrency,
        prefill_step_size=prefill_step_size,
        prompt_cache_size=cache_size,
    )
    return _CliArgs(**values)


def run_requests(generator, args, gate, width, indices):
    """One rep: `width` requests released together by a barrier; returns
    per-request rows in index order."""
    def one(index):
        gen_args = args.gen_args
        request = args.request_factory(args.prompt, index)
        gate.wait()
        t0 = time.perf_counter()
        ctx, stream = generator.generate(request, gen_args, None)
        rows = []
        t_first = t_last = None
        for v in stream:
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            t_last = now
            rows.append(capture_response(v))
        # absolute marks for the per-rep aggregate window
        row_t_first, row_t_last = t_first, t_last
        if not rows:
            raise LegFailure(4, f"request {index} produced zero tokens")
        # The server-side tokenization is the authority: whatever the
        # generation context actually holds must still be exactly
        # --prompt-tokens tokens (and its prompt_count echoed if the
        # installed build carries one).
        ctx_prompt = getattr(ctx, "prompt", None)
        ctx_prompt_len = len(ctx_prompt) if ctx_prompt is not None else None
        if ctx_prompt_len is not None and ctx_prompt_len != args.prompt_tokens:
            raise LegFailure(
                5,
                f"request {index}: server-side prompt is {ctx_prompt_len} "
                f"tokens, expected {args.prompt_tokens}",
            )
        n = len(rows)
        row = {
            "index": index,
            "n_tokens": n,
            "ttft_s": t_first - t0,
            "window_s": (t_last - t_first) if n > 1 else None,
            "decode_tok_s": decode_tok_s(n, t_first, t_last),
            "content_sha": content_digest(rows),
            "final_sha": final_digest(rows),
            "first_token": rows[0]["token"],
            "finish_reason": rows[-1]["finish_reason"],
            "ctx": ids_of(ctx),
            "ctx_prompt_len": ctx_prompt_len,
            "ctx_prompt_count": getattr(ctx, "prompt_count", None),
        }
        if n < args.min_tokens:
            raise LegFailure(
                4,
                f"request {index}: {n} measured tokens < --min-tokens "
                f"{args.min_tokens} (model hit EOS early; tune "
                "--seed-text/--fill-word or lower --min-tokens)",
            )
        return row, row_t_first, row_t_last

    with cf.ThreadPoolExecutor(width) as pool:
        futures = [pool.submit(one, i) for i in indices]
        settled = [f.result(timeout=args.request_timeout) for f in futures]
    rows = [r for r, _, _ in settled]
    aggregate = aggregate_decode_tok_s(
        [{"n_tokens": r["n_tokens"], "t_first": tf, "t_last": tl}
         for r, tf, tl in settled])
    return rows, aggregate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True,
                        help="local model directory (weights stay outside "
                             "the repo)")
    parser.add_argument("--arm", required=True, choices=("A", "B"))
    parser.add_argument("--concurrency", type=int, default=1,
                        help="requests in flight (1 or 4)")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--prompt-tokens", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--min-tokens", type=int, default=32)
    parser.add_argument("--seed-text", default="Write a story about a "
                        "lighthouse keeper.")
    parser.add_argument("--fill-word", default=" counter",
                        help="must encode to exactly one token")
    parser.add_argument("--cache-size", type=int, default=10)
    parser.add_argument("--prefill-step-size", type=int, default=512)
    parser.add_argument("--logprobs", action="store_true",
                        help="separately enabled logprob capture + compare")
    parser.add_argument("--expect-arch", default=DEFAULT_EXPECT_ARCH)
    parser.add_argument("--mlxlm-version", default="0.32",
                        help="required installed mlx_lm version prefix")
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--check-only", action="store_true",
                        help="environment asserts only; no model load")
    args = parser.parse_args(argv)

    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))

    # Provenance first: refuse to measure a lying environment (exit 3).
    from mlx_provenance import installed_provenance, require_match

    provenance_line = require_match()
    prov = installed_provenance()

    import mlx_lm.server as sm

    facts = installed_mlxlm_facts(sm.__file__)
    if not facts["version"].startswith(args.mlxlm_version):
        raise LegFailure(
            7, f"installed mlx_lm {facts['version']} is not "
               f"{args.mlxlm_version}.x")
    flags_wired = scan_installed_flags(facts["package_dir"])
    if not all(flags_wired.values()):
        raise LegFailure(
            7, f"installed mlx_lm does not reference ABBA env flags: "
               f"{flags_wired}")

    device_facts = assert_device(args.expect_arch)
    env_echo = {
        FLAG_ROLLING: os.environ.get(FLAG_ROLLING),
        FLAG_ASYNC: os.environ.get(FLAG_ASYNC),
    }
    expected = {"A": ("0", "0"), "B": ("1", "1")}[args.arm]
    if (env_echo[FLAG_ROLLING], env_echo[FLAG_ASYNC]) != expected:
        raise LegFailure(
            8, f"arm {args.arm} requires {FLAG_ROLLING}={expected[0]} and "
               f"{FLAG_ASYNC}={expected[1]}; got {env_echo}")

    if args.check_only:
        print(json.dumps({"check_only": True, "provenance": provenance_line,
                          "wheel": {"dist": prov.get("dist"),
                                    "version": prov.get("dist_version"),
                                    "mx_version": prov.get("mx_version")},
                          "mlx_lm": facts,
                          "flags_wired": flags_wired,
                          "env": env_echo,
                          **device_facts}, default=str))
        return 0

    provider = sm.ModelProvider(
        make_cli_args(args.model, args.concurrency, args.cache_size,
                      args.prefill_step_size))
    provider.load(args.model)
    generator = sm.ResponseGenerator(
        provider, sm.LRUPromptCache(args.cache_size))
    tokenizer = provider.tokenizer

    prompt = build_exact_prompt(
        tokenizer, args.prompt_tokens, args.seed_text, args.fill_word)
    prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()
    prompt_token_ids = tokenizer.encode(prompt)
    if len(prompt_token_ids) != args.prompt_tokens:
        raise LegFailure(5, "post-hoc prompt token count mismatch")

    def request_factory(text, index):
        return sm.CompletionRequest("text", text, None, None, None)

    GenerationArguments = sm.GenerationArguments
    LogitsProcessorArguments = sm.LogitsProcessorArguments
    ModelDescription = sm.ModelDescription
    SamplingArguments = sm.SamplingArguments

    bound = SimpleNamespace(
        prompt=prompt,
        gen_args=None,  # set below; keep the namespace flat and explicit
        request_factory=request_factory,
        min_tokens=args.min_tokens,
        request_timeout=args.request_timeout,
        prompt_tokens=args.prompt_tokens,
    )
    gen_args = GenerationArguments(
        model=ModelDescription(args.model, "default_model", None),
        sampling=SamplingArguments(temperature=0.0, top_p=1.0, top_k=0,
                                   min_p=0.0, xtc_probability=0.0,
                                   xtc_threshold=0.1),
        logits=LogitsProcessorArguments(
            logit_bias=None, repetition_penalty=0.0,
            repetition_context_size=20, presence_penalty=0.0,
            presence_context_size=20, frequency_penalty=0.0,
            frequency_context_size=20),
        stop_words=[],
        max_tokens=args.max_tokens,
        num_draft_tokens=0,
        logprobs=args.logprobs,
        top_logprobs=1 if args.logprobs else 0,
        seed=None,
        chat_template_kwargs=None,
    )

    bound.gen_args = gen_args

    rows = []
    rep_walls = []
    rep_aggs = []
    try:
        # Warmup: compile/prefill shaders are not measured. Inside the
        # cleanup try so a warmup failure still joins the non-daemon
        # generation thread instead of hanging the leg.
        warm_gate = threading.Barrier(1)
        run_requests(generator, bound, warm_gate, 1, [0])

        for rep in range(args.reps):
            gate = threading.Barrier(args.concurrency)
            begin = time.perf_counter()
            rep_rows, rep_agg = run_requests(
                generator, bound, gate,
                args.concurrency, list(range(args.concurrency)))
            rep_walls.append(time.perf_counter() - begin)
            rep_aggs.append(rep_agg)
            for r in rep_rows:
                r["rep"] = rep
            rows.extend(rep_rows)
    finally:
        generator.stop_and_join()

    bad_prompt = [r["index"] for r in rows
                  if r["ctx_prompt_len"] not in (None, args.prompt_tokens)]
    if bad_prompt:
        raise LegFailure(
            5, f"requests {bad_prompt}: server-side prompt length "
               f"mismatch vs {args.prompt_tokens}")

    out = {
        "leg_json_version": 1,
        "arm": args.arm,
        "env": env_echo,
        "flags_wired": flags_wired,
        "provenance": provenance_line,
        "wheel": {"dist": prov.get("dist"),
                  "version": prov.get("dist_version"),
                  "mx_version": prov.get("mx_version")},
        "mlx_lm": facts,
        "device_facts": device_facts,
        "scenario": {
            "concurrency": args.concurrency,
            "prompt_tokens": args.prompt_tokens,
            "prompt_sha256": prompt_sha,
            "max_tokens": args.max_tokens,
            "min_tokens": args.min_tokens,
            "reps": args.reps,
            "logprobs": args.logprobs,
            "prefill_step_size": args.prefill_step_size,
            "cache_size": args.cache_size,
        },
        "requests": rows,
        "rep_wall_s": rep_walls,
        "rep_aggregate_decode_tok_s": rep_aggs,
        "content_digest": content_digest(rows),
        "final_digest": hashlib.sha256(
            json.dumps([r["final_sha"] for r in rows]).encode()).hexdigest(),
        # ABBA baseline number: per-rep aggregate decode tok/s
        # sum(n_i-1)/(max t_last - min t_first), meaned over reps.
        "aggregate_decode_tok_s_mean": (statistics.mean(rep_aggs)
                                        if any(a is not None
                                               for a in rep_aggs) else None),
        "decode_tok_s_mean": (statistics.mean(
            r["decode_tok_s"] for r in rows if r["decode_tok_s"])
            if any(r["decode_tok_s"] for r in rows) else None),
        "ttft_s_mean": statistics.mean(r["ttft_s"] for r in rows),
        "tokens_total": sum(r["n_tokens"] for r in rows),
    }
    print(json.dumps(out, default=str))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except LegFailure as failure:
        print(f"REFUSING TO MEASURE: {failure}", file=sys.stderr)
        sys.exit(failure.code)
