#!/usr/bin/env python3
"""Steady-state decode benchmark at a pinned generation length.

Every earlier decode tok/s row in this project was an EOS-truncated
short-burst rate: with a greedy prompt like "What is the capital of
France?" the model stops after 2-10 tokens, so --max-tokens 32 is only a
cap and never a measurement length. Those rates mix load, prompt
processing, startup, and a couple of decode steps, and are not
comparable across machines or wheels (see
receipts/2026-09-03-decode-metric-fix.md).

This script fixes the metric:
  - EOS is suppressed for the run, so generation produces exactly
    --tokens tokens.
  - The produced token count is asserted against the request. A short
    burst fails loudly with a nonzero exit instead of printing a rate.
  - Load is excluded. Prompt processing (prefill) is timed separately.
  - The decode rate is always printed with the token count it was
    measured over, e.g. "decode 1.97 tok/s over 64 tokens". A rate
    without its token count is not comparable and must not be quoted.
  - The EXACT generated token IDs travel with every run (the
    "generated_ids sha256:..." line and one JSON result line), so
    before/after greedy identity is decided on the IDs themselves.
    Never re-derive IDs via tokenizer.decode(ids) then encode(): the
    text round trip truncates and renormalizes and can both hide and
    fabricate divergences.

Run it with MLX_DISABLE_COMPILE=1 to match the receipt baseline.

Self-test (no GPU, no mlx needed): python3 bench_decode.py --self-test
proves the pinned length is honored, that the assertion fires when
generation stops early, and that the ID digest covers the exact IDs.
Self-test timings are meaningless; only the assertion behavior is
verified.

Exit codes: 0 measured; 1 pinned-length violation; 2 bad invocation or
unusable environment; 3 provenance refusal; 4 memory/OOM refusal.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import defer_tokens_guard  # noqa: E402


def ids_digest(ids):
    """Stable digest over the EXACT generated token IDs, in order.

    Greedy identity between two wheels is decided by comparing these
    digests. Never decide identity by tokenizer.decode(ids) followed by
    encode(): the text round trip truncates and renormalizes (special
    tokens, multi-byte characters, EOS), so it can hide a real ID
    divergence and can fabricate one. Compare the IDs themselves.
    """
    h = hashlib.sha256()
    h.update(",".join(str(int(i)) for i in ids).encode("ascii"))
    return h.hexdigest()[:16]


def run_generation(gen_iter, ids=None, stats=None, after_first=None):
    """Consume a token iterator, returning (token_times_ns, n_tokens).

    gen_iter yields one object per generated token. Timing wraps only
    the iteration, so it excludes load and prompt setup. When `ids` is
    a list, the exact generated token IDs are appended to it: each item
    is either a GenerationResponse (.token is the id) or a bare id
    (self-test stubs). Identity work never re-derives ids from decoded
    text. When `stats` is a dict, the first response's prompt_tokens
    (the count mlx_lm actually processed) is stored in it - never
    retokenized, never guessed. `after_first` runs once after the first
    response, letting memory measurements share the decode rate's
    inter-token window instead of including prefill.
    """
    times = []
    for item in gen_iter:
        times.append(time.monotonic_ns())
        if ids is not None:
            ids.append(getattr(item, "token", item))
        if stats is not None and "prompt_tokens" not in stats:
            pt = getattr(item, "prompt_tokens", None)
            stats["prompt_tokens"] = int(pt) if pt is not None else None
        if len(times) == 1 and after_first is not None:
            after_first()
    return times, len(times)


def memory_pool_delta(before, after):
    """Counter delta between two mx.get_memory_pool_stats() snapshots."""
    keys = (
        "strict_hits", "wide_hits", "misses", "driver_allocations",
        "releases", "released_bytes", "pool_bytes_at_miss")
    return {key: int(after.get(key, 0)) - int(before.get(key, 0))
            for key in keys}


def memory_pool_summary(before, after,
                        scope="decode_after_first_token"):
    """Summarize pool reuse for one measured decode window.

    The hit-rate denominator is allocation requests: strict hits + wide hits
    + misses. Driver allocations are reported separately because a miss can
    fail before reaching the driver, while a successful miss normally becomes
    one driver allocation.
    """
    delta = memory_pool_delta(before, after)
    hits = delta["strict_hits"] + delta["wide_hits"]
    requests = hits + delta["misses"]
    hit_rate = hits / requests if requests else None
    return {
        "scope": scope,
        "strict_hits": delta["strict_hits"],
        "wide_hits": delta["wide_hits"],
        "misses": delta["misses"],
        "driver_allocations": delta["driver_allocations"],
        "releases": delta["releases"],
        "released_bytes": delta["released_bytes"],
        "allocation_requests": requests,
        "hit_rate": hit_rate,
    }


def prefill_workspace_retained(n_layers, q_heads, step, length):
    """Bytes of f32 score planes one composed-route prefill eval holds.

    On flash-free routes each layer materializes a [q_heads, T, L] f32
    score plane and allocator temporaries are not released until the
    eval ends, so one eval retains n_layers * q_heads * min(step, L)
    * L * 4 bytes. T is bounded by min(step, L): a chunk cannot be
    larger than the prompt itself.
    """
    return n_layers * q_heads * min(step, length) * length * 4


def prefill_workspace_suggest(step, length, retained, bound=8 << 30):
    """Largest --prefill-step under `bound` retained bytes (mult. of 64)."""
    return max(64, int(min(step, length) * bound / retained / 64) * 64)


def is_memory_error(exc):
    """True when the exception is an allocator OOM (mlx or Vulkan)."""
    s = str(exc)
    return (("out of" in s.lower() and "memory" in s.lower())
            or "OUT_OF_DEVICE_MEMORY" in s or "OUT_OF_HOST_MEMORY" in s)


def generate_oom_refusal(exc, prompt_tokens, produced):
    """Exit(4) with a named refusal on memory errors; re-raise others.

    `produced` is the number of measured-run tokens emitted before the
    failure. Zero means the run died in or before the first token, so
    the prefill workspace is named outright; otherwise the OOM is only
    POSSIBLY the prefill workspace (KV growth or a decode-time
    allocation can OOM the same way) and the message says so.
    """
    if not is_memory_error(exc):
        raise exc
    kind = ("prefill workspace OOM" if produced == 0
            else "possible prefill workspace OOM")
    print(f"REFUSING TO EMIT NUMBERS: {kind} — "
          f"this device held ~{prompt_tokens} prompt tokens' worth of "
          f"per-layer f32 score planes to eval end ({exc}); rerun with "
          f"--prefill-step to bound the chunk size (verified: Qwen3-4B "
          f"ctx1921 completes at --prefill-step 512 on a ~15.5GB "
          f"discrete heap)",
          file=sys.stderr)
    sys.exit(4)


def result_line(decode_tps, ids, prefill_ns, prompt_tokens=None,
                device=None, defer_tokens=None, mtp_from_draft=None,
                kv_bits=None, prefill_step=None, memory_pool=None,
                peak_allocation_bytes=None):
    """One machine-readable JSON line per run (parse with json.loads)."""
    payload = {
        "engine": "bench_decode",
        "decode_tps": (round(decode_tps, 4)
                       if decode_tps is not None else None),
        "defer_tokens": defer_tokens,
        "generated": len(ids),
        "ids_sha256_16": ids_digest(ids),
        "ids_first": [int(i) for i in ids[:3]],
        "ids_last": [int(i) for i in ids[-3:]],
        "mtp_from_draft": mtp_from_draft,
        "prefill_s": round(prefill_ns / 1e9, 6),
        "prompt_tokens": prompt_tokens,
        "prefill_tps": (round(prompt_tokens / (prefill_ns / 1e9), 4)
                        if prompt_tokens and prefill_ns else None),
        "device": device,
    }
    if kv_bits is not None:
        payload["kv_bits"] = kv_bits
    if prefill_step is not None:
        payload["prefill_step"] = prefill_step
    if memory_pool is not None:
        payload["memory_pool"] = memory_pool
    if peak_allocation_bytes is not None:
        payload["peak_allocation_bytes"] = int(peak_allocation_bytes)
    return json.dumps(payload, sort_keys=True)


def report(prefill_ns, token_times, requested, ids=None,
           prompt_tokens=None, device=None, defer_tokens=None,
           mtp_from_draft=None, kv_bits=None, prefill_step=None,
           memory_pool=None, peak_allocation_bytes=None):
    """Print prefill and pinned-length decode rates, or fail loudly."""
    if defer_tokens is None:
        defer_tokens = defer_tokens_guard.require_defer_tokens("bench_decode")
    n = len(token_times)
    if n != requested:
        print(
            f"FAILED: requested {requested} tokens, generated {n}. "
            "This is the EOS-truncated short-burst defect; the decode "
            "rate below would be invalid, so none is emitted.",
            file=sys.stderr)
        sys.exit(1)

    decode_gaps = [b - a for a, b in zip(token_times, token_times[1:])]
    decode_ns = sum(decode_gaps)
    # A zero elapsed time yields no measurement, not an infinite rate: the
    # JSON line below must stay strict-JSON (json.dumps would emit a bare
    # NaN literal that non-Python consumers reject), matching prefill_tps's
    # None convention for its own degenerate case.
    decode_tps = (n - 1) / (decode_ns / 1e9) if decode_ns else None
    if decode_tps is None:
        print("decode unmeasured (no elapsed decode time) "
              f"over {n - 1} tokens ({n} requested, EOS suppressed)")
    else:
        print(f"decode {decode_tps:.2f} tok/s over {n - 1} tokens "
              f"({n} requested, EOS suppressed)")
    if defer_tokens is not None:
        print(f"defer_tokens {defer_tokens}")
    if prefill_ns:
        print(f"prefill {prefill_ns / 1e9:.3f}s (reported separately, "
              "excluded from decode)")
    # Contract (bench_matrix PROMPT_TOKENS_RE): exactly one line
    # "prompt_tokens <int>" and nothing else on it. When the response
    # carried no count, no line is emitted at all - consumers treat a
    # missing line as null; a guessed or padded line would be worse.
    if prompt_tokens is not None:
        print(f"prompt_tokens {prompt_tokens}")
    per_tok = decode_ns / max(1, n - 1) / 1e6
    print(f"decode mean per-token {per_tok:.1f} ms")
    if mtp_from_draft is not None:
        print(f"mtp from_draft {mtp_from_draft}")
    if memory_pool is not None:
        requests = memory_pool["allocation_requests"]
        hit_rate = memory_pool["hit_rate"]
        hit_text = f"{hit_rate * 100:.2f}%" if hit_rate is not None else "n/a"
        print(f"memory pool hit-rate {hit_text} over {requests} "
              "allocation requests "
              f"(strict_hits={memory_pool['strict_hits']} "
              f"wide_hits={memory_pool['wide_hits']} "
              f"misses={memory_pool['misses']} "
              f"driver_allocations={memory_pool['driver_allocations']})")
    if peak_allocation_bytes is not None:
        print(f"peak allocation {int(peak_allocation_bytes)} bytes "
              f"({int(peak_allocation_bytes) / 1048576:.1f} MiB, "
              "decode window)")
    if ids is not None:
        print(f"generated_ids sha256:{ids_digest(ids)} n={len(ids)} "
              f"first={','.join(str(int(i)) for i in ids[:3])} "
              f"last={','.join(str(int(i)) for i in ids[-3:])}")
        print(result_line(decode_tps, ids, prefill_ns,
                          prompt_tokens=prompt_tokens, device=device,
                          defer_tokens=defer_tokens,
                          mtp_from_draft=mtp_from_draft,
                          kv_bits=kv_bits,
                          prefill_step=prefill_step,
                          memory_pool=memory_pool,
                          peak_allocation_bytes=peak_allocation_bytes))
    return decode_tps


def self_test():
    """Prove pinning, the assertion, and the ID digest with stubs."""

    class StubTokenizer:
        eos_token_ids = {0}

    def stub_iter(n):
        for i in range(n):
            yield i

    # 1. Pinned length honored: 64 requested, 64 produced, no failure.
    times, n = run_generation(stub_iter(64))
    assert n == 64
    print("self-test: pinned length 64 honored "
          f"({len(times)} tokens produced)")

    # 2. Early stop fires the assertion (run_generation itself counts;
    # the real generator's stream_generate stops at EOS the same way).
    _, n = run_generation(stub_iter(3))
    assert n == 3
    try:
        report(prefill_ns=0, token_times=times[:3], requested=32)
    except SystemExit as e:
        assert e.code != 0
        print("self-test: short-burst assertion fired "
              f"(exit {e.code}) for 3 tokens vs 32 requested")
    else:
        raise AssertionError("short generation did not fail")

    # 3. Exactly-pinned run passes report().
    times, n = run_generation(stub_iter(32))
    report(prefill_ns=1_000_000, token_times=times, requested=32)

    # 4. The digest covers the EXACT ids in order. The stub iterable has
    # no encode/decode at all, so a decode->encode round trip would
    # crash here rather than pass: the identity path cannot be the text
    # one.
    exact = [5, 9214, 0, 151643, 7]
    got = []
    run_generation(iter(exact), got)
    assert got == exact, got
    want = hashlib.sha256(",".join(map(str, exact)).encode("ascii"))
    assert ids_digest(got) == want.hexdigest()[:16]
    assert ids_digest(exact[:-1] + [8]) != ids_digest(exact), (
        "digest did not notice a changed id")
    parsed = json.loads(result_line(1.0, exact, 0))
    assert parsed["ids_sha256_16"] == ids_digest(exact)
    assert parsed["generated"] == 5 and parsed["ids_first"] == [5, 9214, 0]
    print("self-test: exact generated-ID digest verified "
          "(no text round trip possible)")

    # 5. The prompt token count comes from the first response's
    # prompt_tokens - the field mlx_lm's GenerationResponse carries -
    # and is never guessed by retokenizing. A response without the
    # field reports unknown, not zero.
    class FakeResp:
        def __init__(self, token, prompt_tokens):
            self.token = token
            self.prompt_tokens = prompt_tokens

    stats = {}
    got = []
    run_generation((FakeResp(7, 11), FakeResp(8, 11)), got, stats)
    assert stats["prompt_tokens"] == 11 and got == [7, 8], stats
    bare_stats = {}
    run_generation([5, 6], [], bare_stats)
    assert bare_stats["prompt_tokens"] is None, bare_stats
    parsed = json.loads(result_line(1.0, exact, 1_000_000,
                                    prompt_tokens=11, device="probe"))
    assert parsed["prompt_tokens"] == 11 and parsed["device"] == "probe"
    assert parsed["prefill_tps"] == 11000.0, parsed
    missing = json.loads(result_line(1.0, exact, 1_000_000))
    assert missing["prompt_tokens"] is None and missing["prefill_tps"] is None
    print("self-test: prompt_tokens captured from the first response "
          "(unknown when absent, never guessed)")

    # 6. Prefill-workspace estimate and suggestion. The documented case:
    # Qwen3-4B (36 layers x 32 heads) at ctx1921, ladder-top step 2048.
    retained = prefill_workspace_retained(36, 32, 2048, 1921)
    assert retained == 36 * 32 * 1921 * 1921 * 4
    assert retained > 8 << 30
    # min(step, length): a chunk cannot exceed the prompt.
    assert prefill_workspace_retained(36, 32, 2048, 512) == \
        36 * 32 * 512 * 512 * 4
    suggest = prefill_workspace_suggest(2048, 1921, retained)
    assert suggest == 960 and suggest % 64 == 0
    assert prefill_workspace_retained(36, 32, suggest, 1921) <= 8 << 30
    print(f"self-test: workspace estimate verified (36x32x1921x1921 "
          f"f32 = {retained / 1e9:.1f}GB retained, suggest {suggest})")

    # 7. OOM refusal: memory errors exit(4) with the named label —
    # hard claim only when zero tokens were produced, softened to
    # "possible" once the run has emitted any; non-memory errors
    # re-raise untouched.
    import contextlib
    import io

    class _Boom(Exception):
        pass

    def refusal_message(exc, produced):
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            try:
                generate_oom_refusal(exc, 1921, produced)
            except SystemExit as e:
                return e.code, buf.getvalue()
        return None, buf.getvalue()

    code, msg = refusal_message(
        _Boom("vk::createBuffer: OUT_OF_DEVICE_MEMORY"), 0)
    assert code == 4 and "prefill workspace OOM" in msg
    assert "possible" not in msg
    code, msg = refusal_message(
        _Boom("vk::createBuffer: OUT_OF_DEVICE_MEMORY"), 7)
    assert code == 4 and "possible prefill workspace OOM" in msg
    code, msg = refusal_message(_Boom("out of memory"), 0)
    assert code == 4
    try:
        generate_oom_refusal(_Boom("not a memory failure"), 1921, 0)
    except _Boom:
        pass
    else:
        raise AssertionError("non-memory error was not re-raised")
    print("self-test: OOM refusal exits 4, named only at zero tokens, "
          "non-memory re-raised")

    # 8. result_line carries prefill_step only when set.
    with_step = json.loads(result_line(1.0, exact, 0, prefill_step=512))
    without_step = json.loads(result_line(1.0, exact, 0))
    assert with_step["prefill_step"] == 512
    assert "prefill_step" not in without_step
    print("self-test: prefill_step rides the result line when set")

    # 9. KV budget math (pure; no mlx import). A 6 GiB heap holding 4 GiB
    # of card weights with a 1 GiB workspace reserve leaves 1 GiB of KV:
    # Qwen3-4B shapes give 147456 B/token (36 layers x K and V x 8 kv
    # heads x 128 head dim x 2 bytes), so the cap is a few thousand
    # tokens and the over-budget request refuses.
    sys.path.insert(
        0, str(Path(__file__).resolve().parent.parent / "serve"))
    from mlx_omarchy_serve.vram_kv import (
        budget_report, kv_bytes_per_token, kv_context_cap)

    class StubArgs:
        num_hidden_layers = 36
        num_key_value_heads = 8
        head_dim = 128

    kv_tok = kv_bytes_per_token(StubArgs())
    assert kv_tok == 36 * 2 * 8 * 128 * 2, kv_tok
    quant_tok = kv_bytes_per_token(StubArgs(), kv_bits=8, kv_group_size=64)
    assert quant_tok == int(36 * 2 * (8 * 128 + (8 * 128) / 64 * 8)), quant_tok
    assert kv_bytes_per_token(StubArgs(), kv_bits=8, kv_group_size=0) is None
    assert kv_bytes_per_token(object()) is None
    cap = kv_context_cap(6 * 2**30, 4 * 2**30, kv_tok)
    assert cap == (1 * 2**30) // kv_tok - 256, cap
    assert kv_context_cap(6 * 2**30, None, kv_tok) is None
    assert kv_context_cap(0, 0, kv_tok) is None
    ok, _line = budget_report(kv_tok, cap, 512, 64)
    assert ok
    ok, _line = budget_report(kv_tok, cap, 512, 64 + 100000)
    assert not ok
    print("self-test: KV budget math pins the formulas and the cap")

    # 10. after_first marks the post-prefill decode window exactly once.
    calls = []
    times, n = run_generation(stub_iter(3),
                              after_first=lambda: calls.append(1))
    assert n == 3 and calls == [1], (n, calls)
    print("self-test: decode memory window starts after the first token")

    # 11. Memory-pool deltas use strict+wide hits over all allocation
    # requests, ride the human output, and ride the machine-readable line.
    before = {
        "strict_hits": 10, "wide_hits": 4, "misses": 8,
        "driver_allocations": 7, "releases": 2,
        "released_bytes": 1024, "pool_bytes_at_miss": 4096,
    }
    after = {
        "strict_hits": 16, "wide_hits": 10, "misses": 12,
        "driver_allocations": 11, "releases": 3,
        "released_bytes": 2048, "pool_bytes_at_miss": 8192,
    }
    pool = memory_pool_summary(before, after)
    assert pool["strict_hits"] == 6 and pool["wide_hits"] == 6
    assert pool["misses"] == 4 and pool["allocation_requests"] == 16
    assert pool["hit_rate"] == 0.75
    assert pool["driver_allocations"] == 4
    parsed = json.loads(result_line(1.0, exact, 0, memory_pool=pool,
                                    peak_allocation_bytes=123456))
    assert parsed["memory_pool"]["hit_rate"] == 0.75
    assert parsed["peak_allocation_bytes"] == 123456
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report(prefill_ns=0, token_times=[1, 2, 3], requested=3,
               ids=[1, 2, 3], memory_pool=pool,
               peak_allocation_bytes=123456)
    text = buf.getvalue()
    assert "memory pool hit-rate 75.00% over 16 allocation requests" in text
    assert "peak allocation 123456 bytes" in text
    print("self-test: memory-pool hit-rate and peak allocation verified")
    print("self-test: OK")


def main():
    # Self-test is stub-only and stays runnable anywhere; the guard
    # sits behind it so only real measurement refuses under simulation.
    if not ({"--self-test"} & set(sys.argv[1:])):
        import caps_sim_guard
        caps_sim_guard.refuse_if_simulated("bench_decode")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--tokens", type=int, default=64,
                    help="pinned number of generated tokens (not a cap)")
    ap.add_argument("--wheel", default=None,
                    help="wheel file this run claims to be testing; the "
                         "loaded libmlx.so and core extension are "
                         "hash-compared against it and any mismatch "
                         "refuses to emit a rate")
    ap.add_argument("--temp", type=float, default=0.0,
                    help="sampling temperature; 0.0 is greedy")
    ap.add_argument("--mtp", action="store_true",
                    help="run the Inkling2 MTP draft+verify arm: attaches "
                         "mtp.safetensors beside the target weights and "
                         "decodes through mtp_generate_step. Requires "
                         "--temp 0; the emitted IDs are the greedy-exact "
                         "contract the --no-mtp arm is compared against")
    ap.add_argument("--kv-bits", type=int, default=None,
                    help="quantize the KV cache to N bits (e.g. 8) for both "
                         "plain decode and --mtp")
    ap.add_argument("--kv-group-size", type=int, default=64,
                    help="group size for --kv-bits KV quantization (default 64)")
    ap.add_argument("--kv-reserve-mib", type=int, default=None,
                    help="device-local bytes held back from the KV budget "
                         "for activations and allocator slack, in MiB "
                         "(default: the backend's 1 GiB hybrid reserve)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup-tokens", type=int, default=4,
                    help="untimed tokens generated first")
    ap.add_argument("--memory-pool", action="store_true",
                    help="enable Vulkan allocation-pool tracking and report "
                         "pool hit-rate plus peak allocation for the decode "
                         "window after the first token; use with --tokens 256 "
                         "for the pinned memory-pool benchmark")
    ap.add_argument("--prefill-step", type=int, default=None,
                    help="prefill chunk size passed to generate_step; each "
                         "chunk is a separate eval, so its temporaries are "
                         "released between chunks. An explicit value "
                         "bypasses the per-device fence-step cap "
                         "(patches/mlx-lm-fence-step-cap.patch) and can "
                         "submit an eval past the 1000 ms drm_sched "
                         "fence timeout on small devices")
    ap.add_argument("--raw-prompt", action="store_true",
                    help="skip the chat template")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    if not args.model:
        ap.error("--model is required (path to the mlx_lm model)")
    if not args.prompt:
        ap.error("--prompt is required")
    if args.tokens < 2:
        ap.error("--tokens must be >= 2: a decode rate needs at least "
                 "one inter-token gap")
    if args.mtp and args.prefill_step is not None:
        ap.error("--prefill-step has no effect under --mtp: the "
                 "draft+verify path runs mtp_generate_step, which does "
                 "not take a prefill chunk size")
    if args.wheel and not Path(args.wheel).is_file():
        print(f"ERROR: --wheel {args.wheel} does not exist", file=sys.stderr)
        sys.exit(2)
    if args.memory_pool:
        # Keep the process-level diagnostic armed for embedders that read the
        # stderr summary too. The runtime API below is the authoritative
        # decode-window measurement; this env var covers allocations made
        # before that API can be enabled.
        os.environ.setdefault("MLX_OMARCHY_ALLOC_STATS", "1")
    # Same placement as the serve entry: clamp this thread BEFORE mlx starts its
    # stream threads, so they inherit uclamp_min (MLX_OMARCHY_UCLAMP_MIN, 0 = off).
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "serve"))
    try:
        from mlx_omarchy_serve.perf_placement import apply_from_env
        print("uclamp: " + apply_from_env()[1])
    except ImportError:
        print("uclamp: perf_placement not found, no clamp")
    # Provenance gate: no number leaves this process without the identity
    # of the binary that produced it. Runs BEFORE any mlx import so a
    # lying environment refuses instead of measuring.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mlx_provenance import (ProvenanceRefusal, installed_provenance,
                                provenance_line)
    try:
        prov = installed_provenance(
            expect_wheel=Path(args.wheel) if args.wheel else None)
        if prov["verified"] == "mismatch":
            raise ProvenanceRefusal(prov["mismatch"])
    except ProvenanceRefusal as exc:
        print(f"REFUSING TO EMIT NUMBERS: {exc}", file=sys.stderr)
        sys.exit(3)
    print(provenance_line(prov))
    if prov["verified"] == "no-mlx":
        print("mlx is not importable in this interpreter; cannot benchmark.",
              file=sys.stderr)
        sys.exit(2)
    # Pin MLX_OMARCHY_DEFER_TOKENS=0 before importing mlx_lm so deferred
    # token yield cannot shift decode tokens into prefill and inflate tok/s.
    defer_tokens_guard.pin_defer_tokens()
    import mlx.core as mx
    if args.memory_pool:
        required = ("get_memory_pool_stats", "set_memory_pool_tracking")
        missing = [name for name in required if not hasattr(mx, name)]
        if missing:
            print("ERROR: --memory-pool requires an mlx-omarchy build with "
                  "memory-pool stats bindings; missing " +
                  ",".join(missing), file=sys.stderr)
            sys.exit(2)
        mx.set_memory_pool_tracking(True)
    from mlx_lm.utils import load
    from mlx_lm.generate import stream_generate
    defer_tokens = defer_tokens_guard.require_defer_tokens("bench_decode")

    model, tokenizer = load(args.model)
    if args.mtp:
        from mlx_lm.models.inkling2.mtp import load_mtp, mtp_generate_step
        if load_mtp(model, args.model) is None:
            print("ERROR: --mtp requested but no mtp.safetensors plus "
                  "mtp_config found at " + str(args.model),
                  file=sys.stderr)
            sys.exit(2)
        if args.temp != 0.0:
            ap.error("--mtp requires --temp 0: the draft+verify contract "
                     "is identical tokens vs greedy")
    device = "unknown"
    try:
        di = mx.metal.device_info()
        device = (str(di.get("device_name", di)) if hasattr(di, "get")
                  else str(di))
    except Exception:
        pass  # hardware identity is best-effort; provenance stays exact
    from mlx_lm.sample_utils import make_sampler
    mx.random.seed(args.seed)
    sampler = None if args.temp == 0.0 else make_sampler(temp=args.temp)

    prompt = args.prompt
    if not args.raw_prompt and hasattr(tokenizer, "apply_chat_template"):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            add_generation_prompt=True)
    # Build the 150k-entry streaming detokenizer and tokenize once, outside the
    # measured window. stream_generate otherwise repeats both for warmup and
    # measurement even though this benchmark only records token IDs.
    if isinstance(prompt, str):
        add_special_tokens = (getattr(tokenizer, "bos_token", None) is None or
                              not prompt.startswith(tokenizer.bos_token))
        prompt = tokenizer.encode(
            prompt, add_special_tokens=add_special_tokens)
    prompt_ids = mx.array(prompt)
    tokenizer.eos_token_ids = set()
    detokenizer = tokenizer.detokenizer
    tokenizer._detokenizer_class = lambda _: detokenizer

    # Zero-OOM KV sizing (discrete heaps): before any generation, size the
    # KV budget from the device-local heap minus the card-resident weights
    # and refuse a prompt+token request that would overrun it. A refusal
    # here replaces the mid-decode allocation failure the run would hit.
    try:
        from mlx_omarchy_serve.vram_kv import (
            DEFAULT_WORKSPACE_RESERVE_BYTES, budget_report, kv_bytes_per_token,
            kv_context_cap)
        di_kv = mx.device_info()
        heap = int(di_kv.get("device_local_memory") or 0)
        if not di_kv.get("unified_memory") and heap > 0:
            weights = di_kv.get("device_local_weight_memory")
            if weights is None:
                print(
                    "kv-budget: device_local_weight_memory not reported by "
                    "this wheel; KV preflight skipped (weights UNKNOWN)",
                    file=sys.stderr)
            else:
                kv_per_token = kv_bytes_per_token(
                    getattr(model, "args", None),
                    kv_bits=args.kv_bits,
                    kv_group_size=args.kv_group_size)
                reserve = (args.kv_reserve_mib * (1 << 20)
                           if args.kv_reserve_mib is not None
                           else DEFAULT_WORKSPACE_RESERVE_BYTES)
                cap = kv_context_cap(
                    heap, int(weights), kv_per_token,
                    workspace_reserve_bytes=reserve)
                if cap is None:
                    print(
                        "kv-budget: KV bytes/token UNKNOWN for this model "
                        "config; KV preflight skipped",
                        file=sys.stderr)
                else:
                    ok, line = budget_report(
                        kv_per_token, cap, int(prompt_ids.size),
                        args.tokens + args.warmup_tokens)
                    print(line, file=sys.stderr)
                    if not ok:
                        sys.exit(4)
    except ImportError:
        print("kv-budget: vram_kv module not found; preflight skipped",
              file=sys.stderr)

    # Prefill workspace guard (discrete heaps only). On devices without a
    # flash-SDPA route the composed prefill materializes an f32
    # [q_heads, T, L] score plane per layer, and allocator temporaries
    # are not released until the eval ends — so one eval retains
    # n_layers * q_heads * T * L * 4 bytes (measured: Qwen3-4B ctx1921
    # peaked ~17.7GB on a ~15.5GB RTX 5060 Ti heap,
    # receipts/2026-12-16-rtx5060ti-ctx1921-prefill-oom.md).
    # --prefill-step bounds T per eval.
    # Warns early; the named OOM refusal below is the hard failure.
    try:
        di_guard = mx.device_info()
        margs = getattr(model, "args", None)
        n_layers = getattr(margs, "num_hidden_layers", None)
        q_heads = getattr(margs, "num_attention_heads", None)
        if (not di_guard.get("unified_memory") and n_layers and q_heads
                and not args.mtp):
            # Without --prefill-step the auto-chunker picks from a
            # headroom ladder topped at 2048, so the worst-case chunk
            # the estimate guards against is the ladder top — an
            # assumption, not the actual chunk the run will use.
            if args.prefill_step is not None:
                step = args.prefill_step
                step_label = "requested --prefill-step"
            else:
                step = 2048
                step_label = "auto-chunker ladder top estimate"
            length = int(prompt_ids.size)
            retained = prefill_workspace_retained(
                n_layers, q_heads, step, length)
            # The device-local heap (card VRAM) is not exposed to Python —
            # device_info total_memory sums every heap including the BAR.
            # 8 GiB of retained planes is beyond every discrete card in
            # the smallest supported class once weights and KV land.
            bound = 8 << 30
            if retained > bound:
                suggest = prefill_workspace_suggest(step, length, retained)
                print(f"WARNING: estimated prefill workspace "
                      f"{retained / 1e9:.1f}GB (composed-route estimate; "
                      f"{n_layers} layers x {q_heads} heads x "
                      f"{min(step, length)}x{length} f32 planes are held "
                      f"until the eval ends on this device, {step_label}) "
                      f"will not fit smaller discrete heaps on a "
                      f"flash-free route; --prefill-step {suggest} or "
                      f"smaller keeps it under ~8GiB",
                      file=sys.stderr)
    except Exception:
        pass  # advisory only; never block a run on the estimate

    # Fence-step warning: an explicit --prefill-step wins over the
    # patched mlx_lm fence cap ("an explicit prefill_step_size still
    # wins" — patches/mlx-lm-fence-step-cap.patch), so a value above
    # this device's measured cap can submit one eval that outruns the
    # 1000 ms drm_sched fence timeout. Advisory only; the kill switch
    # MLX_OMARCHY_FENCE_CAP=0 disables the cap itself, so it also
    # disables this warning.
    if args.prefill_step is not None:
        try:
            import mlx_lm.generate as _mlxlm_gen
            fence_cap = None
            if os.environ.get("MLX_OMARCHY_FENCE_CAP", "1") != "0":
                fence_cap = getattr(_mlxlm_gen, "_OMARCHY_FENCE_STEP_CAP",
                                    64)
                dev_name = str(mx.device_info().get("device_name", ""))
                for tag, cap in getattr(
                        _mlxlm_gen,
                        "_OMARCHY_FENCE_STEP_CAP_BY_DEVICE", ()):
                    if tag in dev_name:
                        fence_cap = cap
                        break
            if fence_cap is not None and args.prefill_step > fence_cap:
                print(f"WARNING: --prefill-step {args.prefill_step} "
                      f"exceeds this device's measured fence-step cap "
                      f"({fence_cap}); explicit steps bypass the "
                      f"drm_sched fence protection and risk a submit "
                      f"past the 1000 ms fence timeout",
                      file=sys.stderr)
        except Exception:
            pass  # advisory only; an unpatched mlx_lm has no cap table

    mtp_stats = {}

    def generate(n):
        detokenizer.reset()
        if args.mtp:
            prompt_cache = None
            if args.kv_bits is not None:
                prompt_cache = [
                    c.to_quantized(
                        group_size=args.kv_group_size, bits=args.kv_bits)
                    if hasattr(c, "to_quantized") else c
                    for c in model.make_cache()
                ]
            def mtp_iter():
                for y, _lp, from_draft in mtp_generate_step(
                        prompt_ids, model,
                        stream=mx.default_stream(mx.default_device()),
                        prompt_cache=prompt_cache,
                        max_tokens=n):
                    mtp_stats["from_draft"] = (
                        mtp_stats.get("from_draft", 0) + int(bool(from_draft)))
                    yield y
            return mtp_iter()
        gen_kwargs = {"max_tokens": n, "sampler": sampler}
        if args.prefill_step is not None:
            gen_kwargs["prefill_step_size"] = args.prefill_step
        if args.kv_bits is not None:
            gen_kwargs["kv_bits"] = args.kv_bits
            gen_kwargs["kv_group_size"] = args.kv_group_size
            gen_kwargs["quantized_kv_start"] = 0
        return stream_generate(
            model, tokenizer, prompt_ids, **gen_kwargs)

    generated_ids = []
    run_stats = {"prompt_tokens": int(prompt_ids.size)}
    times = []
    memory_pool_before = {}

    def begin_decode_memory_window():
        if not args.memory_pool:
            return
        memory_pool_before.clear()
        memory_pool_before.update(mx.get_memory_pool_stats())
        # The peak is scoped to the same post-first-token window as the pool
        # counter delta: resetting excludes prefill-only temporaries, while
        # resident weights and cache stay part of the reported peak resident
        # allocation (MLX counts them in active memory).
        mx.reset_peak_memory()

    try:
        if args.warmup_tokens:
            for _ in generate(args.warmup_tokens):
                pass
            mtp_stats.clear()

        t0 = time.monotonic_ns()
        times, n = run_generation(generate(args.tokens), generated_ids,
                                  run_stats,
                                  after_first=begin_decode_memory_window)
    except Exception as exc:
        generate_oom_refusal(exc, int(prompt_ids.size), len(generated_ids))
    prefill_ns = times[0] - t0 if times else 0
    memory_pool = None
    peak_allocation_bytes = None
    if args.memory_pool:
        if not memory_pool_before:
            print("ERROR: memory-pool measurement did not start after the "
                  "first token", file=sys.stderr)
            sys.exit(2)
        # The final token timestamp is already recorded; draining now keeps
        # the measurement honest without moving the decode-timing boundary.
        mx.synchronize()
        memory_pool = memory_pool_summary(
            memory_pool_before, mx.get_memory_pool_stats())
        peak_allocation_bytes = max(
            int(mx.get_peak_memory()), int(mx.get_active_memory()))
    report(prefill_ns, times, args.tokens, generated_ids,
           prompt_tokens=run_stats.get("prompt_tokens"), device=device,
           defer_tokens=defer_tokens,
           mtp_from_draft=(mtp_stats.get("from_draft") if args.mtp
                           else None),
           kv_bits=args.kv_bits,
           prefill_step=args.prefill_step,
           memory_pool=memory_pool,
           peak_allocation_bytes=peak_allocation_bytes)


if __name__ == "__main__":
    main()
