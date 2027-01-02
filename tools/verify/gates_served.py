"""Served verification gates 9-12: readiness, image_prefix_cache, cold_warm, and coding_acceptance."""
from __future__ import annotations

import base64
import json
import random
import re
import secrets
import statistics
import struct
import threading
import time
import zlib

from .client import TOOL_DEFS, GateResult, chat_request, disconnect_probe, http_get, needle_prompt, stream_chat

LEAKED_CONTROL_TOKENS = (
    "[TOOL_CALLS]",
    "[CALL_ID]",
    "[ARGS]",
    "[/TOOL_CALLS]",
    "<tool_call>",
    "</tool_call>",
    "<|tool_call|>",
    "<|tool_calls_section_begin|>",
    "<function=",
    "<|python_tag|>",
)
VISION_REFUSAL_STATUSES = (400, 404, 415, 422, 501)
METRIC_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$")
PREFIX_METRIC_POSITIVE = frozenset({"hit", "hits", "reused", "reuse", "cached"})
PREFIX_METRIC_NEGATIVE = frozenset({
    "miss", "misses", "uncached", "evict", "evicted", "eviction", "evictions",
    "error", "errors", "fail", "failed", "failures", "bypass", "bypassed",
})
OBSERVABILITY_METRIC_PREFIXES = ("omarchy_mlx:", "mlx_omarchy:", "omarchy:", "rk:")
COLD_VOCAB = (
    "the", "data", "code", "read", "write", "line", "file", "list", "node", "edge", "path", "port",
    "time", "step", "loop", "task", "work", "plan", "test", "run", "open", "save", "load", "send",
    "wait", "done", "next", "prev", "main", "core", "host", "disk", "page", "slot", "copy", "sort",
)
TYPED_TOOL = {
    "type": "function",
    "function": {
        "name": "configure_service",
        "description": "Configure a service with typed parameters.",
        "parameters": {
            "type": "object",
            "properties": {
                "service": {"type": "string"},
                "port": {"type": "integer"},
                "dry_run": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "limits": {
                    "type": "object",
                    "properties": {"retries": {"type": "integer"}, "mode": {"type": "string"}},
                    "required": ["retries", "mode"],
                },
            },
            "required": ["service", "port", "dry_run", "tags", "limits"],
        },
    },
}
PATCH_TOOL = {
    "type": "function",
    "function": {
        "name": "apply_patch",
        "description": "Write a multiline code patch to a file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "patch": {"type": "string"}},
            "required": ["path", "patch"],
        },
    },
}


def _leaked(text: str) -> list[str]:
    return [tok for tok in LEAKED_CONTROL_TOKENS if tok in (text or "")]


def _filler(nonce: str, approx_tokens: int, tag: str) -> str:
    vocab = ("oak", "bay", "elm", "sun", "dew", "fog", "map", "key", "ore", "ash", "arc", "jet")
    n = max(24, int(approx_tokens * 0.75))
    return " ".join([f"{tag}_{nonce}", *(vocab[i % len(vocab)] for i in range(n - 1))])


def _cold_prompt(depth: int, nonce: str) -> str:
    rng = random.Random(f"{nonce}:{depth}")
    body = " ".join(rng.choices(COLD_VOCAB, k=max(24, int(depth * 0.85))))
    return f"{nonce} cold prefill probe (depth={depth}):\n{body}\nReply with OK."


def _png_data_url(rgb: tuple[int, int, int], width: int = 56, height: int = 56) -> str:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = zlib.compress((b"\x00" + bytes(rgb) * width) * height)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _is_prefix_hit_metric(name: str) -> bool:
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", name.lower()) if tok]
    if not tokens or any(tok in PREFIX_METRIC_NEGATIVE for tok in tokens):
        return False
    pairs = {tuple(tokens[i : i + 2]) for i in range(len(tokens) - 1)}
    if ("cached", "tokens") in pairs:
        return True
    has_domain = ("prefix", "cache") in pairs or ("prompt", "cache") in pairs
    return has_domain and any(tok in PREFIX_METRIC_POSITIVE for tok in tokens)


def _parse_prefix_metrics(metrics_text: str) -> dict[str, float]:
    totals: dict[str, float] = {}
    for raw in metrics_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = METRIC_LINE.match(line)
        if m and _is_prefix_hit_metric(m.group(1)):
            totals[m.group(1)] = totals.get(m.group(1), 0.0) + float(m.group(2))
    return totals


def _validate_call(tc: dict, expected_name: str | None = None) -> tuple[dict | None, str | None]:
    call_id = str(tc.get("id") or "").strip()
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    name, raw_args = str(fn.get("name") or "").strip(), fn.get("arguments")
    if not call_id:
        return None, f"tool call {name or '<unnamed>'!r} missing id"
    if not name:
        return None, "tool call missing function.name"
    if expected_name and name != expected_name:
        return None, f"expected {expected_name!r}, got {name!r}"
    if isinstance(raw_args, dict):
        return raw_args, None
    if not isinstance(raw_args, str) or not raw_args.strip():
        return None, f"tool call {name!r} missing JSON arguments"
    try:
        parsed = json.loads(raw_args)
    except ValueError as err:
        return None, f"malformed tool call JSON for {name!r}: {err}"
    if not isinstance(parsed, dict):
        return None, f"tool call {name!r} arguments must be a JSON object"
    return parsed, None


def _run_tool_call_matrix(url: str, model: str, timeout_s: float = 180.0) -> list[str]:
    failures: list[str] = []
    for stream in (False, True):
        mode = "stream" if stream else "non_stream"
        # 1. Typed single tool call
        t1 = chat_request(
            url,
            model,
            {
                "messages": [{"role": "user", "content": "Call configure_service with service='worker-api', port=8443."}],
                "tools": [TYPED_TOOL],
                "temperature": 0.0,
                "max_tokens": 256,
            },
            timeout_s,
            stream=stream,
        )
        if not t1.get("ok"):
            failures.append(f"{mode}.typed_single: {t1.get('error')}")
        else:
            if leaked := _leaked(t1.get("content", "")):
                failures.append(f"{mode}.typed_single: leaked control tokens {leaked}")
            calls = t1.get("tool_calls") or []
            if t1.get("finish_reason") != "tool_calls" or not calls:
                failures.append(f"{mode}.typed_single: expected tool_calls")
            else:
                parsed, err = _validate_call(calls[0], "configure_service")
                if err:
                    failures.append(f"{mode}.typed_single: {err}")
                elif type(parsed.get("port")) is not int or type(parsed.get("dry_run")) is not bool:
                    failures.append(f"{mode}.typed_single: wrong parameter types")
        # 2. Multi-turn tool round-trip
        user_msg = {"role": "user", "content": "Call read_file with path='deploy_manifest.txt' and report CONFIG_TOKEN."}
        r1 = chat_request(url, model, {"messages": [user_msg], "tools": TOOL_DEFS, "temperature": 0.0, "max_tokens": 256}, timeout_s, stream=stream)
        calls = r1.get("tool_calls") or []
        if not r1.get("ok") or r1.get("finish_reason") != "tool_calls" or not calls:
            failures.append(f"{mode}.roundtrip: turn1 failed")
        else:
            _, err = _validate_call(calls[0], "read_file")
            if err:
                failures.append(f"{mode}.roundtrip: {err}")
            else:
                r2 = chat_request(
                    url,
                    model,
                    {
                        "messages": [
                            user_msg,
                            {"role": "assistant", "content": None, "tool_calls": calls},
                            {"role": "tool", "tool_call_id": calls[0]["id"], "content": "CONFIG_TOKEN=READY-7331"},
                        ],
                        "tools": TOOL_DEFS,
                        "temperature": 0.0,
                        "max_tokens": 256,
                    },
                    timeout_s,
                    stream=stream,
                )
                if not r2.get("ok") or "7331" not in (r2.get("content") or ""):
                    failures.append(f"{mode}.roundtrip: turn2 missed marker")
        # 3. Parallel tool calls + multiline patch + tool_choice=none
        par = chat_request(
            url,
            model,
            {"messages": [{"role": "user", "content": "Call BOTH list_dir and read_file."}], "tools": TOOL_DEFS, "temperature": 0.0, "max_tokens": 256},
            timeout_s,
            stream=stream,
        )
        p_calls = par.get("tool_calls") or []
        if not par.get("ok") or len(p_calls) < 2:
            failures.append(f"{mode}.parallel: expected >=2 calls, got {len(p_calls)}")
        patch = chat_request(
            url,
            model,
            {"messages": [{"role": "user", "content": "Call apply_patch for parser.py."}], "tools": [PATCH_TOOL], "temperature": 0.0, "max_tokens": 256},
            timeout_s,
            stream=stream,
        )
        pc = patch.get("tool_calls") or []
        if not patch.get("ok") or not pc:
            failures.append(f"{mode}.patch: missing call")
        else:
            parsed, err = _validate_call(pc[0], "apply_patch")
            if err or not isinstance((parsed or {}).get("patch"), str) or "\n" not in parsed["patch"]:
                failures.append(f"{mode}.patch: {err or 'missing newline in patch'}")
        none_res = chat_request(
            url,
            model,
            {"messages": [{"role": "user", "content": "Say hello."}], "tools": TOOL_DEFS, "tool_choice": "none", "temperature": 0.0, "max_tokens": 64},
            timeout_s,
            stream=stream,
        )
        if not none_res.get("ok") or none_res.get("tool_calls") or not (none_res.get("content") or "").strip():
            failures.append(f"{mode}.tool_choice_none: failed")
    return failures


def _run_prefix_cache_check(url: str, model: str, mock: bool = False, timeout_s: float = 180.0) -> list[str]:
    failures: list[str] = []
    prefix_tokens, ext_tokens = (200, 20) if mock else (6144, 200)
    nonce = secrets.token_hex(8)
    s0, m0 = http_get(url, "/metrics", timeout=15.0)
    before = _parse_prefix_metrics(m0) if s0 == 200 else {}
    msgs = [
        {"role": "system", "content": f"Session {nonce}. Concise coding assistant."},
        {"role": "user", "content": f"Digest ({nonce}):\n{_filler(nonce, prefix_tokens, 'ctx')}\nAcknowledge."},
    ]
    t1 = chat_request(url, model, {"messages": list(msgs), "temperature": 0.0, "max_tokens": 32}, timeout_s, stream=True)
    if not t1.get("ok"):
        return [f"turn1 cold failed: {t1.get('error')}"]
    msgs.append({"role": "assistant", "content": t1.get("content") or "Ack."})
    msgs.append({"role": "user", "content": f"Diff:\n{_filler(nonce, ext_tokens, 'turn2')}\nConfirm."})
    t2 = chat_request(url, model, {"messages": list(msgs), "temperature": 0.0, "max_tokens": 32}, timeout_s, stream=True)
    side = chat_request(
        url,
        model,
        {"messages": [{"role": "user", "content": f"Side task {nonce}: 4-word title."}], "temperature": 0.0, "max_tokens": 16},
        timeout_s,
        stream=True,
    )
    msgs.append({"role": "assistant", "content": t2.get("content") or "Confirmed."})
    msgs.append({"role": "user", "content": f"Diff 2:\n{_filler(nonce, ext_tokens, 'turn3')}\nConfirm."})
    t3 = chat_request(url, model, {"messages": list(msgs), "temperature": 0.0, "max_tokens": 32}, timeout_s, stream=True)
    if not (t2.get("ok") and side.get("ok") and t3.get("ok")):
        return ["prefix_cache turn failed"]
    s1, m1 = http_get(url, "/metrics", timeout=15.0)
    after = _parse_prefix_metrics(m1) if s1 == 200 else {}
    deltas = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in set(before) | set(after)}
    t1_ttft, t2_ttft, t3_ttft = float(t1["ttft_s"]), float(t2["ttft_s"]), float(t3["ttft_s"])
    if not mock and t1_ttft >= 0.02:
        if t2_ttft > 0.5 * t1_ttft:
            failures.append(f"turn2 warm TTFT ({t2_ttft:.4f}s) > 0.50x cold ({t1_ttft:.4f}s)")
        if t3_ttft > 0.5 * t1_ttft:
            failures.append(f"turn3 post-side TTFT ({t3_ttft:.4f}s) > 0.50x cold ({t1_ttft:.4f}s)")
    t1_pt, t2_c, t3_c = int(t1.get("prompt_tokens") or 0), t2.get("cached_tokens"), t3.get("cached_tokens")
    if t2_c is not None and t2_c < max(1, int(t1_pt * 0.5)):
        failures.append(f"turn2 cached_tokens={t2_c} < {max(1, int(t1_pt * 0.5))}")
    if t3_c is not None:
        min_t3 = max(1, int(t2_c * 0.75)) if t2_c is not None else max(1, int(t1_pt * 0.5))
        if t3_c < min_t3:
            failures.append(f"side-request evicted prefix cache: turn3={t3_c} < {min_t3}")
    if mock:
        if t2_c is None or t3_c is None:
            failures.append("missing cached_tokens on mock prefix_cache check")
    elif t2_c is None and t1_ttft < 0.02 and not any(v > 0 for v in deltas.values()):
        failures.append("no TTFT speedup, cached_tokens, or /metrics prefix-cache evidence")
    return failures


def _run_prefill_utilization_check(url: str, model: str, mock: bool = False, timeout_s: float = 180.0) -> list[str]:
    depths = (64, 128, 256, 512) if mock else (2048, 8192, 16384, 32768)
    failures: list[str] = []
    tps: list[tuple[int, float]] = []
    for depth in depths:
        res = chat_request(
            url,
            model,
            {"messages": [{"role": "user", "content": _cold_prompt(depth, secrets.token_hex(8))}], "temperature": 0.0, "max_tokens": 16},
            timeout_s,
            stream=True,
        )
        if not res.get("ok"):
            failures.append(f"cold prefill depth {depth} failed: {res.get('error')}")
        elif int(res.get("prompt_tokens") or 0) <= 0:
            failures.append(f"cold prefill depth {depth} reported prompt_tokens={res.get('prompt_tokens')}")
        elif (res.get("prefill_tps") or 0) > 0:
            tps.append((depth, float(res["prefill_tps"])))
    if not mock and len(tps) >= 2 and tps[0][1] / tps[-1][1] > 2.5:
        failures.append(f"cold prefill degraded {tps[0][1] / tps[-1][1]:.2f}x from depth {tps[0][0]} to {tps[-1][0]}")
    return failures


def readiness_gate(url: str, model: str | None = None, mock: bool = False) -> GateResult:
    """Gate 9: unified readiness (tool_call matrix, prefix_cache retention, cold prefill utilization)."""
    m = model or "mock"
    checks = {
        "tool_call": _run_tool_call_matrix(url, m),
        "prefix_cache": _run_prefix_cache_check(url, m, mock=mock),
        "prefill_utilization": _run_prefill_utilization_check(url, m, mock=mock),
    }
    ok_count = sum(1 for errs in checks.values() if not errs)
    bad = [f"{name}: {errs[0]}" for name, errs in checks.items() if errs]
    line = f"{ok_count}/{len(checks)} checks" + ("; " + "; ".join(bad[:3]) if bad else "")
    return GateResult("readiness", not bad, line, metrics={"passed": ok_count, "total": len(checks)})


def image_prefix_cache_gate(url: str, model: str | None = None, mock: bool = False) -> GateResult:
    """Gate 10: multimodal image_url prefix reuse, distinct-image invalidation, and text-only fail-closed."""
    m = model or "mock"
    prefix_tokens, ext_tokens, post_img_tokens = (256, 24, 32) if mock else (4096, 128, 192)
    nonce, failures = secrets.token_hex(8), []
    s0, m0 = http_get(url, "/metrics", timeout=15.0)
    before = _parse_prefix_metrics(m0) if s0 == 200 else {}
    img_a, img_b = _png_data_url((220, 30, 30)), _png_data_url((30, 80, 220))
    base_msgs = [
        {"role": "system", "content": f"Multimodal session {nonce}. Describe images concisely."},
        {"role": "user", "content": f"Context ({nonce}):\n{_filler(nonce, prefix_tokens, 'mmctx')}\nAcknowledge."},
    ]
    t1 = chat_request(url, m, {"messages": list(base_msgs), "temperature": 0.0, "max_tokens": 32}, 180.0, stream=True)
    if not t1.get("ok"):
        return GateResult("image_prefix_cache", False, f"turn1 failed: {t1.get('error')}", metrics={"mode": "failed"})
    asst1 = {"role": "assistant", "content": t1.get("content") or "Ack."}
    t2_msgs = [*base_msgs, asst1, {"role": "user", "content": f"Note:\n{_filler(nonce, ext_tokens, 'txtbase')}\nConfirm."}]
    t2 = chat_request(url, m, {"messages": t2_msgs, "temperature": 0.0, "max_tokens": 32}, 180.0, stream=True)
    if not t2.get("ok"):
        failures.append(f"turn2 baseline failed: {t2.get('error')}")
    pre_txt = f"Attached image ({nonce}): inspect carefully."
    post_txt = f"Post-image rubric ({nonce}):\n{_filler(nonce, post_img_tokens, 'postim')}\nState dominant color."
    mm_a = {"role": "user", "content": [{"type": "text", "text": pre_txt}, {"type": "image_url", "image_url": {"url": img_a}}, {"type": "text", "text": post_txt}]}
    t3_msgs = [*base_msgs, asst1, mm_a]
    t3 = chat_request(url, m, {"messages": t3_msgs, "temperature": 0.0, "max_tokens": 32}, 180.0, stream=True)
    t1_ttft, t1_pt, t2_c = float(t1.get("ttft_s") or 0.0), int(t1.get("prompt_tokens") or 0), t2.get("cached_tokens")
    if t2.get("ok") and t2_c is not None and t2_c < max(1, int(t1_pt * 0.5)):
        failures.append(f"turn2 baseline cached_tokens={t2_c} < {max(1, int(t1_pt * 0.5))}")
    t3_c = t4_c = t5_c = None
    if t3.get("ok"):
        mode = "vision"
        t4_msgs = [*t3_msgs, {"role": "assistant", "content": t3.get("content") or "Red."}, {"role": "user", "content": f"Follow-up:\n{_filler(nonce, ext_tokens, 'mmfu')}\nConfirm."}]
        t4 = chat_request(url, m, {"messages": t4_msgs, "temperature": 0.0, "max_tokens": 32}, 180.0, stream=True)
        mm_b = {"role": "user", "content": [{"type": "text", "text": pre_txt}, {"type": "image_url", "image_url": {"url": img_b}}, {"type": "text", "text": post_txt}]}
        t5 = chat_request(url, m, {"messages": [*base_msgs, asst1, mm_b], "temperature": 0.0, "max_tokens": 32}, 180.0, stream=True)
        if not t4.get("ok") or not t5.get("ok"):
            failures.append("turn4/turn5 multimodal probe failed")
        t3_c, t4_c, t3_pt = t3.get("cached_tokens"), t4.get("cached_tokens"), int(t3.get("prompt_tokens") or 0)
        if not mock and t1_ttft >= 0.02 and float(t3.get("ttft_s") or 0.0) > 0.5 * t1_ttft:
            failures.append("turn3 image TTFT > 0.50x cold turn1 TTFT")
        if t3_c is not None and t3_c < max(1, int(t1_pt * 0.5)):
            failures.append(f"turn3 image cached_tokens={t3_c} < expected prefix reuse")
        if t4.get("ok") and t4_c is not None and t4_c < max(1, int(t3_pt * 0.75)):
            failures.append(f"turn4 post-image cached_tokens={t4_c} < expected retention")
        t5_pt, t5_c = int(t5.get("prompt_tokens") or 0), t5.get("cached_tokens")
        min_uncached = max(12, len(post_txt.split()) // 2)
        if t5.get("ok") and t5_c is not None:
            if t5_pt <= 0:
                failures.append("turn5 reported cached_tokens without positive prompt_tokens")
            elif (t5_pt - int(t5_c)) < min_uncached:
                failures.append(f"turn5 reused stale image KV across distinct images (uncached={t5_pt - int(t5_c)})")
        t3_ans = " ".join((t3.get("content") or "").strip().lower().split())
        t5_ans = " ".join((t5.get("content") or "").strip().lower().split())
        if t5.get("ok") and (not t3_ans or not t5_ans or t3_ans == t5_ans):
            failures.append("distinct red and blue images produced identical or empty answers")
    elif t3.get("status") in VISION_REFUSAL_STATUSES:
        mode = "text_only_fail_closed"
        if not str(t3.get("error") or "").strip():
            failures.append(f"text-only image_url HTTP {t3.get('status')} lacked error message")
    else:
        mode = "failed"
        failures.append(f"turn3 image_url failed unexpectedly (HTTP {t3.get('status')}): {t3.get('error')}")
    t6_msgs = [*t2_msgs, {"role": "assistant", "content": t2.get("content") or "Confirmed."}, {"role": "user", "content": f"Post-image text:\n{_filler(nonce, ext_tokens, 'postmm')}\nConfirm."}]
    t6 = chat_request(url, m, {"messages": t6_msgs, "temperature": 0.0, "max_tokens": 32}, 180.0, stream=True)
    t6_c = t6.get("cached_tokens") if t6.get("ok") else None
    if not t6.get("ok"):
        failures.append(f"turn6 post-image text failed: {t6.get('error')}")
    else:
        if not mock and mode == "text_only_fail_closed" and t1_ttft >= 0.02 and float(t6.get("ttft_s") or 0.0) > 0.5 * t1_ttft:
            failures.append("turn6 post-image text TTFT > 0.50x cold turn1 TTFT")
        if t6_c is not None:
            min_t6 = max(1, int(t2_c * 0.75)) if t2_c is not None else max(1, int(t1_pt * 0.5))
            if t6_c < min_t6:
                failures.append(f"image request broke text prefix cache: turn6={t6_c} < {min_t6}")
    s1, m1 = http_get(url, "/metrics", timeout=15.0)
    after = _parse_prefix_metrics(m1) if s1 == 200 else {}
    deltas = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in set(before) | set(after)}
    if mode == "vision":
        if mock:
            if any(c is None for c in (t2_c, t3_c, t4_c, t5_c, t6_c)):
                failures.append("missing cached_tokens on mock image_prefix_cache check")
        elif t3_c is None and t1_ttft < 0.02 and not any(v > 0 for v in deltas.values()):
            failures.append("no TTFT speedup, cached_tokens, or /metrics prefix-cache evidence")
    elif mode == "text_only_fail_closed":
        if mock:
            if t2_c is None or t6_c is None:
                failures.append("missing cached_tokens on mock text_only_fail_closed check")
        elif t6_c is None and t1_ttft < 0.02 and not any(v > 0 for v in deltas.values()):
            failures.append("no TTFT speedup, cached_tokens, or /metrics prefix-cache evidence")
    line = f"mode={mode}, img_cached={t3.get('cached_tokens')}, post_text_cached={t6.get('cached_tokens')}" if not failures else f"mode={mode}: " + "; ".join(failures)[:220]
    return GateResult("image_prefix_cache", not failures, line, metrics={"mode": mode, "img_cached_tokens": t3.get("cached_tokens"), "post_text_cached_tokens": t6.get("cached_tokens")})


def cold_warm_gate(url: str, model: str | None = None, mock: bool = False, max_tokens: int = 32) -> GateResult:
    """Gate 11: cold-start miss vs warm-start shared-prefix cache-hit speedup and steady decode."""
    m, failures = model or "mock", []
    status, _ = http_get(url, "/health", timeout=15.0)
    if status != 200:
        status, _ = http_get(url, "/healthz", timeout=15.0)
    if status != 200:
        failures.append("/health readiness probe failed")
    prefix_tokens, ext_tokens = (160, 20) if mock else (4096, 64)
    nonce = secrets.token_hex(8)
    base_msgs = [
        {"role": "system", "content": f"Cold-warm session {nonce}. Reply concisely."},
        {"role": "user", "content": f"Document ({nonce}):\n{_filler(nonce, prefix_tokens, 'cw')}\nSummarize header."},
    ]
    cold = chat_request(url, m, {"messages": list(base_msgs), "temperature": 0.0, "max_tokens": max_tokens}, 180.0, stream=True)
    if not cold.get("ok"):
        return GateResult("cold_warm", False, f"cold request failed: {cold.get('error')}")
    cold_c, cold_pt = cold.get("cached_tokens"), int(cold.get("prompt_tokens") or 0)
    if cold_c is not None and cold_c > max(32, int(cold_pt * 0.15)):
        failures.append(f"cold request had unexpected prefix hit: cached_tokens={cold_c}")
    asst = {"role": "assistant", "content": cold.get("content") or "Ack."}
    warm_runs = []
    for idx in range(2):
        msgs = [*base_msgs, asst, {"role": "user", "content": f"Warm #{idx + 1}:\n{_filler(f'{nonce}_{idx}', ext_tokens, 'warm')}\nConfirm."}]
        res = chat_request(url, m, {"messages": msgs, "temperature": 0.0, "max_tokens": max_tokens}, 180.0, stream=True)
        warm_runs.append(res)
        if not res.get("ok"):
            failures.append(f"warm #{idx + 1} failed: {res.get('error')}")
    ok_warm = [r for r in warm_runs if r.get("ok")]
    warm_ttft = warm_decode = speedup = None
    warm_c = None
    if ok_warm:
        cold_ttft = float(cold.get("ttft_s") or 0.0)
        warm_ttft = round(statistics.median(float(r["ttft_s"]) for r in ok_warm), 4)
        warm_decode = round(statistics.median(float(r["decode_tps"]) for r in ok_warm), 2)
        cvals = [int(r["cached_tokens"]) for r in ok_warm if r.get("cached_tokens") is not None]
        warm_c = int(statistics.median(cvals)) if cvals else None
        speedup = round(cold_ttft / warm_ttft, 3) if warm_ttft > 0 and cold_ttft > 0 else None
        if warm_c is not None and warm_c < max(1, int(cold_pt * 0.5)):
            failures.append(f"warm cached_tokens={warm_c} < {max(1, int(cold_pt * 0.5))}")
        if mock:
            if warm_c is None:
                failures.append("missing cached_tokens on mock cold_warm check")
        elif cold_ttft >= 0.015:
            if warm_ttft >= cold_ttft:
                failures.append(f"warm TTFT ({warm_ttft:.4f}s) not faster than cold ({cold_ttft:.4f}s)")
            elif warm_ttft > 0.65 * cold_ttft:
                failures.append(f"warm TTFT ({warm_ttft:.4f}s) > 0.65x cold ({cold_ttft:.4f}s)")
        elif warm_c is None:
            failures.append("cold TTFT below floor and cached_tokens missing")
        if warm_decode <= 0:
            failures.append("warm decode_tps was 0")
    line = (
        f"cold_ttft={cold.get('ttft_s')}s warm_ttft={warm_ttft}s speedup={speedup}x warm_cached={warm_c} warm_decode={warm_decode} tok/s"
        if not failures
        else "; ".join(failures)[:220]
    )
    return GateResult("cold_warm", not failures, line, metrics={"cold_ttft_s": cold.get("ttft_s"), "warm_ttft_s": warm_ttft, "warm_cached_tokens": warm_c})


def coding_acceptance_gate(url: str, model: str | None = None, mock: bool = False) -> GateResult:
    """Gate 12: coding acceptance sub-gates A-D (tool_calling, multi_chat, nvme_kv, observability)."""
    m, t0 = model or "mock", time.perf_counter()
    prompt_len = 256 if mock else 4096
    sub: dict[str, list[str]] = {"tool_calling": [], "multi_chat": [], "nvme_kv": [], "observability": []}
    # Gate A: streaming OpenAI tool calling + role=tool round-trip
    tc1 = stream_chat(url, m, {"messages": [{"role": "user", "content": "Call read_file with path='README.md'."}], "tools": TOOL_DEFS, "temperature": 0.0, "max_tokens": 128}, 180.0)
    calls = tc1.get("tool_calls") or []
    if not tc1.get("ok") or tc1.get("finish_reason") != "tool_calls" or not calls:
        sub["tool_calling"].append("turn1 expected tool_calls")
    else:
        _, err = _validate_call(calls[0], "read_file")
        if err:
            sub["tool_calling"].append(err)
        else:
            tc2 = stream_chat(
                url,
                m,
                {
                    "messages": [
                        {"role": "user", "content": "Call read_file with path='README.md'."},
                        {"role": "assistant", "content": None, "tool_calls": calls},
                        {"role": "tool", "tool_call_id": calls[0]["id"], "content": "READY-4242"},
                    ],
                    "tools": TOOL_DEFS,
                    "temperature": 0.0,
                    "max_tokens": 128,
                },
                180.0,
            )
            if not tc2.get("ok") or not (tc2.get("content") or "").strip():
                sub["tool_calling"].append("turn2 round-trip failed")
    # Gate B: concurrent multi-slot needle recall + interleaved decode + disconnect recovery
    long_res: list[dict | None] = [None, None]
    short_res: list[dict | None] = [None]
    barrier = threading.Barrier(3)

    def run_long(idx: int) -> None:
        tag = f"SLOT{idx}-NEEDLE-{7100 + idx}"
        barrier.wait(timeout=30)
        r = stream_chat(url, m, {"messages": [{"role": "user", "content": needle_prompt(tag, prompt_len, f"mc{idx}_{int(t0)}")}], "max_tokens": 64, "temperature": 0.0}, 180.0)
        r["needle_ok"] = bool(r.get("ok")) and tag in (r.get("content") or "")
        r["tag"] = tag
        long_res[idx] = r

    def run_short() -> None:
        barrier.wait(timeout=30)
        time.sleep(0.02)
        short_res[0] = stream_chat(url, m, {"messages": [{"role": "user", "content": "Count from 1 to 12."}], "max_tokens": 64, "temperature": 0.0}, 180.0)

    threads = [threading.Thread(target=run_long, args=(0,), daemon=True), threading.Thread(target=run_long, args=(1,), daemon=True), threading.Thread(target=run_short, daemon=True)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(60)
    for i, r in enumerate(long_res):
        if r is None or not r.get("needle_ok"):
            sub["multi_chat"].append(f"session {i} missed needle {None if r is None else r.get('tag')}")
    if not (short_res[0] and short_res[0].get("ok")):
        sub["multi_chat"].append("interleaved short decode failed")
    if not disconnect_probe(url, m, needle_prompt("ABORT-CHECK", prompt_len, f"ab_{int(t0)}"), 0.02):
        sub["multi_chat"].append("post-disconnect health failed")
    # Gate C: hot vs spilled cold KV parity
    tag_c = "TIERED-NEEDLE-9041"
    body_c = {"messages": [{"role": "user", "content": needle_prompt(tag_c, prompt_len, "nvme_fixed")}], "max_tokens": 64, "temperature": 0.0, "seed": 42}
    hot = stream_chat(url, m, body_c, 180.0)
    for i in range(2):
        stream_chat(url, m, {"messages": [{"role": "user", "content": needle_prompt(f"SPILL-{i}", prompt_len, f"sp_{i}")}], "max_tokens": 8, "temperature": 0.0}, 180.0)
    cold = stream_chat(url, m, body_c, 180.0)
    if not hot.get("ok") or tag_c not in (hot.get("content") or ""):
        sub["nvme_kv"].append("hot pass missed needle")
    if not cold.get("ok") or tag_c not in (cold.get("content") or ""):
        sub["nvme_kv"].append("cold pass missed needle")
    if hot.get("token_sha") and cold.get("token_sha") and hot["token_sha"] != cold["token_sha"]:
        sub["nvme_kv"].append("hot/cold token_sha mismatch")
    # Gate D: observability (/health, /v1/models, Prometheus /metrics with omarchy_mlx:/omarchy:/rk: prefix)
    hs, _ = http_get(url, "/health", timeout=15.0)
    ms, mb = http_get(url, "/v1/models", timeout=15.0)
    ps, pb = http_get(url, "/metrics", timeout=15.0)
    if hs != 200:
        sub["observability"].append(f"/health HTTP {hs}")
    try:
        if ms != 200 or not isinstance(json.loads(mb).get("data"), list):
            sub["observability"].append(f"/v1/models HTTP {ms}")
    except ValueError:
        sub["observability"].append("/v1/models invalid JSON")
    series = [ln for ln in pb.splitlines() if ln and not ln.startswith("#") and ln.startswith(OBSERVABILITY_METRIC_PREFIXES)]
    if ps != 200 or not series:
        sub["observability"].append(f"/metrics missing omarchy_mlx:/rk: series (HTTP {ps}, count={len(series)})")
    ok_count = sum(1 for errs in sub.values() if not errs)
    bad = [f"{name}: {errs[0]}" for name, errs in sub.items() if errs]
    line = f"{ok_count}/{len(sub)} gates" + ("; " + "; ".join(bad[:3]) if bad else "")
    return GateResult("coding_acceptance", not bad, line, metrics={"passed": ok_count, "total": len(sub)})
