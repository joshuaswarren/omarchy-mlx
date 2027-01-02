"""Stand-in OpenAI HTTP/SSE server with deterministic hashes, top-K teacher_force logits, and 13 planted faults."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
import itertools
import json
import math
import threading
import time

FAULTS = (
    "hashes",
    "cache_parity",
    "long_context",
    "nondeterminism",
    "canary",
    "mmlu",
    "fabricate",
    "tools",
    "readiness",
    "image_prefix_cache",
    "cold_warm",
    "coding_acceptance",
    "kl_eval",
)
CANARY = {
    "17*23": "391",
    "capital of France": "Paris",
    "Count from 1 to 12": "1 2 3 4 5 6 7 8 9 10 11 12",
    "function add(a, b)": "def add(a, b):\n    return a + b",
}
LETTERS = "ABCD"
VOCAB_SIZE = 4096


def full_hash(sha: str) -> str:
    return sha if len(sha) == 64 else sha + hashlib.sha256(sha.encode()).hexdigest()[:52]


def _teacher_force_rows(tokens: list[int], top_k: int, perturbed: bool) -> list[dict]:
    """Build deterministic top-K logit rows with exact float64 row_lse; perturbed swaps/shifts logits to spike KL."""
    k = max(2, min(int(top_k), 64))
    rows: list[dict] = []
    for pos, tok in enumerate(tokens):
        base_id = (int(tok) * 31 + pos * 17) % (VOCAB_SIZE - k - 4)
        ids = [(base_id + j) % VOCAB_SIZE for j in range(k)]
        logits = [3.4 - 0.35 * j for j in range(k)]
        # Add realistic residual tail mass outside top-K so tail accounting is exercised every run.
        lse = math.log(sum(math.exp(x) for x in logits) + 0.08)
        if perturbed:
            ids = list(reversed(ids))
            logits = [3.4 - 0.35 * j + (0.2 if j % 2 == 0 else -0.2) for j in range(k)]
            lse = math.log(sum(math.exp(x) for x in logits) + 0.08)
        rows.append({"top_ids": ids, "top_logits": logits, "row_lse": lse})
    return rows


class Listener(ThreadingHTTPServer):
    daemon_threads, request_queue_size = True, 128

    def server_bind(self):
        # Skip socket.getfqdn() reverse-DNS lookup in HTTPServer.server_bind().
        super(HTTPServer, self).server_bind()
        host, port = self.server_address[:2]
        self.server_name, self.server_port = str(host), port


class Mock:
    def __init__(
        self,
        name="mock",
        recorded=(),
        mmlu=(),
        chains=(),
        grounded=(),
        fault=None,
        cache_words=4000,
        context=49152,
        delay=0.002,
        together_s=0.04,
        chunk_delay=0.0002,
        prefill_tps=2500.0,
        supports_vision: bool = True,
        ignore_image_content: bool = False,
        omit_cached_tokens: bool = False,
        port=0,
    ):
        if fault not in (None, *FAULTS):
            raise ValueError(f"unknown fault {fault}: choose from {', '.join(FAULTS)}")
        self.name, self.fault, self.cache_words, self.context = name, fault, cache_words, context
        self.supports_vision = supports_vision
        self.ignore_image_content = ignore_image_content
        self.omit_cached_tokens = omit_cached_tokens
        if fault in ("readiness", "cold_warm"):
            self.cache_words = 0
        self.delay, self.together_s, self.chunk_delay, self.prefill_tps, self.port = (
            delay,
            together_s,
            chunk_delay,
            prefill_tps,
            port,
        )
        self.recorded = {self.key(r["prompt"], r["temperature"], r.get("seed"), r["max_tokens"]): r for r in recorded}
        self.answers = {r["question"]: r["answer"] for r in mmlu}
        self.chains = list(chains)
        self.grounded = list(grounded)
        self.kept: OrderedDict[tuple, int] = OrderedDict()
        self.lock, self.active, self.disconnects, self.counter = threading.Lock(), 0, 0, itertools.count()
        self.prefix_cache_hits = self.cached_tokens_total = self.draft_accepted = self.draft_tokens = 0
        self.open = {"chat_completions": 0, "completions": 0}
        self._ctx = threading.local()

    @staticmethod
    def key(prompt: str, temperature: float, seed, max_tokens: int) -> tuple:
        return prompt, float(temperature), seed if temperature else None, max_tokens

    def __enter__(self):
        self.http = Listener(("127.0.0.1", self.port), _handler(self))
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"
        threading.Thread(target=self.http.serve_forever, args=(0.01,), daemon=True).start()
        return self

    def __exit__(self, *_):
        self.http.shutdown()
        self.http.server_close()

    def refusal(self, body: dict, words: int) -> str | None:
        if body.get("n", 1) != 1:
            return "n must be 1; multiple choices are not supported"
        if body.get("top_logprobs") is not None and not body.get("logprobs"):
            return "top_logprobs requires logprobs: true"
        penalty = body.get("presence_penalty")
        if penalty is not None and not -2 <= penalty <= 2:
            return "presence_penalty must be between -2 and 2, or null"
        if words + body.get("max_tokens", 16) > self.context:
            return f"This server's maximum context length is {self.context} tokens"
        if not self.supports_vision and _has_image_url(body):
            if self.fault == "image_prefix_cache":
                with self.lock:
                    self.kept.clear()
            return "unsupported content part type `image_url`; only `text` content parts are supported"
        return None

    def peek_cached(self, words: tuple) -> int:
        with self.lock:
            best = 0
            for kept in self.kept:
                n = next((i for i, (a, b) in enumerate(zip(kept, words, strict=False)) if a != b), min(len(kept), len(words)))
                best = max(best, n)
            return min(best, max(0, len(words) - 1))

    def keep(self, words: tuple) -> None:
        with self.lock:
            if self.cache_words:
                self.kept[words] = len(words)
                self.kept.move_to_end(words)
                while sum(self.kept.values()) > self.cache_words and len(self.kept) > 1:
                    self.kept.popitem(last=False)

    def reply(self, body: dict, prompt: str, together: bool) -> dict:
        temperature, tokens = body.get("temperature", 1.0) or 0, body.get("max_tokens", 16)
        sampling = [body.get(k) for k in ("top_k", "top_p")] if temperature else []
        record = self.recorded.get(self.key(raw_prompt(body), temperature, body.get("seed"), tokens))
        salt = ""
        if self.fault == "cache_parity" and getattr(self._ctx, "cached", 0) > 0:
            salt = "cache-parity"
        if self.fault == "long_context" and getattr(self._ctx, "cached", 0) > 0 and len(prompt.split()) >= 200:
            salt = "long-context"
        if self.fault == "nondeterminism" and together:
            salt = f"batch{next(self.counter) % 2}"
        if record:
            sha = record["token_sha"] if self.fault != "hashes" else hashlib.sha256(prompt.encode()).hexdigest()[:12]
            digest = full_hash(sha)
            if salt:
                digest = hashlib.sha256((digest + salt).encode()).hexdigest()
            text = record.get("text") or " ".join(f"w{digest[i % 60 : i % 60 + 4]}" for i in range(tokens))
            return {"text": text, "sha256": digest, "tokens": tokens, "finish": "length"}
        digest = hashlib.sha256(
            json.dumps([prompt, temperature, body.get("seed") if temperature else None, sampling, tokens, salt]).encode()
        ).hexdigest()
        words = tokens if body.get("ignore_eos") else 8
        text = self.answer(body, prompt) or " ".join(f"w{digest[i % 60 : i % 60 + 4]}" for i in range(words))
        if isinstance(text, dict):
            leak = "[TOOL_CALLS]" if self.fault == "readiness" else ""
            return {"text": leak, "sha256": digest, "tokens": 9, "finish": "tool_calls", "tool_calls": [text]}
        if isinstance(text, list):
            leak = "[TOOL_CALLS]" if self.fault == "readiness" else ""
            return {"text": leak, "sha256": digest, "tokens": 9 * len(text), "finish": "tool_calls", "tool_calls": text}
        count = tokens if body.get("ignore_eos") else min(tokens, len(text.split()) + 1)
        return {"text": text, "sha256": digest, "tokens": count, "finish": "length" if count == tokens else "stop"}

    def answer(self, body: dict, prompt: str):
        for cue, text in CANARY.items():
            if cue in prompt:
                return "London" if self.fault == "canary" else text
        if "NEEDLE_TOKEN:" in prompt:
            if self.fault == "coding_acceptance":
                return "WRONG-NEEDLE-0000"
            for line in prompt.splitlines():
                if "NEEDLE_TOKEN:" in line:
                    return line.split("NEEDLE_TOKEN:", 1)[1].strip().split()[0]
        for question, letter in sorted(self.answers.items(), key=lambda pair: -len(pair[0])):
            if question in prompt:
                return LETTERS[(LETTERS.index(letter) + 1) % 4] if self.fault == "mmlu" else letter
        for row in self.grounded:
            if row["context"] in prompt and row["question"] in prompt:
                return row["answer"] or ("4,750" if self.fault == "fabricate" else "NOT STATED")
        for chain in self.chains:
            if body.get("tools") and chain["messages"][-1]["content"] in prompt:
                done = sum(m.get("role") == "tool" for m in body["messages"])
                if done == len(chain["steps"]):
                    return f"Done: {chain['answer']}"
                arguments = "{not json" if self.fault == "tools" else json.dumps({"step": done})
                return {"id": f"call_{done}", "type": "function", "function": {"name": chain["steps"][done]["call"], "arguments": arguments}}
        if body.get("tools"):
            if body.get("tool_choice") == "none":
                return "Hello, responding without tool calls."
            tool_msgs = [m for m in body.get("messages", ()) if m.get("role") == "tool"]
            if tool_msgs:
                snippets = [str(m.get("content") or "").strip() for m in tool_msgs if m.get("content")]
                return "Completed tool round-trip cleanly: " + " | ".join(snippets) if snippets else "Completed cleanly."
            names = [(t.get("function") or {}).get("name") for t in body["tools"] if isinstance(t, dict) and (t.get("function") or {}).get("name")]
            if "BOTH" in prompt and len(names) >= 2:
                return [{"id": f"call_p_{i}", "type": "function", "function": {"name": n, "arguments": "{not json" if self.fault == "tools" else '{"path":"."}'}} for i, n in enumerate(names[:2])]
            if "configure_service" in names:
                args = "{not json" if self.fault == "tools" else json.dumps({"service": "worker-api", "port": 8443, "dry_run": True, "tags": ["blue", "canary"], "limits": {"retries": 3, "mode": "strict"}})
                return {"id": "call_typed_0", "type": "function", "function": {"name": "configure_service", "arguments": args}}
            if "apply_patch" in names:
                args = "{not json" if self.fault == "tools" else json.dumps({"path": "parser.py", "patch": 'import re\nPAT = re.compile(r"\\d+\\n")\n'})
                return {"id": "call_patch_0", "type": "function", "function": {"name": "apply_patch", "arguments": args}}
            if names:
                return {"id": "call_0", "type": "function", "function": {"name": names[0], "arguments": "{not json" if self.fault == "tools" else '{"path":"README.md"}'}}
        return None


def _has_image_url(body: dict) -> bool:
    for msg in body.get("messages") or ():
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list) and any(isinstance(i, dict) and i.get("type") == "image_url" for i in content):
            return True
    return False


def _content_text(content: object, ignore_image: bool = False) -> str:
    if isinstance(content, list):
        parts = []
        for item in content:
            if not isinstance(item, dict):
                parts.append(str(item))
            elif item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif item.get("type") == "image_url":
                url = (item.get("image_url") or {}).get("url", "")
                tag = "ignored" if ignore_image else hashlib.sha256(url.encode()).hexdigest()[:12]
                parts.append(f"[image:{tag}]")
        return " ".join(p for p in parts if p)
    return str(content or "")


def prompt_of(body: dict, ignore_image: bool = False) -> str:
    if "messages" in body:
        return "\n".join(f"{m.get('role')}: {_content_text(m.get('content'), ignore_image=ignore_image)}" for m in body["messages"])
    prompt = body.get("prompt", "")
    return " ".join(map(str, prompt)) if isinstance(prompt, list) else str(prompt)


def raw_prompt(body: dict) -> str:
    messages, prompt = body.get("messages") or [], body.get("prompt", "")
    if len(messages) == 1:
        content = messages[0].get("content", "")
        if isinstance(content, list):
            return " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text" and p.get("text"))
        return content
    return json.dumps(prompt) if isinstance(prompt, list) else str(prompt)


def _handler(mock: Mock):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status: int, doc, kind="application/json"):
            raw = doc if isinstance(doc, bytes) else json.dumps(doc).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                return self.send(200, {"status": "ok"})
            if self.path == "/v1/models":
                caps = {"thinking_switch": True, "thinking_applicable": True, "vision": bool(mock.supports_vision)}
                return self.send(200, {"object": "list", "data": [{"id": mock.name, "object": "model", "capabilities": caps}]})
            if self.path == "/v1/load":
                with mock.lock:
                    n, open_ = mock.active, dict(mock.open)
                return self.send(200, {"running": n, "waiting": 0, "http_active": open_})
            if self.path == "/metrics":
                if mock.fault == "coding_acceptance":
                    return self.send(200, b"# no metrics emitted\n", "text/plain")
                with mock.lock:
                    lines = [
                        f"omarchy_mlx:client_disconnections_total {mock.disconnects}",
                        f"omarchy_mlx:prefix_cache_hits_total {mock.prefix_cache_hits}",
                        f"omarchy_mlx:prefix_cache_cached_tokens_total {mock.cached_tokens_total}",
                        f"omarchy_mlx:speculative_draft_accepted_total {mock.draft_accepted}",
                        f"omarchy_mlx:speculative_draft_tokens_total {mock.draft_tokens}",
                    ]
                return self.send(200, ("\n".join(lines) + "\n").encode(), "text/plain")
            self.send(404, {"error": {"message": "not found"}})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if self.path == "/tokenize":
                return self.send(200, {"count": len(str(body.get("prompt", "")).split())})
            if self.path == "/v1/internal/teacher_force":
                tokens = body.get("tokens") or [1, 2, 3, 4]
                top_k = int(body.get("top_k") or 16)
                perturbed = body.get("role", "candidate") != "reference" and mock.fault == "kl_eval"
                rows = _teacher_force_rows(tokens, top_k, perturbed=perturbed)
                return self.send(200, {"backend": "omarchy-mlx-mock", "model_id": mock.name, "vocab_size": VOCAB_SIZE, "rows": rows})
            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                return self.send(404, {"error": {"message": "not found"}})
            prompt = prompt_of(body, ignore_image=mock.ignore_image_content)
            words = tuple(prompt.split())
            if refused := mock.refusal(body, len(words)):
                return self.send(400, {"error": {"message": refused, "type": "invalid_request_error"}})
            path = "chat_completions" if self.path == "/v1/chat/completions" else "completions"
            with mock.lock:
                mock.active += 1
                mock.open[path] += 1
                together = mock.active > 1
            released = False

            def release():
                nonlocal released
                if not released:
                    released = True
                    with mock.lock:
                        mock.active -= 1
                        mock.open[path] -= 1

            try:
                if mock.fault == "image_prefix_cache" and _has_image_url(body):
                    with mock.lock:
                        mock.kept.clear()
                started = time.perf_counter()
                uncached = max(1, len(words) - mock.peek_cached(words))
                time.sleep(mock.delay + (uncached / mock.prefill_tps if mock.prefill_tps else 0))
                with mock.lock:
                    together = together or mock.active > 1
                if together:
                    time.sleep(max(0.0, started + mock.together_s - time.perf_counter()))
                self.answer(body, prompt, words, together, release)
            except (BrokenPipeError, ConnectionResetError):
                with mock.lock:
                    mock.disconnects += 1
            finally:
                release()

        def answer(self, body, prompt, words, together, release):
            cached = mock.peek_cached(words)
            mock._ctx.cached = cached
            out = mock.reply(body, prompt, together)
            mock.keep(words + tuple(out["text"].split()))
            usage = {"prompt_tokens": len(words), "completion_tokens": out["tokens"], "total_tokens": len(words) + out["tokens"]}
            if not mock.omit_cached_tokens:
                usage["prompt_tokens_details"] = {"cached_tokens": cached}
            drafts = body.get("draft", True)
            runtime = {"token_sha": out["sha256"][:12], "token_sha256": out["sha256"]}
            spec = {"accepted": out["tokens"] // 2 if drafts else 0, "drafted": out["tokens"] - 1 if drafts else 0}
            with mock.lock:
                if cached > 0:
                    mock.prefix_cache_hits += 1
                    mock.cached_tokens_total += cached
                mock.draft_accepted += spec["accepted"]
                mock.draft_tokens += spec["drafted"]
            chat = self.path == "/v1/chat/completions"
            if not body.get("stream"):
                message = {"role": "assistant", "content": out["text"] or None}
                if out.get("tool_calls"):
                    message["tool_calls"] = out["tool_calls"]
                choice = {"index": 0, "finish_reason": out["finish"], **({"message": message} if chat else {"text": out["text"]})}
                release()
                return self.send(200, {"object": "chat.completion" if chat else "text_completion", "choices": [choice], "usage": usage, "omarchy_mlx": runtime, "speculative": spec})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if chat and out.get("tool_calls"):
                if out["text"]:
                    self.event({"choices": [{"index": 0, "delta": {"content": out["text"]}}]})
                for idx, tc in enumerate(out["tool_calls"]):
                    fn = tc.get("function") or {}
                    self.event({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": idx, "id": tc.get("id", f"call_{idx}"), "type": "function", "function": {"name": fn.get("name", ""), "arguments": ""}}]}}]})
                    self.event({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": idx, "function": {"arguments": fn.get("arguments", "{}")}}]}}]})
            else:
                pieces = out["text"].split(" ")
                steps, start = max(1, out["tokens"] // 4), time.perf_counter()
                for i in range(steps):
                    piece = " ".join(pieces[i * len(pieces) // steps : (i + 1) * len(pieces) // steps])
                    piece = piece + " " if i + 1 < steps and piece else piece
                    self.event({"choices": [{"index": 0, "delta": {"content": piece}} if chat else {"index": 0, "text": piece}]})
                    time.sleep(max(0.0, start + (i + 1) * mock.chunk_delay - time.perf_counter()))
            last = {"index": 0, "finish_reason": out["finish"], **({"delta": {}} if chat else {"text": ""})}
            self.event({"choices": [last], "usage": usage, "omarchy_mlx": runtime, "speculative": spec})
            release()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def event(self, doc):
            self.wfile.write(b"data: " + json.dumps(doc).encode() + b"\n\n")
            self.wfile.flush()

    return Handler
