"""OpenAI-compatible HTTP/SSE client and low-level helpers for omarchy-mlx verification gates."""
from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

SHA = re.compile(r"[0-9a-f]{12}")
SHA256 = re.compile(r"[0-9a-f]{64}")
RUNTIME_KEYS = (
    "omarchy_mlx",
    "mlx_omarchy",
    "omarchy",
    "subframe",
    "recipe_kit",
    "rk",
    "runtime",
    "x_runtime",
    "metadata",
)

TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a project file by relative path.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files inside a project directory.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
]


def base_url(url: str) -> str:
    clean = url.rstrip("/")
    return clean[:-3] if clean.endswith("/v1") else clean


def extract_runtime(doc: dict) -> dict:
    """Extract token-hash metadata from omarchy-mlx/SubFrame extension dicts or top-level keys."""
    if not isinstance(doc, dict):
        return {}
    for key in RUNTIME_KEYS:
        val = doc.get(key)
        if isinstance(val, dict) and ("token_sha256" in val or "token_sha" in val):
            return val
    if "token_sha256" in doc or "token_sha" in doc:
        return {"token_sha256": doc.get("token_sha256"), "token_sha": doc.get("token_sha")}
    return {}


@dataclass
class GateResult:
    gate: str
    passed: bool
    line: str
    skipped: bool = False
    seconds: float = 0.0
    rows: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def __str__(self) -> str:
        word = "SKIP" if self.skipped else "PASS" if self.passed else "FAIL"
        return f"{word} {self.gate}: {self.line} ({self.seconds:.2f} s)"


def skipped(gate: str, why: str) -> GateResult:
    return GateResult(gate, False, why, skipped=True)


def timed(run, *args, **kwargs) -> GateResult:
    start = time.perf_counter()
    result = run(*args, **kwargs)
    result.seconds = time.perf_counter() - start
    return result


@dataclass
class Reply:
    status: int
    error: str | None = None
    sha: str | None = None
    sha256: str | None = None
    tokens: int | None = None
    prompt_tokens: int | None = None
    text: str = ""
    finish: str | None = None
    tool_calls: list = field(default_factory=list)
    cached_tokens: int | None = None

    def token_hash(self) -> str | None:
        if self.error or not self.tokens:
            return None
        return self.sha256 or self.sha

    def matches(self, expected: str) -> bool | None:
        got = self.token_hash()
        if got is None or (len(expected) == 64 and len(got) != 64):
            return None
        return got.startswith(expected) if len(expected) == 12 else got == expected


class Client:
    def __init__(self, url: str, model: str | None = None, timeout: float = 600):
        self.url, self.model, self.timeout = url.rstrip("/"), model, timeout

    def post(self, path: str, body: dict, stream: bool = False) -> Reply:
        payload = {**({"model": self.model} if self.model else {}), **body}
        if stream:
            payload.update(stream=True, stream_options={"include_usage": True})
        req = urllib.request.Request(
            self.url + path, json.dumps(payload).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return read_stream(resp) if stream else reply_of(resp.status, json.load(resp))
        except urllib.error.HTTPError as err:
            raw = err.read(1 << 16)
            try:
                doc = json.loads(raw)
            except ValueError:
                doc = {"error": raw.decode(errors="replace")}
            return reply_of(err.code, doc)
        except Exception as err:
            return Reply(0, f"{type(err).__name__}: {err}")

    def json(self, path: str, body: dict) -> dict | None:
        req = urllib.request.Request(
            self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                doc = json.load(resp)
        except Exception:
            return None
        return doc if isinstance(doc, dict) else None

    def get(self, path: str) -> tuple[int, bytes]:
        try:
            with urllib.request.urlopen(self.url + path, timeout=30) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as err:
            return err.code, err.read(1 << 16)
        except Exception:
            return 0, b""

    def active(self) -> int | None:
        status, raw = self.get("/v1/load")
        try:
            doc = json.loads(raw) if status == 200 else {}
            open_ = doc.get("http_active", {}) if isinstance(doc, dict) else {}
            seen = [open_.get(k) for k in ("chat_completions", "completions")]
        except (ValueError, AttributeError):
            return None
        counts = [n for n in seen if type(n) is int]
        if counts:
            return sum(counts)
        running = doc.get("running") if isinstance(doc, dict) else None
        return running if type(running) is int else None

    def together(self, calls: list[tuple[str, dict]], stream: bool = False) -> tuple[list[Reply], int | None]:
        out: list[Reply | None] = [None] * len(calls)
        start, done, peak = threading.Barrier(len(calls)), threading.Event(), [self.active()]

        def run(i):
            start.wait(timeout=60)
            out[i] = self.post(*calls[i], stream=stream)

        def poll():
            while peak[0] is not None and not done.wait(0.005):
                seen = self.active()
                peak[0] = None if seen is None else max(peak[0], seen)

        watcher = threading.Thread(target=poll, daemon=True)
        watcher.start()
        threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(len(calls))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(self.timeout + 60)
        done.set()
        watcher.join(5)
        return [r or Reply(0, "request did not finish") for r in out], peak[0]


def reply_of(status: int, doc) -> Reply:
    doc = doc if isinstance(doc, dict) else {}
    if status != 200 or "error" in doc:
        err = doc.get("error")
        return Reply(status, (err.get("message") if isinstance(err, dict) else err) or f"HTTP {status}")
    choice = (doc.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = message.get("content") if "message" in choice else choice.get("text")
    usage = doc.get("usage") or {}
    return _evidence(status, extract_runtime(doc), usage, text, choice.get("finish_reason"), message.get("tool_calls"))


def read_stream(resp) -> Reply:
    runtime, usage, finish, text, ended = {}, {}, None, [], False
    for raw in resp:
        line = raw.decode().strip()
        if line == "data: [DONE]":
            ended = True
            break
        if not line.startswith("data:"):
            continue
        chunk = json.loads(line[5:])
        if "error" in chunk:
            return reply_of(resp.status, chunk)
        runtime = extract_runtime(chunk) or runtime
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices", []):
            text.append(choice.get("text") or (choice.get("delta") or {}).get("content") or "")
            finish = choice.get("finish_reason") or finish
    if not ended:
        return Reply(resp.status, "the stream ended before [DONE]")
    return _evidence(resp.status, runtime, usage, "".join(text), finish, None)


def _evidence(status, runtime, usage, text, finish, calls) -> Reply:
    runtime = runtime if isinstance(runtime, dict) else {}
    sha, sha256 = runtime.get("token_sha"), runtime.get("token_sha256")
    tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    return Reply(
        status,
        sha=sha if isinstance(sha, str) and SHA.fullmatch(sha) else None,
        sha256=sha256 if isinstance(sha256, str) and SHA256.fullmatch(sha256) else None,
        tokens=tokens if type(tokens) is int and tokens >= 0 else None,
        prompt_tokens=prompt_tokens if type(prompt_tokens) is int and prompt_tokens >= 0 else None,
        text=text if isinstance(text, str) else "",
        finish=finish,
        tool_calls=calls if isinstance(calls, list) else [],
        cached_tokens=cached if type(cached) is int and cached >= 0 else None,
    )


def http_get(url: str, path: str, timeout: float = 30.0) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(base_url(url) + path, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        return err.code, err.read(1 << 16).decode("utf-8", errors="replace")
    except Exception as err:
        return 0, f"{type(err).__name__}: {err}"


def stream_chat(url: str, model: str, body: dict, timeout: float) -> dict:
    payload = {"model": model, **body, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(
        base_url(url) + "/v1/chat/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    t0, first_t = time.perf_counter(), None
    content, reasoning, calls_by_idx, finish, usage, spec, sha, chunks, done = [], [], {}, None, {}, {}, None, 0, False
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if line == "data: [DONE]":
                    done = True
                    break
                if not line.startswith("data:"):
                    continue
                doc = json.loads(line[5:])
                if "error" in doc:
                    return {"ok": False, "status": status, "error": str(doc["error"])}
                if isinstance(doc.get("usage"), dict):
                    usage = doc["usage"]
                if isinstance(doc.get("speculative"), dict):
                    spec = doc["speculative"]
                rt = extract_runtime(doc)
                if rt:
                    sha = rt.get("token_sha256") or rt.get("token_sha") or sha
                for choice in doc.get("choices") or ():
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    piece, rpiece = delta.get("content") or "", delta.get("reasoning_content") or ""
                    if piece or rpiece or delta.get("tool_calls"):
                        first_t = first_t or time.perf_counter()
                        chunks += 1
                    if piece:
                        content.append(piece)
                    if rpiece:
                        reasoning.append(rpiece)
                    for tc in delta.get("tool_calls") or ():
                        idx = int(tc.get("index", 0))
                        entry = calls_by_idx.setdefault(
                            idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                        )
                        if tc.get("id"):
                            entry["id"] = str(tc["id"])
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += str(fn["arguments"])
    except urllib.error.HTTPError as err:
        return {"ok": False, "status": err.code, "error": err.read(1 << 16).decode("utf-8", errors="replace")[:200]}
    except Exception as err:
        return {"ok": False, "status": 0, "error": f"{type(err).__name__}: {err}"}
    t1 = time.perf_counter()
    if not done:
        return {"ok": False, "status": status, "error": "stream ended before [DONE]"}
    pt, ct = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or chunks)
    details = usage.get("prompt_tokens_details")
    cached = int(details["cached_tokens"]) if isinstance(details, dict) and details.get("cached_tokens") is not None else None
    ttft_s = max((first_t - t0) if first_t is not None else (t1 - t0), 1e-4)
    gen_s = max((t1 - first_t) if first_t is not None else (t1 - t0), 1e-4)
    return {
        "ok": True,
        "status": status,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "tool_calls": [calls_by_idx[i] for i in sorted(calls_by_idx)],
        "finish_reason": finish,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "cached_tokens": cached,
        "ttft_s": round(ttft_s, 4),
        "wall_s": round(t1 - t0, 4),
        "prefill_tps": round(pt / ttft_s, 2) if pt > 0 else 0.0,
        "decode_tps": round((max(ct - 1, 1)) / gen_s, 2) if ct > 0 else 0.0,
        "token_sha": sha,
        "speculative": spec,
    }


def chat_request(url: str, model: str, body: dict, timeout: float, stream: bool = False) -> dict:
    if stream:
        return stream_chat(url, model, body, timeout)
    payload = {"model": model, **body, "stream": False}
    req = urllib.request.Request(
        base_url(url) + "/v1/chat/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, doc = resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as err:
        return {"ok": False, "status": err.code, "error": err.read(1 << 16).decode("utf-8", errors="replace")[:200]}
    except Exception as err:
        return {"ok": False, "status": 0, "error": f"{type(err).__name__}: {err}"}
    wall_s = max(time.perf_counter() - t0, 1e-4)
    if not isinstance(doc, dict) or "error" in doc:
        return {"ok": False, "status": status, "error": str(doc.get("error") if isinstance(doc, dict) else doc)}
    choice = (doc.get("choices") or [{}])[0]
    msg, usage = choice.get("message") or {}, doc.get("usage") if isinstance(doc.get("usage"), dict) else {}
    rt, details = extract_runtime(doc), usage.get("prompt_tokens_details")
    cached = int(details["cached_tokens"]) if isinstance(details, dict) and details.get("cached_tokens") is not None else None
    pt, ct = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
    return {
        "ok": True,
        "status": status,
        "content": str(msg.get("content") or ""),
        "reasoning": str(msg.get("reasoning_content") or ""),
        "tool_calls": list(msg.get("tool_calls") or []),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "cached_tokens": cached,
        "ttft_s": round(wall_s, 4),
        "wall_s": round(wall_s, 4),
        "prefill_tps": round(pt / wall_s, 2) if pt > 0 else 0.0,
        "decode_tps": round(ct / wall_s, 2) if ct > 0 else 0.0,
        "token_sha": rt.get("token_sha256") or rt.get("token_sha"),
        "speculative": doc.get("speculative") if isinstance(doc.get("speculative"), dict) else {},
    }


def needle_prompt(tag: str, approx_tokens: int, nonce: str) -> str:
    target_words = max(32, int(approx_tokens * 0.72))
    unit = f"session_{nonce} alpha beta gamma delta epsilon zeta eta theta iota kappa "
    half = max(1, (target_words // 2) // len(unit.split()))
    pad_a = unit * half
    pad_b = f"tail_{nonce} lambda mu nu xi omicron pi rho sigma tau upsilon " * half
    return (
        f"Nonce {nonce}. Read the log below carefully.\n{pad_a}\n"
        f"NEEDLE_TOKEN: {tag}\n{pad_b}\n"
        f"Reply with only the exact NEEDLE_TOKEN value ({tag[:4]}...) and nothing else."
    )


def disconnect_probe(url: str, model: str, prompt: str, disconnect_after_s: float) -> bool:
    parsed = urllib.parse.urlparse(base_url(url))
    host, port = parsed.hostname or "127.0.0.1", parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=15)
    body = json.dumps(
        {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 32, "temperature": 0.0, "stream": True}
    ).encode()
    try:
        conn.putrequest("POST", f"{prefix}/v1/chat/completions")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        time.sleep(disconnect_after_s)
    except OSError:
        return False
    finally:
        conn.close()
    status, _ = http_get(url, "/health", timeout=15.0)
    if status != 200:
        status, _ = http_get(url, "/healthz", timeout=15.0)
    return status == 200
