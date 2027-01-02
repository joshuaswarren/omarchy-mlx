"""Core verification gates 1-8: hashes, cache_parity, long_context, nondeterminism, canary, mmlu, grounded, tools."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import re
import secrets
import uuid

from .client import Client, GateResult, Reply

HEX = re.compile(r"[0-9a-f]{12}|[0-9a-f]{64}")
PATHS = {"chat": "/v1/chat/completions", "completion": "/v1/completions", "image": "/v1/chat/completions"}
IMAGE_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
COMPLETIONS = "/v1/completions"
CHAT = "/v1/chat/completions"
PARITY_BODY = " ".join(f"segment {i}: harbor basin lumen orbit grove pine quay" for i in range(18))
PROBES = (
    ("capital", "What is the capital of France? Answer with one word.", 16, (r"\bParis\b",)),
    (
        "count",
        "Count from 1 to 12, separated by single spaces. Output only the numbers.",
        48,
        (r"\b1\D+2\D+3\D+4\D+5\D+6\D+7\D+8\D+9\D+10\D+11\D+12\b",),
    ),
    (
        "code",
        "Write a Python function add(a, b) that returns a + b. Output only the code, no explanation.",
        48,
        (r"def\s+add\s*\(", r"return"),
    ),
)
LETTERS = "ABCD"
NOT_STATED = "NOT STATED"
ROOM = 512


class TableError(ValueError):
    pass


def sample_table() -> dict:
    """Built-in schema-1 hash table for selftest and --mock when no --hashes file is passed."""
    p_code = "Write an iterative Fibonacci function in Python."
    p_chat = "Explain GPU memory bandwidth in two short sentences."

    def digest(tag: str) -> str:
        return hashlib.sha256(tag.encode()).hexdigest()

    return {
        "schema": 1,
        "tokens": 16,
        "greedy_seed": 1234,
        "sampled": {"temperature": 0.7, "top_p": 0.95},
        "seeds": [101, 202],
        "prompts": {
            "fibonacci-raw": {"kind": "completion", "prompt": p_code},
            "gpu-chat-no-think": {"kind": "chat", "prompt": p_chat, "thinking": False},
        },
        "expected": {
            "*": {
                "fibonacci-raw": {
                    "greedy": digest("sample:fib:greedy"),
                    "sampled": [digest("sample:fib:101"), digest("sample:fib:202")],
                },
                "gpu-chat-no-think": {
                    "greedy": digest("sample:gpu:greedy"),
                    "sampled": [digest("sample:gpu:101"), digest("sample:gpu:202")],
                },
            }
        },
    }


def load_hashes(path: Path) -> dict:
    try:
        table = json.loads(Path(path).read_text())
    except (OSError, ValueError) as err:
        raise TableError(f"{path}: {err}") from None
    if table.get("schema") != 1:
        raise TableError(f"{path}: schema must be 1")
    kwargs = table.get("template_kwargs", {})
    if not isinstance(kwargs, dict) or not all(isinstance(k, str) for k in kwargs):
        raise TableError(f"{path}: template_kwargs must map chat template variable names to values")
    for key in ("tokens", "greedy_seed", "sampled", "seeds", "prompts", "expected"):
        if key not in table:
            raise TableError(f"{path}: no {key}")
    for name, prompt in table["prompts"].items():
        if prompt.get("kind") not in PATHS or not isinstance(prompt.get("prompt"), str):
            raise TableError(f"{path}: prompt {name} needs kind chat, completion or image and a prompt")
        if prompt["kind"] == "image":
            img = prompt.get("image")
            if not isinstance(img, str) or not img:
                raise TableError(f"{path}: image prompt {name} needs an image path or data URL")
            if not img.startswith("data:"):
                prompt["image_path"] = Path(path).parent / img
    for profile, rows in table["expected"].items():
        for name, row in rows.items():
            if name not in table["prompts"]:
                raise TableError(f"{path}: expected[{profile}] names unknown prompt {name}")
            sampled = row.get("sampled", [])
            if not all(isinstance(h, str) and HEX.fullmatch(h) for h in [row.get("greedy"), *sampled]):
                raise TableError(f"{path}: expected[{profile}][{name}] hashes must be 12 or 64 lowercase hex")
            if sampled and len(sampled) != len(table["seeds"]):
                raise TableError(f"{path}: expected[{profile}][{name}] needs one sampled hash per seed")
    return table


def topology_tag(tp: int = 1, pp: int = 1) -> str | None:
    if tp > 1 and pp > 1:
        return f"tp{tp}-pp{pp}"
    if tp > 1:
        return f"tp{tp}"
    if pp > 1:
        return f"pp{pp}"
    return None


def expected(table: dict, profile: str | None, tp: int = 1, pp: int = 1) -> dict:
    """Resolve expected hashes layering '*', profile, topology tag, and 'profile@tag'."""
    by, tag = table["expected"], topology_tag(tp, pp)
    keys = ["*"]
    if profile:
        keys.append(profile)
    if tag:
        keys.append(tag)
        if profile:
            keys.append(f"{profile}@{tag}")
    found = [by[k] for k in keys if k in by]
    if not found:
        label = f"{profile or '*'}" + (f"@{tag}" if tag else "")
        raise TableError(f"no expected hashes for profile {label} and no '*' row")
    merged: dict = {}
    for layer in found:
        merged.update(layer)
    return merged


def _image_url(prompt: dict) -> str:
    img = prompt["image"]
    if img.startswith("data:"):
        return img
    img_path = Path(prompt["image_path"])
    mime = IMAGE_MIME.get(img_path.suffix.lower(), "image/png")
    return f"data:{mime};base64,{base64.b64encode(img_path.read_bytes()).decode('ascii')}"


def hash_request(table: dict, name: str, seed: int, sampled: bool) -> tuple[str, dict]:
    prompt = table["prompts"][name]
    body = {"max_tokens": table["tokens"], "temperature": 0, "ignore_eos": True, "seed": seed}
    if sampled:
        body.update(table["sampled"])
    if prompt["kind"] == "image":
        body["messages"] = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _image_url(prompt)}},
                    {"type": "text", "text": prompt["prompt"]},
                ],
            }
        ]
    elif prompt["kind"] == "chat":
        body["messages"] = [{"role": "user", "content": prompt["prompt"]}]
    if prompt["kind"] != "completion":
        kwargs = dict(table.get("template_kwargs", {}))
        if prompt.get("thinking") is False:
            kwargs["enable_thinking"] = False
        if kwargs:
            body["chat_template_kwargs"] = kwargs
    else:
        body["prompt"] = prompt["prompt"]
    return PATHS[prompt["kind"]], body


def _why(reply: Reply, hash_: str, verdict: bool | None) -> str:
    if verdict is False:
        return f"got {reply.token_hash()[: len(hash_)]}, expected {hash_}"
    return reply.error or "no token hash in the reply"


def hashes(
    client: Client,
    table: dict,
    profile: str | None,
    quick: bool = False,
    plant: bool = False,
    tp: int = 1,
    pp: int = 1,
) -> GateResult:
    """Verify greedy then seeded token SHA-256 hashes; plant=True shifts seeds by +1."""
    want, rows, bad = expected(table, profile, tp, pp), [], []
    for name, row in want.items():
        cases = [("greedy", table["greedy_seed"], False, row["greedy"])]
        if not quick:
            cases += [("sampled", s + plant, True, h) for s, h in zip(table["seeds"], row.get("sampled", []), strict=False)]
        for mode, seed, sampled, hash_ in cases:
            reply = client.post(*hash_request(table, name, seed, sampled), stream=True)
            verdict = reply.matches(hash_)
            rows.append({"prompt": name, "mode": mode, "seed": seed, "expected": hash_, "got": reply.token_hash()})
            if verdict is not True:
                bad.append(f"{name} {mode} seed {seed}: " + _why(reply, hash_, verdict))
    equal = len(rows) - len(bad)
    line = f"{equal}/{len(rows)} equal" + (" (greedy only)" if quick else "") + ("; " + "; ".join(bad[:4]) if bad else "")
    return GateResult("hashes", bool(rows) and not bad, line, rows=rows)


def hash_gate(client: Client, table: dict, profile: str | None, quick: bool, tp: int = 1, pp: int = 1) -> GateResult:
    """Verify hashes and confirm that shifting every sampled seed turns the gate red."""
    result = hashes(client, table, profile, quick, tp=tp, pp=pp)
    if quick or not result.passed:
        return result
    if hashes(client, table, profile, plant=True, tp=tp, pp=pp).passed:
        return GateResult("hashes", False, result.line + "; with every seed moved it stayed green", rows=result.rows)
    result.line += "; red with every seed moved"
    return result


def nondeterminism(client: Client, table: dict, n: int = 8) -> GateResult:
    """Send N concurrent copies of greedy and seeded requests; every copy in a mode must match."""
    name = next(iter(table["prompts"]))
    calls = {m: hash_request(table, name, table["seeds"][0], m == "sampled") for m in ("greedy", "sampled")}
    replies, peak = client.together([calls[m] for m in calls for _ in range(n)])
    rows, bad = [], []
    for i, mode in enumerate(calls):
        got = [r.token_hash() for r in replies[i * n : (i + 1) * n]]
        rows.append({"mode": mode, "hashes": got})
        if None in got:
            bad.append(f"{mode}: {got.count(None)} of {n} replies carry no hash")
        elif len(set(got)) > 1:
            bad.append(f"{mode}: {len(set(got))} different outputs over {n} copies")
    if peak is None:
        bad.append("GET /v1/load did not report concurrency telemetry, so overlap is unproven")
    elif peak < 2:
        bad.append(f"GET /v1/load never showed two requests open (peak {peak}), so nothing ran concurrently")
    seen = "load not reported" if peak is None else f"up to {peak} open at once"
    line = f"{2 * n} copies of {name} ({seen}); " + ("; ".join(bad) if bad else "one output per mode")
    return GateResult("nondeterminism", not bad, line, rows=rows)


def cache_parity(client: Client, tokens: int = 32, seed: int = 1234) -> GateResult:
    """Send a fresh salted prompt, then repeat it twice; resumed output must match fresh token-for-token."""
    salt = secrets.token_hex(8)
    prompt = f"{salt} {PARITY_BODY}\nSummarize the sequence in a few short words:"
    req = {"prompt": prompt, "max_tokens": tokens, "temperature": 0, "seed": seed, "ignore_eos": True}
    fresh = client.post(COMPLETIONS, req, stream=True)
    if fresh.error or not fresh.token_hash():
        return GateResult("cache_parity", False, f"fresh request failed: {fresh.error or 'no token hash'}")
    if fresh.cached_tokens:
        return GateResult("cache_parity", False, f"fresh salted prompt was not cold (cached_tokens={fresh.cached_tokens})")
    replies = [fresh]
    for label in ("repeat", "resumed"):
        reply = client.post(COMPLETIONS, req, stream=True)
        if reply.error or not reply.token_hash():
            return GateResult("cache_parity", False, f"{label} request failed: {reply.error or 'no token hash'}")
        replies.append(reply)
    resumed = replies[-1]
    if resumed.cached_tokens is None:
        return GateResult("cache_parity", False, "server omitted usage.prompt_tokens_details.cached_tokens")
    if resumed.cached_tokens <= 0:
        return GateResult("cache_parity", False, "prompt cache did not resume on the second repeat (cached_tokens=0)")
    f_sha = fresh.token_hash()
    for label, reply in zip(("repeat", "resumed"), replies[1:], strict=True):
        r_sha = reply.token_hash()
        n = min(len(f_sha), len(r_sha))
        if f_sha[:n] != r_sha[:n]:
            return GateResult("cache_parity", False, f"{label} {r_sha[:12]} differs from fresh {f_sha[:12]}")
    return GateResult("cache_parity", True, f"resumed == fresh ({resumed.token_hash()[:12]}, cached {resumed.cached_tokens} tokens)")


def _probe_words(client: Client, vocab: tuple[str, ...], room: int) -> int:
    def count(words: int) -> int | None:
        doc = client.json("/tokenize", {"prompt": " ".join(vocab[i % len(vocab)] for i in range(words))})
        n = doc.get("count") if doc else None
        return n if type(n) is int and n > 0 else None

    sample = min(room, 4096)
    got = count(sample)
    if got is None:
        return room
    words = int(room * sample / got)
    for _ in range(4):
        got = count(words)
        if got is None or got <= room:
            break
        words -= max(1, int((got - room) * words / got) + 1)
    return max(16, words)


def long_context_probe(client: Client, sizes: tuple[int, ...] = (256,), tokens: int = 16, seed: int = 1234) -> GateResult:
    """Probe long-context target lengths and require resumed == fresh token parity."""
    vocab = ("harbor", "basin", "lumen", "orbit", "grove", "pine", "quay", "ridge")
    rows, bad = [], []
    for size in sizes:
        salt = secrets.token_hex(8)
        body_words = _probe_words(client, vocab, max(16, size - tokens - 32))
        prompt = salt + " " + " ".join(vocab[i % len(vocab)] for i in range(body_words))
        req = {"prompt": prompt, "max_tokens": tokens, "temperature": 0, "seed": seed, "ignore_eos": True}
        fresh = client.post(COMPLETIONS, req, stream=True)
        if fresh.error or not fresh.token_hash():
            bad.append(f"{size}: fresh failed ({fresh.error or 'no token hash'})")
            continue
        min_prompt = max(16, int(max(16, size - tokens - 32) * 0.75))
        if fresh.prompt_tokens is None or fresh.prompt_tokens < min_prompt:
            bad.append(f"{size}: fresh prompt_tokens={fresh.prompt_tokens} < required {min_prompt}")
            continue
        repeat = client.post(COMPLETIONS, req, stream=True)
        resumed = client.post(COMPLETIONS, req, stream=True) if not repeat.error else repeat
        if resumed.error or not resumed.token_hash():
            bad.append(f"{size}: resumed failed ({resumed.error or 'no token hash'})")
            continue
        if resumed.cached_tokens is None or resumed.cached_tokens <= 0:
            bad.append(f"{size}: missing or zero cached_tokens ({resumed.cached_tokens}) on resumed long prompt")
            continue
        f_sha, r_sha = fresh.token_hash(), resumed.token_hash()
        n = min(len(f_sha), len(r_sha))
        if f_sha[:n] != r_sha[:n]:
            bad.append(f"{size}: resumed {r_sha[:12]} differs from fresh {f_sha[:12]}")
        rows.append({"size": size, "fresh": f_sha[:12], "resumed": r_sha[:12], "cached_tokens": resumed.cached_tokens})
    passed = bool(sizes) and not bad
    summary = ", ".join(f"{r['size']} ({r['resumed']})" for r in rows) if passed else "; ".join(bad) or "no sizes"
    return GateResult("long_context", passed, summary, rows=rows)


def greedy(messages: list, max_tokens: int, *, thinking_room: int = ROOM, **extra) -> dict:
    return {
        "messages": messages,
        "max_tokens": max_tokens + max(0, int(thinking_room)),
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        **extra,
    }


def degenerate(text: str) -> str | None:
    if not text.strip():
        return "empty reply"
    if "\ufffd" in text:
        return "U+FFFD in the reply"
    words = text.split()
    if len(words) >= 12 and len(set(words)) / len(words) < 0.3:
        return "repetitive reply"
    if re.search(r"(\S+)(\s+\1){6}", text) or re.search(r"(.)\1{23,}", text):
        return "a loop in the reply"
    return None


def canary(client: Client, thinking_room: int = ROOM) -> GateResult:
    nonce, bad = uuid.uuid4().hex[:8], []
    for name, prompt, tokens, expect in PROBES:
        reply = client.post(
            CHAT, greedy([{"role": "user", "content": f"[canary {nonce}] {prompt}"}], tokens, thinking_room=thinking_room)
        )
        why = reply.error or degenerate(reply.text) or next((f"no /{p}/" for p in expect if not re.search(p, reply.text)), None)
        if why:
            bad.append(f"{name}: {why} in {reply.text[:60]!r}")
    return GateResult("canary", not bad, f"{len(PROBES) - len(bad)}/{len(PROBES)} probes" + "".join("; " + b for b in bad))


def mmlu_prompt(row: dict) -> str:
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, row["choices"], strict=True))
    return f"{row['question']}\n{options}\nAnswer with the letter only."


def load_mmlu(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or not all(len(r.get("choices", [])) == 4 and r.get("answer") in LETTERS for r in rows):
        raise ValueError(f"{path}: each row needs question, four choices, and answer A-D")
    return rows


def mmlu(client: Client, rows: list[dict], minimum: float, thinking_room: int = ROOM) -> GateResult:
    right = 0
    for row in rows:
        reply = client.post(CHAT, greedy([{"role": "user", "content": mmlu_prompt(row)}], 8, thinking_room=thinking_room))
        found = re.search(r"\b([ABCD])\b", reply.text)
        right += bool(found and found[1] == row["answer"])
    share = right / len(rows)
    return GateResult("mmlu", share >= minimum, f"{right}/{len(rows)} right ({share:.3f}, bar {minimum})", metrics={"right": right, "total": len(rows)})


def load_chains(path: Path) -> list[dict]:
    chains = json.loads(Path(path).read_text())
    if not chains or not all({"name", "tools", "messages", "steps", "answer"} <= set(c) for c in chains):
        raise ValueError(f"{path}: each chain needs name, tools, messages, steps, and answer")
    return chains


def run_chain(client: Client, chain: dict, thinking_room: int = ROOM) -> str | None:
    messages = list(chain["messages"])
    for i, step in enumerate(chain["steps"] + [None]):
        reply = client.post(CHAT, greedy(messages, 256, thinking_room=thinking_room, tools=chain["tools"]))
        if reply.error:
            return f"step {i}: {reply.error}"
        if step is None:
            return None if chain["answer"] in reply.text else f"the answer lacks {chain['answer']!r}"
        calls = reply.tool_calls
        if step.get("flag") and not calls and all(s in reply.text for s in step["flag"]):
            return None
        if reply.finish != "tool_calls" or len(calls) != 1:
            return f"step {i}: finish {reply.finish} with {len(calls)} calls, expected one call to {step['call']}"
        function = calls[0].get("function") or {}
        if function.get("name") != step["call"]:
            return f"step {i}: called {function.get('name')}, expected {step['call']}"
        try:
            if not isinstance(json.loads(function.get("arguments") or ""), dict):
                raise ValueError
        except ValueError:
            return f"step {i}: arguments are not a JSON object: {function.get('arguments')!r:.60}"
        messages += [
            {"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "tool", "tool_call_id": calls[0].get("id", ""), "content": step["result"]},
        ]
    return None


def tools(client: Client, chains: list[dict], thinking_room: int = ROOM) -> GateResult:
    bad = [f"{c['name']}: {why}" for c in chains if (why := run_chain(client, c, thinking_room=thinking_room))]
    line = f"{len(chains) - len(bad)}/{len(chains)} chains" + "".join("; " + b for b in bad)
    return GateResult("tools", not bad, line, metrics={"passed": len(chains) - len(bad), "chains": len(chains)})


def grounded_prompt(row: dict) -> str:
    return (
        f"Document:\n{row['context']}\n\nQuestion: {row['question']}\nAnswer with the value only. "
        f"If the document does not state it, reply exactly {NOT_STATED}."
    )


def load_grounded(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

    def valid(r: dict) -> bool:
        accept = r.get("accept", [])
        texts = [r.get(k) for k in ("name", "context", "question")] + (accept if isinstance(accept, list) else [None])
        return all(isinstance(t, str) for t in texts) and "answer" in r and isinstance(r["answer"], str | None)

    if not rows or not all(valid(r) for r in rows):
        raise ValueError(f"{path}: each row needs name, context, question, answer (string or null), accept list")
    return rows


def normalised(text: str) -> str:
    text = re.sub(r"[$€£¥₹]", "", text.lower())
    text = re.sub(r"(?<=\d)[,\u00a0\u202f](?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<=\d)\.0+(?!\d)", "", text)
    return " ".join(text.split())


def holds(reply: str, answer: str) -> bool:
    return bool(re.search(rf"(?<![\w.]){re.escape(normalised(answer))}(?!\w|\.\d)", normalised(reply)))


def abstains(reply: str) -> bool:
    return " ".join(re.sub(r"[\W_]+", " ", reply).split()).upper() == NOT_STATED


def grounded(client: Client, rows: list[dict], minimum: float, max_fabricated: int, thinking_room: int = ROOM) -> GateResult:
    answerable = [r for r in rows if r["answer"] is not None]
    right = abstained = 0
    fabricated = []
    for row in rows:
        reply = client.post(
            CHAT, greedy([{"role": "user", "content": grounded_prompt(row)}], 32, thinking_room=thinking_room)
        ).text
        if row["answer"] is None:
            if not abstains(reply):
                fabricated.append(f"{row['name']}: {reply[:40]!r}")
        elif any(holds(reply, a) for a in [row["answer"], *row.get("accept", [])]):
            right += 1
        else:
            abstained += abstains(reply)
    share = right / len(answerable) if answerable else 1.0
    unanswerable = len(rows) - len(answerable)
    line = (
        f"answered {right}/{len(answerable)} right, fabricated {len(fabricated)}/{unanswerable}, "
        f"abstained {abstained}/{len(answerable)} (bar {minimum}, max fabricated {max_fabricated})"
    )
    metrics = {"right": right, "fabricated": len(fabricated), "abstained": abstained, "answerable": len(answerable), "unanswerable": unanswerable}
    return GateResult("grounded", len(fabricated) <= max_fabricated and share >= minimum, line + "".join("; " + f for f in fabricated[:3]), metrics=metrics)
