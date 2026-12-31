#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Live MoE decode benchmark: TTFT, decode tok/s, peak unified memory,
and tool-call pass rate, in one JSON receipt.

One run builds a sparse MoE fixture (by default 32 routed experts, top-4,
see moe_fixture.py), warms it up, then measures:

  ttft_ms            time to the first materialized token, prompt
                     processing included (median over --rounds).
  decode_tok_s       (--tokens - 1) / decode window, prefill and first
                     token excluded (median over --rounds). The token
                     count is pinned: a short generation exits 1 and
                     prints no rate.
  peak_vram_bytes    mx.get_peak_memory() at the end of the run: the peak
                     of MLX-managed accelerator buffers.
  peak_ram_bytes     the process's peak resident set (ru_maxrss), which
                     covers tokenizer, framework and host-side copies.
                     On Apple Silicon both numbers draw from one unified
                     memory pool; they overlap and are not additive.
  tool_call_pass_rate  fraction of tool-call cases whose LIVE decode
                     (prefill plus one forward per token through the MoE
                     block) produced one well-formed <tool_call> body that
                     names an offered tool and satisfies its schema. On
                     the fixture the selection is constrained to a known
                     good call (logits processor), so this is the pass
                     rate of the decode/parse/validate pipeline; the full
                     MoE forward still runs for every token.

--checkpoint DIR runs the same legs against a banked sparse-MoE
checkpoint written by scripts/moe_expert_banks.py: a 95B+-class
frontier fixture with every layer's experts quantized affine at that
layer's own bit width (mixed precision, expert_bits.json). The receipt
carries the checkpoint as its ``model`` block (``--min-model-params``
refuses to measure below a declared parameter bar; the banked loader
keeps ram banks lazy, so nothing blanket-evals the tree).

--trained-checkpoint DIR runs the pinned Qwen3.5-122B text checkpoint
with its own tokenizer and greedy decoding. Calls must also match the
requested tool and argument values.

Cold start (the first round before warm-up) is recorded separately from
the warm steady state, and the tool leg's timings are kept apart from the
greedy perf leg.

Provenance: the loaded mlx binary identity and the harness commit travel
in the receipt (scripts/mlx_provenance.py). A run under capability
simulation (MLX_OMARCHY_CAPS_SIM) refuses to emit numbers, exit 3.

Self-test (no GPU, no mlx): python3 moe_decode_bench.py --self-test
drives the measurement path with stubs and checks the arithmetic, the
pinned-length refusal, the tool-call validator's rejection of a bad call,
and the receipt's required fields. Self-test timings are meaningless.

Exit codes: 0 measured; 1 pinned-length violation; 2 bad invocation or
unusable environment; 3 provenance/simulation refusal; 4 memory/OOM
refusal; 5 --require-m-series and the host is not Apple Silicon.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import resource
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "scripts"))

import moe_checkpoint as ck  # noqa: E402
import moe_fixture as fx  # noqa: E402
import moe_trained as cp  # noqa: E402

SCHEMA = "moe-decode-bench/1"
ENGINE = "moe_decode_bench"
REQUIRED_FIELDS = ("ttft_ms", "decode_tok_s", "peak_vram_bytes",
                   "peak_ram_bytes", "tool_call_pass_rate")
TOOL_PARSER = "mlx_lm.tool_parsers.json_tools"
# The receipt's env block is an allowlist: the validator rejects any other
# key on any host, so a host name cannot ride in under a new field.
ENV_KEYS = frozenset({"platform", "system", "machine", "chip", "python", "mlx",
                      "mlx_lm", "device", "load1"})
ENV_SYSTEMS = frozenset({"Darwin", "Linux", "Windows"})
ENV_MACHINES = frozenset({"arm64", "aarch64", "x86_64", "amd64"})
_VERSION = re.compile(r"\d+(\.\d+)+[A-Za-z0-9.+]*")
_DEVICE = re.compile(r"Device\([a-z]+, ?\d+\)|gpu|cpu")


# ---------------------------------------------------------------------------
# Pure measurement types and arithmetic (testable without mlx)
# ---------------------------------------------------------------------------

@dataclass
class DecodeRun:
    """One pinned-length decode."""

    ttft_s: float
    decode_s: float
    n_tokens: int
    ids: list[int] = field(default_factory=list)

    @property
    def decode_tok_s(self) -> float | None:
        return decode_rate(self.n_tokens, self.decode_s)


def decode_rate(n_tokens: int, decode_s: float) -> float | None:
    """(n - 1) / decode_s, or None when no inter-token gap was measured."""
    if n_tokens < 2 or not decode_s > 0:
        return None
    return (n_tokens - 1) / decode_s


def summarize(values: Sequence[float]) -> dict[str, Any]:
    """Median/mean/stdev/min/max/n over the samples; all samples kept."""
    v = [float(x) for x in values]
    if not v:
        return {"median": None, "mean": None, "stdev": None, "min": None,
                "max": None, "n": 0, "all": []}
    return {"median": round(statistics.median(v), 4),
            "mean": round(statistics.fmean(v), 4),
            "stdev": round(statistics.stdev(v), 4) if len(v) > 1 else 0.0,
            "min": round(min(v), 4), "max": round(max(v), 4), "n": len(v),
            "all": [round(x, 4) for x in v]}


def ids_digest(ids: Sequence[int]) -> str:
    """Stable digest over the exact generated ids (never re-derived)."""
    return hashlib.sha256(",".join(str(int(i)) for i in ids).encode("ascii")).hexdigest()


def pass_rate(passed: int, total: int) -> float | None:
    """passed / total; None (not 1.0) when nothing was measured."""
    return None if total <= 0 else passed / total


def peak_rss_bytes(ru_maxrss: int, system: str) -> int:
    """ru_maxrss in bytes: macOS reports bytes, Linux kilobytes."""
    if ru_maxrss < 0:
        raise ValueError(f"negative ru_maxrss {ru_maxrss}")
    return int(ru_maxrss) * (1024 if system == "Linux" else 1)


def is_memory_error(exc: BaseException) -> bool:
    s = str(exc).lower()
    return (("out of" in s and "memory" in s) or "out_of_device_memory" in s
            or "out_of_host_memory" in s)


# ---------------------------------------------------------------------------
# The measurement loop. ``generate_step`` and ``mx`` are injected so the
# self-test can drive the same code path with stubs; the live path passes
# mlx_lm.generate.generate_step and mlx.core.
# ---------------------------------------------------------------------------

def _token(mx_mod, tok):
    if not isinstance(tok, int):
        mx_mod.eval(tok)
        return int(tok)
    return tok


def measure_decode(generate_step: Callable, mx_mod: Any, model: Any,
                   prompt_ids: Sequence[int], n_tokens: int, *,
                   sampler: Callable | None = None,
                   logits_processors: list | None = None,
                   eos_id: int | set[int] | None = None) -> DecodeRun:
    """Run one decode through mlx_lm's generate_step and time it.

    TTFT spans creating the iterator to the first token in hand (prompt
    processing plus the first forward). The decode window spans the first
    to the last token. Generation stops at ``n_tokens`` or at ``eos_id``.
    """
    if n_tokens < 2:
        raise ValueError("n_tokens must be >= 2: a decode rate needs one inter-token gap")
    # mlx-lm 0.31.3 keeps make_prompt_cache on the model; the 0.32 line
    # moved it to mlx_lm.models.cache.
    if hasattr(model, "make_prompt_cache"):
        cache = model.make_prompt_cache()
    else:
        from mlx_lm.models.cache import make_prompt_cache  # noqa: PLC0415

        cache = make_prompt_cache(model)
    stops = {eos_id} if isinstance(eos_id, int) else eos_id or set()
    t0 = time.perf_counter()
    it = generate_step(mx_mod.array(list(prompt_ids)), model, max_tokens=n_tokens,
                       sampler=sampler, logits_processors=logits_processors,
                       prompt_cache=cache)
    tok = _token(mx_mod, next(it)[0])
    ttft_s = time.perf_counter() - t0
    ids = [tok]
    if tok in stops:
        return DecodeRun(ttft_s, 0.0, 1, ids)
    t1 = time.perf_counter()
    for item in it:
        tok = _token(mx_mod, item[0])
        ids.append(tok)
        if tok in stops:
            break
        if len(ids) >= n_tokens:
            break
    decode_s = time.perf_counter() - t1
    return DecodeRun(ttft_s=ttft_s, decode_s=decode_s, n_tokens=len(ids), ids=ids)


def run_perf_leg(measure: Callable[..., DecodeRun], prompt_ids: Sequence[int],
                 n_tokens: int, warmup: int, rounds: int) -> dict[str, Any]:
    """Cold start, then warm-up, then the timed rounds. Pinned length."""
    cold = measure(prompt_ids, n_tokens)
    _require_pinned(cold, n_tokens, "cold start")
    for _ in range(warmup):
        r = measure(prompt_ids, n_tokens)
        _require_pinned(r, n_tokens, "warm-up")
    timed = []
    for _ in range(rounds):
        r = measure(prompt_ids, n_tokens)
        _require_pinned(r, n_tokens, "timed round")
        timed.append(r)
    rates = [r.decode_tok_s for r in timed]
    if any(x is None for x in rates):
        raise SystemExit(1)
    return {
        "ttft_ms": summarize(r.ttft_s * 1000 for r in timed),
        "decode_tok_s": summarize(rates),
        "tokens": n_tokens,
        "cold_start": {"ttft_ms": round(cold.ttft_s * 1000, 4),
                       "decode_tok_s": cold.decode_tok_s},
        "warmup": warmup,
        "rounds": rounds,
        "decode_digest": ids_digest([i for r in timed for i in r.ids]),
        "ids_sha256": [ids_digest(r.ids) for r in timed],
        "first_ids": [r.ids[:8] for r in timed[:3]],
    }


def _require_pinned(run: DecodeRun, n_tokens: int, phase: str) -> None:
    if run.n_tokens != n_tokens:
        print(f"REFUSING TO EMIT NUMBERS: {phase} produced {run.n_tokens} tokens, "
              f"{n_tokens} pinned", file=sys.stderr)
        raise SystemExit(1)
    if run.decode_tok_s is None:
        print(f"REFUSING TO EMIT NUMBERS: {phase} has no decode window",
              file=sys.stderr)
        raise SystemExit(1)


def _scripted_call(measure, tokenizer, messages, case, processor_factory, vocab):
    prompt = tokenizer.apply_chat_template(messages, tools=case.tools, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prompt)
    script = tokenizer.encode(fx.tool_call_text(case.name, case.arguments)) + [tokenizer.eos_token_id]
    processor = processor_factory(script, len(prompt_ids), vocab=vocab or tokenizer.vocab_size)
    run = measure(prompt_ids, len(script), logits_processors=[processor], eos_id=tokenizer.eos_token_id)
    text = tokenizer.decode(run.ids)
    violations = [] if run.ids == script else ["scripted ids diverged"]
    parsed = fx.parse_tool_call(text)
    if parsed is None:
        violations.append("no well-formed tool_call body")
    else:
        violations.extend(fx.validate_tool_call(parsed, case.tools))
    return prompt_ids, run, text, violations, {}


def run_tool_leg(measure: Callable[..., DecodeRun], tokenizer: Any,
                 cases: Sequence[fx.ToolCase],
                 processor_factory: Callable | None = fx.scripted_logits_processor,
                 vocab: int | None = None
                 ) -> dict[str, Any]:
    """Fixtures pin the answer within their vocabulary; trained runs pass no processor."""
    results = []
    for case in cases:
        messages = [{"role": "system", "content": "You call tools exactly as specified."},
                    {"role": "user", "content": case.user_text}]
        if processor_factory is None:
            prompt_ids, run, text, violations, extra = cp.decode_call(measure, tokenizer, messages, case)
        else:
            prompt_ids, run, text, violations, extra = _scripted_call(
                measure, tokenizer, messages, case, processor_factory, vocab)
        results.append({
            **extra,
            "tool": case.name, "pass": not violations, "violations": violations,
            "tokens": run.n_tokens, "prompt_tokens": len(prompt_ids),
            "ttft_ms": round(run.ttft_s * 1000, 4),
            "decode_tok_s": (round(run.decode_tok_s, 4)
                             if run.decode_tok_s is not None else None),
            "ids_sha256": ids_digest(run.ids),
            "prompt_sha256": ids_digest(prompt_ids),
            "text": text,
        })
    passed = sum(1 for r in results if r["pass"])
    return {"passed": passed, "total": len(results),
            "pass_rate": pass_rate(passed, len(results)), "cases": results,
            "parser": cp.PARSER if processor_factory is None else TOOL_PARSER,
            "decoding": "greedy" if processor_factory is None else "scripted"}


def perf_prompt_ids(tokenizer: Any, text: str, n_tokens: int) -> list[int]:
    """Deterministic prompt of exactly ``n_tokens`` ids (text repeated)."""
    base = tokenizer.encode(text)
    if not base:
        raise ValueError("empty prompt text")
    out: list[int] = []
    while len(out) < n_tokens:
        out.extend(base)
    return out[:n_tokens]


# ---------------------------------------------------------------------------
# Environment, provenance and receipt
# ---------------------------------------------------------------------------

def chip_identity(system: str, machine: str) -> str:
    """Chip brand string (Apple M-series on macOS); never a hostname."""
    if system == "Darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, timeout=5, check=False)
            brand = out.stdout.strip()
            if brand:
                return brand
        except (OSError, subprocess.SubprocessError):
            pass
    if system == "Linux":
        try:
            return Path("/proc/device-tree/model").read_bytes().split(b"\0")[0].decode(
                "ascii", "replace").strip() or machine
        except OSError:
            pass
    return machine


def is_m_series(system: str, machine: str, chip: str) -> list[str]:
    """Reasons the host is NOT Apple Silicon (empty list = it is)."""
    reasons = []
    if system != "Darwin":
        reasons.append(f"os is {system}, not macOS")
    if machine != "arm64":
        reasons.append(f"machine is {machine}, not arm64")
    if not chip.lower().startswith(("apple m", "apple m1", "apple s")):
        reasons.append(f"chip {chip!r} is not Apple M-series")
    return reasons


def env_block(mx_mod: Any, system: str | None = None) -> dict[str, Any]:
    """Platform facts a reader needs; no host names or addresses."""
    system = system or platform.system()
    machine = platform.machine()
    mlx_ver = getattr(mx_mod, "__version__", None)
    try:
        import mlx_lm  # noqa: PLC0415
        mlx_lm_ver = getattr(mlx_lm, "__version__", None)
    except Exception:  # noqa: BLE001 - optional
        mlx_lm_ver = None
    try:
        device = str(mx_mod.default_device())
    except Exception:  # noqa: BLE001
        device = None
    return {"platform": platform.platform(), "system": system, "machine": machine,
            "chip": chip_identity(system, machine), "python": platform.python_version(),
            "mlx": mlx_ver, "mlx_lm": mlx_lm_ver, "device": device,
            "load1": round(os.getloadavg()[0], 3) if hasattr(os, "getloadavg") else None}


def provenance_block() -> dict[str, Any]:
    """Loaded-binary identity and harness commit (mlx_provenance)."""
    from mlx_provenance import harness_commit, installed_provenance, native_provenance

    prov = installed_provenance()
    if prov["verified"] == "no-metadata":
        prov = native_provenance(upstream_cpu=sys.platform == "linux")
    return {**{k: prov.get(k) for k in ("dist", "dist_version", "mx_version",
                                        "verified", "mismatch", "files")},
            "harness_commit": harness_commit()}


def build_receipt(*, perf: dict[str, Any], tools: dict[str, Any], memory: dict[str, Any],
                  fixture: dict[str, Any] | None = None, model: dict[str, Any] | None = None,
                  prompt: dict[str, Any],
                  provenance: dict[str, Any], env: dict[str, Any],
                  generated_at: str | None = None) -> dict[str, Any]:
    """Assemble the receipt; the five required fields sit at the top level.

    Exactly one of ``fixture`` (the sparse-moe-fixture block) or ``model``
    (the banked-checkpoint block) is recorded.
    """
    ttft = perf["ttft_ms"]["median"]
    tps = perf["decode_tok_s"]["median"]
    rate = tools["pass_rate"]
    if ttft is None or tps is None or rate is None:
        raise ValueError("refusing to build a receipt with an unmeasured field")
    if (fixture is None) == (model is None):
        raise ValueError("exactly one of fixture or model must be recorded")
    receipt = {
        "schema": SCHEMA, "engine": ENGINE,
        "generated_at": generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ttft_ms": ttft, "decode_tok_s": tps,
        "peak_vram_bytes": int(memory["peak_vram_bytes"]),
        "peak_ram_bytes": int(memory["peak_ram_bytes"]),
        "tool_call_pass_rate": round(rate, 4),
        "ttft": perf["ttft_ms"], "decode": perf["decode_tok_s"],
        "decode_tokens": perf["tokens"], "cold_start": perf["cold_start"],
        "warmup": perf["warmup"], "rounds": perf["rounds"],
        "decode_digest": perf["decode_digest"],
        "ids_sha256": perf["ids_sha256"], "first_ids": perf["first_ids"],
        "tool_calls": {"passed": tools["passed"], "total": tools["total"],
                       "parser": tools["parser"], "decoding": tools["decoding"],
                       "cases": [{k: c[k] for k in ("tool", "pass", "violations", "tokens",
                                                    "prompt_tokens", "ttft_ms", "decode_tok_s",
                                                    "ids_sha256", "prompt_sha256", "call") if k in c}
                                 for c in tools["cases"]]},
        "memory": memory, "prompt": prompt,
        "provenance": provenance, "env": env,
    }
    receipt["fixture" if fixture is not None else "model"] = fixture if fixture is not None else model
    return receipt


def validate_receipt_shape(receipt: dict[str, Any]) -> list[str]:
    """Fail-closed field check shared with the CI gate."""
    errors = []
    for key in REQUIRED_FIELDS:
        if key not in receipt or receipt[key] is None:
            errors.append(f"missing {key}")
    for key in ("ttft_ms", "decode_tok_s", "peak_vram_bytes", "peak_ram_bytes"):
        v = receipt.get(key)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))
                              or not v > 0):
            errors.append(f"{key} must be a positive number, got {v!r}")
    r = receipt.get("tool_call_pass_rate")
    if r is not None and (isinstance(r, bool) or not isinstance(r, (int, float))
                          or not 0.0 <= r <= 1.0):
        errors.append(f"tool_call_pass_rate must be within [0, 1], got {r!r}")
    if receipt.get("schema") != SCHEMA:
        errors.append(f"schema must be {SCHEMA!r}, got {receipt.get('schema')!r}")
    has_fixture = isinstance(receipt.get("fixture"), dict)
    has_model = isinstance(receipt.get("model"), dict)
    if has_fixture == has_model:
        errors.append("receipt must carry exactly one of fixture or model")
    elif has_fixture:
        block = receipt["fixture"]
        if block.get("kind") != "sparse-moe-fixture" \
                or not (block.get("experts", 0) >= 2 and block.get("top_k", 0) >= 1):
            errors.append("fixture must be a sparse MoE block with >= 2 experts")
    else:
        block = receipt["model"]
        if block.get("kind") not in (ck.CHECKPOINT_KIND, cp.KIND):
            errors.append(f"unknown checkpoint kind: {block.get('kind')!r}")
    return errors


def redaction_errors(receipt: dict[str, Any], hostname: str) -> list[str]:
    """A receipt never carries the host name."""
    blob = json.dumps(receipt, sort_keys=True)
    if hostname and hostname in blob:
        return ["receipt carries the host name"]
    return []


def validate_env_shape(env: Any) -> list[str]:
    """The env block must be exactly the allowlisted shape.

    Checked structurally, so it holds on any host (not only the one that
    produced the receipt): an undeclared key is rejected, and every
    declared key must carry a value of its declared shape.
    """
    errors: list[str] = []
    if not isinstance(env, dict):
        return ["env block is missing"]
    extra = sorted(set(env) - ENV_KEYS)
    if extra:
        errors.append(f"env carries undeclared keys {extra}")
    missing = sorted(ENV_KEYS - set(env))
    if missing:
        errors.append(f"env is missing keys {missing}")
    for key in ("platform", "chip"):
        v = env.get(key)
        if not isinstance(v, str) or not v.strip() or len(v) > 120:
            errors.append(f"env.{key} must be a non-empty string under 120 chars")
    if env.get("system") not in ENV_SYSTEMS:
        errors.append(f"env.system must be one of {sorted(ENV_SYSTEMS)}")
    if env.get("machine") not in ENV_MACHINES:
        errors.append(f"env.machine must be one of {sorted(ENV_MACHINES)}")
    py = env.get("python")
    if not isinstance(py, str) or not re.fullmatch(r"\d+\.\d+(\.\d+)?", py):
        errors.append("env.python must be a version string")
    for key in ("mlx", "mlx_lm"):
        v = env.get(key)
        if v is not None and (not isinstance(v, str) or not _VERSION.fullmatch(v)):
            errors.append(f"env.{key} must be a version string or null")
    dev = env.get("device")
    if not isinstance(dev, str) or not _DEVICE.fullmatch(dev):
        errors.append("env.device must look like Device(gpu, 0), gpu or cpu")
    load = env.get("load1")
    if load is not None and (isinstance(load, bool) or not isinstance(load, (int, float))
                             or load < 0):
        errors.append("env.load1 must be a non-negative number or null")
    return errors


# ---------------------------------------------------------------------------
# Self-test with stubs
# ---------------------------------------------------------------------------

class _StubMX:
    """Enough of mlx.core for the measurement loop."""

    def __init__(self):
        self.eval_calls = 0

    def array(self, xs):
        return list(xs)

    def eval(self, *_):
        self.eval_calls += 1


def _stub_generate_step(prompt, model, *, max_tokens, sampler=None,
                        logits_processors=None, prompt_cache=None, **_):
    """Yields ints; the scripted processor's ids drive the selection."""
    script = getattr(logits_processors[0], "_script_ids", None) if logits_processors else None
    for n in range(max_tokens):
        if script is not None and n < len(script):
            tok = script[n]
        else:
            tok = (prompt[0] + n) % fx.VOCAB_SIZE
        yield tok, None


class _StubModel:
    def __init__(self, vocab=fx.VOCAB_SIZE):
        self.vocab = vocab
        self.cache = object()

    def make_prompt_cache(self):
        return self.cache


def _stub_processor_factory(script, prompt_len, vocab=fx.VOCAB_SIZE):
    """Stands in for the mlx-backed scripted processor: carries the ids."""
    if len(script) > vocab:
        raise ValueError("script longer than vocab")
    return type("StubProcessor", (), {"_script_ids": list(script), "_prompt_len": prompt_len})()


def self_test() -> int:
    import socket
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # decode_rate arithmetic and guards
    check(decode_rate(64, 1.0) == 63.0, "decode_rate(64, 1.0) must be 63")
    check(decode_rate(1, 1.0) is None, "one token has no rate")
    check(decode_rate(64, 0.0) is None, "zero window has no rate")

    # summarize keeps every sample
    s = summarize([3.0, 1.0, 2.0])
    check(s["median"] == 2 and s["n"] == 3 and s["all"] == [3.0, 1.0, 2.0], "summarize")
    check(summarize([])["median"] is None, "empty summarize")

    # pass_rate is never vacuously 1.0
    check(pass_rate(0, 0) is None, "zero cases is unmeasured, not 1.0")
    check(pass_rate(3, 4) == 0.75, "pass_rate 3/4")

    # ru_maxrss normalization
    check(peak_rss_bytes(2048, "Linux") == 2097152, "Linux ru_maxrss is KiB")
    check(peak_rss_bytes(2048, "Darwin") == 2048, "Darwin ru_maxrss is bytes")
    try:
        peak_rss_bytes(-1, "Darwin")
        check(False, "negative ru_maxrss must raise")
    except ValueError:
        pass

    # measurement loop with stubs: pinned length and decode window
    mx_mod = _StubMX()
    model = _StubModel()
    run = measure_decode(_stub_generate_step, mx_mod, model, [1, 2, 3], 16)
    check(run.n_tokens == 16, "stub loop must produce exactly 16 tokens")
    check(run.decode_tok_s is not None and run.decode_tok_s > 0, "stub rate measured")
    check(run.ttft_s >= 0 and run.decode_s >= 0, "non-negative timings")

    # the scripted processor pins selection by generated position; prove
    # the loop consumes the script and stops at EOS.
    tok = fx.ByteTokenizer()
    case = fx.default_tool_cases()[0]
    prompt_ids = tok.encode(tok.apply_chat_template(
        [{"role": "user", "content": case.user_text}], tools=case.tools))
    script = tok.encode(fx.tool_call_text(case.name, case.arguments)) + [tok.eos_token_id]
    proc = _stub_processor_factory(script, len(prompt_ids))

    run = measure_decode(_stub_generate_step, mx_mod, _StubModel(), prompt_ids,
                         len(script), logits_processors=[proc],
                         eos_id=tok.eos_token_id)
    check(run.ids == script, "scripted ids must round-trip exactly")
    text = tok.decode(run.ids)
    parsed = fx.parse_tool_call(text)
    check(parsed == {"name": case.name, "arguments": case.arguments},
          "parsed tool call must match")
    check(fx.validate_tool_call(parsed, case.tools) == [], "valid call passes")

    # validator rejects malformed calls
    bad = fx.parse_tool_call(fx.tool_call_text("get_weather", {"city": "Paris"}))
    check("missing required argument 'units'" in fx.validate_tool_call(bad, case.tools),
          "missing required argument is rejected")
    check(fx.parse_tool_call("no tool call here") is None, "text without a call is None")
    check(fx.parse_tool_call(fx.tool_call_text("a", {}) + fx.tool_call_text("b", {})) is None,
          "two calls in one output is None")
    check(fx.parse_tool_call(fx.TOOL_CALL_START + "not json" + fx.TOOL_CALL_END) is None,
          "non-JSON body is None")
    bad_name = fx.parse_tool_call(fx.tool_call_text("nope", {}))
    check(fx.validate_tool_call(bad_name, case.tools) == ["unknown tool 'nope'"],
          "unknown tool is rejected")
    typed = fx.parse_tool_call(fx.tool_call_text("set_timer", {"seconds": "90"}))
    check(any("expected integer" in e for e in fx.validate_tool_call(
        typed, fx.default_tool_cases()[1].tools)), "wrong type is rejected")
    extra = fx.parse_tool_call(fx.tool_call_text("set_timer", {"seconds": 5, "x": 1}))
    check("undeclared argument 'x'" in fx.validate_tool_call(extra, fx.default_tool_cases()[1].tools),
          "undeclared argument is rejected")
    nested = fx.parse_tool_call(fx.tool_call_text(
        "search_documents", {"query": "q", "max_results": 3, "tags": ["a"], "strict": False}))
    check(fx.validate_tool_call(nested, fx.default_tool_cases()[2].tools) == [],
          "array/boolean args pass")

    # tool leg pass rate, with a factory that corrupts one scripted id
    def _broken_factory(break_after):
        def factory(script, prompt_len, vocab=fx.VOCAB_SIZE):
            s = list(script)
            s[break_after] = (s[break_after] + 1) % fx.BYTE_VOCAB
            return _stub_processor_factory(s, prompt_len, vocab)
        return factory

    def measure_with(model_factory):
        def _measure(prompt_ids, n_tokens, *, sampler=None, logits_processors=None,
                     eos_id=None):
            return measure_decode(_stub_generate_step, mx_mod, model_factory(), prompt_ids,
                                  n_tokens, sampler=sampler,
                                  logits_processors=logits_processors, eos_id=eos_id)
        return _measure

    good_leg = run_tool_leg(measure_with(_StubModel), tok, fx.default_tool_cases(),
                            processor_factory=_stub_processor_factory)
    check(good_leg["pass_rate"] == 1.0 and good_leg["passed"] == 4, "all good cases pass")
    check(all(c["decode_tok_s"] is not None and c["tokens"] > 2 for c in good_leg["cases"]),
          "tool cases carry their own decode rate")
    broken = fx.default_tool_cases()[:2]
    mixed = run_tool_leg(measure_with(_StubModel), tok, broken,
                         processor_factory=_broken_factory(5))
    check(mixed["pass_rate"] == 0.0 and mixed["passed"] == 0, "diverged scripts fail")
    check("scripted ids diverged" in mixed["cases"][0]["violations"]
          and all(not c["pass"] for c in mixed["cases"]), "a diverged script is named")
    zero = run_tool_leg(measure_with(_StubModel), tok, [],
                        processor_factory=_stub_processor_factory)
    check(zero["pass_rate"] is None and zero["total"] == 0, "zero cases is unmeasured")

    # perf leg with stubs
    perf = run_perf_leg(measure_with(_StubModel), [1, 2, 3], 8, warmup=1, rounds=2)
    check(perf["decode_tok_s"]["n"] == 2 and perf["warmup"] == 1, "perf leg rounds")
    check(perf["cold_start"]["decode_tok_s"] is not None, "cold start measured")
    check(perf["tokens"] == 8 and all(len(r) == 8 for r in perf["first_ids"]),
          "pinned decode length recorded")
    check(len(set(perf["ids_sha256"])) == 1, "stub rounds are identical (greedy)")
    # a short generation refuses with exit 1
    def _short_measure(prompt_ids, n_tokens, **_):
        return DecodeRun(ttft_s=0.0, decode_s=0.0, n_tokens=n_tokens - 1, ids=[1])
    import contextlib
    import io
    with contextlib.redirect_stderr(io.StringIO()) as err:
        try:
            run_perf_leg(_short_measure, [1, 2, 3], 8, warmup=0, rounds=1)
            check(False, "short generation must exit 1")
        except SystemExit as e:
            check(e.code == 1, f"short generation exit code is 1, got {e.code}")
    check("produced 7 tokens, 8 pinned" in err.getvalue(), "the refusal names the count")

    # receipt assembly: required fields, no host name, shape validation
    memory = {"peak_vram_bytes": 123456789, "peak_ram_bytes": 987654321,
              "vram_metric": "mx.get_peak_memory", "ram_metric": "ru_maxrss"}
    try:
        build_receipt(perf=perf, tools=zero, memory=memory, fixture={},
                      prompt={}, provenance={}, env={})
        check(False, "unmeasured pass rate must refuse a receipt")
    except ValueError:
        pass
    receipt = build_receipt(perf=perf, tools=good_leg, memory=memory,
                            fixture=fx.fixture_identity(fx.FixtureConfig()),
                            prompt={"tokens": 3, "sha256": ids_digest([1, 2, 3])},
                            provenance={"dist": "stub", "verified": "stub"},
                            env={"platform": "stub", "chip": "stub"},
                            generated_at="2026-01-01T00:00:00Z")
    errors = validate_receipt_shape(receipt)
    check(not errors, f"stub receipt validates: {errors}")
    check(receipt["tool_call_pass_rate"] == 1.0, "receipt carries pass rate")
    check(not redaction_errors(receipt, socket.gethostname()), "no host name in receipt")
    check(json.dumps(receipt, sort_keys=True), "receipt serializes")
    bad_receipt = dict(receipt)
    bad_receipt["tool_call_pass_rate"] = 1.5
    check(validate_receipt_shape(bad_receipt) != [], "out-of-range pass rate is rejected")
    bad_receipt = dict(receipt)
    bad_receipt["peak_ram_bytes"] = 0
    check(validate_receipt_shape(bad_receipt) != [], "zero peak memory is rejected")
    del bad_receipt["peak_vram_bytes"]
    check(any("peak_vram_bytes" in e for e in validate_receipt_shape(bad_receipt)),
          "missing field is rejected")
    # a receipt built from a zero-tool run has no pass rate to report
    check(receipt["tool_calls"]["total"] == 4 and receipt["tool_calls"]["passed"] == 4,
          "receipt carries the tool counts")
    check(receipt["memory"] is memory, "memory block travels unchanged")
    check(len(receipt["decode"]["all"]) == 2, "every timed decode rate is kept")

    # checkpoint receipts: exactly one of fixture/model, kind checks, and
    # the frontier identity contract (banked, mixed bit widths, 95B+)
    both = dict(receipt)
    both["model"] = {"kind": ck.CHECKPOINT_KIND}
    check(validate_receipt_shape(both) != [], "fixture and model together rejected")
    neither = dict(receipt)
    del neither["fixture"]
    check(validate_receipt_shape(neither) != [], "missing fixture and model rejected")
    model_ident = {"kind": ck.CHECKPOINT_KIND, "model_type": "qwen3_moe", "layers": 4,
                   "experts": 128, "top_k": 8, "hidden": 4096, "moe_intermediate": 1280,
                   "vocab": 151936, "n_params": 99_000_000_000, "n_bytes": 1, "shards": 1,
                   "banked": True, "banked_modules": 12,
                   "expert_bits": [4, 3, 4, 3], "distinct_expert_bits": [3, 4],
                   "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
                   "hot_experts": [8, 8, 8, 8], "router": "planted"}
    ck_receipt = dict(receipt)
    del ck_receipt["fixture"]
    ck_receipt["model"] = model_ident
    shape_errors = validate_receipt_shape(ck_receipt)
    check(shape_errors == [], f"checkpoint receipt passes its shape: {shape_errors}")
    check(ck.identity_errors(model_ident, min_params=95_000_000_000) == [],
          "frontier identity passes")
    low = dict(model_ident, n_params=94_000_000_000)
    check(any("below the required" in e for e in ck.identity_errors(low, min_params=95_000_000_000)),
          "sub-frontier parameter count rejected")
    uniform = dict(model_ident, expert_bits=[4] * 4, distinct_expert_bits=[4])
    check(any("mixed precision" in e for e in ck.identity_errors(uniform)),
          "a single expert bit width is not mixed precision")
    check(any("must be true" in e for e in ck.identity_errors(dict(model_ident, banked=False))),
          "an unbanked checkpoint is rejected")

    # the env block is an allowlist, checked on any host
    env = {"platform": "macOS-15.8.3-arm64-arm-64bit", "system": "Darwin", "machine": "arm64",
           "chip": "Apple M1 (Virtual)", "python": "3.11.9", "mlx": "0.32.4",
           "mlx_lm": "0.31.3", "device": "Device(gpu, 0)", "load1": 1.5}
    check(validate_env_shape(env) == [], "a full env block passes its shape")
    check(validate_env_shape({**env, "host": "other-machine"}) == [
        "env carries undeclared keys ['host']"], "an undeclared env key is rejected")
    check(validate_env_shape({**env, "system": "darwin"}) != [], "a wrong env shape is rejected")

    # M-series check is by name
    check(is_m_series("Darwin", "arm64", "Apple M1") == [], "M1 is M-series")
    check(is_m_series("Darwin", "arm64", "Apple M4 Pro") == [], "M4 Pro is M-series")
    check(is_m_series("Linux", "x86_64", "x86_64") != [], "x86 Linux is not")
    check(is_m_series("Darwin", "x86_64", "Intel") != [], "Intel mac is not")

    if failures:
        print("SELF-TEST FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("self-test: ok (arithmetic, pinned length, tool-call validator, "
          "receipt shape, redaction, M-series check)")
    return 0


# ---------------------------------------------------------------------------
# Live path
# ---------------------------------------------------------------------------

def _live(args: argparse.Namespace) -> int:
    import caps_sim_guard  # noqa: PLC0415
    caps_sim_guard.refuse_if_simulated(ENGINE)

    from mlx_provenance import ProvenanceRefusal, provenance_line  # noqa: PLC0415

    try:
        prov = provenance_block()
    except ProvenanceRefusal as exc:
        print(f"REFUSING TO EMIT NUMBERS: {exc}", file=sys.stderr)
        return 3
    print(provenance_line(prov))
    if prov["verified"] == "mismatch" or (args.trained_checkpoint and prov["verified"] != "match"):
        print(f"REFUSING TO EMIT NUMBERS: {prov['mismatch']}", file=sys.stderr)
        return 3
    if prov["verified"] == "no-mlx":
        print("mlx is not importable in this interpreter; cannot benchmark.",
              file=sys.stderr)
        return 2

    import mlx.core as mx  # noqa: PLC0415
    try:
        from mlx_lm.generate import generate_step  # noqa: PLC0415
    except ImportError as exc:
        print(f"ERROR: mlx_lm is not importable in this interpreter: {exc}",
              file=sys.stderr)
        return 2

    env = env_block(mx)
    reasons = is_m_series(env["system"], env["machine"], env["chip"])
    if args.require_m_series and reasons:
        print("REFUSING TO EMIT NUMBERS: --require-m-series: host is not Apple "
              "Silicon (" + "; ".join(reasons) + ")", file=sys.stderr)
        return 5

    if args.min_model_params and not args.checkpoint:
        print("ERROR: --min-model-params needs --checkpoint", file=sys.stderr)
        return 2
    if args.tokens < 2:
        print("ERROR: --tokens must be >= 2", file=sys.stderr)
        return 2
    cases = fx.default_tool_cases()[: args.tool_cases] if args.tool_cases > 0 else []
    if not cases:
        print("ERROR: --tool-cases must be >= 1", file=sys.stderr)
        return 2

    tokenizer = fx.ByteTokenizer()
    vocab_size = None
    if args.trained_checkpoint:
        try:
            model, tokenizer, ident = cp.load_checkpoint(args.trained_checkpoint, mx)
            mx.eval(model.parameters())
        except (OSError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001
            if is_memory_error(exc):
                print(f"REFUSING TO EMIT NUMBERS: checkpoint load OOM ({exc})", file=sys.stderr)
                return 4
            raise
        print("model:", ident)
    elif args.checkpoint:
        try:
            ident = ck.read_identity(args.checkpoint)
        except (ck.CheckpointError, ValueError, OSError) as exc:
            print(f"ERROR: {args.checkpoint}: {exc}", file=sys.stderr)
            return 2
        errors = ck.identity_errors(ident, min_params=args.min_model_params)
        if errors:
            print("ERROR: checkpoint does not satisfy the frontier contract: "
                  + "; ".join(errors), file=sys.stderr)
            return 2
        print(f"checkpoint: {ident['model_type']} {ident['layers']} layers x "
              f"{ident['experts']} experts top-{ident['top_k']}, "
              f"{ident['n_params']} declared params, expert bits "
              f"{ident['distinct_expert_bits']}, {ident['banked_modules']} banked modules")
        try:
            model, loaded = ck.load_checkpoint(args.checkpoint)
        except ck.CheckpointError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001
            if is_memory_error(exc):
                print(f"REFUSING TO EMIT NUMBERS: checkpoint load OOM ({exc})", file=sys.stderr)
                return 4
            raise
        if sorted(loaded.get("expert_bits") or []) != ident["distinct_expert_bits"]:
            print("REFUSING TO EMIT NUMBERS: the loaded banks carry bit widths "
                  f"{loaded.get('expert_bits')}, the checkpoint declares "
                  f"{ident['distinct_expert_bits']}", file=sys.stderr)
            return 2
        vocab_size = ident["vocab"]
    else:
        cfg = fx.FixtureConfig(experts=args.experts, top_k=args.top_k,
                               layers=args.layers, dim=args.dim, heads=args.heads,
                               kv_heads=args.kv_heads, ffn=args.ffn, seed=args.seed)
        try:
            cfg.validate()
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(f"fixture: {cfg.experts} experts top-{cfg.top_k}, {cfg.layers} layers, "
              f"dim {cfg.dim}, {cfg.n_params} params, seed {cfg.seed}")
        try:
            model = fx.build_model(cfg)
        except Exception as exc:  # noqa: BLE001
            if is_memory_error(exc):
                print(f"REFUSING TO EMIT NUMBERS: fixture build OOM ({exc})", file=sys.stderr)
                return 4
            raise
        ident = None
    prompt_text = tokenizer.apply_chat_template(
        [{"role": "system", "content": args.system},
         {"role": "user", "content": args.prompt}], tokenize=False, add_generation_prompt=True)
    prompt_ids = perf_prompt_ids(tokenizer, prompt_text, args.prompt_tokens)
    if ident is None:
        # The fixture is fully in memory already; the checkpoint path must
        # NOT blanket-eval: the banked loader's order is the placement
        # contract and the ram banks stay lazy.
        mx.eval(model.parameters())

    def measure(prompt_ids_, n_tokens, *, sampler=None, logits_processors=None, eos_id=None):
        run = measure_decode(generate_step, mx, model, prompt_ids_, n_tokens,
                             sampler=sampler, logits_processors=logits_processors,
                             eos_id=eos_id)
        if args.trained_checkpoint:
            print(f"completed {len(prompt_ids_)} prompt + {run.n_tokens} generated tokens "
                  f"in {run.ttft_s + run.decode_s:.1f}s", flush=True)
        return run

    print(f"perf leg: {args.prompt_tokens} prompt tokens, {args.tokens} pinned decode "
          f"tokens, warmup {args.warmup}, rounds {args.rounds}")
    try:
        mx.clear_cache()
        perf = run_perf_leg(measure, prompt_ids, args.tokens, args.warmup, args.rounds)
        print(f"tool leg: {len(cases)} cases")
        tools = run_tool_leg(measure, tokenizer, cases, vocab=vocab_size,
                             processor_factory=None if args.trained_checkpoint else fx.scripted_logits_processor)
        mx.eval(mx.zeros(1))
        peak_vram = int(mx.get_peak_memory())
    except Exception as exc:  # noqa: BLE001
        if is_memory_error(exc):
            print(f"REFUSING TO EMIT NUMBERS: decode OOM ({exc})", file=sys.stderr)
            return 4
        raise
    peak_ram = peak_rss_bytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              env["system"])
    memory = {"peak_vram_bytes": peak_vram, "peak_ram_bytes": peak_ram,
              "vram_metric": "mx.get_peak_memory (peak over the whole run)",
              "ram_metric": "getrusage ru_maxrss (process peak resident set)",
              "note": ("CPU oracle: peak_vram_bytes is MLX allocator memory, not GPU memory"
                       if mx.default_device() == mx.cpu else
                       "on Apple Silicon both draw from one unified memory pool; "
                       "they overlap and are not additive")}
    receipt = build_receipt(
        perf=perf, tools=tools, memory=memory,
        fixture=fx.fixture_identity(cfg) if ident is None else None,
        model=ident,
        prompt={"tokens": len(prompt_ids), "sha256": ids_digest(prompt_ids),
                "text_sha256": hashlib.sha256(prompt_text.encode()).hexdigest()},
        provenance=prov, env=env)
    errors = validate_receipt_shape(receipt) + validate_env_shape(env)
    import socket  # noqa: PLC0415
    errors += redaction_errors(receipt, socket.gethostname())
    if errors:
        print("REFUSING TO EMIT NUMBERS: receipt failed its own gate: "
              + "; ".join(errors), file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print(result_line(receipt))
    print(f"receipt: {out}")
    return 0


def result_line(receipt: dict[str, Any]) -> str:
    """One JSON line with the headline numbers and their token counts."""
    keys = ("ttft_ms", "decode_tok_s", "peak_vram_bytes", "peak_ram_bytes",
            "tool_call_pass_rate", "decode_tokens", "rounds")
    return json.dumps({"engine": ENGINE, **{k: receipt[k] for k in keys}},
                      sort_keys=True)


def main(argv: Sequence[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if "--self-test" in argv:
        return self_test()
    if "--min-model-params" in argv and "--checkpoint" not in argv:
        print("ERROR: --min-model-params needs --checkpoint", file=sys.stderr)
        return 2
    ap = argparse.ArgumentParser(prog=ENGINE, description=__doc__.split("\n\n")[0])
    ap.add_argument("--experts", type=int, default=32, help="routed experts per block")
    ap.add_argument("--top-k", type=int, default=4, help="experts per token")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--ffn", type=int, default=256, help="expert hidden dim")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt-tokens", type=int, default=128)
    ap.add_argument("--prompt", default="Describe mixture-of-experts routing in detail.")
    ap.add_argument("--system", default="You are a terse assistant.")
    ap.add_argument("--tokens", type=int, default=64, help="pinned decode tokens")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--tool-cases", type=int, default=4)
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", metavar="DIR",
                        help="decode a banked sparse-MoE checkpoint directory "
                             "(scripts/moe_expert_banks.py output) instead of the "
                             "fixture; the fixture shape flags do not apply")
    source.add_argument("--trained-checkpoint", metavar="DIR", type=Path,
                        help=f"greedy tool calls on local {cp.MODEL} at {cp.REVISION}")
    ap.add_argument("--min-model-params", type=int, default=0,
                    help="with --checkpoint: refuse to measure below this "
                         "declared parameter count (the frontier bar is 95000000000)")
    ap.add_argument("--out", default="moe-decode-receipt.json")
    ap.add_argument("--require-m-series", action="store_true",
                    help="exit 5 unless the host is Apple Silicon (arm64, Apple M chip)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.trained_checkpoint and args.tool_cases != len(fx.default_tool_cases()):
        ap.error("--trained-checkpoint requires the full tool suite")
    if args.warmup < 0 or args.rounds < 1:
        ap.error("--warmup must be >= 0 and --rounds >= 1")
    if args.prompt_tokens < 8:
        ap.error("--prompt-tokens must be >= 8")
    try:
        return _live(args)
    except SystemExit as e:
        return int(e.code or 0)


if __name__ == "__main__":
    sys.exit(main())
