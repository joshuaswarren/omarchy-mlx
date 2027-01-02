"""Fail-closed float64 top-K truncated teacher-forced KL divergence evaluator and gate."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import urllib.request

from .client import GateResult, base_url

ESTIMATOR_NAME = "topk_truncated_kl_approx"
FALLBACK_POLICY = "cand_min_log_prob_minus_2"
DEFAULT_MAX_MEAN_KL = 0.05
DEFAULT_MAX_PEAK_KL = 0.50


@dataclass(frozen=True)
class TopKRow:
    top_ids: list[int]
    top_logits: list[float]
    row_lse: float


@dataclass(frozen=True)
class RowKlSample:
    kl: float
    missing_support: int
    ref_support: int


def _finite_float(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _finite_nonneg(value) -> float | None:
    f = _finite_float(value)
    return f if f is not None and f >= 0.0 else None


def validate_log_probs(
    label: str, row: TopKRow, vocab: int | None, need_mass: bool
) -> list[tuple[int, float, float]]:
    """Validate one top-K row in IEEE-754 float64 and return (token_id, log_prob, prob) entries."""
    if not row.top_ids or len(row.top_ids) != len(row.top_logits):
        raise ValueError(f"{label} empty or mismatched top-K widths")
    lse = _finite_float(row.row_lse)
    if lse is None:
        raise ValueError(f"{label} non-finite row_lse")
    seen: set[int] = set()
    out: list[tuple[int, float, float]] = []
    prob_sum = 0.0
    for j, (tok_id, raw_logit) in enumerate(zip(row.top_ids, row.top_logits, strict=True)):
        if type(tok_id) is not int or tok_id < 0 or (vocab is not None and tok_id >= vocab):
            raise ValueError(f"{label} top_ids[{j}]={tok_id} out of vocab")
        if tok_id in seen:
            raise ValueError(f"{label} duplicate token id {tok_id}")
        seen.add(tok_id)
        logit = _finite_float(raw_logit)
        if logit is None:
            raise ValueError(f"{label} non-finite logit at {j}")
        lp = logit - lse
        if not math.isfinite(lp) or lp > 700.0:
            raise ValueError(f"{label} non-finite or overflowing log-prob at {j}")
        prob = math.exp(lp)
        if not math.isfinite(prob):
            raise ValueError(f"{label} non-finite prob at {j}")
        prob_sum += prob
        out.append((tok_id, lp, prob))
    if not math.isfinite(prob_sum) or prob_sum > 1.0 + 1e-2:
        raise ValueError(f"{label} prob sum {prob_sum} > 1.0")
    if need_mass and prob_sum <= 0.0:
        raise ValueError(f"{label} zero probability mass on top-K")
    return out


def row_top_and_kld(
    reference: TopKRow,
    candidate: TopKRow,
    ref_vocab: int | None = None,
    cand_vocab: int | None = None,
) -> RowKlSample:
    """Compute fail-closed float64 top-K truncated KL(ref || cand) with tail-mass accounting."""
    ref_entries = validate_log_probs("reference", reference, ref_vocab, True)
    cand_entries = validate_log_probs("candidate", candidate, cand_vocab, False)
    if len(ref_entries) != len(cand_entries):
        raise ValueError("top-K width mismatch between reference and candidate")
    cand_map: dict[int, float] = {}
    cand_min_lp = math.inf
    for tok_id, lp, _ in cand_entries:
        if lp < cand_min_lp:
            cand_min_lp = lp
        cand_map[tok_id] = lp
    fallback_lp = cand_min_lp - 2.0
    if not math.isfinite(fallback_lp):
        raise ValueError("non-finite candidate fallback log-probability")
    p_sum = q_sum = kl = 0.0
    miss = 0
    for tok_id, log_p, p in ref_entries:
        log_q = cand_map.get(tok_id)
        if log_q is None:
            miss += 1
            log_q = fallback_lp
        q = math.exp(log_q) if log_q > -745.0 else 0.0
        if not math.isfinite(q):
            raise ValueError("non-finite candidate probability")
        if p > 0.0:
            p_sum += p
            q_sum += q
            kl += p * (log_p - log_q)
    p_tail = max(0.0, 1.0 - p_sum)
    if p_tail > 1e-12:
        kl += p_tail * (math.log(p_tail) - math.log(max(1e-12, 1.0 - q_sum)))
    if not math.isfinite(kl) or kl < -1e-4:
        raise ValueError(f"invalid KL divergence {kl}; check logits and row_lse")
    return RowKlSample(kl=0.0 if kl < 1e-12 else kl, missing_support=miss, ref_support=len(ref_entries))


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    last = len(sorted_vals) - 1
    return sorted_vals[min(last, int(round(last * pct)))]


def parse_trace_doc(doc: dict) -> tuple[list[TopKRow], int | None, str, str]:
    """Parse and validate a teacher-force trace JSON object into TopKRow entries."""
    if not isinstance(doc, dict):
        raise ValueError("trace document must be a JSON object")
    raw_rows = doc.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError("trace document missing non-empty rows list")
    vocab = doc.get("vocab_size")
    if vocab is not None and (type(vocab) is not int or vocab <= 0):
        raise ValueError(f"invalid vocab_size {vocab!r}")
    rows: list[TopKRow] = []
    for i, item in enumerate(raw_rows):
        if not isinstance(item, dict):
            raise ValueError(f"row {i} must be an object")
        ids, logits, lse = item.get("top_ids"), item.get("top_logits"), item.get("row_lse")
        if not isinstance(ids, list) or not isinstance(logits, list):
            raise ValueError(f"row {i} missing top_ids or top_logits list")
        if any(type(x) is not int for x in ids):
            raise ValueError(f"row {i} top_ids must be integers")
        if any(_finite_float(x) is None for x in logits) or _finite_float(lse) is None:
            raise ValueError(f"row {i} contains non-finite logits or row_lse")
        rows.append(TopKRow(top_ids=list(ids), top_logits=[float(x) for x in logits], row_lse=float(lse)))
    return rows, vocab, str(doc.get("backend") or "omarchy-mlx"), str(doc.get("model_id") or "default")


def evaluate_traces(
    ref_rows: list[TopKRow],
    cand_rows: list[TopKRow],
    *,
    ref_vocab: int | None = None,
    cand_vocab: int | None = None,
    backend: str = "omarchy-mlx",
    model_id: str = "default",
    mode: str = "decode",
) -> dict:
    """Compare reference and candidate TopKRow sequences in float64 and build a KL report."""
    if not ref_rows or len(ref_rows) != len(cand_rows):
        raise ValueError(f"row count mismatch: ref={len(ref_rows)}, cand={len(cand_rows)}")
    kls: list[float] = []
    top1 = miss_c = miss_r = ref_e = 0
    for i, (r, c) in enumerate(zip(ref_rows, cand_rows, strict=True)):
        try:
            s = row_top_and_kld(r, c, ref_vocab, cand_vocab)
        except ValueError as err:
            raise ValueError(f"row {i}: {err}") from None
        kls.append(s.kl)
        miss_c += s.missing_support
        miss_r += int(s.missing_support > 0)
        ref_e += s.ref_support
        top1 += int(r.top_ids[0] == c.top_ids[0])
    n = len(kls)
    mean_kl = sum(kls) / float(n)
    sorted_kls = sorted(kls)
    return {
        "backend": backend,
        "model_id": model_id,
        "mode": mode,
        "estimator": ESTIMATOR_NAME,
        "fallback_policy": FALLBACK_POLICY,
        "tokens_compared": n,
        "top_k": len(ref_rows[0].top_ids),
        "missing_support_count": miss_c,
        "missing_support_rows": miss_r,
        "ref_support_entries": ref_e,
        "mean_kl": mean_kl,
        "peak_kl": sorted_kls[-1],
        "p95_kl": _percentile(sorted_kls, 0.95),
        "p99_kl": _percentile(sorted_kls, 0.99),
        "top1_match_rate": float(top1) / float(n),
    }


def trace_via_http(url: str, token_ids: list[int], top_k: int = 16, mode: str = "decode", role: str = "candidate") -> dict:
    """Fetch top-K teacher-forced logits from POST /v1/internal/teacher_force."""
    body = {"tokens": token_ids, "top_k": top_k, "mode": mode, "role": role}
    req = urllib.request.Request(
        base_url(url) + "/v1/internal/teacher_force",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def evaluate_kl_doc(
    doc: dict,
    max_mean_kl: float = DEFAULT_MAX_MEAN_KL,
    max_peak_kl: float = DEFAULT_MAX_PEAK_KL,
    min_tokens: int = 1,
) -> GateResult:
    """Judge a float64 KL JSON report against documented max mean and max peak KL tolerances."""
    mean_limit = _finite_nonneg(max_mean_kl)
    peak_limit = _finite_nonneg(max_peak_kl)
    if mean_limit is None or peak_limit is None:
        return GateResult("kl_eval", False, f"invalid KL tolerances: max_mean_kl={max_mean_kl!r}, max_peak_kl={max_peak_kl!r}")
    if not isinstance(doc, dict):
        return GateResult("kl_eval", False, "KL evaluator did not return a JSON object")
    mean_kl = _finite_nonneg(doc.get("mean_kl"))
    peak_kl = _finite_nonneg(doc.get("peak_kl"))
    if mean_kl is None or peak_kl is None:
        return GateResult("kl_eval", False, "KL report missing finite non-negative mean_kl or peak_kl")
    tokens = doc.get("tokens_compared")
    problems: list[str] = []
    if min_tokens > 0:
        if type(tokens) is not int or tokens < min_tokens:
            problems.append(f"tokens_compared={tokens} < {min_tokens}")
    elif tokens is not None and (type(tokens) is not int or tokens < 0):
        problems.append(f"tokens_compared={tokens} must be a non-negative integer")
    if mean_kl > mean_limit:
        problems.append(f"mean_kl {mean_kl:.5f} > {mean_limit:.5f}")
    if peak_kl > peak_limit:
        problems.append(f"peak_kl {peak_kl:.5f} > {peak_limit:.5f}")
    metrics = {
        "mean_kl": round(mean_kl, 6),
        "peak_kl": round(peak_kl, 6),
        **({"tokens_compared": tokens} if type(tokens) is int else {}),
        **({"top1_match_rate": doc["top1_match_rate"]} if isinstance(doc.get("top1_match_rate"), (int, float)) else {}),
        **({"backend": doc["backend"]} if isinstance(doc.get("backend"), str) else {}),
    }
    base = f"mean_kl={mean_kl:.5f} (<= {mean_limit:.5f}), peak_kl={peak_kl:.5f} (<= {peak_limit:.5f})"
    if type(tokens) is int:
        base += f", tokens={tokens}"
    line = base + ("; " + "; ".join(problems) if problems else "")
    return GateResult("kl_eval", not problems, line, metrics=metrics)


def enforce_kl_tolerances(
    gate_results: list[GateResult],
    max_mean_kl: float = DEFAULT_MAX_MEAN_KL,
    max_peak_kl: float = DEFAULT_MAX_PEAK_KL,
) -> list[str]:
    """Fail-closed check across every gate result: any KL metric outside tolerance is a violation."""
    mean_limit = _finite_nonneg(max_mean_kl)
    peak_limit = _finite_nonneg(max_peak_kl)
    if mean_limit is None or peak_limit is None:
        return [f"invalid KL tolerances: max_mean_kl={max_mean_kl!r}, max_peak_kl={max_peak_kl!r}"]
    violations: list[str] = []
    for res in gate_results:
        if res.skipped or not isinstance(res.metrics, dict):
            continue
        has_mean = "mean_kl" in res.metrics and res.metrics["mean_kl"] is not None
        has_peak = "peak_kl" in res.metrics and res.metrics["peak_kl"] is not None
        if not has_mean and not has_peak:
            continue
        bad: list[str] = []
        if has_mean:
            mean_kl = _finite_nonneg(res.metrics["mean_kl"])
            if mean_kl is None or mean_kl > mean_limit:
                bad.append(f"mean_kl={res.metrics['mean_kl']} > {mean_limit:.5f}")
        if has_peak:
            peak_kl = _finite_nonneg(res.metrics["peak_kl"])
            if peak_kl is None or peak_kl > peak_limit:
                bad.append(f"peak_kl={res.metrics['peak_kl']} > {peak_limit:.5f}")
        if bad:
            violations.append(f"{res.gate}: " + "; ".join(bad))
    return violations


def mock_kl_command() -> str:
    """Built-in float64 KL command comparing candidate vs reference traces from /v1/internal/teacher_force."""
    return f"{shlex.quote(sys.executable)} -m verify _mock-kl --url {{url}} --out {{out}}"


def run_mock_kl_cli(url: str, out: Path, tokens: int = 32, top_k: int = 16) -> int:
    """Fetch reference and candidate top-K traces via HTTP and compute real float64 KL divergence."""
    probe_ids = [100 + (i * 17) % 512 for i in range(tokens)]
    ref_doc = trace_via_http(url, probe_ids, top_k=top_k, mode="decode", role="reference")
    cand_doc = trace_via_http(url, probe_ids, top_k=top_k, mode="decode", role="candidate")
    ref_rows, ref_vocab, _, _ = parse_trace_doc(ref_doc)
    cand_rows, cand_vocab, backend, model_id = parse_trace_doc(cand_doc)
    report = evaluate_traces(
        ref_rows, cand_rows, ref_vocab=ref_vocab, cand_vocab=cand_vocab, backend=backend, model_id=model_id
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    return 0


def kl_eval(
    command: str,
    url: str,
    model: str | None = None,
    max_mean_kl: float = DEFAULT_MAX_MEAN_KL,
    max_peak_kl: float = DEFAULT_MAX_PEAK_KL,
    min_tokens: int = 1,
    timeout_s: float = 1800.0,
) -> GateResult:
    """Execute a KL evaluator command and enforce float64 mean/peak KL ceilings."""
    with tempfile.TemporaryDirectory(prefix="omarchy-kl-eval-") as tmpdir:
        out_path = Path(tmpdir) / "kl.json"
        argv = [
            part.replace("{url}", url.rstrip("/"))
            .replace("{model}", model or "default")
            .replace("{out}", str(out_path))
            for part in shlex.split(command)
        ]
        tools_dir = str(Path(__file__).resolve().parents[1])
        env = dict(os.environ)
        existing = env.get("PYTHONPATH", "")
        if tools_dir not in existing.split(os.pathsep):
            env["PYTHONPATH"] = f"{tools_dir}{os.pathsep}{existing}" if existing else tools_dir
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, env=env)
        except (OSError, subprocess.TimeoutExpired) as err:
            return GateResult("kl_eval", False, f"KL command failed to run: {err}")
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:]
            detail = tail[0][:160] if tail else ""
            return GateResult("kl_eval", False, f"KL command exited {proc.returncode}" + (f": {detail}" if detail else ""))
        raw_text = out_path.read_text() if out_path.is_file() else proc.stdout.strip()
        if not raw_text:
            return GateResult("kl_eval", False, "KL command produced neither output JSON file nor stdout JSON")
        try:
            doc = json.loads(raw_text)
        except ValueError:
            try:
                doc = json.loads(raw_text.splitlines()[-1])
            except ValueError as err:
                return GateResult("kl_eval", False, f"KL output is not valid JSON: {err}")
    return evaluate_kl_doc(doc, max_mean_kl=max_mean_kl, max_peak_kl=max_peak_kl, min_tokens=min_tokens)


def self_check() -> list[str]:
    """Verify float64 KL exactness, fallback policy, tail accounting, fail-closed errors, and tolerances."""
    problems: list[str] = []
    ctrl = TopKRow([1, 2], [math.log(0.9), math.log(0.1)], 0.0)
    same = row_top_and_kld(ctrl, ctrl, 16, 16)
    if same.kl != 0.0 or same.missing_support != 0:
        problems.append(f"identical row KL expected 0.0, got {same}")
    rev = row_top_and_kld(ctrl, TopKRow([2, 1], [math.log(0.9), math.log(0.1)], 0.0), 16, 16)
    if abs(rev.kl - 1.7577797) > 1e-3:
        problems.append(f"reversed top-2 KL expected ~1.7578, got {rev.kl}")
    lse = math.log(math.exp(2.0) + math.exp(1.0))
    miss = row_top_and_kld(ctrl, TopKRow([3, 4], [2.0, 1.0], lse), 16, 16)
    if miss.missing_support != 2 or not (math.isfinite(miss.kl) and miss.kl > 0.5):
        problems.append(f"missing support KL unexpected: {miss}")
    for bad in (
        TopKRow([], [], 0.0),
        TopKRow([1], [-0.1], 0.0),
        TopKRow([1, 1], [-0.7, -0.7], 0.0),
        TopKRow([1, 16], [-0.1, -2.3], 0.0),
        TopKRow([1, 2], [math.nan, 0.0], 0.0),
        TopKRow([1, 2], [math.inf, 0.0], 0.0),
    ):
        try:
            row_top_and_kld(ctrl, bad, 16, 16)
            problems.append(f"invalid row was not rejected: {bad}")
        except ValueError:
            pass
    if not evaluate_kl_doc({"mean_kl": DEFAULT_MAX_MEAN_KL, "peak_kl": DEFAULT_MAX_PEAK_KL, "tokens_compared": 16}).passed:
        problems.append("exact boundary KL tolerance should pass")
    if evaluate_kl_doc({"mean_kl": DEFAULT_MAX_MEAN_KL + 1e-6, "peak_kl": 0.01, "tokens_compared": 16}).passed:
        problems.append("mean_kl above tolerance stayed green")
    if evaluate_kl_doc({"mean_kl": 0.01, "peak_kl": DEFAULT_MAX_PEAK_KL + 1e-6, "tokens_compared": 16}).passed:
        problems.append("peak_kl above tolerance stayed green")
    for bad_lim in (math.nan, math.inf, -0.01, True):
        if evaluate_kl_doc({"mean_kl": 0.0, "peak_kl": 0.0, "tokens_compared": 16}, max_mean_kl=bad_lim).passed:
            problems.append(f"invalid max_mean_kl={bad_lim!r} stayed green")
        if evaluate_kl_doc({"mean_kl": 0.0, "peak_kl": 0.0, "tokens_compared": 16}, max_peak_kl=bad_lim).passed:
            problems.append(f"invalid max_peak_kl={bad_lim!r} stayed green")
    return problems
