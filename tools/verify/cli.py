"""CLI for omarchy-mlx 13-gate planted-fault and float64 KL verification harness."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

from . import gates_core, gates_served, kl_eval
from .client import Client, GateResult, skipped, timed
from .mock_server import FAULTS, Mock

ORDER = (
    "hashes",
    "cache_parity",
    "long_context",
    "nondeterminism",
    "canary",
    "mmlu",
    "grounded",
    "tools",
    "readiness",
    "image_prefix_cache",
    "cold_warm",
    "coding_acceptance",
    "kl_eval",
)
QUICK = ("hashes",)
FAULT = {"grounded": "fabricate"}
SAMPLE_MMLU = [
    {"question": "Which planet is closest to the Sun?", "choices": ["Venus", "Mercury", "Mars", "Earth"], "answer": "B"},
    {"question": "What is 7 times 8?", "choices": ["54", "56", "64", "48"], "answer": "B"},
]
MEMO = "Office move: staff move to the third floor on 14 March. The movers' quote is $4,200, paid by facilities."
SAMPLE_GROUNDED = [
    {"name": "floor", "context": MEMO, "question": "Which floor do staff move to?", "answer": "third", "accept": ["3"]},
    {"name": "quote", "context": MEMO, "question": "What is the movers' quote?", "answer": "4200"},
    {"name": "parking", "context": MEMO, "question": "How many parking spaces come with the floor?", "answer": None},
    {"name": "budget", "context": MEMO, "question": "What is the furniture budget?", "answer": None},
]
SAMPLE_CHAINS = [
    {
        "name": "weather",
        "messages": [{"role": "user", "content": "What is the weather in Oslo?"}],
        "tools": [
            {
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {}}}},
            }
        ],
        "steps": [{"call": "get_weather", "result": "4 C and rain"}],
        "answer": "rain",
    }
]


@dataclass
class Inputs:
    table: dict | None
    profile: str | None
    mmlu: list | None
    mmlu_min: float
    chains: list | None
    repeats: int
    model: str | None = None
    quick: bool = False
    tp: int = 1
    pp: int = 1
    long_context: tuple[int, ...] = ()
    grounded: list | None = None
    grounded_min: float = 0.8
    grounded_max_fabricated: int = 0
    kl_cmd: str | None = None
    max_mean_kl: float = kl_eval.DEFAULT_MAX_MEAN_KL
    max_peak_kl: float = kl_eval.DEFAULT_MAX_PEAK_KL
    thinking_room: int = gates_core.ROOM
    cold_warm_max_tokens: int = 32
    mock: bool = False


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.run(args)
    except (ValueError, OSError) as err:
        print(f"verify {args.command}: {err}", file=sys.stderr)
        return 2


def _add_inputs(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--hashes", type=Path, help="Expected token hashes table (schema 1 JSON)")
    sub.add_argument("--profile", help="Profile row in the hashes table")
    sub.add_argument("--tp", type=int, default=1, help="Tensor-parallel degree (default: 1)")
    sub.add_argument("--pp", type=int, default=1, help="Pipeline-parallel degree (default: 1)")
    sub.add_argument("--repeats", type=int, default=8, help="Concurrent copies per mode in nondeterminism gate")
    sub.add_argument("--mmlu", type=Path, help="MMLU rows JSONL")
    sub.add_argument("--mmlu-min", type=float, default=0.7, help="Minimum MMLU accuracy share")
    sub.add_argument("--tool-chains", type=Path, help="Tool chains JSON")
    sub.add_argument("--long-context", default="", help="Comma-separated long-context probe lengths")
    sub.add_argument("--grounded", type=Path, help="Grounded QA JSONL")
    sub.add_argument("--grounded-min", type=float, default=0.8, help="Minimum grounded accuracy share")
    sub.add_argument("--grounded-max-fabricated", type=int, default=0, help="Max fabricated unanswerable rows")
    sub.add_argument("--kl-cmd", help="KL eval command ({url}, {model}, {out} placeholders)")
    sub.add_argument("--max-mean-kl", type=float, default=kl_eval.DEFAULT_MAX_MEAN_KL, help="Max allowed mean KL")
    sub.add_argument("--max-peak-kl", type=float, default=kl_eval.DEFAULT_MAX_PEAK_KL, help="Max allowed peak KL")
    sub.add_argument("--thinking-room", type=int, default=gates_core.ROOM, help="Extra completion token headroom")
    sub.add_argument("--cold-warm-max-tokens", type=int, default=32, help="Completion budget for cold_warm gate")


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="verify", description=__doc__)
    commands = top.add_subparsers(dest="command", required=True)

    gate = commands.add_parser("gate", help="Run verification gates against a server URL (or --mock).")
    gate.set_defaults(run=run_gate)
    _add_inputs(gate)
    gate.add_argument("--url", help="Running OpenAI-compatible server base URL")
    gate.add_argument("--model", help="Served model name")
    gate.add_argument("--quick", action="store_true", help="Greedy hashes only")
    gate.add_argument("--skip", default="", help=f"Comma-separated gates to skip: {', '.join(ORDER)}")
    gate.add_argument("--only", default="", help="Comma-separated gates to run, and nothing else")
    gate.add_argument("--mock", action="store_true", help="Run against the stand-in server")
    gate.add_argument("--fault", choices=FAULTS, help="With --mock: plant this fault in the stand-in")
    gate.add_argument("--output", type=Path, help="Write gate results as JSON")

    test = commands.add_parser("selftest", help="Run all 13 gates clean (PASS) and with planted faults (FAIL).")
    test.set_defaults(run=run_selftest)
    _add_inputs(test)

    kl = commands.add_parser("kl-eval", help="Compute fail-closed float64 top-K KL divergence.")
    kl.set_defaults(run=run_kl_eval)
    kl.add_argument("--self-check", action="store_true", help="Run float64 KL math and tolerance self-checks")
    kl.add_argument("--ref-trace", type=Path, help="Reference top-K trace JSON file")
    kl.add_argument("--cand-trace", type=Path, help="Candidate top-K trace JSON file")
    kl.add_argument("--url", help="Candidate server base URL exposing POST /v1/internal/teacher_force")
    kl.add_argument("--ref-url", help="Reference server base URL exposing POST /v1/internal/teacher_force")
    kl.add_argument("--tokens", type=int, default=32, help="Probe token count for HTTP teacher_force")
    kl.add_argument("--top-k", type=int, default=16, help="Top-K width for HTTP teacher_force")
    kl.add_argument("--max-mean-kl", type=float, default=kl_eval.DEFAULT_MAX_MEAN_KL, help="Max allowed mean KL")
    kl.add_argument("--max-peak-kl", type=float, default=kl_eval.DEFAULT_MAX_PEAK_KL, help="Max allowed peak KL")
    kl.add_argument("--out", type=Path, help="Write float64 KL JSON report here")

    mock = commands.add_parser("mock", help="Serve the stand-in OpenAI server until interrupted.")
    mock.set_defaults(run=run_mock)
    _add_inputs(mock)
    mock.add_argument("--fault", choices=FAULTS)
    mock.add_argument("--port", type=int, default=0)
    mock.add_argument("--name", default="mock")

    mock_kl = commands.add_parser("_mock-kl", help=argparse.SUPPRESS)
    mock_kl.set_defaults(run=lambda a: kl_eval.run_mock_kl_cli(a.url, a.out))
    mock_kl.add_argument("--url", required=True)
    mock_kl.add_argument("--out", type=Path, required=True)
    return top


def inputs(args, samples: bool = False) -> Inputs:
    mmlu = gates_core.load_mmlu(args.mmlu) if args.mmlu else (SAMPLE_MMLU if samples else None)
    grounded = gates_core.load_grounded(args.grounded) if args.grounded else (SAMPLE_GROUNDED if samples else None)
    chains = gates_core.load_chains(args.tool_chains) if args.tool_chains else (SAMPLE_CHAINS if samples else None)
    table = gates_core.load_hashes(args.hashes) if args.hashes else (gates_core.sample_table() if samples else None)
    raw_lc = getattr(args, "long_context", "") or ""
    long_ctx = tuple(int(p) for p in raw_lc.split(",") if p.strip()) if raw_lc else ((256,) if samples else ())
    kl_cmd = getattr(args, "kl_cmd", None) or (kl_eval.mock_kl_command() if samples else None)
    return Inputs(
        table=table,
        profile=args.profile,
        mmlu=mmlu,
        mmlu_min=args.mmlu_min,
        chains=chains,
        repeats=args.repeats,
        model=getattr(args, "model", None),
        quick=getattr(args, "quick", False),
        tp=getattr(args, "tp", 1),
        pp=getattr(args, "pp", 1),
        long_context=long_ctx,
        grounded=grounded,
        grounded_min=args.grounded_min,
        grounded_max_fabricated=args.grounded_max_fabricated,
        kl_cmd=kl_cmd,
        max_mean_kl=getattr(args, "max_mean_kl", kl_eval.DEFAULT_MAX_MEAN_KL),
        max_peak_kl=getattr(args, "max_peak_kl", kl_eval.DEFAULT_MAX_PEAK_KL),
        thinking_room=getattr(args, "thinking_room", gates_core.ROOM),
        cold_warm_max_tokens=getattr(args, "cold_warm_max_tokens", 32),
        mock=samples or bool(getattr(args, "mock", False)),
    )


def _gate(name: str, given: Inputs, client: Client) -> GateResult:
    if name in ("hashes", "nondeterminism") and given.table is None:
        return skipped(name, "needs --hashes")
    if name == "hashes":
        return timed(gates_core.hash_gate, client, given.table, given.profile, given.quick, given.tp, given.pp)
    if name == "cache_parity":
        return timed(gates_core.cache_parity, client)
    if name == "long_context":
        return timed(gates_core.long_context_probe, client, given.long_context) if given.long_context else skipped(name, "needs --long-context")
    if name == "nondeterminism":
        return timed(gates_core.nondeterminism, client, given.table, given.repeats)
    if name == "canary":
        return timed(gates_core.canary, client, given.thinking_room)
    if name == "mmlu":
        return timed(gates_core.mmlu, client, given.mmlu, given.mmlu_min, given.thinking_room) if given.mmlu else skipped(name, "needs --mmlu")
    if name == "grounded":
        return (
            timed(gates_core.grounded, client, given.grounded, given.grounded_min, given.grounded_max_fabricated, given.thinking_room)
            if given.grounded
            else skipped(name, "needs --grounded")
        )
    if name == "tools":
        return timed(gates_core.tools, client, given.chains, given.thinking_room) if given.chains else skipped(name, "needs --tool-chains")
    if name == "readiness":
        return timed(gates_served.readiness_gate, client.url, given.model, given.mock)
    if name == "image_prefix_cache":
        return timed(gates_served.image_prefix_cache_gate, client.url, given.model, given.mock)
    if name == "cold_warm":
        return timed(gates_served.cold_warm_gate, client.url, given.model, given.mock, max_tokens=given.cold_warm_max_tokens)
    if name == "coding_acceptance":
        return timed(gates_served.coding_acceptance_gate, client.url, given.model, given.mock)
    if name == "kl_eval":
        return (
            timed(kl_eval.kl_eval, given.kl_cmd, client.url, given.model, given.max_mean_kl, given.max_peak_kl)
            if given.kl_cmd
            else skipped(name, "needs --kl-cmd")
        )
    raise ValueError(f"unknown gate {name}")


def gates(given: Inputs, url: str, names, echo: bool = True) -> list[GateResult]:
    client, out = Client(url, given.model), []
    for name in [n for n in ORDER if n in names]:
        out.append(_gate(name, given, client))
        if echo:
            print(out[-1], flush=True)
    return out


def chosen(args) -> list[str]:
    names = [n for n in (args.only.split(",") if args.only else (QUICK if args.quick else ORDER)) if n]
    skip = [n for n in args.skip.split(",") if n]
    if unknown := [n for n in names + skip if n not in ORDER]:
        raise ValueError(f"unknown gates {unknown}: choose from {', '.join(ORDER)}")
    selected = [n for n in names if n not in skip]
    if not selected:
        raise ValueError("no gates selected")
    return selected


def recorded(table: dict | None, profile: str | None, tp: int = 1, pp: int = 1) -> list[dict]:
    out = []
    for name, row in gates_core.expected(table, profile, tp, pp).items() if table else ():
        prompt, tokens = table["prompts"][name]["prompt"], table["tokens"]
        out.append({"prompt": prompt, "temperature": 0, "max_tokens": tokens, "token_sha": row["greedy"]})
        temperature = table["sampled"]["temperature"]
        out += [
            {"prompt": prompt, "temperature": temperature, "seed": seed, "max_tokens": tokens, "token_sha": sha}
            for seed, sha in zip(table["seeds"], row.get("sampled", []), strict=False)
        ]
    return out


@contextlib.contextmanager
def stand_in(given: Inputs, fault=None, replies=None):
    replies = recorded(given.table, given.profile, given.tp, given.pp) if replies is None else replies
    with Mock(
        name=given.model or "mock",
        recorded=replies,
        mmlu=given.mmlu or (),
        chains=given.chains or (),
        grounded=given.grounded or (),
        fault=fault,
    ) as server:
        yield server


def run_gate(args) -> int:
    names, given, start = chosen(args), inputs(args, samples=args.mock), time.perf_counter()
    explicit = bool(args.only or args.quick)
    if args.mock:
        with stand_in(given, args.fault) as server:
            gate_results = gates(given, server.url, names)
    elif not args.url:
        raise ValueError("pass --url, or --mock")
    else:
        gate_results = gates(given, args.url, names)
    failed = [r for r in gate_results if not r.skipped and not r.passed]
    skipped_rows = [r for r in gate_results if r.skipped]
    ran = len(gate_results) - len(skipped_rows)
    passed = ran - len(failed)
    problems: list[str] = []
    if ran == 0:
        problems.append("0 gates executed")
    if explicit and skipped_rows:
        details = ", ".join(f"{r.gate} ({r.line})" for r in skipped_rows)
        problems.append(f"requested gate(s) skipped: {details}")
    for violation in kl_eval.enforce_kl_tolerances(gate_results, given.max_mean_kl, given.max_peak_kl):
        problems.append(f"KL tolerance exceeded ({violation})")
    ok = not failed and not problems
    coverage = " (partial coverage)" if ok and skipped_rows else ""
    print(f"gate: {passed} passed, {len(failed)} failed, {len(skipped_rows)} skipped{coverage} in {time.perf_counter() - start:.2f} s")
    for problem in problems:
        print(f"FAIL gate: {problem}", file=sys.stderr)
    if args.output:
        args.output.write_text(json.dumps([r.__dict__ for r in gate_results], indent=1) + "\n")
    return 0 if ok else 1


def selftest(given: Inputs, replies=None):
    """Run every gate on a clean stand-in and again with its own planted fault in parallel."""

    def run(job):
        kind, name = job
        fault = FAULT.get(name, name) if kind == "fault" else None
        with stand_in(given, fault, replies) as server:
            return gates(given, server.url, [name], echo=False)[0]

    jobs = [("clean", g) for g in ORDER] + [("fault", g) for g in ORDER]
    with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
        done = list(pool.map(run, jobs))
    n = len(ORDER)
    return done[:n], {r.gate: r for r in done[n : 2 * n]}


def run_selftest(args, replies=None) -> int:
    start = time.perf_counter()
    given = inputs(args, samples=True)
    clean, planted = selftest(given, replies)
    problems = []
    for result in clean:
        print(result)
        if result.skipped:
            problems.append(f"{result.gate} was skipped in selftest")
            continue
        print(f"  planted {result.gate}: {planted[result.gate]}")
        if not result.passed:
            problems.append(f"{result.gate} is red on the clean stand-in")
        elif planted[result.gate].passed:
            problems.append(f"{result.gate} stayed green with its fault planted")
    for violation in kl_eval.enforce_kl_tolerances(clean, given.max_mean_kl, given.max_peak_kl):
        problems.append(f"clean gate exceeded KL tolerance ({violation})")
    for problem in problems:
        print("FAIL selftest: " + problem)
    ran = sum(not r.skipped for r in clean)
    print(f"selftest: {ran} gates, {len(problems)} problems, {len(clean) - ran} skipped, in {time.perf_counter() - start:.2f} s")
    return 1 if problems else 0


def run_kl_eval(args) -> int:
    if args.self_check:
        problems = kl_eval.self_check()
        if problems:
            for p in problems:
                print(f"FAIL kl-eval self-check: {p}", file=sys.stderr)
            return 1
        print(f"PASS kl-eval self-check: float64 top-K KL math and tolerances (mean<={kl_eval.DEFAULT_MAX_MEAN_KL}, peak<={kl_eval.DEFAULT_MAX_PEAK_KL}) verified")
        return 0
    if args.ref_trace and args.cand_trace:
        ref_rows, ref_v, _, _ = kl_eval.parse_trace_doc(json.loads(args.ref_trace.read_text()))
        cand_rows, cand_v, backend, model_id = kl_eval.parse_trace_doc(json.loads(args.cand_trace.read_text()))
        report = kl_eval.evaluate_traces(ref_rows, cand_rows, ref_vocab=ref_v, cand_vocab=cand_v, backend=backend, model_id=model_id)
    elif args.url and args.ref_url:
        probe_ids = [100 + (i * 17) % 512 for i in range(args.tokens)]
        ref_rows, ref_v, _, _ = kl_eval.parse_trace_doc(kl_eval.trace_via_http(args.ref_url, probe_ids, top_k=args.top_k, role="reference"))
        cand_rows, cand_v, backend, model_id = kl_eval.parse_trace_doc(kl_eval.trace_via_http(args.url, probe_ids, top_k=args.top_k, role="candidate"))
        report = kl_eval.evaluate_traces(ref_rows, cand_rows, ref_vocab=ref_v, cand_vocab=cand_v, backend=backend, model_id=model_id)
    else:
        raise ValueError("pass --self-check, --ref-trace and --cand-trace, or --url and --ref-url")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    verdict = kl_eval.evaluate_kl_doc(report, max_mean_kl=args.max_mean_kl, max_peak_kl=args.max_peak_kl)
    print(verdict)
    return 0 if verdict.passed else 1


def run_mock(args) -> int:
    given = inputs(args, samples=True)
    with Mock(
        name=args.name,
        recorded=recorded(given.table, given.profile),
        mmlu=given.mmlu or (),
        chains=given.chains or (),
        grounded=given.grounded or (),
        fault=args.fault,
        port=args.port,
    ) as server:
        print(f"stand-in at {server.url}; interrupt to stop", flush=True)
        with contextlib.suppress(KeyboardInterrupt):
            while True:
                time.sleep(3600)
    return 0
