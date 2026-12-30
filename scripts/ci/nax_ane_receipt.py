#!/usr/bin/env python3
"""MLX/NAX + ANE decode/prefill tok/s receipt: leg runner, assembler, CI gate.

One JSON receipt carries decode tok/s and prefill tok/s for both execution
paths, and a gate fails the job when the receipt is missing or when the ANE
path is not flagged default-enabled:

  {"schema": "omarchy-mlx/nax-ane-decode-prefill-receipt.v1",
   "data_kind": "hardware",
   "paths": {
     "mlx_nax": {"ran": true, "decode_tok_s": 47.31, "prefill_tok_s": 200.44,
                 "nax_verified": true, "default_enabled": true, ...},
     "ane":     {"ran": true, "decode_tok_s": ..., "prefill_tok_s": ...,
                 "default_enabled": true,
                 "facts": {"placed_env": null, "ane_smoke": "match",
                           "ane_busy_ns_delta": 123456}, ...}}}

Three subcommands, one per CI stage. Everything here is stdlib-only; mlx is
only ever imported by the harness subprocess.

  leg       On a self-hosted Apple Silicon Linux runner. Runs
            scripts/bench_nax_decode_prefill.py once for one path and writes
            a leg artifact: the harness rows verbatim, the provenance line,
            host facts (chip class, kernel, machine; never a hostname), the
            env knobs it ran with, and for the ANE path the three facts the
            default-enabled flag rests on. `--path mlx_nax` adds
            `--require-nax`; `--path ane` disables the device pin (an M1/M2
            host has no NAX kernels to require).

  assemble  On the hosted runner. Folds the two leg artifacts into the
            receipt. A missing leg, a nonzero harness exit, or a row whose
            rate is not a positive finite number is written as `ran: false`
            with the reason, so the gate names it. No leg at all refuses to
            write: an empty receipt is not a receipt.

  gate      On the hosted runner, with `if: always()` so it is the verdict.

              0  receipt complete, both paths carry positive finite rates,
                 the MLX/NAX path is NAX-verified, the ANE path is flagged
                 default-enabled and the flag is substantiated.
              2  receipt missing or unreadable.
              3  malformed: wrong schema, a path that did not run, a rate
                 that is missing / null / bool / non-finite / <= 0, an
                 unverified MLX/NAX path, a provenance line that is not
                 `verified=match`, or a synthetic receipt (unless
                 `--allow-synthetic`, for the self-test).
              4  the ANE path is not flagged default-enabled, or the flag is
                 true without its facts.

`paths.ane.default_enabled` is a measured flag, never a hand-set bit. It is
true only when all three facts hold on the ANE leg:

  placed_env         MLX_OMARCHY_PLACED was unset, so the runtime's own
                     default placement was in force (no opt-in override).
  ane_smoke          tools/ane_smoke.py answered `match`: the node is
                     present, the driver is bound, and the packaged program
                     ran bit-exact.
  ane_busy_ns_delta  the driver's `/sys/class/accel/accelN/device/ane_stats`
                     `busy_ns` counter rose across the measurement. The
                     counter is host-global: a positive delta proves the
                     Neural Engine executed during the window, not that the
                     measured process submitted. The leg records the load
                     average beside it (every harness row does) so a reader
                     can judge attribution.

The gate recomputes the flag from those facts. A receipt whose flag disagrees
with its facts fails with 4, so a hand-edited `true` cannot pass.

Headline rates are the median over the leg's rows (one per context size);
`rows` keeps every row with its context, prompt-token count and ids digest.
The workflow pins one context per run so the headline is one measurement.

Self-test (no GPU, no mlx, no hardware; the second form runs the real gate
CLI, one fresh process per planted defect, and requires the documented exit
code for each):
  python3 scripts/ci/nax_ane_receipt.py --self-test
  python3 scripts/ci/nax_ane_receipt.py --negative-controls
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

SCHEMA = "omarchy-mlx/nax-ane-decode-prefill-receipt.v1"
LEG_SCHEMA = "omarchy-mlx/nax-ane-leg.v1"
PATHS = ("mlx_nax", "ane")
RATES = ("decode_tok_s", "prefill_tok_s")
DATA_KINDS = ("hardware", "synthetic_self_test")

EXIT_OK = 0
EXIT_MISSING = 2
EXIT_MALFORMED = 3
EXIT_ANE_NOT_DEFAULT = 4

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS = REPO_ROOT / "scripts" / "bench_nax_decode_prefill.py"
ANE_SMOKE = REPO_ROOT / "tools" / "ane_smoke.py"
PLACED_ENV = "MLX_OMARCHY_PLACED"
ANE_STATS_GLOB = "sys/class/accel/accel*/device/ane_stats"
# Env knobs recorded in a leg: backend/driver selection and offline pins.
# These are flags and public paths; nothing else from the environment is read.
ENV_PREFIXES = ("MLX_OMARCHY_", "MLX_", "VK_", "HF_HUB_OFFLINE")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()


def source_commit(repo: Path = REPO_ROOT) -> str:
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=30,
                             check=False)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and COMMIT_RE.match(sha) else "unknown"


def env_knobs(env: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ if env is None else env
    return {k: v for k, v in sorted(env.items())
            if k.startswith(ENV_PREFIXES)}


# --- ANE facts ---------------------------------------------------------------

def first_glob(pattern: str, root: Path = Path("/")) -> str | None:
    """First match of a pattern under root (sorted), like
    overlay/tools/coreml/bench_ane_overlap.py reads agx_stats / ane_stats."""
    try:
        matches = sorted(root.glob(pattern))
    except OSError:
        return None
    return str(matches[0]) if matches else None


def read_kv(path: str | None) -> dict[str, int]:
    """`key value` lines of a sysfs stats file; integer values only."""
    return _read_stats(path)[0]


def _read_stats(path: str | None) -> tuple[dict[str, int], tuple[int, int] | None]:
    """Read and identify the same open file even if the class symlink moves."""
    out: dict[str, int] = {}
    if not path:
        return out, None
    try:
        with Path(path).open() as stream:
            stat = os.fstat(stream.fileno())
            text = stream.read()
    except OSError:
        return out, None
    for line in text.splitlines():
        key, _, value = line.partition(" ")
        value = value.strip()
        if value.lstrip("-").isdigit():
            out[key] = int(value)
    return out, (stat.st_dev, stat.st_ino)


def ane_busy_ns(pattern: str = ANE_STATS_GLOB,
                root: Path = Path("/")) -> dict[str, Any]:
    """The ANE driver's cumulative busy_ns, with the path it came from."""
    path = first_glob(pattern, root)
    values, counter_id = _read_stats(path)
    return {"stats_path": path, "busy_ns": values.get("busy_ns"),
            "_counter_id": counter_id}


def run_ane_smoke(timeout: int = 150) -> dict[str, Any]:
    """tools/ane_smoke.py's one JSON answer, or an explicit unavailable."""
    try:
        proc = subprocess.run(
            [sys.executable, str(ANE_SMOKE)],
            capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ane": "unavailable", "error": f"{type(exc).__name__}: {exc}"}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                answer = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(answer, dict) and "ane" in answer:
                return answer
    reason = (proc.stderr.strip().splitlines() or ["no JSON line"])[-1]
    return {"ane": "unavailable",
            "error": f"ane_smoke rc={proc.returncode}: {reason}"}


# --- leg ---------------------------------------------------------------------

def ane_facts_open(smoke=None, busy=None) -> dict[str, Any]:
    """Open the ANE leg's fact window. The smoke runs the device, so the
    busy_ns baseline is sampled AFTER it: the delta must cover the
    measurement alone, or every leg would carry the smoke's own ANE work
    as evidence."""
    smoke = smoke or run_ane_smoke
    busy = busy or ane_busy_ns
    answer = smoke()
    before = busy()
    return {"smoke": answer, "busy_ns_before": before["busy_ns"],
            "stats_path": before["stats_path"], "_counter_id": before.get("_counter_id")}


def ane_facts_close(facts: dict[str, Any], busy=None) -> dict[str, Any]:
    """Close the window: sample busy_ns again and record the delta."""
    busy = busy or ane_busy_ns
    after = busy()
    facts["busy_ns_after"] = after["busy_ns"]
    before = facts.get("busy_ns_before")
    # A new accelerator can reuse an accelN slot. File identity is local to
    # the measurement and must not become part of the published leg.
    counter_id = facts.pop("_counter_id", None)
    same_counter = (facts.get("stats_path") and facts["stats_path"] == after["stats_path"]
                    and counter_id == after.get("_counter_id"))
    if same_counter and type(before) is int and type(after["busy_ns"]) is int:
        facts["busy_ns_delta"] = after["busy_ns"] - before
    else:
        facts["busy_ns_delta"] = None
    return facts


def model_label(model: str, label: str | None) -> dict[str, str]:
    """Public identity of a model argument, never an absolute path: an
    explicit label wins; a hub cache layout (`models--org--name/snapshots/
    <rev>`) yields `org/name` and the revision; a bare `org/name` id is kept
    as is; any other local path yields its parent directory and basename.
    Pass --model-label for a local path whose parent name says nothing."""
    p = Path(model)
    if label:
        return {"label": label, "snapshot": p.name}
    parts = p.parts
    if (len(parts) >= 3 and parts[-2] == "snapshots"
            and parts[-3].startswith("models--")):
        repo = parts[-3][len("models--"):].replace("--", "/")
        return {"label": repo, "snapshot": p.name}
    if not p.is_absolute() and "/" in model and not p.exists():
        return {"label": model, "snapshot": ""}
    if len(parts) >= 2:
        return {"label": parts[-2], "snapshot": p.name}
    return {"label": p.name, "snapshot": ""}


def host_facts(placeholder: str) -> dict[str, str]:
    """Chip class, OS and kernel. The host is a placeholder: no hostname, no
    address, no serial (AGENTS.md: receipts carry nothing about private
    infrastructure)."""
    return {
        "placeholder": placeholder,
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
    }


def provenance_line(text: str) -> str | None:
    for line in text.splitlines():
        if line.startswith("provenance:"):
            return line.strip()
    return None


def read_ndjson(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("engine") == "bench_nax_decode_prefill":
            rows.append(obj)
    return rows


def command_leg(args: argparse.Namespace) -> int:
    if args.path not in PATHS:
        print(f"unknown path {args.path!r}; expected one of {PATHS}",
              file=sys.stderr)
        return EXIT_MALFORMED
    if not HARNESS.is_file():
        print(f"harness missing: {HARNESS}", file=sys.stderr)
        return EXIT_MISSING

    placeholder = args.host_placeholder or f"{args.path}-runner"
    leg: dict[str, Any] = {
        "schema": LEG_SCHEMA,
        "leg": args.path,
        "generated_at": utc_now(),
        "source_commit": source_commit(),
        "host": host_facts(placeholder),
        "model": model_label(args.model, args.model_label),
        "env_knobs": env_knobs(),
        "procedure": {
            "ctx": list(args.ctx),
            "tokens": args.tokens,
            "reps": args.reps,
            "warmup_tokens": args.warmup_tokens,
            "temp": 0,
            "seed": 0,
            "eos_suppressed": True,
            "thermal": "not sampled; loadavg before/after on every row",
        },
    }

    if args.path == "ane":
        leg["ane"] = ane_facts_open(smoke=lambda: run_ane_smoke(args.smoke_timeout))
        leg["ane"]["placed_env"] = os.environ.get(PLACED_ENV)

    with tempfile.TemporaryDirectory(prefix="nax-ane-leg-") as tmp:
        rows_path = Path(tmp) / "rows.ndjson"
        trace_path = Path(tmp) / "probe-trace.txt"
        cmd = [sys.executable, str(HARNESS),
               "--model", args.model,
               "--ctx", *[str(c) for c in args.ctx],
               "--tokens", str(args.tokens),
               "--reps", str(args.reps),
               "--warmup-tokens", str(args.warmup_tokens),
               "--timeout", str(args.timeout),
               "--probe-trace", str(trace_path),
               "--out", str(rows_path)]
        if args.path == "mlx_nax":
            cmd.append("--require-nax")
        else:
            # The ANE leg runs on an M1/M2-family host: no NAX kernels exist
            # there, and the harness's M5 Max device pin must not refuse it.
            cmd += ["--require-device", ""]
        recorded = ["<model>" if a == args.model else
                    ("<rows.ndjson>" if a == str(rows_path) else
                     ("<probe-trace.txt>" if a == str(trace_path) else a))
                    for a in cmd]
        leg["command"] = recorded
        print("[leg] " + " ".join(recorded), flush=True)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=args.timeout + 300, check=False)
            out, err, rc = proc.stdout, proc.stderr, proc.returncode
        except (OSError, subprocess.SubprocessError) as exc:
            out, err, rc = "", f"{type(exc).__name__}: {exc}\n", -1
        leg["harness_rc"] = rc
        leg["provenance"] = provenance_line(out)
        leg["rows"] = read_ndjson(rows_path)
        if trace_path.is_file():
            leg["probe_trace"] = trace_path.read_text(encoding="utf-8")
        tail = (out + err).strip().splitlines()[-40:]
        if rc != 0:
            leg["harness_tail"] = tail
        for line in tail:
            print("[harness] " + line, file=sys.stderr)

    if args.path == "ane":
        ane_facts_close(leg["ane"])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(leg, indent=1, sort_keys=True,
                                   allow_nan=False) + "\n",
                        encoding="utf-8")
    print(f"[leg] wrote {out_path}: rc={rc} rows={len(leg['rows'])} "
          f"provenance={'yes' if leg['provenance'] else 'no'}")
    return rc


# --- assemble ----------------------------------------------------------------

def load_leg(path: Path) -> dict[str, Any]:
    """A leg artifact, or `None` with a reason when it is missing/unreadable."""
    if not path.is_file():
        return {"leg_error": f"leg artifact missing: {path}"}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"leg_error": f"leg artifact unreadable: {path}: {exc}"}
    if not isinstance(obj, dict) or obj.get("schema") != LEG_SCHEMA:
        return {"leg_error": f"leg artifact wrong schema: {path}"}
    return obj


def is_rate(value: Any) -> bool:
    """A real tok/s: a finite positive number, never bool, never a string."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def median_rate(rows: list[dict[str, Any]], harness_key: str) -> float | None:
    values = [r.get(harness_key) for r in rows
              if is_rate(r.get(harness_key))]
    if not values or len(values) != len(rows):
        return None
    return float(statistics.median(values))


def ane_default_enabled(ane: dict[str, Any] | None) -> tuple[bool, list[str]]:
    """Recompute the ANE default-enabled flag from the three facts. Returns
    (flag, basis) where basis names every fact with its value."""
    ane = ane or {}
    placed = ane.get("placed_env")
    smoke = (ane.get("smoke") or {}).get("ane")
    delta = ane.get("busy_ns_delta")
    facts = [
        (placed is None, f"placed_env={'unset' if placed is None else repr(placed)}"),
        (smoke == "match", f"ane_smoke={smoke!r}"),
        (isinstance(delta, int) and not isinstance(delta, bool) and delta > 0,
         f"ane_busy_ns_delta={delta!r}"),
    ]
    return all(ok for ok, _ in facts), [text for _, text in facts]


def path_from_leg(label: str, leg: dict[str, Any] | None,
                  missing: str | None) -> dict[str, Any]:
    """One `paths.<label>` entry from a leg artifact."""
    entry: dict[str, Any] = {"label": label}
    if leg is None or "leg_error" in leg:
        entry["ran"] = False
        entry["reason"] = missing or (leg or {}).get("leg_error", "no leg")
        return entry
    if leg.get("leg") != label:
        entry["ran"] = False
        entry["reason"] = (f"leg artifact is for {leg.get('leg')!r}, "
                           f"not {label!r}")
        return entry
    rc = leg.get("harness_rc")
    if rc != 0:
        # A nonzero harness exit is not an accepted measurement, whatever it
        # wrote first: provenance refusal, device refusal, --require-nax miss.
        tail = (leg.get("harness_tail") or [""])[-1]
        entry["ran"] = False
        entry["reason"] = f"harness exit {rc}: {tail}"
        entry["provenance"] = leg.get("provenance")
        return entry
    rows = leg.get("rows") or []
    if not rows:
        entry["ran"] = False
        entry["reason"] = "harness exited 0 but produced no rows"
        entry["provenance"] = leg.get("provenance")
        return entry
    # A benchmark row must be a real finite number (the same rule the
    # community bench rows follow): one bad rate refuses the whole path by
    # name instead of leaking NaN into a receipt or dropping the row.
    for i, row in enumerate(rows):
        for key in ("decode_tps", "prefill_tps"):
            if not is_rate(row.get(key)):
                entry["ran"] = False
                entry["reason"] = (f"row {i} (ctx={row.get('ctx')}) has "
                                   f"{key}={row.get(key)!r}, not a positive finite rate")
                entry["provenance"] = leg.get("provenance")
                return entry
    entry.update({
        "ran": True,
        "decode_tok_s": median_rate(rows, "decode_tps"),
        "prefill_tok_s": median_rate(rows, "prefill_tps"),
        "headline_rule": "median over rows (one per context)",
        "n_rows": len(rows),
        "provenance": leg.get("provenance"),
        "rows": rows,
        "host": leg.get("host"),
        "command": leg.get("command"),
        "env_knobs": leg.get("env_knobs"),
    })
    if label == "mlx_nax":
        entry["nax_verified"] = all(r.get("nax_verified") is True for r in rows)
        # The GPU path is the default executor of every primitive; NAX tile
        # kernels select themselves by device caps with no opt-in.
        entry["default_enabled"] = True
    else:
        flag, basis = ane_default_enabled(leg.get("ane"))
        entry["default_enabled"] = flag
        entry["default_enabled_basis"] = basis
        entry["facts"] = {
            "placed_env": (leg.get("ane") or {}).get("placed_env"),
            "ane_smoke": ((leg.get("ane") or {}).get("smoke") or {}).get("ane"),
            "ane_busy_ns_delta": (leg.get("ane") or {}).get("busy_ns_delta"),
        }
        entry["ane"] = leg.get("ane")
    return entry


def command_assemble(args: argparse.Namespace) -> int:
    nax = load_leg(Path(args.nax)) if args.nax else {"leg_error": "no nax leg given"}
    ane = load_leg(Path(args.ane)) if args.ane else {"leg_error": "no ane leg given"}
    nax_ok = nax is not None and "leg_error" not in nax
    ane_ok = ane is not None and "leg_error" not in ane
    if not nax_ok and not ane_ok:
        print(f"REFUSING to write a receipt with no leg artifact: "
              f"{nax.get('leg_error')} ; {ane.get('leg_error')}",
              file=sys.stderr)
        return EXIT_MISSING

    legs = {"mlx_nax": nax if nax_ok else None, "ane": ane if ane_ok else None}
    reasons = {"mlx_nax": nax.get("leg_error") if not nax_ok else None,
               "ane": ane.get("leg_error") if not ane_ok else None}
    paths = {label: path_from_leg(label, legs[label], reasons[label])
             for label in PATHS}
    # Host and procedure come from the legs; a missing leg is named, not
    # filled in.
    host = {label: (legs[label] or {}).get("host") for label in PATHS}
    procedure = {label: (legs[label] or {}).get("procedure") for label in PATHS}
    model = {label: (legs[label] or {}).get("model") for label in PATHS}
    commits = sorted({(legs[label] or {}).get("source_commit") or "unknown"
                      for label in PATHS})
    receipt = {
        "schema": SCHEMA,
        "data_kind": args.data_kind,
        "generated_at": utc_now(),
        "source_commit": commits[0] if len(commits) == 1 else commits,
        "ci": {
            "workflow": os.environ.get("GITHUB_WORKFLOW"),
            "run_id": os.environ.get("GITHUB_RUN_ID"),
            "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
            "repository": os.environ.get("GITHUB_REPOSITORY"),
        },
        "host": host,
        "model": model,
        "procedure": procedure,
        "paths": paths,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")
    for label in PATHS:
        entry = paths[label]
        if entry.get("ran"):
            print(f"[assemble] {label}: decode={entry['decode_tok_s']} "
                  f"prefill={entry['prefill_tok_s']} "
                  f"default_enabled={entry['default_enabled']}")
        else:
            print(f"[assemble] {label}: did not run ({entry.get('reason')})")
    print(f"[assemble] wrote {out}")
    return EXIT_OK


# --- gate --------------------------------------------------------------------

class ReceiptError(Exception):
    def __init__(self, code: int, reason: str):
        super().__init__(reason)
        self.code = code
        self.reason = reason


def check_receipt(receipt: Any, *, allow_synthetic: bool = False) -> list[str]:
    """Validate a parsed receipt. Raises ReceiptError with the exit code and
    the reason; returns the summary lines when it passes."""
    if not isinstance(receipt, dict):
        raise ReceiptError(EXIT_MALFORMED, "receipt is not a JSON object")
    if receipt.get("schema") != SCHEMA:
        raise ReceiptError(EXIT_MALFORMED,
                           f"schema {receipt.get('schema')!r} is not {SCHEMA!r}")
    kind = receipt.get("data_kind")
    if kind not in DATA_KINDS:
        raise ReceiptError(EXIT_MALFORMED, f"data_kind {kind!r} is not one of {DATA_KINDS}")
    if kind == "synthetic_self_test" and not allow_synthetic:
        raise ReceiptError(EXIT_MALFORMED,
                           "synthetic_self_test receipt refused (not a measurement)")
    commit = receipt.get("source_commit")
    if isinstance(commit, list):
        commit_ok = all(isinstance(c, str) and c for c in commit) and bool(commit)
    else:
        commit_ok = isinstance(commit, str) and bool(commit)
    if not commit_ok:
        raise ReceiptError(EXIT_MALFORMED, "source_commit missing")

    paths = receipt.get("paths")
    if not isinstance(paths, dict):
        raise ReceiptError(EXIT_MALFORMED, "paths missing")
    summary: list[str] = []
    for label in PATHS:
        entry = paths.get(label)
        if not isinstance(entry, dict):
            raise ReceiptError(EXIT_MALFORMED, f"path {label} missing")
        if entry.get("label") != label:
            raise ReceiptError(EXIT_MALFORMED,
                               f"path {label} is labelled {entry.get('label')!r}")
        if entry.get("ran") is not True:
            raise ReceiptError(EXIT_MALFORMED,
                               f"path {label} produced no accepted measurement: "
                               f"{entry.get('reason')}")
        prov = entry.get("provenance") or ""
        if not (isinstance(prov, str) and prov.startswith("provenance:")
                and "verified=match" in prov):
            raise ReceiptError(EXIT_MALFORMED,
                               f"path {label} provenance is not verified=match: {prov!r}")
        for rate in RATES:
            value = entry.get(rate)
            if not is_rate(value):
                raise ReceiptError(EXIT_MALFORMED,
                                   f"path {label} {rate} is not a positive finite "
                                   f"number: {value!r}")
        if label == "mlx_nax" and entry.get("nax_verified") is not True:
            raise ReceiptError(EXIT_MALFORMED,
                               "path mlx_nax is not NAX-verified "
                               f"(nax_verified={entry.get('nax_verified')!r})")
        summary.append(f"{label}: decode {entry['decode_tok_s']} tok/s, "
                       f"prefill {entry['prefill_tok_s']} tok/s")

    ane = paths["ane"]
    flag = ane.get("default_enabled")
    facts = ane.get("facts")
    if flag is not True:
        basis = ane.get("default_enabled_basis") or facts or {}
        raise ReceiptError(EXIT_ANE_NOT_DEFAULT,
                           "ANE path is not flagged default-enabled "
                           f"(default_enabled={flag!r}; {basis})")
    if not isinstance(facts, dict):
        raise ReceiptError(EXIT_ANE_NOT_DEFAULT,
                           "ANE default_enabled is true without its facts")
    recomputed, basis = ane_default_enabled({
        "placed_env": facts.get("placed_env"),
        "smoke": {"ane": facts.get("ane_smoke")},
        "busy_ns_delta": facts.get("ane_busy_ns_delta"),
    })
    if not recomputed:
        raise ReceiptError(EXIT_ANE_NOT_DEFAULT,
                           "ANE default_enabled is true but its facts do not "
                           f"substantiate it: {basis}")
    summary.append("ANE path: default-enabled, substantiated (" + "; ".join(basis) + ")")
    return summary


def gate_file(path: Path, *, allow_synthetic: bool = False,
              quiet: bool = False) -> int:
    if not path.is_file():
        print(f"GATE FAIL ({EXIT_MISSING}): receipt missing: {path}",
              file=sys.stderr)
        return EXIT_MISSING
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"GATE FAIL ({EXIT_MISSING}): receipt unreadable: {exc}",
              file=sys.stderr)
        return EXIT_MISSING
    try:
        receipt = json.loads(text)
    except json.JSONDecodeError as exc:
        print(f"GATE FAIL ({EXIT_MALFORMED}): receipt is not JSON: {exc}",
              file=sys.stderr)
        return EXIT_MALFORMED
    try:
        summary = check_receipt(receipt, allow_synthetic=allow_synthetic)
    except ReceiptError as exc:
        print(f"GATE FAIL ({exc.code}): {exc.reason}", file=sys.stderr)
        return exc.code
    if not quiet:
        for line in summary:
            print("GATE " + line)
        print(f"GATE PASS ({EXIT_OK}): {path}")
    return EXIT_OK


def command_gate(args: argparse.Namespace) -> int:
    return gate_file(Path(args.receipt), allow_synthetic=args.allow_synthetic)


# --- self-test ---------------------------------------------------------------

def synthetic_leg(label: str, *, ane_facts: dict[str, Any] | None = None
                  ) -> dict[str, Any]:
    """A leg shaped exactly like `leg` writes, from invented numbers. Only
    the self-test and the tests build these; `assemble` labels the result
    `synthetic_self_test`."""
    base_row = {
        "engine": "bench_nax_decode_prefill", "ctx": 128, "rep": 0,
        "prompt_tokens": 107, "decode_tps": 1.0, "prefill_tps": 2.0,
        "prefill_s": 53.5, "generated": 128, "ids_sha256_16": "0" * 16,
        "device": "synthetic", "driver": "synthetic", "icd": "synthetic",
        "nax_prefill_dispatches": 1, "nax_decode_dispatches": 0,
        "nax_kernel_counts": {}, "nax_verified": label == "mlx_nax",
        "provenance": "provenance: synthetic verified=match",
        "loadavg_before": [0.0, 0.0, 0.0], "loadavg_after": [0.0, 0.0, 0.0],
    }
    leg: dict[str, Any] = {
        "schema": LEG_SCHEMA, "leg": label, "generated_at": "2026-01-01T00:00:00+00:00",
        "source_commit": "0" * 40, "harness_rc": 0,
        "host": {"placeholder": f"{label}-runner", "system": "Linux",
                 "release": "0.0.0-synthetic", "machine": "aarch64"},
        "model": {"label": "synthetic/model", "snapshot": "0" * 40},
        "env_knobs": {}, "procedure": {"ctx": [128], "tokens": 128, "reps": 1,
                                       "warmup_tokens": 4, "temp": 0, "seed": 0},
        "command": ["python", "scripts/bench_nax_decode_prefill.py", "<model>"],
        "provenance": "provenance: synthetic verified=match harness=unknown",
        "rows": [dict(base_row), dict(base_row, ctx=512, decode_tps=1.5,
                                         prompt_tokens=401)],
    }
    if label == "ane":
        facts = {"smoke": {"ane": "match"}, "placed_env": None,
                 "busy_ns_before": 10, "busy_ns_after": 50, "busy_ns_delta": 40,
                 "stats_path": "/sys/class/accel/accel0/device/ane_stats"}
        facts.update(ane_facts or {})
        leg["ane"] = facts
    return leg


def self_test() -> int:
    checks = 0

    def expect(ok: bool, what: str) -> None:
        nonlocal checks
        checks += 1
        if not ok:
            raise AssertionError(f"self-test: {what}")
        print(f"self-test: {what}")

    with tempfile.TemporaryDirectory(prefix="nax-ane-selftest-") as tmp:
        d = Path(tmp)
        good_nax = d / "nax.json"
        good_ane = d / "ane.json"
        good_nax.write_text(json.dumps(synthetic_leg("mlx_nax")))
        good_ane.write_text(json.dumps(synthetic_leg("ane")))
        receipt = d / "receipt.json"

        # 1. round trip: two honest synthetic legs -> gate passes (synthetic
        #    allowed), with medians and the ANE flag substantiated.
        rc = command_assemble(argparse.Namespace(
            nax=str(good_nax), ane=str(good_ane), out=str(receipt),
            data_kind="synthetic_self_test"))
        expect(rc == EXIT_OK, "assemble exit 0")
        obj = json.loads(receipt.read_text())
        expect(obj["paths"]["mlx_nax"]["decode_tok_s"] == 1.25,
               "mlx_nax decode is the median of its rows")
        expect(obj["paths"]["ane"]["default_enabled"] is True,
               "ANE flag true with all three facts")
        expect(gate_file(receipt, allow_synthetic=True, quiet=True) == EXIT_OK,
               "gate passes a complete synthetic receipt")
        expect(gate_file(receipt, quiet=True) == EXIT_MALFORMED,
               "gate refuses a synthetic receipt without --allow-synthetic")

        # 2. receipt missing / unreadable / not JSON.
        expect(gate_file(d / "absent.json", quiet=True) == EXIT_MISSING,
               "missing receipt -> 2")
        (d / "junk.json").write_text("{not json")
        expect(gate_file(d / "junk.json", quiet=True) == EXIT_MALFORMED,
               "non-JSON receipt -> 3")

        # 3. each planted structural defect -> 3.
        def planted(name: str, mutate) -> None:
            bad = json.loads(receipt.read_text())
            mutate(bad)
            p = d / f"bad-{name}.json"
            p.write_text(json.dumps(bad))
            expect(gate_file(p, allow_synthetic=True, quiet=True) == EXIT_MALFORMED,
                   f"{name} -> 3")

        planted("wrong-schema", lambda r: r.update(schema="other.v1"))
        planted("no-ane-path", lambda r: r["paths"].pop("ane"))
        planted("ane-not-run", lambda r: r["paths"]["ane"].update(
            ran=False, reason="leg artifact missing"))
        planted("decode-null", lambda r: r["paths"]["ane"].update(decode_tok_s=None))
        planted("prefill-nan", lambda r: r["paths"]["mlx_nax"].update(
            prefill_tok_s=float("nan")))
        planted("decode-bool", lambda r: r["paths"]["ane"].update(decode_tok_s=True))
        planted("decode-string", lambda r: r["paths"]["ane"].update(decode_tok_s="47"))
        planted("decode-zero", lambda r: r["paths"]["ane"].update(decode_tok_s=0))
        planted("prefill-negative", lambda r: r["paths"]["ane"].update(prefill_tok_s=-1.0))
        planted("nax-unverified", lambda r: r["paths"]["mlx_nax"].update(nax_verified=False))
        planted("provenance-unverified", lambda r: r["paths"]["mlx_nax"].update(
            provenance="provenance: x verified=mismatch"))
        planted("no-source-commit", lambda r: r.pop("source_commit"))

        # 4. ANE not default-enabled -> 4; flag true without facts -> 4.
        def expect_4(name: str, mutate) -> None:
            bad = json.loads(receipt.read_text())
            mutate(bad)
            p = d / f"bad-{name}.json"
            p.write_text(json.dumps(bad))
            expect(gate_file(p, allow_synthetic=True, quiet=True) == EXIT_ANE_NOT_DEFAULT,
                   f"{name} -> 4")

        expect_4("ane-flag-false", lambda r: r["paths"]["ane"].update(default_enabled=False))
        expect_4("ane-flag-missing", lambda r: r["paths"]["ane"].pop("default_enabled"))
        expect_4("ane-flag-true-no-facts",
                 lambda r: r["paths"]["ane"].pop("facts"))
        expect_4("ane-flag-true-placed-env-set", lambda r: r["paths"]["ane"]["facts"].update(
            placed_env="AC"))
        expect_4("ane-flag-true-smoke-absent", lambda r: r["paths"]["ane"]["facts"].update(
            ane_smoke="absent"))
        expect_4("ane-flag-true-zero-busy-delta", lambda r: r["paths"]["ane"]["facts"].update(
            ane_busy_ns_delta=0))
        expect_4("ane-flag-true-busy-delta-null", lambda r: r["paths"]["ane"]["facts"].update(
            ane_busy_ns_delta=None))

        # 5. a nonzero harness exit refuses the path even when rows exist.
        rc_leg = synthetic_leg("ane")
        rc_leg["harness_rc"] = 3
        rc_leg["harness_tail"] = ["REQUIRED NAX kernels did not appear"]
        p = d / "ane-rc3.json"
        p.write_text(json.dumps(rc_leg))
        out = d / "receipt-rc3.json"
        command_assemble(argparse.Namespace(
            nax=str(good_nax), ane=str(p), out=str(out), data_kind="hardware"))
        rc_entry = json.loads(out.read_text())["paths"]["ane"]
        expect(rc_entry["ran"] is False and "harness exit 3" in rc_entry["reason"],
               "harness rc 3 with rows -> path refused")

        # 6. the assembler derives the flag from the leg's facts, never from
        #    a stored bit.
        def leg_flag(facts: dict[str, Any]) -> bool:
            p = d / "ane-variant.json"
            p.write_text(json.dumps(synthetic_leg("ane", ane_facts=facts)))
            out = d / "receipt-variant.json"
            rc = command_assemble(argparse.Namespace(
                nax=str(good_nax), ane=str(p), out=str(out),
                data_kind="synthetic_self_test"))
            expect(rc == EXIT_OK, f"assemble variant {sorted(facts)}")
            return json.loads(out.read_text())["paths"]["ane"]["default_enabled"]

        expect(leg_flag({"busy_ns_delta": 0}) is False, "zero busy delta -> flag false")
        expect(leg_flag({"placed_env": "AC"}) is False, "opt-in placed env -> flag false")
        expect(leg_flag({"smoke": {"ane": "absent"}}) is False, "ANE absent -> flag false")
        expect(leg_flag({"smoke": {"ane": "mismatch"}}) is False, "ANE mismatch -> flag false")
        expect(leg_flag({"busy_ns_delta": None}) is False, "unmeasured busy -> flag false")

        # 7. a missing leg is written as not-run and the gate names it; no
        #    leg at all refuses to write.
        out = d / "receipt-missing-ane.json"
        rc = command_assemble(argparse.Namespace(
            nax=str(good_nax), ane=str(d / "nope.json"), out=str(out),
            data_kind="hardware"))
        expect(rc == EXIT_OK and out.is_file(), "one leg present -> receipt written")
        expect(json.loads(out.read_text())["paths"]["ane"]["ran"] is False,
               "missing leg -> ran false")
        expect(gate_file(out, quiet=True) == EXIT_MALFORMED,
               "receipt with a missing leg -> 3")
        rc = command_assemble(argparse.Namespace(
            nax=str(d / "nope.json"), ane=str(d / "nope.json"), out=str(out),
            data_kind="hardware"))
        expect(rc == EXIT_MISSING, "no leg at all -> 2, nothing written")

        # 8. a leg with a non-finite rate is refused by name; the receipt
        #    stays valid JSON and the gate fails 3 on that path.
        bad_leg = synthetic_leg("ane")
        bad_leg["rows"][0]["decode_tps"] = float("nan")
        p = d / "ane-nan.json"
        p.write_text(json.dumps(bad_leg))
        out = d / "receipt-nan.json"
        rc = command_assemble(argparse.Namespace(
            nax=str(good_nax), ane=str(p), out=str(out), data_kind="hardware"))
        ane_entry = json.loads(out.read_text())["paths"]["ane"]
        expect(rc == EXIT_OK and ane_entry["ran"] is False
               and "row 0" in ane_entry["reason"] and "decode_tps" in ane_entry["reason"],
               "NaN in a row -> path refused by row name")
        expect(gate_file(out, quiet=True) == EXIT_MALFORMED,
               "receipt with a refused row -> 3")

        # 9. model label never carries an absolute path or a home directory.
        ml = model_label("/srv/someone/hub/models--org--name/snapshots/abc", None)
        expect(ml == {"label": "org/name", "snapshot": "abc"},
               "hub cache layout -> org/name + revision")
        ml = model_label("/srv/models/qwen4-4bit", "mlx-community/Qwen4-35B-A3B-4bit")
        expect(ml == {"label": "mlx-community/Qwen4-35B-A3B-4bit", "snapshot": "qwen4-4bit"},
               "explicit label wins")
        for probe in ("/srv/someone/hub/models--org--name/snapshots/abc",
                      "/srv/models/qwen4-4bit", "org/name", "plain"):
            dumped = json.dumps(model_label(probe, None))
            expect(not any(s in dumped for s in ("/home", "/srv", "/root", "/Users")),
                   f"no absolute path in label for {probe!r}")

        # 10. the busy_ns baseline is sampled after the smoke (the smoke
        #     runs the device) and a flat counter reads as delta 0.
        calls: list[str] = []
        facts = ane_facts_open(
            smoke=lambda: (calls.append("smoke") or {"ane": "match"}),
            busy=lambda: (calls.append("busy")
                          or {"stats_path": "/x/ane_stats", "busy_ns": 5}))
        ane_facts_close(facts, busy=lambda: (
            calls.append("busy") or {"stats_path": "/x/ane_stats", "busy_ns": 5}))
        expect(calls == ["smoke", "busy", "busy"], "busy baseline sampled after the smoke")
        expect(facts["busy_ns_delta"] == 0 and facts["busy_ns_after"] == 5,
               "flat counter -> delta 0")

    print(f"self-test: {checks} checks passed")
    return EXIT_OK


def negative_controls() -> int:
    """Run the real gate CLI (a fresh process per case) over a planted
    matrix and require the documented exit code for each. The in-process
    self-test covers the logic; this covers the exit codes a job actually
    sees. One planted defect per line; a wrong code fails the run."""
    # (name, exit code the job must see, plant): a dotted path under
    # `paths` plus the value to write, or one of the named plants.
    cases: list[tuple[str, int, Any]] = [
        ("complete receipt passes", EXIT_OK, None),
        ("receipt missing -> 2", EXIT_MISSING, "MISSING"),
        ("truncated JSON -> 3", EXIT_MALFORMED, "TRUNCATE"),
        ("synthetic receipt refused without --allow-synthetic -> 3",
         EXIT_MALFORMED, "SYNTHETIC_STRICT"),
        ("decode null -> 3", EXIT_MALFORMED, ("ane.decode_tok_s", None)),
        ("prefill NaN -> 3", EXIT_MALFORMED,
         ("mlx_nax.prefill_tok_s", float("nan"))),
        ("decode is a bool -> 3", EXIT_MALFORMED, ("ane.decode_tok_s", True)),
        ("ANE path not run -> 3", EXIT_MALFORMED, "NOT_RUN"),
        ("ANE flag false -> 4", EXIT_ANE_NOT_DEFAULT,
         ("ane.default_enabled", False)),
        ("ANE flag true without facts -> 4", EXIT_ANE_NOT_DEFAULT, "NO_FACTS"),
        ("ANE flag true, busy delta zero -> 4", EXIT_ANE_NOT_DEFAULT,
         ("ane.facts.ane_busy_ns_delta", 0)),
        ("ANE flag true, placed env set -> 4", EXIT_ANE_NOT_DEFAULT,
         ("ane.facts.placed_env", "AC")),
        ("ANE flag true, smoke absent -> 4", EXIT_ANE_NOT_DEFAULT,
         ("ane.facts.ane_smoke", "absent")),
    ]

    def plant_at(bad: dict[str, Any], dotted: str, value: Any) -> None:
        node = bad["paths"]
        *parents, leaf = dotted.split(".")
        for part in parents:
            node = node[part]
        node[leaf] = value

    failures = 0
    with tempfile.TemporaryDirectory(prefix="nax-ane-negctl-") as tmp:
        d = Path(tmp)
        (d / "nax.json").write_text(json.dumps(synthetic_leg("mlx_nax")))
        (d / "ane.json").write_text(json.dumps(synthetic_leg("ane")))
        rc = main(["assemble", "--nax", str(d / "nax.json"),
                   "--ane", str(d / "ane.json"), "--out", str(d / "receipt.json"),
                   "--data-kind", "synthetic_self_test"])
        if rc != EXIT_OK:
            print("negative-controls: could not build the base receipt")
            return 1
        base = json.loads((d / "receipt.json").read_text())
        for name, want, plant in cases:
            target = d / "receipt.json"
            if plant == "MISSING":
                target.unlink(missing_ok=True)
            elif plant == "TRUNCATE":
                target.write_text('{"schema": "omarchy-mlx/')
            elif plant == "SYNTHETIC_STRICT":
                target.write_text(json.dumps(base))
            elif plant == "NO_FACTS":
                bad = json.loads(json.dumps(base))
                bad["paths"]["ane"].pop("facts")
                target.write_text(json.dumps(bad))
            elif plant == "NOT_RUN":
                bad = json.loads(json.dumps(base))
                bad["paths"]["ane"] = {"label": "ane", "ran": False,
                                       "reason": "leg artifact missing"}
                target.write_text(json.dumps(bad))
            elif isinstance(plant, tuple):
                bad = json.loads(json.dumps(base))
                plant_at(bad, plant[0], plant[1])
                target.write_text(json.dumps(bad))
            else:
                target.write_text(json.dumps(base))
            argv = [sys.executable, str(Path(__file__).resolve()), "gate",
                    "--receipt", str(target)]
            if plant != "SYNTHETIC_STRICT":
                argv.append("--allow-synthetic")
            proc = subprocess.run(argv, capture_output=True, text=True,
                                  check=False, timeout=60)
            verdict = (proc.stderr.strip().splitlines() or [""])[-1]
            ok = proc.returncode == want
            failures += 0 if ok else 1
            print(f"negative-controls: {'ok  ' if ok else 'FAIL'} "
                  f"want {want} got {proc.returncode}: {name}"
                  + (f": {verdict}" if verdict else ""))
    print(f"negative-controls: {len(cases) - failures}/{len(cases)} cases as documented")
    return EXIT_OK if failures == 0 else 1


# --- CLI ---------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--negative-controls", action="store_true",
                    help="run the real gate CLI over a planted defect matrix")
    sub = ap.add_subparsers(dest="cmd")
    leg = sub.add_parser("leg", help="run one path on a self-hosted runner")
    leg.add_argument("--path", required=True, choices=PATHS)
    leg.add_argument("--model", required=True)
    leg.add_argument("--model-label", default=None)
    leg.add_argument("--out", required=True)
    leg.add_argument("--host-placeholder", default=None)
    leg.add_argument("--ctx", type=int, nargs="+", default=[128])
    leg.add_argument("--tokens", type=int, default=128)
    leg.add_argument("--reps", type=int, default=1)
    leg.add_argument("--warmup-tokens", type=int, default=4)
    leg.add_argument("--timeout", type=int, default=1800)
    leg.add_argument("--smoke-timeout", type=int, default=150)
    asm = sub.add_parser("assemble", help="fold leg artifacts into the receipt")
    asm.add_argument("--nax", default=None)
    asm.add_argument("--ane", default=None)
    asm.add_argument("--out", required=True)
    asm.add_argument("--data-kind", default="hardware", choices=DATA_KINDS)
    gate = sub.add_parser("gate", help="validate the receipt (the job's verdict)")
    gate.add_argument("--receipt", required=True)
    gate.add_argument("--allow-synthetic", action="store_true")
    args = ap.parse_args(argv if argv is not None else sys.argv[1:])
    if args.self_test:
        return self_test()
    if args.negative_controls:
        return negative_controls()
    if args.cmd == "leg":
        return command_leg(args)
    if args.cmd == "assemble":
        return command_assemble(args)
    if args.cmd == "gate":
        return command_gate(args)
    ap.print_usage(sys.stderr)
    return EXIT_MALFORMED


if __name__ == "__main__":
    sys.exit(main())
