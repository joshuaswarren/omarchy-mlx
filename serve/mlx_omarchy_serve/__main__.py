"""mlx-omarchy serve CLI: recommend, plan, approve, download, launch.

Exit codes: 0 ok, 1 refused (does not fit / fetch failed / user said no),
2 bad input, 3 missing environment (e.g. backend not installed).

Design invariants (do not weaken):
- Approval before any download; noninteractive runs fail closed unless
  --yes is given AND the target was named explicitly.
- The memory budget counts the full checkpoint (MoE total parameters),
  the KV at the explicit context limit, a labeled workspace margin, the
  aggregate active reservations, and a safety reserve. No fit -> refuse.
- Catalog refresh touches ONLY the public GitHub raw URL; no telemetry,
  no background timers, no automatic code or model downloads.
- trust_remote_code is never enabled anywhere.
- The mlx_lm.server path runs behind our total-context cap shim: upstream
  --max-tokens is only a per-request default, so prompt+output is enforced
  <= the admitted context at tokenization time, and the launch fails
  loudly if the mlx-lm pin bump moves the internals.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
# PAR-32: prevent OpenBLAS worker threads from spinning CPU (~9.5% on Apple
# Silicon) during token decode; callers may still override explicitly.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import re
import stat
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

from . import budget, catalog, warm_cache
from . import _mlxlm_server as cap_shim

GiB = 1024**3
DISK_SLACK_FRACTION = 0.05  # headroom over the download size for partial files

# allow_patterns declared per entry (extension.download_patterns) are the
# ONLY catalog-controlled download filter; they are validated here so a
# vetted entry can narrow a multi-variant repo to its own variant without
# any pattern able to escape the snapshot directory.
PATTERN_RE = re.compile(r"^[A-Za-z0-9 ._/*\[\]-]{1,128}\Z")


def download_patterns_for(entry: dict | None) -> list[str] | None:
    if entry is None:
        return None
    extension = entry.get("extension") or {}
    patterns = extension.get("download_patterns")
    if patterns is None:
        return None
    if not isinstance(patterns, list) or not patterns or len(patterns) > 64:
        raise budget.BudgetError(
            f"{entry.get('id', 'entry')}: extension.download_patterns must be "
            "a non-empty list (max 64) of file patterns"
        )
    for pattern in patterns:
        if (not isinstance(pattern, str) or not PATTERN_RE.match(pattern)
                or ".." in pattern):
            raise budget.BudgetError(
                f"{entry.get('id', 'entry')}: unsafe download pattern {pattern!r}"
            )
    return [str(pat) for pat in patterns]

REPO_RE = re.compile(r"^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)+\Z")

# Catalog data must never choose executable code. A module backend is only
# routed if its module name is on this audited allowlist (ships in-repo);
# extending it is a code review, not a catalog edit.
MODULE_ALLOWLIST = frozenset({
    "mlx_omarchy_laya.server",
    "mlx_omarchy_bonsai2.server",
})

# Modules that accept --managed (admission-controlled launch: the server
# must fail closed if it cannot register its reservation). Modules not
# listed here launch without the flag and are best-effort by contract.
MODULE_MANAGED = frozenset({
    "mlx_omarchy_laya.server",
    "mlx_omarchy_bonsai2.server",
})

# Catalog entries may point at an UPSTREAM RAW repo while a module backend
# needs its own CONVERTED artifact. Until a source->converted route exists
# and is tested, a raw snapshot is a hard preflight refusal naming the
# manual conversion command — never an implicit conversion download.
# Modules that accept a server-side context flag the CLI forwards
# (module_context_flag(module) -> flag name). Modules without an entry
# enforce their own internal cap.
MODULE_CONTEXT_FLAG = {
    "mlx_omarchy_bonsai2.server": "--max-context",
}

# Modules whose per-request question batch bound the CLI forwards. The
# assistant pair route passes the pair's cap (8); the standalone CLI omits
# the flag and keeps the module default.
MODULE_QUESTIONS_FLAG = {
    "mlx_omarchy_laya.server": "--max-questions",
}

MODULE_CONVERT_HINTS = {
    # mlx_omarchy_laya.server: upstream raw snapshots need conversion
    # (mlx_omarchy_laya.convert). mlx_omarchy_bonsai2.server is
    # deliberately ABSENT: Bonsai packs ARE the upstream artifact — there
    # is no conversion step, and the module's validate_artifact hook
    # (landed 61184a21) classifies packs directly.
    "mlx_omarchy_laya.server":
        "python -m mlx_omarchy_laya.convert --out <converted-dir> "
        "--from-local <snapshot-dir> [--variant typed-decisions]",
}


def module_artifact_problem(module: str, model_dir: Path) -> str | None:
    """Ask the module ecosystem whether model_dir is a usable converted
    artifact. Order: the server module's own validate_artifact hook, then
    the sibling <pkg>.convert checkpoint_state classifier (Laya contract:
    converted/raw/invalid). No hook at all -> a conservative generic
    reason, since raw bytes cannot be proven servable."""
    try:
        imported = importlib.import_module(module)
    except Exception as exc:
        return f"server module {module!r} is not importable ({exc})"
    validator = getattr(imported, "validate_artifact", None)
    if callable(validator):
        try:
            return validator(model_dir)
        except Exception as exc:
            return f"artifact validation failed: {exc}"
    convert_module_name = module.rsplit(".", 1)[0] + ".convert"
    try:
        convert_module = importlib.import_module(convert_module_name)
    except Exception:
        return (
            f"module {module!r} exposes no validate_artifact hook and no "
            f"{convert_module_name}.checkpoint_state classifier; cannot "
            "prove this directory is a converted artifact"
        )
    classifier = getattr(convert_module, "checkpoint_state", None)
    if not callable(classifier):
        return (
            f"module {module!r} exposes no artifact validator; cannot prove "
            "this directory is a converted artifact"
        )
    try:
        state, details = classifier(model_dir)
    except Exception as exc:
        return f"artifact classification failed: {exc}"
    if state == "converted":
        return None
    if state == "raw":
        command = details.get("convert_command") if isinstance(details, dict) else None
        hint = command or MODULE_CONVERT_HINTS.get(module, "convert the snapshot first")
        return f"RAW UPSTREAM SNAPSHOT (not converted): {details}. Convert first: {hint}"
    return f"invalid artifact: {details}"

MAX_WEIGHTS_GIB = 4096


def offline_requested(args) -> bool:
    return bool(getattr(args, "offline", False)) or catalog.env_offline()


def parse_weights_gib(value: str) -> int:
    try:
        gib = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--weights-gib {value!r} is not a number")
    if not math.isfinite(gib) or gib <= 0:
        raise argparse.ArgumentTypeError("--weights-gib must be positive and finite")
    if gib > MAX_WEIGHTS_GIB:
        raise argparse.ArgumentTypeError(f"--weights-gib exceeds {MAX_WEIGHTS_GIB} GiB")
    return int(gib * GiB)


def parse_port(value: str) -> int:
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--port {value!r} is not an integer")
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"--port {port} is outside 0..65535")
    return port


def warn(msg: str) -> None:
    print(f"warning: {msg}", file=sys.stderr)


def fail(msg: str, code: int) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return code


def machine_soc() -> str | None:
    try:
        raw = Path("/proc/device-tree/compatible").read_bytes()
    except OSError:
        return None
    for token in raw.split(b"\0"):
        match = re.fullmatch(rb"apple,t(\d+)", token)
        if match:
            return "t" + match.group(1).decode()
    return None


# ---------------------------------------------------------------- resolution


class Resolved:
    def __init__(self, target: str, entry: dict | None, local_path: Path | None,
                 repo: str | None, revision: str | None, named: bool | None = None):
        self.target = target
        self.entry = entry
        self.local_path = local_path
        self.repo = repo
        self.revision = revision
        self.snapshot: Path | None = None
        # named_explicitly is "the user named this target", not "a target
        # exists": the auto-pick path fills target with the chosen entry id
        # (the budget needs the id) but the user named nothing, so it must
        # stay False there (issue #2577 review: --yes + auto-pick bypassed
        # the refusal). named=None keeps the old target-based reading for
        # every pre-existing construction site.
        self._named = self.target is not None if named is None else named

    @property
    def named_explicitly(self) -> bool:
        return self._named


def backend_available(entry: dict) -> bool:
    serve = entry["serve"]
    if serve is None:
        return False
    if serve["backend"] == "omlx":
        return omlx_available()
    if serve["backend"] == "module":
        return serve["module"] in MODULE_ALLOWLIST
    return True


def auto_serve_reason(entry: dict) -> str | None:
    """Why this entry may not be AUTO-picked (manual naming is still allowed)."""
    qual = entry["qualification"]
    if not entry["recommended"]:
        return "not recommended"
    if qual["generation"]["status"] != "qualified":
        return "generation unqualified"
    if qual["http"]["status"] != "qualified":
        return "http serving unqualified"
    if qual["managed"]["status"] != "qualified":
        return "managed-route unqualified"
    if entry["serve"] is None:
        return "no serve route"
    if entry["serve"]["backend"] == "module" and entry["serve"]["module"] not in MODULE_ALLOWLIST:
        return "module not in audited allowlist"
    return None


def entry_context_tokens(entry: dict, requested: int | None) -> int | None:
    """Per-entry context for display/admission; None = requested exceeds limit."""
    limit = entry["context"]["max_tokens"]
    if requested is not None:
        if limit is not None and requested > limit:
            return None
        return requested
    return limit if limit is not None else budget.DEFAULT_CONTEXT_TOKENS


def pick_recommended(cat: dict, kind: str, context_tokens: int | None, home: Path | None,
                     *, options=None):
    """Auto-pick = curated order among entries that are recommended:true
    AND pass every other gate (generation/http/managed qualified, working
    backend, device compatible, fit memory). The first fitting entry wins.

    `recommended: false` is a quarantine: an entry with it NEVER auto-picks
    and NEVER appears in `fits`, no matter how small or well it fits. If no
    recommended entry fits, `fits` is empty and the caller prints
    "pick: none — name a target explicitly": the user's manual override is
    the only path to anything unqualified, and downloads always require
    the standing approval contract. Curated priority reflects quality and
    is preserved as the ordering within the recommended tier; the same
    ordering is the `ranked` display order the CLI table uses verbatim."""
    if context_tokens is not None:
        budget.require_positive_context(context_tokens)
    soc = machine_soc()
    ranked = sorted(
        (e for e in cat["models"] if e["kind"] == kind),
        key=lambda e: (not e["recommended"], e["priority"]),
    )
    client_cap = budget.gpu_client_cap()
    fits = []
    for entry in ranked:
        if auto_serve_reason(entry) is not None:
            continue
        if entry["capability"]["arch"] is not None and soc is not None \
                and soc not in entry["capability"]["arch"]:
            continue
        ctx = entry_context_tokens(entry, context_tokens)
        if ctx is None:
            continue
        if entry["capability"]["min_mem_gib"] is not None:
            try:
                if budget.mem_available() < entry["capability"]["min_mem_gib"] * GiB:
                    continue
            except budget.BudgetError:
                pass
        try:
            required = _candidate_bytes(entry, ctx, options)
        except budget.BudgetError:
            # Another candidate may support the requested slots and backend.
            continue
        if budget.admit(required, home, gpu_client_cap_bytes=client_cap).fits:
            fits.append(entry)
    return fits, ranked, soc


def entry_estimate(entry: dict, ctx: int) -> budget.Estimate:
    """The estimate serve would admit for this catalog entry at ctx: mlx-lm
    entries (including entries with no serve block, which backend_for serves
    through mlx-lm) launch a prefill chunk, so they carry its scratch
    (issue #240); every other backend keeps the plain estimate."""
    return budget.entry_estimate(entry, ctx)


def resolve_target(target: str | None, cat: dict) -> Resolved:
    if target is None:
        return Resolved(None, None, None, None, None)
    for entry in cat["models"]:
        if entry["id"] == target:
            return Resolved(target, entry, None, entry["repo"], entry["revision"])
    path, is_dir = Path(target), False
    try:
        path = path.expanduser()
        is_dir = stat.S_ISDIR(path.stat().st_mode)
        if is_dir:  # list and search it without lengthening the path
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))  # listing needs read permission
            try:
                os.stat(".", dir_fd=fd)  # a lookup inside it needs search permission
            finally:
                os.close(fd)
            return Resolved(target, None, path, None, None)
    except (OSError, RuntimeError, ValueError) as exc:
        # A missing path, a non-directory parent or an embedded NUL is no local directory;
        # once a directory was found, any probe error is about that directory.
        if is_dir or not isinstance(exc, (FileNotFoundError, NotADirectoryError, ValueError)):
            raise budget.BudgetError(
                f"cannot access local path {target!r} ({getattr(exc, 'strerror', None) or exc})"
            )
    if REPO_RE.match(target) and "/" in target and not target.startswith("."):
        return Resolved(target, None, None, target, None)
    raise budget.BudgetError(
        f"{target!r} is not a catalog id, an existing local directory, or an HF repo id"
    )


def quant_label(entry: dict) -> str:
    if entry["quant"] is None:
        return "unquantized"
    mode = entry["quant"]["mode"]
    if mode == "affine":
        return f"{entry['quant']['bits']}bit/g{entry['quant']['group_size']}"
    return mode


def backend_for(resolved: Resolved, server_flag: str | None) -> tuple[str, str | None]:
    entry = resolved.entry
    if server_flag is not None:
        return server_flag, (entry["serve"]["module"] if entry and entry["serve"] else None)
    if entry is not None and entry["serve"] is not None:
        backend = entry["serve"]["backend"]
        if backend == "module":
            return "module", entry["serve"]["module"]
        return backend, None
    return "mlx-lm", None


# ------------------------------------------------------------------- planning


def hf_cache_dir(*, create: bool = True) -> Path:
    # Mirror huggingface_hub's own precedence when it is importable
    # (HF_HUB_CACHE > HF_HOME/hub > default); fall back to the same
    # order manually so the disk check cannot look at the wrong volume.
    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        hub = Path(env_hub)
    else:
        try:
            from huggingface_hub import constants as hub_constants

            hub = Path(hub_constants.HF_HUB_CACHE)
        except Exception:
            home = os.environ.get("HF_HOME")
            base = Path(home) if home else Path.home() / ".cache/huggingface"
            hub = base / "hub"
    if create:
        hub.mkdir(parents=True, exist_ok=True)  # the download would create it; stat it now
    return hub


def download_need_bytes(resolved: Resolved) -> int | None:
    return disk_need_bytes(resolved)


def disk_need_bytes(resolved: Resolved) -> int | None:
    if resolved.local_path is not None:
        return None
    if resolved.entry is not None:
        size = resolved.entry["availability"]["size_bytes"]
        weights = resolved.entry["memory"]["weights_bytes"]
        base = size if size is not None else weights
    else:
        base = None
    if base is None:
        return None
    return int(base * (1 + DISK_SLACK_FRACTION))


def _worker_cost(resolved, memory, tokens, backend, *, prompt_cache_size=0,
                 prefill_step_tokens=None, decode_concurrency=1, prompt_concurrency=1):
    """Price the actual prefill step, active workers and retained slots."""
    requested_step = (budget.DEFAULT_PREFILL_STEP_TOKENS
                      if prefill_step_tokens is None else prefill_step_tokens)
    if requested_step < 1:
        raise budget.BudgetError("--prefill-step-size must be a positive number of tokens")
    if backend == "mlx-lm":
        if not 1 <= prompt_concurrency <= decode_concurrency:
            raise budget.BudgetError(
                "require 1 <= --prompt-concurrency <= --decode-concurrency")
    elif (decode_concurrency, prompt_concurrency) != (1, 1):
        raise budget.BudgetError("concurrency options apply only to the mlx-lm backend")

    step = (budget.effective_prefill_step(requested_step, tokens, prompt_concurrency)
            if backend == "mlx-lm" else None)
    estimate = budget.estimate_required(memory, tokens, step, model_id=resolved.target)
    if step is not None and resolved.entry is not None:
        estimate = budget.with_worker_peak(
            estimate, budget.backend_context_peak_bytes(resolved.entry, tokens))
    scratch = (budget.prefill_scratch_bytes(
        step, tokens, model_id=resolved.target, memory=memory) if step is not None else 0)
    retained = max(prompt_cache_size, 0) if backend == "mlx-lm" else 0
    required = (estimate.total + estimate.kv * (decode_concurrency - 1 + retained)
                + scratch * (prompt_concurrency - 1))
    if not estimate.kv_known and tokens > budget.DEFAULT_CONTEXT_TOKENS:
        raise budget.BudgetError(
            f"KV-per-token unknown for this model, so the budget cannot honestly "
            f"cover {tokens} tokens; use --context <= "
            f"{budget.DEFAULT_CONTEXT_TOKENS} or a catalog entry with KV facts"
        )
    if decode_concurrency > 1 and not estimate.kv_known:
        raise budget.BudgetError("--decode-concurrency above 1 needs KV-per-token facts")
    if prompt_cache_size > 0:
        if backend != "mlx-lm":
            raise budget.BudgetError("--prompt-cache-size applies only to the mlx-lm backend")
        if not estimate.kv_known:
            raise budget.BudgetError(
                f"--prompt-cache-size {prompt_cache_size} needs KV facts to "
                "budget the retained caches; this entry has unknown KV-per-token")
    return estimate, step, scratch, required


def _candidate_bytes(entry, ctx, args):
    if args is None:
        return entry_estimate(entry, ctx).total
    resolved = Resolved(entry["id"], entry, None, entry["repo"], entry["revision"], named=False)
    backend, _ = backend_for(resolved, getattr(args, "server", None))
    return _worker_cost(
        resolved, entry["memory"], ctx, backend,
        prompt_cache_size=getattr(args, "prompt_cache_size", 0),
        prefill_step_tokens=getattr(args, "prefill_step_size", None),
        decode_concurrency=getattr(args, "decode_concurrency", 1),
        prompt_concurrency=getattr(args, "prompt_concurrency", 1))[3]


def plan_lines(resolved: Resolved, context_tokens: int, backend: str,
               module: str | None, host: str, port: int,
               weights_override: int | None, home: Path | None,
               prompt_cache_size: int = 0,
               prefill_step_tokens: int | None = None,
               patterns: list[str] | None = None, *,
               decode_concurrency: int = 1,
               prompt_concurrency: int = 1) -> tuple[list[str], budget.Admission | None, bool]:
    lines: list[str] = []
    est = None
    admission = None
    if resolved.local_path is not None:
        if weights_override is None:
            raise budget.BudgetError(
                f"cannot budget local model {resolved.local_path} without --weights-gib "
                "(the full checkpoint size on disk; MoE counts total parameters)"
            )
        memory = {"weights_bytes": weights_override, "kv_bytes_per_token": None, "peak_estimate_bytes": None}
    elif resolved.entry is not None:
        memory = resolved.entry["memory"]
    else:
        if weights_override is None:
            raise budget.BudgetError(
                f"{resolved.repo} is not in the catalog; pass --weights-gib so the "
                "memory budget stays honest (or pick a catalog id)"
            )
        memory = {"weights_bytes": weights_override, "kv_bytes_per_token": None, "peak_estimate_bytes": None}

    def worker_cost(tokens):
        return _worker_cost(
            resolved, memory, tokens, backend, prompt_cache_size=prompt_cache_size,
            prefill_step_tokens=prefill_step_tokens, decode_concurrency=decode_concurrency,
            prompt_concurrency=prompt_concurrency)

    est, prefill_step, scratch, required = worker_cost(context_tokens)
    cache_extra = est.kv * max(prompt_cache_size, 0)
    lines.append(f"model:        {resolved.repo or resolved.local_path}")
    if resolved.revision:
        lines.append(f"revision:     {resolved.revision} (pinned)")
    lines.append(f"backend:      {backend}" + (f" module={module}" if module else ""))
    lines.append(f"bind:         {host}:{port}")
    lines.append(f"context:      {context_tokens} tokens")
    lines.append(f"weights:      {est.peak_override and '(peak override) ' or ''}{est.weights / GiB:.2f} GiB")
    active_extra = est.kv * (decode_concurrency - 1)
    if est.kv_known:
        lines.append(f"kv cache:     {(est.kv + active_extra) / GiB:.2f} GiB at "
                     f"{context_tokens} tokens x {decode_concurrency} active slots")
    else:
        lines.append(f"kv cache:     UNKNOWN -> flat {budget.UNKNOWN_KV_MARGIN / GiB:.2f} GiB margin included")
    if cache_extra:
        lines.append(f"prompt cache: +{cache_extra / GiB:.2f} GiB "
                     f"({prompt_cache_size} retained entries x KV at "
                     f"{context_tokens} tokens)")
    if patterns:
        lines.append(f"download filter: {len(patterns)} pattern(s) from the "
                     "catalog entry (whole-repo download prevented)")
    scratch_extra = scratch * (prompt_concurrency - 1)
    label = "measured peak" if est.peak_override else "workspace margin, unmeasured estimate"
    lines.append(f"margin:       {(est.workspace + scratch_extra) / GiB:.2f} GiB ({label})")
    if backend == "mlx-lm":
        lines.append(f"prefill:      {prefill_step} tokens/step x {prompt_concurrency} "
                     f"prompt slots (scratch {scratch * prompt_concurrency / (1024**2):.0f} MiB in margin)")
    disk_ok = True
    need = disk_need_bytes(resolved) if resolved.local_path is None else None
    if need is not None and resolved.snapshot is not None:
        lines.append("disk:         complete snapshot cached; no download space needed")
    elif need is not None:
        ok, free, where = budget.disk_check(need, hf_cache_dir())
        disk_ok = ok
        lines.append(f"disk:         need {need / GiB:.2f} GiB, {free / GiB:.2f} GiB free at {where}"
                     + ("" if ok else "  -> INSUFFICIENT"))
    client_cap = budget.gpu_client_cap()
    admission = budget.admit(required, home, gpu_client_cap_bytes=client_cap)
    lines.extend("mem:          " + stripped for stripped in (ln.strip() for ln in admission.lines))
    verdict = "FITS" if disk_ok else "insufficient free space for a new download"
    if not admission.fits:
        verdict = "DOES NOT FIT — refusing (no swap/OOM gambles)"
        # Shortening context can increase prefill scratch. Recompute each
        # suggestion against the same snapshot and keep the request intact.
        ceiling = admission.available - admission.safety - admission.reserved
        if client_cap is not None:
            ceiling = min(ceiling, client_cap)
        extension = (resolved.entry or {}).get("extension") or {}
        limit = extension.get("backend_context_qualified_tokens")
        if type(limit) is not int or limit <= 0:
            limit = budget.DEFAULT_CONTEXT_TOKENS
        smaller = min(context_tokens // 2, limit)
        while smaller >= catalog.MIN_CONTEXT_TOKENS:
            if worker_cost(smaller)[3] <= ceiling:
                lines.append(f"memory hint:  try --context {smaller} with the same options")
                break
            smaller //= 2
        else:
            lines.append("memory hint:  try a smaller model")
    lines.append("verdict:      " + verdict)
    return lines, admission, disk_ok


def nonempty_file(path: Path) -> bool:
    try:
        info = path.stat()  # one stat: a file swapped for a directory cannot pass
    except (OSError, ValueError):  # ValueError: a name the filesystem encoding cannot hold
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size > 0


def regular_file(path: Path) -> bool:
    try:
        info = path.stat()
    except (OSError, ValueError):  # 3.11's Path.is_file() raises for an untraversable directory
        return False
    return stat.S_ISREG(info.st_mode)


def shard_name_ok(name: str) -> bool:
    """A relative file path inside the snapshot, written in normal form:
    not empty, ".", absolute, "..", NUL, a lone surrogate, "./x", "x/" or "x/."."""
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:  # a JSON \ud800 escape decodes to one
        return False
    path = PurePosixPath(name)
    return (str(path) == name and bool(path.parts) and not path.is_absolute()
            and ".." not in path.parts and "\0" not in name)


# Cap for a snapshot's model.safetensors.index.json and config.json. Public
# 1T-parameter MoE weight maps reach about 20 MB (one entry per expert
# tensor and scale) and mixed-precision MLX configs list every layer's
# quantization (a few hundred KB); 64 MiB leaves room above both.
SNAPSHOT_JSON_MAX_BYTES = 64 << 20
SNAPSHOT_JSON_CHUNK = 64 << 10


def read_snapshot_text(path: Path) -> str:
    """UTF-8 text of a regular file of at most SNAPSHOT_JSON_MAX_BYTES.
    Symlinks are followed: a Hugging Face cache snapshot links each file
    into blobs/. A FIFO, device or oversized file raises ValueError
    instead of blocking or reading without bound."""
    cap = SNAPSHOT_JSON_MAX_BYTES
    # O_NONBLOCK: a FIFO opens without a writer and is refused below.
    with open(path, "rb", buffering=0,  # a buffered read would read ahead past the cap
              opener=lambda name, flags: os.open(name, flags | os.O_NONBLOCK)) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("not a regular file")
        if info.st_size > cap:
            raise ValueError(f"exceeds {cap} bytes")
        raw = bytearray()
        while len(raw) <= cap:  # a short read is not EOF; stop at cap + 1
            chunk = stream.read(min(SNAPSHOT_JSON_CHUNK, cap + 1 - len(raw)))
            if not chunk:
                break
            raw += chunk
    if len(raw) > cap:
        raise ValueError(f"exceeds {cap} bytes")
    return raw.decode("utf-8")


def index_shards(index: Path) -> list[str] | None:
    """Sorted shard names of a safetensors index, or None when the file is
    unreadable or is not {"weight_map": {tensor: shard}} with every shard a
    name shard_name_ok accepts."""
    try:
        obj = json.loads(read_snapshot_text(index))
    except (OSError, ValueError, RecursionError):
        return None
    weight_map = obj.get("weight_map") if isinstance(obj, dict) else None
    if not isinstance(weight_map, dict) or not all(
            isinstance(shard, str) for shard in weight_map.values()):
        return None
    shards = sorted(set(weight_map.values()))
    return shards if all(map(shard_name_ok, shards)) else None


def snapshot_gaps(path: Path, patterns: list[str] | None = None,
                  hf_layout: bool = True) -> list[str]:
    """Names of the files that make this snapshot unusable: weights (index
    shards or single file) must exist nonempty, and every declared download
    pattern must be satisfied (exact patterns: the file exists; wildcard
    patterns: at least one match). With hf_layout (the default, for
    transformers-style checkpoints) config.json and some tokenizer file must
    also be present; a pack with its own layout (Laya keeps encoder/config.json
    and tokenizer/) declares its files in patterns and passes hf_layout=False.
    A file that cannot be checked counts as a gap. Empty list means complete."""
    gaps: list[str] = []
    index = path / "model.safetensors.index.json"
    try:
        has_index = stat.S_ISREG(index.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError, ValueError):
        has_index = False
    except OSError:  # an index that cannot be checked may exist: no single-file fallback
        has_index = True
    if has_index:
        shards = index_shards(index)
        if shards is None:
            gaps.append("model.safetensors.index.json (unreadable or malformed)")
        elif not shards:
            gaps.append("model.safetensors.index.json (no shards mapped)")
        else:
            gaps.extend(shard for shard in shards if not nonempty_file(path / shard))
    elif not nonempty_file(path / "model.safetensors"):
        gaps.append("model.safetensors")
    if hf_layout and not regular_file(path / "config.json"):
        gaps.append("config.json")
    if hf_layout and not any(regular_file(path / name) for name in
                             ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")):
        gaps.append("a tokenizer file (tokenizer.json et al.)")
    if patterns:
        for pattern in patterns:
            if any(ch in pattern for ch in "*?["):
                try:
                    matched = any(path.glob(pattern))
                except OSError:  # 3.11's Path.glob() calls is_dir() on path
                    matched = False
                if not matched:
                    gaps.append(pattern)
            elif not regular_file(path / pattern):
                gaps.append(pattern)
    return gaps


def snapshot_complete(path: Path, patterns: list[str] | None = None,
                      hf_layout: bool = True) -> bool:
    return not snapshot_gaps(path, patterns, hf_layout)


def offline_snapshot_detail(resolved: Resolved, patterns: list[str] | None = None,
                            hf_layout: bool = True) -> str:
    """Human-readable cache state for an offline refusal: names the exact
    missing files when a snapshot directory exists, names an unreadable
    snapshot directory, or says none does."""
    if resolved.local_path is not None or not resolved.revision:
        return ""
    directory = (hf_cache_dir(create=False) / ("models--" + resolved.repo.replace("/", "--"))
                 / "snapshots" / resolved.revision)

    def unreadable_or_absent() -> str | None:
        try:
            with os.scandir(directory):  # the snapshot exists and can be listed and searched
                pass
            os.stat(os.path.join(directory, "."))
        except (FileNotFoundError, NotADirectoryError, ValueError):
            return (f"; the Hugging Face cache has no snapshot for revision "
                    f"{resolved.revision[:12]} of {resolved.repo}")
        except OSError as exc:  # an untraversable cache or snapshot directory
            return (f"; the Hugging Face cache snapshot for revision {resolved.revision[:12]} "
                    f"of {resolved.repo} is unreadable at {directory} ({exc.strerror or exc})")
        return None

    state = unreadable_or_absent()
    if state is not None:
        return state
    gaps = snapshot_gaps(directory, patterns, hf_layout)
    if not gaps:
        return ""
    # a directory locked or removed during the scan: report that, not missing files
    return unreadable_or_absent() or (
        f"; the cached snapshot for {resolved.repo} is missing: " + ", ".join(gaps[:8])
    )


def probe_snapshot(resolved: Resolved, patterns: list[str] | None = None,
                   hf_layout: bool = True) -> Path | None:
    """Local-only snapshot resolution. Returns a verified-complete path or
    None (missing OR partial download). Never touches the network."""
    if resolved.local_path is not None:
        return resolved.local_path
    hub = _import_huggingface_hub()
    if hub is None:
        return None  # cannot prove presence; the approval flow will say so
    try:
        path = Path(hub.snapshot_download(
            repo_id=resolved.repo,
            revision=resolved.revision,
            local_files_only=True,
            cache_dir=hf_cache_dir(),
            **({"allow_patterns": patterns} if patterns else {}),
        ))
    except Exception:  # huggingface_hub raises several types for a missing snapshot
        return None
    return path if snapshot_complete(path, patterns, hf_layout) else None


def _import_huggingface_hub():
    spec = importlib.util.find_spec("huggingface_hub")
    if spec is None:
        return None
    import huggingface_hub

    return huggingface_hub


def download_client():
    hub = _import_huggingface_hub()
    if hub is None:
        raise budget.BudgetError("huggingface_hub is not installed in this environment")
    if getattr(getattr(hub, "constants", None), "HF_HUB_OFFLINE", False) is True:
        raise budget.BudgetError("Hugging Face Hub is offline and a complete model is not on disk")
    return hub


def download_snapshot(resolved: Resolved, patterns: list[str] | None = None) -> Path:
    hub = download_client()
    return Path(
        hub.snapshot_download(repo_id=resolved.repo, revision=resolved.revision,
                              cache_dir=hf_cache_dir(),
                              **({"allow_patterns": patterns} if patterns else {}))
    )


def check_custom_code(model_dir: Path) -> None:
    config = model_dir / "config.json"
    try:
        obj = json.loads(read_snapshot_text(config))
    except (OSError, ValueError, RecursionError):
        return  # advisory only: an unreadable config.json warns about nothing
    if isinstance(obj, dict) and "auto_map" in obj:
        warn(
            f"{config} declares auto_map (custom modeling code). mlx-omarchy never "
            "enables trust_remote_code; loading this checkpoint will likely fail."
        )


def server_argv(backend: str, module: str | None, model_dir: Path, host: str,
                port: int, context_tokens: int,
                prompt_cache_size: int = 0,
                prefill_step_tokens: int | None = None,
                max_questions: int | None = None, *,
                decode_concurrency: int = 1,
                prompt_concurrency: int = 1) -> list[str]:
    if backend == "mlx-lm":
        # Upstream --max-tokens is only a per-request default (client
        # overridable, verified in the 0.31.3 wheel), so the REAL total
        # cap lives in our _mlxlm_server shim (prompt+output <= budget,
        # enforced at tokenization). The flag remains as the default for
        # clients that omit max_tokens. --trust-remote-code exists on
        # this server; it is never passed.
        argv = [sys.executable, "-m", "mlx_omarchy_serve._mlxlm_server",
                "--model", str(model_dir),
                "--host", host, "--port", str(port),
                "--max-tokens", str(min(512, context_tokens)),
                "--decode-concurrency", str(decode_concurrency),
                "--prompt-concurrency", str(prompt_concurrency),
                "--prompt-cache-size", str(prompt_cache_size),
                # Pin the chunk size the admission budget sized its
                # scratch for; without this mlx-lm defaults to 2048
                # (issue #240). A chunk larger than the admitted
                # context never runs.
                "--prefill-step-size",
                str(budget.effective_prefill_step(
                    prefill_step_tokens or budget.DEFAULT_PREFILL_STEP_TOKENS,
                    context_tokens, prompt_concurrency))]
        return argv
    if backend == "omlx":
        return [sys.executable, "-m", "omlx.server", "--model-dir", str(model_dir),
                "--host", host, "--port", str(port)]
    if backend == "module":
        if not module:
            raise budget.BudgetError("module backend needs a module name (catalog serve.module)")
        code = f"import sys; from {module} import serve_main; serve_main(sys.argv[1:])"
        argv = [sys.executable, "-c", code, "--model", str(model_dir),
                "--host", host, "--port", str(port)]
        if module in MODULE_MANAGED:
            # --managed: admission-controlled launch; the module must fail
            # closed if it cannot register its reservation.
            argv.append("--managed")
        flag = MODULE_CONTEXT_FLAG.get(module)
        if flag:
            argv += [flag, str(context_tokens)]
        if max_questions is not None:
            qflag = MODULE_QUESTIONS_FLAG.get(module)
            if not qflag:
                raise budget.BudgetError(
                    f"module {module!r} has no question-batch flag; "
                    "max_questions cannot be forwarded")
            argv += [qflag, str(int(max_questions))]
        return argv
    raise budget.BudgetError(f"unknown backend {backend!r}")


def omlx_available() -> bool:
    return importlib.util.find_spec("omlx") is not None


# --------------------------------------------------------------------- flows


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mlx-omarchy-serve",
        description="Serve a vetted local model on the Apple GPU (admission-checked, approve-first).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, with_target=True):
        p.add_argument("--offline", action="store_true",
                       help="never touch the network (catalog stays cached/bundled)")
        if with_target:
            p.add_argument("target", nargs="?",
                           help="catalog id, HF repo id (org/name), or local model directory; "
                                "default: curated recommendation")
        p.add_argument("--context", type=int, default=None,
                       help="context tokens (KV is budgeted at this); default = model limit or 4096")
        p.add_argument("--server", choices=("mlx-lm", "omlx", "module"), default=None,
                       help="serve backend; default from catalog, else mlx-lm")
        p.add_argument("--weights-gib", type=parse_weights_gib, default=None, dest="weights_gib",
                       help="explicit checkpoint size in GiB for off-catalog/local models "
                            "(positive, finite; the FULL artifact)")
        p.add_argument("--decode-concurrency", type=int, default=1,
                       help="maximum active mlx-lm requests; one KV budget per slot")
        p.add_argument("--prompt-concurrency", type=int, default=1,
                       help="maximum mlx-lm prefill rows, no more than decode concurrency")
        p.add_argument("--prompt-cache-size", type=int, default=0,
                       help="retained mlx-lm prompt caches; budgeted in addition to active slots")
        p.add_argument("--prefill-step-size", type=int, default=None, dest="prefill_step_size",
                       help="tokens per mlx-lm prefill chunk; default 512. The admission "
                            "workspace sizes prefill scratch for the step the backend "
                            "actually runs (issue #240: the 2048 mlx-lm default asked "
                            "for one 512 MiB chunk allocation on an 8 GB machine)")

    p_recommend = sub.add_parser("recommend", help="show curated fits and the pick")
    common(p_recommend, with_target=False)
    p_recommend.add_argument("--kind", default="chat", choices=catalog.KINDS)

    p_plan = sub.add_parser("plan", help="admission + disk check only; downloads nothing")
    common(p_plan)
    p_plan.add_argument("--host", default="127.0.0.1")
    p_plan.add_argument("--port", type=parse_port, default=8080)

    p_serve = sub.add_parser("serve", help="plan, require approval, download, launch foreground")
    common(p_serve)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=parse_port, default=8080)
    p_serve.add_argument("--yes", action="store_true",
                         help="noninteractive explicit opt-in; requires an explicit target")

    p_pull = sub.add_parser("pull", help="plan, require approval, download; never launch")
    common(p_pull)
    p_pull.add_argument("--host", default="127.0.0.1")
    p_pull.add_argument("--port", type=parse_port, default=8080)
    p_pull.add_argument("--yes", action="store_true",
                        help="noninteractive explicit opt-in; requires an explicit target")

    p_cat = sub.add_parser("catalog", help="catalog list/status/refresh")
    csub = p_cat.add_subparsers(dest="catalog_command", required=True)
    for name, help_text in (
        ("list", "print the catalog table with memory verdicts"),
        ("status", "which catalog is live (cache age, source)"),
        ("refresh", "force a GitHub refresh now"),
    ):
        p = csub.add_parser(name, help=help_text)
        p.add_argument("--offline", action="store_true",
                       help="never touch the network")

    p_res = sub.add_parser("reserve", help="declare resident memory another local service owns")
    p_res.add_argument("name")
    p_res.add_argument("gib", type=parse_weights_gib)
    p_res.add_argument("--note", default="")
    p_unres = sub.add_parser("unreserve", help="remove a reservation")
    p_unres.add_argument("name")

    return parser.parse_args(argv)


def cmd_recommend(args, cat, home) -> int:
    requested = args.context
    fits, ranked, soc = pick_recommended(cat, args.kind, requested, home, options=args)
    print(f"machine SoC: {soc or 'unknown'}; kind: {args.kind}; curated order "
          f"(auto-serve needs recommended + generation and http qualified + backend):")
    for entry in ranked:
        ctx = entry_context_tokens(entry, requested)
        reason = auto_serve_reason(entry)
        note = (f"context {requested} over limit {entry['context']['max_tokens']}"
                if ctx is None else reason or "")
        try:
            required = _candidate_bytes(entry, ctx or entry["context"]["max_tokens"], args)
            cost = f"{required / GiB:6.2f} GiB"
        except budget.BudgetError as exc:
            cost = "       n/a"
            note = note or str(exc)
        fits_now = entry in fits
        print(f"  {'*' if fits_now else ' '} {entry['id']:<28} {quant_label(entry):<10}"
              f" p{entry['priority']}"
              f" {'recommended' if entry['recommended'] else '           '}"
              f" {cost}"
              f" gen:{entry['qualification']['generation']['status']}"
              f" http:{entry['qualification']['http']['status']}"
              + (f"  [{note}]" if note else ""))
    if fits:
        pick = fits[0]
        print(f"pick: {pick['id']} (qualified, compatible, memory fits; other fitting "
              "variants above are servable by id)")
        return 0
    print("pick: none — no entry passes the auto-serve gate; name a target explicitly "
          "to serve something unqualified")
    return 0


def build_resolved(args, cat, home=None) -> Resolved:
    resolved = resolve_target(args.target, cat)
    if resolved.target is None and args.command in ("serve", "plan", "pull"):
        fits, ranked, _soc = pick_recommended(
            cat, "chat", args.context, home, options=args
        )
        if not fits:
            raise budget.BudgetError(
                "no auto-servable chat model (needs recommended + generation and "
                "http qualified + working backend + memory fit); name a target explicitly"
            )
        entry = fits[0]
        if sys.stdin.isatty() and len(fits) > 1:
            # Manual variant selection: every fitting quant variant is offered,
            # the curated pick is just the default. Never all of them.
            for i, candidate in enumerate(fits, 1):
                ctx = entry_context_tokens(candidate, args.context)
                required = _candidate_bytes(candidate, ctx, args)
                print(f"  {i}) {candidate['id']:<28} {quant_label(candidate):<10}"
                      f" {required / GiB:.2f} GiB")
            answer = input(f"Select variant [1-{len(fits)}] (default 1): ").strip()
            choice = int(answer) if answer.isdigit() and 1 <= int(answer) <= len(fits) else 1
            entry = fits[choice - 1]
        print(f"serving variant: {entry['id']}")
        # The budget needs the id (per-model prefill scratch, issue #2553)
        # but the user named nothing: named=False keeps approve_download's
        # "--yes requires an explicitly named target" refusal armed.
        resolved = Resolved(entry["id"], entry, None, entry["repo"], entry["revision"],
                            named=False)
    return resolved


def do_plan(args, cat, home) -> tuple[Resolved, list[str], budget.Admission | None, str, str | None]:
    resolved = build_resolved(args, cat, home)
    context = budget.resolve_context(
        resolved.entry["context"] if resolved.entry else {"max_tokens": None},
        args.context,
    )
    backend, module = backend_for(resolved, args.server)
    context = apply_vram_kv_cap(resolved, context, backend)
    if backend == "module":
        if not module:
            raise budget.BudgetError("module backend selected but no serve.module is set")
        if resolved.entry is not None and module not in MODULE_ALLOWLIST:
            raise budget.BudgetError(
                f"module {module!r} is not in the audited allowlist {sorted(MODULE_ALLOWLIST)}; "
                "catalog data must never select executable code"
            )
    if resolved.entry is not None and args.command in ("serve", "plan", "pull"):
        reason = auto_serve_reason(resolved.entry)
        if reason is not None and resolved.named_explicitly:
            warn(f"{resolved.entry['id']}: {reason}; you named it explicitly, proceeding "
                 "with an unqualified target")
    cache_size = max(int(getattr(args, "prompt_cache_size", 0) or 0), 0)
    if cache_size > 0 and backend != "mlx-lm":
        raise budget.BudgetError(
            "--prompt-cache-size applies only to the mlx-lm backend"
        )
    patterns = download_patterns_for(resolved.entry)
    # Only a cache miss needs room for a download. Reuse this local-only
    # completeness check when serving so both decisions use the same snapshot.
    if resolved.entry is not None:
        resolved.snapshot = probe_snapshot(resolved, patterns)
    lines, admission, disk_ok = plan_lines(
        resolved, context, backend, module, args.host, args.port,
        args.weights_gib if args.weights_gib else None, home,
        prompt_cache_size=cache_size,
        prefill_step_tokens=getattr(args, "prefill_step_size", None),
        patterns=patterns,
        decode_concurrency=args.decode_concurrency,
        prompt_concurrency=args.prompt_concurrency,
    )
    return resolved, lines, admission, disk_ok, backend, module, context, patterns


def apply_vram_kv_cap(resolved, context, backend) -> int:
    """Clamp the served context to the device-local KV budget (G27).

    On a discrete GPU the KV cache draws from the same VRAM heap the
    inference weights occupy. A context whose KV would overrun the
    remainder dies mid-decode with an allocation error; the cap keeps
    every admitted request inside the heap instead. Applies to the
    mlx-lm backend only (its server enforces the admitted context at
    tokenization), and only when the wheel reports both the heap and the
    card-resident weight counter — planning must keep working without a
    GPU or an mlx import, so every missing input skips the cap loudly.
    """
    if backend != "mlx-lm" or resolved.entry is None or not context:
        return context
    kv_per_tok = (resolved.entry.get("memory") or {}).get(
        "kv_bytes_per_token")
    if not kv_per_tok:
        return context
    try:
        import mlx.core as mx
        di = mx.device_info()
    except Exception:
        warn(
            "kv-budget: mlx/device_info unavailable; VRAM KV cap skipped "
            "(heap UNKNOWN)")
        return context
    heap = di.get("device_local_memory")
    weights = di.get("device_local_weight_memory")
    if not di.get("unified_memory") and heap and weights is not None:
        from .vram_kv import kv_context_cap
        cap = kv_context_cap(int(heap), int(weights), int(kv_per_tok))
        if cap is not None and cap < context:
            warn(
                f"kv-budget: clamping context {context} -> {cap} tokens to "
                f"fit the device-local KV budget "
                f"({int(heap) // (1 << 20)} MiB heap, "
                f"{int(weights) // (1 << 20)} MiB card weights)")
            return cap
    elif not di.get("unified_memory"):
        warn(
            "kv-budget: device_local_weight_memory not reported by this "
            "wheel; VRAM KV cap skipped (card weights UNKNOWN)")
    return context


def cmd_plan(args, cat, home) -> int:
    _resolved, lines, _adm, _disk, _backend, _module, _ctx, _pat = do_plan(args, cat, home)
    print("\n".join(lines))
    return 0


MLXLM_METADATA_MAX_BYTES = cap_shim.METADATA_MAX_BYTES
MLXLM_RECORD_MAX_BYTES = cap_shim.RECORD_MAX_BYTES
MLXLM_PY_MAX_BYTES = cap_shim.SERVE_COPY_MAX_BYTES
MLXLM_PATCH_RECORD_MAX_BYTES = 64 << 10
_MLXLM_PATCH_FIX = "fix: install.sh --patch-venv <this venv>"


def _is_filesystem_path_dist(dist) -> bool:
    return (
        isinstance(dist, importlib.metadata.PathDistribution)
        and isinstance(getattr(dist, "_path", None), os.PathLike)
    )


def _read_mlxlm_dist_version(dist) -> str | None:
    """Return the installed mlx-lm version without blocking or unbounded reads."""
    if _is_filesystem_path_dist(dist):
        import email.parser

        try:
            root = Path(dist._path)
            root_st = os.stat(root)
        except (OSError, TypeError, ValueError):
            return None
        if stat.S_ISDIR(root_st.st_mode):
            target = None
            for name in ("METADATA", "PKG-INFO"):
                candidate = root / name
                try:
                    os.lstat(candidate)
                except FileNotFoundError:
                    continue
                except (OSError, ValueError):
                    return None
                target = candidate
                break
            if target is None:
                return None
        else:
            target = root
        raw = bytearray()
        if not cap_shim._read_regular_bounded(
                target, MLXLM_METADATA_MAX_BYTES, raw.extend):
            return None
        try:
            text = raw.decode("utf-8")
            msg = email.parser.HeaderParser().parsestr(text)
        except (UnicodeDecodeError, ValueError, RecursionError):
            return None
        versions = msg.get_all("Version")
        if not versions or len(versions) != 1:
            return None
        version = versions[0]
    else:
        try:
            version = dist.version
        except Exception:
            return None
    if not isinstance(version, str):
        return None
    version = version.strip()
    if not version or "\n" in version or "\r" in version:
        return None
    return version


def _read_mlxlm_record_entries(
    dist,
) -> tuple[list[tuple[object, str, str | None, str | None]] | None, bool]:
    """Return (entries, error) for mlx_lm/*.py rows in dist's wheel RECORD.

    For filesystem PathDistributions, reads RECORD through
    cap_shim._read_regular_bounded() so a FIFO or oversized RECORD cannot hang
    or exhaust memory. Preserves dist.files for monkeypatched or non-filesystem
    distributions. Returns ([], False) when a valid PEP 376 RECORD contains no
    mlx_lm/*.py rows (for example an editable .pth install), and (None, True)
    when RECORD is missing, empty, unreadable, malformed, unsafe, or contains
    conflicting duplicate mlx_lm/*.py rows.
    """
    raw_entries: list[tuple[object, str, str | None, str | None]] = []
    if _is_filesystem_path_dist(dist):
        import csv
        import io

        try:
            root = Path(dist._path)
            root_st = os.stat(root)
        except (OSError, TypeError, ValueError):
            return None, True
        if not stat.S_ISDIR(root_st.st_mode):
            return None, True
        record_path = root / "RECORD"
        try:
            os.lstat(record_path)
        except (OSError, ValueError):
            return None, True
        raw = bytearray()
        if not cap_shim._read_regular_bounded(
                record_path, MLXLM_RECORD_MAX_BYTES, raw.extend):
            return None, True
        try:
            text = raw.decode("utf-8")
            rows = list(csv.reader(io.StringIO(text, newline=""), strict=True))
        except (UnicodeDecodeError, csv.Error):
            return None, True
        non_empty_rows = 0
        for row in rows:
            if not row:
                continue
            if len(row) != 3 or not row[0]:
                return None, True
            if row[2] and not (row[2].isascii() and row[2].isdigit()):
                return None, True
            non_empty_rows += 1
            raw_name = row[0]
            spec = row[1] or None
            if spec is None:
                mode, value = None, None
            else:
                m, sep, v = spec.partition("=")
                mode, value = (m, v) if sep else (spec, "")
            raw_entries.append((raw_name, raw_name, mode, value))
        if non_empty_rows == 0:
            return None, True
    else:
        try:
            files = dist.files
            if files is None:
                return None, True
            for f in files:
                raw_name = str(f)
                fhash = getattr(f, "hash", None)
                if fhash is None:
                    mode, value = None, None
                else:
                    mode = getattr(fhash, "mode", None)
                    value = getattr(fhash, "value", None)
                raw_entries.append((f, raw_name, mode, value))
        except Exception:
            return None, True
        if not raw_entries:
            return None, True

    entries: list[tuple[object, str, str | None, str | None]] = []
    seen: dict[str, tuple[str | None, str | None]] = {}
    for locator_arg, raw_name, mode, value in raw_entries:
        if "\0" in raw_name:
            return None, True
        norm = PurePosixPath(raw_name)
        parts = norm.parts
        if norm.is_absolute() or not parts or parts[0] != "mlx_lm":
            continue
        if ".." in parts:
            return None, True
        if len(parts) < 2 or not parts[-1].endswith(".py"):
            continue
        if raw_name.endswith("/") or raw_name.split("/")[-1] == ".":
            return None, True
        key = str(norm)
        spec_pair = (mode, value)
        if key in seen:
            if seen[key] != spec_pair:
                return None, True
            continue
        seen[key] = spec_pair
        entries.append((locator_arg, key, mode, value))
    return entries, False


def _read_mlxlm_patch_record(dist) -> str | None:
    """Read mlx_lm/.omarchy-serve-patches boundedly without blocking."""
    try:
        record_path = Path(dist.locate_file("mlx_lm/.omarchy-serve-patches"))
    except Exception:
        return None
    raw = bytearray()
    if not cap_shim._read_regular_bounded(
            record_path, MLXLM_PATCH_RECORD_MAX_BYTES, raw.extend):
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def mlxlm_patch_status() -> str | None:
    """One line saying whether the vendored mlx-lm serve patches are applied.

    The patches edit mlx-lm's .py files in place, so a file that still matches
    its wheel RECORD hash is unpatched. Counts the issue-#217 metric: .py files
    of the installed mlx-lm whose sha256 differs from the wheel's RECORD.
    Changed files alone do not prove a complete apply: the script edits files
    one patch at a time, so a failure part way leaves some of them changed. The
    script writes mlx_lm/.omarchy-serve-patches only after the last step, so
    "applied" needs that record for this mlx-lm version as well.
    All reads (METADATA/PKG-INFO, RECORD, mlx_lm/*.py, and the patch record)
    are non-blocking and size-bounded; unreadable, oversized, non-regular, or
    non-canonical entries fail closed to "PARTIAL or unverified".
    Returns None when mlx-lm is absent (not the serving engine's concern).
    """
    try:
        dist = importlib.metadata.distribution("mlx-lm")
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return (
            "mlx-lm serve patches: PARTIAL or unverified "
            "(installed mlx-lm distribution could not be inspected); "
            f"{_MLXLM_PATCH_FIX}"
        )
    entries, record_error = _read_mlxlm_record_entries(dist)
    if record_error:
        return (
            "mlx-lm serve patches: PARTIAL or unverified "
            "(wheel RECORD could not be read or verified); "
            f"{_MLXLM_PATCH_FIX}"
        )
    if not entries:
        return None
    total = modified = unverified = 0
    for locator_arg, _name, mode, value in entries:
        total += 1
        want = cap_shim._decode_record_sha256(value) if mode == "sha256" else None
        if want is None:
            unverified += 1
            continue
        try:
            file_path = Path(dist.locate_file(locator_arg))
        except Exception:
            unverified += 1
            continue
        hasher = hashlib.sha256()
        if not cap_shim._read_regular_bounded(
                file_path, MLXLM_PY_MAX_BYTES, hasher.update):
            unverified += 1
            continue
        if hasher.digest() != want:
            modified += 1
    if unverified:
        if modified:
            return (
                f"mlx-lm serve patches: PARTIAL or unverified ({modified} of {total} "
                f"files differ from the wheel RECORD, {unverified} of {total} could "
                f"not be verified); {_MLXLM_PATCH_FIX}"
            )
        return (
            f"mlx-lm serve patches: PARTIAL or unverified ({unverified} of {total} "
            f"files could not be verified against the wheel RECORD); {_MLXLM_PATCH_FIX}"
        )
    if modified:
        version = _read_mlxlm_dist_version(dist)
        if version is None:
            return (
                f"mlx-lm serve patches: PARTIAL or unverified ({modified} of {total} "
                "files differ from the wheel RECORD, and the installed mlx-lm version "
                f"could not be read); {_MLXLM_PATCH_FIX}"
            )
        record = _read_mlxlm_patch_record(dist)
        if record is not None and f"mlx_lm={version}" in record.split("\n")[:-1]:
            return (
                f"mlx-lm serve patches: applied ({modified} of {total} files "
                "differ from the wheel RECORD, apply completed)"
            )
        return (
            f"mlx-lm serve patches: PARTIAL or unverified ({modified} of {total} files "
            "differ from the wheel RECORD, but no completed apply is recorded for "
            f"mlx-lm {version}); {_MLXLM_PATCH_FIX}"
        )
    return (
        "mlx-lm serve patches: NOT applied (stock mlx-lm); "
        f"{_MLXLM_PATCH_FIX}"
    )


def approve_download(lines: list[str], *, interactive: bool, assume_yes: bool,
                     explicit_target: bool, input_fn=None) -> bool:
    print("\n".join(lines))
    print()
    # The invariant holds in BOTH modes: --yes means "pre-approved", and
    # pre-approval requires a named target — interactive or not.
    if assume_yes and not explicit_target:
        print("refusing: --yes requires an explicitly named target; nothing was downloaded",
              file=sys.stderr)
        return False
    if not interactive:
        if not assume_yes:
            print("refusing: noninteractive without --yes; nothing was downloaded", file=sys.stderr)
            return False
        return True
    answer = (input_fn or input)("Download this model now? Type 'yes' to proceed: ")
    return answer.strip().lower() == "yes"


def warm_cache_gate(resolved, admission, disk_ok: bool,
                    home: Path) -> tuple[bool, list[str]]:
    """Warm-cache eviction at a disk-side refusal (policy: docs/serve.md).

    All-or-nothing (a doomed download deletes nothing), LRU first, the
    target repo, every pin, and every repo a live reservation mentions
    are protected; an unreadable reservation store fails closed (evict
    nothing). Memory refusals and local-path serves never evict.
    Returns (disk_ok_after, evicted repo ids).
    """
    if disk_ok or (admission is not None and not admission.fits):
        return disk_ok, []
    if resolved is None or resolved.local_path is not None:
        return disk_ok, []
    need = disk_need_bytes(resolved)
    if need is None:
        return disk_ok, []
    protected = {resolved.repo} if resolved.repo else set()
    try:
        for res in budget.load_reservations(home).values():
            note = res.get("note") or ""
            protected.update(tok for tok in note.replace("CLI launch:", " ").split()
                             if "/" in tok)
    except budget.BudgetError:
        return disk_ok, []  # cannot see who is resident: evict nothing
    evicted = warm_cache.evict_lru(hf_cache_dir(create=False), need,
                                   warm_cache.pins_path(home), protected=protected)
    if not evicted:
        return disk_ok, []
    ok, free, where = budget.disk_check(need, hf_cache_dir(create=False))
    print(f"warm-cache eviction: removed {len(evicted)} cached model(s) "
          f"({', '.join(sorted(evicted))}); {free / GiB:.2f} GiB free now",
          file=sys.stderr)
    return ok, evicted


def cmd_serve(args, cat, home) -> int:
    (resolved, lines, admission, disk_ok, backend, module, context,
     patterns) = do_plan(args, cat, home)
    if admission is not None and not admission.fits:
        print("\n".join(lines), file=sys.stderr)
        return fail("refusing: does not fit (memory or disk); nothing was downloaded or started", 1)

    interactive = sys.stdin.isatty()
    model_dir = resolved.snapshot if resolved.entry is not None else probe_snapshot(resolved, patterns)
    if model_dir is not None and resolved.local_path is not None \
            and backend == "mlx-lm" and not snapshot_complete(model_dir, patterns):
        return fail(
            f"local model directory {model_dir} is not a complete servable "
            "artifact (weights shards, config.json, and a tokenizer file are "
            "all required)", 2)
    download = model_dir is None
    if download and offline_requested(args):
        return fail("--offline set and a complete model is not on disk; refusing to download", 1)

    if download:
        # F9: a non-catalog repo has no pinned revision, so resolve the
        # actual current commit SHA BEFORE approval and hold it fixed for
        # the download — what the user approves is exactly what fetches.
        if resolved.revision is None and resolved.repo is not None:
            hub = _import_huggingface_hub()
            sha = None
            if hub is not None:
                try:
                    sha = getattr(hub.model_info(resolved.repo), "sha", None)
                except Exception as exc:
                    return fail(f"cannot resolve the current commit of "
                                f"{resolved.repo} ({exc}); refusing an "
                                "un-pinned download", 1)
            if not sha:
                return fail(f"cannot resolve the current commit of "
                            f"{resolved.repo}; refusing an un-pinned download", 1)
            resolved.revision = str(sha)
            lines.append(f"revision:     {sha} (resolved pre-approval)")
        if resolved.entry is not None and patterns is None and download_need_bytes(resolved):
            warn(f"{resolved.entry['id']} declares no extension.download_patterns; "
                 "the WHOLE repo will download — ensure the disk budget covers it")
        if not disk_ok:
            lines.append("Approving this download may evict unpinned models from the warm cache.")
        if not approve_download(lines, interactive=interactive, assume_yes=args.yes,
                                explicit_target=resolved.named_explicitly):
            return 1
        # Another process may have finished the download or used the remaining
        # space during approval. Evict only if the user saw the warning.
        need = disk_need_bytes(resolved)
        if need is not None:
            model_dir = probe_snapshot(resolved, patterns)
        if model_dir is None and need is not None and not budget.disk_check(need, hf_cache_dir())[0]:
            if disk_ok:
                return fail("free disk space fell during approval. Retry to review the new plan", 1)
            try:
                download_client()
            except budget.BudgetError as exc:
                return fail(str(exc), 1)
            fits, _ = warm_cache_gate(resolved, admission, disk_ok, home)
            if not fits:
                pins = warm_cache.pins_path(home)
                print(f"(keep a model warm by adding its repo id to {pins})", file=sys.stderr)
                return fail("refusing: does not fit (memory or disk); nothing was downloaded or started", 1)
        if model_dir is None:
            model_dir = download_snapshot(resolved, patterns)
            if not snapshot_complete(model_dir, patterns):
                return fail("downloaded snapshot is incomplete (weights, configs, or "
                            "declared files missing); refusing to launch", 3)
            print(f"downloaded to {model_dir}")
    else:
        print("\n".join(lines))
    check_custom_code(model_dir)

    if backend == "module":
        problem = module_artifact_problem(module, model_dir)
        if problem:
            hint = MODULE_CONVERT_HINTS.get(module)
            print(f"error: {problem}", file=sys.stderr)
            if hint:
                print(f"convert the source snapshot first: {hint}", file=sys.stderr)
            return fail("module backend requires its own converted artifact; "
                        "the raw catalog/source snapshot is not servable", 2)

    if backend == "omlx":
        if not omlx_available():
            return fail("omlx is not installed (source install only; see "
                        "docs/serve.md); use --server mlx-lm", 3)
        # omlx has no verified server-side context cap: the admitted
        # context cannot be enforced, so the launch is memory-unsafe.
        return fail("omlx backend has no verified server-side context cap; "
                    "refusing to launch (memory safety cannot be enforced). "
                    "Use --server mlx-lm", 3)
    if args.command == "pull":
        # Everything serve checks before a launch has passed; stop here.
        label = resolved.entry["id"] if resolved.entry is not None else (resolved.repo or str(model_dir))
        print(f"target: {label}")
        print(f"model:  {model_dir}")
        return 0
    if host_nonlocal(args.host):
        warn(f"{args.host} is not loopback: this development server has no authentication")

    # Shared launch boundary: backends that do NOT self-manage their
    # reservation (mlx-lm) get an atomic admit+reserve for the FULL
    # requirement BEFORE the child spawns, held for the child's whole
    # lifetime (conservative: the CLI cannot prove residency, so it never
    # relabels). Module backends own their atomic reservation instead.
    #
    # Ordering (Main review): argv/env/signal handler are built FIRST;
    # admit -> spawn -> wait run inside ONE try/finally so no failure
    # between reserve and spawn can leak the reservation. Cleanup is
    # SIGTERM-safe: the handler converts the signal into SystemExit, the
    # finally terminates the child with a bounded wait (escalating to
    # kill), and the reservation is released ONLY once the child is
    # confirmed dead — otherwise it is retained (fail closed) so a future
    # admission cannot double-count the child's RAM.
    cache_size = max(args.prompt_cache_size, 0)
    argv = server_argv(backend, module, model_dir, args.host, args.port, context,
                       prompt_cache_size=cache_size,
                       prefill_step_tokens=args.prefill_step_size,
                       decode_concurrency=args.decode_concurrency,
                       prompt_concurrency=args.prompt_concurrency)
    child_env = dict(os.environ)
    if backend == "mlx-lm":
        child_env[cap_shim.LIMIT_ENV] = str(context)
        child_env[cap_shim.BOUNDED_BATCH_ENV] = str(int(args.decode_concurrency > 1 or cache_size > 0))
        trained = ((resolved.entry or {}).get("context") or {}).get("trained_tokens")
        if isinstance(trained, int):
            child_env[cap_shim.TRAINED_ENV] = str(trained)  # the trained horizon: warn-only, never a refusal
        status = mlxlm_patch_status()
        if status:
            print(status, flush=True)
    import signal
    import threading

    def _on_sigterm(signum, _frame):
        raise SystemExit(128 + signum)

    in_main_thread = threading.current_thread() is threading.main_thread()
    previous_term = signal.signal(signal.SIGTERM, _on_sigterm) if \
        in_main_thread else None
    launch_owner = None
    launch_name = None
    child = None
    try:
        if backend != "module":
            launch_owner = budget.generate_owner()
            launch_name = f"{backend}-launch-{launch_owner}"
            budget.admit_and_reserve(
                launch_name, admission.required,
                note=f"CLI launch: {resolved.repo or resolved.local_path}",
                owner=launch_owner, home=home, state="pending",
                identity=budget.proc_identity(os.getpid()))
        child = subprocess.Popen(argv, env=child_env)
        returncode = child.wait()
    except budget.BudgetError as exc:
        print("\n".join(lines), file=sys.stderr)
        return fail(f"concurrent launch refused: {exc}", 1)
    except FileNotFoundError as exc:
        return fail(f"server launch failed: {exc}", 3)
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        confirmed_dead = child is None or child.poll() is not None
        if launch_name is not None:
            if confirmed_dead:
                budget.clear_reservation(launch_name, home, owner=launch_owner)
            else:
                print(
                    f"error: launched child did not confirm termination; "
                    f"RETAINING its reservation {launch_name!r} (fail closed "
                    "until manually cleared via unreserve)", file=sys.stderr)
        if previous_term is not None:
            signal.signal(signal.SIGTERM, previous_term)
    return returncode


def host_nonlocal(host: str) -> bool:
    return host not in ("127.0.0.1", "localhost", "::1")


def cache_status(path: Path) -> tuple[str, bool]:
    """The `catalog status` cache line, and whether load_catalog() serves the cache."""
    try:
        info = path.stat()  # one stat: no is_file()/stat() race
        if not stat.S_ISREG(info.st_mode):
            return f"none at {path}", False
        # load_catalog() serves the cache only when it validates; say the same.
        catalog.validate_file(path)
    except catalog.CatalogError:  # before ValueError: CatalogError subclasses it
        note = ", invalid"
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError, ValueError):
        # removed or replaced mid-check; ValueError: a name the filesystem encoding cannot hold
        return f"none at {path}", False
    except OSError as exc:  # an untraversable directory or an unreadable file
        return f"unreadable at {path} ({exc.strerror or exc})", False
    else:
        note = ""
    age_h = (time.time() - info.st_mtime) / 3600.0
    return f"{path} ({age_h:.1f}h old{note})", not note


def cmd_catalog(args, _cat, home) -> int:
    if args.catalog_command == "list":
        cat = catalog.load_catalog(home)
        print(f"{'id':<28} {'kind':<9} {'p':<3} {'rec':<3} {'gen':<9} {'http':<9} {'GiB':>7}")
        for e in cat["models"]:
            print(f"{e['id']:<28} {e['kind']:<9} {e['priority']:<3}"
                  f" {'yes' if e['recommended'] else '-':<3}"
                  f" {e['qualification']['generation']['status']:<9}"
                  f" {e['qualification']['http']['status']:<9}"
                  f" {e['memory']['weights_bytes'] / GiB:>7.2f}")
        return 0
    if args.catalog_command == "status":
        line, cache_ok = cache_status(catalog.cache_path(home))
        print(f"cache:  {line}")
        print(f"bundled: {catalog.bundled_path()}")
        print(f"url:    {os.environ.get('MLX_OMARCHY_CATALOG_URL') or catalog.DEFAULT_CATALOG_URL}")
        print(f"live:   {'cache' if cache_ok else 'bundled fallback'}")
        return 0
    result = catalog.refresh(home=home, offline=offline_requested(args))
    print(f"catalog refresh: {result['status']} ({result['detail']})")
    return 0 if result["status"] in ("fresh", "updated", "not-modified", "skipped") else 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    home = budget.default_home()
    try:
        if args.command in ("reserve", "unreserve"):
            cat = None  # reservation bookkeeping never needs the catalog
        else:
            catalog.refresh(home=home, offline=offline_requested(args))
            cat = catalog.load_catalog(home)
        if args.command == "recommend":
            return cmd_recommend(args, cat, home)
        if args.command == "plan":
            return cmd_plan(args, cat, home)
        if args.command in ("serve", "pull"):
            return cmd_serve(args, cat, home)
        if args.command == "catalog":
            return cmd_catalog(args, cat, home)
        if args.command == "reserve":
            budget.set_reservation(args.name, args.gib, args.note, home)
            print(f"reserved {args.gib / GiB:g} GiB for {args.name}")
            return 0
        if args.command == "unreserve":
            if not budget.clear_reservation(args.name, home):
                return fail(f"no reservation named {args.name!r}", 2)
            print(f"removed reservation {args.name}")
            return 0
    except budget.BudgetError as exc:
        return fail(str(exc), 2)
    except catalog.CatalogError as exc:
        return fail(f"catalog invalid: {exc}", 3)
    return fail("unreachable", 2)


if __name__ == "__main__":
    sys.exit(main())
