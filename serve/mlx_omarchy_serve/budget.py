"""Memory and disk admission for serving.

Everything here is CONSERVATIVE and labeled. The goal is to refuse a model
that does not fit before any download or load, never to trade an OOM/swap
death for a false "fits".

Two entry-level helpers sit on top of the estimate and add no math of their
own: entry_estimate() is what serve admits for a catalog entry at a context
(weights + KV + workspace, the prefill chunk its backend launches, and any
measured worker peak), and max_fitting_context() is the largest context of
that entry whose estimate fits in a byte budget (the context cap of a host;
0 when none fits).

Estimate model (per catalog entry, at an explicit context limit):

    required = weights + kv + workspace
      weights  = memory.weights_bytes  — the FULL checkpoint. MoE total
                 parameters count (35B-A3B reserves for 35B, not 3B active);
                 "active" is compute, not resident memory.
      kv       = memory.kv_bytes_per_token * context_tokens (0 when unknown)
      workspace= memory.peak_estimate_bytes overrides everything when set
                 (measured); otherwise max(WORKSPACE_FRACTION * weights,
                 WORKSPACE_MIN_BYTES) — an UNMEASURED margin for activations,
                 compile buffers, and allocator slack.
      prefill  = a caller that launches an mlx-lm prefill chunk passes its
                 step; prefill_scratch_bytes(step, context) is added to the
                 workspace floor, also under a measured peak (issue #240):
                 T x 161 KiB + T x L x heads x 8 B, +15%, measured on one
                 model. Callers that launch no chunk add nothing.
    kv unknown -> flat UNKNOWN_KV_MARGIN added, labeled in every table.

Admission: required + sum(reservation headroom) + SAFETY_RESERVE must fit
in MemAvailable.

Reservation states (two-phase): "pending" = declared, nothing materialized
(admission subtracts the full bytes); "resident" = weights materialized and
already visible as reduced MemAvailable, BUT the service's future KV and
workspace are NOT in MemAvailable until requests arrive — so a resident
reservation still subtracts its unmaterialized peak headroom:
bytes − resident_floor_bytes, where resident_floor_bytes is the verified
materialized baseline the service reports at relabel time (conservative
floor: its weights; never an RSS/GPU undercount). Without an explicit
floor the FULL bytes stay subtracted — over-reservation can only cause a
conservative false refusal, never an unsafe admission under concurrent load.

This module is a conservative budget gate, not a live admission
coordinator: it sees MemAvailable snapshots and explicit declarations, not
process tables.

Co-serving race safety: admit_and_reserve() is the shared transaction —
the fit check and the reservation write happen under ONE exclusive file
lock, so two processes cannot both admit against the same MemAvailable and
then overcommit. Every transaction-served reservation carries an owner
token (generate_owner()); a reservation held by one owner can never be
overwritten or cleared by a different one, so two processes serving the
same catalog id refuse instead of clobbering each other.
"""

from __future__ import annotations

import fcntl
import json
import mlx_omarchy_paths
import os
import shutil
import signal
import stat
import struct
import tempfile
import threading
import uuid
from array import array
from dataclasses import dataclass, replace
from pathlib import Path

GiB = 1024**3

SAFETY_RESERVE_BYTES = 2 * GiB          # keep for the OS/desktop; never budgeted to models
WORKSPACE_FRACTION = 0.25               # unmeasured; catalog peak_estimate_bytes overrides
WORKSPACE_MIN_BYTES = 1 * GiB
UNKNOWN_KV_MARGIN = 2 * GiB             # flat margin when kv_bytes_per_token is null
DEFAULT_CONTEXT_TOKENS = 4096           # when a catalog entry has no max_tokens
# Prefill scratch, additive to the generic workspace floor: the chunk the
# backend actually runs allocates before the first output token exists.
# Measured (PR #241 comment 6273955296, base M2 G14G, Qwen3-4B-Instruct-2507-4bit,
# 11 runs, step 256..2048, prompts 1024..16384): per chunk
#   scratch ~= T x 161 KiB  +  T x L x heads x 8 B
# T = tokens in the chunk, L = KV length after it; the second term is two fp32
# [heads, T, L] tensors (scores, softmax) alive at once. The fit under-reads by
# up to 8.6% at L > 7k on one build and by up to 13.5% (small L) on another
# (PR #241 comment 6279687191: Qwen3-4B-Instruct-2507-4bit at 50d4277, v0.7.33
# wheel, 8 GB base M2), hence the margin. Both sets are contributor-reported:
# they carry a wheel version but no scripts/mlx_provenance.py line, so they are
# unverified builds. They only widen a safety margin, never narrow it. Only
# this model was measured: the per-token constant and head count are its own
# (unmeasured for other models).
PREFILL_TOKEN_BYTES = 161 * 1024
PREFILL_SCORE_HEADS = 32
PREFILL_SCORE_TENSOR_BYTES = 8
# Per-model scratch constants. The Qwen3-4B defaults above are the only
# measured shape behind them; a model whose prefill allocates differently
# carries its own measured per-token bytes here (issue #2553: Inkling-2-Mini
# scratch is about 9.3 MB per chunk token, nearly independent of context,
# 12x the generic estimate — the estimator under-budgets admission and a
# chunk the budget called safe can OOM). Measured M5 Max 8f6416d0, unified
# memory, VmHWM within 1% of peak_alloc_bytes: slope 9.3 MB/token
# (T=64..2048), intercept equals the short-prompt baseline, so the generic
# score term must NOT be added on top. 9.3 MB minus the 15% margin (the
# generic constants bake their headroom into the margin, not the base) =
# 8084 KiB; the margin re-applies in prefill_scratch_bytes.
MODEL_PREFILL_TOKEN_BYTES = {
    "inkling-2-mini-4bit": 8084 * 1024,
}


def model_scratch_token_bytes(memory: dict) -> int | None:
    """The entry's measured per-chunk-token scratch, or None (issue #2553)."""
    value = memory.get("prefill_scratch_bytes_per_token")
    return int(value) if value is not None else None

# Discrete heaps hold one f32 score plane per layer until the eval ends
# (RTX 5060 Ti measured: allocator releases=0 inside a prefill eval);
# unified-memory hosts recycle mid-eval so callers pass retained_layers=0.
PREFILL_RETAINED_PLANE_BYTES = 4
PREFILL_MARGIN = 1.15
# One fp32 [heads, T, L] score tensor must fit one storage-buffer binding
# (maxStorageBufferRange 2^31-1): at T=2048, L=8192, 32 heads it is exactly
# 2 GiB and the dispatch fails with plenty of RAM free. The cap assumes up to
# 64 heads so it also holds for larger models; it only shrinks the chunk.
MAX_STORAGE_BINDING_BYTES = 2**31 - 1
PREFILL_CAP_HEADS = 64
# The 512 default stays, measured on jwm1 (13-inch M1, mlx-lm 0.31.3,
# gemma4-e4b, 8197-token prefills, two independent queue pairs, 2026-11-17):
# prefill step 256 halves the worst inter-token stall while a prefill is in
# flight (3.027 s -> 1.545 s and 3.014 s -> 1.550 s) but costs about 11
# percent decode (2.89 -> 2.55 and 2.88 -> 2.57 tok/s), against llama.cpp's
# ~5 percent decode cost for the same stall halving (report 288, darkhorse
# PR 522). Decided 2026-11-17: 256 is not shipped as the mlx default.
# Measurement note for this host: the 5 s canary's run-to-run variance across
# a pair is 10-17 pct, so a 5 pct canary band always voids here; a 20 pct
# band covers both observed spreads with margin.
DEFAULT_PREFILL_STEP_TOKENS = 512


def effective_prefill_step(step: int, context_tokens: int, rows: int = 1) -> int:
    """The chunk size the backend is told to use: never above the admitted
    context (a chunk cannot exceed the request) and never so large that one
    fp32 score tensor overflows a storage-buffer binding."""
    if context_tokens < 1:
        raise BudgetError("context must be a positive number of tokens")
    cap = MAX_STORAGE_BINDING_BYTES // (rows * context_tokens * PREFILL_CAP_HEADS * 4)
    if cap < 1:
        raise BudgetError("prefill batch exceeds one score buffer; lower prompt concurrency or context")
    return min(step, context_tokens, cap)


def entry_prefill_step(entry: dict, context_tokens: int) -> int | None:
    """Default chunk for a catalog entry, including named entries with no serve block."""
    if (entry.get("serve") or {}).get("backend", "mlx-lm") == "mlx-lm":
        return effective_prefill_step(DEFAULT_PREFILL_STEP_TOKENS, context_tokens)
    return None


def prefill_scratch_bytes(step: int, context_tokens: int,
                          retained_layers: int = 0,
                          model_id: str | None = None,
                          memory: dict | None = None) -> int:
    """Worst chunk is the last one: T tokens attending over the full context.

    retained_layers is the count of per-layer f32 score planes the device
    keeps live until the eval ends — num_hidden_layers on discrete heaps
    (unified_memory=0), 0 elsewhere.

    model_id selects a per-model scratch constant when the catalog carries
    one (issue #2553): those models replace the whole generic formula, not
    just the per-token term, because their scratch does not grow with
    context the way a score tensor does.
    """
    if step < 1 or context_tokens < 1:
        raise BudgetError("prefill step and context must be positive numbers of tokens")
    t = min(step, context_tokens)
    # Catalog field wins (issue #2553): the measured constant travels with the
    # entry, the code table is only the fallback for callers that pass a bare
    # model_id without the entry's memory block.
    per_token = model_scratch_token_bytes(memory) if memory else None
    if per_token is None:
        per_token = MODEL_PREFILL_TOKEN_BYTES.get(model_id or "")
    if per_token is not None:
        return int(t * int(per_token) * PREFILL_MARGIN)
    raw = (t * PREFILL_TOKEN_BYTES
           + t * context_tokens * PREFILL_SCORE_HEADS * PREFILL_SCORE_TENSOR_BYTES
           + retained_layers * t * context_tokens * PREFILL_SCORE_HEADS
             * PREFILL_RETAINED_PLANE_BYTES)
    return int(raw * PREFILL_MARGIN)

RESERVATIONS_FILE = "reservations.json"
# A real file holds a few entries of a few hundred bytes each; 256 KiB bounds reads and writes.
RESERVATIONS_MAX_BYTES = 256 * 1024
RESERVATION_STATES = ("pending", "resident")

# Managed pair runtime: claims travel on a private inherited pipe (fd number
# in the env, payload only on the pipe); children stop when the lifetime pipe
# closes; claim identity is pid + start time.
CLAIM_FD_ENV = "MLX_OMARCHY_CLAIM_FD"
LIFETIME_FD_ENV = "MLX_OMARCHY_PARENT_LIFETIME_FD"


class BudgetError(ValueError):
    """A budget question cannot be answered honestly (bad input/limits)."""


def default_home() -> Path:
    return mlx_omarchy_paths.default_data_home()


def parse_meminfo(text: str) -> int:
    """Extract MemAvailable in bytes. Raises BudgetError if absent."""
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key.strip() == "MemAvailable":
            try:
                kb = int(rest.split()[0])
            except (ValueError, IndexError) as exc:
                raise BudgetError(f"MemAvailable unparsable: {line!r}") from exc
            if kb <= 0:
                raise BudgetError(f"MemAvailable non-positive ({kb} kB); refusing to budget")
            return kb * 1024
    raise BudgetError("/proc/meminfo has no MemAvailable; cannot budget memory honestly")


def mem_available() -> int:
    return parse_meminfo(Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace"))


def disk_free(path: Path) -> int:
    return shutil.disk_usage(path).free


@dataclass
class Estimate:
    weights: int
    kv: int
    kv_known: bool
    workspace: int
    peak_override: bool
    total: int


def backend_context_peak_bytes(entry: dict, tokens: int) -> int | None:
    """Minimum measured worker budget at this context, before extra KV slots."""
    if tokens <= DEFAULT_CONTEXT_TOKENS:
        return None
    extension = entry.get("extension") or {}
    tiers = extension.get("backend_context_peak_bytes_by_tokens")
    if tiers is not None:
        if not isinstance(tiers, dict):
            raise BudgetError("catalog extension.backend_context_peak_bytes_by_tokens must be a dict")
        peaks = {}
        for raw, value in tiers.items():
            try:
                limit = int(raw)
            except (TypeError, ValueError, OverflowError):
                limit = 0
            if (type(raw) not in (str, int) or limit < 1 or limit in peaks
                    or type(value) is not int or value < 1):
                raise BudgetError(
                    f"invalid catalog extension.backend_context_peak_bytes_by_tokens[{raw!r}]")
            peaks[limit] = value
        for limit in sorted(peaks):
            if tokens <= limit:
                return peaks[limit]
    peak = extension.get("backend_context_peak_bytes")
    if peak is not None and (type(peak) is not int or peak < 1):
        raise BudgetError("catalog extension.backend_context_peak_bytes must be a positive int")
    return peak


def with_worker_peak(estimate: Estimate, peak: int | None) -> Estimate:
    """A worker peak can raise the workspace floor, never shrink an estimate."""
    if peak is None or peak <= estimate.total:
        return estimate
    return replace(estimate, workspace=peak - estimate.weights - estimate.kv,
                   peak_override=True, total=peak)


def entry_estimate(entry: dict, tokens: int) -> Estimate:
    """CLI and site estimate with a catalog entry's actual default backend."""
    step = entry_prefill_step(entry, tokens)
    estimate = estimate_required(entry["memory"], tokens, step, model_id=entry.get("id"))
    if step is not None:
        estimate = with_worker_peak(estimate, backend_context_peak_bytes(entry, tokens))
    return estimate


def estimate_required(memory: dict, context_tokens: int,
                      prefill_step_tokens: int | None = None,
                      model_id: str | None = None) -> Estimate:
    """prefill_step_tokens None means the caller does not launch an mlx-lm
    prefill chunk (omlx, module and pair callers) and adds no prefill scratch."""
    if prefill_step_tokens is not None and prefill_step_tokens < 1:
        raise BudgetError("prefill step size must be a positive number of tokens")
    weights = memory["weights_bytes"]
    kv_per_tok = memory.get("kv_bytes_per_token")
    peak = memory.get("peak_estimate_bytes")
    kv_known = kv_per_tok is not None
    kv = (kv_per_tok * context_tokens) if kv_known else 0
    # The chunk the backend actually runs allocates its scratch on top of
    # the generic workspace floor (issue #240): additive, never hidden by
    # a measured peak, and scaled by the step size the launcher passes.
    prefill_scratch = (prefill_scratch_bytes(prefill_step_tokens, context_tokens,
                                             model_id=model_id, memory=memory)
                       if prefill_step_tokens is not None else 0)
    if peak is not None:
        # The measurement was taken at some (unknown) context; a larger
        # requested context must not hide behind it, and the unmeasured
        # workspace floor still applies — only a measured context-specific
        # peak could justify less, and the schema does not carry one.
        workspace_floor = max(int(WORKSPACE_FRACTION * weights), WORKSPACE_MIN_BYTES) + prefill_scratch
        total = max(peak, weights + kv + workspace_floor)
        return Estimate(weights, kv, kv_known, total - weights - kv, True, total)
    workspace = max(int(WORKSPACE_FRACTION * weights), WORKSPACE_MIN_BYTES) + prefill_scratch
    if not kv_known:
        workspace += UNKNOWN_KV_MARGIN
    return Estimate(weights, kv, kv_known, workspace, False, weights + kv + workspace)


def max_fitting_context(entry: dict, max_tokens: int, available_bytes: int) -> int:
    """Largest context (<= max_tokens) whose estimate fits in available_bytes,
    or 0 when no context fits: the context cap of a host for this entry.

    Measured context tiers are honored the way entry_estimate honors them:
    a tier whose measured worker peak exceeds the budget is skipped whole,
    because within one tier no change of prefill step can make it fit.
    """
    def fits(context: int, step: int | None) -> bool:
        return estimate_required(
            entry["memory"], context, step, model_id=entry["id"]
        ).total <= available_bytes

    # At shorter contexts the binding cap can only rise. Holding this step
    # fixed gives a monotone lower bound (scratch still clips to context).
    # The outer loop's next pass then rechecks that bound at the top, with
    # the bound's own actual step, before it is returned.
    hi = max_tokens
    while hi:
        step = entry_prefill_step(entry, hi)
        if step is not None:
            peak = backend_context_peak_bytes(entry, hi)
            if peak is not None and peak > available_bytes:
                # Another tier can have a lower measured peak. Within
                # this one no change of prefill step can make it fit.
                tiers = (entry.get("extension") or {}).get("backend_context_peak_bytes_by_tokens") or {}
                hi = max([DEFAULT_CONTEXT_TOKENS] + [int(t) for t in tiers if int(t) < hi])
                continue
        if fits(hi, step):
            return hi
        lo, hi = 0, hi - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fits(mid, step):
                lo = mid
            else:
                hi = mid - 1
    return 0


def require_positive_context(requested: int) -> None:
    """Require a positive token count before estimating KV memory."""
    if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1:
        raise BudgetError(f"--context must be a positive number of tokens, got {requested!r}")


def resolve_context(context: dict, requested: int | None) -> int:
    """Explicit per-model context admission. Over the model limit is an
    error, not a silent clamp; the limit is the admission contract."""
    limit = context.get("max_tokens")
    if requested is not None:
        require_positive_context(requested)
        if limit is not None and requested > limit:
            raise BudgetError(
                f"requested context {requested} exceeds this model's limit {limit}; "
                "lower --context"
            )
        return requested
    return limit if limit is not None else DEFAULT_CONTEXT_TOKENS


def reservations_path(home: Path | None = None) -> Path:
    return (home or default_home()) / RESERVATIONS_FILE


def _load_reservations_file(path: Path) -> dict[str, dict]:
    try:
        try:
            fh = open(
                path,
                "rb",
                buffering=0,  # a buffered read would read ahead past the cap
                opener=lambda name, flags: os.open(name, flags | os.O_NONBLOCK),
            )
        except FileNotFoundError:
            return {}
        with fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise BudgetError("reservations file is not a regular file; refusing to guess")
            if st.st_size > RESERVATIONS_MAX_BYTES:
                raise BudgetError(
                    f"reservations file is {st.st_size} bytes, over the "
                    f"{RESERVATIONS_MAX_BYTES}-byte limit; refusing to guess"
                )
            raw = bytearray()
            while len(raw) <= RESERVATIONS_MAX_BYTES:  # a short read is not EOF; stop at cap + 1
                chunk = fh.read(RESERVATIONS_MAX_BYTES + 1 - len(raw))
                if chunk is None:
                    raise BudgetError("reservations file read would block; refusing to guess")
                if not chunk:
                    break
                raw += chunk
        if len(raw) > RESERVATIONS_MAX_BYTES:
            raise BudgetError(
                f"reservations file is {len(raw)} bytes, over the "
                f"{RESERVATIONS_MAX_BYTES}-byte limit; refusing to guess"
            )
        obj = json.loads(raw.decode("utf-8"))
    except BudgetError:
        raise
    except (OSError, ValueError, RecursionError) as exc:
        # ValueError covers JSONDecodeError, UnicodeDecodeError and the
        # int-digit limit; RecursionError covers deeply nested JSON.
        raise BudgetError(f"reservations file unreadable ({exc}); refusing to guess") from exc
    try:
        return _validate_reservations(obj)
    except RecursionError as exc:  # repr() of a deeply nested field
        raise BudgetError("reservations file nested too deeply; refusing to guess") from exc


def _validate_reservations(obj) -> dict[str, dict]:
    if not isinstance(obj, dict):
        raise BudgetError("reservations file must be an object of name -> reservation")
    out: dict[str, dict] = {}
    for name, val in obj.items():
        if not isinstance(val, dict) or isinstance(val.get("bytes"), bool) \
                or not isinstance(val.get("bytes"), int) or val["bytes"] <= 0:
            raise BudgetError(f"reservation {name!r}: expected positive {{bytes: int, note, state}}")
        state = val.get("state", "pending")  # legacy files were pending by definition
        if state not in RESERVATION_STATES:
            raise BudgetError(f"reservation {name!r}: unknown state {state!r}")
        floor = val.get("resident_floor_bytes")
        if floor is not None and (isinstance(floor, bool) or not isinstance(floor, int) or floor < 0):
            raise BudgetError(f"reservation {name!r}: resident_floor_bytes must be a non-negative int")
        if floor is not None and floor > val["bytes"]:
            raise BudgetError(f"reservation {name!r}: resident_floor_bytes exceeds total bytes")
        owner = val.get("owner")
        if owner is not None and not isinstance(owner, str):
            raise BudgetError(f"reservation {name!r}: owner must be a string")
        pair_id = val.get("pair_id")
        if pair_id is not None and not isinstance(pair_id, str):
            raise BudgetError(f"reservation {name!r}: pair_id must be a string")
        parent = val.get("parent")
        claimed = val.get("claimed")
        identity = val.get("identity")
        for label, ident in (("parent", parent), ("claimed", claimed),
                             ("identity", identity)):
            if ident is None:
                continue
            if (not isinstance(ident, dict)
                    or isinstance(ident.get("pid"), bool) or not isinstance(ident.get("pid"), int)
                    or ident["pid"] <= 0
                    or isinstance(ident.get("starttime"), bool)
                    or not isinstance(ident.get("starttime"), int)):
                raise BudgetError(
                    f"reservation {name!r}: {label} must be {{pid: int > 0, starttime: int}}")
        out[str(name)] = {"bytes": val["bytes"], "note": str(val.get("note", "")),
                          "state": state, "resident_floor_bytes": floor, "owner": owner,
                          "pair_id": pair_id, "parent": parent, "claimed": claimed,
                          "identity": identity}
    return out


def load_reservations(home: Path | None = None) -> dict[str, dict]:
    return _load_reservations_file(reservations_path(home))


def _contribution(r: dict) -> int:
    """Bytes a reservation holds against future admission: pending entries
    hold everything; resident entries hold only the unmaterialized peak
    headroom (weights are already inside MemAvailable)."""
    if r["state"] == "pending":
        return r["bytes"]
    floor = r.get("resident_floor_bytes")
    return r["bytes"] if floor is None else max(r["bytes"] - floor, 0)


def _held_bytes(data: dict[str, dict], *, exclude: str | None = None) -> int:
    """Bytes all reservations except `exclude` hold against a new admission.
    Every fit check uses this sum, so they agree on who counts: an entry
    whose process is provably gone holds nothing; a live, uncertain or
    unidentified holder still counts."""
    return sum(_contribution(r) for name, r in data.items()
               if name != exclude and not identity_dead(r.get("identity")))


def _transaction(mutate, home: Path | None, available_bytes: int | None = None):
    """One exclusive lock spans the read, the fit check, and the write:
    the shared atomic budget transaction. No coordinator beyond this.
    mutate receives (data, available_bytes)."""
    path = reservations_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    try:
        lock_fh = open(  # "ab": create without truncating; never follow a symlink
            lock_path,
            "ab",
            buffering=0,
            opener=lambda name, flags: os.open(
                name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600),
        )
    except OSError as exc:
        raise BudgetError(f"reservations lock unusable ({exc}); refusing to lock") from exc
    with lock_fh:
        if not stat.S_ISREG(os.fstat(lock_fh.fileno()).st_mode):
            raise BudgetError("reservations lock is not a regular file; refusing to lock")
        fcntl.flock(lock_fh, fcntl.LOCK_EX)
        data = _load_reservations_file(path)
        available = available_bytes if available_bytes is not None else mem_available()
        result = mutate(data, available)
        payload = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
        if len(payload) > RESERVATIONS_MAX_BYTES:
            raise BudgetError(
                f"reservations file would be {len(payload)} bytes, over the "
                f"{RESERVATIONS_MAX_BYTES}-byte limit; refusing to write"
            )
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return result


def _update_reservations(mutate, home: Path | None):
    """Read-modify-write under an exclusive lock, atomic replace: no torn
    files, no lost update between concurrent launcher processes."""
    return _transaction(mutate, home)


def set_reservation(name: str, byte_count: int, note: str = "",
                    home: Path | None = None, state: str = "pending",
                    resident_floor_bytes: int | None = None,
                    owner: str | None = None,
                    identity: dict | None = None) -> None:
    if not name or isinstance(byte_count, bool) or not isinstance(byte_count, int) \
            or byte_count <= 0:
        raise BudgetError("reservation needs a name and positive integer bytes")
    if state not in RESERVATION_STATES:
        raise BudgetError(f"reservation state must be one of {RESERVATION_STATES}")
    _validate_floor(byte_count, resident_floor_bytes)

    def mutate(data, _available):
        existing = data.get(name)
        if existing is not None and existing.get("owner") and existing.get("owner") != owner:
            raise BudgetError(
                f"reservation {name!r} is owned by another holder "
                f"({existing['owner']}); refusing to overwrite"
            )
        data[name] = {"bytes": byte_count, "note": note, "state": state,
                      "resident_floor_bytes": resident_floor_bytes, "owner": owner,
                      "identity": identity}

    _update_reservations(mutate, home)


def _validate_floor(total: int, floor: int | None) -> None:
    if floor is None:
        return
    if isinstance(floor, bool) or not isinstance(floor, int) or floor < 0:
        raise BudgetError("resident_floor_bytes must be a non-negative int")
    if floor > total:
        raise BudgetError("resident_floor_bytes cannot exceed the reservation total")


def set_reservation_state(name: str, state: str, home: Path | None = None,
                          resident_floor_bytes: int | None = None,
                          owner: str | None = None) -> None:
    """Two-phase: pending -> resident once the weights are materialized.
    Pass resident_floor_bytes = the verified materialized baseline (at
    least the weights); the reservation then holds only the unmaterialized
    peak headroom. Without a floor the full bytes keep counting."""
    if state not in RESERVATION_STATES:
        raise BudgetError(f"reservation state must be one of {RESERVATION_STATES}")

    def mutate(data, _available):
        if name not in data:
            raise BudgetError(f"no reservation named {name!r}")
        entry = data[name]
        if entry.get("owner") and entry["owner"] != owner:
            raise BudgetError(
                f"reservation {name!r} is owned by another holder "
                f"({entry['owner']}); refusing to relabel"
            )
        total = entry["bytes"]
        floor = resident_floor_bytes
        if floor is None:
            floor = entry.get("resident_floor_bytes")
        else:
            _validate_floor(total, floor)
        entry["state"] = state
        entry["resident_floor_bytes"] = floor

    _update_reservations(mutate, home)


def clear_reservation(name: str, home: Path | None = None,
                      owner: str | None = None) -> bool:
    def mutate(data, _available):
        entry = data.get(name)
        if entry is None:
            return False
        if (entry.get("owner") and entry["owner"] != owner
                and not identity_dead(entry.get("identity"))):
            raise BudgetError(
                f"reservation {name!r} is owned by another holder "
                f"({entry['owner']}); refusing to clear"
            )
        del data[name]
        return True

    return bool(_update_reservations(mutate, home))


def generate_owner() -> str:
    """A unique per-process owner token. Deliberately excludes hostnames:
    this repository is public."""
    return f"pid{os.getpid()}-{uuid.uuid4().hex[:12]}"


@dataclass
class Admission:
    fits: bool
    required: int
    reserved: int
    available: int
    safety: int
    headroom: int  # available - safety - reserved - required
    lines: list[str]
    owner: str | None = None


def admit(required: int, home: Path | None = None) -> Admission:
    """Fit check against MemAvailable with aggregate reservations."""
    available = mem_available()
    reserved = _held_bytes(load_reservations(home))
    headroom = available - SAFETY_RESERVE_BYTES - reserved - required
    lines = [
        f"MemAvailable:      {available / GiB:.2f} GiB",
        f"safety reserve:    {SAFETY_RESERVE_BYTES / GiB:.2f} GiB",
        f"reservations:      {reserved / GiB:.2f} GiB",
        f"model requirement: {required / GiB:.2f} GiB",
        f"headroom:          {headroom / GiB:.2f} GiB",
    ]
    return Admission(headroom >= 0, required, reserved, available, SAFETY_RESERVE_BYTES, headroom, lines)


def disk_check(need: int, path: Path) -> tuple[bool, int, str]:
    free = disk_free(path)
    return free >= need, free, str(path)


def _idle_vm_reclaim(node: Path) -> bool:
    """Ask the same GPU as the ledger. Use the conservative limit if the query fails."""
    # include/uapi/drm/asahi_drm.h: GET_PARAMS group 0 permits a short
    # reply. Its first u64 is features, including IDLE_VM_RECLAIM (bit 49).
    try:
        device = node.parent
        if (device / "driver").resolve(strict=True).name not in ("asahi", "aurora", "aurora-g16"):
            return False
        for render in (device / "drm").glob("renderD[0-9]*"):
            with (Path("/dev/dri") / render.name).open("r+b", buffering=0) as stream:
                actual = os.fstat(stream.fileno())
                if not stat.S_ISCHR(actual.st_mode):
                    continue
                number = f"{os.major(actual.st_rdev)}:{os.minor(actual.st_rdev)}"
                if (render / "dev").read_text().strip() != number:
                    continue
                features = array("Q", [0])
                request = struct.pack("=IIQQ", 0, 0, features.buffer_info()[0], features.itemsize)
                fcntl.ioctl(stream, 0x40186440, request)  # DRM_IOCTL_ASAHI_GET_PARAMS
                return bool(features[0] & (1 << 49))
    except OSError:
        pass
    return False


def gpu_client_cap(path: Path | None = None) -> int | None:
    """The tightest applicable nonzero per-client cap, if the driver exposes one.

    A zero client_limit removes the general ceiling. Without idle VM
    reclaim, the driver also charges private buffers to its unreclaimable
    ledger. Its separate limit can therefore be the only active bound.
    """
    candidates = [path] if path is not None else \
        sorted(Path("/sys/devices/platform/soc").glob("*/gpu_memory"))
    for node in candidates:
        try:
            lines = node.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            continue
        limits = {}
        for line in lines:
            key, _, raw = line.partition(" ")
            if key not in ("client_limit", "client_unreclaimable_limit"):
                continue
            if not raw.isascii() or not raw.isdecimal() or len(raw) > 20:
                continue
            value = int(raw)
            if 0 < value < 1 << 64:
                limits[key] = min(limits.get(key, value), value)
        cap = limits.get("client_limit")
        fixed = limits.get("client_unreclaimable_limit")
        if fixed is not None and (cap is None or fixed < cap) and not _idle_vm_reclaim(node):
            return fixed
        if cap is not None:
            return cap
    return None


def admit_and_reserve(
    name: str,
    byte_count: int,
    *,
    note: str = "",
    owner: str,
    home: Path | None = None,
    state: str = "pending",
    resident_floor_bytes: int | None = None,
    available_bytes: int | None = None,
    identity: dict | None = None,
    gpu_client_cap_bytes: int | None = None,
) -> Admission:
    """The shared atomic budget transaction: the fit check and the
    reservation write happen under one exclusive lock, so concurrent
    adapters cannot both admit against the same MemAvailable and
    overcommit. The reservation is owned: a reservation held by one owner
    refuses overwrite/clear/relabel by another, so two processes serving
    the same catalog id fail loudly instead of clobbering each other.

    available_bytes exists for deterministic tests; production omits it
    and the transaction reads live MemAvailable inside the lock.
    """
    if not name or isinstance(byte_count, bool) or not isinstance(byte_count, int) \
            or byte_count <= 0:
        raise BudgetError("admit_and_reserve needs a name and positive integer bytes")
    if not owner:
        raise BudgetError("admit_and_reserve needs an owner token (generate_owner())")
    if state not in RESERVATION_STATES:
        raise BudgetError(f"reservation state must be one of {RESERVATION_STATES}")
    _validate_floor(byte_count, resident_floor_bytes)

    def mutate(data, available):
        existing = data.get(name)
        if existing is not None and existing.get("owner") != owner:
            holder = existing.get("owner") or "an unowned manual reservation"
            raise BudgetError(
                f"reservation {name!r} already held ({holder}); two processes "
                "may not serve the same catalog id"
            )
        others = _held_bytes(data, exclude=name)
        headroom = available - SAFETY_RESERVE_BYTES - others - byte_count
        lines = [
            f"MemAvailable:      {available / GiB:.2f} GiB",
            f"safety reserve:    {SAFETY_RESERVE_BYTES / GiB:.2f} GiB",
            f"other reservations:{others / GiB:7.2f} GiB",
            f"this reservation:  {byte_count / GiB:.2f} GiB",
            f"headroom:          {headroom / GiB:.2f} GiB",
        ]
        if headroom < 0:
            raise BudgetError(
                "does not fit: "
                + "; ".join(lines)
                + " — refusing concurrent overcommit"
            )
        cap = gpu_client_cap_bytes if gpu_client_cap_bytes is not None \
            else gpu_client_cap()
        if cap is not None and byte_count > cap:
            raise BudgetError(
                f"does not fit: gpu per-client cap {cap / GiB:.2f} GiB < "
                f"requirement {byte_count / GiB:.2f} GiB — lower --context "
                "or use a smaller model"
            )
        data[name] = {"bytes": byte_count, "note": note, "state": state,
                      "resident_floor_bytes": resident_floor_bytes, "owner": owner,
                      "identity": identity}
        return Admission(True, byte_count, others, available,
                         SAFETY_RESERVE_BYTES, headroom, lines, owner)

    return _transaction(mutate, home, available_bytes)


# ------------------------------------------------------- managed pair runtime

def proc_identity(pid: int) -> dict | None:
    """Identity of a live process: pid plus its kernel start time, read from
    /proc/<pid>/stat (field 22). Returns None once the process is gone, so a
    recycled PID never passes for the recorded worker."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    # comm may contain spaces and parentheses: parse after the last ')'.
    after = stat[stat.rfind(")") + 1:].split()
    try:
        starttime = int(after[19])  # field 22 overall; state is field 3
    except (IndexError, ValueError):
        return None
    return {"pid": pid, "starttime": starttime}


def identity_alive(ident: dict | None) -> bool:
    """True only when a process with exactly this pid AND start time is live.
    An unreadable /proc entry is uncertain, not dead: retain."""
    if not isinstance(ident, dict):
        return False
    live = proc_identity(ident.get("pid"))
    if live is None:
        return False
    return live == ident


def identity_dead(ident: dict | None) -> bool:
    """True only when /proc/<pid> does not exist, so the process is provably
    gone (no pid reuse ambiguity). Uncertain cases (permission errors,
    malformed records) return False: an uncertain reservation still counts."""
    if not isinstance(ident, dict):
        return False
    pid = ident.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    try:
        Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return False


def _reservation_pair_records(home: Path | None, pair_id: str) -> dict[str, dict]:
    return {name: r for name, r in load_reservations(home).items()
            if r.get("pair_id") == pair_id}


def pair_records(pair_id: str, home: Path | None = None) -> dict[str, dict]:
    """All reservation records grouped under a pair id (the cleanup group)."""
    return _reservation_pair_records(home, pair_id)


def admit_and_reserve_batch(items, *, pair_id: str, home: Path | None = None,
                            available_bytes: int | None = None,
                            gpu_client_cap_bytes: int | None = None) -> list[dict]:
    """One locked transaction for a whole model pair: the COMBINED
    requirement is fit-checked against host memory, each child is fit-checked
    against the per-client GPU cap (each child runs in its own worker process
    / DRM client), then one pending record per child is written with a
    distinct owner token (which doubles as that child's claim token).
    Records share pair_id — the cleanup group; the parent never adds its own
    byte-counted reservation. Refusal writes nothing, not even the part
    that would have fit on its own."""
    items = list(items)
    if not pair_id or not isinstance(pair_id, str):
        raise BudgetError("admit_and_reserve_batch needs a pair_id")
    if not items:
        raise BudgetError("admit_and_reserve_batch needs at least one child")
    names = [name for name, _bytes, _note in items]
    if len(set(names)) != len(names) or not all(names):
        raise BudgetError("batch child names must be non-empty and unique")
    parent = proc_identity(os.getpid())
    if parent is None:
        raise BudgetError("cannot read the reserving process's own identity")
    total = 0
    for _name, byte_count, _note in items:
        if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count <= 0:
            raise BudgetError("batch reservation needs positive integer bytes")
        total += byte_count

    def mutate(data, available):
        clash = next((name for name in names if name in data), None)
        if clash is not None:
            holder = data[clash].get("owner") or "an unowned manual reservation"
            raise BudgetError(
                f"reservation {clash!r} already held ({holder}); two processes "
                "may not serve the same model")
        others = _held_bytes(data)
        headroom = available - SAFETY_RESERVE_BYTES - others - total
        lines = [
            f"MemAvailable:      {available / GiB:.2f} GiB",
            f"safety reserve:    {SAFETY_RESERVE_BYTES / GiB:.2f} GiB",
            f"other reservations:{others / GiB:7.2f} GiB",
            f"pair requirement:  {total / GiB:.2f} GiB ({len(items)} children)",
            f"headroom:          {headroom / GiB:.2f} GiB",
        ]
        if headroom < 0:
            raise BudgetError(
                "pair does not fit: " + "; ".join(lines) + " — refusing concurrent overcommit")
        cap = gpu_client_cap_bytes if gpu_client_cap_bytes is not None \
            else gpu_client_cap()
        if cap is not None:
            over = [(name, byte_count) for name, byte_count, _note in items
                    if byte_count > cap]
            if over:
                name, byte_count = max(over, key=lambda item: item[1])
                raise BudgetError(
                    f"pair does not fit: gpu per-client cap {cap / GiB:.2f} GiB < "
                    f"child {name!r} requirement {byte_count / GiB:.2f} GiB — "
                    "lower --context or use a smaller model"
                )
        out = []
        for name, byte_count, note in items:
            owner = generate_owner()
            data[name] = {"bytes": int(byte_count), "note": note, "state": "pending",
                          "resident_floor_bytes": None, "owner": owner,
                          "pair_id": pair_id, "parent": parent, "claimed": None}
            out.append({"name": name, "bytes": int(byte_count), "owner": owner,
                        "claim_token": owner, "pair_id": pair_id, "parent": parent})
        return out

    return _transaction(mutate, home, available_bytes)


def claim_reservation(name: str, claim_token: str, *, expected_bytes: int,
                      home: Path | None = None, expected_pair: str | None = None) -> dict:
    """Managed-start claim, called IN the child before any weight loads.

    Validates under the lock: the record exists and belongs to a batch; the
    token matches the record's owner; the allocation matches exactly (a claim
    never grows or shrinks what was fit-checked); and the child's real parent
    identity matches the record's creator. Binds the child's process identity
    into the record. A claim held by a verifiably EXITED child may be
    re-bound (recovery checks start identity, not PID alone); a claim held by
    a live or uncertain child is refused."""
    if not claim_token:
        raise BudgetError("claim refused: missing token")
    if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) \
            or expected_bytes <= 0:
        raise BudgetError(
            f"claim refused for {name!r}: expected_bytes must be a positive integer, "
            f"got {type(expected_bytes).__name__}")
    child_ident = proc_identity(os.getpid())
    if child_ident is None:
        raise BudgetError("claim refused: cannot read the claiming process's identity")

    def mutate(data, _available):
        entry = data.get(name)
        if entry is None:
            raise BudgetError(f"claim refused: no reservation named {name!r}")
        if entry.get("pair_id") is None:
            raise BudgetError(f"claim refused: {name!r} is not a batch (pair) reservation")
        if expected_pair is not None and entry["pair_id"] != expected_pair:
            raise BudgetError(
                f"claim refused: {name!r} belongs to pair {entry['pair_id']!r}, "
                f"not {expected_pair!r}")
        if entry.get("owner") != claim_token:
            raise BudgetError(f"claim refused for {name!r}: token mismatch")
        if expected_bytes != entry["bytes"]:
            raise BudgetError(
                f"claim refused for {name!r}: allocation {expected_bytes} != "
                f"reserved {entry['bytes']}; a claim never changes an allocation")
        parent_ident = entry.get("parent")
        live_parent = proc_identity(os.getppid())
        if parent_ident is None or live_parent is None or live_parent != parent_ident:
            raise BudgetError(
                f"claim refused for {name!r}: parent identity mismatch "
                f"(record {parent_ident}, actual {live_parent})")
        held = entry.get("claimed")
        if held is not None and held != child_ident:
            if identity_alive(held):
                raise BudgetError(
                    f"claim refused for {name!r}: live child {held} already holds it")
        entry["claimed"] = child_ident
        return {"name": name, "bytes": entry["bytes"], "pair_id": entry["pair_id"],
                "owner": entry["owner"], "claimed": child_ident}

    return _transaction(mutate, home)


def resize_reservation(name: str, byte_count: int, *, owner: str,
                       home: Path | None = None,
                       available_bytes: int | None = None,
                       gpu_client_cap_bytes: int | None = None) -> dict:
    """Atomically revise an owned reservation: the fresh fit check for the
    NEW total and the write happen under one lock. This is the only way a
    claimed allocation may change. On refusal the prior bytes stay."""
    if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count <= 0:
        raise BudgetError("resize needs positive integer bytes")

    def mutate(data, available):
        entry = data.get(name)
        if entry is None:
            raise BudgetError(f"no reservation named {name!r} to resize")
        if entry.get("owner") != owner:
            holder = entry.get("owner") or "an unowned manual reservation"
            raise BudgetError(
                f"reservation {name!r} is owned by another holder ({holder})")
        others = _held_bytes(data, exclude=name)
        headroom = available - SAFETY_RESERVE_BYTES - others - byte_count
        if headroom < 0:
            raise BudgetError(
                f"resize of {name!r} to {byte_count} bytes does not fit; "
                f"retaining the prior {entry['bytes']} bytes")
        cap = gpu_client_cap_bytes if gpu_client_cap_bytes is not None \
            else gpu_client_cap()
        if cap is not None and byte_count > cap:
            raise BudgetError(
                f"resize of {name!r} to {byte_count / GiB:.2f} GiB exceeds "
                f"gpu per-client cap {cap / GiB:.2f} GiB; "
                f"retaining the prior {entry['bytes']} bytes")
        entry["bytes"] = int(byte_count)
        return {"name": name, "bytes": int(byte_count)}

    return _transaction(mutate, home, available_bytes)


def read_claim_fd(fd: int) -> dict:
    """Read one JSON claim payload from the read end of an open pipe above
    fd 2 (parent closes its write end so EOF ends the read). Any other fd is
    refused before reading without closing it, and any malformed payload is a
    BudgetError, never a raw exception or a coerced value."""
    if isinstance(fd, bool) or not isinstance(fd, int):
        raise BudgetError(f"claim fd must be an int, got {type(fd).__name__}")
    if not _pipe_read_end(fd):
        raise BudgetError(
            "claim pipe unreadable: not the read end of an open pipe above fd 2")
    chunks = []
    while True:
        try:
            chunk = os.read(fd, 65536)
        except OSError as exc:
            raise BudgetError(f"claim pipe unreadable: {exc}") from exc
        if not chunk:
            break
        chunks.append(chunk)
        if sum(len(c) for c in chunks) > 64 * 1024:
            raise BudgetError("claim payload exceeds 64 KiB; refusing")
    try:
        payload = json.loads(b"".join(chunks).decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        # ValueError covers JSONDecodeError, UnicodeDecodeError and the
        # int-digit limit; RecursionError covers deeply nested JSON.
        raise BudgetError(f"claim payload is not valid JSON: {exc}") from exc
    required = ("name", "claim_token", "bytes")
    if not isinstance(payload, dict) or any(payload.get(k) is None for k in required):
        raise BudgetError(f"claim payload must contain {required}")
    for key in ("name", "claim_token"):
        if not isinstance(payload[key], str) or not payload[key]:
            raise BudgetError(f"claim payload field {key!r} must be a non-empty string")
    byte_count = payload["bytes"]
    if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count <= 0:
        raise BudgetError("claim payload field 'bytes' must be a positive integer")
    pair_id = payload.get("pair_id")
    if pair_id is not None and not isinstance(pair_id, str):
        raise BudgetError("claim payload field 'pair_id' must be a string or null")
    return payload


def claim_from_env(home: Path | None = None) -> dict | None:
    """Child-side managed start: when CLAIM_FD_ENV is set, read the claim
    payload from the private pipe and claim the record before anything is
    loaded. Returns None when no claim fd is present (standalone launch)."""
    raw = os.environ.get(CLAIM_FD_ENV)
    if raw is None:
        return None
    fd = _env_fd(raw)
    if fd is None:
        raise BudgetError(
            f"claim pipe unreadable: {CLAIM_FD_ENV} must be an fd number, "
            f"got {raw[:40]!r}")
    payload = read_claim_fd(fd)
    return claim_reservation(
        payload["name"], payload["claim_token"],
        expected_bytes=payload["bytes"], home=home,
        expected_pair=payload.get("pair_id"))


# os.fdopen and os.fstat take a C int; a larger fd raises a raw
# OverflowError or TypeError instead of OSError.
_MAX_FD = 2**31 - 1


def _env_fd(raw: str) -> int | None:
    # ASCII digits only (str.isdigit and int() accept other Unicode digits),
    # and at most 10 of them, so int() never meets the str-digits limit.
    return int(raw) if len(raw) <= 10 and raw.isascii() and raw.isdigit() else None


def _pipe_read_end(fd) -> bool:
    """True only for the read end of an open pipe above stdio. Stdio (0-2,
    and True, which is fd 1) is never the manager's pipe, and the lifetime
    watchdog closes the fd it watches; a non-pipe (socket, tty, regular file,
    directory), a pipe's write end, an O_PATH fd, or a FIFO opened read/write
    is refused because it may never reach EOF (a read/write FIFO holds its
    own writer, and O_PATH is unreadable)."""
    if isinstance(fd, bool) or not isinstance(fd, int) or not (2 < fd <= _MAX_FD):
        return False
    try:
        if not stat.S_ISFIFO(os.fstat(fd).st_mode):
            return False
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        return (flags & (os.O_ACCMODE | getattr(os, "O_PATH", 0))) == os.O_RDONLY
    except OSError:
        return False


def watch_parent_fd(fd: int, on_eof) -> None:
    """Child-side parent-lifetime watchdog: blocks until the inherited pipe
    closes (the manager exited or died), then invokes on_eof exactly once.
    Run this in a daemon thread; on_eof typically SIGTERMs the child's own
    pid so existing shutdown paths release the reservation. An fd that is not
    an open pipe above stdio counts as a closed pipe: on_eof runs and nothing
    is opened or closed."""
    if _pipe_read_end(fd):
        try:
            with os.fdopen(fd, "rb", closefd=True) as fh:
                while fh.read(65536):
                    pass
        except OSError:
            pass
    on_eof()


def watch_parent_from_env() -> bool:
    """Start the lifetime watchdog when LIFETIME_FD_ENV is set.
    When the pipe closes the worker SIGTERMs itself, so the manager's death
    never leaves an orphan that still holds weights. Returns False when
    LIFETIME_FD_ENV is unset (standalone launch). Any set value, including '',
    that is not an open pipe fd above stdio raises BudgetError before any
    thread starts: the manager meant to supervise this child."""
    raw = os.environ.get(LIFETIME_FD_ENV)
    if raw is None:
        return False
    fd = _env_fd(raw)
    if not _pipe_read_end(fd):
        raise BudgetError(
            f"{LIFETIME_FD_ENV} must name the read end of an open pipe above fd 2, "
            f"got {raw[:40]!r}")
    threading.Thread(
        target=watch_parent_fd,
        args=(fd, lambda: os.kill(os.getpid(), signal.SIGTERM)),
        daemon=True,
    ).start()
    return True
