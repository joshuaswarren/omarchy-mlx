"""Serve catalog: strict v1 schema, loader, and GitHub-only refresh.

The catalog is data only. It names vetted models (repo, pinned revision,
kind, quantization, memory facts, qualification state, curated priority).
Validation is closed-schema with hard size bounds; anything not in the
schema is an error, never a pass-through.

Refresh policy (user machines): fetch ONLY the public GitHub raw URL of the
catalog for this project. Conditional GET with ETag, short timeout, atomic
replace, last-known-good retained on any failure. No telemetry, no
background timer: the check runs when a serve/catalog command runs, at most
once per TTL. Offline/opt-out is honored via MLX_OMARCHY_OFFLINE=1 or
--offline. Availability/size columns are the only fields a refresh pipeline
may author; qualification, priority, and recommended change only through
manual commits of the vetted file (enforced socially here, enforced by the
maintainer-side refresher contract).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import mlx_omarchy_paths
import os
import re
import stat
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
CATALOG_MAX_BYTES = 256 * 1024
MAX_MODELS = 64
MAX_CONTEXT_TOKENS = 1_048_576
MIN_CONTEXT_TOKENS = 128

DEFAULT_CATALOG_URL = (
    "https://raw.githubusercontent.com/joshuaswarren/omarchy-mlx/main/"
    "serve/mlx_omarchy_serve/catalog.json"
)
DEFAULT_TTL_HOURS = 24.0
TTL_ENV = "MLX_OMARCHY_CATALOG_TTL_HOURS"
DEFAULT_TIMEOUT_SECONDS = 5.0
# The stored ETag goes back out as an If-None-Match header, bound to the
# cached body's SHA-256 (<etag>\n<sha256>\n). GitHub sends a 66-byte quoted
# SHA-256; anything over this cap is not an ETag file we wrote.
ETAG_MAX_BYTES = 1024
# RFC 9110 entity-tag: optional W/, then a quoted run of etagc
# (%x21 / %x23-7E / obs-text %x80-FF): no space, quote, control or DEL.
ETAG_PATTERN = re.compile(r'(?:W/)?"[\x21\x23-\x7e\x80-\xff]*"\Z')

APPROVED_CATALOG_HOSTS = frozenset({"raw.githubusercontent.com"})
APPROVED_CATALOG_PREFIX = "/joshuaswarren/omarchy-mlx/"
DEV_URL_OVERRIDE_ENV = "MLX_OMARCHY_CATALOG_ALLOW_ANY_URL"


# End anchors are \Z: `$` also matches before a trailing newline. Digit
# classes are [0-9]: str `\d` also matches non-ASCII digits such as "٢".
REPO_PATTERN = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+\Z")
REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}\Z")
ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9.-]{0,63}\Z")
DATE_PATTERN = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")

KINDS = ("chat", "base", "decisions", "embed", "other")
QUANT_BITS = (2, 3, 4, 5, 6, 8)
QUANT_MODES = ("affine", "mxfp4", "nvfp4", "mxfp8", "mixed")
FP_MODE_SHAPES = {  # mode -> (bits, group_size)
    "mxfp4": (4, 32),
    "nvfp4": (4, 16),
    "mxfp8": (8, 32),
}
ARCHES = ("t8103", "t6000", "t6001", "t6002", "t6021")
BACKENDS = ("mlx-lm", "omlx", "module")

QUAL_FIELDS = ("status", "receipt", "date")
MEM_FIELDS = ("weights_bytes", "kv_bytes_per_token", "peak_estimate_bytes")
MEM_FIELDS_SCRATCH = "prefill_scratch_bytes_per_token"

MAX_PAIRS = 8
# A pair references model IDs and the adaptive routing policy version; the
# adaptive context policy itself is code (assistant/pairs.py), never a
# byte-counted or tiered catalog constant. Qualification is the pair-level
# release gate (clean install, managed co-serving, cancellation, offline
# restart) and is NOT implied by its models' single-model receipts.
PAIR_FIELDS = ("id", "label", "chat_model", "decision_model", "priority",
               "max_questions", "routing_policy", "qualification")
# Optional per-pair first-text budget in ms. A pair without the field keeps
# the assistant's 2.0 s interactive default (assistant/pairs.py); the only
# shipped override is Quality at 6500 (owner decision 2026-10-02, the
# measured figure in receipts/2026-10-02-quality-ttft).
# Optional per-pair measured selection evidence: measured task quality and
# decode latency bound to a chip, the chat runtime backend, and the exact
# pinned revisions. Absent means unqualified for automatic selection —
# quality and latency are never inferred from weights or parameter count.
PAIR_EXTENSION_FIELDS = ("selection_evidence",)
SELECTION_EVIDENCE_FIELDS = ("arch", "backend", "chat_revision",
                             "decision_revision", "date", "quality", "latency",
                             "runtime")
# The exact runtime the measurements are bound to: same RECORD-hash identity
# the voice qualification uses for the mlx.core extension + loaded libmlx.so.
RUNTIME_IDENTITY_FIELDS = ("mlx_version", "extension_sha256", "libmlx_sha256")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}\Z")


class CatalogError(ValueError):
    """Catalog data violates the v1 schema or its bounds."""


def default_home() -> Path:
    return mlx_omarchy_paths.default_data_home()


def env_offline() -> bool:
    return os.environ.get("MLX_OMARCHY_OFFLINE", "") not in ("", "0", "false")


def cache_path(home: Path | None = None) -> Path:
    return (home or default_home()) / "cache" / "recommended-catalog.json"


def bundled_path() -> Path:
    return Path(__file__).with_name("catalog.json")


def _fail(msg: str) -> None:
    raise CatalogError(msg)


def _check_str(value, field: str, cap: int, pattern: re.Pattern | None = None) -> None:
    if not isinstance(value, str) or not value:
        _fail(f"{field}: expected non-empty string")
    if len(value) > cap:
        _fail(f"{field}: longer than {cap} chars")
    if pattern is not None and pattern.match(value) is None:
        _fail(f"{field}: does not match required format")


def _check_int(value, field: str, lo: int, hi: int) -> None:
    # bool is an int subclass; reject it explicitly.
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        _fail(f"{field}: expected int in [{lo}, {hi}]")


def _check_keys(obj, expected: tuple, where: str, optional: tuple = ()) -> None:
    if not isinstance(obj, dict):
        _fail(f"{where}: expected object")
    extra = sorted(set(obj) - set(expected) - set(optional))
    missing = sorted(set(expected) - set(obj))
    if extra:
        _fail(f"{where}: unknown key(s) {extra}")
    if missing:
        _fail(f"{where}: missing key(s) {missing}")


def _check_qualification(group: str, obj) -> None:
    _check_keys(obj, QUAL_FIELDS, f"qualification.{group}")
    if obj["status"] not in ("qualified", "untested"):
        _fail(f"qualification.{group}.status: unknown status {obj['status']!r}")
    if obj["status"] == "qualified":
        _check_str(obj["receipt"], f"qualification.{group}.receipt", 128)
        _check_str(obj["date"], f"qualification.{group}.date", 10, DATE_PATTERN)
    else:
        for f in ("receipt", "date"):
            if obj[f] is not None:
                _fail(f"qualification.{group}.{f}: must be null unless status is qualified")


def _check_positive_number(value, field: str) -> None:
    # json.loads accepts NaN and Infinity; NaN fails every comparison, so bound both sides.
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not 0 < value < math.inf:
        _fail(f"{field}: expected finite number > 0")


def _check_selection_evidence(where: str, evidence) -> None:
    """Shape validation only. Whether the evidence still matches the loaded
    models' pins and this machine's chip is a selection-time check."""
    _check_keys(evidence, SELECTION_EVIDENCE_FIELDS, where)
    arch = evidence["arch"]
    if not isinstance(arch, list) or not arch or not all(a in ARCHES for a in arch):
        _fail(f"{where}.arch: entries must be from {ARCHES}")
    if evidence["backend"] not in BACKENDS:
        _fail(f"{where}.backend: unknown backend {evidence['backend']!r}")
    _check_str(evidence["chat_revision"], f"{where}.chat_revision", 40,
               REVISION_PATTERN)
    _check_str(evidence["decision_revision"], f"{where}.decision_revision", 40,
               REVISION_PATTERN)
    _check_str(evidence["date"], f"{where}.date", 10, DATE_PATTERN)
    quality = evidence["quality"]
    _check_keys(quality, ("task", "score", "receipt"), f"{where}.quality")
    _check_str(quality["task"], f"{where}.quality.task", 64)
    _check_str(quality["receipt"], f"{where}.quality.receipt", 128)
    if isinstance(quality["score"], bool) \
            or not isinstance(quality["score"], (int, float)) \
            or not 0 < quality["score"] <= 1:
        _fail(f"{where}.quality.score: expected number in (0, 1]")
    latency = evidence["latency"]
    _check_keys(latency, ("decode_tokens_per_sec", "target_tokens_per_sec",
                          "first_visible_p95_ms", "receipt"), f"{where}.latency")
    _check_str(latency["receipt"], f"{where}.latency.receipt", 128)
    _check_positive_number(latency["decode_tokens_per_sec"],
                           f"{where}.latency.decode_tokens_per_sec")
    _check_positive_number(latency["target_tokens_per_sec"],
                           f"{where}.latency.target_tokens_per_sec")
    _check_positive_number(latency["first_visible_p95_ms"],
                           f"{where}.latency.first_visible_p95_ms")
    runtime = evidence["runtime"]
    _check_keys(runtime, RUNTIME_IDENTITY_FIELDS, f"{where}.runtime")
    _check_str(runtime["mlx_version"], f"{where}.runtime.mlx_version", 64)
    for field in ("extension_sha256", "libmlx_sha256"):
        _check_str(runtime[field], f"{where}.runtime.{field}", 64,
                   SHA256_PATTERN)


def budget_ids() -> frozenset:
    """The model ids budget.py carries per-model scratch constants for."""
    from mlx_omarchy_serve.budget import MODEL_PREFILL_TOKEN_BYTES
    return frozenset(MODEL_PREFILL_TOKEN_BYTES)


def validate_catalog(obj) -> None:
    """Validate a parsed catalog object against schema v1. Raises CatalogError."""
    _check_keys(obj, ("version", "generated_at", "source", "models"), "catalog",
                optional=("pairs",))
    if isinstance(obj["version"], bool) or obj["version"] != SCHEMA_VERSION:
        _fail(f"catalog.version: expected {SCHEMA_VERSION}, got {obj['version']!r}")
    _check_str(obj["source"], "catalog.source", 256)
    if not obj["source"].startswith("https://"):
        _fail("catalog.source: must be an https URL")
    _check_iso(obj["generated_at"], "catalog.generated_at")

    models = obj["models"]
    if not isinstance(models, list) or not 1 <= len(models) <= MAX_MODELS:
        _fail(f"catalog.models: expected 1..{MAX_MODELS} entries")

    seen_ids: set[str] = set()
    seen_priorities: dict[str, set[int]] = {}
    for i, entry in enumerate(models):
        where = f"models[{i}]"
        _check_keys(
            entry,
            (
                "id", "repo", "revision", "kind", "license", "family", "priority",
                "quant", "memory", "context", "capability", "qualification",
                "recommended", "serve", "availability",
            ),
            where,
            optional=("extension",),
        )
        _check_str(entry["id"], f"{where}.id", 64, ID_PATTERN)
        if entry["id"] in seen_ids:
            _fail(f"{where}.id: duplicate id {entry['id']!r}")
        seen_ids.add(entry["id"])
        _check_str(entry["repo"], f"{where}.repo", 128, REPO_PATTERN)
        _check_str(entry["revision"], f"{where}.revision", 40, REVISION_PATTERN)
        if entry["kind"] not in KINDS:
            _fail(f"{where}.kind: unknown kind {entry['kind']!r}")
        if entry["license"] is not None:
            _check_str(entry["license"], f"{where}.license", 32)
        if entry["family"] is not None:
            _check_str(entry["family"], f"{where}.family", 64)
        _check_int(entry["priority"], f"{where}.priority", 1, 999)
        if entry["priority"] in seen_priorities.setdefault(entry["kind"], set()):
            _fail(f"{where}.priority: duplicate priority {entry['priority']} in kind {entry['kind']!r}")
        seen_priorities[entry["kind"]].add(entry["priority"])

        quant = entry["quant"]
        if quant is not None:  # null = unquantized (full-precision) checkpoint
            _check_keys(quant, ("bits", "group_size", "mode"), f"{where}.quant")
            mode = quant["mode"]
            if mode not in QUANT_MODES:
                _fail(f"{where}.quant.mode: unknown mode {mode!r}")
            if mode == "mixed":
                # Heterogeneous packs (e.g. an mxfp8 trunk with mxfp4
                # experts) carry no single bits/group_size; the per-family
                # truth lives in extension.quant_detail.
                if quant["bits"] is not None or quant["group_size"] is not None:
                    _fail(f"{where}.quant: mixed requires bits=null, group_size=null")
                ext = entry.get("extension")
                detail = ext.get("quant_detail") if isinstance(ext, dict) else None
                if not isinstance(detail, dict):
                    _fail(f"{where}.quant: mixed requires extension.quant_detail")
                for part in ("trunk", "experts"):
                    sub = detail.get(part)
                    if (not isinstance(sub, dict)
                            or sub.get("mode") not in QUANT_MODES
                            or sub.get("mode") == "mixed"):
                        _fail(f"{where}.quant: mixed requires extension.quant_detail."
                              f"{part}.mode naming a concrete mode")
            elif mode == "affine":
                _check_int(quant["bits"], f"{where}.quant.bits", 2, 8)
                if quant["bits"] not in QUANT_BITS:
                    _fail(f"{where}.quant.bits: {quant['bits']} not a supported affine bitwidth")
                if quant["group_size"] is None:
                    _fail(f"{where}.quant.group_size: required for affine")
                _check_int(quant["group_size"], f"{where}.quant.group_size", 16, 128)
                if quant["group_size"] not in (32, 64, 128):
                    _fail(f"{where}.quant.group_size: affine groups are 32/64/128")
            else:
                bits, group = FP_MODE_SHAPES[mode]
                if quant["bits"] != bits or quant["group_size"] != group:
                    _fail(f"{where}.quant: {mode} requires bits={bits}, group_size={group}")

        extension = entry.get("extension")
        if extension is not None and not isinstance(extension, dict):
            _fail(f"{where}.extension: must be an object when present")

        mem = entry["memory"]
        _check_keys(mem, MEM_FIELDS, f"{where}.memory", optional=(MEM_FIELDS_SCRATCH,))
        # pre-#2553 catalogs and custom catalogs predate the per-model scratch
        # field: normalize to None so no reader ever sees the key missing
        mem.setdefault(MEM_FIELDS_SCRATCH, None)
        _check_int(mem["weights_bytes"], f"{where}.memory.weights_bytes", 1, 2**48)
        if mem["kv_bytes_per_token"] is not None:
            _check_int(mem["kv_bytes_per_token"], f"{where}.memory.kv_bytes_per_token", 1, 2**24)
        if mem["peak_estimate_bytes"] is not None:
            _check_int(mem["peak_estimate_bytes"], f"{where}.memory.peak_estimate_bytes", 1, 2**48)
        if mem[MEM_FIELDS_SCRATCH] is not None:
            _check_int(mem[MEM_FIELDS_SCRATCH],
                       f"{where}.memory.{MEM_FIELDS_SCRATCH}", 1, 2**24)
            # the field and the code table are two copies of one measured
            # constant (the table is the fallback for bare-id callers); they
            # must agree or they drift silently (issue #2577 review)
            from mlx_omarchy_serve.budget import MODEL_PREFILL_TOKEN_BYTES
            table_value = MODEL_PREFILL_TOKEN_BYTES.get(entry["id"])
            if table_value is None:
                _fail(f"{where}.memory.{MEM_FIELDS_SCRATCH}: no "
                      f"MODEL_PREFILL_TOKEN_BYTES entry for id {entry['id']!r}")
            elif table_value != mem[MEM_FIELDS_SCRATCH]:
                _fail(f"{where}.memory.{MEM_FIELDS_SCRATCH}: {mem[MEM_FIELDS_SCRATCH]} "
                      f"disagrees with MODEL_PREFILL_TOKEN_BYTES {table_value}")

        ctx = entry["context"]
        # trained_tokens is optional on disk (a pre-469 cache or custom catalog predates it) and
        # normalized to unknown-in-memory, so no reader ever sees the key missing (issue 470).
        _check_keys(ctx, ("max_tokens",), f"{where}.context", optional=("trained_tokens",))
        ctx.setdefault("trained_tokens", None)
        if ctx["max_tokens"] is not None:
            _check_int(ctx["max_tokens"], f"{where}.context.max_tokens", MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS)
        # The trained horizon is the model's own, independent of the admitted window (minefield 55/61):
        # unknown is null, never an inheritance of max_tokens.
        if ctx["trained_tokens"] is not None:
            _check_int(ctx["trained_tokens"], f"{where}.context.trained_tokens",
                       MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS)

        cap = entry["capability"]
        _check_keys(cap, ("arch", "min_mem_gib"), f"{where}.capability")
        arch = cap["arch"]
        if arch is not None:
            if not isinstance(arch, list) or not arch or not all(a in ARCHES for a in arch):
                _fail(f"{where}.capability.arch: entries must be from {ARCHES}")
        if cap["min_mem_gib"] is not None:
            _check_int(cap["min_mem_gib"], f"{where}.capability.min_mem_gib", 1, 512)

        qual = entry["qualification"]
        _check_keys(qual, ("generation", "http", "managed"), f"{where}.qualification")
        _check_qualification("generation", qual["generation"])
        _check_qualification("http", qual["http"])
        _check_qualification("managed", qual["managed"])

        if not isinstance(entry["recommended"], bool):
            _fail(f"{where}.recommended: expected bool")
        if entry["recommended"] and qual["generation"]["status"] != "qualified":
            _fail(f"{where}.recommended: requires generation qualification")

        serve = entry["serve"]
        if serve is not None:
            _check_keys(serve, ("backend", "module"), f"{where}.serve")
            if serve["backend"] not in BACKENDS:
                _fail(f"{where}.serve.backend: unknown backend {serve['backend']!r}")
            if serve["backend"] == "module":
                _check_str(serve["module"], f"{where}.serve.module", 128)
            elif serve["module"] is not None:
                _fail(f"{where}.serve.module: must be null unless backend is module")

        avail = entry["availability"]
        _check_keys(avail, ("size_bytes", "refreshed_at"), f"{where}.availability")
        if avail["size_bytes"] is not None:
            _check_int(avail["size_bytes"], f"{where}.availability.size_bytes", 1, 2**48)
        if avail["refreshed_at"] is not None:
            _check_iso(avail["refreshed_at"], f"{where}.availability.refreshed_at")

    pairs = obj.get("pairs")
    if pairs is None:
        return
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= MAX_PAIRS:
        _fail(f"catalog.pairs: expected 1..{MAX_PAIRS} records")
    model_by_id = {entry["id"]: entry for entry in models}
    seen_pair_ids: set[str] = set()
    seen_pair_priorities: set[int] = set()
    for i, pair in enumerate(pairs):
        where = f"pairs[{i}]"
        _check_keys(pair, PAIR_FIELDS, where,
                    optional=("extension", "first_text_budget_ms"))
        _check_str(pair["id"], f"{where}.id", 64, ID_PATTERN)
        if pair["id"] in seen_pair_ids:
            _fail(f"{where}.id: duplicate pair id {pair['id']!r}")
        seen_pair_ids.add(pair["id"])
        _check_str(pair["label"], f"{where}.label", 64)
        _check_str(pair["routing_policy"], f"{where}.routing_policy", 32)
        _check_int(pair["priority"], f"{where}.priority", 1, 999)
        if pair["priority"] in seen_pair_priorities:
            _fail(f"{where}.priority: duplicate pair priority {pair['priority']}")
        seen_pair_priorities.add(pair["priority"])
        _check_int(pair["max_questions"], f"{where}.max_questions", 1, 64)
        if "first_text_budget_ms" in pair:
            _check_positive_number(pair["first_text_budget_ms"],
                                   f"{where}.first_text_budget_ms")
        for field, kind in (("chat_model", "chat"), ("decision_model", "decisions")):
            ref = pair[field]
            if not isinstance(ref, str) or ref not in model_by_id:
                _fail(f"{where}.{field}: unknown model id {ref!r}")
            if model_by_id[ref]["kind"] != kind:
                _fail(f"{where}.{field}: {ref!r} is kind {model_by_id[ref]['kind']!r}, "
                      f"expected {kind!r}")
        _check_qualification(f"{i}", pair["qualification"])
        extension = pair.get("extension")
        if extension is not None:
            _check_keys(extension, PAIR_EXTENSION_FIELDS, f"{where}.extension")
            _check_selection_evidence(f"{where}.extension.selection_evidence",
                                      extension["selection_evidence"])


def _check_iso(value, field: str) -> None:
    _check_str(value, field, 32)
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        _fail(f"{field}: not an ISO-8601 timestamp")


@contextlib.contextmanager
def _open_regular_file(path: Path, *, follow_symlinks: bool = True):
    """Open a regular file unbuffered and non-blocking; yield (fh, fstat).

    Raises CatalogError for a FIFO or device (opened non-blocking, never
    waited on), and OSError when the path cannot be opened as a file, which
    includes a missing file, a directory (IsADirectoryError), or a symlink
    when follow_symlinks is False."""
    nofollow = 0 if follow_symlinks else os.O_NOFOLLOW
    with open(
        path,
        "rb",
        buffering=0,  # a buffered read would read ahead past the cap
        opener=lambda name, flags: os.open(name, flags | os.O_NONBLOCK | nofollow),
    ) as fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise CatalogError(f"{path}: not a regular file")
        yield fh, st


def _read_capped(fh, st: os.stat_result, path: Path, cap: int) -> bytes:
    """Read at most cap bytes from an open unbuffered regular file."""
    if st.st_size > cap:
        raise CatalogError(f"{path}: {st.st_size} bytes exceeds {cap}")
    raw = bytearray()
    while len(raw) <= cap:  # a short read is not EOF; stop at cap + 1
        chunk = fh.read(cap + 1 - len(raw))
        if not chunk:
            break
        raw += chunk
    if len(raw) > cap:
        raise CatalogError(f"{path}: {len(raw)} bytes exceeds {cap}")
    return bytes(raw)


def _read_regular_file(path: Path, cap: int, *, follow_symlinks: bool = True) -> bytes:
    """_open_regular_file() then _read_capped(): CatalogError past cap bytes."""
    with _open_regular_file(path, follow_symlinks=follow_symlinks) as (fh, st):
        return _read_capped(fh, st, path, cap)


def _parse_catalog(raw: bytes, path: Path) -> dict:
    try:
        obj = json.loads(raw)
    # ValueError covers bad JSON, bad UTF-8 and over-long integers.
    except (ValueError, RecursionError) as exc:
        raise CatalogError(f"{path}: invalid JSON ({exc})") from exc
    try:
        validate_catalog(obj)
    except RecursionError as exc:  # repr() of a deeply nested value in an error message
        raise CatalogError(f"{path}: nested too deeply") from exc
    return obj


def validate_file(path: Path) -> dict:
    return _parse_catalog(_read_regular_file(path, CATALOG_MAX_BYTES), path)


def _cache_state(path: Path, *, renew_if: str | None = None) -> tuple[float, str] | None:
    """(mtime, sha256) of the cache file refresh() may revalidate, or None.
    Only a valid regular file counts, never a symlink: refresh() would
    otherwise renew, and send the ETag for, a file it does not own. With
    renew_if, also renew the mtime, through the descriptor that was just
    validated and only while its bytes still hash to renew_if."""
    try:
        with _open_regular_file(path, follow_symlinks=False) as (fh, st):
            raw = _read_capped(fh, st, path, CATALOG_MAX_BYTES)
            _parse_catalog(raw, path)
            digest = hashlib.sha256(raw).hexdigest()
            if renew_if is not None:
                if digest != renew_if:
                    return None
                os.utime(fh.fileno())
    except (OSError, CatalogError):
        return None
    return st.st_mtime, digest


def _read_etag(path: Path, expected_digest: str) -> str | None:
    """The stored ETag bound to expected_digest, or None when it is missing,
    not a regular file (a symlink, FIFO or directory), over ETAG_MAX_BYTES,
    not the exact '<etag>\\n<sha256>\\n' format, or bound to different bytes."""
    try:
        text = _read_regular_file(path, ETAG_MAX_BYTES, follow_symlinks=False).decode("utf-8")
    except (OSError, CatalogError, ValueError):
        return None
    stored, _, rest = text.partition("\n")
    if rest != f"{expected_digest}\n":
        return None
    return stored if ETAG_PATTERN.match(stored) else None


def _ttl_hours(ttl_hours: float | None) -> float:
    """Return the catalog TTL. A finite env value overrides; a typo or nan/inf
    warns and keeps the default instead of crashing or freezing the cache."""
    default = DEFAULT_TTL_HOURS if ttl_hours is None else ttl_hours
    raw = os.environ.get(TTL_ENV)
    if raw is None:
        return default
    try:
        ttl = float(raw)
    except ValueError:
        ttl = math.nan
    if math.isfinite(ttl):
        return ttl
    print(f"warning: ignoring {TTL_ENV}={raw!r}, not a finite number of hours; "
          f"using {default:g}h", file=sys.stderr)
    return default


def load_catalog(home: Path | None = None, prefer_cache: bool = True) -> dict:
    """Cache first (if valid), bundled fallback last. Never raises for a
    damaged cache: fall back instead, a broken refresh must not break serve."""
    candidates = []
    if prefer_cache:
        candidates.append(cache_path(home))
    candidates.append(bundled_path())
    for path in candidates:
        try:
            return validate_file(path)
        except (OSError, CatalogError):
            continue
    raise CatalogError("no usable catalog: cache missing and bundled catalog invalid")


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    try:
        try:
            fh = os.fdopen(fd, "wb")
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(fd)
            raise
        with fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def validate_catalog_url(url: str) -> None:
    """Only the project's public GitHub raw URLs are approved catalog sources.
    Anything else needs the explicit non-default dev override env."""
    parsed = urllib.parse.urlsplit(url)
    approved = (parsed.scheme == "https"
                and parsed.hostname in APPROVED_CATALOG_HOSTS
                and parsed.path.startswith(APPROVED_CATALOG_PREFIX))
    if approved:
        return
    if os.environ.get(DEV_URL_OVERRIDE_ENV) == "1":
        print(f"warning: {DEV_URL_OVERRIDE_ENV}=1 — using non-default catalog URL {url}",
              file=sys.stderr)
        return
    raise CatalogError(
        f"catalog URL {url!r} is not an approved public GitHub raw URL "
        f"(expected https://raw.githubusercontent.com{APPROVED_CATALOG_PREFIX}...); "
        f"export {DEV_URL_OVERRIDE_ENV}=1 only for explicit development use"
    )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        # A catalog fetch must not silently follow a redirect. Returning None
        # here also skips the base handler's unbounded read of the 3xx body:
        # the response becomes an HTTPError whose body is never read.
        return None


def _store_etag(path: Path, etag: str, digest: str) -> None:
    """Best effort: a missing ETag only costs the next conditional request.
    An ETag that _read_etag() would refuse is not stored, and any old one is
    removed, a dangling symlink included."""
    try:
        if ETAG_PATTERN.match(etag):
            payload = f"{etag}\n{digest}\n".encode()
            if len(payload) <= ETAG_MAX_BYTES:
                _atomic_write(path, payload)
                return
    except OSError:  # e.g. a directory in the way; fall through and try to remove it
        pass
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def refresh(
    home: Path | None = None,
    *,
    url: str | None = None,
    ttl_hours: float | None = None,
    timeout: float | None = None,
    offline: bool | None = None,
    now: float | None = None,
) -> dict:
    """Refresh the cached catalog from the public GitHub raw URL.

    Returns {"status": fresh|updated|not-modified|kept|skipped|fallback,
             "path": cache path, "detail": str}.
    - fresh: cache younger than TTL, no network performed.
    - skipped: offline/opt-out.
    - updated: fetched, validated, atomically installed.
    - not-modified: HTTP 304 against the stored ETag.
    - kept: fetch/validate failed; previous cache (or bundled) still in place.
    - fallback: kept, and no previous cache existed (bundled file serves).
    """
    dest = cache_path(home)
    url = url or os.environ.get("MLX_OMARCHY_CATALOG_URL") or DEFAULT_CATALOG_URL
    validate_catalog_url(url)
    timeout = DEFAULT_TIMEOUT_SECONDS if timeout is None else timeout
    if offline is None:
        offline = env_offline()

    if offline:
        return {"status": "skipped", "path": str(dest), "detail": "offline opt-out honored"}
    ttl = _ttl_hours(ttl_hours)
    # A missing, damaged or symlinked cache is never fresh and never
    # revalidated with the stored ETag: a 304 would leave it damaged until
    # upstream changes. A fetched catalog replaces a symlink, not its target.
    etag_path = dest.with_suffix(dest.suffix + ".etag")
    state = _cache_state(dest)
    stored = digest = None
    if state is not None:
        mtime, digest = state
        ts = now if now is not None else datetime.now(timezone.utc).timestamp()
        if (ts - mtime) / 3600.0 < ttl:
            return {"status": "fresh", "path": str(dest),
                    "detail": f"cache younger than {ttl:g}h"}
        stored = _read_etag(etag_path, digest)

    headers = {"User-Agent": "mlx-omarchy-serve-catalog"}
    if stored is not None:
        headers["If-None-Match"] = stored

    try:
        request = urllib.request.Request(url, headers=headers)
        opener = urllib.request.build_opener(_NoRedirect)
        with opener.open(request, timeout=timeout) as response:
            if response.status != 200:
                raise urllib.error.URLError(f"unexpected status {response.status}")
            body = response.read(CATALOG_MAX_BYTES + 1)
            new_etag = response.headers.get("ETag", "")
    except urllib.error.HTTPError as exc:
        exc.close()  # the error body is never read
        # A 304 counts only as the answer to the ETag we sent, and renews
        # only the bytes that ETag is bound to (the cache may change in flight).
        if exc.code == 304 and stored is not None \
                and _cache_state(dest, renew_if=digest) is not None:
            return {"status": "not-modified", "path": str(dest), "detail": "etag match"}
        status = "fallback" if not os.path.isfile(dest) else "kept"
        return {"status": status, "path": str(dest), "detail": f"fetch failed: {exc}"}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        status = "fallback" if not os.path.isfile(dest) else "kept"
        return {"status": status, "path": str(dest), "detail": f"fetch failed: {exc}"}

    if len(body) > CATALOG_MAX_BYTES:
        return {"status": "kept" if os.path.isfile(dest) else "fallback", "path": str(dest),
                "detail": f"catalog exceeds {CATALOG_MAX_BYTES} bytes"}
    try:
        validate_catalog(json.loads(body))
    except (ValueError, RecursionError, CatalogError) as exc:
        return {"status": "kept" if os.path.isfile(dest) else "fallback", "path": str(dest),
                "detail": f"fetched catalog rejected: {exc}"}

    try:
        _atomic_write(dest, body)
    except OSError as exc:
        status = "kept" if os.path.isfile(dest) else "fallback"
        return {"status": status, "path": str(dest),
                "detail": f"could not write cache: {exc}"}
    _store_etag(etag_path, new_etag.strip(" \t"), hashlib.sha256(body).hexdigest())
    return {"status": "updated", "path": str(dest), "detail": f"{len(body)} bytes from {url}"}
