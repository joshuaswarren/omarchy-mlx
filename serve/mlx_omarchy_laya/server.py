"""Typed-decisions HTTP endpoint for Laya on mlx-omarchy.

A foreground stdlib HTTP server exposing the upstream system_one envelope
over POST /v1/decisions. This is NOT chat completions: Laya is a
non-autoregressive decision model, every response has output_tokens == 0.

serve_main(argv) is the integration entry point called by
mlx_omarchy_serve (catalog serve.backend = "module"):

    serve_main(["--model", <ckpt dir>, "--host", "127.0.0.1", "--port", "8081"])

No network egress, no automatic downloads, no silent CPU fallback: without
--allow-cpu the server refuses to start unless the default MLX device is
mx.gpu, and any backend evaluation error surfaces as a 500 with the exact
backend message.

Memory admission (Main review round 3):
  - the reserve is DTYPE-AWARE and happens BEFORE any weight loads:
    total = parameter_bytes(run dtype) + workspace bound
    (fp32 run = 2x fp16 parameter bytes; workspace derives from
    max_questions x seq x hidden x dtype including the fp32 softmax upcast)
  - the post-load relabel NEVER grows the admitted total: it relabels
    pending -> resident with resident_floor_bytes = the run dtype's exact
    parameter nbytes; a floor exceeding the admitted total is a mismatch
    and is refused
  - under --managed every admission or relabel refusal — missing atomic
    budget API, unreadable or invalid manifest/encoder config, budget
    refusal, unresolvable registry home, or relabel mismatch — is
    fail-closed (exit 3); standalone runs warn and continue without the
    budget module, its atomic API, a non-empty manifest, or a verified
    relabel floor, and otherwise raise the original error
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .jsonfile import read_json_object

MAX_BODY_BYTES = 8 * 1024 * 1024

# Shared atomic budget API (serve-cli feat/serve-cli-catalog): capability is
# detected so older checkouts degrade safely; --managed accepts nothing less.
_ATOMIC_API_NAMES = ("admit_and_reserve",)

# Mirrors mlx_omarchy_serve.budget.CLAIM_FD_ENV; read without importing the
# budget module so a claim fd is never ignored when the module is absent.
_CLAIM_FD_ENV = "MLX_OMARCHY_CLAIM_FD"

_DTYPE_SIZES = {"float16": 2, "bfloat16": 2, "float32": 4}

_MAX_OPTIONS = 64  # per-question option bound used in the workspace estimate

# Measured on the dev box (CPU fp16 reference run, 16 questions x 512 tokens):
# allocator peak growth 1,287,019,628 B vs the raw term sum 673,193,984 B =
# 1.91x. The graph scheduler keeps more transient buffers alive than the
# minimal lifetime count, so the admitted workspace applies a 2x safety
# factor over the term sum. The on-host workspace audit re-verifies the
# factor against real GPU hardware inside the window.
_WORKSPACE_SAFETY_FACTOR = 2.0


# What a bad manifest, encoder config or registry raises during admission:
# OSError (I/O), ValueError (JSON, UTF-8, int(), BudgetError), KeyError
# (config field), TypeError/AttributeError (field types), OverflowError
# (Infinity), RecursionError (deep JSON).
_ADMISSION_ERRORS = (
    OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError,
)


def _parse_args(argv):
    p = argparse.ArgumentParser(prog="mlx-omarchy-laya", description="Laya typed-decisions server")
    p.add_argument("--model", required=True, help="converted checkpoint directory")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    p.add_argument(
        "--allow-cpu",
        action="store_true",
        help="explicitly permit the CPU device (reference/testing only; never in serving)",
    )
    p.add_argument(
        "--managed",
        action="store_true",
        help="managed co-serving: admission via the shared atomic budget API is "
        "REQUIRED or startup fails (exit 3). Without this flag a failed "
        "reservation only warns, for standalone runs where no admission "
        "control relies on it.",
    )
    p.add_argument(
        "--max-questions",
        type=int,
        default=64,
        help="per-request question cap (batch size bound for the memory budget)",
    )
    return p.parse_args(argv)


def _read_manifest(model_dir: Path) -> dict:
    path = model_dir / "manifest.json"
    try:
        return read_json_object(path)
    except FileNotFoundError:
        try:
            os.lstat(path)  # a dangling symlink still has an entry
        except FileNotFoundError:
            return {}
        raise


# --------------------------------------------------------------------------- admission math


def parameter_bytes(manifest: dict, dtype: str) -> int:
    """Exact parameter nbytes of the checkpoint at the run dtype.

    The stored weights are fp16 (2 B/element); an fp32 run materializes 2x.
    This is the resident floor: the parameters themselves, never a global
    allocator counter (which mixes in transient activations). Prefers the
    manifest's counted param_elements so a future non-fp16 pack cannot
    silently halve the floor."""
    header = manifest.get("weights_header", {})
    elements = header.get("param_elements")
    if elements is None:
        elements = int(header.get("weight_bytes") or 0) // 2
    return int(elements) * _DTYPE_SIZES[dtype]


def workspace_bytes(manifest: dict, enc_cfg, dtype: str, max_questions: int,
                    context_override: int | None = None) -> int:
    """Conservative transient-workspace bound for one worst-case request.

    Derives from the batch bound (max_questions), the context length, hidden
    size and run dtype — including the fp32 softmax upcast — instead of a
    flat constant. Transients are layer-reused, so the bound counts one
    attention-score buffer plus the live residual/FFN buffers plus fp32
    output logits:
      scores:  B*H*T*T*(sz + 4)            (run-dtype scores + fp32 softmax)
      residual/attention/FFN buffers: 4*B*T*D*sz + B*T*(3D + 2I + 4D)*sz
      logits:  2*B*max_options*4           (fp32 logits + probabilities)
    """
    sz = _DTYPE_SIZES[dtype]
    B = max(1, int(max_questions))
    T = int(context_override or manifest.get("context_max_tokens") or 512)
    D = enc_cfg.hidden_size
    H = enc_cfg.num_attention_heads
    I = enc_cfg.intermediate_size
    scores = B * H * T * T * (sz + 4)
    residual = 4 * B * T * D * sz
    ffn_qkv = B * T * (3 * D + 2 * I + 4 * D) * sz
    logits = 2 * B * _MAX_OPTIONS * 4
    return int(_WORKSPACE_SAFETY_FACTOR * (scores + residual + ffn_qkv + logits))


def total_estimate_bytes(manifest: dict, enc_cfg, dtype: str, max_questions: int) -> int:
    return parameter_bytes(manifest, dtype) + workspace_bytes(manifest, enc_cfg, dtype, max_questions)


def resident_floor_bytes(manifest: dict, dtype: str) -> int:
    return parameter_bytes(manifest, dtype)


def floor_matches_admission(admitted_total: int, floor: int) -> bool:
    """The admitted total is a commitment: relabel verifies the floor against
    it and never grows it. A floor above the admitted total is a mismatch."""
    return floor <= admitted_total


def relabel_admissible(admitted_total: int, floor: int, workspace: int) -> bool:
    """Main round-3 drift guard: at relabel the SAME run-args workspace bound
    is recomputed and the full committed requirement (parameters + workspace)
    must still fit inside the admitted total. Holds by construction when the
    run args are unchanged; catches any drift between reserve-time and
    relabel-time estimates."""
    return floor + workspace <= admitted_total


# --------------------------------------------------------------------------- budget registry


def _memory_api_tier(budget):
    """Capability tiers (Main-directed adoption order).

    - "atomic": budget.admit_and_reserve (shared atomic admit+reserve with
      unique per-process ownership)
    - "legacy": admit() + set_reservation/set_reservation_state two-call path
    - "none": no usable registry surface

    Under --managed only "atomic" is acceptable (exit 3); the legacy two-call
    path is not atomic and is allowed only for standalone runs.
    """
    for name in _ATOMIC_API_NAMES:
        if hasattr(budget, name):
            return "atomic", name
    if hasattr(budget, "set_reservation") and hasattr(budget, "admit"):
        return "legacy", None
    return "none", None


class ManagedBudgetUnavailable(RuntimeError):
    """managed co-serving admission, claim, or relabel refused (exit 3)."""


def _budget_or_fail(managed):
    try:
        from mlx_omarchy_serve import budget
    except ImportError as exc:
        if managed:
            raise ManagedBudgetUnavailable(
                "managed co-serving requires mlx_omarchy_serve.budget (the serve-cli "
                "package) on PYTHONPATH: %s" % exc
            ) from exc
        print("laya: mlx_omarchy_serve.budget not importable; memory reservation skipped (%s)" % exc,
              file=sys.stderr)
        return None
    tier, _ = _memory_api_tier(budget)
    if tier != "atomic":
        if managed:
            raise ManagedBudgetUnavailable(
                "managed co-serving requires the shared atomic admit+reserve budget API "
                "(one of %s); this budget module only exposes the legacy two-call path "
                "(admit/set_reservation are not atomic together)" % (_ATOMIC_API_NAMES,)
            )
        print("laya: budget module lacks the atomic admit API; reservation skipped", file=sys.stderr)
        return None
    return budget


def _managed_registry_home(budget):
    """Pin the budget registry home for --managed runs. default_home() raises
    RuntimeError when MLX_OMARCHY_HOME and HOME are unset and the uid has no
    passwd entry; refuse fail-closed (exit 3) before admission or claim."""
    try:
        return budget.default_home()
    except RuntimeError as exc:
        raise ManagedBudgetUnavailable(
            "managed co-serving cannot locate the budget registry: %s "
            "(set MLX_OMARCHY_HOME or HOME)" % exc) from exc


def _register_pending(model_dir: Path, name: str, managed: bool, dtype: str, max_questions: int,
                      home=None):
    """Dtype-aware atomic admit + pending reservation BEFORE weights load.

    total = parameter_bytes(run dtype) + workspace bound. Under --managed the
    fit check and the registry write happen in one locked step; any refusal
    surfaces the budget table and stops startup before a single weight is
    resident. Standalone runs fall back to warn-and-continue.
    """
    manifest = _read_manifest(model_dir)
    if not manifest:
        if managed:
            raise ManagedBudgetUnavailable(
                "managed co-serving requires a converted manifest (estimated_bytes, "
                "weights_header, context_max_tokens); %s has none. Run "
                "mlx_omarchy_laya.convert first or pass an unmanaged standalone run."
                % model_dir
            )
        print("laya: no manifest; memory reservation skipped", file=sys.stderr)
        return None, None, 0
    from .model import load_encoder_config

    enc_cfg = load_encoder_config(model_dir / "encoder")
    total = total_estimate_bytes(manifest, enc_cfg, dtype, max_questions)
    budget = _budget_or_fail(managed)
    if budget is None:
        return None, None, total
    owner = budget.generate_owner()
    admission = budget.admit_and_reserve(
        name, int(total), note=manifest.get("source_revision", "laya"), owner=owner,
        home=home,
    )
    try:
        for line in getattr(admission, "lines", []):
            print("laya: admit | %s" % line, file=sys.stderr)
    except BaseException:
        _clear_memory(name, managed, why="failed-startup", owner=owner, home=home)
        raise
    return admission, owner, int(total)


def _relabel_resident(model_dir: Path, name: str, managed: bool, registered, owner,
                      dtype: str, admitted_total: int, max_questions: int, home=None):
    """Flip pending -> resident once weights are materialized.

    The floor is the run dtype's exact parameter nbytes. The admitted total is
    NEVER grown here: the same run-args workspace bound is recomputed and the
    full committed requirement (parameters + workspace) must still fit inside
    the admitted total — a mismatch refuses under --managed and degrades to
    full-bytes conservative counting standalone."""
    if registered is None:
        return None
    manifest = _read_manifest(model_dir)
    floor = resident_floor_bytes(manifest, dtype)
    from .model import load_encoder_config

    workspace = workspace_bytes(manifest, load_encoder_config(model_dir / "encoder"),
                                dtype, max_questions)
    if not relabel_admissible(admitted_total, floor, workspace):
        if managed:
            raise ManagedBudgetUnavailable(
                "resident requirement %d (params %d + recomputed workspace %d) exceeds "
                "the admitted total %d for %s; refusing to relabel — the admission "
                "commitment is never grown post hoc"
                % (floor + workspace, floor, workspace, admitted_total, name)
            )
        print("laya: resident requirement %d exceeds admitted total %d; relabeling "
              "without floor (full bytes stay counted)" % (floor + workspace, admitted_total),
              file=sys.stderr)
        from mlx_omarchy_serve import budget

        budget.set_reservation_state(name, "resident", owner=owner, home=home)
        return {"bytes": admitted_total, "state": "resident", "floor_verified": False}
    from mlx_omarchy_serve import budget

    budget.set_reservation_state(name, "resident", resident_floor_bytes=floor, owner=owner,
                                 home=home)
    return {"bytes": admitted_total, "state": "resident", "floor_verified": True,
            "floor_bytes": floor}


def _clear_memory(name: str, managed: bool, why: str, owner=None, home=None):
    """Remove the reservation so a dead process never blocks future admissions.

    Ownership-scoped: clear_reservation refuses names held by another owner,
    so shutdown can never remove someone else's live reservation."""
    if owner is None:
        return
    try:
        from mlx_omarchy_serve import budget

        budget.clear_reservation(name, owner=owner, home=home)
    except Exception as exc:
        msg = "laya: could not clear %s memory reservation for %s: %s" % (why, name, exc)
        if managed:
            print(msg + " — co-serving registry may be stale; launcher must clear it", file=sys.stderr)
        else:
            print(msg, file=sys.stderr)


def _budget_or_none():
    try:
        from mlx_omarchy_serve import budget
    except ImportError:
        return None
    return budget


def _read_claim_payload(budget, raw_fd: str) -> dict:
    try:
        fd = int(raw_fd)
    except ValueError as exc:
        raise ManagedBudgetUnavailable(
            "claim refused: %s=%.40r is not an fd number"
            % (_CLAIM_FD_ENV, raw_fd)) from exc
    try:
        return budget.read_claim_fd(fd)
    except (ValueError, OverflowError, RecursionError) as exc:
        # ValueError covers BudgetError; budget.read_claim_fd before input
        # hardening lets OverflowError (huge fd) and RecursionError (deeply
        # nested payload) through unwrapped
        raise ManagedBudgetUnavailable(
            "claim refused: cannot read the claim from %s=%.40r: %s"
            % (_CLAIM_FD_ENV, raw_fd, exc)) from exc


def _claim_reserved(budget, model_dir: Path, catalog_id: str, payload: dict,
                    dtype: str, max_questions: int, home=None):
    """Bind this child to the parent's batch reservation instead of running
    its own admission. The claimed allocation is validated against THIS
    child's recomputed requirement (manifest + run args) — a mismatch is a
    fatal refusal, never a silent growth — and against the record under the
    budget lock (token, bytes, parent identity). Every refusal is a
    ManagedBudgetUnavailable (exit 3)."""
    from .model import load_encoder_config

    name = payload["name"]
    token = payload["claim_token"]
    if not isinstance(name, str) or not isinstance(token, str):
        raise ManagedBudgetUnavailable(
            "claim refused: batch record name and claim_token must be strings, "
            "got %s and %s" % (type(name).__name__, type(token).__name__))
    if name != catalog_id:
        raise ManagedBudgetUnavailable(
            "claim refused: batch record %.40r does not match this checkpoint's "
            "catalog_id %r" % (name, catalog_id))
    enc_cfg = load_encoder_config(model_dir / "encoder")
    total = total_estimate_bytes(_read_manifest(model_dir), enc_cfg, dtype, max_questions)
    claimed_bytes = payload["bytes"]
    # require an exact int (never coerced): a float, string, list or Infinity
    # is a mismatch, not a traceback or an accidental equal comparison
    if isinstance(claimed_bytes, bool) or not isinstance(claimed_bytes, int):
        raise ManagedBudgetUnavailable(
            "claim refused: batch record %.40r bytes must be an int, got %s"
            % (name, type(claimed_bytes).__name__))
    if claimed_bytes != total:
        raise ManagedBudgetUnavailable(
            "claim refused: batch record %.40r reserves %d bytes but this run "
            "(dtype=%s, max_questions=%d) requires %d; claims never change an "
            "allocation" % (name, claimed_bytes, dtype, max_questions, total))
    pair_id = payload.get("pair_id")
    if pair_id is not None and not isinstance(pair_id, str):
        raise ManagedBudgetUnavailable(
            "claim refused: batch record %.40r pair_id must be a string or None, got %s"
            % (name, type(pair_id).__name__))
    try:
        record = budget.claim_reservation(
            name, token, expected_bytes=claimed_bytes,
            home=home, expected_pair=pair_id)
    except (budget.BudgetError, OSError) as exc:
        msg = str(exc)
        if not msg.startswith("claim refused"):
            msg = "claim refused: %s" % msg
        raise ManagedBudgetUnavailable(msg) from exc
    try:
        print("laya: claimed %s (%d bytes) from pair %s" % (
            name, claimed_bytes, pair_id), file=sys.stderr)
    except BaseException:
        _clear_memory(name, True, why="failed-startup", owner=record["owner"], home=home)
        raise
    return {"state": "pending", "claimed": record["claimed"]}, record["owner"], int(total)


class LayaState:
    def __init__(self, args):
        import mlx.core as mx

        from .api import LayaEngine

        dtype = {"float16": mx.float16, "bfloat16": mx.bfloat16, "float32": mx.float32}[args.dtype]
        self.mx = mx
        self.managed = args.managed
        self.max_questions = args.max_questions
        self.model_dir = Path(args.model).resolve()
        self.catalog_id = None
        self.home = None
        try:
            self.manifest = _read_manifest(self.model_dir)
            self.catalog_id = str(self.manifest.get("catalog_id") or self.engine_id_fallback(args))
            claim_payload = None
            budget = _budget_or_none()
            self.home = _managed_registry_home(budget) if self.managed and budget is not None else None
            raw_fd = os.environ.get(_CLAIM_FD_ENV)
            if raw_fd is not None:
                if not self.managed:
                    raise ManagedBudgetUnavailable(
                        "claim mode (managed pair child) requires --managed; refusing "
                        "to bind a batch reservation without fail-closed admission")
                if budget is None:
                    raise ManagedBudgetUnavailable(
                        "claim mode requires mlx_omarchy_serve.budget on PYTHONPATH")
                claim_payload = _read_claim_payload(budget, raw_fd)
            if claim_payload is not None:
                # Claimed child: the parent manager fit-checked and reserved this
                # worker's allocation in the atomic batch transaction. The child
                # re-derives its own requirement with the SAME run-args math and
                # refuses any mismatch before a single weight loads.
                self.reservation, self.owner, self.admitted_total = _claim_reserved(
                    budget, self.model_dir, self.catalog_id, claim_payload,
                    args.dtype, args.max_questions, home=self.home)
            else:
                # pending phase: dtype-aware atomic admit + reserve BEFORE any weight
                # is resident; concurrent admissions subtract it from MemAvailable
                self.reservation, self.owner, self.admitted_total = _register_pending(
                    self.model_dir, self.catalog_id, self.managed, args.dtype, args.max_questions,
                    home=self.home,
                )
        except _ADMISSION_ERRORS as exc:
            if not self.managed:
                raise
            target = self.catalog_id or str(self.model_dir)
            raise ManagedBudgetUnavailable(
                "managed admission failed for %s: %s: %s"
                % (target, type(exc).__name__, exc)
            ) from exc
        # Phase-scoped BaseException guards: whichever phase fails clears the
        # held reservation exactly once with a DISTINCT registry label
        # (forensics: failed-startup vs failed-relabel), then re-raises —
        # including SystemExit/KeyboardInterrupt from the SIGTERM handler
        # arriving mid-load. Under --managed a relabel admission error is
        # re-raised as ManagedBudgetUnavailable (exit 3).
        try:
            self.engine = LayaEngine(args.model, dtype=dtype, require_gpu=not args.allow_cpu)
        except BaseException:
            _clear_memory(self.catalog_id, self.managed, why="failed-startup",
                          owner=self.owner, home=self.home)
            raise
        try:
            # weights are now resident (LayaEngine evals them); relabel with the
            # parameter-nbytes floor — the admitted total is never grown
            self.reservation = _relabel_resident(self.model_dir, self.catalog_id, self.managed,
                                                 self.reservation, self.owner,
                                                 args.dtype, self.admitted_total, args.max_questions,
                                                 home=self.home)
        except BaseException as exc:
            _clear_memory(self.catalog_id, self.managed, why="failed-relabel",
                          owner=self.owner, home=self.home)
            if self.managed and isinstance(exc, _ADMISSION_ERRORS):
                raise ManagedBudgetUnavailable(
                    "managed relabel failed for %s: %s: %s"
                    % (self.catalog_id, type(exc).__name__, exc)
                ) from exc
            raise

    @staticmethod
    def engine_id_fallback(args) -> str:
        return Path(args.model).resolve().name


def _criteria_error(qtype, crit):
    """Why sequence.render_options cannot render these criteria, or None."""
    if qtype == "choice":
        if not crit or not (isinstance(crit, dict)
                            or isinstance(crit, list) and all(isinstance(c, str) for c in crit)):
            return "'criteria' must be a non-empty object or a list of strings"
    elif qtype == "score":
        if not crit or not isinstance(crit, list):
            return "'criteria' must be a non-empty list"
    elif crit and not (isinstance(crit, dict)
                       and all(isinstance(crit.get(k) or "", str) for k in ("false", "true"))):
        return "'criteria' must be an object whose 'false' and 'true' are strings"
    return None


def _make_handler(state: LayaState):
    # Handler threads run concurrently; MLX evaluation from several threads at
    # once is not safe, so one request's forward runs at a time.
    engine_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        server_version = "mlx-omarchy-laya/0.1"

        def log_message(self, fmt, *args):  # one line, stderr, keep foreground logs readable
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

        def _send_json(self, code: int, payload: dict):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/health", "/healthz"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": state.catalog_id,
                        "backend": "mlx-omarchy",
                        "device": state.engine.device(),
                        "dtype": str(state.engine.dtype).rsplit(".", 1)[-1],
                        "checkpoint": str(state.model_dir),
                        "source_revision": state.manifest.get("source_revision"),
                        "reservation": (state.reservation or {}).get("state")
                        if isinstance(state.reservation, dict) else None,
                        "managed": state.managed,
                        "max_questions": state.max_questions,
                    },
                )
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": state.catalog_id,
                                "object": "model",
                                "owned_by": "convaiinnovations",
                                "kind": "decisions",
                                "max_len": state.engine.max_len,
                            }
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/decisions":
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            if length <= 0 or length > MAX_BODY_BYTES:
                # drain what the client is still sending so the 400 lands cleanly
                # (rejecting without reading causes a client-side broken pipe)
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(1 << 16, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                self._send_json(400, {"error": "body must be 1..%d bytes" % MAX_BODY_BYTES})
                return
            raw = self.rfile.read(length)
            # ValueError also covers invalid UTF-8 and over-long integer
            # literals; RecursionError is nesting too deep for the decoder
            try:
                req = json.loads(raw)
            except (ValueError, RecursionError) as exc:
                self._send_json(400, {"error": "invalid JSON: %s" % exc})
                return
            if not isinstance(req, dict):
                self._send_json(400, {"error": "request body must be a JSON object"})
                return
            if not isinstance(req.get("state"), (str, dict, list)):
                self._send_json(400, {"error": "'state' must be a string or JSON object"})
                return
            questions = req.get("questions")
            if not isinstance(questions, dict) or not questions:
                self._send_json(400, {"error": "'questions' must be a non-empty object"})
                return
            if len(questions) > state.max_questions:
                self._send_json(400, {"error": "at most %d questions per request (got %d)"
                                      % (state.max_questions, len(questions))})
                return
            for qid, qdef in questions.items():
                if not isinstance(qdef, dict) or qdef.get("type") not in ("choice", "score", "noul"):
                    self._send_json(400, {"error": "question %r: 'type' must be choice|score|noul" % qid})
                    return
                if "instructions" not in qdef:
                    self._send_json(400, {"error": "question %r: missing 'instructions'" % qid})
                    return
                error = _criteria_error(qdef["type"], qdef.get("criteria"))
                if error:
                    self._send_json(400, {"error": "question %r: %s" % (qid, error)})
                    return
            try:
                with engine_lock:
                    result = state.engine.system_one(req["state"], questions)
            except ValueError as exc:  # upstream: options do not fit in head_max_len
                self._send_json(400, {"error": str(exc)})
                return
            except Exception as exc:  # backend failure: exact error, never a fallback
                self._send_json(500, {"error": "backend evaluation failed: %s" % exc})
                return
            self._send_json(200, result)

    return Handler


def serve_main(argv):
    args = _parse_args(argv)
    # install BEFORE LayaState: a SIGTERM arriving mid-load must raise
    # SystemExit so the constructor's BaseException guard clears the
    # reservation instead of the default handler killing the process mid-load
    def _on_sigterm(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _on_sigterm)
    # Managed pair child: stop when the parent manager's lifetime pipe closes
    # (manager exited or died), so workers never outlive their owner.
    budget = _budget_or_none()
    watching = False
    if budget is not None:
        try:
            watching = budget.watch_parent_from_env()
        except budget.BudgetError as exc:
            print("laya: %s" % exc, file=sys.stderr)
            sys.exit(3)
    if watching:
        print("laya: watching parent lifetime fd %s" % os.environ[budget.LIFETIME_FD_ENV],
              file=sys.stderr)
    state = None
    try:
        # the admit -> construct -> bind -> serve span is wrapped so any
        # failure (including EADDRINUSE at bind, after the reservation is
        # held) clears the reservation before the process exits
        state = LayaState(args)
    except ManagedBudgetUnavailable as exc:
        print("laya: %s" % " ".join(str(exc).splitlines()), file=sys.stderr)
        sys.exit(3)
    try:
        httpd = ThreadingHTTPServer((args.host, args.port), _make_handler(state))
        print(
            "mlx-omarchy-laya: serving %s on http://%s:%d (device=%s, dtype=%s, max_len=%d)"
            % (
                state.catalog_id,
                args.host,
                args.port,
                state.engine.device(),
                args.dtype,
                state.engine.max_len,
            ),
            flush=True,
        )
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
    finally:
        if state.reservation is not None:
            # the registry must not outlive the process: a resident entry keeps
            # contributing its unmaterialized headroom (bytes - floor) to every
            # future admission for as long as it exists, so a stale entry
            # permanently shrinks what later models may admit. Ownership-scoped:
            # another owner's live reservation is refused.
            _clear_memory(state.catalog_id, state.managed, why="shutdown",
                          owner=state.owner, home=state.home)


if __name__ == "__main__":
    serve_main(sys.argv[1:])
