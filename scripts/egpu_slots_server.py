#!/usr/bin/env python3
"""Pinned MLX-LM server for the eGPU slot benchmark, with a trace probe.

The device pin (`MLX_OMARCHY_DEVICE_INDEX`), the foreign ICD switch and
`VK_DRIVER_FILES` are inherited from the environment and must be set before
this process imports mlx. The upstream parser is kept whole: the HTTP seam
(`_run_http_server`, which 0.31.3's `run()` calls without forwarding its own
`server_class`/`handler_class`) is routed through a handler that adds two
read-only routes beside the upstream ones, so the wire contract a slot sees is
the pinned server's own.

- `GET /g29/trace` returns this process's `MlxOmarchyTraceSnapshot` by field
  name (overlay/mlx/backend/omarchy/trace.h), read through the same C ABI
  `scripts/ab_dispatch_census.py` uses.
- `GET /g29/cache` returns the retained prompt-cache sequence count and bytes.

The snapshot counter lives in this process, so the benchmark driver reads it
over HTTP before and after every wave instead of loading libmlx itself.
Bind with `--port 0` and the bound port is reported on stderr as
`g29-bound-port=<n>`, so the driver never races another process for a port.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path

# serve/ carries the shim the governor and the admission /health block come
# from; scripts/ is already sys.path[0] because this file runs from there.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "serve"))

from ci.egpu_slots_receipt import MLX_LM_PIN, TRACE_FIELDS
from mlx_omarchy_serve._mlxlm_server import _health_thermal, install_thermal_governor

COMPUTE_DISPATCHES_INDEX = 4
BOUND_PORT_PREFIX = "g29-bound-port="


class SlotServer(ThreadingHTTPServer):
    """Upstream server class with a listen backlog that admits a whole wave.

    http.server's default backlog is five; sixteen slots connecting at once
    overflow it and the kernel drops a SYN, which the client retries after a
    full second. That stall would land inside the measured wave.
    """

    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128

    def server_activate(self):
        super().server_activate()
        sys.stderr.write(f"{BOUND_PORT_PREFIX}{self.server_address[1]}\n")
        sys.stderr.flush()


def read_trace(snapshot, fields):
    """Map a ctypes uint64 buffer onto TRACE_FIELDS; a short snapshot is a mismatch."""
    if fields != len(TRACE_FIELDS):
        raise SystemExit(f"trace snapshot has {fields} fields, expected {len(TRACE_FIELDS)}")
    return {name: int(snapshot[i]) for i, name in enumerate(TRACE_FIELDS)}


def trace_snapshot(libmlx=None):
    import ctypes
    import os

    import mlx.core  # loads the pinned libmlx into this process

    path = libmlx or os.environ.get("MLX_OMARCHY_LIBMLX") or os.path.join(
        os.path.dirname(mlx.core.__file__), "lib", "libmlx.so"
    )
    lib = ctypes.CDLL(path)
    lib.mlx_omarchy_trace_snapshot_abi_size.argtypes = []
    lib.mlx_omarchy_trace_snapshot_abi_size.restype = ctypes.c_uint64
    fields = int(lib.mlx_omarchy_trace_snapshot_abi_size()) // 8
    if fields <= COMPUTE_DISPATCHES_INDEX:
        raise SystemExit(f"{path}: trace snapshot has {fields} fields, no dispatch count")
    snapshot = (ctypes.c_uint64 * fields)()
    lib.mlx_omarchy_trace_snapshot.argtypes = [ctypes.c_void_p]
    lib.mlx_omarchy_trace_snapshot.restype = None
    lib.mlx_omarchy_trace_snapshot(snapshot)
    return read_trace(snapshot, fields)


def send_json(handler, payload, status=200):
    body = json.dumps(payload).encode("utf-8")
    handler._set_completion_headers(status)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
    handler.wfile.flush()


def probe_handler_class(api_handler, governor=None):
    """Subclass the pinned APIHandler with the two read-only probe routes.

    A failing probe answers 500 with the error text; an exception inside the
    handler would only drop the connection and leave the driver guessing.
    """

    class ProbeHandler(api_handler):
        def do_GET(self):
            if self.path.split("?", 1)[0] == "/health":
                # The admission interface the driver samples: the governor's
                # discrete state and ceiling beside the plain "status: ok".
                send_json(self, {"status": "ok", **_health_thermal(governor, self.response_generator)})
                return
            if self.path in ("/g29/trace", "/g29/cache"):
                try:
                    if self.path == "/g29/trace":
                        payload = trace_snapshot()
                    else:
                        cache = self.response_generator.prompt_cache
                        payload = {"sequences": len(cache), "bytes": cache.nbytes}
                except Exception as exc:  # noqa: BLE001 - reported to the driver verbatim
                    send_json(self, {"error": f"{type(exc).__name__}: {exc}"}, status=500)
                    return
                send_json(self, payload)
                return
            super().do_GET()

    return ProbeHandler


def server_argv(args):
    return [
        "mlx_lm.server",
        "--model",
        args.model,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--prompt-cache-size",
        str(args.prompt_cache_size),
        "--decode-concurrency",
        str(args.decode_concurrency),
        "--prompt-concurrency",
        str(args.prompt_concurrency),
    ]


def check_upstream(module):
    """Refuse before the model loads if the pinned server's seams have moved.

    0.31.3's `run()` accepts `server_class`/`handler_class` but calls
    `_run_http_server(host, port, response_generator)` without forwarding either. The
    classes are installed at `_run_http_server`, so that is the seam checked here; checking
    `run()`'s signature alone passed while the slot server and probes were never installed.
    """
    import mlx_lm

    if mlx_lm.__version__ != MLX_LM_PIN:
        raise SystemExit(f"mlx-lm {MLX_LM_PIN} is pinned; found {mlx_lm.__version__}")
    missing = [name for name in ("run", "_run_http_server", "APIHandler", "main") if not callable(getattr(module, name, None))]
    if missing:
        raise SystemExit(f"mlx_lm.server lacks a callable {missing}; the pin moved")
    parameters = inspect.signature(module._run_http_server).parameters
    missing = [name for name in ("server_class", "handler_class") if name not in parameters]
    if missing:
        raise SystemExit(f"mlx_lm.server._run_http_server lacks {missing}; the pin moved")


def serve(args, module):
    """Run the upstream `main()` with the HTTP seam routed through the probe handler."""
    # The governor closes the loop from SoC pressure to the batch sizes the
    # slot waves run at; MLX_OMARCHY_THERMAL_STEP=0 installs none, and the
    # /health block then reports the bare reading with no ceiling.
    governor = install_thermal_governor(module)
    sys.stderr.write(f"g29-governor={'installed' if governor else 'off (kill switch)'}\n")
    sys.stderr.flush()
    handler = probe_handler_class(module.APIHandler, governor)
    upstream_http = module._run_http_server
    upstream_run = module.run

    def run_http_server(host, port, response_generator, *rest, **kwargs):
        # 0.31.3's run() drops its own classes here; install ours unless a pin that forwards
        # them already chose (the same classes, through `run` below).
        kwargs.setdefault("server_class", SlotServer)
        kwargs.setdefault("handler_class", handler)
        return upstream_http(host, port, response_generator, *rest, **kwargs)

    def run(host, port, model_provider):
        return upstream_run(host, port, model_provider, server_class=SlotServer, handler_class=handler)

    module._run_http_server = run_http_server
    module.run = run
    sys.argv = server_argv(args)
    module.main()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="local MLX-LM snapshot served by the pinned process")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="0 lets the kernel pick; the bound port is reported on stderr")
    parser.add_argument("--prompt-cache-size", type=int, default=1, help="retained sequences; 1 keeps the shared prefix")
    parser.add_argument("--decode-concurrency", type=int, default=16, help="completion batch size (the slot ceiling)")
    parser.add_argument("--prompt-concurrency", type=int, default=16, help="prefill batch size")
    args = parser.parse_args(argv)
    if (
        min(args.port, args.prompt_cache_size, args.decode_concurrency, args.prompt_concurrency) < 0
        or args.port > 65535
        or min(args.prompt_cache_size, args.decode_concurrency, args.prompt_concurrency) < 1
    ):
        parser.error("port must be 0..65535; prompt-cache-size, decode-concurrency and prompt-concurrency must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    import mlx_lm.server as module

    check_upstream(module)
    serve(args, module)


if __name__ == "__main__":
    main()
