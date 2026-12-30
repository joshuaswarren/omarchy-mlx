#!/usr/bin/env python3
"""Pinned MLX-LM server for the eGPU slot benchmark, with a trace probe.

The device pin (`MLX_OMARCHY_DEVICE_INDEX`), the foreign ICD switch and
`VK_DRIVER_FILES` are inherited from the environment and must be set before
this process imports mlx. The upstream parser is kept whole: only `run` is
routed through a handler that adds two read-only routes beside the upstream
ones, so the wire contract a slot sees is the pinned server's own.

- `GET /g29/trace` returns this process's `MlxOmarchyTraceSnapshot` by field
  name (overlay/mlx/backend/omarchy/trace.h), read through the same C ABI
  `scripts/ab_dispatch_census.py` uses.
- `GET /g29/cache` returns the retained prompt-cache sequence count and bytes.

The snapshot counter lives in this process, so the benchmark driver reads it
over HTTP before and after every wave instead of loading libmlx itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import ThreadingHTTPServer

# Order of MlxOmarchyTraceSnapshot. New fields are appended upstream; the
# buffer is sized from the library, so a longer snapshot is truncated here
# rather than misread.
TRACE_FIELDS = (
    "gpu_primitive_dispatches",
    "vk_submissions",
    "vk_buffer_copies",
    "vk_buffer_fills",
    "vk_compute_dispatches",
    "omarchy_finalize_calls",
    "commit_calls_with_work",
    "commit_calls_noop",
    "barriers_emitted",
    "barriers_skipped",
    "barriers_compute_scoped",
)
COMPUTE_DISPATCHES_INDEX = 4


class SlotServer(ThreadingHTTPServer):
    """Upstream server class with a listen backlog that admits a whole wave.

    http.server's default backlog is five; sixteen slots connecting at once
    overflow it and the kernel drops a SYN, which the client retries after a
    full second. That stall would land inside the measured wave.
    """

    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128


def read_trace(snapshot, fields):
    """Map a ctypes uint64 buffer of `fields` slots onto TRACE_FIELDS."""
    return {name: int(snapshot[i]) for i, name in enumerate(TRACE_FIELDS) if i < fields}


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


def send_json(handler, payload):
    body = json.dumps(payload).encode("utf-8")
    handler._set_completion_headers(200)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
    handler.wfile.flush()


def probe_handler_class(api_handler):
    """Subclass the pinned APIHandler with the two read-only probe routes."""

    class ProbeHandler(api_handler):
        def do_GET(self):
            if self.path == "/g29/trace":
                send_json(self, trace_snapshot())
                return
            if self.path == "/g29/cache":
                cache = self.response_generator.prompt_cache
                send_json(self, {"sequences": len(cache), "bytes": cache.nbytes})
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


def serve(args, module):
    """Run the upstream `main()` with `run` routed through the probe handler."""
    handler = probe_handler_class(module.APIHandler)
    upstream_run = module.run

    def run(host, port, model_provider):
        upstream_run(host, port, model_provider, server_class=SlotServer, handler_class=handler)

    module.run = run
    sys.argv = server_argv(args)
    module.main()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="local MLX-LM snapshot served by the pinned process")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--prompt-cache-size", type=int, default=1, help="retained sequences; 1 keeps the shared prefix")
    parser.add_argument("--decode-concurrency", type=int, default=16, help="completion batch size (the slot ceiling)")
    parser.add_argument("--prompt-concurrency", type=int, default=16, help="prefill batch size")
    args = parser.parse_args(argv)
    if min(args.port, args.prompt_cache_size, args.decode_concurrency, args.prompt_concurrency) < 1 or args.port > 65535:
        parser.error("port, prompt-cache-size, decode-concurrency and prompt-concurrency must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    import mlx_lm.server as module

    serve(args, module)


if __name__ == "__main__":
    main()
