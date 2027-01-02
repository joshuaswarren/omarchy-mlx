"""Regression tests for scripts/pair_memory_turns.py API parameter wiring (#3287)."""
from __future__ import annotations

import http.server
import importlib.util
import json
import sys
import threading
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_turns_module():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location(
        "pair_memory_turns_under_test", SCRIPTS_DIR / "pair_memory_turns.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_call_uses_common_runtime_path_and_wait_turn_completes(tmp_path):
    mod = _load_turns_module()
    import pair_memory_common

    assert mod.call is pair_memory_common.call

    seen = {"heartbeats": 0, "gets": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            body = json.loads(raw.decode("utf-8"))
            if self.path == "/api/conversations":
                resp = {"id": "conv-1"}
            elif self.path == "/api/conversations/conv-1/heartbeat":
                seen["heartbeats"] += 1
                resp = {"ok": True, "turn_id": body.get("turn_id")}
            else:
                self.send_response(404)
                self.end_headers()
                return
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/api/conversations/conv-1":
                seen["gets"] += 1
                status = "complete" if seen["gets"] >= 1 else "running"
                resp = {
                    "messages": [
                        {
                            "role": "assistant",
                            "turn_id": "turn-1",
                            "status": status,
                            "content": "hello",
                        }
                    ]
                }
                payload = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        runtime_file = tmp_path / "application.json"
        runtime_file.write_text(
            json.dumps({"port": port, "cookie": "sid=abc", "csrf": "tok-123"})
        )

        created = mod.call(
            "POST", "/api/conversations", {"save": False}, runtime_path=str(runtime_file)
        )
        assert created == {"id": "conv-1"}

        msg = mod.wait_turn("conv-1", "turn-1", str(runtime_file), timeout_s=10)
        assert msg is not None
        assert msg["status"] == "complete"
        assert msg["content"] == "hello"

        # Exercise heartbeat_loop directly with a short wait event so we verify runtime_path wiring
        stop = threading.Event()
        gaps = []

        class ImmediateEvent:
            def __init__(self):
                self._calls = 0

            def wait(self, _timeout):
                self._calls += 1
                return self._calls > 1

        mod.heartbeat_loop("conv-1", "turn-1", str(runtime_file), ImmediateEvent(), gaps)
        assert seen["heartbeats"] == 1
        assert len(gaps) == 1
        assert not stop.is_set()
    finally:
        server.shutdown()
        server.server_close()
