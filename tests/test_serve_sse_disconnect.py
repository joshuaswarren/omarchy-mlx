"""SSE stream close behavior under client disconnect (row R78).

Pins the real close chain for a client that aborts a streaming
/v1/chat/completions mid-flight:

- the handler's ``finally: ctx.stop()`` marks the request so generation
  actually halts instead of burning to max_tokens on a dead socket
  (the generation thread checks ``ctx._should_stop`` per token in both the
  batched loop and ``_serve_single``);
- the per-request generation iterator is closed (GeneratorExit reaches the
  ``stream_generate`` wrapper);
- the HTTP server stays healthy for the next request; and
- with the managed shim's ids-probe installed, the disconnect flushes a
  ``generation_client_disconnected`` PROBE event carrying the partial ids.

The driver runs the REAL ``ResponseGenerator`` generation thread and the
REAL ``APIHandler`` over a REAL socket on the interpreter's installed
``mlx_lm`` (the pinned series); only the model, tokenizer and
``stream_generate`` are faked — the same seam the serve shim hooks. No
weights and no network needed; the module skips when the interpreter has
no usable ``mlx_lm.server`` / ``mlx.core``.
"""

import json
import pathlib
import subprocess
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
SERVE_DIR = REPO / "serve"

DRIVER = r"""
import argparse, json, os, socket, struct, sys, threading, time

serve_dir, out_file = sys.argv[1], sys.argv[2]
sys.path.insert(0, serve_dir)

import mlx.core as mx
import mlx_lm.server as sm
from mlx_lm.generate import GenerationResponse
import mlx_omarchy_serve._mlxlm_server as shim

STATE = {"gen_yielded": 0, "gen_closed": 0, "ctxs": [], "events": [],
         "permits": threading.Semaphore(0)}

TOKENS_PER_RESPONSE = 400
# The fake model produces GATE_TOKENS tokens free, then every further token
# needs an explicit permit from the driver — deterministic stepping, no
# wall-clock cadence.
GATE_TOKENS = 8


def fake_stream_generate(**kwargs):
    produced = 0
    try:
        for i in range(TOKENS_PER_RESPONSE):
            if produced >= GATE_TOKENS:
                STATE["permits"].acquire(timeout=60)
            produced += 1
            STATE["gen_yielded"] += 1
            yield GenerationResponse(
                text=f"tok{i} ",
                token=i % 512,
                from_draft=False,
                logprobs=mx.zeros((512,)),
                prompt_tokens=3,
                prompt_tps=1.0,
                generation_tokens=i + 1,
                generation_tps=1.0,
                peak_memory=0.0,
                finish_reason=None,
            )
    finally:
        STATE["gen_closed"] += 1


# Same seam the shim installs its probe on.
sm.stream_generate = fake_stream_generate


class FakeTokenizer:
    has_chat_template = True
    has_tool_calling = False
    has_thinking = False
    structural_markers = []
    response_transitions = {}
    response_initial_state = None
    eos_token_ids = [0]
    tool_parser = staticmethod(lambda text, tools=None: [])
    detokenizer = None

    def apply_chat_template(self, messages, **kw):
        return [1, 2, 3]

    def encode(self, text, **kw):
        return [ord(c) for c in text] or [0]


class FakeModel:
    layers = []

    def make_cache(self):
        return []


class FakeProvider:
    is_batchable = False
    is_distributed = False
    model_key = "fake"
    model = FakeModel()
    tokenizer = FakeTokenizer()
    processor = None
    draft_model = None

    def __init__(self):
        self.cli_args = argparse.Namespace(
            model="/tmp/fake",
            adapter_path=None,
            draft_model=None,
            trust_remote_code=False,
            chat_template=None,
            chat_template_args={},
            allowed_origins=["*"],
            num_draft_tokens=0,
            max_tokens=64,
            temp=0.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            prompt_cache_size=0,
            prompt_cache_bytes=None,
            prefill_step_size=2048,
            kv_bits=None,
            kv_group_size=64,
            quantized_kv_start=0,
            decode_concurrency=1,
            prompt_concurrency=1,
            pipeline=False,
        )

    def load_default(self):
        pass

    def load(self, *a):
        return self.model, self.tokenizer

    def reset(self):
        pass


provider = FakeProvider()
rg = sm.ResponseGenerator(provider, sm.LRUPromptCache(provider.cli_args.prompt_cache_size))

_orig_generate = rg.generate


def wrapped_generate(*a, **k):
    ctx, it = _orig_generate(*a, **k)
    STATE["ctxs"].append(ctx)
    return ctx, it


rg.generate = wrapped_generate

httpd = sm.ThreadingHTTPServer(
    ("127.0.0.1", 0),
    lambda *a, **k: sm.APIHandler(rg, system_fingerprint="r78-test", *a, **k),
)
port = httpd.server_address[1]
threading.Thread(target=httpd.serve_forever, daemon=True).start()


def raw_sse_request():
    # Open a real streaming POST; return the socket once 2 data events arrive.
    s = socket.create_connection(("127.0.0.1", port), timeout=15)
    body = json.dumps({
        "model": "default_model",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "max_tokens": TOKENS_PER_RESPONSE,
    }).encode()
    s.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
    )
    buf = b""
    deadline = time.time() + 15
    while buf.count(b"data:") < 3:
        if time.time() > deadline:
            s.close()
            raise RuntimeError(f"timed out waiting for SSE chunks; got {buf[:300]!r}")
        buf += s.recv(65536)
    return s


def abort(sock):
    # RST-style abort: the next server write fails immediately.
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                    struct.pack("ii", 1, 0))
    sock.close()


def wait_for(pred, timeout=10.0, what="condition"):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.05)
    return False


def drive_disconnect_leg(leg_index):
    # One request/abort leg. Deterministic: the client only aborts after
    # observing 3 SSE chunks (3 forwarded tokens); then a bounded permit
    # grant forces the next wfile.write onto the dead socket, which is what
    # runs ctx.stop() in the handler's finally. After the iterator is closed
    # we grant more permits — if any consumer were still pulling, the token
    # count would grow. It must not.
    n_ctx = len(STATE["ctxs"])
    sock = raw_sse_request()
    abort(sock)
    STATE["permits"].release(4)
    ok_ctx = wait_for(lambda: len(STATE["ctxs"]) > n_ctx
                      and STATE["ctxs"][n_ctx]._should_stop, what="ctx.stop()")
    ok_closed = wait_for(
        lambda: STATE["gen_closed"] >= leg_index, what="generator close")
    frozen = STATE["gen_yielded"]
    STATE["permits"].release(10)
    time.sleep(0.5)
    return {"ctx_stopped": ok_ctx, "gen_closed": ok_closed,
            "gen_yielded": frozen,
            "gen_yielded_after_extra_permits": STATE["gen_yielded"]}


result = {"legs": []}

# ---- leg 1: plain disconnect -------------------------------------------
result["legs"].append({"leg": "disconnect", **drive_disconnect_leg(1)})

# ---- leg 2: shim ids-probe disconnect receipt --------------------------
shim.install_ids_probe(sm, emit=lambda ev: STATE["events"].append(dict(ev)))
leg2 = drive_disconnect_leg(2)
ok_event = wait_for(
    lambda: any(e.get("event") == "generation_client_disconnected"
                for e in STATE["events"]),
    what="generation_client_disconnected")
result["legs"].append({
    "leg": "shim_probe",
    **leg2,
    "event_seen": ok_event,
    "events": STATE["events"],
})

# ---- leg 3: server still healthy ----------------------------------------
try:
    s3 = socket.create_connection(("127.0.0.1", port), timeout=10)
    s3.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
    resp = b""
    while b"\r\n\r\n" not in resp or not resp.rstrip().endswith(b"0\r\n\r\n") and b"}" not in resp:
        chunk = s3.recv(65536)
        if not chunk:
            break
        resp += chunk
    s3.close()
    healthy = b"200" in resp.split(b"\r\n", 1)[0]
except Exception:
    healthy = False
result["legs"].append({"leg": "health", "healthy": healthy, "raw": resp[:200].decode(errors="replace")})

httpd.shutdown()
rg.stop_and_join()
httpd.server_close()

with open(out_file, "w") as fh:
    json.dump(result, fh)
os._exit(0)
"""


def _probe_available() -> bool:
    r = subprocess.run(
        [sys.executable, "-c",
         "import mlx.core, mlx_lm.server; import mlx_lm.generate"],
        capture_output=True, text=True, timeout=120,
    )
    return r.returncode == 0


class TestSSEDisconnect(unittest.TestCase):
    def setUp(self):
        if not _probe_available():
            self.skipTest("interpreter has no usable mlx/mlx_lm")

    def _drive(self) -> dict:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            driver_py = pathlib.Path(td) / "driver.py"
            out_file = pathlib.Path(td) / "result.json"
            driver_py.write_text(DRIVER)
            r = subprocess.run(
                [sys.executable, str(driver_py), str(SERVE_DIR), str(out_file)],
                capture_output=True, text=True, timeout=180,
            )
            if r.returncode != 0 or not out_file.exists():
                self.fail(
                    f"driver failed rc={r.returncode}\n"
                    f"stdout: {r.stdout[-800:]}\nstderr: {r.stderr[-1600:]}"
                )
            return json.loads(out_file.read_text())

    def test_disconnect_closes_stream_and_stops_generation(self):
        result = self._drive()
        legs = {leg["leg"]: leg for leg in result["legs"]}

        d = legs["disconnect"]
        self.assertTrue(d["ctx_stopped"],
                        "ctx.stop() never ran: handler did not see the disconnect")
        self.assertTrue(d["gen_closed"],
                        "generation iterator was never closed after disconnect")
        # The model had 400 tokens to burn: at most the 8 free tokens plus
        # the 4 permits granted at abort may be produced.
        self.assertLessEqual(d["gen_yielded"], 12,
                             f"generation kept burning after disconnect: "
                             f"{d['gen_yielded']} tokens")
        # After the iterator closed we granted 10 more permits; a consumer
        # that had not stopped would pull them.
        self.assertEqual(d["gen_yielded"],
                         d["gen_yielded_after_extra_permits"],
                         "generation resumed after the iterator was closed")

        s = legs["shim_probe"]
        self.assertTrue(s["event_seen"],
                        f"no generation_client_disconnected event: {s['events']}")
        ev = next(e for e in s["events"]
                  if e.get("event") == "generation_client_disconnected")
        self.assertGreaterEqual(ev.get("n", 0), 3,
                                "disconnect event carried fewer partial "
                                "token ids than the client already received")

        self.assertTrue(legs["health"]["healthy"],
                        f"server not healthy after disconnects: {legs['health']}")

    def test_disconnect_does_not_wedge_next_stream(self):
        """A second client streams normally after the first aborts."""
        result = self._drive()
        # The shim leg already opened a second stream and its probe captured
        # tokens for it — if the second stream had wedged, leg 2's disconnect
        # event would carry zero tokens.
        s = next(leg for leg in result["legs"] if leg["leg"] == "shim_probe")
        ev = next(e for e in s["events"]
                  if e.get("event") == "generation_client_disconnected")
        self.assertGreaterEqual(ev["n"], 3,
                                "second stream produced no tokens after first abort")


if __name__ == "__main__":
    unittest.main()
