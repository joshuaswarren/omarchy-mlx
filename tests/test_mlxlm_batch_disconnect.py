"""A lost SSE connection must not keep an MLX-LM batch slot busy."""
from collections import deque
from io import BytesIO
import json
from queue import Queue
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tests.test_apply_mlxlm_series import VERSIONS, _apply, _pristine_venv
from tests.test_mlxlm_ids_probe import _fake_tokenizer_utils, _mlxlm_server
from tests.test_mlxlm_interactive_priority import load_server


@pytest.fixture(scope="module", params=VERSIONS)
def source(request, tmp_path_factory):
    root = _pristine_venv(tmp_path_factory.mktemp("disconnect"), request.param)
    result = _apply(root)
    assert result.returncode == 0, result.stdout[-400:] + result.stderr[-400:]
    return root / "lib/python3.11/site-packages/mlx_lm/server.py"


@pytest.fixture
def server(source, monkeypatch):
    return load_server(source, monkeypatch)


@pytest.mark.parametrize("fail_at", ["headers", "keepalive"])
def test_disconnect_before_first_token(server, fail_at):
    body = b'{"prompt":"hi","stream":true}'
    sock = Mock()
    sock.makefile.return_value = BytesIO(
        b"POST /v1/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body) + body
    )

    def send(data):
        if fail_at == "headers":
            raise ConnectionResetError()
        if data.startswith(b": keepalive"):
            raise BrokenPipeError()
        if sock.sendall.call_count > 1:
            pytest.fail("retried a write to the broken stream")

    sock.sendall.side_effect = send
    ctx = Mock()

    def generate(request, args, progress_callback):
        def responses():
            progress_callback(1, 8)
            pytest.fail("continued generation after a broken stream")
            yield
        return ctx, responses()

    cli = NS(allowed_origins=[], num_draft_tokens=0, max_tokens=8, temp=0.0,
             top_p=1.0, top_k=0, min_p=0.0)
    server.APIHandler(NS(cli_args=cli, generate=generate), sock, ("fixture", 0), None,
                      system_fingerprint="fixture")
    ctx.stop.assert_called_once_with()
    assert b"text/event-stream" in sock.sendall.call_args_list[0].args[0]
    assert sock.sendall.call_count == (1 if fail_at == "headers" else 2)


@pytest.mark.parametrize("stream,disconnect", [(True, True), (True, False), (False, False)])
def test_keepalive_while_buffering_tool_arguments(server, monkeypatch, stream, disconnect):
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": stream}).encode()
    sock = Mock()
    sock.makefile.return_value = BytesIO(
        b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body) + body
    )
    ticks, pings = [], []

    def send(data):
        if data.startswith(b":"):
            assert data == b": keepalive\n\n"
            pings.append(ticks[-1])
            if disconnect:
                raise BrokenPipeError()

    sock.sendall.side_effect = send
    ctx = Mock(prompt=[1], prompt_cache_count=0, initial_state="normal")
    ctx.tool_parser.return_value = {"name": "lookup", "arguments": {"count": 6}}
    monkeypatch.setattr(server, "time", NS(time=lambda: 1000, monotonic=lambda: ticks[-1]))
    # 0.31 passes the state on each response. 0.32 classifies it on receipt.
    if hasattr(server, "TextStateMachine"):
        monkeypatch.setattr(server, "TextStateMachine", NS(step=lambda s, text: (s, text, "tool")))

    def generate(request, args, progress_callback):
        def responses():
            for t in (0, 0.5, 0.99, 1, 1.5, 2):
                ticks.append(t)
                yield NS(text="part", state="tool", token=1, finish_reason=None)
        return ctx, responses()

    cli = NS(allowed_origins=[], num_draft_tokens=0, max_tokens=8, temp=0.0,
             top_p=1.0, top_k=0, min_p=0.0)
    server.APIHandler(NS(cli_args=cli, generate=generate), sock, ("fixture", 0), None,
                      system_fingerprint="fixture")
    ctx.stop.assert_called_once_with()
    wire = b"".join(c.args[0] for c in sock.sendall.call_args_list)
    assert b"part" not in wire
    if disconnect:
        assert pings == [1] and len(ticks) == 4
        assert sock.sendall.call_count == 2  # headers, then one failed comment
        ctx.tool_parser.assert_not_called()
    else:
        assert pings == ([1, 2] if stream else [])
        ctx.tool_parser.assert_called_once()
        assert ctx.tool_parser.call_args.args[0] == "part" * 6
        assert wire.count(b'"lookup"') == 1


@pytest.mark.parametrize("stop_at,expected", [
    ("queued", 0), ("waiting", 0), ("prefill", 1), ("decode", 2),
    ("distributed", 4), ("finished", 2),
])
def test_cancelled_row_leaves_its_peer_running(server, monkeypatch, stop_at, expected):
    """Stop inside a four-step window, with another client still generating."""
    steps, removed, events = [], [], []
    peer, later = Queue(), Queue()

    class Client(Queue):
        def put(self, item):
            if isinstance(item, server.GenerationContext):
                self.ctx = item
                if stop_at == "queued":
                    self.ctx.stop()
            elif isinstance(item, tuple) and stop_at in ("prefill", "distributed"):
                self.ctx.stop()
            elif isinstance(item, server.Response) and stop_at == "decode":
                self.ctx.stop()
            elif item is None and stop_at == "finished":
                self.ctx.stop()  # the HTTP handler's normal finally block
            super().put(item)

    client = Client()

    class Batch:
        def __init__(self, *args, **kwargs):
            self.rows = set()

        def insert_segments(self, segments, **kwargs):
            uid = segments[0][0][0]
            if uid == 3 and stop_at in ("distributed", "finished"):
                assert len(steps) == 4  # the scheduling window ran to completion
            self.rows.add(uid)
            return [uid]

        def next(self):
            if not self.rows:
                return [], []
            prompts, tokens = [], []
            if stop_at == "waiting" and not steps:
                # Still queued behind the peer. No progress for this row.
                client.ctx.stop()
                steps.append({2})
            else:
                steps.append(self.rows.copy())
            for uid in sorted(steps[-1]):
                if uid == 1 and len(steps) == 1:
                    prompts.append(NS(uid=uid, progress=(1, 3), end_of_segment=False))
                    continue
                done = (
                    uid == 3
                    or (uid == 2 and len(steps) == 5)
                    or (uid == 1 and stop_at == "finished")
                )
                tokens.append(NS(uid=uid, token=uid, logprobs={uid: NS(item=lambda: 0.0)},
                                 finish_reason="length" if done else None, all_tokens=[uid],
                                 prompt_cache=[], current_state="normal", match_sequence=None))
                if done:
                    self.rows.remove(uid)
            return prompts, tokens

        def extract_cache(self, ids):
            return {}

        def remove(self, uids):
            removed.extend(uids)
            self.rows.difference_update(uids)

        def close(self):
            pass

    server.BatchGenerator = Batch
    # The managed probe flushes a partial ID list exactly once at remove().
    monkeypatch.setitem(sys.modules, "mlx_lm", ModuleType("mlx_lm"))
    monkeypatch.setitem(sys.modules, "mlx_lm.tokenizer_utils", _fake_tokenizer_utils())
    _mlxlm_server.install_ids_probe(server, emit=events.append)
    server.Thread = Mock()  # Step the real request loop synchronously.
    server._make_sampler = server._make_logits_processors = lambda *args: None
    tokenizer = NS(has_thinking=False, has_tool_calling=False, tool_parser=None,
                   detokenizer=NS(add_token=lambda t: None, last_segment="ok"))
    cli = NS(decode_concurrency=2, prompt_concurrency=2, prefill_step_size=1,
             prompt_cache_bytes=None, kv_bits=None, kv_group_size=64, quantized_kv_start=0)
    provider = NS(load_default=lambda: None, reset=lambda: None, cli_args=cli,
                  load=lambda *args: (None, tokenizer), model_key="m",
                  request_key=lambda *args: "m", is_batchable=True)
    cache = NS(fetch_nearest_cache=lambda key, prompt: (None, prompt),
               insert_cache=lambda *args, **kwargs: None)
    worker = server.ResponseGenerator(provider, cache)
    worker._time_budget = range(4)
    worker._log_cache_stats = lambda: None
    worker._tokenize = lambda tokenizer, prompt, args: (prompt, [prompt], ["user"], "normal")
    worker._make_state_machine = lambda *args: (None, None)
    if stop_at == "distributed":
        worker._is_distributed = True
        server.mx = Mock()
        server.mx.random.state = [0]
        worker._share_object = lambda value: value

    args = NS(model=NS(model="m", adapter=None, draft=None), seed=None, stop_words=[],
              max_tokens=8, top_logprobs=0, logprobs=False)
    jobs = deque([(client, [1, 4, 5], args), (peer, [2], args), None, (later, [3], args), None, None])

    def next_request(timeout):
        if jobs:
            return jobs.popleft()
        worker._stop = True
        return None

    worker._next_request = next_request
    worker._generate()

    assert sum(1 in step for step in steps) == expected
    assert removed == ([] if stop_at == "finished" else [1])
    for queue, tokens in [(peer, [2] * 5), (later, [3])]:
        assert [r.token for r in queue.queue if isinstance(r, server.Response)] == tokens
        assert queue.queue[-1] is None
    assert [event["ids"] for event in events if event["ids"][0] == 1] == (
        [[1] * (expected - 1)] if expected > 1 else []
    )
