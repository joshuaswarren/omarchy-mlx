"""Drive the patched mlx-lm HTTP server with a deterministic, device-free model.

Set MLX_LM_SERVER_SOURCE to mlx-lm 0.31.3's mlx_lm/server.py (pristine or
already patched). No model downloads or GPU are needed.
"""
import importlib.util
import json
import os
import subprocess
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS

import pytest


@pytest.fixture
def server(tmp_path, monkeypatch):
    source = os.getenv("MLX_LM_SERVER_SOURCE")
    if not source:
        installed = importlib.util.find_spec("mlx_lm")
        if installed is None:
            pytest.skip("set MLX_LM_SERVER_SOURCE to the pinned mlx-lm 0.31.3 server.py")
        source = Path(installed.origin).with_name("server.py")
    path = tmp_path / "mlx_lm" / "server.py"
    path.parent.mkdir()
    path.write_bytes(Path(source).read_bytes())
    if "class _InteractiveQueue" not in path.read_text():
        patch = Path(__file__).resolve().parents[1] / "patches/mlx-lm-interactive-priority.patch"
        subprocess.run(["patch", "--fuzz=0", "-p1", "-i", str(patch)], cwd=tmp_path, check=True)
    return load_server(path, monkeypatch)


def load_server(path, monkeypatch):
    """Import either pinned server with the device and model loaders stubbed."""
    def stub(name, **attrs):
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    group = NS(size=lambda: 1, rank=lambda: 0)
    core = stub("mlx.core", __version__="fixture", distributed=NS(init=lambda: group),
                clear_cache=lambda: None,
                default_device=lambda: None, default_stream=lambda _: None,
                device_info=lambda: {"architecture": "fixture"})
    stub("mlx", core=core)
    stub("huggingface_hub", scan_cache_dir=None)
    pkg = "_priority_fixture"
    stub(pkg, __path__=[])
    stub(f"{pkg}._version", __version__="fixture")
    stub(f"{pkg}.generate", BatchGenerator=None, SequenceStateMachine=None, stream_generate=None,
         DEFAULT_QUANTIZED_KV_START=0, TextStateMachine=None,
         make_stop_sequences=None, make_text_state_machine=None)
    stub(f"{pkg}.tokenizer_utils", StreamingDetokenizer=object)
    stub(f"{pkg}.models", __path__=[])
    stub(f"{pkg}.models.cache", LRUPromptCache=None, make_prompt_cache=lambda _: [])
    stub(f"{pkg}.sample_utils", make_logits_processors=lambda *a, **kw: [], make_sampler=lambda *a, **kw: None)
    stub(f"{pkg}.utils", _parse_size=None, load=None, sharded_load=None,
         maybe_set_recommended_wired_limit=None)
    name = f"{pkg}.server"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("boundary", ["prefill", "decode"])
@pytest.mark.parametrize("priority_enabled", [False, True], ids=["serial", "priority"])
def test_background_overlap(server, boundary, priority_enabled):
    order = []
    bg_ready = threading.Event()
    fg_queued = threading.Event()
    release = threading.Event()
    count = 8
    tokenizer = NS(has_thinking=False, has_tool_calling=False, tool_parser=None,
                   eos_token_id=99, encode=lambda _: [3])
    cli = NS(interactive_priority=priority_enabled, prefill_step_size=4, max_tokens=8,
             model="fixture", draft_model=None, temp=0.0, top_p=1.0, top_k=0, min_p=0.0,
             num_draft_tokens=0, allowed_origins=["*"])
    provider = NS(cli_args=cli, model=object(), tokenizer=tokenizer, draft_model=None,
                  load_default=lambda: None, model_key="fixture", is_batchable=False)
    provider.load = lambda *_: (provider.model, tokenizer)
    cache = NS(fetch_nearest_cache=lambda _, prompt: (None, prompt), insert_cache=lambda *_: None)
    worker = server.ResponseGenerator(provider, cache)
    worker._log_cache_stats = lambda: None
    worker._tokenize = lambda tokenizer, request, args: ([1 if request.prompt == "bg" else 2], [], [], None)
    worker._make_state_machine = lambda *a, **kw: (
        NS(make_state=lambda: None, match=lambda *_: (None, None, "normal")), {(99,): "stop"}
    )
    original_put = worker.requests.put

    def put(job):
        original_put(job)
        if worker.requests.qsize() == count:
            fg_queued.set()

    worker.requests.put = put

    def token(text, finish_reason=None):
        return NS(text=text, token=1, finish_reason=finish_reason, logprobs=[None, NS(item=lambda: 0.0)])

    def stream_generate(prompt, prompt_progress_callback, **kw):
        if prompt[0] == 2:
            order.append("interactive")
            yield token("f", "length")
            return
        if boundary == "decode":
            bg_ready.set()
            assert release.wait(5)
            yield token("b")
        else:
            bg_ready.set()
            assert release.wait(5)
            prompt_progress_callback(4, 8)
            yield token("b")
        for _ in range(count):
            yield token("b")
        order.append("background-finished")
        yield token("b", "length")

    server.stream_generate = stream_generate
    http = server.ThreadingHTTPServer(("127.0.0.1", 0), partial(server.APIHandler, worker, system_fingerprint="fixture"))
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()

    def call(prompt, priority=None, stream=False):
        headers = {"Content-Type": "application/json"}
        if priority:
            headers["X-Darkhorse-Priority"] = priority
        body = json.dumps({"prompt": prompt, "model": "fixture", "stream": stream}).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{http.server_port}/v1/completions", body, headers)
        with urllib.request.urlopen(request, timeout=8) as response:
            if not stream:
                return response.status, json.load(response)["choices"][0]["text"]
            packets = [json.loads(line[6:]) for line in response if line.startswith(b"data: {")]
            return response.status, "".join(p["choices"][0].get("text", "") for p in packets if p["choices"])

    try:
        with ThreadPoolExecutor(count + 1) as clients:
            bg = clients.submit(call, "bg", "p2")
            try:
                assert bg_ready.wait(5)
                fg = [clients.submit(call, "fg", "p0" if i % 2 else None, bool(i % 2)) for i in range(count)]
                assert fg_queued.wait(5)
            finally:
                release.set()
            assert bg.result() == (200, "b" * (count + 2))
            assert [f.result() for f in fg] == [(200, "f")] * count
        if priority_enabled:
            assert order == ["interactive"] * count + ["background-finished"]
        else:
            assert order[0] == "background-finished"
    finally:
        release.set()
        http.shutdown()
        http.server_close()
        thread.join()
        worker.stop_and_join()


def test_queue_keeps_fifo_and_does_not_rebind_model_or_mix_two_samplers(server):
    queue = server._InteractiveQueue()

    def job(name, *, background=False, model="base", temp=0, seed=None):
        return (name, None, NS(background=background, model=model, seed=seed, sampling=NS(temperature=temp)))

    active = job("active", background=True, temp=1)[2]
    bg = job("background", background=True)
    recolor = job("adapter", model="other")
    sampled = job("sampled", temp=1, seed=42)
    first = job("first")
    second = job("second")
    for item in (bg, recolor, sampled, first, second):
        queue.put(item)
    assert queue.take_interactive(active) == first
    assert queue.take_interactive(active) == second
    assert queue.take_interactive(active) is None
    assert [queue.get_nowait() for _ in range(3)] == [recolor, sampled, bg]
