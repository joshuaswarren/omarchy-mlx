"""Thermal-throttle-aware batching caps and prefill rejection (G29).

Verifies that when the thermal state reports ``throttled``, the MLX-LM
continuous batch scheduler reduces ``max_batch_size`` (``completion_batch_size``)
by 50% and rejects new prefill requests until the thermal state clears back to
``nominal``, while letting already-decoding sequences finish.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import io
import json
import os
import queue
import sys
import threading
import time
import types
import unittest
from collections import deque
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from typing import ClassVar
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "serve"))

from mlx_omarchy_serve import _mlxlm_server as shim
from mlx_omarchy_serve import thermal

from omarchy_mlx import managed_batch


def sample(pressure: float) -> thermal.ThermalSample:
    temp = thermal.PRESSURE_NOMINAL_C + pressure * (
        thermal.PRESSURE_CRITICAL_C - thermal.PRESSURE_NOMINAL_C
    )
    return thermal.ThermalSample(
        pressure, temp, "hwmon:macsmc:Tg0j", 3200 if pressure > 0.5 else 1800
    )


def fake_server(step: int | None = 512, decode_concurrency: int = 8,
                prompt_concurrency: int = 4):
    """Minimal fake matching the pinned mlx-lm 0.31.3 scheduler surfaces."""
    mod = types.SimpleNamespace()

    class ResponseGenerator:
        def __init__(self):
            self.cli_args = types.SimpleNamespace(
                prefill_step_size=step,
                decode_concurrency=decode_concurrency,
                prompt_concurrency=prompt_concurrency,
                model="mlx-community/test-model",
            )
            self.requests = queue.Queue()
            self._is_distributed = False
            self.model_provider = types.SimpleNamespace(_omarchy_weights_ready=True)

        def _tokenize(self, tokenizer, request, args):
            return "tokenized"

        def _next_request(self, timeout=None):
            try:
                return self.requests.get_nowait()
            except queue.Empty:
                return None

    class BatchGenerator:
        def __init__(self, *args, completion_batch_size=decode_concurrency,
                     prefill_batch_size=prompt_concurrency,
                     prefill_step_size=step, **kwargs):
            self.completion_batch_size = max(completion_batch_size, prefill_batch_size)
            self.prefill_batch_size = prefill_batch_size
            self.prefill_step_size = prefill_step_size
            self._generation_batch = []
            self._prompt_batch = []
            self._unprocessed_sequences = []
            self.inserted = []
            self.closed = False

        def insert_segments(self, *, segments, **kwargs):
            self.inserted.append(segments)
            return [len(self.inserted)]

        def next(self):
            return [], []

        def close(self):
            self.closed = True

    mod.ResponseGenerator = ResponseGenerator
    mod.BatchGenerator = BatchGenerator
    return mod


class GovernorRejectPrefillTests(unittest.TestCase):
    """Pure BatchGovernor transitions with reject_prefill=True."""

    def test_state_reader_transition_halves_max_batch_size_and_rejects_until_cleared(self):
        current = {"state": thermal.STATE_NOMINAL}
        gov = thermal.BatchGovernor(
            state_reader=lambda: current["state"],
            interval=0,
            reject_prefill=True,
        )
        gov.admit(batch_size=8, prefill_batch_size=4, prefill_step=512)

        nominal = gov.observe()
        self.assertEqual(nominal.state, thermal.STATE_NOMINAL)
        self.assertEqual(nominal.max_batch_size, 8)
        self.assertEqual(nominal.batch_size, 8)
        self.assertEqual(nominal.prefill_batch_size, 4)
        self.assertEqual(nominal.prefill_step, 512)
        self.assertFalse(nominal.reject_prefill)

        current["state"] = thermal.STATE_THROTTLED
        throttled = gov.observe()
        self.assertEqual(throttled.state, thermal.STATE_THROTTLED)
        self.assertEqual(throttled.max_batch_size, 4)
        self.assertEqual(throttled.batch_size, 4)
        self.assertEqual(throttled.prefill_batch_size, 0)
        self.assertEqual(throttled.prefill_step, 256)
        self.assertTrue(throttled.reject_prefill)

        current["state"] = thermal.STATE_NOMINAL
        cleared = gov.observe()
        self.assertEqual(cleared.state, thermal.STATE_NOMINAL)
        self.assertEqual(cleared.max_batch_size, 8)
        self.assertEqual(cleared.prefill_batch_size, 4)
        self.assertEqual(cleared.prefill_step, 512)
        self.assertFalse(cleared.reject_prefill)

    def test_throttled_reduces_max_batch_size_by_50_percent_across_admitted_sizes(self):
        for admitted, expected in ((1, 1), (2, 1), (4, 2), (8, 4), (16, 8), (32, 16)):
            gov = thermal.BatchGovernor(
                state_reader=lambda: thermal.STATE_THROTTLED,
                interval=0,
                reject_prefill=True,
            )
            gov.admit(batch_size=admitted, prefill_batch_size=admitted)
            decision = gov.observe()
            self.assertEqual(decision.state, thermal.STATE_THROTTLED, admitted)
            self.assertEqual(decision.max_batch_size, expected, admitted)
            self.assertEqual(decision.prefill_batch_size, 0, admitted)
            self.assertTrue(decision.reject_prefill, admitted)

    def test_hysteresis_band_keeps_rejecting_prefill_until_state_clears(self):
        band = thermal.PRESSURE_THRESHOLD - thermal.HYSTERESIS / 2
        readings = iter([sample(0.1), sample(0.8), sample(band), sample(0.2)])
        gov = thermal.BatchGovernor(
            sample=lambda: next(readings),
            interval=0,
            reject_prefill=True,
        )
        gov.admit(batch_size=12, prefill_batch_size=4, prefill_step=512)

        d0 = gov.observe()
        self.assertEqual((d0.state, d0.max_batch_size, d0.reject_prefill), ("nominal", 12, False))

        d1 = gov.observe()
        self.assertEqual((d1.state, d1.max_batch_size, d1.reject_prefill), ("throttled", 6, True))

        d2 = gov.observe()
        self.assertEqual((d2.state, d2.max_batch_size, d2.reject_prefill), ("throttled", 6, True))

        d3 = gov.observe()
        self.assertEqual((d3.state, d3.max_batch_size, d3.reject_prefill), ("nominal", 12, False))

    def test_critical_state_caps_to_one_and_rejects_prefill(self):
        current = {"state": thermal.STATE_CRITICAL}
        gov = thermal.BatchGovernor(
            state_reader=lambda: current["state"],
            interval=0,
            reject_prefill=True,
        )
        gov.admit(batch_size=8, prefill_batch_size=4)
        crit = gov.observe()
        self.assertEqual((crit.state, crit.max_batch_size, crit.prefill_batch_size, crit.reject_prefill),
                         ("critical", 1, 0, True))
        current["state"] = thermal.STATE_THROTTLED
        throt = gov.observe()
        self.assertEqual((throt.state, throt.max_batch_size, throt.prefill_batch_size, throt.reject_prefill),
                         ("throttled", 4, 0, True))
        current["state"] = thermal.STATE_NOMINAL
        nom = gov.observe()
        self.assertEqual((nom.state, nom.max_batch_size, nom.prefill_batch_size, nom.reject_prefill),
                         ("nominal", 8, 4, False))

    def test_state_reader_boundary_validation(self):
        with self.assertRaises(ValueError):
            thermal.BatchGovernor(
                sample=lambda: sample(0.1),
                state_reader=lambda: thermal.STATE_NOMINAL,
            )
        gov = thermal.BatchGovernor(state_reader=lambda: "melting", interval=0)
        with self.assertRaises(ValueError):
            gov.observe()


class SchedulerRejectPrefillTests(unittest.TestCase):
    """MLX-LM continuous batch scheduler hooks under thermal transitions."""

    def test_scheduler_halves_max_batch_size_and_rejects_prefill_until_cleared(self):
        current = {"state": thermal.STATE_NOMINAL}
        mod = fake_server(step=512, decode_concurrency=8, prompt_concurrency=4)
        gov = shim.install_thermal_governor(
            mod,
            reject_prefill=True,
            state_reader=lambda: current["state"],
            interval=0,
        )
        self.assertIsNotNone(gov)
        gen = mod.ResponseGenerator()

        # Nominal: admits request and keeps full max_batch_size=8.
        rq1 = queue.Queue()
        job1 = (rq1, "req1", "args1")
        gen.requests.put(job1)
        self.assertIs(gen._next_request(), job1)
        batch = mod.BatchGenerator(completion_batch_size=8, prefill_batch_size=4,
                                   prefill_step_size=512)
        self.assertEqual(batch.completion_batch_size, 8)
        self.assertEqual(batch.max_batch_size, 8)
        self.assertEqual(batch.prefill_batch_size, 4)
        self.assertEqual(batch.insert_segments(segments=[[1, 2]]), [1])
        batch._generation_batch.append("decoding-1")

        # Transition to throttled: max_batch_size drops 50% (8 -> 4), prefill rejected
        # even though only 1/4 decode slots are occupied.
        current["state"] = thermal.STATE_THROTTLED
        rq2 = queue.Queue()
        gen.requests.put((rq2, "req2", "args2"))
        self.assertIsNone(gen._next_request())
        self.assertEqual(batch.completion_batch_size, 4)
        self.assertEqual(batch.max_batch_size, 4)
        self.assertEqual(batch.prefill_batch_size, 0)
        self.assertEqual(batch.prefill_step_size, 256)

        err = rq2.get_nowait()
        self.assertIsInstance(err, thermal.ThermalPrefillRejectedError)
        self.assertEqual(err.state, thermal.STATE_THROTTLED)
        self.assertEqual(err.max_batch_size, 4)
        self.assertFalse(hasattr(gen, "_omarchy_held"))

        # Direct tokenization and batch insertion also refuse while throttled.
        with self.assertRaises(thermal.ThermalPrefillRejectedError):
            gen._tokenize(None, None, None)
        with self.assertRaises(thermal.ThermalPrefillRejectedError):
            batch.insert_segments(segments=[[3, 4]])
        # Already-decoding batch continues stepping cleanly.
        self.assertEqual(batch.next(), ([], []))
        self.assertEqual(len(batch.inserted), 1)

        # Clear back to nominal: max_batch_size restores to 8 and new prefill succeeds.
        current["state"] = thermal.STATE_NOMINAL
        rq3 = queue.Queue()
        job3 = (rq3, "req3", "args3")
        gen.requests.put(job3)
        self.assertIs(gen._next_request(), job3)
        self.assertEqual(batch.completion_batch_size, 8)
        self.assertEqual(batch.max_batch_size, 8)
        self.assertEqual(batch.prefill_batch_size, 4)
        self.assertEqual(batch.prefill_step_size, 512)
        self.assertEqual(gen._tokenize(None, None, None), "tokenized")
        self.assertEqual(batch.insert_segments(segments=[[5, 6]]), [2])

    def test_env_var_enables_reject_prefill_mode(self):
        mod = fake_server(step=512, decode_concurrency=6, prompt_concurrency=2)
        with mock.patch.dict(os.environ, {shim.THERMAL_REJECT_PREFILL_ENV: "1"}), \
                mock.patch.object(thermal, "SAMPLE_INTERVAL_S", 0), \
                mock.patch.object(thermal, "read_sample", return_value=sample(0.8)):
            gov = shim.install_thermal_governor(mod)
            self.assertIsNotNone(gov)
            gen = mod.ResponseGenerator()
            rq = queue.Queue()
            gen.requests.put((rq, "req", "args"))
            self.assertIsNone(gen._next_request())
            err = rq.get_nowait()
            self.assertIsInstance(err, thermal.ThermalPrefillRejectedError)
            batch = mod.BatchGenerator(completion_batch_size=6, prefill_batch_size=2)
            self.assertEqual(batch.max_batch_size, 3)
            self.assertEqual(batch.prefill_batch_size, 0)

    def test_distributed_server_stays_ungoverned_even_with_reject_prefill(self):
        mod = fake_server(step=512, decode_concurrency=8, prompt_concurrency=4)
        shim.install_thermal_governor(
            mod,
            reject_prefill=True,
            state_reader=lambda: thermal.STATE_THROTTLED,
            interval=0,
        )
        gen = mod.ResponseGenerator()
        gen._is_distributed = True
        batch = mod.BatchGenerator(completion_batch_size=8, prefill_batch_size=4)
        rq = queue.Queue()
        job = (rq, "req", "args")
        gen.requests.put(job)
        self.assertIs(gen._next_request(), job)
        self.assertEqual((batch.completion_batch_size, batch.prefill_batch_size), (8, 4))
        self.assertEqual(gen._tokenize(None, None, None), "tokenized")
        self.assertEqual(batch.insert_segments(segments=[[1]]), [1])

    def test_managed_batch_composition_observes_throttle_and_rejects_even_when_full(self):
        current = {"state": thermal.STATE_NOMINAL}
        mod = fake_server(step=512, decode_concurrency=8, prompt_concurrency=4)
        gov = shim.install_thermal_governor(
            mod,
            reject_prefill=True,
            state_reader=lambda: current["state"],
            interval=0,
        )
        managed_batch.install(mod, governor=gov)
        gen = mod.ResponseGenerator()
        self.assertIsNone(gen._next_request())  # establish solo
        batch = mod.BatchGenerator(completion_batch_size=8, prefill_batch_size=4)
        batch._generation_batch.extend(range(8))  # batch completely full

        # Transition to throttled while batch is full: cap drops 8 -> 4 and
        # new arrival is rejected immediately instead of stalling behind full check.
        current["state"] = thermal.STATE_THROTTLED
        rq = queue.Queue()
        gen.requests.put((rq, "req-full", "args"))
        self.assertIsNone(gen._next_request())
        self.assertEqual(batch.completion_batch_size, 4)
        self.assertEqual(batch.max_batch_size, 4)
        err = rq.get_nowait()
        self.assertIsInstance(err, thermal.ThermalPrefillRejectedError)
        self.assertEqual(err.state, thermal.STATE_THROTTLED)
        self.assertEqual(err.max_batch_size, 4)

    def test_http_endpoints_reject_with_503_while_throttled_and_resume_when_cleared(self):
        current = {"state": thermal.STATE_NOMINAL}
        mod = fake_server(step=512, decode_concurrency=8, prompt_concurrency=4)
        gov = shim.install_thermal_governor(
            mod,
            reject_prefill=True,
            state_reader=lambda: current["state"],
            interval=0,
        )
        gen = mod.ResponseGenerator()
        self.assertIsNone(gen._next_request())
        mod.BatchGenerator(completion_batch_size=8, prefill_batch_size=4)

        posted = []

        class Handler:
            def __init__(self, response_generator):
                self.response_generator = response_generator
                self.path = "/health"
                self.wfile = io.BytesIO()
                self.headers = []
                self.status = None

            def send_response(self, status):
                self.status = status

            def send_header(self, key, value):
                self.headers.append((key, value))

            def end_headers(self):
                pass

            def _set_completion_headers(self, status_code=200):
                self.send_response(status_code)

            def do_GET(self):
                raise AssertionError("base do_GET not expected for /health")

            def do_POST(self):
                posted.append(self.path)
                self._set_completion_headers(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')

        http_mod = types.SimpleNamespace(ThreadingHTTPServer=object, APIHandler=Handler)
        captured = {}
        http_mod._run_http_server = lambda *a, handler_class=None, **k: captured.update(
            h=handler_class
        )
        shim.install_health_route(http_mod, gov)
        http_mod._run_http_server("127.0.0.1", 0, gen)
        cls = captured["h"]

        def get_health():
            h = cls(gen)
            h.path = "/health"
            h.do_GET()
            return h.status, json.loads(h.wfile.getvalue())

        def post(path):
            h = cls(gen)
            h.path = path
            h.do_POST()
            return h.status, dict(h.headers), json.loads(h.wfile.getvalue())

        # Nominal: POST succeeds and /health reports nominal + full batch.
        status, _, body = post("/v1/chat/completions")
        self.assertEqual((status, body), (200, {"ok": True}))
        _, health = get_health()
        self.assertEqual(health["state"], "nominal")
        self.assertEqual(health["batch_size"], 8)
        self.assertFalse(health["reject_prefill"])

        # Throttled: both completion endpoints return 503 without calling base do_POST.
        current["state"] = thermal.STATE_THROTTLED
        for path in ("/v1/chat/completions", "/v1/completions"):
            status, hdrs, body = post(path)
            self.assertEqual(status, 503, path)
            self.assertIn("Retry-After", hdrs)
            self.assertEqual(body["error"]["type"], "thermal_throttled")
            self.assertEqual(body["error"]["state"], "throttled")
            self.assertEqual(body["error"]["max_batch_size"], 4)
        self.assertEqual(posted, ["/v1/chat/completions"])
        _, health = get_health()
        self.assertEqual(health["state"], "throttled")
        self.assertEqual(health["batch_size"], 4)
        self.assertEqual(health["prefill_batch_size"], 0)
        self.assertTrue(health["reject_prefill"])
        self.assertEqual(health["queue_depth"], 0)

        # Cleared: POST resumes and /health restores full batch size.
        current["state"] = thermal.STATE_NOMINAL
        status, _, body = post("/v1/chat/completions")
        self.assertEqual((status, body), (200, {"ok": True}))
        self.assertEqual(posted, ["/v1/chat/completions", "/v1/chat/completions"])
        _, health = get_health()
        self.assertEqual(health["state"], "nominal")
        self.assertEqual(health["batch_size"], 8)
        self.assertFalse(health["reject_prefill"])


# --- Real pinned mlx-lm 0.31.3 continuous batch loop integration test ---

class _ScriptedBatch:
    instances: ClassVar[list] = []

    def __init__(self, model, *, completion_batch_size, prefill_batch_size,
                 prefill_step_size, stream=None):
        self.completion_batch_size = max(completion_batch_size, prefill_batch_size)
        self.prefill_batch_size = prefill_batch_size
        self.prefill_step_size = prefill_step_size
        self._generation_batch = []
        self._prompt_batch = []
        self._unprocessed_sequences = deque()
        self.uid_count = 0
        self.release = {}
        self.log = []
        _ScriptedBatch.instances.append(self)

    def insert_segments(self, *, segments, max_tokens, caches, all_tokens,
                        samplers, logits_processors, state_machines):
        self.uid_count += 1
        uid = self.uid_count
        self.release[uid] = threading.Event()
        self._unprocessed_sequences.append(uid)
        self.log.append(("insert", uid))
        return [uid]

    def next(self):
        while self._unprocessed_sequences:
            self._generation_batch.append(self._unprocessed_sequences.popleft())
        time.sleep(0.005)
        responses = []
        for uid in list(self._generation_batch):
            finish = self.release[uid].is_set()
            if finish:
                self._generation_batch.remove(uid)
                self.log.append(("finish", uid))
            responses.append(NS(
                uid=uid, token=7, logprobs={7: NS(item=lambda: -1.0)},
                finish_reason="length" if finish else None,
                current_state="normal", match_sequence=None,
                prompt_cache=[] if finish else None,
                all_tokens=[1, 7] if finish else None,
            ))
        return [], responses

    def extract_cache(self, uids):
        return {}

    def remove(self, uids):
        return {}

    def close(self):
        pass


@pytest.fixture
def pinned_server(tmp_path, monkeypatch):
    source = os.getenv("MLX_LM_SERVER_SOURCE")
    if not source:
        installed = importlib.util.find_spec("mlx_lm")
        if installed is None:
            pytest.skip("set MLX_LM_SERVER_SOURCE to the pinned mlx-lm 0.31.3 server.py")
        source = Path(installed.origin).with_name("server.py")
        try:
            version = importlib.metadata.version("mlx-lm")
        except importlib.metadata.PackageNotFoundError:
            version = "unknown"
        if version != "0.31.3":
            pytest.skip(f"installed mlx-lm is {version}, not 0.31.3")
    path = tmp_path / "mlx_lm" / "server.py"
    path.parent.mkdir()
    path.write_bytes(Path(source).read_bytes())

    def stub(name, **attrs):
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    group = NS(size=lambda: 1, rank=lambda: 0)
    core = stub("mlx.core", __version__="fixture", distributed=NS(init=lambda: group),
                default_device=lambda: None, default_stream=lambda _: None,
                device_info=lambda: {"architecture": "fixture"})
    stub("mlx", core=core)
    stub("huggingface_hub", scan_cache_dir=None)
    pkg = "_thermal_caps_fixture"
    stub(pkg, __path__=[])
    stub(f"{pkg}._version", __version__="fixture")
    stub(f"{pkg}.generate", BatchGenerator=_ScriptedBatch, SequenceStateMachine=None,
         stream_generate=None)
    stub(f"{pkg}.models", __path__=[])
    stub(f"{pkg}.models.cache", LRUPromptCache=None, make_prompt_cache=lambda _: [])
    stub(f"{pkg}.sample_utils", make_logits_processors=lambda *a, **kw: [],
         make_sampler=lambda *a, **kw: None)
    stub(f"{pkg}.utils", _parse_size=None, load=None, sharded_load=None)
    name = f"{pkg}.server"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_pinned_continuous_batch_loop_caps_batch_and_rejects_prefill_on_throttle(pinned_server):
    current = {"state": thermal.STATE_NOMINAL}
    tokenizer = NS(has_thinking=False, has_tool_calling=False, tool_parser=None,
                   eos_token_id=99, encode=lambda _: [3],
                   detokenizer=NS(add_token=lambda _t: None, last_segment="x"))
    cli = NS(prefill_step_size=512, model="fixture", draft_model=None,
             decode_concurrency=8, prompt_concurrency=4, prompt_cache_bytes=None)
    model_desc = pinned_server.ModelDescription(model="fixture", draft=None, adapter=None)
    provider = NS(cli_args=cli, model=object(), tokenizer=tokenizer, draft_model=None,
                  load_default=lambda: None, model_key="fixture", is_batchable=True)
    provider.load = lambda *_: (provider.model, tokenizer)
    cache = NS(fetch_nearest_cache=lambda _, prompt: (None, prompt),
               insert_cache=lambda *_a, **_k: None)

    pinned_server.ResponseGenerator._tokenize = lambda self, tok, req, args: (
        [1, 2], [[1, 2]], ["user"], None
    )
    pinned_server.ResponseGenerator._make_state_machine = lambda *a, **kw: (
        NS(make_state=lambda: None, match=lambda *_: (None, None, "normal")), {}
    )
    _ScriptedBatch.instances.clear()
    shim.install_thermal_governor(
        pinned_server,
        reject_prefill=True,
        state_reader=lambda: current["state"],
        interval=0,
    )
    worker = pinned_server.ResponseGenerator(provider, cache)
    worker._log_cache_stats = lambda: None

    def submit(name):
        rqueue = queue.Queue()
        sampling = pinned_server.SamplingArguments(
            temperature=0.0, top_p=1.0, top_k=0, min_p=0.0,
            xtc_probability=0.0, xtc_threshold=0.0,
        )
        logits = pinned_server.LogitsProcessorArguments(
            logit_bias=None, repetition_penalty=1.0, repetition_context_size=20,
            presence_penalty=0.0, presence_context_size=20,
            frequency_penalty=0.0, frequency_context_size=20,
        )
        args = pinned_server.GenerationArguments(
            model=model_desc, sampling=sampling, logits=logits, stop_words=[],
            max_tokens=10, num_draft_tokens=0, logprobs=-1, top_logprobs=0,
            seed=None, chat_template_kwargs={},
        )
        worker.requests.put((rqueue, NS(name=name), args))
        return rqueue

    try:
        # 1. Nominal: admit two requests at full max_batch_size=8.
        r1, r2 = submit("first"), submit("second")
        assert _wait_for(lambda: _ScriptedBatch.instances)
        batch = _ScriptedBatch.instances[-1]
        assert isinstance(r1.get(timeout=3.0), pinned_server.GenerationContext)
        assert isinstance(r2.get(timeout=3.0), pinned_server.GenerationContext)
        assert (batch.completion_batch_size, batch.max_batch_size, batch.prefill_batch_size) == (8, 8, 4)

        # 2. Transition to throttled: max_batch_size drops 50% (8 -> 4), prefill rejected.
        current["state"] = thermal.STATE_THROTTLED
        assert _wait_for(lambda: batch.completion_batch_size == 4)
        assert (batch.max_batch_size, batch.prefill_batch_size, batch.prefill_step_size) == (4, 0, 256)

        r3 = submit("third-while-throttled")
        rejected = r3.get(timeout=3.0)
        assert isinstance(rejected, thermal.ThermalPrefillRejectedError)
        assert rejected.state == thermal.STATE_THROTTLED
        assert rejected.max_batch_size == 4
        assert batch.log == [("insert", 1), ("insert", 2)]

        # In-flight decode requests still complete cleanly while throttled.
        batch.release[1].set()
        batch.release[2].set()
        assert _wait_for(lambda: ("finish", 1) in batch.log and ("finish", 2) in batch.log)

        # 3. Clear back to nominal: max_batch_size restores to 8 and new prefill is accepted.
        current["state"] = thermal.STATE_NOMINAL
        assert _wait_for(lambda: batch.completion_batch_size == 8)
        assert (batch.max_batch_size, batch.prefill_batch_size, batch.prefill_step_size) == (8, 4, 512)

        r4 = submit("fourth-after-clear")
        assert isinstance(r4.get(timeout=3.0), pinned_server.GenerationContext)
        assert _wait_for(lambda: ("insert", 3) in batch.log)
        batch.release[3].set()
        assert _wait_for(lambda: ("finish", 3) in batch.log)
    finally:
        for ev in list(_ScriptedBatch.instances[-1].release.values()) if _ScriptedBatch.instances else []:
            ev.set()
        worker.stop_and_join()


if __name__ == "__main__":
    unittest.main()
