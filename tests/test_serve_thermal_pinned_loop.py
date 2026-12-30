"""Drive the pinned mlx-lm 0.31.3 request loop under the thermal governor.

Set MLX_LM_SERVER_SOURCE to that release's mlx_lm/server.py (pristine or
already patched); the generate.py beside it is read for the per-step reads
the governor relies on. No model download or GPU is needed: mlx is stubbed
and a scripted BatchGenerator stands in for the real one, so what these
tests prove is the behaviour of the real request loop (ResponseGenerator
._generate) with the shim's governor installed on it.
"""
import importlib.metadata
import importlib.util
import os
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "serve"))

from mlx_omarchy_serve import _mlxlm_server as shim  # noqa: E402
from mlx_omarchy_serve import thermal  # noqa: E402

DECODE_STEP_S = 0.005  # what one scripted decode step takes


def hot(): return thermal.ThermalSample(0.9, 92.0, "hwmon:macsmc:Tg0j", 3200)
def cool(): return thermal.ThermalSample(0.1, 64.0, "hwmon:macsmc:Tg0j", 1800)


class ScriptedBatch:
    """Stands in for mlx_lm.generate.BatchGenerator: the pinned constructor
    surface and the three places a live generator keeps sequences. Every
    inserted sequence decodes until the test releases it."""

    instances = []

    def __init__(self, model, *, completion_batch_size, prefill_batch_size,
                 prefill_step_size, stream=None):
        self.completion_batch_size = max(completion_batch_size, prefill_batch_size)
        self.prefill_batch_size = prefill_batch_size
        self.prefill_step_size = prefill_step_size
        self._generation_batch = []
        self._prompt_batch = []
        self._unprocessed_sequences = deque()
        self.uid_count = 0
        self.release = {}  # uid -> Event; the sequence finishes on the step after it is set
        self.log = []  # (event, uid) in order: insert, finish
        ScriptedBatch.instances.append(self)

    def insert_segments(self, *, segments, max_tokens, caches, all_tokens,
                        samplers, logits_processors, state_machines):
        self.uid_count += 1
        uid = self.uid_count
        self.release[uid] = threading.Event()
        self._unprocessed_sequences.append(uid)
        self.log.append(("insert", uid))
        return [uid]

    def next(self):
        # Upstream admits what fits; this one admits everything, so a request
        # that waits in a test is one the shim held back, never this stand-in.
        while self._unprocessed_sequences:
            self._generation_batch.append(self._unprocessed_sequences.popleft())
        time.sleep(DECODE_STEP_S)
        responses = []
        for uid in list(self._generation_batch):
            finish = self.release[uid].is_set()
            if finish:
                self._generation_batch.remove(uid)
                self.log.append(("finish", uid))
            responses.append(NS(uid=uid, token=7, logprobs={7: NS(item=lambda: -1.0)},
                                finish_reason="length" if finish else None,
                                current_state="normal", match_sequence=None,
                                prompt_cache=[] if finish else None,
                                all_tokens=[1, 7] if finish else None))
        return [], responses

    def extract_cache(self, uids):
        return {}

    def remove(self, uids):
        return {}

    def close(self):
        pass


def sizes(batch):
    return (batch.completion_batch_size, batch.prefill_batch_size, batch.prefill_step_size)


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.delenv(shim.BOUNDED_BATCH_ENV, raising=False)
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
        if version != "0.31.3":  # another release's loop is not the one the governor was pinned to
            pytest.skip(f"installed mlx-lm is {version}, not the pinned 0.31.3; "
                        "set MLX_LM_SERVER_SOURCE to the 0.31.3 server.py")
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
    pkg = "_governor_fixture"
    stub(pkg, __path__=[])
    stub(f"{pkg}._version", __version__="fixture")
    stub(f"{pkg}.generate", BatchGenerator=ScriptedBatch, SequenceStateMachine=None,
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
    module.pinned_source_dir = Path(source).resolve().parent  # server.py and generate.py as released
    return module


class Loop:
    """A live ResponseGenerator on the real request loop, with cool readings."""

    def __init__(self, server, *, decode_concurrency, prompt_concurrency, prefill_step_size=512,
                 install=True, sense_every_turn=True):
        self.server = server
        self.reading = {"hot": False}
        tokenizer = NS(has_thinking=False, has_tool_calling=False, tool_parser=None,
                       eos_token_id=99, encode=lambda _: [3],
                       detokenizer=NS(add_token=lambda _t: None, last_segment="x"))
        cli = NS(prefill_step_size=prefill_step_size, model="fixture", draft_model=None,
                 decode_concurrency=decode_concurrency, prompt_concurrency=prompt_concurrency,
                 prompt_cache_bytes=None)
        self.model = server.ModelDescription(model="fixture", draft=None, adapter=None)
        provider = NS(cli_args=cli, model=object(), tokenizer=tokenizer, draft_model=None,
                      load_default=lambda: None, model_key="fixture", is_batchable=True)
        provider.load = lambda *_: (provider.model, tokenizer)
        cache = NS(fetch_nearest_cache=lambda _, prompt: (None, prompt),
                   insert_cache=lambda *_a, **_k: None)
        # The surfaces the governor does not wrap are replaced on the class
        # before it installs, so its wrappers sit outside them.
        server.ResponseGenerator._tokenize = lambda self, tokenizer, request, args: (
            [1, 2], [[1, 2]], ["user"], None)
        server.ResponseGenerator._make_state_machine = lambda *a, **kw: (
            NS(make_state=lambda: None, match=lambda *_: (None, None, "normal")), {})
        ScriptedBatch.instances.clear()  # loop.batch is this loop's generator, never an earlier test's
        self.governor = None
        self.patches = []
        if install:
            self.patches = [
                mock.patch.object(thermal, "SAMPLE_INTERVAL_S", 0 if sense_every_turn
                                  else thermal.SAMPLE_INTERVAL_S),
                mock.patch.object(thermal, "read_sample",
                                  side_effect=lambda: hot() if self.reading["hot"] else cool()),
            ]
            for patch in self.patches:
                patch.start()
            self.governor = shim.install_batch_controls(server)
        self.worker = server.ResponseGenerator(provider, cache)
        self.worker._log_cache_stats = lambda: None

    def arguments(self):
        sampling = self.server.SamplingArguments(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0,
                                                  xtc_probability=0.0, xtc_threshold=0.0)
        logits = self.server.LogitsProcessorArguments(
            logit_bias=None, repetition_penalty=1.0, repetition_context_size=20,
            presence_penalty=0.0, presence_context_size=20, frequency_penalty=0.0,
            frequency_context_size=20)
        return NS(model=self.model, seed=None, stop_words=[], max_tokens=8, top_logprobs=0,
                  num_draft_tokens=0, logprobs=False, sampling=sampling, logits=logits)

    def submit(self, name):
        """Put already accepted work behind generate()'s admission check."""
        rqueue = queue.Queue()
        self.worker.requests.put((rqueue, NS(prompt=name), self.arguments()))
        return NS(name=name, rqueue=rqueue, ctx=None)

    def admitted(self, job, timeout=5.0):
        """The loop tokenizes an admitted request and hands back its context."""
        if job.ctx is None:
            try:
                job.ctx = job.rqueue.get(timeout=timeout)
            except queue.Empty:
                return False
        return True

    @property
    def batch(self):
        return ScriptedBatch.instances[-1]

    def held(self):
        # The queue holds the upstream (response queue, request, arguments) tuples.
        return [request.prompt for _rqueue, request, _args in
                getattr(self.worker, "_omarchy_held", ())]

    def wait_for(self, predicate, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        return predicate()

    def stop(self):
        for patch in self.patches:
            patch.stop()
        self.worker.stop_and_join()


def test_pinned_generator_reads_the_governed_sizes_on_every_step(server):
    """The governor sets three attributes on the live generator and wraps one
    poll; this pins that the pinned release reads exactly those, per step."""
    server_source = Path(server.__file__).read_text(encoding="utf-8")
    generate_source = (server.pinned_source_dir / "generate.py").read_text(encoding="utf-8")
    # Built once per model from the CLI sizes...
    for built in ("completion_batch_size=self.cli_args.decode_concurrency,",
                  "prefill_batch_size=self.cli_args.prompt_concurrency,",
                  "prefill_step_size=self.cli_args.prefill_step_size,"):
        assert built in server_source
    # ...and read on every step, so a later write to the instance governs the batch.
    step = generate_source.split("    def _next(self):", 1)[1].split("    def next(self):", 1)[0]
    assert "if len(self._generation_batch) >= self.completion_batch_size:" in step
    assert "self.prefill_batch_size - len(self._prompt_batch)," in step
    assert "self.completion_batch_size - len(self._generation_batch)," in step
    assert "n = min(len(segments[0]), self.prefill_step_size)" in step
    make_batch = generate_source.split("    def _make_batch(self, n: int):", 1)[1].split("\n    def ", 1)[0]
    assert "prefill_step_size=self.prefill_step_size," in make_batch
    init = generate_source.split("class BatchGenerator:", 1)[1].split("    def close(self):", 1)[0]
    for held in ("self._generation_batch = GenerationBatch.empty(",
                 "self._prompt_batch = PromptProcessingBatch.empty(",
                 "self._unprocessed_sequences = deque()"):
        assert held in init
    # Every arrival reaches the loop through the poll the governor wraps.
    assert "def _next_request(self, timeout=None):" in server_source
    assert "return self._next_request(timeout)" in server_source


@pytest.mark.parametrize("resident", [1, 4])
def test_throttled_scheduler_halves_limit_rejects_prefills_and_recovers(server, resident, monkeypatch):
    """Exercise the public submission path, not a direct write to the worker queue."""
    monkeypatch.setenv(shim.BOUNDED_BATCH_ENV, "1")
    loop = Loop(server, decode_concurrency=4, prompt_concurrency=2)
    try:
        def generate(name):
            return loop.worker.generate(NS(prompt=name), loop.arguments())

        for i in range(resident):
            generate(str(i))
        assert loop.wait_for(lambda: loop.batch.uid_count == resident)
        assert sizes(loop.batch) == (4, 2, 512)
        assert loop.governor.observe().state == "nominal"

        loop.reading["hot"] = True
        assert loop.wait_for(lambda: sizes(loop.batch) == (2, 1, 256))
        assert loop.governor.observe().state == "throttled"
        with mock.patch.object(loop.worker.requests, "put",
                               side_effect=AssertionError("throttled prefill enqueued")), \
                pytest.raises(RuntimeError, match="thermal_throttled"):
            generate("rejected")
        assert sizes(loop.batch) == (2, 1, 256)
        assert loop.batch.log == [("insert", uid) for uid in range(1, resident + 1)]

        loop.reading["hot"] = False
        assert loop.wait_for(lambda: sizes(loop.batch) == (4, 2, 512))
        assert loop.governor.observe().state == "nominal"
        loop.batch.release[1].set()
        assert loop.wait_for(lambda: ("finish", 1) in loop.batch.log)
        generate("retry")
        assert loop.wait_for(lambda: loop.batch.uid_count == resident + 1)
    finally:
        loop.stop()


@pytest.mark.parametrize("sense_every_turn", [True, False],
                         ids=["sense-every-turn", "sense-once-a-second"])
def test_hot_loop_cuts_the_batch_and_queues_previously_accepted_work(
        server, sense_every_turn):
    loop = Loop(server, decode_concurrency=4, prompt_concurrency=4,
                sense_every_turn=sense_every_turn)
    try:
        first, second = loop.submit("first"), loop.submit("second")
        assert loop.wait_for(lambda: ScriptedBatch.instances)
        admitted = sizes(loop.batch)
        assert admitted == (4, 4, 512)
        assert loop.admitted(first) and loop.admitted(second)
        assert loop.wait_for(lambda: loop.batch.log == [("insert", 1), ("insert", 2)])

        loop.reading["hot"] = True
        assert loop.wait_for(lambda: sizes(loop.batch) != admitted)
        hot_sizes = sizes(loop.batch)
        assert hot_sizes == (2, 2, 256)
        for now, was in zip(hot_sizes, admitted):
            assert now <= was * (1 - thermal.MIN_BATCH_REDUCTION)

        # Two requests decode on; simulate a third already in the queue when heat rose.
        third = loop.submit("third")
        assert not loop.admitted(third, timeout=0.8)
        assert loop.batch.log == [("insert", 1), ("insert", 2)]
        assert loop.held() == ["third"]

        loop.batch.release[1].set()  # the first request finishes; the loop stays hot
        assert loop.wait_for(lambda: loop.admitted(third))
        assert loop.wait_for(lambda: ("insert", 3) in loop.batch.log)
        assert loop.batch.log.index(("finish", 1)) < loop.batch.log.index(("insert", 3))
        assert loop.held() == []
        assert sizes(loop.batch) == hot_sizes

        loop.reading["hot"] = False
        assert loop.wait_for(lambda: sizes(loop.batch) == admitted)
    finally:
        loop.stop()


def test_cool_loop_admits_every_arrival_while_the_batch_is_full(server):
    loop = Loop(server, decode_concurrency=1, prompt_concurrency=1)
    try:
        first, second = loop.submit("first"), loop.submit("second")
        assert loop.wait_for(lambda: loop.admitted(first))
        assert loop.admitted(second)  # the batch is full and nothing is hot: no queueing
        assert loop.wait_for(lambda: [e for e, _ in loop.batch.log] == ["insert", "insert"])
        assert not hasattr(loop.worker, "_omarchy_held")
    finally:
        loop.stop()


def test_one_slot_batch_cannot_shrink_and_queues_previously_accepted_work(server):
    loop = Loop(server, decode_concurrency=1, prompt_concurrency=1)
    try:
        loop.reading["hot"] = True
        first, second = loop.submit("first"), loop.submit("second")
        assert loop.wait_for(lambda: loop.admitted(first))
        assert loop.wait_for(lambda: sizes(loop.batch) == (1, 1, 256))  # the chunk halves; one request is the floor
        assert not loop.admitted(second, timeout=0.8)
        assert loop.held() == ["second"]
        loop.batch.release[1].set()
        assert loop.wait_for(lambda: loop.admitted(second))
        assert ("insert", 2) in loop.batch.log
    finally:
        loop.stop()


def test_kill_switch_leaves_the_loop_as_it_was(server):
    with mock.patch.dict(os.environ, {shim.THERMAL_STEP_ENV: "0"}), \
            mock.patch.object(thermal, "read_sample", return_value=hot()) as read:
        assert shim.install_thermal_governor(server) is None
        loop = Loop(server, decode_concurrency=4, prompt_concurrency=4, install=False)
        try:
            first, second, third = (loop.submit(name) for name in ("first", "second", "third"))
            assert loop.wait_for(lambda: loop.admitted(first) and loop.admitted(second)
                                 and loop.admitted(third))
            assert loop.wait_for(lambda: [e for e, _ in loop.batch.log] == ["insert"] * 3)
            assert sizes(loop.batch) == (4, 4, 512)
            assert not hasattr(loop.worker, "_omarchy_held")
            assert read.call_count == 0
        finally:
            loop.stop()
