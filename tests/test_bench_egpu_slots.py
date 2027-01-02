"""Single-pool slot benchmark and receipt contracts. Every input here is a fixture, never a hardware result."""

import http.server
import json
import math
import os
import re
import sys
import threading
import time
import types
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import acoustic_capture, bench_egpu_pool
from scripts import bench_egpu_slots as bench
from scripts import egpu_slots_server as launcher
from scripts.ci import egpu_slots_receipt as gate

# --- Fake server: the pinned wire contract, served from a thread -------------------


class FakeServer:
    def __init__(
        self, *, cached_warm=1480, tokens=None, chunk_sleep=0.0005, dispatch_per_request=7, prompt_tokens=1500, barrier_quiet_s=0.05
    ):
        self.cached_warm = cached_warm
        self.tokens = gate.TOKENS if tokens is None else tokens
        self.chunk_sleep = chunk_sleep
        self.dispatch_per_request = dispatch_per_request
        self.prompt_tokens = prompt_tokens
        # A batched server decodes every slot of a wave in one window. Emulate that:
        # hold arrivals until they go quiet, then stream the whole wave together.
        self.barrier_quiet_s = barrier_quiet_s
        self.pending = 0
        self.last_arrival = 0.0
        self.served = 0
        self.lock = threading.Lock()
        self.trace = dict.fromkeys(launcher.TRACE_FIELDS, 0)
        self.httpd = None
        self.thread = None
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def json(self, payload, status=200):
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.split("?", 1)[0] == "/health":
                    self.json({
                        "status": "ok",
                        "state": "nominal",
                        "max_agent_slots": max(gate.LEVELS),
                        "batch_size": max(gate.LEVELS),
                        "prefill_batch_size": max(gate.LEVELS),
                        "batch_size_multiplier": 1.0,
                        "queueing": False,
                        "queued": 0,
                    })
                elif self.path == "/g29/trace":
                    self.json(server.trace)
                elif self.path == "/g29/cache":
                    self.json({"sequences": 1 if server.served else 0, "bytes": (1 << 20) if server.served else 0})
                else:
                    self.json({"error": "not found"}, 404)

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self.json({"error": "not found"}, 404)
                    return
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                tokens = server.tokens
                # Faithful to the pinned server: a `model` other than its registry key is a path to load.
                if body.get("model", "default_model") != "default_model":
                    self.json({"error": "Cannot find an appropriate cached snapshot folder"}, 404)
                    return
                assert body["stream"] is True and body["stream_options"]["include_usage"] is True
                assert body["messages"][0] == {"role": "system", "content": gate.PREFIX}
                tail = body["messages"][1]["content"]
                assert re.match(r"\n\nTask \d{2}: list the integers from \d+ to \d+", tail)
                slot = int(re.search(r"Task (\d{2}):", tail).group(1))
                with server.lock:
                    server.served += 1
                    server.pending += 1
                    server.last_arrival = time.monotonic()
                    cached = 0 if server.served <= gate.LEVELS[0] else server.cached_warm
                    for field in ("vk_compute_dispatches", "gpu_primitive_dispatches"):
                        server.trace[field] += server.dispatch_per_request
                while True:
                    with server.lock:
                        quiet = time.monotonic() - server.last_arrival >= server.barrier_quiet_s
                        if quiet or server.pending >= max(gate.LEVELS):
                            server.pending = 0
                            break
                    time.sleep(0.002)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for i in range(tokens):
                    chunk = {"choices": [{"index": 0, "delta": {"content": f"{slot}:{i},"}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                    if server.chunk_sleep:
                        time.sleep(server.chunk_sleep)
                usage = {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": server.prompt_tokens,
                        "completion_tokens": tokens,
                        "prompt_tokens_details": {"cached_tokens": cached},
                    },
                }
                self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.handler = Handler

    @property
    def port(self):
        return self.httpd.server_address[1]

    def start(self):
        self.httpd = launcher.SlotServer(("127.0.0.1", 0), self.handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def stop(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.thread.join()


@pytest.fixture
def server():
    fake = FakeServer().start()
    try:
        yield fake
    finally:
        fake.stop()


class FakeCard:
    def __init__(self, readings=None):
        self.readings = list(readings or [55.0])
        self.calls = 0
        self.fan_calls = 0

    def temperature(self):
        value = self.readings[min(self.calls, len(self.readings) - 1)]
        self.calls += 1
        return value

    def fan_rpm(self):
        self.fan_calls += 1
        return 900 + self.fan_calls


def fixture_acoustic(receipt, idle_window):
    """Regenerate the v2 acoustic block around the real measured windows.

    The synthetic fixture's windows belong to the synthetic timeline; after the
    real measurement core runs, the block must describe the measured windows so
    the gate's series recompute checks the real brackets. The fake waves are
    sub-second, so every measured bracket is padded outward by 1.5 s to carry
    complete 1 Hz frames; the gate only requires the acoustic window to COVER
    the measured one, and the hardware bench brackets them exactly.
    """
    windows = {
        "idle": (idle_window["start_ns"], idle_window["end_ns"]),
        "cold": (receipt["cold"]["start_ns"] - 1_500_000_000, receipt["cold"]["end_ns"] + 1_500_000_000),
    }
    windows.update(
        {
            str(level["slots"]): (level["start_ns"] - 1_500_000_000, level["end_ns"] + 1_500_000_000)
            for level in receipt["levels"]
        }
    )
    wav_start_ns = idle_window["start_ns"]
    end_ns = max(window[1] for window in windows.values())
    window_levels = {"idle": -32.0, "cold": -38.5, "4": -41.0, "8": -44.5, "16": -52.3}
    series = []
    for t_s in range(int((end_ns - wav_start_ns) // 1e9)):
        frame_start_ns = wav_start_ns + t_s * 1e9
        value = -40.0
        for name, (start, end) in windows.items():
            if frame_start_ns >= start and frame_start_ns + 1e9 <= end:
                value = window_levels[name]
                break
        series.append({"t_s": t_s, "laeq_afs_db": value})
    receipt["acoustic"] = {
        "wav": "fixture.acoustic.wav",
        "wav_sha256": "f" * 64,
        "wav_start_ns": wav_start_ns,
        "wav_seconds": round((end_ns - wav_start_ns) / 1e9, 3),
        "device": "fixture-mic",
        "rate": 48000,
        "channels": 1,
        "bits": 16,
        "method": "fixture method",
        "series_1hz": series,
        "windows": {
            name: {
                "start_ns": start,
                "end_ns": end,
                "laeq_afs_db": round(gate.window_laeq_from_series(series, start, end, wav_start_ns), 2),
            }
            for name, (start, end) in windows.items()
        },
        "bands": {
            "window": "16",
            "center_hz": [float(f) for f in (20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160,
                                              200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000)],
            "laeq_afs_db": [round(-45.0 + 0.1 * i, 2) for i in range(21)],
        },
    }


def measured(server, card=None):
    """Run the real measurement core against the fake server and validate the receipt.

    The idle bracket ahead of the cold wave is fabricated at fixture level (a real
    15+ s idle would slow every test); its admission and fan readings are the same
    fixture blocks the sampler records, on the measured timeline.
    """
    receipt = gate.synthetic()
    sampler = bench.Sampler(card or FakeCard(), server.port)
    cold, levels = bench.measure(server.port, sampler)
    idle_window = {"start_ns": cold["start_ns"] - 20_000_000_000, "end_ns": cold["start_ns"]}
    nominal = {
        "state": "nominal",
        "max_agent_slots": max(gate.LEVELS),
        "batch_size": max(gate.LEVELS),
        "prefill_batch_size": max(gate.LEVELS),
        "batch_size_multiplier": 1.0,
        "queueing": False,
        "queued": 0,
    }
    idle_samples = [
        {"t_ns": idle_window["start_ns"] + i * int(gate.SAMPLE_INTERVAL_S * 1e9),
         "c": 50.0, "fan_rpm": 900, "admission": dict(nominal)}
        for i in range(40)
    ]
    receipt.update(
        cold=cold,
        levels=levels,
        temperature={
            "sensor": receipt["device"]["sensor"],
            "sample_interval_s": gate.SAMPLE_INTERVAL_S,
            "samples": sorted(idle_samples + list(sampler.samples), key=lambda s: s["t_ns"]),
        },
    )
    receipt["idle_window"] = idle_window
    receipt["thermal_events"] = []
    fixture_acoustic(receipt, idle_window)
    receipt["summary"] = gate.summarize(receipt)
    return receipt


# --- Driver against the fake wire contract ------------------------------------------


def test_measure_produces_a_valid_receipt_at_every_level(server):
    receipt = measured(server)
    text = gate.report(receipt)
    assert text.startswith("## Concurrent agent slots on one eGPU")
    assert [row["slots"] for row in receipt["summary"]["levels"]] == [4, 8, 16]
    for slots in (4, 8, 16):
        assert text.count(f"\n| {slots} |") == 1
    assert receipt["summary"]["cold"]["cached_tokens"] == 0
    assert all(row["shared_prefix_tokens"] == 1480 for row in receipt["summary"]["levels"])
    assert all(row["compute_dispatches"] == [7 * row["slots"]] * 3 for row in receipt["summary"]["levels"])
    assert server.served == 4 + 4 * (4 + 8 + 16)


def test_every_slot_sends_the_shared_prefix_and_its_own_tail(server):
    receipt = measured(server)
    for level in receipt["levels"]:
        for leg in [level["warmup"], *level["rounds"]]:
            assert [s["slot"] for s in leg["slots"]] == list(range(level["slots"]))
            for slot in leg["slots"]:
                assert slot["prompt_tokens"] - slot["cached_tokens"] <= gate.suffix_bound(slot["slot"])
                assert 0 <= slot["first_ns"] < slot["last_ns"] <= leg["wall_ns"]
                assert slot["first_ns"] > 0  # every slot waited for at least one prefill
    digests = [{s["slot"]: s["text_sha256"] for s in level["warmup"]["slots"]} for level in receipt["levels"]]
    assert len({d for level in digests for d in level.values()}) == 16  # every slot has its own output
    assert all(level[i] == digests[-1][i] for level in digests for i in level)  # stable across slot counts


def test_slot_rates_follow_the_arrival_window(server):
    receipt = measured(server)
    row, rounds = receipt["summary"]["levels"][0], receipt["levels"][0]["rounds"]

    def rate(slot):
        return (gate.TOKENS - 1) * 1e9 / (slot["last_ns"] - slot["first_ns"])

    per_slot = [sorted(rate(r["slots"][i]) for r in rounds)[1] for i in range(4)]
    aggregate = sorted(4 * gate.TOKENS * 1e9 / r["wall_ns"] for r in rounds)[1]
    assert row["per_slot_tok_s"] == pytest.approx(per_slot, rel=1e-9)
    assert row["aggregate_tok_s"] == pytest.approx(aggregate, rel=1e-9)
    assert row["worst_slot_tok_s"] == min(row["per_slot_tok_s"]) and row["scaling_vs_first_level"] == 1.0


def test_wave_rejects_a_short_completion(server):
    server.tokens = 64
    with pytest.raises(ValueError, match="short completion"):
        measured(server)


def test_wave_rejects_a_slot_that_missed_the_prefix(server):
    server.cached_warm = 0
    with pytest.raises(ValueError, match="slot re-evaluated the shared prefix"):
        measured(server)


def test_wave_rejects_a_missing_cache_detail(server):
    server.cached_warm = -1
    with pytest.raises(ValueError, match="invalid cached token count"):
        measured(server)


def test_wave_rejects_a_wave_without_vulkan_dispatches(server):
    server.dispatch_per_request = 0
    with pytest.raises(ValueError, match="no Vulkan compute dispatches"):
        measured(server)


def test_summary_rejects_a_cold_wave_that_hit_the_cache(server):
    receipt = measured(server)
    receipt["cold"]["slots"][2]["cached_tokens"] = 5
    with pytest.raises(ValueError, match="cold wave hit the prompt cache"):
        gate.summarize(receipt)


def test_summary_rejects_a_greedy_output_that_changed_between_rounds(server):
    receipt = measured(server)
    receipt["levels"][2]["rounds"][1]["slots"][5]["text_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="greedy output changed"):
        gate.summarize(receipt)


def test_read_stream_surfaces_server_errors_and_missing_usage():
    class ErrorResponse:
        def __iter__(self):
            yield b'data: {"error": {"message": "boom", "code": 500}}\n\n'

    with pytest.raises(RuntimeError, match="server returned error"):
        bench.read_stream(ErrorResponse())

    class NoUsage:
        def __iter__(self):
            yield b'data: {"choices": [{"delta": {"content": "1,"}}]}\n\n'
            yield b"data: [DONE]\n\n"

    with pytest.raises(RuntimeError, match="omitted text or usage"):
        bench.read_stream(NoUsage())


def test_http_json_reaches_health_and_reports_unknown_routes(server):
    health = bench.http_json(server.port, "/health")
    assert health["status"] == "ok"
    assert health["max_agent_slots"] == max(gate.LEVELS)
    with pytest.raises(RuntimeError, match="HTTP 404"):
        bench.http_json(server.port, "/missing")


def test_admission_poll_records_the_governor_block(server):
    block = bench.admission(server.port)
    assert block["state"] == "nominal"
    assert block["max_agent_slots"] == max(gate.LEVELS)
    assert block["batch_size_multiplier"] == 1.0
    assert bench.admission(server.port + 1) is None  # a dead port is a missed poll, not a crash


def test_sampler_records_fan_rpm_and_admission(server):
    sampler = bench.Sampler(FakeCard([55.0]), server.port)
    sample = sampler.take()
    assert sample["c"] == 55.0
    assert sample["fan_rpm"] >= 0
    assert sample["admission"]["state"] == "nominal"
    assert sampler.take()["fan_rpm"] > sample["fan_rpm"]


def test_acoustic_analyzer_reduces_a_sine_to_its_a_weighted_level(tmp_path):
    pytest.importorskip("numpy")
    rate, seconds = 48000, 3
    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(
            b"".join(
                int(32767 * math.sin(2 * math.pi * 1000.0 * n / rate)).to_bytes(2, "little", signed=True)
                for n in range(rate * seconds)
            )
        )
    out = acoustic_capture.analyze(
        path,
        {"idle": (0, int(1e9)), "load": (int(1e9), int(3e9))},
        wav_start_ns=0,
        device="test-mic",
    )
    assert out["rate"] == 48000 and out["channels"] == 1 and out["bits"] == 16
    # A full-scale 1 kHz sine sits at -3.01 dB(A) FS: A(1 kHz) is 0 by definition.
    assert abs(out["windows"]["idle"]["laeq_afs_db"] + 3.01) <= 0.15
    assert abs(out["windows"]["load"]["laeq_afs_db"] + 3.01) <= 0.15
    # The gate recomputes the same number from the series alone.
    recomputed = gate.window_laeq_from_series(out["series_1hz"], int(1e9), int(3e9), 0)
    assert abs(recomputed - out["windows"]["load"]["laeq_afs_db"]) <= 0.01
    assert out["bands"] is None  # no band window requested, no band table
    assert len(out["series_1hz"]) == seconds  # one 1 Hz frame per complete second


def test_bound_port_comes_from_the_servers_own_report(tmp_path):
    log = tmp_path / "server.log"
    assert bench.bound_port(bench.server_log_tail(log)) is None  # no log yet
    log.write_text("INFO: loading\nmlx_lm.server: something about g29-bound-port=not-a-port\n")
    assert bench.bound_port(log.read_text()) is None  # only the exact line counts
    log.write_text(log.read_text() + "g29-bound-port=41234\n")
    assert bench.bound_port(bench.server_log_tail(log)) == 41234


def test_http_json_carries_the_servers_error_body(server):
    with pytest.raises(RuntimeError, match="HTTP 404") as excinfo:
        bench.http_json(server.port, "/missing")
    assert "not found" in str(excinfo.value)


def test_slot_server_reports_its_bound_port(capsys):
    fake = FakeServer().start()
    try:
        err = capsys.readouterr().err
        assert f"{launcher.BOUND_PORT_PREFIX}{fake.port}" in err.splitlines()
    finally:
        fake.stop()


def test_environment_guard_requires_the_pin_and_refuses_pollution():
    clean = {"MLX_OMARCHY_ALLOW_NON_APPLE": "1", "MLX_OMARCHY_FOREIGN_ICD": "1", "VK_DRIVER_FILES": "/x.json"}
    with patch.dict(os.environ, clean, clear=True):
        bench.check_environment()
        assert os.environ["MLX_DISABLE_COMPILE"] == "1" and os.environ["HF_HUB_OFFLINE"] == "1"
    with patch.dict(os.environ, {**clean, "MLX_OMARCHY_DEVICE_INDEX": "1"}, clear=True), pytest.raises(
        RuntimeError, match="unset MLX_OMARCHY_DEVICE_INDEX"
    ):
        bench.check_environment()
    # jw16's /etc/environment pins the Mesa EGL vendor; under it the NVIDIA ICD refuses vkCreateInstance.
    with patch.dict(
        os.environ, {**clean, "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/50_mesa.json"}, clear=True
    ), pytest.raises(RuntimeError, match="unset __EGL_VENDOR_LIBRARY_FILENAMES"):
        bench.check_environment()
    with patch.dict(os.environ, {**clean, "MLX_OMARCHY_CAPS_SIM": "m1"}, clear=True), pytest.raises(SystemExit):
        bench.check_environment()
    with patch.dict(os.environ, {"MLX_OMARCHY_ALLOW_NON_APPLE": "1"}, clear=True), pytest.raises(
        RuntimeError, match="set MLX_OMARCHY_FOREIGN_ICD"
    ):
        bench.check_environment()
    with patch.dict(os.environ, {**clean, "MLX_OMARCHY_FOREIGN_ICD": "0"}, clear=True), pytest.raises(
        RuntimeError, match="FOREIGN_ICD=1"
    ):
        bench.check_environment()


# --- Temperature -------------------------------------------------------------------


def test_sampler_thread_polls_on_the_cadence_and_reports_its_error():
    with patch.object(bench, "SAMPLE_INTERVAL_S", 0.01):
        sampler = bench.Sampler(FakeCard([50.0, 51.0, 52.0]))
        sampler.start()
        time.sleep(0.12)
        sampler.stop.set()
        sampler.join()
    assert len(sampler.samples) >= 5 and sampler.error is None
    times = [s["t_ns"] for s in sampler.samples]
    assert times == sorted(times) and times[-1] - times[0] >= 10**8
    assert [s["c"] for s in sampler.samples[:3]] == [50.0, 51.0, 52.0]

    class Broken:
        def temperature(self):
            raise RuntimeError("sensor vanished")

    broken = bench.Sampler(Broken())
    broken.start()
    broken.stop.set()
    broken.join()
    assert isinstance(broken.error, RuntimeError)


def test_level_peak_is_the_hottest_sample_inside_the_window(server):
    receipt = measured(server, FakeCard([50.0 + 0.5 * i for i in range(64)]))
    samples = receipt["temperature"]["samples"]
    for level, row in zip(receipt["levels"], receipt["summary"]["levels"]):
        inside = [s["c"] for s in samples if level["start_ns"] <= s["t_ns"] <= level["end_ns"]]
        assert len(inside) >= 2 and row["peak_c"] == max(inside)
    assert receipt["summary"]["peak_c"] == max(s["c"] for s in samples)


def test_summary_rejects_a_sampling_stall_inside_a_level():
    receipt = gate.synthetic()
    start = receipt["levels"][1]["start_ns"]
    receipt["temperature"]["samples"] = [
        s for s in receipt["temperature"]["samples"] if not (start + 4_000_000_000 <= s["t_ns"] < start + 7_500_000_000)
    ]
    with pytest.raises(ValueError, match="stalled"):
        gate.summarize(receipt)


def test_summary_rejects_sparse_coverage():
    receipt = gate.synthetic()
    receipt["temperature"]["samples"] = receipt["temperature"]["samples"][::20]
    with pytest.raises(ValueError, match="coverage below one sample per second"):
        gate.summarize(receipt)


# --- Server launcher (no mlx: the pinned module is a stub) --------------------------


class StubBase(http.server.BaseHTTPRequestHandler):
    """Stands in for mlx_lm.server.APIHandler: same constructor shape, same 404 for unknown routes."""

    def __init__(self, response_generator, *args, system_fingerprint=None, **kwargs):
        self.response_generator = response_generator
        super().__init__(*args, **kwargs)

    def log_message(self, *args):
        pass

    def _set_completion_headers(self, status_code=200):
        self.send_response(status_code)
        self.send_header("Content-type", "application/json")

    def do_GET(self):
        self._set_completion_headers(404)
        self.end_headers()
        self.wfile.write(b"Not Found")


def test_server_argv_pins_the_cache_and_the_slot_ceiling():
    argv = launcher.server_argv(launcher.parse_args(["--model", "/m", "--port", "8000"]))
    assert argv[:2] == ["mlx_lm.server", "--model"]
    assert argv[argv.index("--prompt-cache-size") + 1] == "1"
    assert argv[argv.index("--decode-concurrency") + 1] == "16"
    assert argv[argv.index("--prompt-concurrency") + 1] == "16"


@pytest.mark.parametrize("flag", ["--prompt-cache-size", "--decode-concurrency", "--prompt-concurrency"])
def test_server_rejects_non_positive_settings(flag):
    with pytest.raises(SystemExit):
        launcher.parse_args(["--model", "/m", "--port", "8000", flag, "0"])
    with pytest.raises(SystemExit):
        launcher.parse_args(["--model", "/m", "--port", "8000", flag, "-1"])


@pytest.mark.parametrize("port", ["-1", "65536"])
def test_server_rejects_ports_out_of_range(port):
    with pytest.raises(SystemExit):
        launcher.parse_args(["--model", "/m", "--port", port])


def test_server_defaults_to_a_kernel_assigned_port():
    args = launcher.parse_args(["--model", "/m"])
    assert args.port == 0 and args.host == "127.0.0.1"
    assert launcher.server_argv(args)[launcher.server_argv(args).index("--port") + 1] == "0"


def pinned_module(**overrides):
    def run(host, port, model_provider, server_class=None, handler_class=None):
        return None

    def _run_http_server(host, port, response_generator, server_class=None, handler_class=None, **kwargs):
        return None

    module = types.SimpleNamespace(APIHandler=StubBase, run=run, _run_http_server=_run_http_server, main=lambda: None)
    module.__dict__.update(overrides)
    return module


def fake_mlx_lm(monkeypatch, version):
    module = types.ModuleType("mlx_lm")
    module.__version__ = version
    monkeypatch.setitem(sys.modules, "mlx_lm", module)
    return module


def test_check_upstream_accepts_the_pinned_seams(monkeypatch):
    fake_mlx_lm(monkeypatch, gate.MLX_LM_PIN)
    launcher.check_upstream(pinned_module())


@pytest.mark.parametrize(
    "version, overrides, message",
    [
        ("0.32.0", {}, "is pinned; found 0.32.0"),
        # run() may drop its classes (0.31.3 does); the classes are installed at _run_http_server.
        (gate.MLX_LM_PIN, {"_run_http_server": lambda host, port, response_generator: None}, "_run_http_server lacks \\['server_class', 'handler_class'\\]"),
        (gate.MLX_LM_PIN, {"_run_http_server": None}, "lacks a callable"),
        (gate.MLX_LM_PIN, {"APIHandler": None}, "lacks a callable"),
        (gate.MLX_LM_PIN, {"main": None}, "lacks a callable"),
    ],
)
def test_check_upstream_refuses_a_moved_pin(monkeypatch, version, overrides, message):
    fake_mlx_lm(monkeypatch, version)
    with pytest.raises(SystemExit, match=message):
        launcher.check_upstream(pinned_module(**overrides))


def probe_httpd(cache):
    handler = launcher.probe_handler_class(StubBase)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), lambda *a, **k: handler(SimpleNamespace(prompt_cache=cache), *a, **k))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, thread


def stop(httpd, thread):
    httpd.shutdown()
    httpd.server_close()
    thread.join()


class Cache:
    nbytes = 4096

    def __len__(self):
        return 3


def test_probe_routes_beside_the_upstream_ones():
    snapshot = dict.fromkeys(launcher.TRACE_FIELDS, 0)
    snapshot["vk_compute_dispatches"] = 42
    httpd, thread = probe_httpd(Cache())
    try:
        with patch.object(launcher, "trace_snapshot", return_value=snapshot):
            assert bench.http_json(httpd.server_address[1], "/g29/trace") == snapshot
        assert bench.http_json(httpd.server_address[1], "/g29/cache") == {"sequences": 3, "bytes": 4096}
        with pytest.raises(RuntimeError, match="HTTP 404"):
            bench.http_json(httpd.server_address[1], "/g29/unknown")
    finally:
        stop(httpd, thread)


def test_probe_answers_500_with_the_error_instead_of_dropping_the_connection():
    httpd, thread = probe_httpd(SimpleNamespace())  # a cache without len()
    try:
        with pytest.raises(RuntimeError, match="HTTP 500") as excinfo:
            bench.http_json(httpd.server_address[1], "/g29/cache")
        assert "TypeError" in str(excinfo.value)
        with patch.object(launcher, "trace_snapshot", side_effect=OSError("libmlx vanished")), pytest.raises(RuntimeError, match="libmlx vanished"):
            bench.http_json(httpd.server_address[1], "/g29/trace")
    finally:
        stop(httpd, thread)


def test_read_trace_requires_the_whole_snapshot():
    class Buffer:
        def __init__(self, values):
            self.values = values

        def __getitem__(self, i):
            return self.values[i]

    mapped = launcher.read_trace(Buffer(range(20, 31)), 11)
    assert mapped["vk_compute_dispatches"] == 24 and set(mapped) == set(launcher.TRACE_FIELDS)
    with pytest.raises(SystemExit, match="expected 11"):
        launcher.read_trace(Buffer(range(12)), 12)
    with pytest.raises(SystemExit, match="expected 11"):
        launcher.read_trace(Buffer(range(4)), 4)


def test_serve_routes_the_upstream_main_through_the_probe_handler():
    seen = {}

    def main():
        seen["argv"] = list(sys.argv)
        module.run("127.0.0.1", 8001, "provider")

    def run(host, port, model_provider, server_class=None, handler_class=None):
        # Faithful to 0.31.3: run() takes the classes, drops them, and calls _run_http_server bare.
        seen["run_classes"] = (server_class, handler_class)
        module._run_http_server(host, port, "provider")

    def _run_http_server(host, port, response_generator, server_class=None, handler_class=None, **kwargs):
        seen.update(host=host, port=port, handler_class=handler_class, server_class=server_class)

    module = types.SimpleNamespace(APIHandler=StubBase, run=run, _run_http_server=_run_http_server, main=main)
    with patch.object(sys, "argv", ["ignored"]):
        launcher.serve(launcher.parse_args(["--model", "/m", "--port", "8001"]), module)
    assert (seen["host"], seen["port"]) == ("127.0.0.1", 8001)
    assert issubclass(seen["handler_class"], StubBase)
    assert seen["server_class"] is launcher.SlotServer and seen["server_class"].request_queue_size >= 16
    assert seen["run_classes"] == (seen["server_class"], seen["handler_class"])
    argv = seen["argv"]
    assert argv[argv.index("--model") + 1] == "/m" and argv[argv.index("--port") + 1] == "8001"


# --- Validator ---------------------------------------------------------------------


def test_negative_controls_reject_every_planted_defect():
    assert gate.negative_controls() == []


def test_synthetic_receipt_is_self_consistent_and_summarizes_from_raw():
    receipt = gate.synthetic()
    assert gate.summarize(receipt) == receipt["summary"]
    assert "Peak eGPU temperature over the run" in gate.report(receipt)
    with pytest.raises(ValueError, match="disagree with raw"):
        gate.report({**receipt, "summary": {**receipt["summary"], "peak_c": 99.0}})


def test_workload_digest_binds_the_prefix_and_every_tail():
    before = gate.workload_digest()
    assert before != gate.hashlib.sha256(gate.PREFIX.encode()).hexdigest()
    original = gate.PREFIX
    try:
        gate.PREFIX = original + "x"
        assert gate.workload_digest() != before
    finally:
        gate.PREFIX = original
    assert gate.workload_digest() == before


def test_suffix_bound_covers_the_bytes_of_the_tail_and_the_template():
    for slot in range(16):
        assert gate.suffix_bound(slot) > len(gate.suffix(slot).encode("utf-8"))
        assert f"Task {slot:02d}:" in gate.suffix(slot)
    assert len({gate.suffix(s) for s in range(16)}) == 16


def test_prefix_is_a_real_shared_prompt_that_dominates_every_tail():
    assert gate.PREFIX.count("\n") > 40 and "# Tools you may call" in gate.PREFIX
    assert all(gate.suffix_bound(s) * gate.PREFIX_DOMINANCE < 1500 for s in range(16))


# --- Single-card selection reuses the pool contract ---------------------------------


def inventory():
    rows = [
        {
            "name": f"card{i}",
            "device_type": "discrete",
            "external": True,
            "vulkan_available": True,
            "vendor_id": 0x1002,
            "device_id": 42,
            "pci_bus": f"0000:0{i}:00.0",
        }
        for i in range(4)
    ]
    rows[0]["external"] = False
    infos = [
        {
            "device_name": r["name"],
            "vendor_id": r["vendor_id"],
            "device_id": r["device_id"],
            "driver": "test",
            "driver_info": "test",
            "driver_version": 1,
            "architecture": "vulkan",
            "unified_memory": 1,
            "pci_bus": r["pci_bus"],
        }
        for r in rows
    ]
    mx = SimpleNamespace(gpu="gpu", device_count=lambda _: len(infos), device_info=infos.__getitem__, Device=lambda _, i: i)
    return mx, {"devices": rows}, infos


def test_card_identity_carries_every_device_field_the_slots_gate_requires(monkeypatch):
    # The slots gate's check_header reads device["device_type"] == "discrete"
    # (KeyError: 'device_type' on the 2026-12-31 hardware run); the recorded
    # device block is Card.identity() plus before_c/after_c/reopen.
    monkeypatch.setenv("EGPU_FIRMWARE_1", "test-fw")
    mx, data, _ = inventory()
    (card,) = bench_egpu_pool.select_cards(mx, data, count=1)
    identity = card.identity()
    assert identity["device_type"] == "discrete"
    for key in ("external", "device_type", "device_name", "driver", "firmware", "sensor", "index"):
        assert identity.get(key) not in (None, ""), key


def test_select_cards_count_one_returns_the_first_external_card():
    mx, data, infos = inventory()
    (card,) = bench_egpu_pool.select_cards(mx, data, count=1)
    assert (card.device.index, card.bus) == (1, "0000:01:00.0")
    assert [c.device.index for c in bench_egpu_pool.select_cards(mx, data, count=2)] == [1, 2]
    assert [c.device.index for c in bench_egpu_pool.select_cards(mx, data)] == [1, 2, 3]
    two = SimpleNamespace(gpu="gpu", device_count=lambda _: 2, device_info=infos[:2].__getitem__, Device=mx.Device)
    with pytest.raises(RuntimeError, match="2 distinct external Vulkan GPU"):
        bench_egpu_pool.select_cards(two, {"devices": data["devices"][:2]}, count=2)


def test_pin_device_exports_the_selected_cards_backend_index():
    # A real Card from select_cards: the index lives on card.device, not on the Card itself.
    mx, data, _ = inventory()
    (card,) = bench_egpu_pool.select_cards(mx, data, count=1)
    with patch.dict(os.environ, {}, clear=True):
        assert bench.pin_device(card) == 1 and os.environ[bench.DEVICE_INDEX_ENV] == "1"


def nvidia_card():
    return bench_egpu_pool.Card(
        SimpleNamespace(index=0, name="NVIDIA GeForce RTX 5090", pci_bus="0001:09:00.0", kind="egpu"),
        "0001:09:00.0",
        {"device_name": "NVIDIA GeForce RTX 5090", "vendor_id": 0x10DE, "device_id": 11524, "driver": "NVIDIA", "driver_info": "x", "driver_version": 1},
    )


OTHER_CARDS_HOLDERS = (
    # Both spellings NVML uses for a bus id, on cards this run did not select.
    "00000001:07:00.0, 900001, /home/lane/venv/bin/python\n"
    "0001:0b:00.0, 900003, /home/lane/venv/bin/python"
)


def test_require_quiescent_refuses_a_holder_on_the_selected_card_only():
    card = nvidia_card()
    holders = OTHER_CARDS_HOLDERS + "\n00000001:09:00.0, 905146, /home/lane/venv/bin/python"
    with (
        patch.object(bench, "command", return_value=holders),
        patch.object(bench_egpu_pool.Card, "nvidia", return_value="2"),
        pytest.raises(RuntimeError, match="another process holds NVIDIA GeForce RTX 5090.*905146"),
    ):
        bench.require_quiescent(card)
    # The four-digit spelling NVML sometimes prints matches the same card.
    with (
        patch.object(bench, "command", return_value="0001:09:00.0, 905147, /home/lane/venv/bin/python"),
        patch.object(bench_egpu_pool.Card, "nvidia", return_value="2"),
        pytest.raises(RuntimeError, match="another process holds.*905147"),
    ):
        bench.require_quiescent(card)
    with patch.object(bench, "command", return_value=OTHER_CARDS_HOLDERS) as command, patch.object(bench_egpu_pool.Card, "nvidia", return_value="2"):
        assert bench.require_quiescent(card) == []
    assert command.call_args.args[:2] == ("nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,process_name")


def test_require_quiescent_ignores_the_harness_itself_and_other_cards_holders():
    card = nvidia_card()
    with (
        patch.object(bench, "command", return_value=f"00000001:09:00.0, {os.getpid()}, /proc/self/exe"),
        patch.object(bench_egpu_pool.Card, "nvidia", return_value="2"),
    ):
        assert bench.require_quiescent(card) == []
    # A holder on a second NVIDIA card must not refuse this card's run.
    with (
        patch.object(bench, "command", return_value=OTHER_CARDS_HOLDERS),
        patch.object(bench_egpu_pool.Card, "nvidia", return_value="2"),
    ):
        assert bench.require_quiescent(card) == []


def test_require_quiescent_refuses_an_unlisted_client_only_the_memory_total_shows():
    card = nvidia_card()
    # nvidia-smi lists CUDA clients; a graphics or Vulkan client shows only in the total.
    with (
        patch.object(bench, "command", return_value=""),
        patch.object(bench_egpu_pool.Card, "nvidia", return_value="4096"),
        pytest.raises(RuntimeError, match="4096 MiB outside any listed process"),
    ):
        bench.require_quiescent(card)
    with (
        patch.object(bench, "command", return_value=""),
        patch.object(bench_egpu_pool.Card, "nvidia", return_value=None),
        pytest.raises(RuntimeError, match="could not read the memory in use"),
    ):
        bench.require_quiescent(card)
    with patch.object(bench, "command", return_value=""), patch.object(bench_egpu_pool.Card, "nvidia", return_value=str(bench.IDLE_MAX_MIB)):
        assert bench.require_quiescent(card) == []


def test_require_quiescent_skips_a_card_without_a_per_process_view():
    mx, data, _ = inventory()  # the fixture's cards are not NVIDIA: no per-process view, no call
    (other,) = bench_egpu_pool.select_cards(mx, data, count=1)
    with patch.object(bench, "command") as command, patch.object(bench_egpu_pool.Card, "nvidia") as nvidia:
        assert bench.require_quiescent(other) is None
        command.assert_not_called()
        nvidia.assert_not_called()


def test_reopen_smoke_reopens_the_card_in_a_fresh_pinned_process():
    # A real Card from select_cards: the probe runs under the inherited pin and must name the card.
    mx, data, _ = inventory()
    (card,) = bench_egpu_pool.select_cards(mx, data, count=1)
    ok = f"buffer round trip: OK {card.device.name} {card.bus}"
    with patch.object(bench, "command", return_value=ok) as command:
        assert bench.reopen_smoke(card) == ok
    args = command.call_args.args
    assert args[:3] == (sys.executable, "-c", bench.REOPEN_PROBE) and args[3:] == (card.device.name, card.bus)
    assert "mx.set_default_device(mx.gpu)" in bench.REOPEN_PROBE and "np.array_equal" in bench.REOPEN_PROBE
    for bad in ("buffer round trip: MISMATCH Test GPU 0000:01:00.0", f"buffer round trip: OK other card {card.bus}"):
        with patch.object(bench, "command", return_value=bad), pytest.raises(RuntimeError, match="GPU reopen failed"):
            bench.reopen_smoke(card)


def test_server_log_tail_reads_the_end_and_survives_a_missing_file(tmp_path):
    log = tmp_path / "egpu-slots.server.log"
    log.write_text("".join(f"line {i}\n" for i in range(100)))
    tail = bench.server_log_tail(log, lines=5)
    assert tail == "line 95\nline 96\nline 97\nline 98\nline 99\n"
    assert bench.server_log_tail(tmp_path / "missing.log") == "(no server log)\n"


def test_every_committed_receipt_still_recomputes():
    receipts = sorted((Path(__file__).resolve().parents[1] / "receipts").rglob("egpu-slots.json"))
    assert receipts
    for path in receipts:
        assert "Peak eGPU temperature" in gate.report(json.loads(path.read_text())), path
