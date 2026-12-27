"""SoC thermal pressure sampling for the serve inference loop.

Apple Silicon exposes no SoC thermal zone: /sys/class/thermal carries only
macsmc-battery (community record 47bd68fd, 13-inch M1). The die sensors and
the fans are hwmon channels of the macsmc device, labelled by SMC key. The
sampler reads them, the hook halves the prefill chunk per request while the
pressure is over the threshold, and /health publishes the reading.
"""

import json
import os
import sys
import types
import unittest
import weakref
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "serve"))

from mlx_omarchy_serve import _mlxlm_server as shim  # noqa: E402
from mlx_omarchy_serve import thermal  # noqa: E402


def hwmon(root: Path, name: str, temps: dict[str, tuple[int, str | None]] | None = None,
          fans: dict[str, int] | None = None) -> None:
    """One hwmon device: temps map tempN_input -> (millidegrees, label)."""
    dev = root / f"hwmon{len(list(root.glob('hwmon*')))}"
    dev.mkdir(parents=True)
    (dev / "name").write_text(name + "\n")
    for channel, (value, label) in (temps or {}).items():
        (dev / channel).write_text(f"{value}\n")
        if label is not None:
            (dev / channel.replace("_input", "_label")).write_text(label + "\n")
    for channel, rpm in (fans or {}).items():
        (dev / channel).write_text(f"{rpm}\n")


class PressureTests(unittest.TestCase):
    def test_headroom_model(self):
        self.assertEqual(thermal.pressure(None), 0.0)
        self.assertEqual(thermal.pressure(30.0), 0.0)
        self.assertEqual(thermal.pressure(thermal.PRESSURE_NOMINAL_C), 0.0)
        mid = (thermal.PRESSURE_NOMINAL_C + thermal.PRESSURE_CRITICAL_C) / 2
        self.assertAlmostEqual(thermal.pressure(mid), 0.5)
        self.assertEqual(thermal.pressure(thermal.PRESSURE_CRITICAL_C), 1.0)
        self.assertEqual(thermal.pressure(120.0), 1.0)

    def test_step_cap_halves_over_threshold_and_floors(self):
        admitted = 512
        self.assertEqual(thermal.step_cap(admitted, thermal.PRESSURE_THRESHOLD), admitted)
        self.assertEqual(thermal.step_cap(admitted, thermal.PRESSURE_THRESHOLD + 0.01), 256)
        self.assertEqual(thermal.step_cap(admitted, 1.0), 256)
        self.assertEqual(thermal.step_cap(100, 0.9), thermal.MIN_PREFILL_STEP_TOKENS)
        self.assertEqual(thermal.step_cap(thermal.MIN_PREFILL_STEP_TOKENS, 0.9),
                         thermal.MIN_PREFILL_STEP_TOKENS)


class ReadSampleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(__import__("tempfile").TemporaryDirectory())) / "hwmon"
        self.root.mkdir()

    def test_hottest_soc_sensor_and_fastest_fan(self):
        # nvme runs hotter than the die but is not the SoC: ignored.
        hwmon(self.root, "nvme", {"temp1_input": (70000, "Composite")})
        hwmon(self.root, "macsmc", {"temp1_input": (45500, "Tp01"),
                                    "temp2_input": (61250, "Tg0j"),
                                    "temp3_input": (60000, "Tp0j")},
              {"fan1_input": 3200, "fan2_input": 2900})
        sample = thermal.read_sample(self.root)
        self.assertEqual(sample.temp_c, 61.25)
        self.assertEqual(sample.sensor, "hwmon:macsmc:Tg0j")
        self.assertEqual(sample.fan_rpm, 3200)
        self.assertAlmostEqual(sample.pressure, thermal.pressure(61.25), places=3)

    def test_label_hint_names_the_soc_on_an_unlabelled_device(self):
        hwmon(self.root, "acpitz", {"temp1_input": (50000, "CPU die")})
        sample = thermal.read_sample(self.root)
        self.assertEqual((sample.temp_c, sample.sensor, sample.fan_rpm), (50.0, "hwmon:acpitz:CPU die", None))

    def test_fanless_soc(self):
        hwmon(self.root, "macsmc", {"temp1_input": (40000, "Tp0j")})
        self.assertIsNone(thermal.read_sample(self.root).fan_rpm)

    def test_host_without_soc_sensors_claims_no_pressure(self):
        hwmon(self.root, "nvme", {"temp1_input": (95000, "Composite")})
        sample = thermal.read_sample(self.root)
        self.assertEqual((sample.pressure, sample.temp_c, sample.fan_rpm), (0.0, None, None))
        self.assertEqual(thermal.read_sample(self.root / "missing").pressure, 0.0)


def fake_server(step=512):
    """A ResponseGenerator and BatchGenerator with the surfaces the hook uses."""
    mod = types.SimpleNamespace()
    calls = []

    class ResponseGenerator:
        def __init__(self):
            self.cli_args = types.SimpleNamespace(prefill_step_size=step, model="some/model")

        def _tokenize(self, tokenizer, request, args):
            calls.append(self.cli_args.prefill_step_size)
            return "tokenized"

    class BatchGenerator:
        def __init__(self, *args, prefill_step_size=None, **kwargs):
            self.prefill_step_size = prefill_step_size

    mod.ResponseGenerator = ResponseGenerator
    mod.BatchGenerator = BatchGenerator
    mod.calls = calls
    return mod


def hot(): return thermal.ThermalSample(0.9, 92.0, "hwmon:macsmc:Tg0j", 3200)
def cool(): return thermal.ThermalSample(0.1, 64.0, "hwmon:macsmc:Tg0j", 1800)


class ThermalStepHookTests(unittest.TestCase):
    def test_hot_request_halves_both_chunk_surfaces_and_coolest_restores(self):
        mod = fake_server(step=512)
        shim.install_thermal_step(mod)
        gen = mod.ResponseGenerator()
        # Upstream builds the batch generator after the first tokenization.
        with mock.patch.object(thermal, "read_sample", return_value=cool()):
            self.assertEqual(gen._tokenize(None, None, None), "tokenized")
            self.assertEqual(gen.cli_args.prefill_step_size, 512)
        batch = mod.BatchGenerator(prefill_step_size=gen.cli_args.prefill_step_size)
        with mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
            self.assertEqual(gen.cli_args.prefill_step_size, 256)
            self.assertEqual(batch.prefill_step_size, 256)
            gen._tokenize(None, None, None)  # no compounding
            self.assertEqual(gen.cli_args.prefill_step_size, 256)
        with mock.patch.object(thermal, "read_sample", return_value=cool()):
            gen._tokenize(None, None, None)
        self.assertEqual(gen.cli_args.prefill_step_size, 512)
        self.assertEqual(batch.prefill_step_size, 512)
        self.assertEqual(mod.calls, [512, 256, 256, 512])

    def test_only_the_live_batch_generator_is_tracked(self):
        mod = fake_server()
        shim.install_thermal_step(mod)
        gen = mod.ResponseGenerator()
        gen._tokenize(None, None, None)
        old = mod.BatchGenerator(prefill_step_size=512)
        live = mod.BatchGenerator(prefill_step_size=512)
        with mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
        self.assertEqual(live.prefill_step_size, 256)
        self.assertEqual(old.prefill_step_size, 512)

    def test_a_dropped_generator_is_not_pinned_and_its_slot_is_skipped(self):
        import gc
        mod = fake_server()
        shim.install_thermal_step(mod)
        gen = mod.ResponseGenerator()
        gen._tokenize(None, None, None)
        gone = mod.BatchGenerator(prefill_step_size=512)
        ref = weakref.ref(gone)
        del gone
        gc.collect()
        self.assertIsNone(ref())
        with mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
        self.assertEqual(gen.cli_args.prefill_step_size, 256)

    def test_kill_switch_keeps_the_admitted_chunk(self):
        mod = fake_server(step=512)
        with mock.patch.dict(os.environ, {shim.THERMAL_STEP_ENV: "0"}), \
                mock.patch.object(thermal, "read_sample", return_value=hot()):
            shim.install_thermal_step(mod)
            gen = mod.ResponseGenerator()
            gen._tokenize(None, None, None)
        self.assertEqual(gen.cli_args.prefill_step_size, 512)

    def test_install_is_idempotent_and_tolerates_stub_servers(self):
        mod = fake_server()
        shim.install_thermal_step(mod)
        shim.install_thermal_step(mod)
        gen = mod.ResponseGenerator()
        with mock.patch.object(thermal, "read_sample", return_value=hot()) as read:
            gen._tokenize(None, None, None)
        self.assertEqual(read.call_count, 1)
        shim.install_thermal_step(types.SimpleNamespace())  # no surfaces: no-op

    def test_no_admitted_chunk_leaves_the_choice_to_mlx_lm(self):
        mod = fake_server(step=None)
        shim.install_thermal_step(mod)
        gen = mod.ResponseGenerator()
        with mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
        self.assertIsNone(gen.cli_args.prefill_step_size)


class HealthThermalTests(unittest.TestCase):
    """GET /health publishes a fresh reading and the chunk the loop runs."""

    def test_payload_carries_the_sample_and_the_live_chunk(self):
        import io

        class Handler:
            def __init__(self, response_generator):
                self.response_generator = response_generator
                self.path = "/health"
                self.wfile = io.BytesIO()
                self.headers = []

            send_response = lambda self, status: setattr(self, "status", status)
            send_header = lambda self, key, value: self.headers.append((key, value))
            end_headers = lambda self: None
            _set_completion_headers = lambda self, status_code=200: self.send_response(status_code)
            do_POST = lambda self: None

        gen = fake_server(step=256).ResponseGenerator()
        with mock.patch.object(thermal, "read_sample", return_value=hot()) as read:
            mod = types.SimpleNamespace(ThreadingHTTPServer=object, APIHandler=Handler)
            # The route wraps _run_http_server and builds its handler class at run time.
            captured = {}
            mod._run_http_server = lambda *a, handler_class=None, **k: captured.update(h=handler_class)
            shim.install_health_route(mod)
            mod._run_http_server(1, 2, None)
            h = captured["h"](gen)
            h.do_GET()
        out = json.loads(h.wfile.getvalue())
        self.assertEqual(read.call_count, 1)
        self.assertEqual(out["thermal"], {"pressure": 0.9, "temp_c": 92.0,
                                          "sensor": "hwmon:macsmc:Tg0j", "fan_rpm": 3200})
        self.assertEqual(out["prefill_step"], 256)


if __name__ == "__main__":
    unittest.main()
