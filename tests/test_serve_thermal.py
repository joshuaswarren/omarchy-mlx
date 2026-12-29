"""SoC thermal pressure: the sampler and the batch governor it feeds.

Apple Silicon exposes no SoC thermal zone: /sys/class/thermal carries only
macsmc-battery (community record 47bd68fd, 13-inch M1). The die sensors and
the fans are hwmon channels of the macsmc device, labelled by SMC key. The
sampler reads them; the governor closes the loop from a reading to the
sizes the batch runs with and to whether new requests are admitted or
queued; /health publishes the decision. The fake server below carries the
surfaces the pinned mlx-lm 0.31.3 loop gives the governor;
test_serve_thermal_pinned_loop.py drives that real loop.
"""

import contextlib
import io
import json
import os
import queue
import sys
import threading
import time
import types
import unittest
import weakref
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "serve"))

from mlx_omarchy_serve import _mlxlm_server as shim  # noqa: E402
from mlx_omarchy_serve import thermal  # noqa: E402

# Every turn of the loop senses, so a test can flip the reading per call.
SENSE_EVERY_TURN = mock.patch.object(thermal, "SAMPLE_INTERVAL_S", 0)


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


def reading(pressure: float) -> thermal.ThermalSample:
    temp = thermal.PRESSURE_NOMINAL_C + pressure * (thermal.PRESSURE_CRITICAL_C - thermal.PRESSURE_NOMINAL_C)
    return thermal.ThermalSample(pressure, temp, "hwmon:macsmc:Tg0j", 3200 if pressure > 0.5 else 1800)


def hot(): return thermal.ThermalSample(0.9, 92.0, "hwmon:macsmc:Tg0j", 3200)
def cool(): return thermal.ThermalSample(0.1, 64.0, "hwmon:macsmc:Tg0j", 1800)


class SamplerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(__import__("tempfile").TemporaryDirectory())) / "hwmon"
        self.root.mkdir()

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

    def test_only_the_hottest_soc_channel_needs_a_label_even_with_ties(self):
        hwmon(self.root, "coretemp", {"temp1_input": (60000, "Package")})
        hwmon(self.root, "macsmc", {"temp1_input": (71000, "T1"),
                                    "temp2_input": (81250, "T2"),
                                    "temp10_input": (81250, "T10")})
        hwmon(self.root, "gpu", {"temp1_input": (81250, "T3")}, {"fan1_input": 3100})
        with mock.patch.object(thermal, "_read", wraps=thermal._read) as read:
            sample = thermal.read_sample(self.root)
        # Sorted paths put temp10 before temp2. A later tie must not replace it.
        self.assertEqual(sample, thermal.ThermalSample(0.607, 81.25, "hwmon:macsmc:T10", 3100))
        labels = [call.args[0] for call in read.call_args_list if call.args[0].name.endswith("_label")]
        self.assertEqual(labels, [self.root / "hwmon1/temp10_label"])

    def test_label_filter_skips_unrelated_inputs_but_keeps_their_fans(self):
        hwmon(self.root, "macsmc", {"temp1_input": (65000, "T1")})
        hwmon(self.root, "board", {"temp1_input": (97000, "Storage"),
                                   "temp2_input": (92000, "CPU die"),
                                   "temp3_input": (99000, None)}, {"fan1_input": 4000})
        with mock.patch.object(thermal, "_read", wraps=thermal._read) as read:
            sample = thermal.read_sample(self.root)
        self.assertEqual(sample, thermal.ThermalSample(0.914, 92.0, "hwmon:board:CPU die", 4000))
        paths = [call.args[0] for call in read.call_args_list]
        self.assertNotIn(self.root / "hwmon1/temp1_input", paths)
        self.assertNotIn(self.root / "hwmon1/temp3_input", paths)
        self.assertEqual(paths.count(self.root / "hwmon1/temp2_label"), 1)

    def test_governor_follows_a_new_winner_and_falls_back_to_its_channel_name(self):
        hwmon(self.root, "macsmc", {"temp1_input": (95000, "T1"), "temp2_input": (60000, None)})
        gov = thermal.BatchGovernor(sample=lambda: thermal.read_sample(self.root), interval=0)
        gov.admit(batch_size=8, prefill_batch_size=4, prefill_step=512)
        critical = thermal.ThermalSample(1.0, 95.0, "hwmon:macsmc:T1", None)
        self.assertEqual(gov.observe(), thermal.GovernorDecision(1, 2, 256, True, critical, 8))
        (self.root / "hwmon0/temp1_input").write_text("invalid\n")
        nominal = thermal.ThermalSample(0.0, 60.0, "hwmon:macsmc:temp2_input", None)
        self.assertEqual(gov.observe(), thermal.GovernorDecision(8, 4, 512, False, nominal, 8))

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


def governor(readings, **admitted):
    """A governor on a scripted reading list and a hand-turned clock."""
    clock = [0.0]
    script = iter(readings)
    gov = thermal.BatchGovernor(sample=lambda: next(script), clock=lambda: clock[0])
    gov.admit(**admitted)
    return gov, clock


class GovernorTests(unittest.TestCase):
    """The loop from one reading to the sizes the batch runs with."""

    def test_over_the_threshold_every_batch_size_is_cut_by_at_least_a_fifth_and_requests_queue(self):
        for admitted in range(2, 65):
            gov, _ = governor([hot()], batch_size=admitted, prefill_batch_size=admitted)
            decision = gov.observe()
            self.assertTrue(decision.queueing, admitted)
            for size in (decision.batch_size, decision.prefill_batch_size):
                self.assertLessEqual(size, admitted * (1 - thermal.MIN_BATCH_REDUCTION), admitted)
                self.assertGreaterEqual(size, thermal.MIN_BATCH_SIZE)

    def test_over_the_threshold_the_prefill_chunk_halves_to_its_floor(self):
        gov, _ = governor([hot()], prefill_step=512)
        decision = gov.observe()
        self.assertEqual(decision.prefill_step, 256)
        self.assertLessEqual(decision.prefill_step, 512 * (1 - thermal.MIN_BATCH_REDUCTION))

    def test_at_or_under_the_threshold_the_admitted_sizes_stand_and_nothing_queues(self):
        for pressure in (0.0, 0.49, thermal.PRESSURE_THRESHOLD):
            gov, _ = governor([reading(pressure)], batch_size=32, prefill_batch_size=8, prefill_step=512)
            decision = gov.observe()
            self.assertEqual((decision.queueing, decision.batch_size, decision.prefill_batch_size,
                              decision.prefill_step), (False, 32, 8, 512), pressure)

    def test_hot_holds_through_the_hysteresis_band_and_releases_below_it(self):
        band = thermal.PRESSURE_THRESHOLD - thermal.HYSTERESIS / 2
        below = thermal.PRESSURE_THRESHOLD - thermal.HYSTERESIS - 0.01
        gov, clock = governor([hot(), reading(band), reading(below), reading(band)])
        self.assertTrue(gov.observe().queueing)
        clock[0] += 2
        self.assertTrue(gov.observe().queueing, "a reading inside the band keeps the hot state")
        clock[0] += 2
        self.assertFalse(gov.observe().queueing, "below the band the loop stands down")
        clock[0] += 2
        self.assertFalse(gov.observe().queueing, "a cool loop does not heat up inside the band")

    def test_two_hot_turns_never_compound_the_cut(self):
        gov, clock = governor([hot(), hot()], batch_size=32, prefill_batch_size=8, prefill_step=512)
        first = gov.observe()
        clock[0] += 2
        self.assertEqual(gov.observe(), first)
        self.assertEqual((first.batch_size, first.prefill_batch_size, first.prefill_step), (16, 4, 256))

    def test_the_admitted_sizes_are_recorded_once(self):
        gov, clock = governor([hot(), hot()], batch_size=32, prefill_batch_size=8, prefill_step=512)
        gov.observe()
        gov.admit(batch_size=4, prefill_batch_size=2, prefill_step=256)  # a generator rebuilt while hot
        clock[0] += 2
        decision = gov.observe()
        self.assertEqual((decision.batch_size, decision.prefill_batch_size, decision.prefill_step),
                         (16, 4, 256))

    def test_a_size_admitted_between_two_readings_governs_the_decision_at_once(self):
        reads = []
        sample = mock.Mock(side_effect=lambda: (reads.append(1), hot())[1])
        gov = thermal.BatchGovernor(sample=sample, clock=lambda: 0.0, interval=60.0)
        self.assertIsNone(gov.observe().batch_size)  # hot, but nothing admitted yet
        gov.admit(batch_size=8, prefill_step=512)  # the first generator is built
        decision = gov.observe()  # no new reading: the next one is a minute out
        self.assertEqual((decision.queueing, decision.batch_size, decision.prefill_batch_size,
                          decision.prefill_step), (True, 4, None, 256))
        self.assertEqual(len(reads), 1)

    def test_a_one_request_batch_cannot_shrink_but_still_queues(self):
        gov, _ = governor([hot()], batch_size=1, prefill_batch_size=1, prefill_step=512)
        decision = gov.observe()
        self.assertEqual((decision.queueing, decision.batch_size, decision.prefill_batch_size,
                          decision.prefill_step), (True, 1, 1, 256))

    def test_sizes_the_server_never_admitted_stay_ungoverned(self):
        gov, _ = governor([hot()])
        decision = gov.observe()
        self.assertEqual((decision.queueing, decision.batch_size, decision.prefill_batch_size,
                          decision.prefill_step), (True, None, None, None))

    def test_a_host_without_a_sensor_never_goes_hot(self):
        gov, _ = governor([thermal.ThermalSample(0.0, None, "no soc sensor", None)] * 3, batch_size=8)
        for _ in range(3):
            self.assertFalse(gov.observe().queueing)

    def test_the_loop_senses_at_most_once_per_interval(self):
        reads = []
        sample = mock.Mock(side_effect=lambda: (reads.append(1), hot())[1])
        clock = [0.0]
        gov = thermal.BatchGovernor(sample=sample, clock=lambda: clock[0])
        for _ in range(20):
            clock[0] += thermal.SAMPLE_INTERVAL_S / 10
            self.assertTrue(gov.observe().queueing)
        self.assertEqual(len(reads), 2)  # the first turn, then the one after a full interval
        self.assertEqual(sample.call_count, len(reads))

    def test_an_explicit_interval_pins_the_pace(self):
        reads = []
        sample = mock.Mock(side_effect=lambda: (reads.append(1), cool())[1])
        clock = [0.0]
        gov = thermal.BatchGovernor(sample=sample, clock=lambda: clock[0], interval=5.0)
        with mock.patch.object(thermal, "SAMPLE_INTERVAL_S", 0):
            gov.observe()
            clock[0] += 1
            gov.observe()
        self.assertEqual(len(reads), 1)
        clock[0] += 5
        gov.observe()
        self.assertEqual(len(reads), 2)


def fake_server(step=512, decode_concurrency=None, prompt_concurrency=None):
    """A ResponseGenerator and BatchGenerator with the surfaces the pinned
    mlx-lm 0.31.3 loop gives the governor: the chunk on both paths, the two
    batch sizes the generator reads on every step, the request poll, and
    the three places a live generator keeps sequences."""
    mod = types.SimpleNamespace()
    calls = []

    class ResponseGenerator:
        def __init__(self):
            self.cli_args = types.SimpleNamespace(prefill_step_size=step, model="some/model",
                                                  decode_concurrency=decode_concurrency,
                                                  prompt_concurrency=prompt_concurrency)
            self.requests = queue.Queue()
            self._is_distributed = False

        def _tokenize(self, tokenizer, request, args):
            calls.append(self.cli_args.prefill_step_size)
            return "tokenized"

        def _next_request(self, timeout=None):  # upstream: a timeout waits, None polls
            try:
                if timeout is not None:
                    return self.requests.get(timeout=timeout)
                return self.requests.get_nowait()
            except queue.Empty:
                return None

    class BatchGenerator:
        def __init__(self, *args, completion_batch_size=32, prefill_batch_size=8,
                     prefill_step_size=None, **kwargs):
            self.completion_batch_size = max(completion_batch_size, prefill_batch_size)
            self.prefill_batch_size = prefill_batch_size
            self.prefill_step_size = prefill_step_size
            self._generation_batch = []
            self._prompt_batch = []
            self._unprocessed_sequences = []
            self.closed = False

        def next(self):
            return [], []

        def close(self):
            self.closed = True

    mod.ResponseGenerator = ResponseGenerator
    mod.BatchGenerator = BatchGenerator
    mod.calls = calls
    return mod


def sizes(batch):
    return (batch.completion_batch_size, batch.prefill_batch_size, batch.prefill_step_size)


class GovernorHookTests(unittest.TestCase):
    """The governor installed on a server: what the loop and a request see."""

    def test_hot_request_halves_both_chunk_surfaces_and_coolest_restores(self):
        mod = fake_server(step=512)
        shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        # Upstream builds the batch generator before the first tokenization.
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=cool()):
            self.assertEqual(gen._tokenize(None, None, None), "tokenized")
            self.assertEqual(gen.cli_args.prefill_step_size, 512)
        batch = mod.BatchGenerator(prefill_step_size=gen.cli_args.prefill_step_size)
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
            self.assertEqual(gen.cli_args.prefill_step_size, 256)
            self.assertEqual(batch.prefill_step_size, 256)
            gen._tokenize(None, None, None)  # no compounding
            self.assertEqual(gen.cli_args.prefill_step_size, 256)
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=cool()):
            gen._tokenize(None, None, None)
        self.assertEqual(gen.cli_args.prefill_step_size, 512)
        self.assertEqual(batch.prefill_step_size, 512)
        self.assertEqual(mod.calls, [512, 256, 256, 512])

    def test_only_the_live_batch_generator_is_tracked(self):
        mod = fake_server()
        shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        # Start from a cool reading, as the loop would: an unmocked first turn
        # senses the real sensor, and on a hot host the governor is already
        # cutting when ``old`` is built, so the hook halves it too.
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=cool()):
            gen._tokenize(None, None, None)
        old = mod.BatchGenerator(prefill_step_size=512)
        live = mod.BatchGenerator(prefill_step_size=512)
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
        self.assertEqual(live.prefill_step_size, 256)
        self.assertEqual(old.prefill_step_size, 512)

    def test_a_dropped_generator_is_not_pinned_and_its_slot_is_skipped(self):
        import gc
        mod = fake_server()
        shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        gen._tokenize(None, None, None)
        gone = mod.BatchGenerator(prefill_step_size=512)
        ref = weakref.ref(gone)
        del gone
        gc.collect()
        self.assertIsNone(ref())
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
        self.assertEqual(gen.cli_args.prefill_step_size, 256)

    def test_no_admitted_chunk_leaves_the_choice_to_mlx_lm(self):
        mod = fake_server(step=None)
        shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
        self.assertIsNone(gen.cli_args.prefill_step_size)

    def test_install_is_idempotent_and_tolerates_stub_servers(self):
        mod = fake_server()
        first = shim.install_thermal_governor(mod)
        self.assertIsNotNone(first)
        self.assertIsNone(shim.install_thermal_governor(mod))  # already installed
        gen = mod.ResponseGenerator()
        with mock.patch.object(thermal, "read_sample", return_value=hot()) as read:
            gen._tokenize(None, None, None)
        self.assertEqual(read.call_count, 1)
        self.assertIsNone(shim.install_thermal_governor(types.SimpleNamespace()))  # no surfaces: no-op

    def test_kill_switch_installs_nothing(self):
        mod = fake_server(step=512, decode_concurrency=8, prompt_concurrency=4)
        with mock.patch.dict(os.environ, {shim.THERMAL_STEP_ENV: "0"}), \
                mock.patch.object(thermal, "read_sample", return_value=hot()) as read:
            self.assertIsNone(shim.install_thermal_governor(mod))
            gen = mod.ResponseGenerator()
            batch = mod.BatchGenerator(completion_batch_size=8, prefill_batch_size=4, prefill_step_size=512)
            gen._tokenize(None, None, None)
            job = ("rqueue", "request", "args")
            gen.requests.put(job)
            self.assertIs(gen._next_request(), job)
        self.assertEqual(read.call_count, 0)
        self.assertEqual(gen.cli_args.prefill_step_size, 512)
        self.assertEqual(sizes(batch), (8, 4, 512))

    def test_hot_poll_shrinks_the_live_batch_by_at_least_a_fifth_and_coolest_restores_it(self):
        mod = fake_server(step=2048, decode_concurrency=32, prompt_concurrency=8)
        shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        batch = mod.BatchGenerator(completion_batch_size=32, prefill_batch_size=8, prefill_step_size=2048)
        admitted = sizes(batch)
        self.assertEqual(admitted, (32, 8, 2048))
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            self.assertIsNone(gen._next_request())  # an empty poll is one turn of the loop
        hot_sizes = sizes(batch)
        for now, was in zip(hot_sizes, admitted):
            self.assertLessEqual(now, was * (1 - thermal.MIN_BATCH_REDUCTION))
        self.assertEqual(hot_sizes, (16, 4, 1024))
        self.assertEqual(gen.cli_args.prefill_step_size, 1024)
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=cool()):
            gen._next_request()
        self.assertEqual(sizes(batch), admitted)
        self.assertEqual(gen.cli_args.prefill_step_size, 2048)

    def test_a_generator_built_while_hot_starts_at_the_governed_sizes(self):
        mod = fake_server(step=512, decode_concurrency=32, prompt_concurrency=8)
        shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)  # the first request turns the loop hot
            batch = mod.BatchGenerator(completion_batch_size=32, prefill_batch_size=8,
                                       prefill_step_size=gen.cli_args.prefill_step_size)
        self.assertEqual(sizes(batch), (16, 4, 256))

    def test_nothing_is_governed_before_the_loops_first_turn_says_whose_batch_it_is(self):
        """Upstream polls before it builds a generator; should a build ever
        come first, it starts as launched and the first turn governs it."""
        mod = fake_server(step=512, decode_concurrency=8, prompt_concurrency=4)
        shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()) as read:
            batch = mod.BatchGenerator(completion_batch_size=8, prefill_batch_size=4,
                                       prefill_step_size=512)
            self.assertEqual((read.call_count, sizes(batch)), (0, (8, 4, 512)))
            self.assertIsNone(gen._next_request())  # the first turn: this server governs alone
            self.assertEqual(sizes(batch), (4, 2, 256))

    def test_a_distributed_server_is_left_as_launched_even_if_a_batch_is_built_first(self):
        mod = fake_server(step=512, decode_concurrency=2, prompt_concurrency=2)
        shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        gen._is_distributed = True
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()) as read:
            batch = mod.BatchGenerator(completion_batch_size=2, prefill_batch_size=2,
                                       prefill_step_size=512)
            job = ("rqueue", "request", "args")
            gen.requests.put(job)
            self.assertIs(gen._next_request(), job)
            gen._tokenize(None, None, None)
        self.assertEqual(read.call_count, 0)
        self.assertEqual((gen.cli_args.prefill_step_size, sizes(batch)), (512, (2, 2, 512)))

    def test_hot_and_full_queue_holds_the_request_until_the_batch_drains(self):
        mod = fake_server(step=512, decode_concurrency=2, prompt_concurrency=2)
        shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
            batch = mod.BatchGenerator(completion_batch_size=2, prefill_batch_size=2)
            self.assertEqual(batch.completion_batch_size, 1)  # two admitted requests became one
            batch._generation_batch.append("decoding")
            job = ("rqueue", "request", "args")
            gen.requests.put(job)
            self.assertIsNone(gen._next_request())  # queued, not admitted
            self.assertIsNone(gen._next_request(0.01))
            self.assertEqual(list(gen._omarchy_held), [job])
            batch._generation_batch.clear()  # the decode finished; still hot
            self.assertIs(gen._next_request(), job)
            self.assertEqual(list(gen._omarchy_held), [])

    def test_nothing_queues_below_the_threshold_or_while_the_batch_has_room(self):
        mod = fake_server(step=512, decode_concurrency=4, prompt_concurrency=4)
        shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=cool()):
            gen._tokenize(None, None, None)
            batch = mod.BatchGenerator(completion_batch_size=4, prefill_batch_size=4)
            batch._generation_batch.extend(["a", "b", "c", "d"])
            cool_job = ("rqueue", "cool", "args")
            gen.requests.put(cool_job)
            self.assertIs(gen._next_request(), cool_job)  # full, but not hot: admitted
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            batch._generation_batch.clear()
            room_job = ("rqueue", "room", "args")
            gen.requests.put(room_job)
            self.assertIs(gen._next_request(), room_job)  # hot, but the batch has room: admitted
            self.assertFalse(hasattr(gen, "_omarchy_held"))
            # Sequences the generator itself is still waiting to prefill count as occupied.
            batch._unprocessed_sequences.extend(["a", "b"])
            held_job = ("rqueue", "held", "args")
            gen.requests.put(held_job)
            self.assertIsNone(gen._next_request())

    def test_the_waiting_request_goes_before_newer_arrivals(self):
        mod = fake_server(step=512, decode_concurrency=2, prompt_concurrency=2)
        shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
            batch = mod.BatchGenerator(completion_batch_size=2, prefill_batch_size=2)
            batch._generation_batch.append("decoding")
            first, second = ("rqueue", "first", "args"), ("rqueue", "second", "args")
            gen.requests.put(first)
            self.assertIsNone(gen._next_request())
            gen.requests.put(second)
            self.assertIsNone(gen._next_request())  # the batch is still full
            self.assertEqual(list(gen._omarchy_held), [first])  # the newer arrival waits in the server's queue
            self.assertEqual(gen.requests.qsize(), 1)
            batch._generation_batch.clear()
            self.assertIs(gen._next_request(), first)  # the held request goes before the queued one
            self.assertIs(gen._next_request(), second)
            self.assertEqual(list(gen._omarchy_held), [])
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=cool()):
            late = ("rqueue", "late", "args")
            gen.requests.put(late)
            self.assertIs(gen._next_request(), late)

    def test_coolest_releases_the_waiting_request_without_waiting_for_the_batch(self):
        mod = fake_server(step=512, decode_concurrency=2, prompt_concurrency=2)
        shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
            batch = mod.BatchGenerator(completion_batch_size=2, prefill_batch_size=2)
            batch._generation_batch.append("decoding")
            job = ("rqueue", "request", "args")
            gen.requests.put(job)
            self.assertIsNone(gen._next_request())
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=cool()):
            self.assertIs(gen._next_request(), job)

    def test_a_closed_generator_holds_nothing_so_the_queue_never_waits_on_it(self):
        mod = fake_server(step=512, decode_concurrency=2, prompt_concurrency=2)
        shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
            batch = mod.BatchGenerator(completion_batch_size=2, prefill_batch_size=2)
            batch._generation_batch.append("decoding")
            job = ("rqueue", "request", "args")
            gen.requests.put(job)
            self.assertIsNone(gen._next_request())
            batch.close()  # the loop tore the batch down (model switch, failed batch)
            self.assertIs(gen._next_request(), job)

    def test_a_distributed_server_is_left_as_launched(self):
        """Ranks must admit the same requests in the same turn on the same
        sizes: one rank's hot die cannot shrink its batch alone."""
        mod = fake_server(step=512, decode_concurrency=2, prompt_concurrency=2)
        governor = shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        gen._is_distributed = True
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()) as read:
            gen._tokenize(None, None, None)
            batch = mod.BatchGenerator(completion_batch_size=2, prefill_batch_size=2,
                                       prefill_step_size=512)
            batch._generation_batch.append("decoding")
            job = ("rqueue", "request", "args")
            gen.requests.put(job)
            self.assertIs(gen._next_request(), job)
            self.assertIsNone(gen._next_request())
            self.assertFalse(hasattr(gen, "_omarchy_held"))
            self.assertEqual(read.call_count, 0)  # the loop never takes a turn
            out = health_payload(gen, governor)  # /health still publishes the bare reading
        self.assertEqual(read.call_count, 1)
        self.assertEqual((gen.cli_args.prefill_step_size, sizes(batch)), (512, (2, 2, 512)))
        self.assertEqual((out["prefill_step"], out["batch_size"], out["queueing"], out["queued"]),
                         (512, None, False, 0))

    def test_a_server_without_the_request_poll_still_governs_the_sizes(self):
        mod = fake_server(step=512, decode_concurrency=8, prompt_concurrency=4)
        del mod.ResponseGenerator._next_request  # a stub or a build with no poll surface
        self.assertIsNotNone(shim.install_thermal_governor(mod))
        gen = mod.ResponseGenerator()
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
            batch = mod.BatchGenerator(completion_batch_size=8, prefill_batch_size=4)
        self.assertEqual((gen.cli_args.prefill_step_size, sizes(batch)), (256, (4, 2, 256)))

    def test_an_unknown_generator_layout_never_reads_as_full(self):
        mod = fake_server(step=512, decode_concurrency=2, prompt_concurrency=2)
        shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
            odd = mod.BatchGenerator(completion_batch_size=2, prefill_batch_size=2)
            odd._generation_batch = ["decoding"]
            del odd._unprocessed_sequences
            job = ("rqueue", "request", "args")
            gen.requests.put(job)
            self.assertIs(gen._next_request(), job)

    def test_sizes_reach_the_generator_through_the_gate_and_health_proxies(self):
        """main() installs the governor first; the yield gate and the health
        route then wrap the tracked class in proxies that forward reads
        through __getattr__ (a write would land on the proxy). The governor
        must reach the instance it tracked, through all of them, and a
        close through the proxies must still release the queue."""
        mod = fake_server(step=512, decode_concurrency=8, prompt_concurrency=4)
        mod.APIHandler = type("APIHandler", (), {
            "__init__": lambda self, response_generator=None, **kw: setattr(
                self, "response_generator", response_generator)})
        mod.ThreadingHTTPServer = object
        mod._run_http_server = lambda host, port, response_generator, server_class=None, \
            handler_class=None: None
        governor = shim.install_thermal_governor(mod)
        shim.install_yield_gate(mod, shim.YieldGate())
        shim.install_health_route(mod, governor)
        gen = mod.ResponseGenerator()
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=cool()):
            gen._tokenize(None, None, None)
            proxy = mod.BatchGenerator(completion_batch_size=8, prefill_batch_size=4,
                                       prefill_step_size=512)
            real = proxy._real._eval._real  # under the health proxy and the gate's two layers
            self.assertEqual(sizes(real), (8, 4, 512))
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            real._generation_batch.extend(["a"] * 4)
            job = ("rqueue", "request", "args")
            gen.requests.put(job)
            self.assertIsNone(gen._next_request())  # four decoding is the governed four: queued
            self.assertEqual(sizes(real), (4, 2, 256))
            self.assertEqual(sizes(proxy), (4, 2, 256))  # reads still forward to the instance
            proxy.close()  # the loop tears the batch down through both proxies
            self.assertIs(gen._next_request(), job)

    def test_without_a_batch_surface_the_generator_is_left_alone(self):
        mod = fake_server(step=512)
        del mod.BatchGenerator
        self.assertIsNotNone(shim.install_thermal_governor(mod))
        gen = mod.ResponseGenerator()
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
            job = ("rqueue", "request", "args")
            gen.requests.put(job)
            self.assertIs(gen._next_request(), job)  # no batch to fill: nothing to hold for
        self.assertEqual(gen.cli_args.prefill_step_size, 256)


def health_payload(gen, governor=None):
    """One GET /health against `gen`; returns the decoded body."""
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

    mod = types.SimpleNamespace(ThreadingHTTPServer=object, APIHandler=Handler)
    # The route wraps _run_http_server and builds its handler class at run time.
    captured = {}
    mod._run_http_server = lambda *a, handler_class=None, **k: captured.update(h=handler_class)
    shim.install_health_route(mod, governor)
    mod._run_http_server(1, 2, None)
    h = captured["h"](gen)
    h.do_GET()
    return json.loads(h.wfile.getvalue())


class HealthThermalTests(unittest.TestCase):
    """GET /health publishes the reading, the chunk the loop runs, and
    under the governor the batch sizes and the queue it holds."""

    def test_payload_carries_the_sample_and_the_live_chunk(self):
        gen = fake_server(step=256).ResponseGenerator()
        with mock.patch.object(thermal, "read_sample", return_value=hot()) as read:
            out = health_payload(gen)
        self.assertEqual(read.call_count, 1)
        self.assertEqual(out["thermal"], {"pressure": 0.9, "temp_c": 92.0,
                                          "sensor": "hwmon:macsmc:Tg0j", "fan_rpm": 3200})
        self.assertEqual(out["prefill_step"], 256)
        # Nothing is governed without the governor: the fields say so.
        self.assertEqual((out["batch_size"], out["prefill_batch_size"], out["queueing"], out["queued"]),
                         (None, None, False, 0))

    def test_payload_carries_the_governor_decision_and_the_queue(self):
        mod = fake_server(step=512, decode_concurrency=8, prompt_concurrency=4)
        governor = shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=hot()):
            gen._tokenize(None, None, None)
            batch = mod.BatchGenerator(completion_batch_size=8, prefill_batch_size=4)
            batch._generation_batch.extend(["a", "b", "a", "b"])
            gen.requests.put(("rqueue", "request", "args"))
            self.assertIsNone(gen._next_request())
            out = health_payload(gen, governor)
        self.assertEqual(out["thermal"]["pressure"], 0.9)
        self.assertEqual((out["prefill_step"], out["batch_size"], out["prefill_batch_size"],
                          out["queueing"], out["queued"]), (256, 4, 2, True, 1))
        self.assertEqual(out["batch_size_multiplier"], 0.5)  # the polling fallback for the gate
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=cool()):
            out = health_payload(gen, governor)
        self.assertEqual((out["prefill_step"], out["batch_size"], out["prefill_batch_size"],
                          out["queueing"], out["queued"]), (512, 8, 4, False, 1))
        self.assertEqual(out["batch_size_multiplier"], 1.0)


def governor_with_events(readings, clock, **admitted):
    """A governor on a hand-turned clock that records every event it emits."""
    events = []
    script = iter(readings)
    gov = thermal.BatchGovernor(sample=lambda: next(script), clock=lambda: clock[0],
                                emit=events.append, sustained_seconds=thermal.SUSTAINED_SECONDS)
    gov.admit(**admitted)
    return gov, events


class SustainedPressureEventTests(unittest.TestCase):
    """The sustained thermal-pressure event the NeuralSplice admission gate reads."""

    def test_a_single_hot_reading_is_not_a_sustained_event(self):
        clock = [0.0]
        gov, events = governor_with_events([hot()], clock, batch_size=8, prefill_batch_size=4,
                                           prefill_step=512)
        decision = gov.observe()
        self.assertTrue(decision.queueing)  # the loop governs at once
        self.assertEqual(events, [])  # but one sample is not a throttle

    def test_the_event_fires_once_the_die_holds_over_the_threshold(self):
        clock = [0.0]
        readings = [hot()] * 40
        gov, events = governor_with_events(readings, clock, batch_size=8, prefill_batch_size=4,
                                           prefill_step=512)
        step = thermal.SAMPLE_INTERVAL_S
        gov.observe()
        self.assertEqual(events, [])
        # Walk the clock forward one interval per turn until the hold elapses.
        while not events:
            clock[0] += step
            gov.observe()
            self.assertLess(clock[0], thermal.SUSTAINED_SECONDS + 3 * step)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "thermal_pressure")
        self.assertEqual(events[0]["state"], "sustained")
        self.assertEqual(events[0]["batch_size_multiplier"], 0.5)
        self.assertGreaterEqual(events[0]["held_seconds"], thermal.SUSTAINED_SECONDS)

    def test_the_event_payload_carries_the_batch_size_multiplier(self):
        clock = [0.0]
        readings = [hot()] * 40
        gov, events = governor_with_events(readings, clock, batch_size=16, prefill_batch_size=8,
                                           prefill_step=512)
        gov.observe()
        clock[0] += thermal.SUSTAINED_SECONDS + thermal.SAMPLE_INTERVAL_S
        gov.observe()
        self.assertEqual(len(events), 1)
        payload = events[0]
        self.assertEqual(payload["batch_size_multiplier"], 0.5)
        self.assertEqual((payload["admitted_batch_size"], payload["batch_size"]), (16, 8))
        self.assertEqual((payload["prefill_batch_size"], payload["prefill_step"]), (4, 256))
        self.assertTrue(payload["queueing"])
        self.assertEqual((payload["pressure"], payload["temp_c"], payload["fan_rpm"]),
                         (0.9, 92.0, 3200))

    def test_a_dip_before_the_hold_restarts_the_clock(self):
        # Hot for less than the hold, one cool reading, then hot again from zero.
        clock = [0.0]
        step = thermal.SAMPLE_INTERVAL_S
        hot_turns = int(thermal.SUSTAINED_SECONDS / step) - 1
        readings = [hot()] * hot_turns + [cool()] + [hot()] * 40
        gov, events = governor_with_events(readings, clock, batch_size=8, prefill_step=512)
        for _ in range(hot_turns):
            gov.observe()
            clock[0] += step
        self.assertEqual(events, [])
        gov.observe()  # the dip: still under the hold, so nothing was published
        clock[0] += step
        self.assertEqual(events, [])
        # The run restarts at this turn; the old elapsed time no longer counts.
        gov.observe()
        self.assertEqual(events, [])
        clock[0] += step
        gov.observe()
        self.assertEqual(events, [])  # only one interval into the new run
        clock[0] += thermal.SUSTAINED_SECONDS
        gov.observe()
        self.assertEqual([e["state"] for e in events], ["sustained"])

    def test_standing_down_emits_the_nominal_event_once(self):
        clock = [0.0]
        step = thermal.SAMPLE_INTERVAL_S
        readings = [hot()] * 2 + [cool()] * 4
        gov, events = governor_with_events(readings, clock, batch_size=8, prefill_step=512)
        gov.observe()
        clock[0] += thermal.SUSTAINED_SECONDS + step
        gov.observe()
        self.assertEqual([e["state"] for e in events], ["sustained"])
        # The pressure falls through the hysteresis band: one nominal event, and
        # the multiplier returns to 1.0 because the loop is back at its size.
        for _ in range(3):
            clock[0] += step
            gov.observe()
        self.assertEqual([e["state"] for e in events], ["sustained", "nominal"])
        self.assertEqual(events[-1]["batch_size_multiplier"], 1.0)
        self.assertEqual(events[-1]["held_seconds"], 0.0)

    def test_a_reading_inside_the_hysteresis_band_does_not_publish_nominal(self):
        clock = [0.0]
        step = thermal.SAMPLE_INTERVAL_S
        band = thermal.ThermalSample(thermal.PRESSURE_THRESHOLD - thermal.HYSTERESIS / 2,
                                     thermal.PRESSURE_NOMINAL_C, "hwmon:macsmc:Tg0j", 1800)
        readings = [hot()] * 40 + [band] * 10
        gov, events = governor_with_events(readings, clock, batch_size=8, prefill_step=512)
        gov.observe()
        clock[0] += thermal.SUSTAINED_SECONDS + step
        gov.observe()
        self.assertEqual([e["state"] for e in events], ["sustained"])
        for _ in range(8):  # still inside the band: the governor stays hot
            clock[0] += step
            gov.observe()
            self.assertTrue(gov.observe().queueing)
        self.assertEqual([e["state"] for e in events], ["sustained"])

    def test_the_same_state_is_published_once_across_many_readings(self):
        clock = [0.0]
        step = thermal.SAMPLE_INTERVAL_S
        gov, events = governor_with_events([hot()] * 200, clock, batch_size=8, prefill_step=512)
        for _ in range(60):
            gov.observe()
            clock[0] += step
        self.assertEqual([e["state"] for e in events], ["sustained"])

    def test_no_sink_means_the_loop_still_governs(self):
        gov, _ = governor([hot()] * 40, batch_size=8, prefill_step=512)
        gov.observe()
        self.assertEqual(gov.observe().batch_size, 4)  # the cut is independent of the stream

    def test_a_slow_sink_does_not_hold_the_governor_lock(self):
        # The sink writes a stream. It must run outside the lock, or a reader
        # that stalls would stall the decode loop that asks the governor.
        entered = threading.Event()
        release = threading.Event()

        def sink(_event):
            entered.set()
            release.wait(5.0)

        gov = thermal.BatchGovernor(sample=lambda: hot(), clock=lambda: 0.0,
                                    sustained_seconds=0.0, emit=sink)
        gov.admit(batch_size=8, prefill_step=512)
        first = threading.Thread(target=gov.observe)
        first.start()
        self.assertTrue(entered.wait(2.0), "the sink never ran")
        # The sink is now blocked mid-publish. A second observation must not
        # wait on it: the lock was released before the sink was called.
        started = time.monotonic()
        gov.observe()
        self.assertLess(time.monotonic() - started, 0.5,
                        "the governor lock stayed held across the sink")
        release.set()
        first.join(2.0)
        self.assertFalse(first.is_alive())

    def test_a_one_request_batch_reports_no_cut_it_cannot_make(self):
        clock = [0.0]
        gov, events = governor_with_events([hot()] * 40, clock, batch_size=1,
                                           prefill_batch_size=1, prefill_step=512)
        gov.observe()
        clock[0] += thermal.SUSTAINED_SECONDS + thermal.SAMPLE_INTERVAL_S
        gov.observe()
        self.assertEqual(events[0]["batch_size_multiplier"], 1.0)


class ServeLoopEmitsThermalPressureEventTests(unittest.TestCase):
    """The serve loop emits the event, not just the governor object."""

    def test_install_wires_the_stderr_event_sink_and_the_sensor_drives_it(self):
        mod = fake_server(step=512, decode_concurrency=8, prompt_concurrency=4)
        lines = []
        emit = lambda event: lines.append(json.loads(event.split("[thermal] ", 1)[1]))
        clock = [0.0]
        with mock.patch.object(shim, "thermal_event",
                               side_effect=lambda e: emit("[thermal] " + json.dumps(e))), \
             mock.patch.object(thermal, "SUSTAINED_SECONDS", 0.0), \
             SENSE_EVERY_TURN, \
             mock.patch.object(thermal, "read_sample", return_value=hot()):
            governor = shim.install_thermal_governor(mod)
            gen = mod.ResponseGenerator()
            # The real 0.31.3 loop polls first, builds the batch, then tokenizes
            # the request that fills it; mirror that order.
            gen.requests.put(("rqueue", "request", "args"))
            self.assertIs(gen._next_request(), ("rqueue", "request", "args"))
            batch = mod.BatchGenerator(completion_batch_size=8, prefill_batch_size=4)
            batch._generation_batch.extend(["a"] * 4)  # four decoding is the governed four
            gen._tokenize(None, None, None)
            gen.requests.put(("rqueue", "request", "args"))
            self.assertIsNone(gen._next_request())  # full batch: the next request is held
        self.assertTrue(lines, "the serve loop must emit a thermal-pressure event")
        payload = lines[0]
        self.assertEqual(payload["event"], "thermal_pressure")
        self.assertEqual(payload["state"], "sustained")
        self.assertEqual(payload["batch_size_multiplier"], 0.5)
        self.assertEqual(payload["admitted_batch_size"], 8)
        self.assertEqual(payload["batch_size"], 4)
        self.assertTrue(payload["queueing"])


class ThermalEventSinkTests(unittest.TestCase):
    """The real sink writes the gate's stream; it is not just wired up."""

    def test_the_sink_writes_one_prefixed_json_line_to_stderr(self):
        event = {"event": "thermal_pressure", "state": "sustained",
                 "batch_size_multiplier": 0.5}
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()) as out:
            shim.thermal_event(event)
        # stderr, never stdout: stdout carries the server's own protocol output.
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue(), "[thermal] " + json.dumps(event) + "\n")
        # The line is the machine-readable payload, not a repr of the event.
        self.assertEqual(json.loads(err.getvalue().split("[thermal] ", 1)[1]), event)

    def test_the_sink_flushes_so_a_tailing_gate_sees_the_line(self):
        # Not buffered: the admission gate tails the pipe, and a line that sits
        # in the process buffer until exit is a throttle it never hears about.
        class Recorder(io.StringIO):
            flushes = 0

            def flush(self):
                type(self).flushes += 1
                return super().flush()

        err = Recorder()
        with contextlib.redirect_stderr(err):
            shim.thermal_event({"event": "thermal_pressure", "state": "sustained"})
        self.assertEqual(Recorder.flushes, 1)


class ServeLoopThermalEventEndToEndTests(unittest.TestCase):
    """install → real sink → the line the gate reads, with no sink patched."""

    def test_the_loop_writes_the_gate_line_with_the_multiplier(self):
        mod = fake_server(step=512, decode_concurrency=8, prompt_concurrency=4)
        err = io.StringIO()
        with mock.patch.object(thermal, "SUSTAINED_SECONDS", 0.0), \
                SENSE_EVERY_TURN, \
                mock.patch.object(thermal, "read_sample", return_value=hot()), \
                contextlib.redirect_stderr(err):
            shim.install_thermal_governor(mod)
            gen = mod.ResponseGenerator()
            gen.requests.put(("rqueue", "request", "args"))
            self.assertIs(gen._next_request(), ("rqueue", "request", "args"))
            batch = mod.BatchGenerator(completion_batch_size=8, prefill_batch_size=4)
            batch._generation_batch.extend(["a"] * 4)
            gen._tokenize(None, None, None)
        lines = [ln for ln in err.getvalue().splitlines() if ln.startswith("[thermal] ")]
        self.assertEqual(len(lines), 1, "the loop must emit exactly one gate line")
        payload = json.loads(lines[0].split("[thermal] ", 1)[1])
        self.assertEqual(payload["event"], "thermal_pressure")
        self.assertEqual(payload["state"], "sustained")
        self.assertEqual(payload["batch_size_multiplier"], 0.5)
        self.assertEqual((payload["admitted_batch_size"], payload["batch_size"]), (8, 4))

    def test_the_env_kill_switch_silences_the_stream_but_not_the_cut(self):
        mod = fake_server(step=512, decode_concurrency=8, prompt_concurrency=4)
        err = io.StringIO()
        with mock.patch.dict(os.environ, {"MLX_OMARCHY_THERMAL_EVENTS": "0"}), \
                mock.patch.object(thermal, "SUSTAINED_SECONDS", 0.0), \
                SENSE_EVERY_TURN, \
                mock.patch.object(thermal, "read_sample", return_value=hot()), \
                contextlib.redirect_stderr(err):
            shim.install_thermal_governor(mod)
            gen = mod.ResponseGenerator()
            gen.requests.put(("rqueue", "request", "args"))
            gen._next_request()
            batch = mod.BatchGenerator(completion_batch_size=8, prefill_batch_size=4)
            batch._generation_batch.extend(["a"] * 4)
            gen._tokenize(None, None, None)
            # The governor still cuts to half of the admitted batch while hot.
            self.assertEqual(batch.completion_batch_size, 4)
        self.assertEqual(err.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
