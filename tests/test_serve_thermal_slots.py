"""G29 follow-up: thermal governor states to a dynamic agent-slot ceiling.

`thermal.BatchGovernor` (#3056) already senses the die once per second and
halves the batch while hot. This suite pins the second half of the contract:
each discrete governor state (nominal, throttled, critical) yields one
well-defined concurrent agent-slot ceiling, and that value is readable off
what the serve endpoints already publish (`/health`, the `/v1/models`
entry) through `thermal.read_admission`, the admission interface a
discovery probe reads.

No mlx and no real sensor: readings are scripted `ThermalSample` values, so
nothing here is evidence about a real die (see the G29 receipts).
"""

import io
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "serve"))

from mlx_omarchy_serve import _mlxlm_server as shim  # noqa: E402
from mlx_omarchy_serve import thermal  # noqa: E402

SENSE_EVERY_TURN = mock.patch.object(thermal, "SAMPLE_INTERVAL_S", 0)


def sample(pressure: float) -> thermal.ThermalSample:
    """A reading at one headroom fraction, with the temperature it implies."""
    temp = (thermal.PRESSURE_NOMINAL_C
            + pressure * (thermal.PRESSURE_CRITICAL_C - thermal.PRESSURE_NOMINAL_C))
    return thermal.ThermalSample(round(pressure, 3), round(temp, 3),
                                 "hwmon:macsmc:Tg0j", 3200 if pressure > 0.5 else 1800)


# One representative reading per state, well clear of every boundary.
READINGS = {
    thermal.STATE_NOMINAL: sample(0.2),
    thermal.STATE_THROTTLED: sample(0.7),
    thermal.STATE_CRITICAL: sample(0.98),
}


def governor(readings, **admitted):
    """A governor on a scripted reading list and a hand-turned clock."""
    clock = [0.0]
    script = iter(readings)
    gov = thermal.BatchGovernor(sample=lambda: next(script), clock=lambda: clock[0])
    gov.admit(**admitted)
    return gov, clock


class StateTests(unittest.TestCase):
    """One reading to one discrete state, with the hysteresis band pinned."""

    def test_each_state_has_its_representative_reading(self):
        for state, reading in READINGS.items():
            self.assertEqual(thermal.governor_state(reading.pressure), state, state)

    def test_the_boundaries_are_the_threshold_and_the_stress_point(self):
        self.assertEqual(thermal.governor_state(thermal.PRESSURE_THRESHOLD),
                         thermal.STATE_NOMINAL)
        self.assertEqual(thermal.governor_state(thermal.PRESSURE_THRESHOLD + 0.01),
                         thermal.STATE_THROTTLED)
        self.assertEqual(thermal.governor_state(thermal.PRESSURE_STRESS),
                         thermal.STATE_THROTTLED)
        self.assertEqual(thermal.governor_state(thermal.PRESSURE_STRESS + 0.01),
                         thermal.STATE_CRITICAL)

    def test_the_stress_point_sits_inside_the_critical_band(self):
        # 0.95 of the 60..95 C model is 93.25 C: the last 1.75 C of headroom
        # before the throttle point, not at it.
        temp = (thermal.PRESSURE_NOMINAL_C
                + thermal.PRESSURE_STRESS * (thermal.PRESSURE_CRITICAL_C
                                             - thermal.PRESSURE_NOMINAL_C))
        self.assertLess(temp, thermal.PRESSURE_CRITICAL_C)
        self.assertGreater(temp, 85.0)

    def test_a_state_escalates_on_the_reading_alone(self):
        # Escalation never waits for the band: a jump from nominal to
        # critical lands in one turn.
        self.assertEqual(thermal.governor_state(READINGS[thermal.STATE_CRITICAL].pressure,
                                               thermal.STATE_NOMINAL),
                         thermal.STATE_CRITICAL)

    def test_de_escalation_holds_through_the_hysteresis_band(self):
        band = thermal.PRESSURE_STRESS - thermal.HYSTERESIS / 2
        below = thermal.PRESSURE_STRESS - thermal.HYSTERESIS - 0.01
        # Critical holds until the pressure is a full band under the point.
        self.assertEqual(thermal.governor_state(band, thermal.STATE_CRITICAL),
                         thermal.STATE_CRITICAL)
        self.assertEqual(thermal.governor_state(below, thermal.STATE_CRITICAL),
                         thermal.STATE_THROTTLED)
        # Throttled holds through the lower band, then releases.
        low_band = thermal.PRESSURE_THRESHOLD - thermal.HYSTERESIS / 2
        low_below = thermal.PRESSURE_THRESHOLD - thermal.HYSTERESIS - 0.01
        self.assertEqual(thermal.governor_state(low_band, thermal.STATE_THROTTLED),
                         thermal.STATE_THROTTLED)
        self.assertEqual(thermal.governor_state(low_below, thermal.STATE_THROTTLED),
                         thermal.STATE_NOMINAL)

    def test_a_reading_exactly_on_a_boundary_cannot_flap_the_state(self):
        # Alternating readings on either side of the stress point stay
        # critical once critical: no free flip-flop at the boundary.
        on = thermal.PRESSURE_STRESS
        under = thermal.PRESSURE_STRESS - thermal.HYSTERESIS / 2
        state = thermal.STATE_NOMINAL
        for pressure in (on + 0.01, under, on + 0.01, under):
            state = thermal.governor_state(pressure, state)
            self.assertEqual(state, thermal.STATE_CRITICAL, pressure)

    def test_an_unknown_previous_state_is_refused(self):
        with self.assertRaises(ValueError):
            thermal.governor_state(0.1, "melting")


class CeilingTests(unittest.TestCase):
    """Each state's ceiling over the admitted decode batch: the contract the
    goal names. Nominal keeps it, throttled keeps the governor's half,
    critical admits one slot; never zero, never over the admitted batch."""

    def test_the_ceiling_for_each_state(self):
        for admitted in (1, 2, 4, 8, 16, 32, 64):
            self.assertEqual(thermal.agent_slot_ceiling(thermal.STATE_NOMINAL, admitted),
                             admitted, admitted)
            self.assertEqual(thermal.agent_slot_ceiling(thermal.STATE_THROTTLED, admitted),
                             max(thermal.MIN_AGENT_SLOTS, admitted // 2), admitted)
            self.assertEqual(thermal.agent_slot_ceiling(thermal.STATE_CRITICAL, admitted),
                             thermal.MIN_AGENT_SLOTS, admitted)

    def test_the_ceiling_never_exceeds_the_admitted_batch(self):
        for state in thermal.GOVERNOR_STATES:
            for admitted in range(1, 65):
                ceiling = thermal.agent_slot_ceiling(state, admitted)
                self.assertGreaterEqual(ceiling, thermal.MIN_AGENT_SLOTS, (state, admitted))
                self.assertLessEqual(ceiling, admitted, (state, admitted))

    def test_the_ceiling_shrinks_as_the_state_heats(self):
        for admitted in (4, 8, 32):
            nominal = thermal.agent_slot_ceiling(thermal.STATE_NOMINAL, admitted)
            throttled = thermal.agent_slot_ceiling(thermal.STATE_THROTTLED, admitted)
            critical = thermal.agent_slot_ceiling(thermal.STATE_CRITICAL, admitted)
            self.assertGreaterEqual(nominal, throttled, admitted)
            self.assertGreaterEqual(throttled, critical, admitted)
            self.assertLess(critical, nominal, admitted)

    def test_the_throttled_ceiling_clears_the_release_gates_minimum_cut(self):
        # The governor contract is a cut of at least a fifth; the slot
        # ceiling agrees with it rather than inventing a second number.
        for admitted in range(2, 65):
            throttled = thermal.agent_slot_ceiling(thermal.STATE_THROTTLED, admitted)
            self.assertLessEqual(throttled, admitted * (1 - thermal.MIN_BATCH_REDUCTION),
                                 admitted)

    def test_the_state_order_is_monotone_so_a_ceiling_can_never_rise_while_heating(self):
        # GOVERNOR_STATES is ordered from least to most restricted; a
        # consumer may index into it, and the ceiling must agree with that
        # order at every admitted batch.
        self.assertEqual(thermal.GOVERNOR_STATES,
                         (thermal.STATE_NOMINAL, thermal.STATE_THROTTLED,
                          thermal.STATE_CRITICAL))
        for admitted in range(1, 65):
            ceilings = [thermal.agent_slot_ceiling(state, admitted)
                        for state in thermal.GOVERNOR_STATES]
            self.assertEqual(ceilings, sorted(ceilings, reverse=True), admitted)

    def test_nothing_admitted_means_no_ceiling(self):
        # None is "this server never admitted a batch", never a guess.
        for state in thermal.GOVERNOR_STATES:
            self.assertIsNone(thermal.agent_slot_ceiling(state, None), state)

    def test_an_unknown_state_or_a_nonpositive_batch_is_refused(self):
        with self.assertRaises(ValueError):
            thermal.agent_slot_ceiling("melting", 8)
        with self.assertRaises(ValueError):
            thermal.agent_slot_ceiling(thermal.STATE_NOMINAL, 0)


class GovernorStateTests(unittest.TestCase):
    """The live loop: the state and the ceiling move with the reading."""

    def test_each_state_drives_the_decision_and_its_ceiling(self):
        for state, reading in READINGS.items():
            gov, _ = governor([reading], batch_size=32, prefill_batch_size=8, prefill_step=512)
            decision = gov.observe()
            self.assertEqual(decision.state, state, state)
            self.assertEqual(decision.max_agent_slots,
                             thermal.agent_slot_ceiling(state, 32), state)
            self.assertEqual(decision.admitted_slots, 32, state)
            # queueing tracks "not nominal", which the batch sizes agree with.
            self.assertEqual(decision.queueing, state != thermal.STATE_NOMINAL, state)

    def test_the_published_ceiling_is_exactly_the_enforced_decode_batch(self):
        # The advertisement must be the enforced number, in every state:
        # the loop's hold threshold reads decision.batch_size, so if the two
        # disagreed one rank could publish a ceiling it does not enforce.
        for admitted in (1, 2, 4, 8, 16, 32):
            for state, reading in READINGS.items():
                gov, _ = governor([reading], batch_size=admitted, prefill_batch_size=admitted)
                decision = gov.observe()
                self.assertEqual(decision.max_agent_slots, decision.batch_size,
                                 (state, admitted))
                self.assertEqual(decision.max_agent_slots,
                                 thermal.agent_slot_ceiling(state, admitted),
                                 (state, admitted))

    def test_escalation_and_release_across_turns(self):
        gov, clock = governor([READINGS[thermal.STATE_NOMINAL],
                               READINGS[thermal.STATE_THROTTLED],
                               READINGS[thermal.STATE_CRITICAL],
                               READINGS[thermal.STATE_NOMINAL]], batch_size=16)
        expected = [thermal.STATE_NOMINAL, thermal.STATE_THROTTLED,
                    thermal.STATE_CRITICAL, thermal.STATE_NOMINAL]
        for state in expected:
            clock[0] += 2
            decision = gov.observe()
            self.assertEqual(decision.state, state)
            self.assertEqual(decision.max_agent_slots,
                             thermal.agent_slot_ceiling(state, 16))

    def test_a_host_without_a_sensor_reads_nominal_and_full(self):
        gov, _ = governor([thermal.ThermalSample(0.0, None, "no soc sensor", None)],
                          batch_size=8)
        decision = gov.observe()
        self.assertEqual((decision.state, decision.max_agent_slots), (thermal.STATE_NOMINAL, 8))

    def test_the_properties_track_the_last_decision_without_sensing(self):
        gov, clock = governor([READINGS[thermal.STATE_THROTTLED]], batch_size=8)
        reads = gov._sample
        with mock.patch.object(gov, "_sample", wraps=reads) as watched:
            # Before the first turn the held reading is UNSENSED (0.0), so
            # the state is nominal and the admitted batch is the ceiling.
            self.assertEqual(gov.state, thermal.STATE_NOMINAL)
            self.assertEqual(gov.max_agent_slots, 8)
            clock[0] += 2
            gov.observe()
            self.assertEqual(watched.call_count, 1)
            # The properties read the held decision; they never sense.
            for _ in range(5):
                self.assertEqual(gov.state, thermal.STATE_THROTTLED)
                self.assertEqual(gov.max_agent_slots, 4)
            self.assertEqual(watched.call_count, 1)

    def test_a_batch_admitted_after_a_hot_reading_gets_its_ceiling_at_once(self):
        gov = thermal.BatchGovernor(sample=lambda: READINGS[thermal.STATE_CRITICAL],
                                    clock=lambda: 0.0, interval=60.0)
        self.assertIsNone(gov.observe().max_agent_slots)  # hot, nothing admitted yet
        gov.admit(batch_size=8, prefill_step=512)
        decision = gov.observe()  # no new reading: the ceiling follows the held state
        self.assertEqual((decision.state, decision.max_agent_slots,
                          decision.admitted_slots), (thermal.STATE_CRITICAL, 1, 8))


class AdmissionInterfaceTests(unittest.TestCase):
    """The published block: one shape from the governor, the decision, and
    the reader a probe uses."""

    def test_the_decision_admission_block_names_the_state_and_ceiling(self):
        gov, _ = governor([READINGS[thermal.STATE_THROTTLED]], batch_size=32)
        block = gov.observe().admission
        self.assertEqual(block, {"state": thermal.STATE_THROTTLED,
                                 "max_agent_slots": 16,
                                 "admitted_slots": 32,
                                 "queueing": True})

    def test_the_governor_admission_reads_the_live_decision(self):
        gov, clock = governor([READINGS[thermal.STATE_CRITICAL],
                               READINGS[thermal.STATE_NOMINAL]], batch_size=8)
        clock[0] += 2
        gov.observe()
        self.assertEqual(gov.admission()["state"], thermal.STATE_CRITICAL)
        clock[0] += 2
        gov.observe()
        self.assertEqual(gov.admission(),
                         {"state": thermal.STATE_NOMINAL, "max_agent_slots": 8,
                          "admitted_slots": 8, "queueing": False})

    def test_the_reader_round_trips_the_published_block(self):
        gov, _ = governor([READINGS[thermal.STATE_THROTTLED]], batch_size=16)
        published = gov.observe().admission
        document = {"admission": json.loads(json.dumps(published))}  # over the wire
        self.assertEqual(thermal.read_admission(document), published)

    def test_the_reader_refuses_what_it_cannot_trust(self):
        self.assertIsNone(thermal.read_admission({}))
        self.assertIsNone(thermal.read_admission({"admission": None}))
        self.assertIsNone(thermal.read_admission(None))
        for broken in ({"state": 1}, {"state": "throttled", "queueing": "yes"},
                       {"state": "throttled", "queueing": True, "max_agent_slots": 0},
                       {"state": "throttled", "queueing": True, "max_agent_slots": True},
                       {"state": "throttled", "queueing": True, "max_agent_slots": 2.0},
                       {"state": "throttled", "queueing": True, "admitted_slots": 0}):
            self.assertIsNone(thermal.read_admission({"admission": broken}), broken)
        # A bare ceiling with no state is not an advertisement either.
        self.assertIsNone(thermal.read_admission(
            {"admission": {"max_agent_slots": 4, "queueing": False}}))
        # The nominal state is a real advertisement, not an absent one.
        self.assertEqual(
            thermal.read_admission({"admission": {"state": "nominal",
                                                  "max_agent_slots": 8,
                                                  "admitted_slots": 8,
                                                  "queueing": False}}),
            {"state": "nominal", "max_agent_slots": 8, "admitted_slots": 8,
             "queueing": False})


def fake_server(step=512, decode_concurrency=None):
    """The ResponseGenerator and BatchGenerator surfaces the pinned mlx-lm
    0.31.3 loop gives the governor (a copy of the thermal suite's fixture,
    kept local so the two files stay independent)."""
    mod = types.SimpleNamespace()

    class ResponseGenerator:
        def __init__(self):
            self.cli_args = types.SimpleNamespace(prefill_step_size=step,
                                                  model="some/model",
                                                  decode_concurrency=decode_concurrency)
            self._is_distributed = False

        def _tokenize(self, tokenizer, request, args):
            return "tokenized"

    class BatchGenerator:
        def __init__(self, *args, completion_batch_size=32, prefill_batch_size=8,
                     prefill_step_size=None, **kwargs):
            self.completion_batch_size = max(completion_batch_size, prefill_batch_size)
            self.prefill_batch_size = prefill_batch_size
            self.prefill_step_size = prefill_step_size
            self._generation_batch = []
            self._prompt_batch = []
            self._unprocessed_sequences = []

        def next(self):
            return [], []

    mod.ResponseGenerator = ResponseGenerator
    mod.BatchGenerator = BatchGenerator
    return mod


def health_document(gen, governor):
    """One GET /health against ``gen``; returns the decoded body."""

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
    captured = {}
    mod._run_http_server = lambda *a, handler_class=None, **k: captured.update(h=handler_class)
    shim.install_health_route(mod, governor)
    mod._run_http_server("127.0.0.1", 0, gen)
    h = captured["h"](gen)
    h.do_GET()
    return json.loads(h.wfile.getvalue())


def models_document(gen, governor):
    """One GET /v1/models against ``gen``; returns the decoded body."""

    class Handler:
        def __init__(self, response_generator):
            self.response_generator = response_generator
            self.alias = ""
            self.path = "/v1/models"
            self.wfile = io.BytesIO()
            self.headers = []

        send_response = lambda self, status: setattr(self, "status", status)
        send_header = lambda self, key, value: self.headers.append((key, value))
        end_headers = lambda self: None
        _set_completion_headers = lambda self, status_code=200: self.send_response(status_code)

        def do_GET(self):
            raise AssertionError("upstream do_GET must not run for /v1/models")

    mod = types.SimpleNamespace(ThreadingHTTPServer=object, APIHandler=Handler)
    captured = {}
    mod._run_http_server = lambda *a, handler_class=None, **k: captured.update(h=handler_class)
    shim.install_models_route(mod, governor)
    mod._run_http_server("127.0.0.1", 0, gen)
    # The route's subclass overrides do_GET; the base raises, so a passing
    # read can only have come from the route.
    h = captured["h"](gen)
    h.path = "/v1/models"
    h.do_GET()
    return json.loads(h.wfile.getvalue())


class PublishedTests(unittest.TestCase):
    """The endpoints carry the block, and a probe reads it back."""

    def _served(self, reading):
        """A server on a scripted reading with a live batch generator."""
        mod = fake_server(step=512, decode_concurrency=8)
        gov = shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample", return_value=reading):
            gen._tokenize(None, None, None)
            mod.BatchGenerator(completion_batch_size=8, prefill_batch_size=4)
            gen._tokenize(None, None, None)
        return mod, gen, gov

    def test_health_publishes_each_state_and_its_ceiling(self):
        for state, reading in READINGS.items():
            mod, gen, gov = self._served(reading)
            with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample",
                                                     return_value=reading):
                body = health_document(gen, gov)
            self.assertEqual(body["admission"],
                             {"state": state,
                              "max_agent_slots": thermal.agent_slot_ceiling(state, 8),
                              "admitted_slots": 8,
                              "queueing": state != thermal.STATE_NOMINAL}, state)
            # The reader a discovery probe uses recovers the same value.
            self.assertEqual(thermal.read_admission(body)["max_agent_slots"],
                             thermal.agent_slot_ceiling(state, 8), state)

    def test_models_entry_carries_the_block_a_probe_reads(self):
        for state, reading in READINGS.items():
            mod, gen, gov = self._served(reading)
            body = models_document(gen, gov)
            self.assertEqual(len(body["data"]), 1)
            entry = body["data"][0]
            self.assertEqual(entry["id"], "some/model")
            self.assertEqual(entry["admission"]["state"], state)
            self.assertEqual(entry["admission"]["max_agent_slots"],
                             thermal.agent_slot_ceiling(state, 8), state)
            self.assertEqual(thermal.read_admission(entry)["state"], state)

    def test_without_a_governor_the_block_is_published_with_no_ceiling(self):
        # No governor: nothing is governed, so the ceiling is None. The
        # reader still names the state the reading implies.
        mod = fake_server(step=512)
        gen = mod.ResponseGenerator()
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample",
                                                 return_value=READINGS[thermal.STATE_CRITICAL]):
            body = health_document(gen, None)
        self.assertEqual(body["admission"], {"state": thermal.STATE_CRITICAL,
                                             "max_agent_slots": None,
                                             "admitted_slots": None,
                                             "queueing": False})

    def test_a_distributed_server_publishes_no_ceiling(self):
        # The loop leaves distributed servers as launched: no thermal cut
        # is applied, so no ceiling may be advertised as one.
        mod = fake_server(step=512)
        gov = shim.install_thermal_governor(mod)
        gen = mod.ResponseGenerator()
        gen._is_distributed = True
        with SENSE_EVERY_TURN, mock.patch.object(thermal, "read_sample",
                                                 return_value=READINGS[thermal.STATE_NOMINAL]):
            body = health_document(gen, gov)
        self.assertEqual((body["admission"]["state"],
                          body["admission"]["max_agent_slots"]),
                         (thermal.STATE_NOMINAL, None))

    def test_the_models_payload_without_a_block_is_unchanged(self):
        # No governor passed: the entry has no admission key, so existing
        # clients and tests see the same document as before.
        out = shim.loaded_models_payload("mlx-community/gemma-4-e4b-it-4bit")
        self.assertEqual(set(out["data"][0]), {"id", "object", "created"})


if __name__ == "__main__":
    unittest.main()
