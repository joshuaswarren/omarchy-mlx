"""G29 follow-up: thermal governor states to a dynamic agent-slot ceiling.

`thermal.BatchGovernor` (#3050, #3056) already senses the die, halves the
batch while hot, and reports a *sustained* ``thermal_pressure`` event with the
``batch_size_multiplier`` the loop runs at (#3065). This suite pins the other
half of the admission contract: the discrete governor state (nominal,
throttled, critical) and, from it, the single concurrent agent-slot ceiling
the server admits. The value rides on every `GovernorDecision` as
`state` and `max_agent_slots`, so it is exposed wherever the serve surfaces
publish the decision.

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

from mlx_omarchy_serve import _mlxlm_server as shim
from mlx_omarchy_serve import thermal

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
    """One reading to one discrete state, and the band edges pinned."""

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
        self.assertGreater(temp, 90.0)

    def test_the_critical_band_does_not_swallow_the_ordinary_hot_reading(self):
        # The existing hot tests read 0.9; critical must not fire there or the
        # governor would cut to one slot under a reading the rest of the suite
        # calls "hot", not "critical".
        self.assertEqual(thermal.governor_state(0.9), thermal.STATE_THROTTLED)

    def test_the_state_is_pure_over_the_reading(self):
        # No hidden history: the same reading always names the same band, so a
        # decision's state can never disagree with the sizes beside it.
        for state, reading in READINGS.items():
            self.assertEqual(thermal.governor_state(reading.pressure), state)
            self.assertEqual(thermal.governor_state(reading.pressure), state)

    def test_the_hot_flag_holds_the_hysteresis_band_throttled(self):
        # The band under the threshold is where a hot governor stands down
        # through. A bare reading there is nominal (a cold loop does not heat
        # up in the band); the same reading while hot is throttled, because
        # the loop still queues and halves the prefill there. The hot flag
        # never lifts critical, which is a property of the reading alone.
        band = thermal.PRESSURE_THRESHOLD - thermal.HYSTERESIS / 2
        self.assertEqual(thermal.governor_state(band), thermal.STATE_NOMINAL)
        self.assertEqual(thermal.governor_state(band, hot=True), thermal.STATE_THROTTLED)
        self.assertEqual(thermal.governor_state(thermal.PRESSURE_THRESHOLD, hot=True),
                         thermal.STATE_THROTTLED)
        self.assertEqual(thermal.governor_state(0.96, hot=True), thermal.STATE_CRITICAL)
        self.assertEqual(thermal.governor_state(0.96), thermal.STATE_CRITICAL)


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

    def test_the_state_order_is_monotone_so_a_ceiling_can_never_rise_while_heating(self):
        # GOVERNOR_STATES is ordered least to most restricted; a consumer may
        # index into it, and the ceiling must agree with that order.
        self.assertEqual(thermal.GOVERNOR_STATES,
                         (thermal.STATE_NOMINAL, thermal.STATE_THROTTLED,
                          thermal.STATE_CRITICAL))
        for admitted in range(1, 65):
            ceilings = [thermal.agent_slot_ceiling(state, admitted)
                        for state in thermal.GOVERNOR_STATES]
            self.assertEqual(ceilings, sorted(ceilings, reverse=True), admitted)

    def test_the_throttled_ceiling_clears_the_release_gates_minimum_cut(self):
        # The governor contract is a cut of at least a fifth; the slot ceiling
        # agrees with it rather than inventing a second number.
        for admitted in range(2, 65):
            throttled = thermal.agent_slot_ceiling(thermal.STATE_THROTTLED, admitted)
            self.assertLessEqual(throttled, admitted * (1 - thermal.MIN_BATCH_REDUCTION),
                                 admitted)

    def test_nothing_admitted_means_no_ceiling(self):
        # None is "this server never admitted a batch", never a guess.
        for state in thermal.GOVERNOR_STATES:
            self.assertIsNone(thermal.agent_slot_ceiling(state, None), state)

    def test_an_unknown_state_or_a_nonpositive_batch_is_refused(self):
        with self.assertRaises(ValueError):
            thermal.agent_slot_ceiling("melting", 8)
        with self.assertRaises(ValueError):
            thermal.agent_slot_ceiling(thermal.STATE_NOMINAL, 0)


class DecisionTests(unittest.TestCase):
    """The ceiling rides on every decision, and matches what the loop runs."""

    def test_each_state_drives_the_decision_and_its_ceiling(self):
        for state, reading in READINGS.items():
            gov, _ = governor([reading], batch_size=32, prefill_batch_size=8, prefill_step=512)
            decision = gov.observe()
            self.assertEqual(decision.state, state, state)
            self.assertEqual(decision.max_agent_slots,
                             thermal.agent_slot_ceiling(state, 32), state)
            self.assertEqual(decision.admitted_batch_size, 32, state)

    def test_the_published_ceiling_is_exactly_the_enforced_decode_batch(self):
        # The advertisement must be the enforced number. The loop's hold
        # threshold reads decision.batch_size, so a disagreement would publish
        # a ceiling the server does not apply.
        for admitted in (1, 2, 4, 8, 16, 32):
            for state, reading in READINGS.items():
                gov, _ = governor([reading], batch_size=admitted, prefill_batch_size=admitted)
                decision = gov.observe()
                self.assertEqual(decision.max_agent_slots, decision.batch_size,
                                 (state, admitted))
                self.assertEqual(decision.max_agent_slots,
                                 thermal.agent_slot_ceiling(state, admitted),
                                 (state, admitted))

    def test_a_cool_decision_is_nominal_and_keeps_the_whole_batch(self):
        gov, _ = governor([READINGS[thermal.STATE_NOMINAL]], batch_size=8)
        decision = gov.observe()
        self.assertEqual((decision.state, decision.max_agent_slots), (thermal.STATE_NOMINAL, 8))
        self.assertEqual(decision.batch_size_multiplier, 1.0)

    def test_a_critical_decision_reports_the_single_slot_multiplier(self):
        gov, _ = governor([READINGS[thermal.STATE_CRITICAL]], batch_size=8)
        decision = gov.observe()
        self.assertEqual((decision.state, decision.max_agent_slots),
                         (thermal.STATE_CRITICAL, 1))
        self.assertAlmostEqual(decision.batch_size_multiplier, 1 / 8)

    def test_a_host_without_a_sensor_reads_nominal_and_full(self):
        gov, _ = governor([thermal.ThermalSample(0.0, None, "no soc sensor", None)],
                          batch_size=8)
        decision = gov.observe()
        self.assertEqual((decision.state, decision.max_agent_slots), (thermal.STATE_NOMINAL, 8))

    def test_nothing_admitted_reports_no_ceiling(self):
        gov, _ = governor([READINGS[thermal.STATE_CRITICAL]])
        self.assertIsNone(gov.observe().max_agent_slots)

    def test_the_ceiling_is_read_off_the_held_decision_without_extra_sensing(self):
        # A consumer polling the properties must not pay a sensor read.
        gov, clock = governor([READINGS[thermal.STATE_THROTTLED]], batch_size=8)
        clock[0] += 2
        decision = gov.observe()
        for _ in range(5):
            self.assertEqual(decision.state, thermal.STATE_THROTTLED)
            self.assertEqual(decision.max_agent_slots, 4)


class HysteresisBandTests(unittest.TestCase):
    """The band a hot governor stands down through. The loop still queues and
    halves the prefill there, so the state, the decode batch and the ceiling
    must all stay throttled until the pressure falls below the band: a die
    sitting on the threshold must not flip them back and forth."""

    BAND = thermal.PRESSURE_THRESHOLD - thermal.HYSTERESIS / 2
    BELOW = thermal.PRESSURE_THRESHOLD - thermal.HYSTERESIS - 0.01

    def test_a_cooling_die_in_the_band_stays_throttled_with_the_half_cut(self):
        # Hot, then a reading in the band with the clock advanced so the turn
        # senses: the state does not release while the loop still queues.
        gov, clock = governor([READINGS[thermal.STATE_THROTTLED], sample(self.BAND)],
                              batch_size=32, prefill_batch_size=8, prefill_step=512)
        clock[0] += 2
        self.assertTrue(gov.observe().queueing)
        clock[0] += 2
        decision = gov.observe()
        self.assertEqual(decision.sample.pressure, round(self.BAND, 3))
        self.assertEqual(decision.state, thermal.STATE_THROTTLED)
        self.assertTrue(decision.queueing)
        self.assertEqual(decision.batch_size, 16)
        self.assertEqual(decision.max_agent_slots, 16)
        self.assertEqual(decision.batch_size_multiplier, 0.5)
        # The prefill sizes were never in question; the decode batch now
        # agrees with them for the whole band.
        self.assertEqual((decision.prefill_batch_size, decision.prefill_step), (4, 256))

    def test_a_die_on_the_threshold_does_not_flip_the_batch_or_the_ceiling(self):
        # Readings straddling the threshold on successive turns, with the
        # clock advanced between them. Every turn carries the same state,
        # decode batch and ceiling: the hysteresis that already steadies the
        # hot flag steadies the published numbers with it.
        readings = [READINGS[thermal.STATE_THROTTLED], sample(0.49), sample(0.51),
                    sample(self.BAND), sample(thermal.PRESSURE_THRESHOLD)]
        gov, clock = governor(readings, batch_size=32)
        for turn in range(len(readings)):
            clock[0] += 2
            decision = gov.observe()
            self.assertEqual(decision.state, thermal.STATE_THROTTLED, turn)
            self.assertEqual(decision.batch_size, 16, turn)
            self.assertEqual(decision.max_agent_slots, 16, turn)
            self.assertEqual(decision.max_agent_slots, decision.batch_size, turn)

    def test_the_state_releases_only_below_the_band(self):
        # The whole cooling ladder: critical keeps one slot, throttled the
        # half, the band keeps the half, and only a reading under the band
        # hands the whole batch back.
        ladder = [(0.96, thermal.STATE_CRITICAL, 1), (0.7, thermal.STATE_THROTTLED, 16),
                  (self.BAND, thermal.STATE_THROTTLED, 16),
                  (self.BELOW, thermal.STATE_NOMINAL, 32)]
        gov, clock = governor([sample(p) for p, _, _ in ladder], batch_size=32)
        for pressure, state, size in ladder:
            clock[0] += 2
            decision = gov.observe()
            self.assertEqual((decision.sample.pressure, decision.state), (pressure, state))
            self.assertEqual((decision.batch_size, decision.max_agent_slots), (size, size))
            self.assertEqual(decision.queueing, state != thermal.STATE_NOMINAL)

    def test_a_cold_governor_in_the_band_is_nominal(self):
        # The band holds a hot governor in; it does not hold a cold one out.
        # A loop that was never hot cuts nothing, so it names nominal and
        # keeps the whole batch, as the governor's queueing contract does.
        gov, _ = governor([sample(self.BAND)], batch_size=32)
        decision = gov.observe()
        self.assertEqual((decision.state, decision.max_agent_slots),
                         (thermal.STATE_NOMINAL, 32))
        self.assertEqual(decision.batch_size, 32)
        self.assertFalse(decision.queueing)

    def test_a_release_below_the_band_stands_even_back_inside_it(self):
        # Once released, a reading back in the band does not re-heat the loop
        # (the same one-directional contract as queueing), so the ceiling
        # stays whole there too.
        gov, clock = governor([sample(self.BELOW), sample(self.BAND)], batch_size=32)
        gov.observe()
        clock[0] += 2
        decision = gov.observe()
        self.assertEqual((decision.state, decision.max_agent_slots),
                         (thermal.STATE_NOMINAL, 32))
        self.assertEqual(decision.max_agent_slots, decision.batch_size)


def _stub_server():
    """A ResponseGenerator and BatchGenerator with the surfaces the pinned
    mlx-lm 0.31.3 loop gives the governor, enough for one batch to be
    admitted (so a ceiling exists to publish)."""
    mod = types.SimpleNamespace()

    class ResponseGenerator:
        def __init__(self):
            self.cli_args = types.SimpleNamespace(prefill_step_size=512, model="some/model",
                                                  decode_concurrency=8)
            self._is_distributed = False

        def _tokenize(self, tokenizer, request, args):
            return "tokenized"

    class BatchGenerator:
        def __init__(self, *args, completion_batch_size=8, prefill_batch_size=4,
                     prefill_step_size=None, **kwargs):
            self.completion_batch_size = completion_batch_size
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


def _served(reading):
    """A server on a scripted reading with one admitted decode batch."""
    every_turn = SENSE_EVERY_TURN
    mod = _stub_server()
    gov = shim.install_thermal_governor(mod)
    gen = mod.ResponseGenerator()
    with every_turn, mock.patch.object(thermal, "read_sample", return_value=reading):
        gen._tokenize(None, None, None)
        mod.BatchGenerator(completion_batch_size=8, prefill_batch_size=4)
        gen._tokenize(None, None, None)
    return gen, gov, every_turn


def _health(gen, governor):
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


def _models(gen, governor):
    import io
    import json
    import types

    from mlx_omarchy_serve import _mlxlm_server as shim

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
    h = captured["h"](gen)
    h.path = "/v1/models"
    h.do_GET()
    return json.loads(h.wfile.getvalue())


class PublishedTests(unittest.TestCase):
    """The serve endpoints carry the state and ceiling for each state."""

    def test_health_publishes_each_state_and_its_ceiling(self):
        for state, reading in READINGS.items():
            gen, gov, every_turn = _served(reading)
            with every_turn, mock.patch.object(thermal, "read_sample", return_value=reading):
                body = _health(gen, gov)
            self.assertEqual(body["state"], state, state)
            self.assertEqual(body["max_agent_slots"],
                             thermal.agent_slot_ceiling(state, 8), state)
            # The existing fields keep their meaning beside the new ones.
            self.assertEqual(body["batch_size"], body["max_agent_slots"], state)

    def test_models_entry_carries_the_block_a_probe_reads(self):
        for state, reading in READINGS.items():
            gen, gov, _ = _served(reading)
            body = _models(gen, gov)
            self.assertEqual(len(body["data"]), 1)
            entry = body["data"][0]
            self.assertEqual(entry["id"], "some/model")
            self.assertEqual(entry["admission"],
                             {"state": state,
                              "max_agent_slots": thermal.agent_slot_ceiling(state, 8)},
                             state)

    def test_the_band_publishes_the_throttled_cut_on_both_surfaces(self):
        # Hot, then a cooling reading in the hysteresis band. The loop still
        # queues and halves the batch there, so both surfaces publish the
        # throttled cut, never the whole batch the bare reading would name,
        # and a gate polling either reads one steady ceiling.
        band = sample(thermal.PRESSURE_THRESHOLD - thermal.HYSTERESIS / 2)
        gen, gov, every_turn = _served(READINGS[thermal.STATE_THROTTLED])
        with every_turn, mock.patch.object(thermal, "read_sample", return_value=band):
            body = _health(gen, gov)
            entry = _models(gen, gov)["data"][0]
        self.assertEqual((body["state"], body["max_agent_slots"], body["batch_size"]),
                         (thermal.STATE_THROTTLED, 4, 4))
        self.assertEqual(body["batch_size_multiplier"], 0.5)
        self.assertTrue(body["queueing"])
        self.assertEqual(body["prefill_batch_size"], 2)
        self.assertEqual(entry["admission"],
                         {"state": thermal.STATE_THROTTLED, "max_agent_slots": 4})

    def test_without_a_governor_the_state_is_published_but_no_ceiling(self):
        # Nothing is governed, so nothing claims a ceiling; the state still
        # names the band the reading falls in.
        gen, _, every_turn = _served(READINGS[thermal.STATE_CRITICAL])
        with every_turn, mock.patch.object(thermal, "read_sample",
                                            return_value=READINGS[thermal.STATE_CRITICAL]):
            body = _health(gen, None)
        self.assertEqual((body["state"], body["max_agent_slots"]),
                         (thermal.STATE_CRITICAL, None))

    def test_a_distributed_server_publishes_no_ceiling(self):
        gen, gov, every_turn = _served(READINGS[thermal.STATE_NOMINAL])
        gen._is_distributed = True
        with every_turn, mock.patch.object(thermal, "read_sample",
                                            return_value=READINGS[thermal.STATE_NOMINAL]):
            body = _health(gen, gov)
        self.assertIsNone(body["max_agent_slots"])
        # And the /v1/models entry carries no block at all.
        self.assertNotIn("admission", _models(gen, gov)["data"][0])

    def test_the_models_payload_without_a_block_is_unchanged(self):
        out = shim.loaded_models_payload("mlx-community/gemma-4-e4b-it-4bit")
        self.assertEqual(set(out["data"][0]), {"id", "object", "created"})


if __name__ == "__main__":
    unittest.main()
