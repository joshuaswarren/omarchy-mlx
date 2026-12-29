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

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "serve"))

from mlx_omarchy_serve import thermal  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
