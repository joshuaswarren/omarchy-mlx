"""SoC thermal pressure, the batch governor that answers it, for the serving loop.

Apple Silicon exposes no SoC thermal zone: /sys/class/thermal carries only
macsmc-battery (community record 47bd68fd, 13-inch M1). The die sensors and
the fans are hwmon channels of the macsmc device, labelled by SMC key. This
module reads them without importing mlx, so /health can sample while idle
and the request hook can size the prefill chunk. Fanless machines report
``fan_rpm`` None; a host with no SoC sensor claims no pressure.

``BatchGovernor`` closes the loop from a reading to what the batch does
about it. Over the threshold it keeps half of every admitted size (the
decode batch, the prefill batch, the prefill chunk) and queues new requests
instead of admitting them past the shrunken batch. It stands down only after
the pressure has fallen ``HYSTERESIS`` under the threshold, so a reading that
sits on the threshold cannot flip the batch back and forth. The loop senses
at most once per ``SAMPLE_INTERVAL_S`` however often the server asks, so a
decode loop that asks on every step pays one sensor read per second.

``BatchGovernor`` also reports a *sustained* governor state, not a single
hot reading: ``thermal_pressure_event`` fires once the die has held over the
threshold for ``SUSTAINED_SECONDS`` and stays fired until the pressure stands
down through the hysteresis band. That event is what NeuralSplice's admission
gate reads: it decides whether to keep admitting work to this host, so it
needs the sustained answer and the ``batch_size_multiplier`` the loop is
actually running at, not a momentary sample that a single warm step produces.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

HWMON_ROOT = Path("/sys/class/hwmon")
# Device names or channel labels that mark a die sensor. Every channel of a
# matching device counts (macsmc labels its die sensors by SMC key); other
# devices (nvme) must pass by label. The battery is a thermal zone, not here.
SOC_SENSOR_HINTS = ("macsmc", "k10temp", "coretemp", "soc", "gpu", "cpu", "die", "package")
# Die-temperature model of the macOS pressure levels: full headroom below
# NOMINAL, the throttle point at CRITICAL.
PRESSURE_NOMINAL_C = 60.0
PRESSURE_CRITICAL_C = 95.0
# Reduction starts once half the headroom is gone; the floor matches the
# smallest chunk mlx-lm's memory rule (mlx-lm-prefill-step-memory.patch).
PRESSURE_THRESHOLD = 0.5
MIN_PREFILL_STEP_TOKENS = 64
# The governor keeps this fraction of every admitted batch size while hot.
# Half clears the contract the release gate pins (a cut of at least a
# fifth) for every admitted batch of two or more. The floor is one request:
# a server launched with concurrency 1 cannot shrink its request batch and
# queues the rest instead.
BATCH_KEEP = 0.5
MIN_BATCH_SIZE = 1
MIN_BATCH_REDUCTION = 0.2
# Once hot, the loop stands down only after the pressure has fallen this
# far under the threshold.
HYSTERESIS = 0.1
# The loop senses at most this often, whatever the caller's pace.
SAMPLE_INTERVAL_S = 1.0
# A single hot reading is a warm step, not a throttle: the die's thermal mass
# means one over-threshold sample says nothing about sustained state. The
# governor reports the sustained event only after it has held over the
# threshold this long without a dip through the hysteresis band.
SUSTAINED_SECONDS = 5.0
# The event name the NeuralSplice admission gate reads on the serve loop's
# event stream. One line per transition, never per reading: an admission gate
# that counted readings would see a burst of identical events.
THERMAL_PRESSURE_EVENT = "thermal_pressure"

# Discrete governor states over the same headroom reading, and the fraction of
# the admitted decode batch each admits as concurrent agent slots. ``nominal``
# keeps the launched concurrency, ``throttled`` keeps the governor's half-cut
# (BATCH_KEEP), and ``critical`` admits one slot: the last stretch of headroom
# before the die reaches PRESSURE_CRITICAL_C. These names line up with the
# sustained event's ``nominal`` / ``sustained`` pair: nominal is exactly not
# hot, and throttled and critical are both the hot (over-threshold)
# condition, critical being its most restricted point. Hot includes the
# hysteresis band (HYSTERESIS under the threshold) the governor stands down
# through, so the state does not release while the loop still queues and
# halves the prefill: a die sitting on the threshold cannot flip the state,
# the decode batch, or the ceiling back and forth.
STATE_NOMINAL = "nominal"
STATE_THROTTLED = "throttled"
STATE_CRITICAL = "critical"
GOVERNOR_STATES = (STATE_NOMINAL, STATE_THROTTLED, STATE_CRITICAL)
# Above this headroom fraction the die is in its last stretch before the
# throttle point (0.95 is 93.25 C on the 60..95 C model, the last 1.75 C).
# Deliberately not inside the ordinary hot band: the tests' "hot" reading is
# 0.9, and ``critical`` must not fire on it.
PRESSURE_STRESS = 0.95
# The floor is one slot, so a ceiling is never zero while the server is up.
MIN_AGENT_SLOTS = 1
AGENT_SLOT_KEEP = {STATE_NOMINAL: 1.0, STATE_THROTTLED: BATCH_KEEP, STATE_CRITICAL: 0.0}


@dataclass(frozen=True)
class ThermalSample:
    pressure: float
    temp_c: float | None
    sensor: str
    fan_rpm: int | None


# What a governor holds before its first turn of the loop.
UNSENSED = ThermalSample(0.0, None, "not sampled", None)


def pressure(temp_c: float | None) -> float:
    """Fraction of the die's thermal headroom consumed, 0..1."""
    if temp_c is None:
        return 0.0
    span = PRESSURE_CRITICAL_C - PRESSURE_NOMINAL_C
    return max(0.0, min(1.0, (temp_c - PRESSURE_NOMINAL_C) / span))


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _is_soc(*names: str | None) -> bool:
    return any(hint in n.lower() for n in names if n for hint in SOC_SENSOR_HINTS)


def _temperature_label(channel: Path) -> str | None:
    return _read(channel.with_name(channel.name.replace("_input", "_label")))


def read_sample(root: Path = HWMON_ROOT) -> ThermalSample:
    """Hottest SoC sensor and the fastest fan under the hwmon root."""
    hottest: tuple[float, str, Path, str | None] | None = None
    fan_rpm: int | None = None
    try:
        devices = sorted(root.glob("hwmon*"))
    except OSError:
        devices = []
    for dev in devices:
        name = _read(dev / "name") or dev.name
        device_is_soc = _is_soc(name)
        for channel in sorted(dev.glob("temp*_input")):
            # The request loop waits for these reads. Only mixed devices need labels to select channels.
            label = None
            if not device_is_soc:
                label = _temperature_label(channel)
                if not _is_soc(label):
                    continue
            raw = _read(channel)
            if raw is None or not raw.lstrip("-").isdigit():
                continue
            temp_c = int(raw) / 1000.0
            if hottest is None or temp_c > hottest[0]:
                hottest = (temp_c, name, channel, label)
        for channel in dev.glob("fan*_input"):
            raw = _read(channel)
            if raw is not None and raw.isdigit():
                fan_rpm = max(fan_rpm or 0, int(raw))
    if hottest is None:
        return ThermalSample(0.0, None, "no soc sensor", fan_rpm)
    temp_c, name, channel, label = hottest
    sensor = label or _temperature_label(channel) or channel.stem
    return ThermalSample(round(pressure(temp_c), 3), temp_c, f"hwmon:{name}:{sensor}", fan_rpm)


def half_step(step: int) -> int:
    """The prefill chunk while hot: half the admitted chunk, never under the
    floor."""
    return max(step // 2, MIN_PREFILL_STEP_TOKENS)


def step_cap(step: int, sample_pressure: float, threshold: float = PRESSURE_THRESHOLD) -> int:
    """The prefill chunk for one request: the admitted size while pressure is
    at or under the threshold, half of it above, never under the floor."""
    if sample_pressure <= threshold:
        return step
    return half_step(step)


def batch_cap(size: int) -> int:
    """The batch size while hot: the kept fraction of the admitted size,
    never under one request."""
    return max(MIN_BATCH_SIZE, int(size * BATCH_KEEP))


def governor_state(sample_pressure: float, *, hot: bool = False) -> str:
    """The discrete governor state for one reading.

    ``critical`` above ``PRESSURE_STRESS``; ``throttled`` above the
    reduction threshold, and anywhere in the hysteresis band under it while
    the governor is still ``hot``; ``nominal`` otherwise. ``hot`` is the
    governor's own hot flag (a decision's ``queueing``), which already
    carries the hysteresis that keeps a die on the threshold from flipping
    the batch back and forth. With it the state is a pure function of the
    fields a decision holds, so a decision's state always matches its own
    sizes and cannot disagree with them; nothing here keeps a second
    history. Without it (a cold governor, or a bare reading) a reading in
    the band is ``nominal``, because nothing is being cut.
    """
    if sample_pressure > PRESSURE_STRESS:
        return STATE_CRITICAL
    if hot or sample_pressure > PRESSURE_THRESHOLD:
        return STATE_THROTTLED
    return STATE_NOMINAL


def agent_slot_ceiling(state: str, admitted_slots: int | None,
                       minimum: int = MIN_AGENT_SLOTS) -> int | None:
    """The maximum number of concurrent agent slots ``state`` admits.

    ``admitted_slots`` is the decode batch the server was launched with;
    None (nothing admitted, or a stub) yields None rather than a guess. The
    result never exceeds the admitted batch and never falls under one slot
    while the server is up. Throttled is exactly the governor's half-cut, so
    the ceiling and the batch the loop runs agree at every admitted size.
    """
    if state not in AGENT_SLOT_KEEP:
        raise ValueError(f"unknown governor state {state!r}; expected one of {GOVERNOR_STATES}")
    if admitted_slots is None:
        return None
    if admitted_slots < 1:
        raise ValueError(f"admitted_slots must be positive, got {admitted_slots}")
    keep = AGENT_SLOT_KEEP[state]
    return max(minimum, min(admitted_slots, int(admitted_slots * keep)))


class ThermalPrefillRejectedError(RuntimeError):
    """New prefill request rejected while the thermal governor is throttled."""

    def __init__(self, state: str, max_batch_size: int | None = None) -> None:
        self.state = state
        self.max_batch_size = max_batch_size
        cap = f" (max_batch_size={max_batch_size})" if max_batch_size is not None else ""
        super().__init__(
            f"prefill request rejected: thermal state is {state!r}{cap}; retry once cleared"
        )


def _sample_from_state(raw_state: str) -> ThermalSample:
    """Validate an explicit governor state and map it to a synthetic sample."""
    if raw_state == STATE_NOMINAL:
        return ThermalSample(0.0, None, "state_reader", None)
    if raw_state == STATE_THROTTLED:
        return ThermalSample(PRESSURE_THRESHOLD + 0.1, None, "state_reader", None)
    if raw_state == STATE_CRITICAL:
        return ThermalSample(1.0, None, "state_reader", None)
    raise ValueError(f"unknown governor state {raw_state!r}; expected one of {GOVERNOR_STATES}")


@dataclass(frozen=True)
class GovernorDecision:
    """What the batch runs with for the reading it was made from.

    ``queueing`` is set while the SoC is over the threshold: a request that
    would take the batch past ``batch_size`` waits in the queue instead of
    being admitted. When ``reject_prefill`` is set, new prefill requests are
    rejected outright (``prefill_batch_size == 0``) until the thermal state
    clears back to ``nominal``. A size is None when the server was launched
    without one and mlx-lm keeps its own choice.

    ``admitted_batch_size`` is the decode batch the server was launched with,
    kept so the decision can state the ``batch_size_multiplier`` it runs at
    without a caller re-deriving the admitted size. It is None only when no
    batch was ever admitted."""

    batch_size: int | None
    prefill_batch_size: int | None
    prefill_step: int | None
    queueing: bool
    sample: ThermalSample
    admitted_batch_size: int | None = None
    reject_prefill: bool = False

    @property
    def max_batch_size(self) -> int | None:
        """Effective maximum decode batch size for this decision."""
        return self.batch_size

    @property
    def state(self) -> str:
        """The discrete thermal governor state: ``nominal``,
        ``throttled`` or ``critical``.

        Derived from this decision's own reading and ``queueing`` (the
        governor's hot flag), so it always agrees with the sizes the loop
        is asked to run, including in the hysteresis band, where a cooling
        die is still cut. ``throttled`` names the half-cut the governor
        makes; ``critical`` is the last of the headroom before the die
        reaches ``PRESSURE_CRITICAL_C``. It is the state the agent-slot
        ceiling is computed from."""
        return governor_state(self.sample.pressure, hot=self.queueing)

    @property
    def max_agent_slots(self) -> int | None:
        """The concurrent agent-slot ceiling this decision admits.

        The number a consumer (a scheduler, NeuralSplice's admission gate,
        a supervisor) uses to decide how much work this host takes right
        now. It is the admitted decode batch scaled by the state's keep
        fraction, floored at one slot and capped at the admitted batch;
        None when no batch was ever admitted, because a ceiling with no
        batch behind it would be a guess."""
        return agent_slot_ceiling(self.state, self.admitted_batch_size)

    @property
    def batch_size_multiplier(self) -> float:
        """The decode batch this decision runs, as a fraction of the admitted
        one: 1.0 when the loop is at its launched size (cool, or a hot server
        with nothing to cut). It is a ratio of sizes the loop really runs, so
        a one-request server that cannot shrink reports 1.0, not a cut it
        never made."""
        if self.admitted_batch_size and self.batch_size is not None:
            return self.batch_size / self.admitted_batch_size
        return 1.0


def thermal_pressure_event(decision: GovernorDecision, *, state: str,
                           held_seconds: float) -> dict:
    """The payload the NeuralSplice admission gate reads for one transition.

    ``state`` is ``"sustained"`` when the die has held over the threshold for
    ``SUSTAINED_SECONDS`` and ``"nominal"`` when it has stood down through the
    hysteresis band. ``batch_size_multiplier`` is the fraction of the admitted
    decode batch the loop is running at, which is what the gate sizes its own
    admission against: a 0.5 says this host is taking half the work it
    launched with. Every size is reported twice, governed and admitted, so the
    gate can see the cut rather than a ratio it has to trust.
    """
    sample = decision.sample
    return {
        "event": THERMAL_PRESSURE_EVENT,
        "state": state,
        "pressure": sample.pressure,
        "temp_c": sample.temp_c,
        "sensor": sample.sensor,
        "fan_rpm": sample.fan_rpm,
        "batch_size_multiplier": decision.batch_size_multiplier,
        "batch_size": decision.batch_size,
        "admitted_batch_size": decision.admitted_batch_size,
        "prefill_batch_size": decision.prefill_batch_size,
        "prefill_step": decision.prefill_step,
        "queueing": decision.queueing,
        "held_seconds": held_seconds,
    }


class BatchGovernor:
    """Feedback loop from SoC pressure to the sizes the batch runs with.

    ``admit`` records what the server was launched with; the first record
    of each size stands, so a hot run never compounds. ``observe`` takes one
    turn of the loop: a fresh reading at most once per interval, then the
    decision for the pressure it holds. Safe to call from the generation
    thread and from /health at once.

    ``observe`` also reports the *sustained* state to ``emit`` (the serve
    loop's event stream). It fires one ``thermal_pressure`` event when the
    die has held over the threshold for ``sustained_seconds`` and one more
    when it stands down, never one per reading. A reading that dips through
    the hysteresis band before the hold elapses restarts the clock, so a job
    that loads and then idles does not report a throttle it never sustained.
    """

    def __init__(self, *, threshold: float = PRESSURE_THRESHOLD,
                 hysteresis: float = HYSTERESIS, interval: float | None = None,
                 sample: Callable[[], ThermalSample] | None = None,
                 state_reader: Callable[[], str] | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 emit: Callable[[dict], None] | None = None,
                 sustained_seconds: float | None = None,
                 reject_prefill: bool = False) -> None:
        if sample is not None and state_reader is not None:
            raise ValueError("pass either sample or state_reader, not both")
        self.threshold = threshold
        self.hysteresis = hysteresis
        # None follows the module's SAMPLE_INTERVAL_S at every turn.
        self.interval = interval
        # None follows the module's SUSTAINED_SECONDS, read at construction.
        self.sustained_seconds = (SUSTAINED_SECONDS if sustained_seconds is None
                                  else sustained_seconds)
        self._sample = sample
        self._state_reader = state_reader
        self._reject_prefill = bool(reject_prefill)
        self._emit = emit
        self._clock = clock
        self._admitted: dict[str, int | None] = {
            "batch_size": None, "prefill_batch_size": None, "prefill_step": None}
        self._sensed_at: float | None = None
        self._hot = False
        # First moment of the current over-threshold run, None while not hot.
        self._hot_since: float | None = None
        # Whether the sustained event is currently published to ``emit``.
        self._sustained = False
        self._decision = self._decide(UNSENSED, False)
        self._lock = threading.Lock()

    def admit(self, *, batch_size: int | None = None, prefill_batch_size: int | None = None,
              prefill_step: int | None = None) -> None:
        """Record the sizes the server was launched with. Each one is kept
        the first time it is seen; a later record never compounds a cut.
        The current decision is recomputed from the reading it already
        holds, so a size admitted between two readings governs at once."""
        with self._lock:
            for name, size in (("batch_size", batch_size),
                               ("prefill_batch_size", prefill_batch_size),
                               ("prefill_step", prefill_step)):
                if isinstance(size, int) and size > 0 and self._admitted[name] is None:
                    self._admitted[name] = size
            self._decision = self._decide(self._decision.sample, self._hot)

    def observe(self) -> GovernorDecision:
        """One turn of the loop: sense if the reading is due, then decide and
        report the sustained state to ``emit`` when it changes."""
        with self._lock:
            now = self._clock()
            interval = SAMPLE_INTERVAL_S if self.interval is None else self.interval
            transition = None
            if self._sensed_at is None or now - self._sensed_at >= interval:
                if self._state_reader is not None:
                    reading = _sample_from_state(self._state_reader())
                    self._hot = reading.pressure > self.threshold
                else:
                    reading = (self._sample or read_sample)()
                    if self._hot:
                        self._hot = reading.pressure > self.threshold - self.hysteresis
                    else:
                        self._hot = reading.pressure > self.threshold
                self._sensed_at = now
                self._decision = self._decide(reading, self._hot)
                transition = self._track_sustained(now, self._decision)
            decision = self._decision
        # The sink writes a stream; it runs outside the lock so a slow reader
        # cannot stall the decode loop the governor is asked from. The
        # transition carries the decision it was made from, so a concurrent
        # admit between the unlock and the write cannot change what it reports.
        if transition is not None:
            state, held, from_decision = transition
            self._publish(from_decision, state, held)
        return decision

    def _track_sustained(self, now: float,
                         decision: GovernorDecision) -> tuple[str, float, GovernorDecision] | None:
        """Advance the sustained-state clock; return the transition, if any.

        The sustained state is the die staying hot, not the instantaneous hot
        flag: a dip through the hysteresis band ends the run and restarts the
        clock, and only a run that reaches ``sustained_seconds`` publishes.

        Nothing publishes before a batch is admitted: the event states the
        multiplier the loop runs at, and the real 0.31.3 loop polls for a
        request before it builds the batch, so the first turns of a hot run
        have no size to report. The clock still starts at the first hot turn,
        so the event fires on the first turn a batch exists.
        """
        if not self._hot:
            self._hot_since = None
            if self._sustained:
                self._sustained = False
                return ("nominal", 0.0, decision)
            return None
        if self._hot_since is None:
            self._hot_since = now
        held = now - self._hot_since
        if (not self._sustained and held >= self.sustained_seconds
                and decision.admitted_batch_size is not None):
            self._sustained = True
            return ("sustained", held, decision)
        return None

    def _publish(self, decision: GovernorDecision, state: str,
                 held_seconds: float) -> None:
        if self._emit is None:
            return
        try:
            self._emit(thermal_pressure_event(decision, state=state,
                                              held_seconds=held_seconds))
        except Exception:  # pragma: no cover - an event sink must never break decode
            pass

    def _decide(self, reading: ThermalSample, hot: bool) -> GovernorDecision:
        admitted = self._admitted
        if not hot:
            return GovernorDecision(admitted["batch_size"], admitted["prefill_batch_size"],
                                    admitted["prefill_step"], False, reading,
                                    admitted["batch_size"], reject_prefill=False)
        step = admitted["prefill_step"]
        # The decode batch the loop admits is the agent-slot ceiling itself, so
        # the number a consumer reads is the number the loop enforces. That is
        # the governor's half-cut in the throttled band (and through the
        # hysteresis band while hot) and one slot in critical; the prefill
        # batch keeps the half-cut unless prefill rejection is active, in which
        # case new prefills are rejected (prefill_batch_size=0) until cleared.
        slots = agent_slot_ceiling(governor_state(reading.pressure, hot=hot),
                                   admitted["batch_size"])
        if self._reject_prefill:
            prefill_batch = 0 if admitted["prefill_batch_size"] is not None else None
        else:
            prefill_batch = (None if admitted["prefill_batch_size"] is None
                             else batch_cap(admitted["prefill_batch_size"]))
        return GovernorDecision(
            slots,
            prefill_batch,
            None if step is None else half_step(step),
            True, reading, admitted["batch_size"],
            reject_prefill=self._reject_prefill)
