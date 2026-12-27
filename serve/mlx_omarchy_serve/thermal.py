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


def read_sample(root: Path = HWMON_ROOT) -> ThermalSample:
    """Hottest SoC sensor and the fastest fan under the hwmon root."""
    hottest: tuple[float, str] | None = None
    fan_rpm: int | None = None
    try:
        devices = sorted(root.glob("hwmon*"))
    except OSError:
        devices = []
    for dev in devices:
        name = _read(dev / "name") or dev.name
        device_is_soc = _is_soc(name)
        for channel in sorted(dev.glob("temp*_input")):
            raw = _read(channel)
            if raw is None or not raw.lstrip("-").isdigit():
                continue
            label = _read(channel.with_name(channel.name.replace("_input", "_label")))
            if not device_is_soc and not _is_soc(label):
                continue
            temp_c = int(raw) / 1000.0
            if hottest is None or temp_c > hottest[0]:
                hottest = (temp_c, f"hwmon:{name}:{label or channel.stem}")
        for channel in dev.glob("fan*_input"):
            raw = _read(channel)
            if raw is not None and raw.isdigit():
                fan_rpm = max(fan_rpm or 0, int(raw))
    if hottest is None:
        return ThermalSample(0.0, None, "no soc sensor", fan_rpm)
    return ThermalSample(round(pressure(hottest[0]), 3), hottest[0], hottest[1], fan_rpm)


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


@dataclass(frozen=True)
class GovernorDecision:
    """What the batch runs with for the reading it was made from.

    ``queueing`` is set while the SoC is over the threshold: a request that
    would take the batch past ``batch_size`` waits in the queue instead of
    being admitted. A size is None when the server was launched without one
    and mlx-lm keeps its own choice."""

    batch_size: int | None
    prefill_batch_size: int | None
    prefill_step: int | None
    queueing: bool
    sample: ThermalSample


class BatchGovernor:
    """Feedback loop from SoC pressure to the sizes the batch runs with.

    ``admit`` records what the server was launched with; the first record
    of each size stands, so a hot run never compounds. ``observe`` takes one
    turn of the loop: a fresh reading at most once per interval, then the
    decision for the pressure it holds. Safe to call from the generation
    thread and from /health at once.
    """

    def __init__(self, *, threshold: float = PRESSURE_THRESHOLD,
                 hysteresis: float = HYSTERESIS, interval: float | None = None,
                 sample: Callable[[], ThermalSample] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.threshold = threshold
        self.hysteresis = hysteresis
        # None follows the module's SAMPLE_INTERVAL_S at every turn.
        self.interval = interval
        self._sample = sample
        self._clock = clock
        self._admitted: dict[str, int | None] = {
            "batch_size": None, "prefill_batch_size": None, "prefill_step": None}
        self._sensed_at: float | None = None
        self._hot = False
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
        """One turn of the loop: sense if the reading is due, then decide."""
        with self._lock:
            now = self._clock()
            interval = SAMPLE_INTERVAL_S if self.interval is None else self.interval
            if self._sensed_at is None or now - self._sensed_at >= interval:
                reading = (self._sample or read_sample)()
                self._sensed_at = now
                if self._hot:
                    self._hot = reading.pressure > self.threshold - self.hysteresis
                else:
                    self._hot = reading.pressure > self.threshold
                self._decision = self._decide(reading, self._hot)
            return self._decision

    def _decide(self, reading: ThermalSample, hot: bool) -> GovernorDecision:
        admitted = self._admitted
        if not hot:
            return GovernorDecision(admitted["batch_size"], admitted["prefill_batch_size"],
                                     admitted["prefill_step"], False, reading)
        step = admitted["prefill_step"]
        return GovernorDecision(
            None if admitted["batch_size"] is None else batch_cap(admitted["batch_size"]),
            None if admitted["prefill_batch_size"] is None
            else batch_cap(admitted["prefill_batch_size"]),
            None if step is None else half_step(step),
            True, reading)
