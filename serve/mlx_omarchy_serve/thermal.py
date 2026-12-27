"""SoC thermal pressure and fan RPM for the inference loop.

Apple Silicon exposes no SoC thermal zone: /sys/class/thermal carries only
macsmc-battery (community record 47bd68fd, 13-inch M1). The die sensors and
the fans are hwmon channels of the macsmc device, labelled by SMC key. This
module reads them without importing mlx, so /health can sample while idle
and the request hook can size the prefill chunk. Fanless machines report
``fan_rpm`` None; a host with no SoC sensor claims no pressure.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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


@dataclass(frozen=True)
class ThermalSample:
    pressure: float
    temp_c: float | None
    sensor: str
    fan_rpm: int | None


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


def step_cap(step: int, sample_pressure: float, threshold: float = PRESSURE_THRESHOLD) -> int:
    """The prefill chunk for one request: the admitted size while pressure is
    at or under the threshold, half of it above, never under the floor."""
    if sample_pressure <= threshold:
        return step
    return max(step // 2, MIN_PREFILL_STEP_TOKENS)
