"""CPU, GPU, fan and throttle readings for the eGPU soak. No mlx import.

A reader decides at construction which channels the machine has. A channel that
exists must keep answering: a read error ends the run instead of becoming a
missing value, and a card whose driver reports no throttle state is refused
instead of being recorded as never throttled.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

SYSFS = Path("/sys")
CPU_HWMON = ("k10temp", "coretemp")  # x86: every temperature channel is the CPU's
CPU_LABEL = "-cluster "  # macsmc_hwmon: "P0-cluster Tp00", beside NAND and battery channels
PCI_DISPLAY_CLASS = "0x03"

# nvmlClocksEventReason* bits (nvml.h). Idle (0x1), application clocks (0x2), sync boost
# (0x10) and display clocks (0x100) are settings, not automatic throttling.
NVIDIA_REASONS = {
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
    0x200: "board_limit",
    0x400: "reliability",
}
# hw_slowdown is the umbrella bit for these two; alone it means an unnamed hardware cause.
NVIDIA_HW_CAUSES = 0x40 | 0x80
# Microseconds spent in each state since the driver loaded: they catch a throttle that starts
# and ends between two samples.
NVIDIA_COUNTERS = ("sw_power_cap", "sw_thermal_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown")


def _text(path):
    return path.read_text(encoding="utf-8", errors="replace").strip()


def _optional(path):
    try:
        return _text(path)
    except OSError:
        return ""


class HostSensors:
    """Hottest CPU core, fastest chassis fan and the kernel's own CPU frequency capping."""

    def __init__(self, root=SYSFS):
        self.cpu, self.fans = [], []
        for hwmon in sorted((root / "class/hwmon").glob("hwmon*")):
            if _optional(hwmon / "device/class").startswith(PCI_DISPLAY_CLASS):
                continue  # a graphics card's fan is not the host's
            whole = _optional(hwmon / "name") in CPU_HWMON
            for channel in sorted(hwmon.glob("temp*_input")):
                label = _optional(channel.with_name(channel.name.replace("_input", "_label")))
                if whole or CPU_LABEL in label:
                    self.cpu.append(channel)
            self.fans += sorted(hwmon.glob("fan*_input"))
        if not self.cpu:
            raise RuntimeError("no CPU temperature sensor under /sys/class/hwmon")
        # A cpufreq cooling device above state 0 is the thermal governor capping that cluster.
        self.cooling = {}
        for device in sorted((root / "class/thermal").glob("cooling_device*")):
            kind = _optional(device / "type")
            if kind.startswith("cpufreq-"):
                self.cooling[f"cpu:{kind.removeprefix('cpufreq-')}:cpufreq_cap"] = device / "cur_state"
            elif kind == "Processor":
                self.cooling[f"cpu:{device.name}:cpufreq_cap"] = device / "cur_state"

    def read(self):
        return {
            "cpu_c": max(int(_text(p)) for p in self.cpu) / 1000,
            "host_fan_rpm": max((int(_text(p)) for p in self.fans), default=None),
            "active": [reason for reason, state in self.cooling.items() if int(_text(state)) > 0],
        }


class _FanSpeed(ctypes.Structure):
    """nvmlFanSpeedInfo_v1_t."""

    _fields_ = [("version", ctypes.c_uint), ("fan", ctypes.c_uint), ("speed", ctypes.c_uint)]


class NvmlFans:
    """Fan RPM by PCI bus. nvidia-smi reports only a percentage of the intended speed."""

    NOT_SUPPORTED = 3

    def __init__(self, bus, lib=None):
        self.lib = lib or ctypes.CDLL("libnvidia-ml.so.1")
        self.handle = ctypes.c_void_p()
        self._check(self.lib.nvmlInit_v2(), "nvmlInit")
        self._check(self.lib.nvmlDeviceGetHandleByPciBusId_v2(bus.encode(), ctypes.byref(self.handle)), "device lookup")
        count = ctypes.c_uint()
        code = self.lib.nvmlDeviceGetNumFans(self.handle, ctypes.byref(count))
        if code != self.NOT_SUPPORTED:
            self._check(code, "fan count")
        self.count = count.value  # 0 on a card without its own fan

    @staticmethod
    def _check(code, what):
        if code != 0:
            raise RuntimeError(f"NVML {what} failed with code {code}")

    def rpm(self):
        speeds = []
        for fan in range(self.count):
            info = _FanSpeed(ctypes.sizeof(_FanSpeed) | (1 << 24), fan, 0)
            self._check(self.lib.nvmlDeviceGetFanSpeedRPM(self.handle, ctypes.byref(info)), "fan speed")
            speeds.append(info.speed)
        return max(speeds, default=None)


class NvidiaSensors:
    source = "nvidia-smi:clocks_event_reasons"

    def __init__(self, card, fans=None):
        self.card = card
        self.fans = fans or NvmlFans(card.bus)
        self.fields = ",".join(
            ["temperature.gpu", "clocks.sm", "clocks_event_reasons.active"]
            + [f"clocks_event_reasons_counters.{name}" for name in NVIDIA_COUNTERS]
        )

    def read(self):
        temperature, clock, mask, *counters = (v.strip() for v in self.card.nvidia(self.fields).split(","))
        mask = int(mask, 16)
        if mask & NVIDIA_HW_CAUSES:
            mask &= ~0x8
        return {
            "c": float(temperature),
            "gpu_mhz": int(clock),
            "gpu_fan_rpm": self.fans.rpm(),
            "active": [f"gpu:{name}" for bit, name in NVIDIA_REASONS.items() if mask & bit],
            "counters_us": {f"gpu:{name}": int(value) for name, value in zip(NVIDIA_COUNTERS, counters, strict=True)},
        }


class XeSensors:
    source = "sysfs:xe:freq/throttle"

    def __init__(self, card):
        self.card = card
        self.reasons = {}
        for path in sorted(card.sysfs.glob("tile*/gt*/freq*/throttle/reason_*")):
            self.reasons[f"gpu:{path.parents[2].name}:{path.name.removeprefix('reason_')}"] = path
        if not self.reasons:
            raise RuntimeError(f"device {card.device.index}: the driver reports no throttle state")
        self.fans = sorted(card.sysfs.glob("hwmon/hwmon*/fan*_input"))
        self.clocks = sorted(card.sysfs.glob("tile*/gt*/freq*/act_freq"))

    def read(self):
        return {
            "c": self.card.temperature(),
            "gpu_mhz": max(int(_text(p)) for p in self.clocks),
            "gpu_fan_rpm": max((int(_text(p)) for p in self.fans), default=None),
            "active": [reason for reason, path in self.reasons.items() if _text(path) != "0"],
            "counters_us": {},
        }


class SoakSensors:
    """One merged reading of the card and the host."""

    def __init__(self, card, *, gpu=None, host=None):
        self.gpu = gpu or (NvidiaSensors(card) if card.info["vendor_id"] == 0x10DE else XeSensors(card))
        self.host = host or HostSensors()

    def describe(self):
        return {"gpu_throttle_source": self.gpu.source, "cpu_throttle_channels": sorted(self.host.cooling)}

    def read(self):
        gpu, host = self.gpu.read(), self.host.read()
        return {**gpu, **host, "active": sorted(gpu["active"] + host["active"])}
