#!/usr/bin/env python3
"""Same-host, cold default-boot acceptance. See docs/boot-and-kernel.md.

Prepare from a known stock boot, power off, then run after-cold-boot from
Hyprland. The operator witnesses power-off and default selection; Linux
boot IDs distinguish boots, not warm restarts from cold starts.
"""

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from importlib.metadata import distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREFIXES = (
    "MLX_",
    "OMARCHY_MLX_",
    "OMARCHY_ANE_",
    "ANE_",
    "LIBANE_",
    "NAX_",
    "VK_",
    "MESA_",
    "HK_",
    "AGX_",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
)


class Failure(Exception):
    """A public error, never raw probe output or a private identifier."""


def run(*cmd, timeout=10, env=None):
    try:
        return subprocess.run(
            cmd, cwd=ROOT, env=env, timeout=timeout, check=True, capture_output=True, text=True
        )
    except subprocess.TimeoutExpired:
        raise Failure(f"{Path(cmd[0]).name} timed out") from None
    except (OSError, subprocess.CalledProcessError):
        raise Failure(f"{Path(cmd[0]).name} unavailable or failed") from None


def output(*cmd, **kwargs):
    return run(*cmd, **kwargs).stdout


def check_flags(env, cmdline):
    if any(key.startswith(PREFIXES) for key in env):
        raise Failure("remove MLX, ANE, NAX, driver or loader environment overrides")
    if re.search(
        r"(?:^|[\s=])(?:mlx|ane|nax|omarchy[_-](?:mlx|ane))(?:[.=_\s-]|$)", cmdline, re.IGNORECASE
    ):
        raise Failure("accelerator override in kernel command line")


def identity():
    cmdline = Path("/proc/cmdline").read_text().strip()
    check_flags(os.environ, cmdline)
    values = {
        "cmdline": cmdline,
        "machine": Path("/etc/machine-id").read_text().strip(),
        "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    }
    if not all(values.values()):
        raise Failure("missing boot identity")
    # Private, local comparison only. Never put these hashes in the CI report.
    return {k: hashlib.sha256(v.encode()).hexdigest() for k, v in values.items()}


def uptime_seconds():
    return float(Path("/proc/uptime").read_text().split()[0])


def check_boot(before, after, uptime):
    if not before["boot"] or before["boot"] == after["boot"]:
        raise Failure("boot ID did not change")
    if before["machine"] != after["machine"] or before["cmdline"] != after["cmdline"]:
        raise Failure("host or stock kernel command line changed")
    if not 0 <= uptime <= 900:
        raise Failure("start within 15 minutes of the cold boot")


def interfaces(wireless):
    for dev in Path("/sys/class/net").iterdir():
        if not (dev / "device").exists() or (dev / "type").read_text().strip() != "1":
            continue  # no bridges, tunnels or virtual Ethernet pairs
        if ((dev / "wireless").exists() or (dev / "phy80211").exists()) == wireless:
            yield dev


def wifi(devices):
    for dev in devices:
        try:
            if output("iw", "dev", dev.name, "link").startswith("Connected to "):
                return {"associated": True}
        except Failure:
            continue
    raise Failure("WiFi not associated")


def ethernet(devices, leases=Path("/run/systemd/netif/leases")):
    for dev in devices:
        try:
            if (dev / "carrier").read_text().strip() != "1":
                continue
            links = json.loads(output("ip", "-j", "-4", "addr", "show", "dev", dev.name))
        except (OSError, Failure):
            continue  # down or removed; check the other adapters
        live = {
            a["local"]
            for link in links
            for a in link["addr_info"]
            if a["scope"] == "global" and a.get("dynamic") is True and a["valid_life_time"] > 0
        }
        if not live:
            continue
        lease = leases / (dev / "ifindex").read_text().strip()
        if lease.is_file():
            fields = dict(line.split("=", 1) for line in lease.read_text().splitlines() if "=" in line)
            if fields.get("ADDRESS") in live and int(fields.get("LIFETIME", 0)) > 0:
                return {"dhcp4": "networkd"}
        try:
            options = output("nmcli", "-e", "no", "-g", "DHCP4.OPTION", "device", "show", dev.name)
        except Failure:
            continue
        fields = dict(re.findall(r"\b(\w+)\s*=\s*([\d.]+)", options))
        if fields.get("ip_address") in live and int(fields.get("dhcp_lease_time", 0)) > 0:
            return {"dhcp4": "NetworkManager"}
    raise Failure("no live wired Ethernet DHCPv4 lease matching an assigned address")


def studio_display():
    for monitor in json.loads(output("hyprctl", "-j", "monitors")):
        make = monitor["make"].lower()
        if (
            (make == "app" or make.startswith("apple"))
            and monitor["model"].lower().replace(" ", "") == "studiodisplay"
            and not monitor.get("disabled")
            and (monitor["width"], monitor["height"]) == (5120, 2880)
        ):
            return {"model": "Apple Studio Display", "mode": "5120x2880"}
    raise Failure("no active Apple Studio Display at 5120x2880")


def qmm():
    """Child only: a fixed affine Q4 prefill, with every product exactly 1."""
    from scripts import mlx_provenance

    prov = mlx_provenance.installed_provenance()
    if prov["verified"] != "match":
        raise Failure("MLX wheel provenance mismatch")
    import mlx.core as mx

    device = mx.device_info()["device_name"]
    if mx.default_device() != mx.gpu or not device.startswith("Apple "):
        raise Failure("default device is not the Apple GPU")
    x = mx.ones((128, 256), dtype=mx.float16)
    weights = mx.full((128, 32), 0x11111111, dtype=mx.uint32)
    scales = mx.ones((128, 4), dtype=mx.float16)
    biases = mx.zeros_like(scales)
    y = mx.quantized_matmul(x, weights, scales, biases, transpose=True, group_size=64, bits=4)
    mx.eval(y)
    if y.tolist() != [[256.0] * 128] * 128:
        raise Failure("Q4 prefill numerical mismatch")
    lib = next(f for f in prov["files"] if f["path"] == "mlx/lib/libmlx.so")
    print(
        json.dumps(
            {
                "provenance": mlx_provenance.provenance_line(prov),
                "device": device,
                "libmlx_sha256": lib["sha256"],
                "exact_values": 128 * 128,
            }
        )
    )


def nax_kernel(trace, names):
    for kid in re.findall(r"^\[rtmod\] DISPATCH kernel=(\d+) ", trace, re.MULTILINE):
        if int(kid) < len(names):
            name = names[int(kid)]
            # primitives.cpp: v1 shares one kernel between Q4 and Q8;
            # v2 specializes by bit width. F16 denotes the activations.
            if name in ("QmmPrefillCoopmat16NaxF16", "QmmPrefillQ4Coopmat16NaxV2M128K32F16"):
                return name
    raise Failure("no NAX Q4 prefill dispatch in the installed wheel's trace")


def mlx_nax():
    from scripts.chain_census import kernel_names

    cmd = [sys.executable, "-c", "from scripts.ci.default_boot import qmm; qmm()"]
    default = json.loads(output(*cmd, timeout=60))
    # No flags on the workload. Repeat solely for encoder.cpp's dispatch log;
    # never select a device, kernel, placement policy or ICD, even on replay.
    traced = run(*cmd, timeout=60, env={**os.environ, "MLX_OMARCHY_TRACE_DISPATCH": "1"})
    if json.loads(traced.stdout) != default:
        raise Failure("traced and default Q4 runs differ")
    header = distribution("mlx-omarchy").locate_file("mlx/include/mlx/backend/omarchy/compute.h")
    if not header.is_file():
        raise Failure("installed wheel lacks compute.h for kernel identification")
    default["kernel"] = nax_kernel(traced.stderr, kernel_names(header))
    return default


def ane_result(report, library_hash):
    execution, ane = report["execution"], report["ane"]
    counts = (execution["encoder_ane_ops"], ane["submissions"], ane["exec_ns"])
    golden = report["verification"]["checks"]
    required = {"encoder_hidden_sha256", "transcript", "token_ids"}
    if not (
        report["schema"] == "mlx-omarchy.parakeet-transcribe.v1"
        and report["mode"] == "golden"
        and report["status"] == "match"
        and report["mlx"]["libmlx_sha256"] == library_hash
        and required <= {item["check"] for item in golden}
        and all(item["pass"] is True for item in golden)
        and execution["ane_mode"] is True
        and execution["control"] in ("gpu-chain", "gpu-loop")
        and execution["tdt_fallback_reason"] is None
        and all(type(n) is int and n == 0 for n in (execution["cpu_tensor_events"], ane["timeouts"]))
        and all(type(n) is int and n > 0 for n in counts)
    ):
        raise Failure("Parakeet golden mismatch, fallback or no successful ANE work")
    return {
        "golden": "match",
        "encoder_ane_ops": counts[0],
        "submissions": counts[1],
        "cpu_tensor_events": 0,
        "timeouts": 0,
    }


def vulkan_reopen(device):
    info = json.loads(output("mlx-omarchy-info", "--json", timeout=30))
    smoke = output("mlx-omarchy-info", "--trace-smoke", timeout=30)
    if (
        info["device_name"] != device
        or "buffer round trip: OK" not in smoke
        or f"device {device})" not in smoke
    ):
        raise Failure("Vulkan round trip failed on the original device")
    return {"driver": info["driver_name"], "mesa": info["driver_info"]}


def accelerators(checks):
    with open("/tmp/m1-gpu.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Failure("GPU lock busy") from None
        checks["mlx_nax"] = mlx_nax()
        with tempfile.TemporaryDirectory() as tmp:
            output("mlx-omarchy-parakeet", "transcribe", "-o", tmp, timeout=180)
            report = json.loads((Path(tmp) / "transcribe-report.json").read_text())
            checks["ane"] = ane_result(report, checks["mlx_nax"]["libmlx_sha256"])
        checks["vulkan_reopen"] = vulkan_reopen(checks["mlx_nax"]["device"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "after-cold-boot"))
    parser.add_argument("marker", type=Path, help="private file on persistent local storage")
    args = parser.parse_args(argv)
    checks = {}
    result = {
        "phase": args.phase,
        "utc": dt.datetime.now(dt.UTC).isoformat(),
        "kernel": platform.release(),
        "checks": checks,
        "passed": False,
    }
    try:
        current = identity()
        if args.phase == "prepare":
            with args.marker.open("x") as marker:
                json.dump(current, marker)
            print(json.dumps({"phase": "prepare", "marker_saved": True}))
            return 0
        before = json.loads(args.marker.read_text())
        uptime = uptime_seconds()
        check_boot(before, current, uptime)
        checks["boot"] = {
            "cold_default": "operator-attested",
            "boot_changed": True,
            "same_cmdline": True,
            "uptime_s": uptime,
            "overrides": 0,
        }
        result["source_commit"] = output("git", "rev-parse", "HEAD").strip()
        failures = {}
        for key, probe in (
            ("wifi", lambda: wifi(interfaces(True))),
            ("ethernet", lambda: ethernet(interfaces(False))),
            ("studio_display", studio_display),
        ):
            try:
                checks[key] = probe()
            except Failure as exc:
                failures[key] = str(exc)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                failures[key] = f"invalid probe data: {type(exc).__name__}"
        result["failures"] = failures
        if not failures:
            accelerators(checks)
            result["passed"] = True
    except Failure as exc:
        result["error"] = str(exc)
    except (OSError, ValueError, KeyError, TypeError, IndexError, ImportError) as exc:
        result["error"] = f"missing or invalid boot/probe data: {type(exc).__name__}"
    print(json.dumps(result, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
