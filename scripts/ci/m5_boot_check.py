#!/usr/bin/env python3
"""M5 Max default-boot check: Wi-Fi, wired Ethernet, the 5K display, MLX/NAX.

The CI form of the question the M5 Max baseline asks after every reboot
(docs/m5-max-baseline.md, "Device status"): does the default boot entry land
on a daily-driver configuration with nobody touching the machine?

  probe   Runs on the M5 Max. Reads the four detections from facts the kernel
          publishes, writes one receipt, prints one line per detection, and
          exits 0 whenever a receipt was written: the probe measures, the
          gate judges.

          Wi-Fi        an 802.11 PHY exists and one of its interfaces is
                       administratively up with operstate `up` (associated).
          Ethernet     a physical Ethernet interface (a driver bound, no
                       80211 PHY, hardware type 1) has carrier 1, operstate
                       `up`, and a link of 1000 Mb/s or faster.
          Display      a DRM connector is `connected` and offers 5120x2880.
                       `enabled` is recorded, not required: it depends on a
                       compositor, the connector on the device tree.
          MLX/NAX      a bf16 matmul under MLX_OMARCHY_TRACE_DISPATCH=1 (the
                       observation tap, never an enablement knob) dispatched at
                       least one kernel whose name carries `Nax`, mapped
                       through the installed wheel's own compute.h; the device
                       name contains `M5 Max`; no `*NAX*` MLX env knob is set;
                       the provenance line was read.

  gate    Re-judges a receipt from its facts and exits with the verdict. A
          `detected` flag that disagrees with its facts fails (4), so a
          hand-edited `true` cannot pass. The reboot is proven when CI
          commanded it (`systemctl-reboot`), the boot_id differs from the
          pre-reboot artifact, and uptime at probe start is within bound.
          A measure-only receipt (`none`) fails (5) unless --allow-stale-boot
          is passed. Any host identity the collectors' Redactor would strip
          from the receipt text fails (6). A synthetic self-test receipt fails
          (3) unless --allow-synthetic is passed.

  Exit codes: 0 pass, 2 receipt missing, 3 malformed (or not a hardware
  receipt), 4 a detection is false or disagrees with its facts, 5 the reboot
  is not proven, 6 the receipt carries host identity.

Self-test (no GPU, no mlx, no hardware: sysfs comes from a fixture tree and
the MLX leg from a child that prints a canned trace; the second form runs the
real gate CLI, one fresh process per planted defect, and requires the
documented exit code for each):
  python3 scripts/ci/m5_boot_check.py --self-test
  python3 scripts/ci/m5_boot_check.py --negative-controls
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import io
import json
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import bench_nax_decode_prefill as naxbench  # shared kernel-id rules
import caps_sim_guard
import collect_common  # the collectors' Redactor
import mlx_provenance

SCHEMA = "omarchy-mlx/m5-boot-check.v1"
DEVICES = ("wifi", "ethernet", "display", "mlx_nax")
REBOOT_METHODS = ("none", "systemctl-reboot", "external")
REQUIRED_DEVICE = "M5 Max"
MIN_LINK_MBPS = 1000
FIVE_K = "5120x2880"
DEFAULT_MAX_UPTIME_S = 1800

EXIT_OK = 0
EXIT_MISSING = 2
EXIT_MALFORMED = 3
EXIT_NOT_DETECTED = 4
EXIT_REBOOT_UNPROVEN = 5
EXIT_PRIVACY = 6

ENV_PREFIXES = ("MLX_OMARCHY_", "MLX_", "VK_", "HF_HUB_OFFLINE")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
IF_UP = 0x1
ARPHRD_ETHER = 1
EDID_HEADER = b"\x00\xff\xff\xff\xff\xff\xff\x00"

MLX_PROVENANCE = REPO_ROOT / "scripts" / "mlx_provenance.py"

# The child runs under the omarchy-mlx venv. It prints facts on stdout; the
# backend prints `[rtmod] DISPATCH kernel=<id> count=<n>` on stderr because the
# parent sets MLX_OMARCHY_TRACE_DISPATCH=1.
MLX_NAX_CHILD = r'''
import os, sys
n = int(sys.argv[1])
import mlx.core as mx
mx.random.seed(0)
try:
    di = mx.device_info()
    name = di.get("device_name", "unknown") if hasattr(di, "get") else str(di)
except Exception as exc:
    name = "error: " + type(exc).__name__
a = mx.random.normal((n, n)).astype(mx.bfloat16)
b = mx.random.normal((n, n)).astype(mx.bfloat16)
total = float(mx.sum((a @ b).astype(mx.float32)))
print("DEV", name)
print("MLXVER", getattr(mx, "__version__", "unknown"))
print("MLXPKG", os.path.dirname(os.path.abspath(mx.__file__)))
print("SUM", repr(total))
print("OK")
'''

# Self-test double: the same stdout contract and a canned dispatch trace. The
# fixture points FAKE_OUT at the fake package whose compute.h names the ids.
FAKE_MLX_CHILD = r'''
import os, sys
n = int(sys.argv[1])
out = os.environ["FAKE_OUT"]
sys.stderr.write("[rtmod] DISPATCH kernel=0 count=2\n")
sys.stderr.write("[rtmod] DISPATCH kernel=1 count=1\n")
if os.environ.get("FAKE_NO_NAX"):
    sys.stderr.write("[rtmod] DISPATCH kernel=2 count=3\n")
print("DEV", os.environ.get("FAKE_DEVICE", "Apple M5 Max (G17C B1)"))
print("MLXVER", "0.0.0-fake")
print("MLXPKG", out)
print("SUM", "1.0")
print("OK")
'''

FAKE_COMPUTE_H = """// enum order is the kernel id the trace prints
enum class ComputeKernel {
  Add,
  MatmulF16Coopmat16Nax,
  Sort,
};
"""


# --- small sysfs readers -----------------------------------------------------

def read_text(path: Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def read_bytes(path: Path) -> bytes | None:
    try:
        return Path(path).read_bytes()
    except OSError:
        return None


def read_int(path: Path, base: int = 10) -> int | None:
    text = read_text(path)
    if text is None:
        return None
    try:
        return int(text, base)
    except ValueError:
        return None


def read_flags(net_dir: Path) -> int:
    return read_int(net_dir / "flags", 16) or 0


def link_name(path: Path) -> str | None:
    """Last path component a symlink points at (`.../drivers/brcmfmac` ->
    `brcmfmac`), or None when nothing is bound there."""
    try:
        return os.readlink(path).rstrip("/").rsplit("/", 1)[-1] or None
    except OSError:
        return None


def glob_dirs(parent: Path, pattern: str) -> list[Path]:
    try:
        return sorted(p for p in parent.glob(pattern) if p.is_dir()
                      or pattern == "card*-*")
    except OSError:
        return []


# --- detections --------------------------------------------------------------

def wifi_facts(root: Path) -> dict[str, Any]:
    sys_class = Path(root) / "sys" / "class"
    phys = [p.name for p in glob_dirs(sys_class / "ieee80211", "phy*")]
    interfaces = []
    for p in glob_dirs(sys_class / "net", "*"):
        if link_name(p / "phy80211") is None and not (p / "phy80211").exists():
            continue
        interfaces.append({
            "name": p.name,
            "operstate": read_text(p / "operstate"),
            "up": bool(read_flags(p) & IF_UP),
            "carrier": read_int(p / "carrier"),
            "driver": link_name(p / "device" / "driver"),
        })
    return {"phy_count": len(phys), "interfaces": interfaces}


def ethernet_facts(root: Path) -> dict[str, Any]:
    interfaces = []
    for p in glob_dirs(Path(root) / "sys" / "class" / "net", "*"):
        if link_name(p / "phy80211") is not None or (p / "phy80211").exists():
            continue
        if read_int(p / "type") != ARPHRD_ETHER:
            continue
        driver = link_name(p / "device" / "driver")
        if not driver:
            continue  # virtual: bridges, veth, tun, bonds have no bound driver
        interfaces.append({
            "name": p.name,
            "operstate": read_text(p / "operstate"),
            "carrier": read_int(p / "carrier"),
            "speed_mbps": read_int(p / "speed"),
            "duplex": read_text(p / "duplex"),
            "driver": driver,
        })
    return {"interfaces": interfaces}


def edid_facts(edid: bytes | None) -> dict[str, Any]:
    """Manufacturer, model year and monitor name from a base EDID. The serial
    bytes and the serial descriptor are never read."""
    out: dict[str, Any] = {"manufacturer": None, "model_year": None,
                           "monitor_name": None}
    if not edid or len(edid) < 128 or edid[:8] != EDID_HEADER:
        return out
    code = (edid[8] << 8) | edid[9]
    out["manufacturer"] = "".join(chr(64 + ((code >> s) & 31)) for s in (10, 5, 0))
    # Byte 16 week 0xFF flags byte 17 as a model year rather than a
    # manufacture year; byte 17 of 0 or 0xFF is no year at all.
    if edid[17] not in (0, 0xFF):
        out["model_year"] = 1990 + edid[17]
    for off in (54, 72, 90, 108):
        d = edid[off:off + 18]
        if len(d) == 18 and d[3] == 0 and d[4] == 0xFC:
            out["monitor_name"] = d[5:18].decode("ascii", "replace") \
                .replace("\n", " ").strip() or None
    return out


def display_facts(root: Path) -> dict[str, Any]:
    connectors = []
    for p in glob_dirs(Path(root) / "sys" / "class" / "drm", "card*-*"):
        status = read_text(p / "status")
        if status is None:
            continue
        modes = [m.strip() for m in (read_text(p / "modes") or "").splitlines()
                 if m.strip()]
        connectors.append({
            "connector": p.name,
            "status": status,
            "enabled": read_text(p / "enabled"),
            "preferred_mode": modes[0] if modes else None,
            "mode_count": len(modes),
            "five_k_modes": [m for m in modes if m.startswith(FIVE_K)],
            "edid": edid_facts(read_bytes(p / "edid")),
        })
    return {"connectors": connectors}


def boot_hash(boot_id: str | None) -> str | None:
    """A one-way label for one boot. The raw boot_id is a UUID, which the
    collectors' Redactor treats as identity; its digest changes on every
    reboot and cannot be read back, so it is what the receipt carries."""
    if not boot_id:
        return None
    return hashlib.sha256(boot_id.strip().encode()).hexdigest()[:16]


def boot_facts(root: Path, now: float | None = None) -> dict[str, Any]:
    now = time.time() if now is None else now
    proc = Path(root) / "proc"
    first = (read_text(proc / "uptime") or "").split()
    uptime = float(first[0]) if first else None
    boot_utc = None
    if uptime is not None:
        boot_utc = dt.datetime.fromtimestamp(now - uptime, dt.UTC) \
            .replace(microsecond=0).isoformat()
    return {
        "boot_hash": boot_hash(
            read_text(proc / "sys" / "kernel" / "random" / "boot_id")),
        "uptime_s": round(uptime, 1) if uptime is not None else None,
        "kernel": read_text(proc / "sys" / "kernel" / "osrelease"),
        "boot_time_utc": boot_utc,
    }


def env_knobs(env: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ if env is None else env
    return {k: v for k, v in sorted(env.items()) if k.startswith(ENV_PREFIXES)}


def nax_knobs(env: dict[str, str]) -> dict[str, str]:
    """Env knobs that could switch NAX on: default-on means none was set."""
    return {k: v for k, v in env.items()
            if k.startswith(("MLX_OMARCHY_", "MLX_")) and "nax" in k.lower()}


def _notes(stdout: str) -> dict[str, str]:
    out = {}
    for line in stdout.splitlines():
        key, sep, value = line.partition(" ")
        if sep and key.isupper():
            out[key] = value.strip()
    return out


def _tail(text: str, n: int = 6) -> list[str]:
    return [l for l in text.splitlines() if l.strip()][-n:]


def run_provenance(python: str, timeout: int, cmd: list[str] | None = None
                   ) -> dict[str, Any]:
    cmd = cmd or [python, str(MLX_PROVENANCE)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"line": None, "rc": -1, "stderr_tail": [f"{type(exc).__name__}: {exc}"]}
    try:
        prov = json.loads(proc.stdout)
    except json.JSONDecodeError:
        prov = None
    if proc.returncode != 0 or not isinstance(prov, dict):
        return {"line": None, "rc": proc.returncode, "stderr_tail": _tail(proc.stderr)}
    return {"line": mlx_provenance.provenance_line(prov), "rc": 0, "stderr_tail": []}


def mlx_nax_facts(python: str, size: int, timeout: int, *,
                  child: str = MLX_NAX_CHILD,
                  provenance_cmd: list[str] | None = None,
                  env: dict[str, str] | None = None) -> dict[str, Any]:
    """Run the matmul child and map its dispatch trace to kernel names through
    the installed wheel's compute.h (one source: bench_nax_decode_prefill)."""
    env = dict(os.environ if env is None else env)
    env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"  # the tap; never an enablement knob
    env.setdefault("MLX_DISABLE_COMPILE", "1")
    synthetic = child is not MLX_NAX_CHILD or provenance_cmd is not None
    try:
        proc = subprocess.run([python, "-c", child, str(size)],
                              capture_output=True, text=True, env=env,
                              timeout=timeout, check=False)
        out, err, rc = proc.stdout, proc.stderr, proc.returncode
    except (OSError, subprocess.SubprocessError) as exc:
        out, err, rc = "", f"{type(exc).__name__}: {exc}\n", -1
    notes = _notes(out)
    header = naxbench.find_compute_header(notes.get("MLXPKG"))
    names = naxbench.parse_kernel_names(header) if header else []

    def kernel_name(kid: int) -> str:
        return names[kid] if 0 <= kid < len(names) else f"kernel#{kid}"

    counts: Counter[str] = Counter()
    for kid, n in naxbench.DISPATCH_RE.findall(err):
        counts[kernel_name(int(kid))] += int(n)
    kernel_counts = dict(sorted(counts.items()))
    nax_counts = {k: v for k, v in kernel_counts.items()
                  if naxbench.is_nax_kernel(k)}
    prov = run_provenance(python, timeout, provenance_cmd)
    return {
        "data_kind": "synthetic_self_test" if synthetic else "hardware",
        "rc": rc,
        "device": notes.get("DEV"),
        "mlx_version": notes.get("MLXVER"),
        "numerical_result": notes.get("SUM"),
        "matmul_size": size,
        "compute_header_found": bool(header),
        "kernel_counts": kernel_counts,
        "nax_kernel_counts": nax_counts,
        "nax_dispatches": sum(nax_counts.values()),
        "nax_env_knobs": nax_knobs(env),
        "provenance": prov["line"],
        "error_tail": _tail(err) if rc != 0 or not prov["line"] else [],
    }


# --- verdict from facts ------------------------------------------------------

def recompute_detected(devices: dict[str, Any]) -> dict[str, bool]:
    """The four detections from the facts alone; the receipt's own flags are
    never an input."""
    wifi = devices["wifi"]
    eth = devices["ethernet"]
    disp = devices["display"]
    mlx = devices["mlx_nax"]
    return {
        "wifi": wifi["phy_count"] > 0 and any(
            i["up"] and i["operstate"] == "up" for i in wifi["interfaces"]),
        "ethernet": any(
            i["driver"] and i["carrier"] == 1 and i["operstate"] == "up"
            and (i["speed_mbps"] or 0) >= MIN_LINK_MBPS
            for i in eth["interfaces"]),
        "display": any(c["status"] == "connected" and c["five_k_modes"]
                       for c in disp["connectors"]),
        "mlx_nax": bool(mlx["device"]) and REQUIRED_DEVICE in mlx["device"]
        and mlx["nax_dispatches"] > 0 and not mlx["nax_env_knobs"]
        and bool(mlx["provenance"]),
    }


def explain(devices: dict[str, Any]) -> dict[str, str]:
    """One human line per detection, for the CI log and the step summary."""
    wifi, eth = devices["wifi"], devices["ethernet"]
    disp, mlx = devices["display"], devices["mlx_nax"]
    live_wifi = [f"{i['name']}(driver={i['driver']},operstate={i['operstate']})"
                 for i in wifi["interfaces"]]
    live_eth = [f"{i['name']}:{i['speed_mbps']}Mb/s(driver={i['driver']},"
                f"carrier={i['carrier']},operstate={i['operstate']})"
                for i in eth["interfaces"]]
    conns = [f"{c['connector']}({c['status']},enabled={c['enabled']},"
             f"preferred={c['preferred_mode']},edid={c['edid']['manufacturer']}"
             f"/{c['edid']['monitor_name']})" for c in disp["connectors"]]
    return {
        "wifi": f"phys={wifi['phy_count']} interfaces={live_wifi or 'none'}",
        "ethernet": f"interfaces={live_eth or 'none'}",
        "display": f"connectors={conns or 'none'}",
        "mlx_nax": f"device={mlx['device']} nax_dispatches={mlx['nax_dispatches']} "
                   f"kernels={sorted(mlx['nax_kernel_counts'])} "
                   f"knobs={mlx['nax_env_knobs'] or 'none'} "
                   f"provenance={mlx['provenance'] or 'unreadable'}",
    }


def _structurally_valid(receipt: Any) -> list[str]:
    if not isinstance(receipt, dict):
        return ["malformed: receipt is not an object"]
    bad: list[str] = []
    if receipt.get("schema") != SCHEMA:
        bad.append(f"malformed: schema {receipt.get('schema')!r} is not {SCHEMA!r}")
    for key in ("host", "reboot", "boot", "devices", "detected"):
        if not isinstance(receipt.get(key), dict):
            bad.append(f"malformed: {key} is missing or not an object")
    if bad:
        return bad
    if receipt["reboot"].get("method") not in REBOOT_METHODS:
        bad.append(f"malformed: reboot method {receipt['reboot'].get('method')!r}")
    boot = receipt["boot"]
    if not isinstance(boot.get("boot_hash"), str) or not boot["boot_hash"]:
        bad.append("malformed: boot_hash is missing")
    if not isinstance(boot.get("uptime_s"), (int, float)):
        bad.append("malformed: uptime_s is missing")
    devices = receipt["devices"]
    if sorted(devices) != sorted(DEVICES):
        bad.append(f"malformed: devices {sorted(devices)} is not {sorted(DEVICES)}")
        return bad
    int_fields = {
        "wifi": [("phy_count", int)],
        "mlx_nax": [("nax_dispatches", int), ("matmul_size", int)],
    }
    for dev, fields in int_fields.items():
        for field, typ in fields:
            value = devices[dev].get(field)
            if not isinstance(value, typ) or isinstance(value, bool):
                bad.append(f"malformed: {dev}.{field} is not a number")
    for dev, key, required in (("wifi", "interfaces", ("name", "operstate", "up")),
                               ("ethernet", "interfaces",
                                ("name", "operstate", "carrier", "speed_mbps",
                                 "driver")),
                               ("display", "connectors",
                                ("connector", "status", "five_k_modes", "edid"))):
        items = devices[dev].get(key)
        if not isinstance(items, list):
            bad.append(f"malformed: {dev}.{key} is not a list")
            continue
        for item in items:
            if not isinstance(item, dict) or any(k not in item for k in required):
                bad.append(f"malformed: {dev}.{key} entry lacks {required}")
    if not isinstance(devices["mlx_nax"].get("nax_env_knobs"), dict):
        bad.append("malformed: mlx_nax.nax_env_knobs is not an object")
    if sorted(receipt["detected"]) != sorted(DEVICES):
        bad.append(f"malformed: detected {sorted(receipt['detected'])} "
                   f"is not {sorted(DEVICES)}")
    return bad


def privacy_findings(receipt: dict[str, Any], hostname: str | None = None,
                     username: str | None = None) -> list[str]:
    """Run the community collectors' Redactor over the receipt text. Any
    replacement it makes is host identity the receipt must not carry."""
    redactor = collect_common.Redactor(hostname=hostname, username=username)
    redactor.apply(json.dumps(receipt, indent=1, sort_keys=True))
    if redactor.counts:
        kinds = ", ".join(f"{k} x{n}" for k, n in sorted(redactor.counts.items()))
        return [f"identity: receipt text carries {kinds}"]
    return []


def check_receipt(receipt: Any, *, pre_reboot: dict[str, Any] | None = None,
                  max_uptime_s: int = DEFAULT_MAX_UPTIME_S,
                  allow_synthetic: bool = False, allow_stale_boot: bool = False,
                  hostname: str | None = None, username: str | None = None
                  ) -> list[str]:
    bad = _structurally_valid(receipt)
    if bad:
        return bad
    assert isinstance(receipt, dict)
    findings: list[str] = []
    if receipt.get("data_kind") != "hardware" and not allow_synthetic:
        findings.append(f"malformed: data_kind {receipt.get('data_kind')!r} "
                        "is not a hardware receipt")
    findings += privacy_findings(receipt, hostname, username)
    if findings:
        return findings

    method = receipt["reboot"]["method"]
    if receipt["reboot"].get("commanded_by_ci") != (method == "systemctl-reboot"):
        findings.append(f"malformed: reboot.commanded_by_ci disagrees with "
                        f"method {method!r}")
        return findings
    uptime = receipt["boot"]["uptime_s"]
    fresh = uptime <= max_uptime_s
    if method == "systemctl-reboot":
        if not pre_reboot or not pre_reboot.get("boot_hash"):
            findings.append("reboot: no pre-reboot boot hash to compare")
        elif pre_reboot.get("boot_hash") == receipt["boot"]["boot_hash"]:
            findings.append("reboot: boot hash unchanged since the reboot job")
        if not fresh:
            findings.append(f"reboot: uptime {uptime} s exceeds {max_uptime_s} s")
    elif method == "external":
        if not fresh:
            findings.append(f"reboot: uptime {uptime} s exceeds {max_uptime_s} s")
    elif not allow_stale_boot:
        findings.append("reboot: none commanded (measure-only receipt); "
                        "--allow-stale-boot accepts it")

    devices = receipt["devices"]
    truth = recompute_detected(devices)
    for dev in DEVICES:
        if receipt["detected"].get(dev) is not truth[dev]:
            findings.append(f"{dev}: detected={receipt['detected'].get(dev)} "
                            f"disagrees with its facts ({truth[dev]})")
        elif not truth[dev]:
            findings.append(f"{dev}: not detected")
    return findings


def exit_code(findings: list[str]) -> int:
    if not findings:
        return EXIT_OK
    heads = {f.split(":", 1)[0] for f in findings}
    if "malformed" in heads:
        return EXIT_MALFORMED
    if "identity" in heads:
        return EXIT_PRIVACY
    if "reboot" in heads:
        return EXIT_REBOOT_UNPROVEN
    return EXIT_NOT_DETECTED


# --- commands ----------------------------------------------------------------

def utc_now() -> str:
    return dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()


def source_commit(repo: Path = REPO_ROOT) -> str:
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=30,
                             check=False)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and COMMIT_RE.match(sha) else "unknown"


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n",
                    encoding="utf-8")


def command_probe(args: argparse.Namespace, *,
                  child: str = MLX_NAX_CHILD,
                  provenance_cmd: list[str] | None = None,
                  now: float | None = None) -> int:
    root = Path(args.root)
    deadline = time.monotonic() + args.settle_seconds
    while True:
        devices = {
            "wifi": wifi_facts(root),
            "ethernet": ethernet_facts(root),
            "display": display_facts(root),
        }
        sysfs_ok = all(recompute_detected({**devices, "mlx_nax": _MLX_ALWAYS_OK})[d]
                       for d in devices)
        if sysfs_ok or time.monotonic() >= deadline:
            break
        time.sleep(min(2, max(0.0, deadline - time.monotonic())))
    caps_sim_guard.refuse_if_simulated("m5_boot_check")
    devices["mlx_nax"] = mlx_nax_facts(
        args.mlx_python, args.nax_size, args.timeout,
        child=child, provenance_cmd=provenance_cmd)
    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "data_kind": devices["mlx_nax"]["data_kind"],
        "generated_at": utc_now(),
        "source_commit": source_commit(),
        "host": {
            "placeholder": args.host_placeholder,
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "env_knobs": env_knobs(),
        "reboot": {"method": args.reboot_method,
                   "commanded_by_ci": args.reboot_method == "systemctl-reboot"},
        "boot": boot_facts(root, now),
        "devices": devices,
    }
    receipt["detected"] = recompute_detected(devices)
    redactor = collect_common.Redactor(hostname=args.hostname or None)
    receipt = redactor.apply_value(receipt)
    if redactor.counts:
        print("[probe] redacted from the receipt: "
              + ", ".join(f"{k} x{n}" for k, n in sorted(redactor.counts.items())),
              file=sys.stderr)
    out = Path(args.out)
    write_json(out, receipt)
    lines = explain(receipt["devices"])
    boot = receipt["boot"]
    print(f"[boot] boot_hash={boot['boot_hash']} uptime_s={boot['uptime_s']} "
          f"kernel={boot['kernel']} method={receipt['reboot']['method']}")
    for dev in DEVICES:
        state = "detected" if receipt["detected"][dev] else "not detected"
        print(f"[{dev}] {state}: {lines[dev]}")
    print(f"[probe] receipt written: {out.name}")
    return EXIT_OK


_MLX_ALWAYS_OK: dict[str, Any] = {
    "device": REQUIRED_DEVICE, "nax_dispatches": 1,
    "nax_env_knobs": {}, "provenance": "x"}


def load_json(path: Path) -> tuple[Any, int]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, EXIT_MISSING
    except OSError as exc:
        print(f"cannot read receipt: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None, EXIT_MISSING
    try:
        return json.loads(text), EXIT_OK
    except json.JSONDecodeError as exc:
        print(f"malformed receipt: {exc}", file=sys.stderr)
        return None, EXIT_MALFORMED


def command_boot(args: argparse.Namespace) -> int:
    """The reboot job's half: label this boot so the gate can tell it apart
    from the one the verify job measures."""
    facts = boot_facts(Path(args.root))
    write_json(Path(args.out), facts)
    print(f"[boot] boot_hash={facts['boot_hash']} uptime_s={facts['uptime_s']} "
          f"kernel={facts['kernel']}")
    return EXIT_OK


def command_gate(args: argparse.Namespace) -> int:
    receipt, rc = load_json(Path(args.receipt))
    if receipt is None:
        return rc
    pre_reboot = None
    if args.pre_reboot:
        # Unreadable or not an object: the gate says the reboot is unproven
        # (5) when one was commanded, instead of dressing that as a file error.
        pre_reboot, _ = load_json(Path(args.pre_reboot))
        if not isinstance(pre_reboot, dict):
            print(f"pre-reboot artifact unusable: {args.pre_reboot}", file=sys.stderr)
            pre_reboot = None
    findings = check_receipt(
        receipt, pre_reboot=pre_reboot, max_uptime_s=args.max_uptime_seconds,
        allow_synthetic=args.allow_synthetic, allow_stale_boot=args.allow_stale_boot,
        hostname=args.hostname or None)
    valid = _structurally_valid(receipt) == []
    lines = explain(receipt["devices"]) if valid else {}
    for dev in DEVICES:
        if dev in lines:
            state = ("detected" if receipt["detected"].get(dev)
                     else "not detected")
            print(f"[{dev}] {state}: {lines[dev]}")
    if valid:
        boot = receipt["boot"]
        print(f"[boot] boot_hash={boot['boot_hash']} uptime_s={boot['uptime_s']} "
              f"method={receipt['reboot']['method']} "
              f"commanded_by_ci={receipt['reboot']['commanded_by_ci']}")
    for f in findings:
        print(f"[gate] {f}")
    if findings:
        code = exit_code(findings)
        print(f"[gate] FAIL (exit {code})")
        return code
    boot = receipt["boot"]
    if receipt["reboot"]["method"] == "systemctl-reboot":
        how = f"commanded by CI, boot hash changed, uptime {boot['uptime_s']} s"
    else:
        how = (f"external boot, uptime {boot['uptime_s']} s "
               "(not commanded by CI)")
    print(f"[gate] PASS: reboot proven ({how}); "
          + ", ".join(f"{d} detected" for d in DEVICES))
    return EXIT_OK


# --- self-test and negative controls ----------------------------------------

def _fixture_root(tmp: Path, *, wifi_up: bool = True, eth_link: int = 10000,
                  five_k: bool = True) -> Path:
    """A sysfs/procfs tree with every detection in its passing state unless
    a defect is planted."""
    root = tmp / "root"
    net = root / "sys/class/net"
    (root / "sys/class/ieee80211/phy0").mkdir(parents=True)
    drivers = root / "sys/bus/platform/drivers"
    (drivers / "brcmfmac").mkdir(parents=True)
    (drivers / "apple_eth").mkdir(parents=True)
    (net / "wlan0/device").mkdir(parents=True)
    (net / "wlan0/phy80211").symlink_to("../../ieee80211/phy0")
    (net / "wlan0/device/driver").symlink_to("../../../../../bus/platform/drivers/brcmfmac")
    (net / "wlan0/operstate").write_text(("up" if wifi_up else "down") + "\n")
    (net / "wlan0/flags").write_text("0x1003\n")
    (net / "wlan0/carrier").write_text(("1" if wifi_up else "0") + "\n")
    (net / "eth0/device").mkdir(parents=True)
    (net / "eth0/type").write_text(f"{ARPHRD_ETHER}\n")
    (net / "eth0/device/driver").symlink_to("../../../../../bus/platform/drivers/apple_eth")
    (net / "eth0/operstate").write_text(("up" if eth_link else "down") + "\n")
    (net / "eth0/carrier").write_text(("1" if eth_link else "0") + "\n")
    (net / "eth0/speed").write_text(f"{eth_link if eth_link else -1}\n")
    (net / "eth0/duplex").write_text("full\n")
    (net / "lo").mkdir()
    (net / "lo/type").write_text("772\n")  # loopback: never a wired candidate
    (net / "br0").mkdir()
    (net / "br0/type").write_text(f"{ARPHRD_ETHER}\n")  # virtual: no bound driver
    drm = root / "sys/class/drm"
    (drm / "card1-eDP-1").mkdir(parents=True)
    (drm / "card1-eDP-1/status").write_text("connected\n")
    (drm / "card1-eDP-1/enabled").write_text("enabled\n")
    (drm / "card1-eDP-1/modes").write_text("  3024x1964\n")
    (drm / "card1-DP-3").mkdir(parents=True)
    (drm / "card1-DP-3/status").write_text("connected\n")
    (drm / "card1-DP-3/enabled").write_text("enabled\n")
    modes = f"  {FIVE_K}\n  2560x1440\n" if five_k else "  2560x1440\n"
    (drm / "card1-DP-3/modes").write_text(modes)
    edid = bytearray(128)
    edid[0:8] = EDID_HEADER
    edid[8:10] = bytes([0x06, 0x10])  # (1<<10)|(16<<5)|16 spells APP
    edid[12:16] = b"SERL"  # serial bytes: must never reach the receipt
    edid[16], edid[17] = 10, 36
    edid[54 + 3:54 + 5] = b"\x00\xFC"
    edid[59:59 + 14] = b"StudioDisplay\x0a\x20"  # 13 chars, spec padding
    (drm / "card1-DP-3/edid").write_bytes(bytes(edid))
    proc = root / "proc"
    (proc / "sys/kernel/random").mkdir(parents=True)
    (proc / "sys/kernel/random/boot_id").write_text(
        "0f0e0d0c-0b0a-0908-0706-050403020100\n")
    (proc / "uptime").write_text("240.5 960.0\n")
    (proc / "sys/kernel/osrelease").write_text("7.3.0-k114c-ARCH-m5-3in1r2\n")
    return root


def _fixture_mlx(tmp: Path) -> tuple[Path, list[str]]:
    """The fake child's package (its compute.h names the trace ids) and a
    provenance command that prints a canned mlx wheel."""
    pkg = tmp / "site-packages/mlx"
    header = pkg / "include/mlx/backend/omarchy/compute.h"
    header.parent.mkdir(parents=True)
    header.write_text(FAKE_COMPUTE_H)
    prov = tmp / "fake_provenance.py"
    prov.write_text(
        "import json\n"
        "print(json.dumps({'dist': 'mlx', 'dist_version': '0.0.0-fake',\n"
        " 'mx_version': '0.0.0', 'verified': 'match', 'files': []}))\n")
    return pkg, [sys.executable, str(prov)]


def _probe_fixture(tmp: Path, *extra: str,
                   env: dict[str, str] | None = None, **fixture: Any
                   ) -> tuple[dict[str, Any], str]:
    """Run the real probe in-process over a fixture tree with the fake child.
    Returns the receipt and its path. `env` replaces the process environment
    for the run (the fake child reads FAKE_OUT from it)."""
    fake_pkg, prov_cmd = _fixture_mlx(tmp)
    out = Path(tmp) / "receipt.json"
    args = main_parser().parse_args([
        "probe", "--root", str(_fixture_root(tmp, **fixture)), "--out", str(out),
        "--settle-seconds", "0", "--mlx-python", sys.executable, *extra])
    old = dict(os.environ)
    os.environ.clear()
    os.environ.update({"FAKE_OUT": str(fake_pkg), **(env or {})})
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rc = command_probe(args, child=FAKE_MLX_CHILD, provenance_cmd=prov_cmd,
                               now=1_700_000_000.0)
    finally:
        os.environ.clear()
        os.environ.update(old)
    assert rc == EXIT_OK, rc
    return json.loads(out.read_text()), str(out)


def _gate_cli(receipt: str, *extra: str) -> int:
    proc = subprocess.run([sys.executable, __file__, "gate", "--receipt", receipt,
                           *extra], capture_output=True, text=True, check=False)
    return proc.returncode


def _rewrite(tmp: Path, name: str, obj: dict[str, Any], mutate) -> str:
    copy = json.loads(json.dumps(obj))
    mutate(copy)
    path = tmp / f"{name}.json"
    write_json(path, copy)
    return str(path)


_PRE_REBOOT = "0123456789abcdef"  # another boot's label; differs from the fixture's


def self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="m5-boot-selftest-") as tmp:
        tmp = Path(tmp)
        receipt, path = _probe_fixture(tmp, "--reboot-method", "systemctl-reboot")
        pre = tmp / "pre.json"
        write_json(pre, {"boot_hash": _PRE_REBOOT})
        disp = receipt["devices"]["display"]["connectors"]
        mlx = receipt["devices"]["mlx_nax"]
        five_k = [c for c in disp if c["connector"] == "card1-DP-3"][0]
        checks = [
            ("schema", receipt["schema"] == SCHEMA),
            ("data_kind synthetic", receipt["data_kind"] == "synthetic_self_test"),
            ("all four detected", all(receipt["detected"][d] for d in DEVICES)),
            ("wifi facts", receipt["devices"]["wifi"]["interfaces"][0]["driver"]
             == "brcmfmac"),
            ("ethernet 10G", receipt["devices"]["ethernet"]["interfaces"][0]
             ["speed_mbps"] == 10000),
            ("loopback and bridge excluded", len(receipt["devices"]["ethernet"]
             ["interfaces"]) == 1),
            ("5K connector", five_k["five_k_modes"] == [FIVE_K]),
            ("edid name, no serial", five_k["edid"]
             == {"manufacturer": "APP", "model_year": 2026,
                 "monitor_name": "StudioDisplay"}
             and "SERL" not in json.dumps(receipt)),
            ("nax counted through compute.h", mlx["nax_kernel_counts"]
             == {"MatmulF16Coopmat16Nax": 1} and mlx["nax_dispatches"] == 1
             and mlx["kernel_counts"] == {"Add": 2, "MatmulF16Coopmat16Nax": 1}),
            ("trace tap is not a nax knob", mlx["nax_env_knobs"] == {}),
            ("provenance recorded", (mlx["provenance"] or "")
             .startswith("provenance: mlx 0.0.0-fake")),
            ("no host identity", privacy_findings(receipt) == []),
            ("recompute ignores the flags", recompute_detected(receipt["devices"])
             == receipt["detected"]),
            ("gate passes a good receipt", _gate_cli(
                path, "--pre-reboot", str(pre), "--allow-synthetic") == EXIT_OK),
        ]
        failed = [name for name, ok in checks if not ok]
        for name, ok in checks:
            print(f"self-test: {'ok  ' if ok else 'FAIL'} {name}")
        print(f"self-test: {len(checks) - len(failed)}/{len(checks)} checks OK")
        return EXIT_OK if not failed else 1


def negative_controls() -> int:
    """Every planted defect, through the real gate CLI, must exit with its
    documented code. The synthetic flag is passed wherever the planted defect
    is not the synthetic-ness itself."""
    with tempfile.TemporaryDirectory(prefix="m5-boot-neg-") as tmp:
        tmp = Path(tmp)
        good, good_path = _probe_fixture(tmp, "--reboot-method", "systemctl-reboot")
        pre = tmp / "pre.json"
        write_json(pre, {"boot_hash": _PRE_REBOOT})
        same = tmp / "same.json"
        write_json(same, {"boot_hash": good["boot"]["boot_hash"]})
        s = ["--allow-synthetic", "--pre-reboot", str(pre)]
        host = socket.gethostname()
        (tmp / "none").mkdir()
        measure_only = _probe_fixture(tmp / "none", "--reboot-method", "none")[1]

        def set_flag(dev: str, value: bool):
            return lambda o: o["detected"].__setitem__(dev, value)

        def plant(name: str, mutate) -> str:
            return _rewrite(tmp, name, good, mutate)

        def _connector(o: dict[str, Any], name: str) -> dict[str, Any]:
            return next(c for c in o["devices"]["display"]["connectors"]
                        if c["connector"] == name)

        def variant(name: str, **fixture: Any) -> str:
            sub = tmp / name
            sub.mkdir()
            return _probe_fixture(sub, "--reboot-method", "systemctl-reboot",
                                  **fixture)[1]

        malformed = tmp / "malformed.json"
        malformed.write_text("{not json")
        cases: list[tuple[str, str, list[str], int]] = [
            ("missing receipt", str(tmp / "absent.json"), [], EXIT_MISSING),
            ("not json", str(malformed), [], EXIT_MALFORMED),
            ("wrong schema", plant("schema", lambda o: o.__setitem__("schema", "x")),
             [], EXIT_MALFORMED),
            ("synthetic refused", good_path, ["--pre-reboot", str(pre)],
             EXIT_MALFORMED),
            ("wifi down", variant("wifi_down", wifi_up=False), s, EXIT_NOT_DETECTED),
            ("ethernet no link", variant("eth_down", eth_link=0), s, EXIT_NOT_DETECTED),
            ("ethernet too slow", variant("eth_slow", eth_link=100),
             s, EXIT_NOT_DETECTED),
            ("display not 5K", variant("no5k", five_k=False), s, EXIT_NOT_DETECTED),
            ("display unplugged", plant("unplugged", lambda o: _connector(o, "card1-DP-3")
                                        .__setitem__("status", "disconnected")),
             s, EXIT_NOT_DETECTED),
            ("nax never dispatched", plant("nonax", lambda o: o["devices"]["mlx_nax"]
                                           .__setitem__("nax_dispatches", 0)), s,
             EXIT_NOT_DETECTED),
            ("nax flag set in env", plant("naxknob", lambda o: o["devices"]["mlx_nax"]
                                          ["nax_env_knobs"].__setitem__("MLX_OMARCHY_NAX", "1")),
             s, EXIT_NOT_DETECTED),
            ("no provenance", plant("noprov", lambda o: o["devices"]["mlx_nax"]
                                    .__setitem__("provenance", None)), s, EXIT_NOT_DETECTED),
            ("hand-edited wifi flag", plant("handwifi", set_flag("wifi", False)),
             s, EXIT_NOT_DETECTED),
            ("hand-edited nax flag", plant("handnax", lambda o: (
                o["devices"]["mlx_nax"].__setitem__("nax_dispatches", 0),
                o["detected"].__setitem__("mlx_nax", True))), s, EXIT_NOT_DETECTED),
            ("boot hash unchanged", good_path, ["--allow-synthetic", "--pre-reboot", str(same)],
             EXIT_REBOOT_UNPROVEN),
            ("no pre-reboot artifact", good_path, ["--allow-synthetic"],
             EXIT_REBOOT_UNPROVEN),
            ("uptime past bound", good_path, s + ["--max-uptime-seconds", "60"],
             EXIT_REBOOT_UNPROVEN),
            ("measure-only", measure_only, ["--allow-synthetic"],
             EXIT_REBOOT_UNPROVEN),
            ("hostname", plant("host", lambda o: o["host"].__setitem__(
                "note", f"see {host}")), s + ["--hostname", host], EXIT_PRIVACY),
            ("ipv4 address", plant("ip4", lambda o: o["devices"]["ethernet"]
                                   .__setitem__("peer", "192.0.2.1")), s,
             EXIT_PRIVACY),
            ("mac address", plant("mac", lambda o: o["devices"]["wifi"]
                                  .__setitem__("addr", "00:11:22:33:44:55")), s,
             EXIT_PRIVACY),
            ("serial shape", plant("serial", lambda o: o["host"]
                                   .__setitem__("serial", "C02XY9876543")), s,
             EXIT_PRIVACY),
            ("commanded_by_ci lies", plant("lie", lambda o: o["reboot"]
                                           .__setitem__("commanded_by_ci", False)), s,
             EXIT_MALFORMED),
        ]
        failed = []
        for name, path, extra, want in cases:
            got = _gate_cli(path, *extra)
            ok = got == want
            print(f"negative-control: {'ok  ' if ok else 'FAIL'} {name}: "
                  f"exit {got} (want {want})")
            if not ok:
                failed.append(name)
        print(f"negative-controls: {len(cases) - len(failed)}/{len(cases)} refused")
        return EXIT_OK if not failed else 1


def main_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--negative-controls", action="store_true")
    sub = ap.add_subparsers(dest="command")
    probe = sub.add_parser("probe", help="measure the live host and write a receipt")
    probe.add_argument("--root", default="/", help="sysfs/procfs root (tests)")
    probe.add_argument("--out", required=True)
    probe.add_argument("--settle-seconds", type=int, default=120,
                       help="wait for the three sysfs detections this long")
    probe.add_argument("--mlx-python", default="/usr/lib/omarchy-mlx/venv/bin/python")
    probe.add_argument("--nax-size", type=int, default=1024)
    probe.add_argument("--timeout", type=int, default=300)
    probe.add_argument("--reboot-method", choices=REBOOT_METHODS, default="none")
    # Underscore-joined: the Redactor's username and host-alias rules match
    # whole word tokens, and a CI runner's user is often `runner`.
    probe.add_argument("--host-placeholder", default="m5_max")
    probe.add_argument("--hostname", default=None,
                       help="host name to redact (default: this machine's)")
    boot = sub.add_parser("boot", help="label this boot (the reboot job)")
    boot.add_argument("--root", default="/")
    boot.add_argument("--out", required=True)
    gate = sub.add_parser("gate", help="judge a receipt")
    gate.add_argument("--receipt", required=True)
    gate.add_argument("--pre-reboot", default=None,
                      help="the reboot job's boot_id artifact")
    gate.add_argument("--max-uptime-seconds", type=int, default=DEFAULT_MAX_UPTIME_S)
    gate.add_argument("--allow-synthetic", action="store_true",
                      help="self-test only: accept a synthetic receipt")
    gate.add_argument("--allow-stale-boot", action="store_true",
                      help="accept a measure-only receipt (method none)")
    gate.add_argument("--hostname", default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = main_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    if args.negative_controls:
        return negative_controls()
    if args.command == "probe":
        return command_probe(args)
    if args.command == "boot":
        return command_boot(args)
    if args.command == "gate":
        return command_gate(args)
    main_parser().print_usage()
    return EXIT_MISSING


if __name__ == "__main__":
    sys.exit(main())
