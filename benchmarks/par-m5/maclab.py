"""Load Mac Lab and its content-addressed Omarchy inputs without installing packages."""

import hashlib
import json
import tempfile
import types
import urllib.request
from decimal import Decimal
from pathlib import Path

from parity_gate import unique_keys

# The bench-3 set is byte-identical to themartiano/omarchy-maclab@d868832.
# Use the upstream runner with the MotionMark start and fast CoreMark fixes.
COMMIT = "a4dad465fb9ff4572f5d8586186ed2598dfa86dd"
BASE = f"https://raw.githubusercontent.com/omacom/omarchy-maclab/{COMMIT}/internal/agent/tests/bench"
RUNNER = "95d81ee056bf244d9b1912454574bffd77224969f55e707db91720e4fd16bc6d"
BENCH3 = ("sets/bench-3.json", "b9dd3a1e516bb4e1d60f21c24d5dcc4cce12a042332f81442005e277aa804f21", 25973)
BENCH4 = ("sets/bench-4.json", "7beba43b91374fd04239ec2b9229ae7cfc1e7ffddaea0963482506f8226d53dd", 26796)


def fetch(cache, offline, name, url, digest, size):
    target = cache / digest
    if target.exists():
        with target.open("rb") as stream:
            if target.stat().st_size == size and hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                return target
        # Online, replace a corrupt entry only after the new bytes verify.
        # Never unlink a concurrent repair or modify an offline cache.
        if offline:
            raise ValueError(f"corrupt cache entry for {name}: {digest}")
    if offline:
        raise ValueError(f"offline: missing {name} ({digest})")

    cache.mkdir(mode=0o700, exist_ok=True, parents=True)
    # The quantized model is nearly 2 GB. Stream it and never publish a
    # partially downloaded file, even if another process shares this cache.
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as output:
        tmp = Path(output.name)
        try:
            sha = hashlib.sha256()
            request = urllib.request.Request(url, headers={"User-Agent": "omarchy-mlx/par-m5 (Mac Lab bench-3)"})
            with urllib.request.urlopen(request, timeout=60) as response:
                while block := response.read(1024 * 1024):
                    if output.tell() + len(block) > size:
                        raise ValueError(f"oversized download for {name}")
                    sha.update(block)
                    output.write(block)
            if output.tell() != size or sha.hexdigest() != digest:
                raise ValueError(f"incorrect size or SHA-256 for {name}")
            output.flush()
            tmp.replace(target)
        except OSError as exc:
            raise OSError(f"could not cache {name}: {exc}") from exc
        finally:
            tmp.unlink(missing_ok=True)
    return target


def load(cache, offline, manifest=BENCH3):
    def source(path, digest, size):
        data = fetch(cache, offline, path, f"{BASE}/{path}", digest, size).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{path} changed after verification")
        return data

    bset = json.loads(source(*manifest))
    return runner(source("bench.py", RUNNER, 68571)), bset


def runner(code):
    if hashlib.sha256(code).hexdigest() != RUNNER:
        raise ValueError("wrong Mac Lab bench.py")
    # Compile only the verified bytes, never a neighboring .pyc from disk.
    lab = types.ModuleType("maclab_bench")
    exec(compile(code, "maclab/bench.py", "exec"), lab.__dict__)  # noqa: S102 - SHA-256 pinned above
    return lab


def prepare(cache, bset, metrics, offline):
    files = {f["id"]: f for f in bset["files"]["omarchy"]}
    for name in sorted({name for m in metrics for name in m["omarchy"]["files"]}):
        f = files[name]
        fetch(cache, offline, name, f["url"], f["sha256"], f["size"])


def check_conditions(c, side):
    busy = c["cpu_busy_percent"]
    if (
        c.get("refused")
        or c["on_ac"] is not True
        or type(busy) not in (Decimal, int, float)
        or not 0 <= busy <= 5
        or c["backlight_percent"] != 50
        or (side == "macos" and c["low_power_mode"] is not False)
        or (side == "omarchy" and c["power_profile"] != "balanced")
    ):
        raise ValueError(f"invalid {side} benchmark conditions")


def read_json(path):
    with path.open() as stream:
        return json.load(
            stream,
            parse_float=Decimal,
            parse_int=Decimal,
            object_pairs_hook=unique_keys,
        )
