"""Verify the packaged MLX in the very interpreter doing the timed work."""

import json
import platform
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[1] / "scripts"


def provenance(commit, bset):
    firmware = Path("/proc/device-tree/chosen/apple,firmware-version")
    model = next((f for f in bset["files"]["omarchy"] if f["id"] == "llama-model"), None)
    if model is None:
        raise ValueError("bench-3 is missing the pinned llama-model")
    return {
        "chip": "Apple M5 Max", "kernel": platform.release(), "maclab": commit,
        "firmware_dt_hex": firmware.read_bytes().hex() if firmware.is_file() else None,
        "model": model["version"], "model_sha256": model["sha256"],
        "reopened": False,
    }


def is_max(info):
    return (info.get("device_id") == 0x6050
            and re.fullmatch(r"Apple M5 Max(?: \(G17C[^)]*\))?", info.get("device_name", ""))
            and info.get("driver") in ("Borealis", "Honeykrisp")
            and info.get("icd_source") in ("packaged", "search"))


def check(mx):
    # Called by the isolated /usr/lib/omarchy-mlx Python, not the controller.
    import sys
    sys.path.insert(0, str(SCRIPTS))
    from ab_dispatch_census import make_dispatch_reader
    from mlx_provenance import require_match

    line = require_match()
    info = mx.device_info()
    if not mx.is_available(mx.gpu) or not is_max(info):
        raise SystemExit("expected the M5 Max Vulkan device")
    mx.set_default_device(mx.gpu)
    read = make_dispatch_reader()
    a = mx.ones((32, 32), dtype=mx.float16)
    before = read()
    if (a @ a)[0, 0].item() != 32 or read() <= before:
        raise SystemExit("GPU correctness or dispatch check failed")
    keys = ("device_name", "device_id", "driver", "driver_info", "driver_sha", "icd_source")
    print(json.dumps({"provenance": line, "vulkan": {k: info.get(k) for k in keys}}))
    return read


def matmul(lab, evidence):
    # Mac Lab's original admission test only knows packaged Honeykrisp. Keep
    # its exact timed program, but also support Aurora's system Borealis ICD.
    preamble = f"""
import json, sys, time
import mlx.core as mx
sys.path.insert(0, {str(HERE)!r})
from gpu import check
read = check(mx)
before = read()
"""
    timed = preamble + lab.MLX_TIME + '\nprint(json.dumps({"dispatches": read() - before}))'

    def run(ctx, metric):
        py = Path(ctx.host.path(lab.MLX_OMARCHY_PYTHON))
        if not py.is_file():
            raise lab.Reason("no_build")
        argv = ["env", "-i", "PATH=/usr/bin", f"HOME={ctx.work}", py, "-I", "-c"]
        sizes = [str(lab.MLX_SIZE), str(lab.MLX_WARMUP), str(lab.MLX_REPS)]
        result = ctx.run("mlx", [*argv, timed, *sizes], timeout=900)
        if result.code:
            raise lab.Reason("error")
        records = [json.loads(line) for line in result.out.splitlines() if line.startswith("{")]
        if len(records) != 3:
            raise lab.Reason("error", "expected MLX identity, timing and dispatch records")
        identity, score, trace = records
        evidence.update(identity, **trace)
        print(identity["provenance"], flush=True)
        if score["status"] != "ok" or trace["dispatches"] < lab.MLX_REPS:
            raise lab.Reason("fell_back")
        reopened = ctx.run("mlx reopen", [*argv, preamble], timeout=60)
        if reopened.code or lab.parse_mlx(reopened.out) != identity:
            raise lab.Reason("error", "Vulkan device did not reopen with the same build")
        evidence["reopened"] = True
        return lab.Value(round(score["tflops"], 3))

    return run
