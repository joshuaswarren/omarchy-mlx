#!/usr/bin/env python3
r"""Run one Qwen3.5 MoE or Qwen4-Exp decode across two GPUs.

Both workers need the same converted MLX checkpoint, this checkout, patched
mlx-lm and a verified GPU wheel. Use --devices for two Vulkan devices on one
host or --peer to launch over SSH. Use quiescent hosts excluded from serving.

  python scripts/bench_expert_sharding.py --model /models/qwen --plan
  python scripts/bench_expert_sharding.py --model /models/qwen --devices 0,1 \
    --split 128 --budget-gib 32 --peer-budget-gib 8 --page-peer \
    --prompt-ids 248044 --tokens 8 --out decode.json
  python scripts/bench_expert_sharding.py --model /models/qwen --peer PEER \
    --peer-root /src/omarchy-mlx --peer-python /venv/bin/python \
    --budget-gib 110 --peer-budget-gib 110 --prompt-ids 9707,11 --tokens 32 \
    --out decode.json
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omarchy_mlx.expert_sharding import (
    Checkpoint,
    ExpertPeer,
    read_message,
    send_message,
    serve_banks,
    vram_array,
)
from scripts import caps_sim_guard, mlx_provenance


def _node_id(challenge):
    # Reject an SSH alias pointing back to this host without publishing host IDs.
    boot = Path("/proc/sys/kernel/random/boot_id")
    identity = boot.read_bytes() if boot.exists() else os.uname().nodename.encode()
    return hashlib.sha256(challenge.encode() + identity).hexdigest()


def _sample(device):
    """Sample optional Linux counters outside the timed loop. Never invent a zero."""
    root = Path("/sys/class/thermal")
    sensors = root.glob("thermal_zone*/temp")
    state = {"time_ns": time.time_ns()}
    if bus := device.get("pci_bus"):
        root = Path("/sys/bus/pci/devices") / bus
        sensors = root.glob("hwmon/hwmon*/temp*_input")
        try:
            state["vram_used_bytes"] = int((root / "mem_info_vram_used").read_text())
        except (OSError, ValueError):
            pass
    temps = []
    for path in sensors:
        try:
            temps.append(int(path.read_text()))
        except (OSError, ValueError):
            continue
    state["max_sensor_millicelsius"] = max(temps, default=None)
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                state["host_available_bytes"] = int(line.split()[1]) * 1024
    except OSError:
        pass
    return state


def _firmware_digest(info):
    if bus := info.get("pci_bus"):
        path = Path("/sys/bus/pci/devices") / bus / "vbios_version"
    else:
        path = Path("/sys/firmware/devicetree/base/chosen/apple,firmware-version")
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _device(index=0):
    import mlx.core as mx

    if mx.default_device() != mx.gpu:
        raise RuntimeError("expert decode requires a GPU on each node")
    prov = mlx_provenance.prepare_probe(mx)
    if prov["verified"] != "match":
        raise RuntimeError("unverified MLX binary: " + str(prov["mismatch"]))
    if index >= mx.device_count(mx.gpu):
        raise ValueError("GPU index outside supported device inventory")
    # device() remaps index zero for execution but capability_report() does
    # not. Query the explicit physical index, not mx.default_device().
    info = mx.device_info(mx.Device(mx.gpu, index))
    if info.get("simulated") or "diag." in mx.__version__:
        raise RuntimeError("diagnostic or simulated device cannot issue a receipt")
    native = sys.platform == "darwin" and os.uname().machine == "arm64"
    unified = native or info.get("architecture") in ("honeykrisp", "borealis")
    capacity = info.get("memory_size" if unified else "device_local_memory")
    if not capacity or (not unified and not sys.platform.startswith("linux")):
        raise RuntimeError("GPU has no verified device-local memory capacity")
    if not unified:
        # ReBAR also reports unified_memory=1. Never count a mapped host
        # tensor as VRAM on a discrete GPU, even when its BAR is visible.
        os.environ["MLX_OMARCHY_VRAM_WEIGHTS"] = "/proc/self/fd"
        os.environ["MLX_OMARCHY_VRAM_WEIGHTS_LOG"] = "1"
    return {
        "device": info["device_name"],
        "index": index,
        "placement": "unified" if unified else "device-local",
        "memory_bytes": capacity,
        "pci_bus": info.get("pci_bus"),
        "kernel": os.uname().release,
        "driver": info.get("driver_info"),
        "driver_sha": info.get("driver_sha"),
        "firmware_version_sha256": _firmware_digest(info),
        "provenance": mlx_provenance.provenance_line(prov),
    }


def _reopen(index):
    """Called only by the clean supervisor after its GPU process has exited."""
    device = _device(index)
    import mlx.core as mx

    counter = _dispatch_reader()
    start = counter() if counter else None
    check = mx.sum(mx.arange(8)).item()
    mx.synchronize()
    if check != 28 or (counter and counter() <= start):
        raise RuntimeError("device reopen compute failed")
    return dict(device, sum_0_to_7=check, state=_sample(device))


def _confirm_reopen(device, probe):
    keys = ("index", "device", "placement", "pci_bus", "driver", "provenance")
    if any(device[k] != probe[k] for k in keys) or probe["sum_0_to_7"] != 28:
        raise RuntimeError("device reopen identity or result changed")
    device["reopen"] = {"sum_0_to_7": probe["sum_0_to_7"], "state": probe["state"]}


def _weight_budget(args, device):
    budget = min(args.budget_gib << 30, device["memory_bytes"] - (4 << 30))
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        available = next(
            int(line.split()[1]) * 1024
            for line in meminfo.read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        # Leave room for the largest staging read, KV cache and the OS.
        if device["placement"] == "unified":
            budget = min(budget, available - (4 << 30))
        elif available < (4 << 30):
            raise MemoryError("insufficient host memory for upload staging")
        if bus := device.get("pci_bus"):
            root = Path("/sys/bus/pci/devices") / bus
            used = root / "mem_info_vram_used"
            if used.is_file():
                device["vram_used_before"] = int(used.read_text())
                budget = min(
                    budget,
                    device["memory_bytes"] - device["vram_used_before"] - (4 << 30),
                )
    return budget


def _residency(plan, rank, banks, paged=False):
    """Inspect evaluated switch parameters before installing the routing wrapper."""
    import mlx.core as mx

    first, last = (plan.split, plan.experts) if rank else (0, plan.split)
    payload = 0
    if not paged:
        if len(banks) != len(plan.moe_layers):
            raise RuntimeError("missing expert layer")
        projections = (
            ("w1", "w2") if plan.mistral else ("gate_proj", "up_proj", "down_proj")
        )
        for bank in banks:
            for proj in projections:
                for value in getattr(bank, proj).parameters().values():
                    if value.shape[0] != last - first:
                        raise RuntimeError("resident expert range mismatch")
                    payload += value.nbytes
        if payload != plan.expert_bytes[rank]:
            raise RuntimeError("resident expert bytes disagree with checkpoint")
    return {
        "expert_range": [first, last],
        "expert_rows": (last - first) * len(plan.moe_layers),
        "resident_expert_bytes": payload,
        "expert_storage": "paged" if paged else "resident",
        "active_bytes_after_load": mx.get_active_memory(),
    }


def _physical_id(device):
    # An Apple SoC has a single integrated GPU not enumerated on PCI.
    # Card names and enumeration indices can alias across ICDs.
    if device["placement"] == "unified":
        return "integrated"
    return device.get("pci_bus")


def _worker(args, plan, device, budget):
    reader, writer = sys.stdin.buffer, sys.stdout.buffer
    challenge = read_message(reader)
    send_message(writer, [plan.identity, _node_id(challenge), _physical_id(device)])
    if read_message(reader) != "load":
        raise ValueError("expected load command")
    banks, digest = plan.load_peer(budget, args.page_peer, hash_all=False)
    if not args.page_peer:
        banks = [banks[layer] for layer in plan.moe_layers]
    device.update(_residency(plan, 1, banks, args.page_peer))
    device["after_load"] = _sample(device)
    if digest is not None:
        device["resident_weights_sha256"] = digest
    send_message(writer, device)
    serve_banks(plan, banks, reader, writer, _dispatch_reader())


def _handshake(plan, reader, writer, local_device=None):
    challenge = os.urandom(16).hex()
    send_message(writer, challenge)
    identity, node, physical = read_message(reader)
    if identity != plan.identity:
        raise ValueError("peer checkpoint layout, configuration or split differs")
    if local_device is not None:
        local_id = _physical_id(local_device)
        if node != _node_id(challenge) or not physical or not local_id or physical == local_id:
            raise ValueError("local workers must select different physical GPUs")
    elif node == _node_id(challenge):
        raise ValueError("expert peer must be on a different node")
    send_message(writer, "load")


def _dispatch_reader():
    if sys.platform == "darwin":
        return None
    from scripts.ab_dispatch_census import make_dispatch_reader

    return make_dispatch_reader()


def decode(model, peer, prompt, warmup, tokens, dispatch_count=None):
    """Synchronize every greedy decision. Exclude prompt, first token and warmup."""
    import mlx.core as mx

    cache = model.make_cache()

    def step(token):
        logits = model(mx.array([[token]], dtype=mx.int32), cache=cache)
        row = logits[0, -1]
        token = mx.argmax(row)
        if not mx.isfinite(row[token]).item():
            raise RuntimeError("non-finite greedy logit")
        return token.item()

    start = time.perf_counter_ns()
    for token in prompt:
        current = step(token)
    first_ns = time.perf_counter_ns() - start
    for _ in range(warmup):
        current = step(current)
    mx.synchronize()
    peer.begin_decode()
    before = peer.routes.copy()
    initial_dispatches = dispatch_count() if dispatch_count else None
    generated = []
    start = time.perf_counter_ns()
    for _ in range(tokens):
        current = step(current)
        generated.append(current)
    mx.synchronize()
    elapsed = time.perf_counter_ns() - start
    routes = [total - prior for total, prior in zip(peer.routes, before)]
    if min(routes) <= 0 or sum(routes) != tokens * len(peer.plan.moe_layers) * peer.plan.top_k:
        raise RuntimeError("timed decode did not exercise both expert shards correctly")
    return {
        "prompt_tokens": len(prompt),
        "prefill_first_token_ns": first_ns,
        "warmup_tokens": warmup,
        "decode_tokens": tokens,
        "decode_ns": elapsed,
        "decode_tok_s": tokens * 1e9 / elapsed,
        "decode_routes": routes,
        "driver_dispatches": dispatch_count() - initial_dispatches if dispatch_count else None,
        "decode_ids": generated,
    }


def _driver(args, plan, device, budget, lock):
    import mlx.core as mx

    command = [
        sys.executable if args.devices else args.peer_python,
        str(
            Path(__file__).resolve()
            if args.devices
            else args.peer_root / "scripts" / Path(__file__).name
        ),
        "--worker",
        "--model",
        str(args.peer_model or args.model),
        "--split",
        str(plan.split),
        "--budget-gib",
        str(args.peer_budget_gib),
        "--timeout",
        str(args.timeout),
    ]
    if args.page_peer:
        command.append("--page-peer")
    inherited = ()
    env = os.environ.copy()
    if args.devices:
        inherited = (lock.fileno(),)
        command.extend(["--lock-fd", str(lock.fileno()), "--device", str(args.devices[1])])
        if args.peer_icd:
            path = str(args.peer_icd.resolve(strict=True))
            env.update(
                VK_DRIVER_FILES=path,
                VK_ICD_FILENAMES=path,
                MLX_OMARCHY_FOREIGN_ICD=path,
                MLX_OMARCHY_ALLOW_NON_APPLE="1",
            )
    else:
        command = [
            "ssh",
            "-T",
            "-oBatchMode=yes",
            "-oConnectTimeout=8",
            "--",
            args.peer,
            shlex.join(command),
        ]
    start = time.perf_counter_ns()
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        pass_fds=inherited,
        env=env,
    ) as proc:
        try:
            _handshake(plan, proc.stdout, proc.stdin, device if args.devices else None)
            model, digest = plan.load(0, budget)
            device.update(
                _residency(
                    plan,
                    0,
                    [
                        layer.mlp.switch_mlp
                        for layer in model.layers
                        if hasattr(layer.mlp, "switch_mlp")
                    ],
                )
            )
            device["after_load"] = _sample(device)
            remote = read_message(proc.stdout)
            peer = ExpertPeer(plan, proc.stdout, proc.stdin)
            peer.install(model)
            load_ns = time.perf_counter_ns() - start
            result = decode(
                model,
                peer,
                args.prompt_ids,
                args.warmup,
                args.tokens,
                _dispatch_reader(),
            )
            device["after_decode"] = _sample(device)
            remote.update(peer.finish())
            _confirm_reopen(remote, read_message(proc.stdout))
            if proc.wait(timeout=15) != 0:
                raise RuntimeError("peer failed after decode")
        finally:
            if proc.poll() is None:
                proc.kill()
    local = dict(
        device,
        resident_weights_sha256=digest,
        peak_bytes=mx.get_peak_memory(),
        routes=peer.routes[0],
    )
    local["decode_vk_dispatches"] = result.pop("driver_dispatches")
    if plan.ngrams:
        local["selected_ngram_sha256"] = plan.ngram_digest.hexdigest()
    nodes = [local, remote]
    for node in nodes:
        if node["expert_storage"] == "paged" and not (
            0 < node["peak_paged_expert_bytes"] <= node["weight_budget_bytes"]
        ):
            raise RuntimeError("invalid paged expert residency")
        if node["decode_vk_dispatches"] is not None and node["decode_vk_dispatches"] <= 0:
            raise RuntimeError("no Vulkan compute dispatches during decode")
        if not 0 < node["peak_bytes"] <= node["memory_bytes"]:
            raise RuntimeError("invalid MLX peak or device memory budget exceeded")
        node["completed_without_oom"] = True
    return dict(
        result,
        load_ns=load_ns,
        devices=nodes,
        prompt_ids=args.prompt_ids,
        transport="pipe" if args.devices else "ssh",
        expert_pool_exceeds_largest_device=sum(plan.expert_bytes)
        > max(node["memory_bytes"] for node in nodes),
    )


def _reproducer(args, split):
    # Always reconstruct from parsed numeric options and placeholders. Do not
    # copy paths, peer aliases or shell arguments into a shareable receipt.
    command = ["python", "scripts/bench_expert_sharding.py", "--model", "CHECKPOINT"]
    if args.devices:
        command += ["--devices", ",".join(map(str, args.devices))]
        if args.peer_icd:
            command += ["--peer-icd", "PEER_ICD"]
    else:
        command += [
            "--peer",
            "PEER",
            "--peer-root",
            "PEER_ROOT",
            "--peer-python",
            "PYTHON",
        ]
        if args.peer_model:
            command += ["--peer-model", "PEER_CHECKPOINT"]
    if args.page_peer:
        command.append("--page-peer")
    command += [
        "--split",
        str(split),
        "--budget-gib",
        str(args.budget_gib),
        "--peer-budget-gib",
        str(args.peer_budget_gib),
        "--prompt-ids",
        ",".join(map(str, args.prompt_ids)),
        "--warmup",
        str(args.warmup),
        "--tokens",
        str(args.tokens),
        "--timeout",
        str(args.timeout),
        "--out",
        "RECEIPT.json",
    ]
    return shlex.join(command)


def _supervise(args, lock):
    # The supervisor never imports MLX before its child exits. The worker's
    # pipes pass through untouched until it finishes its last response.
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        *sys.argv[1:],
        "--execute-rank",
    ]
    if args.lock_fd is None:
        command += ["--lock-fd", str(lock.fileno())]
    run = subprocess.run(
        command,
        check=True,
        timeout=args.timeout,
        pass_fds=(lock.fileno(),),
        stdout=None if args.worker else subprocess.PIPE,
    )
    probe = _reopen(args.device)
    if args.worker:
        send_message(sys.stdout.buffer, probe)
        return
    summary = json.loads(run.stdout)
    _confirm_reopen(summary["devices"][0], probe)
    summary["command"] = _reproducer(args, summary["split"])
    summary["source_commit"] = mlx_provenance.harness_commit()
    summary["thermal_procedure"] = (
        "Max reported SoC thermal zone or GPU hwmon temperature before/after load and "
        "after device reopen; null if unavailable. Warmup excluded from timed decode."
    )
    with args.out.open("x") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--plan", action="store_true", help="inspect headers only; no weights or peer"
    )
    parser.add_argument(
        "--split", type=int, help="first expert ID owned by the peer (default: half)"
    )
    launch = parser.add_mutually_exclusive_group()
    launch.add_argument("--peer", help="SSH alias for the expert-only host")
    launch.add_argument(
        "--devices",
        type=lambda s: [int(i) for i in s.split(",")],
        help="driver,peer Vulkan device indices on one host",
    )
    parser.add_argument(
        "--peer-icd", type=Path, help="use a separate Vulkan ICD for the local peer"
    )
    parser.add_argument("--device", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--peer-root", type=Path, help="repository path on the peer")
    parser.add_argument("--peer-python", default="python3")
    parser.add_argument("--peer-model", type=Path, help="checkpoint path if different on the peer")
    parser.add_argument(
        "--budget-gib",
        type=int,
        help="local weight budget, excluding cache and scratch",
    )
    parser.add_argument("--peer-budget-gib", type=int, help="peer weight budget")
    parser.add_argument(
        "--page-peer",
        action="store_true",
        help="load peer rows on demand, including file reads in decode time",
    )
    parser.add_argument("--prompt-ids", type=lambda s: [int(t) for t in s.split(",")])
    parser.add_argument("--tokens", type=int, default=32, help="timed decode steps after warmup")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--timeout", type=int, default=900, help="wall-clock timeout per node (seconds)"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--execute-rank", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.timeout <= 0 or args.tokens <= 0 or args.warmup < 0:
        parser.error("timeout and tokens must be positive, warmup nonnegative")
    if args.devices:
        if len(args.devices) != 2 or min(args.devices) < 0 or args.worker:
            parser.error("--devices requires two nonnegative GPU indices")
        if not args.peer_icd and args.devices[0] == args.devices[1]:
            parser.error("--devices must select different GPUs")
        args.device = args.devices[0]
    if args.peer_icd and not args.devices:
        parser.error("--peer-icd requires --devices")
    if not args.plan:
        caps_sim_guard.refuse_if_simulated("bench_expert_sharding")
        if args.device < 0 or (args.execute_rank and args.lock_fd is None):
            parser.error("invalid device or missing rank lock")
        os.environ["MLX_OMARCHY_DEVICE_INDEX"] = str(args.device)
    signal.alarm(args.timeout)
    if not args.plan and not args.execute_rank:
        with _gpu_lock(args.lock_fd) as lock:
            _supervise(args, lock)
        return
    plan = Checkpoint(args.model, args.split)
    working_set = plan.working_set(args.page_peer)
    summary = {
        "model_type": plan.config["model_type"],
        "manifest_sha256": plan.identity,
        "weight_bytes": plan.sizes,
        "working_set_weight_bytes": working_set,
        "expert_bytes": plan.expert_bytes,
        "file_backed_ngram_bytes": plan.ngram_bytes,
        "page_peer": args.page_peer,
        "text_parameters": plan.parameters,
        "split": plan.split,
        "experts": plan.experts,
        "layers": plan.layers,
        "moe_layers": plan.moe_layers,
        "top_k": plan.top_k,
        "width": plan.width,
        "bits": plan.config.get("quantization", {}).get("bits"),
    }
    if args.plan:
        print(json.dumps(summary))
        return
    if not args.budget_gib or args.budget_gib <= 0:
        parser.error("specify a positive --budget-gib")
    if not args.worker:
        if not (
            (args.devices or (args.peer and args.peer_root))
            and args.peer_budget_gib
            and args.peer_budget_gib > 0
            and args.prompt_ids
            and args.out
        ):
            parser.error(
                "specify --devices or --peer with --peer-root, plus both budgets, --prompt-ids and --out"
            )
        if args.out.exists() or not args.out.parent.is_dir():
            parser.error("--out must be a new file in an existing directory")
        if any(not 0 <= t < plan.config["text_config"]["vocab_size"] for t in args.prompt_ids):
            parser.error("prompt ID outside vocabulary")
        if working_set[1] > args.peer_budget_gib << 30 or working_set[0] > args.budget_gib << 30:
            parser.error("shard exceeds weight budget; inspect --plan or adjust --split")
    with _gpu_lock(args.lock_fd) as lock:
        device = _device(args.device)
        device["before_load"] = _sample(device)
        if device["placement"] == "device-local":
            plan.materialize = vram_array
        # Both sides must pass admission before the handshake permits any reads.
        budget = _weight_budget(args, device)
        device["weight_budget_bytes"] = budget
        required = working_set[int(args.worker)]
        if required > budget:
            parser.error(f"need {required} weight bytes; local budget after reserve is {budget}")
        if args.worker:
            _worker(args, plan, device, budget)
            return
        summary.update(_driver(args, plan, device, budget, lock))
    print(json.dumps(summary))


@contextmanager
def _gpu_lock(fd):
    path = "/tmp/m1-gpu.lock"
    if fd is not None and not os.path.samefile(fd, path):
        raise ValueError("inherited descriptor is not the GPU lock")
    with open(fd if fd is not None else path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield lock


if __name__ == "__main__":
    main()
