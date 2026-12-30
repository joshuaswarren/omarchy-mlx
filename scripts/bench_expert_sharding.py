#!/usr/bin/env python3
r"""Run batch-one Qwen3.5 MoE greedy decode on two unified-memory GPUs.

Use --plan first. Both machines need the same converted MLX checkpoint (a
shared read-only mount works), this checkout, mlx-lm and a verified GPU wheel.
The driver connects to an SSH alias; no public listener or shared GPU address
space is required. Run only on quiescent hosts excluded from serving traffic.

  python scripts/bench_expert_sharding.py --model /models/qwen --plan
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
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omarchy_mlx.expert_sharding import (
    Checkpoint,
    ExpertPeer,
    read_message,
    send_message,
    serve_banks,
)
from scripts import caps_sim_guard, mlx_provenance


def _node_id(challenge):
    # Reject an SSH alias pointing back to this host without publishing host IDs.
    boot = Path("/proc/sys/kernel/random/boot_id")
    identity = boot.read_bytes() if boot.exists() else os.uname().nodename.encode()
    return hashlib.sha256(challenge.encode() + identity).hexdigest()


def _device():
    import mlx.core as mx

    if mx.default_device() != mx.gpu:
        raise RuntimeError("expert decode requires a GPU on each node")
    prov = mlx_provenance.prepare_probe(mx)
    if prov["verified"] != "match":
        raise RuntimeError("unverified MLX binary: " + str(prov["mismatch"]))
    info = mx.device_info()
    if not info.get("unified_memory", sys.platform == "darwin" and os.uname().machine == "arm64"):
        raise RuntimeError("expert decode requires unified memory on each node")
    return {
        "device": info["device_name"],
        "memory_bytes": info.get("memory_size"),
        "kernel": os.uname().release,
        "driver": info.get("driver_info"),
        "provenance": mlx_provenance.provenance_line(prov),
    }


def _weight_budget(args, device):
    budget = args.budget_gib << 30
    if device["memory_bytes"]:
        budget = min(budget, device["memory_bytes"] - (4 << 30))
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        available = next(
            int(line.split()[1]) * 1024
            for line in meminfo.read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        # Leave room for the largest staging read, KV cache and the OS.
        budget = min(budget, available - (4 << 30))
    return budget


def _worker(args, plan, device, budget):
    reader, writer = sys.stdin.buffer, sys.stdout.buffer
    challenge = read_message(reader)
    send_message(writer, [plan.identity, _node_id(challenge)])
    if read_message(reader) != "load":
        raise ValueError("expected load command")
    banks, digest = plan.load_peer(budget, args.page_peer)
    send_message(writer, dict(device, weights_sha256=digest))
    serve_banks(plan, banks, reader, writer)


def _handshake(plan, reader, writer):
    challenge = os.urandom(16).hex()
    send_message(writer, challenge)
    identity, node = read_message(reader)
    if identity != plan.identity:
        raise ValueError("peer checkpoint layout, configuration or split differs")
    if node == _node_id(challenge):
        raise ValueError("expert peer must be on a different node")
    send_message(writer, "load")


def decode(model, peer, prompt, warmup, tokens):
    """Synchronize every greedy decision. Exclude prompt, first token and warmup."""
    import mlx.core as mx

    cache = model.make_cache()

    def step(token):
        logits = model(mx.array([[token]], dtype=mx.int32), cache=cache)
        return mx.argmax(logits[0, -1]).item()

    start = time.perf_counter_ns()
    for token in prompt:
        current = step(token)
    first_ns = time.perf_counter_ns() - start
    for _ in range(warmup):
        current = step(current)
    mx.synchronize()
    before = peer.routes.copy()
    generated = []
    start = time.perf_counter_ns()
    for _ in range(tokens):
        current = step(current)
        generated.append(current)
    mx.synchronize()
    elapsed = time.perf_counter_ns() - start
    routes = [total - prior for total, prior in zip(peer.routes, before)]
    if min(routes) <= 0 or sum(routes) != tokens * peer.plan.layers * peer.plan.top_k:
        raise RuntimeError("timed decode did not exercise both expert shards correctly")
    return {
        "prompt_tokens": len(prompt),
        "prefill_first_token_ns": first_ns,
        "warmup_tokens": warmup,
        "decode_tokens": tokens,
        "decode_ns": elapsed,
        "decode_tok_s": tokens * 1e9 / elapsed,
        "decode_routes": routes,
        "decode_ids": generated,
    }


def _driver(args, plan, device, budget):
    import mlx.core as mx

    command = [
        args.peer_python,
        str(args.peer_root / "scripts" / Path(__file__).name),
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
    ssh = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=8", "--", args.peer, shlex.join(command)]
    start = time.perf_counter_ns()
    with subprocess.Popen(ssh, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            _handshake(plan, proc.stdout, proc.stdin)
            model, digest = plan.load(0, budget)
            remote = read_message(proc.stdout)
            peer = ExpertPeer(plan, proc.stdout, proc.stdin)
            peer.install(model)
            load_ns = time.perf_counter_ns() - start
            result = decode(model, peer, args.prompt_ids, args.warmup, args.tokens)
            remote.update(peer.finish())
            if proc.wait(timeout=15) != 0:
                raise RuntimeError("peer failed after decode")
        finally:
            if proc.poll() is None:
                proc.kill()
    local = dict(device, weights_sha256=digest, peak_bytes=mx.get_peak_memory(), routes=peer.routes[0])
    return dict(result, load_ns=load_ns, nodes=[local, remote], prompt_ids=args.prompt_ids)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--plan", action="store_true", help="inspect headers only; no weights or peer")
    parser.add_argument("--split", type=int, help="first expert ID owned by the peer (default: half)")
    parser.add_argument("--peer", help="SSH alias for the expert-only host")
    parser.add_argument("--peer-root", type=Path, help="repository path on the peer")
    parser.add_argument("--peer-python", default="python3")
    parser.add_argument("--peer-model", type=Path, help="checkpoint path if different on the peer")
    parser.add_argument("--budget-gib", type=int, help="local weight budget, excluding cache and scratch")
    parser.add_argument("--peer-budget-gib", type=int, help="peer weight budget")
    parser.add_argument(
        "--page-peer",
        action="store_true",
        help="load peer rows on demand, including file reads in decode time",
    )
    parser.add_argument("--prompt-ids", type=lambda s: [int(t) for t in s.split(",")])
    parser.add_argument("--tokens", type=int, default=32, help="timed decode steps after warmup")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=900, help="wall-clock timeout per node (seconds)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.timeout <= 0 or args.tokens <= 0 or args.warmup < 0:
        parser.error("timeout and tokens must be positive, warmup nonnegative")
    if not args.plan:
        caps_sim_guard.refuse_if_simulated("bench_expert_sharding")
    signal.alarm(args.timeout)
    plan = Checkpoint(args.model, args.split)
    working_set = plan.working_set(args.page_peer)
    summary = {
        "model_type": plan.config["model_type"],
        "manifest_sha256": plan.identity,
        "weight_bytes": plan.sizes,
        "resident_weight_bytes": working_set,
        "page_peer": args.page_peer,
        "text_parameters": plan.parameters,
        "split": plan.split,
        "experts": plan.experts,
        "layers": plan.layers,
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
            args.peer
            and args.peer_root
            and args.peer_budget_gib
            and args.peer_budget_gib > 0
            and args.prompt_ids
            and args.out
        ):
            parser.error("specify --peer, --peer-root, --peer-budget-gib, --prompt-ids and --out")
        if args.out.exists() or not args.out.parent.is_dir():
            parser.error("--out must be a new file in an existing directory")
        if any(not 0 <= t < plan.config["text_config"]["vocab_size"] for t in args.prompt_ids):
            parser.error("prompt ID outside vocabulary")
        if working_set[1] > args.peer_budget_gib << 30 or working_set[0] > args.budget_gib << 30:
            parser.error("shard exceeds weight budget; inspect --plan or adjust --split")
    with open("/tmp/m1-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = _device()
        # Both sides must pass admission before the handshake permits any reads.
        budget = _weight_budget(args, device)
        required = working_set[int(args.worker)]
        if required > budget:
            parser.error(f"need {required} weight bytes; local budget after reserve is {budget}")
        if args.worker:
            _worker(args, plan, device, budget)
            return
        summary.update(_driver(args, plan, device, budget))
    with args.out.open("x") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
