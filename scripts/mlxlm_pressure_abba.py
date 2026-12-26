#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Run cold stock MLX-LM server ABBA with four distinct 32,768-token chats."""

import argparse
import concurrent.futures
import hashlib
import json
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from omlx_concurrency_bench import read_stream


PROBE = """
import hashlib, json, re, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from mlx_provenance import installed_provenance, provenance_line
import mlx.core as mx
import mlx_lm.server as server
prov = installed_provenance()
print(provenance_line(prov), file=sys.stderr)
stamp = re.search(r'\\+([0-9a-f]{7})$', mx.__version__)
assert stamp and stamp[1] == sys.argv[2][:7], (mx.__version__, sys.argv[2])
assert prov['verified'] == 'match' and mx.default_device() == mx.gpu, prov
assert hasattr(server, '_configure_omarchy_kv_pressure') == (sys.argv[3] == 'B')
print(json.dumps({'version': mx.__version__, 'mlx_lm': server.__version__,
                  'server_sha256': hashlib.sha256(Path(server.__file__).read_bytes()).hexdigest()}))
"""


def request(url, prompt, model, tokens, deadline, barrier):
    body = dict(model=model, messages=[{"role": "user", "content": prompt}],
                max_tokens=tokens, temperature=0, stream=True,
                stream_options={"include_usage": True})
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    done, finish = False, None

    def lines(response):
        nonlocal done, finish
        for line in response:
            if time.monotonic() > deadline:
                raise TimeoutError("leg deadline")
            if line.startswith(b"data:"):
                event = line[5:].strip()
                if event == b"[DONE]":
                    done = True
                else:
                    for choice in json.loads(event).get("choices", ()):
                        finish = choice.get("finish_reason") or finish
            yield line

    barrier.wait(timeout=10)
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=max(1, deadline - started)) as response:
            result = read_stream(lines(response), started)
        if not done or finish not in {"length", "stop"} or result["prompt_tokens"] != 32768:
            raise RuntimeError(f"expected complete 32768-token stream, got {result}, {done=}, {finish=}")
        return dict(result, status=200, finish_reason=finish)
    except urllib.error.HTTPError as error:
        with error:
            return dict(status=error.code, error=error.read(2048).decode(errors="replace"))
    except (OSError, ValueError, RuntimeError) as error:
        return dict(status=None, error=str(error))


def run_leg(python, model, prompts, tokens, timeout, log_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [str(python), "-m", "mlx_lm", "server", "--host", "127.0.0.1",
           "--port", str(port), "--model", str(model), "--decode-concurrency", "4",
           "--prompt-concurrency", "4", "--chat-template-args", '{"enable_thinking":false}']
    deadline = time.monotonic() + timeout
    pool = concurrent.futures.ThreadPoolExecutor(4)
    with log_path.open("w") as log, subprocess.Popen(cmd, stdout=log, stderr=log) as server:
        try:
            while True:
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"server did not start: {log_path}")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1) as res:
                        if res.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(.2)
            started = time.monotonic()
            barrier = threading.Barrier(4)
            futures = [pool.submit(request, url, p, str(model), tokens, deadline, barrier)
                       for p in prompts]
            results = [f.result(timeout=max(.01, deadline - time.monotonic())) for f in futures]
            return dict(command=cmd, wall_s=time.monotonic() - started, request_results=results)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
            pool.shutdown(cancel_futures=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for side in ("a", "b"):
        ap.add_argument(f"--{side}-python", required=True, type=Path)
        ap.add_argument(f"--{side}-commit", required=True)
    ap.add_argument("--model", required=True, type=Path, help="local, pinned model snapshot")
    ap.add_argument("--prompts", required=True, type=Path,
                    help="JSON array of four distinct strings, each rendering to exactly 32768 tokens")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--timeout", type=int, default=1800, help="wall deadline in seconds per leg")
    ap.add_argument("--cooldown", type=int, default=60)
    args = ap.parse_args()
    assert args.model.is_dir() and args.a_commit[:7] != args.b_commit[:7]
    payload = args.prompts.read_bytes()
    prompts = json.loads(payload)
    assert isinstance(prompts, list) and len(prompts) == 4 and all(isinstance(p, str) and p for p in prompts)
    assert len(set(prompts)) == 4
    sides = {"A": (args.a_python, args.a_commit), "B": (args.b_python, args.b_commit)}
    builds = {}
    for side, (python, commit) in sides.items():
        builds[side] = json.loads(subprocess.check_output(
            [str(python), "-c", PROBE, str(Path(__file__).resolve().parent), commit, side], timeout=60
        ))
    assert builds["A"]["server_sha256"] != builds["B"]["server_sha256"], builds
    assert builds["A"]["mlx_lm"] == builds["B"]["mlx_lm"], builds
    args.out.mkdir(parents=True, exist_ok=False)
    print(json.dumps(dict(builds=builds, prompts_sha256=hashlib.sha256(payload).hexdigest())), flush=True)
    candidate = []
    for i, side in enumerate("ABBA"):
        if i:
            time.sleep(args.cooldown)
        row = run_leg(sides[side][0], args.model.resolve(), prompts, args.max_tokens, args.timeout,
                      args.out / f"{i}-{side}.log")
        print(json.dumps(dict(leg=i, side=side, **row)), flush=True)
        if side == "B":
            candidate.append(row["request_results"])
    return int(any(r["status"] != 200 for arm in candidate for r in arm)
               or [r.get("completion_text_sha256") for r in candidate[0]]
               != [r.get("completion_text_sha256") for r in candidate[1]])


if __name__ == "__main__":
    raise SystemExit(main())
