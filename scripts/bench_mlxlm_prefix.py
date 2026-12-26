#!/usr/bin/env python3
"""Run one leg of a matched multi-agent MLX-LM server replay."""

import argparse
import hashlib
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
from mlx_lm import server
from mlx_provenance import require_match


def replay(generator):
    cli = generator.cli_args
    opts = server.GenerationArguments(
        model=server.ModelDescription("default_model", None, None),
        sampling=server.SamplingArguments(0, 1, 0, 0, 0, 0),
        logits=server.LogitsProcessorArguments(None, 0, 20, 0, 20, 0, 20),
        stop_words=[],
        max_tokens=32,
        num_draft_tokens=0,
        logprobs=False,
        top_logprobs=0,
        seed=None,
        chat_template_kwargs={"enable_thinking": False},
    )

    def turn(agent, turn_id, barrier=None):
        task = f"Read source record {agent}; follow its constraints and produce the requested inventory."
        archive = " ".join(
            f"Record {agent}-{i} holds a violet marker and numbered sample."
            for i in range(48)
        )
        req = server.CompletionRequest(
            "chat",
            "",
            [
                {"role": "system", "content": f"{task}\n{archive}"},
                {
                    "role": "user",
                    "content": f"Turn {turn_id}: list eight sample numbers in order.",
                },
            ],
            None,
            None,
        )
        if barrier:
            barrier.wait(timeout=20)
        start = time.perf_counter()
        ctx, responses = generator.generate(req, opts)
        ids = []
        first = None
        for response in responses:
            if first is None:
                first = time.perf_counter()
            ids.append(response.token)
        end = time.perf_counter()
        assert first is not None and ids
        return ids, {
            "cached": ctx.prompt_cache_count,
            "prompt": len(ctx.prompt),
            "tokens": len(ids),
            "ttft_s": first - start,
            "turn_s": end - start,
        }

    turn(99, 0)
    rows = []
    transcripts = []
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for wave in range(6):
            barrier = threading.Barrier(4)
            agents = (0, 1, 2 + wave % 3, 5 + wave % 3)
            futures = [pool.submit(turn, a, wave, barrier) for a in agents]
            for future in futures:
                ids, row = future.result(timeout=180)
                rows.append(row)
                transcripts.append(ids)
    elapsed = time.perf_counter() - start
    print(
        json.dumps(
            {
                "decode_concurrency": cli.decode_concurrency,
                "hot_mib": getattr(cli, "prompt_cache_hot_mib", None),
            "tier_hits": getattr(generator.prompt_cache, "hits", None),
                "transcript_sha256": hashlib.sha256(
                    json.dumps(transcripts).encode()
                ).hexdigest(),
                "elapsed_s": elapsed,
                "tokens_s": sum(row["tokens"] for row in rows) / elapsed,
                "ttft_p95_s": statistics.quantiles(
                    [r["ttft_s"] for r in rows], n=20, method="inclusive"
                )[-1],
                "rows": rows,
            }
        ),
        flush=True,
    )
    generator.stop_and_join()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("arm", choices=("A", "B"))
    args = parser.parse_args()
    print(require_match(), flush=True)
    mx.set_default_device(mx.gpu)
    device = mx.device_info()
    if device.get("architecture") not in ("honeykrisp", "borealis"):
        raise SystemExit(f"Expected Honeykrisp/Borealis; got {device.get('driver')}")
    print(json.dumps(device, default=str), flush=True)
    print(
        "server_sha256:",
        hashlib.sha256(Path(server.__file__).read_bytes()).hexdigest(),
        flush=True,
    )
    server._run_http_server = lambda host, port, generator, **kw: replay(generator)
    sys.argv = [
        sys.argv[0],
        "--model",
        args.model,
        "--prompt-cache-size",
        "12",
        "--prompt-concurrency",
        "1",
        "--prefill-step-size",
        "512",
        "--decode-concurrency",
        "1" if args.arm == "A" else "4",
    ]
    if args.arm == "B":
        sys.argv.extend(("--bounded-batching", "--prompt-cache-hot-mib", "8"))
    server.main()


if __name__ == "__main__":
    main()
