"""Run under an exclusive Apple Silicon GPU lease: python expert_streaming.py MODEL_DIR."""

import argparse
import hashlib
import json
import resource
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import moe_decode_bench as bench
from caps_sim_guard import refuse_if_simulated
from mlx_provenance import harness_commit, prepare_probe, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "serve"))
from mlx_omarchy_ergo.stream import LumiExpertStore, LumiStreamedSwitchMLP

from omarchy_mlx.lumi_expert_cache import CacheStats

MODEL = "mlx-community/gpt-oss-120b-MXFP4-Q4"
REVISION = "bce781bef0f2fc85ed4e575af74054f5aad73ddd"
MANIFEST_SHA256 = "54fd2ad3a0ed56ba48b595e553ac2d44ae628ae0014b1d86a28556afdb6dd913"
PROMPT = "Why does a sparse mixture of experts need more memory than its active parameter count suggests?"


class GptOssExperts(LumiStreamedSwitchMLP):
    projections = ("gate_proj", "up_proj", "down_proj")

    def __init__(self, switch, store, layer):
        super().__init__(switch, store, layer)
        # Keep the small BF16 biases resident; local route IDs index the current wave.
        self.biases = {name: getattr(switch, name).bias for name in self.projections}

    def _bind_banks(self, expert_ids, banks_by_expert):
        super()._bind_banks(expert_ids, banks_by_expert)
        ids = mx.array(expert_ids, dtype=mx.uint32)
        for name, bias in self.biases.items():
            getattr(self.switch, name).bias = bias[ids]


def measure(model, prompt, count):
    # Synchronous greedy steps: generate_step queues the next forward before yielding.
    cache = model.make_cache()
    x = mx.array([prompt])
    mx.eval(x)
    def next_id(tokens):
        return mx.argmax(model(tokens, cache=cache)[0, -1]).item()

    start = perf_counter()
    ids = [next_id(x)]
    first = perf_counter()
    while len(ids) < count:
        ids.append(next_id(mx.array([[ids[-1]]])))
    return bench.DecodeRun(first - start, perf_counter() - first, len(ids), ids)


def compare(resident, streamed):
    if resident["prompt_ids"] != streamed["prompt_ids"] or resident["provenance"] != streamed["provenance"]:
        raise ValueError("expected matched prompt and MLX binaries")
    if resident["ids"] != streamed["ids"]:
        raise ValueError("greedy tokens differ")
    stats = streamed["cache"]
    required = ("wave_prefetches", "gpu_evictions", "host_evictions")
    if resident["cache"] is not None or stats["prefetch_failures"] or not all(stats[k] > 0 for k in required):
        raise ValueError("invalid cache activity")
    return [resident, streamed]


def checkpoint(path):
    # Hash the ordered sha256 + basename list, not filesystem paths or timestamps.
    files = [path / name for name in ("config.json", "model.safetensors.index.json", "tokenizer.json")]
    files.extend(path.glob("model*.safetensors"))
    hashes = {f.name: sha256_file(f) for f in sorted(files)}
    lines = "".join(f"{digest} {name}\n" for name, digest in hashes.items())
    if hashlib.sha256(lines.encode()).hexdigest() != MANIFEST_SHA256:
        raise ValueError(f"expected {MODEL}@{REVISION}")
    return hashes


def infer(path, prompt, arm, *, budget=4 << 30, wave_size=8):
    from mlx_lm.utils import load_model

    with ExitStack() as stack:
        start = perf_counter()
        model, _ = load_model(path, lazy=True)
        store = None
        if arm == "streamed":
            store = LumiExpertStore(path, range(len(model.layers)), budget, unified_memory=True, wave_size=wave_size)
            stack.callback(store.close)
            for i, layer in enumerate(model.layers):
                layer.mlp.experts = GptOssExperts(layer.mlp.experts, store, i)
        mx.eval(model.parameters())
        load_s = perf_counter() - start
        cold = measure(model, prompt, 33)
        if store:
            store.cache.assert_invariants()
            store.cache.stats = CacheStats()
        warm = measure(model, prompt, 33)
        if cold.ids != warm.ids:
            raise ValueError("cold and warm tokens differ")
        if store:
            store.cache.assert_invariants()
        return {
            "arm": arm, "prompt_ids": prompt,
            "load_s": load_s, "cold_ttft_ms": cold.ttft_s * 1000,
            "cold_decode_tok_s": cold.decode_tok_s, "ids": warm.ids,
            "ttft_ms": warm.ttft_s * 1000, "decode_tok_s": warm.decode_tok_s,
            "decode_tokens": warm.n_tokens - 1, "decode_s": warm.decode_s,
            "cache": asdict(store.stats) if store else None,
            "cache_bytes": budget if store else 0, "wave_size": wave_size if store else 0,
        }


def run_arm(path, arm, env):
    from tokenizers import Tokenizer

    provenance = prepare_probe(mx)
    if provenance["verified"] != "match" or mx.default_device() != mx.gpu:
        raise RuntimeError("verified MLX GPU required")
    info = mx.device_info()
    if info["max_recommended_working_set_size"] < 64 << 30:
        raise RuntimeError("resident control requires a Metal working set of at least 64 GiB")
    env["memory_bytes"] = info["memory_size"]
    hashes = checkpoint(path)
    prompt = Tokenizer.from_file(str(path / "tokenizer.json")).encode(PROMPT).ids
    result = infer(path, prompt, arm)
    return {
        **result, "env": env, "provenance": provenance, "sha256": hashes,
        "peak_vram_bytes": mx.get_peak_memory(),
        "peak_ram_bytes": bench.peak_rss_bytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, env["system"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--arm", choices=["resident", "streamed"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    refuse_if_simulated("expert_streaming")
    env = bench.env_block(mx)
    if bench.is_m_series(env["system"], env["machine"], env["chip"]):
        parser.error("requires an Apple Silicon Mac with Metal")
    if args.arm:
        print(json.dumps(run_arm(args.path, args.arm, env)))
        return
    arms = []
    for arm in ("resident", "streamed"):
        cmd = [sys.executable, __file__, str(args.path), "--arm", arm]
        arms.append(json.loads(subprocess.check_output(cmd, timeout=900)))
    print(json.dumps({
        "source": harness_commit(), "model": MODEL, "revision": REVISION,
        "prompt": PROMPT, "arms": compare(*arms),
    }, indent=2))


if __name__ == "__main__":
    main()
