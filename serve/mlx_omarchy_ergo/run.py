"""Run a released Ergo checkpoint on one machine, streaming the routed experts that do not fit.

    python -m mlx_omarchy_ergo.run MODEL_DIR --stream-gb 16 --max-tokens 32 --prompt "What is 17 * 23?"
    python -m mlx_omarchy_ergo.run MODEL_DIR --stream-gb 16 --max-tokens 2048 --chat

Every MoE layer streams its experts (--stream all, the default) or none (--stream none); the rest of the model stays
resident: for the MXFP4 release about 47 GiB (8 GiB float32 embedding, 4 GiB head, 1.3 GiB dense layer 0 and
0.54 GiB per MoE layer). Sampling defaults to the model card's (temperature 1.0, top_p 0.99). Prints the reasoning, then
the answer, the decode rate and the expert cache's hit and read counts. --chat keeps the conversation: each answer,
without its reasoning, goes back into the next prompt.
"""

import argparse
import os
import sys
import time
from pathlib import Path

from . import CHAT_TEMPLATE_KWARGS, REASONING_END, SAMPLING

# A streamed run's expert cache lives in the same unified memory as the resident weights; past ~20 GiB the Spark and
# the Mac Studio both OOM under load (one-shot eval's transient on top of cache + resident).
try:
    STREAM_GB_CAP = float(os.environ.get("ERGO_STREAM_GB_MAX", "20"))
except ValueError:
    STREAM_GB_CAP = 20.0


def load(path, stream="all", cache_gb=8.0, host_cache_gb=None, aligned_pack=None, *, pressure=None, wave_size=None):
    """(model, tokenizer, store): the model with every MoE layer streaming (stream="all") or resident ("none")."""
    import mlx.core as mx
    from mlx_lm.utils import load_model, load_tokenizer

    from . import register
    from .stream import stream_experts

    register()
    path = Path(path)
    model, config = load_model(path, lazy=True, strict=True)  # a missing shard must fail, not run initial values
    store = None
    if stream == "all":
        if cache_gb > STREAM_GB_CAP:
            print(f"streaming: expert cache clamped to {STREAM_GB_CAP:.0f} GiB (ERGO_STREAM_GB_MAX)", file=sys.stderr)
            cache_gb = STREAM_GB_CAP
        moe = {i for i, layer in enumerate(model.model.layers) if hasattr(layer.mlp, "switch_mlp")}
        host_bytes = int(host_cache_gb * 2**30) if host_cache_gb is not None else None
        store = stream_experts(
            model,
            path,
            moe,
            int(cache_gb * 2**30),
            host_cache_bytes=host_bytes,
            aligned_pack_dir=aligned_pack,
            pressure=pressure,
            wave_size=wave_size,
        )
    # One mx.eval of ~47 GiB trips the Metal command-buffer watchdog on macOS; staged per-layer eval stays under it.
    for layer in model.model.layers:
        if layer is not None:
            mx.eval(layer.parameters())
    mx.eval(model.parameters())
    tokenizer = load_tokenizer(path, {"trust_remote_code": True}, eos_token_ids=config.get("eos_token_id"))
    return model, tokenizer, store


def _provenance():
    """The provenance line of the loaded libmlx (AGENTS.md: printed beside every measurement)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    try:
        from mlx_provenance import native_provenance, provenance_line
    except ImportError as exc:
        return f"provenance: unresolved ({exc})"
    for kwargs in ({}, {"upstream_cpu": True}):
        try:
            return provenance_line(native_provenance(**kwargs))
        except Exception as exc:  # the macOS probe fails on Linux and the reverse
            error = exc
    return f"provenance: unresolved ({error})"


def reply(model, tokenizer, prompt, max_tokens, sampler, write, prefill_step=0):
    """Stream one completion through `write`, the answer on its own line after the reasoning. Returns (the answer, the
    last response); the answer is empty when the reasoning did not end within max_tokens."""
    from mlx_lm.generate import stream_generate

    kwargs = {"prefill_step_size": prefill_step} if prefill_step else {}
    pieces, last = [], None
    for last in stream_generate(model, tokenizer, prompt, max_tokens=max_tokens, sampler=sampler, **kwargs):
        pieces.append(last.text)
        write(last.text.replace(REASONING_END, "\n\n"))
    return "".join(pieces).partition(REASONING_END)[2], last


def _prompts():
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            return
        if line:
            yield line


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("--prompt", default="What is 17 * 23? Answer briefly.")
    p.add_argument("--chat", action="store_true", help="read prompts from stdin and keep the conversation")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--temp", type=float, default=SAMPLING["temperature"], help="0 for greedy")
    p.add_argument("--top-p", type=float, default=SAMPLING["top_p"])
    p.add_argument("--seed", type=int)
    p.add_argument("--stream", choices=["all", "none"], default="all")
    p.add_argument("--stream-gb", type=float, default=8.0, help="device expert cache, GiB")
    p.add_argument("--host-cache-gb", type=float, default=None,
                   help="inclusive host RAM expert cache, GiB (enables LUMI GPU<=Host<=SSD + wave prefill)")
    p.add_argument("--pressure", action="store_true",
                   help="enable live Linux GPU/RAM expert eviction (LUMI, reserves 1/2 GiB respectively)")
    p.add_argument("--wave-size", type=int, help="maximum experts per pressure-controlled wave (default 8)")
    p.add_argument("--aligned-pack", default=None,
                   help="path to a 4 KiB-aligned LUMI expert-row pack directory (lumi_index.json)")
    p.add_argument("--prefill-step", type=int, default=None,
                   help="prompt chunk size; default 8 positions when streaming, library default otherwise")
    p.add_argument("--raw", action="store_true", help="send the prompt as is, without the chat template")
    a = p.parse_args(argv)
    if a.raw and a.chat:
        p.error("--raw sends one prompt as is; --chat needs the chat template")

    if a.pressure and a.stream == "none":
        p.error("--pressure requires --stream all")
    if a.wave_size is not None and (not a.pressure or a.wave_size < 1):
        p.error("--wave-size requires --pressure and a positive integer")

    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler

    print(_provenance(), flush=True)
    t0 = time.perf_counter()
    options = {}
    if a.pressure:
        from .stream import ExpertPressure

        options = {"pressure": ExpertPressure.from_mlx(mx), "wave_size": a.wave_size}
    model, tokenizer, store = load(a.model, a.stream, a.stream_gb, a.host_cache_gb, a.aligned_pack, **options)
    print(f"loaded in {time.perf_counter() - t0:.1f} s, active {mx.get_active_memory() / 2**30:.2f} GiB", flush=True)
    if a.seed is not None:
        mx.random.seed(a.seed)
    sampler = make_sampler(temp=a.temp, top_p=a.top_p)

    def write(text):
        sys.stdout.write(text)
        sys.stdout.flush()

    # --chat: the closed render ends each turn on the template's turn-close marker, so the warm table reuses the
    # stored ids of the shared prefix and encodes only the appended span; the generation marker is appended by id.
    # Both the marker and the boundary are probed from the live template, and the first turn checks
    # the spliced ids against apply_chat_template's own — a template that composes differently keeps
    # the plain path.
    warm = None  # (WarmPrompt, generation marker ids)
    if a.chat:
        from .warm_prompt import probe_warm

        try:
            warm = probe_warm(tokenizer, CHAT_TEMPLATE_KWARGS)
        except Exception:
            warm = None  # a template that will not probe stays on the plain path

    verified = warm is None
    messages = []
    for text in _prompts() if a.chat else [a.prompt]:
        messages.append({"role": "user", "content": text})
        if a.raw:
            prompt = text
        elif warm is not None:
            table, marker_ids = warm
            closed = tokenizer.apply_chat_template(messages, add_generation_prompt=False,
                                                   tokenize=False, **CHAT_TEMPLATE_KWARGS)
            ids = table.tokens(closed)
            if not verified:
                # First turn: prove the splice reproduces apply_chat_template's own ids —
                # that route never adds special tokens, so equality is the decisive check.
                full = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                     **CHAT_TEMPLATE_KWARGS)
                if ids + marker_ids == list(full):
                    verified = True
                    prompt = mx.array(ids + marker_ids)
                else:
                    warm = None  # the template does not compose; stay on the plain path
                    prompt = full
            elif table.ends_on_boundary(ids):
                prompt = mx.array(ids + marker_ids)
            else:
                prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                       **CHAT_TEMPLATE_KWARGS)
        else:
            prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                   **CHAT_TEMPLATE_KWARGS)
        # Small prefill chunks bound each MoE layer's router union (~8 picks not ~250) and its fetch/stack transient.
        prefill_step = a.prefill_step if a.prefill_step is not None else (8 if a.stream == "all" else 0)
        answer, last = reply(model, tokenizer, prompt, a.max_tokens, sampler, write, prefill_step)
        messages.append({"role": "assistant", "content": answer})
        print()
        if last is not None:
            print(f"prompt {last.prompt_tokens} tok at {last.prompt_tps:.3f} tok/s; generated {last.generation_tokens} tok "
                  f"at {last.generation_tps:.3f} tok/s; peak {last.peak_memory:.2f} GB")
    if store is not None:
        print(f"expert cache: {store.hits} hits, {store.misses} misses, {store.read_bytes / 2**30:.2f} GiB read, "
              f"{store.held / 2**30:.2f} GiB held")
        if a.pressure:
            print(f"pressure evictions: GPU {store.stats.pressure_gpu_evictions}, "
                  f"host {store.stats.pressure_host_evictions}")
        store.close()


if __name__ == "__main__":
    main()
