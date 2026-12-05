import hashlib, os, time
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler


def build_prompt(tok, target_tokens):
    base = (
        "Distributed systems combine consensus protocols, replication logs, "
        "memory hierarchies, cache coherence, and scheduling queues to balance "
        "latency, throughput, and fault tolerance across heterogeneous hardware. "
    ) * 400
    words = base.split()
    header = "Below is technical reference material:\n\n"
    footer = (
        "\n\nSummarize the key architectural trade-offs and performance "
        "characteristics in complete paragraphs."
    )
    lo, hi = 1, 20000
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        body = " ".join(words[i % len(words)] for i in range(mid))
        msgs = [{"role": "user", "content": header + body + footer}]
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        if len(ids) == target_tokens:
            return ids
        if len(ids) < target_tokens:
            best = ids
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        best = ids
    if len(best) > target_tokens:
        return best[:target_tokens]
    while len(best) < target_tokens:
        best = best + best[: target_tokens - len(best)]
    return best[:target_tokens]


m, tok = load("mlx-community/Qwen3-8B-4bit")
s = make_sampler(temp=0.0)
for _ in stream_generate(m, tok, build_prompt(tok, 512), max_tokens=1, sampler=s):
    pass
for T in [int(x) for x in os.environ.get("TG", "1024,2048,4096").split(",")]:
    ids = build_prompt(tok, T)
    for rep in range(int(os.environ.get("REPS", "2"))):
        t0 = time.perf_counter()
        r = None
        for r in stream_generate(m, tok, ids, max_tokens=1, sampler=s):
            pass
        print(
            f"T={T} rep={rep} n={r.prompt_tokens} prompt_tps={r.prompt_tps:.1f} wall={(time.perf_counter()-t0)*1e3:.0f}ms",
            flush=True,
        )
