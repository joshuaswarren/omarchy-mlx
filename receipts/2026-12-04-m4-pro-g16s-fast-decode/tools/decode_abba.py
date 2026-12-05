import hashlib, os, sys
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
        "\n\nBased on the material above, write a detailed 500-word technical essay "
        "explaining every component, architectural trade-off, and performance characteristic "
        "in complete paragraphs without stopping early."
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


model_id = os.environ["MODEL_ID"]
m, tok = load(model_id)
s = make_sampler(temp=0.0)
for _ in stream_generate(m, tok, build_prompt(tok, 64), max_tokens=4, sampler=s):
    pass
ng = int(os.environ.get("NG", "128"))
for T in [int(x) for x in os.environ.get("TG", "1024,4096").split(",")]:
    ids = build_prompt(tok, T)
    out = []
    r = None
    for r in stream_generate(m, tok, ids, max_tokens=ng, sampler=s):
        out.append(r.token)
    sha = hashlib.sha1(str(out).encode()).hexdigest()[:12]
    print(
        f"model={model_id} T={T} gen={r.generation_tokens} gen_tps={r.generation_tps:.2f} sha={sha}",
        flush=True,
    )
