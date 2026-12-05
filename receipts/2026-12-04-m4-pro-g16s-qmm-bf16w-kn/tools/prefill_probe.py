# Prefill rate of Qwen3-8B-4bit for prompts of an exact token count.
# env: TG (comma list of prompt lengths), REPS. One process per arm; the
# arms differ only in environment variables.
import os
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

SEED = "The quick brown fox jumps over the lazy dog near the river bank. "


def build_prompt(tok, target):
    def ids_for(rep):
        return tok.apply_chat_template(
            [{"role": "user", "content": "Summarize the following text. " + SEED * rep}],
            add_generation_prompt=True)
    rep = 8
    while len(ids_for(rep)) < target:
        rep *= 2
    return ids_for(rep)[:target]


m, tok = load("mlx-community/Qwen3-8B-4bit")
s = make_sampler(temp=0.0)
for _ in stream_generate(m, tok, build_prompt(tok, 64), max_tokens=1, sampler=s):
    pass
for T in [int(x) for x in os.environ.get("TG", "1024,2048,4096").split(",")]:
    ids = build_prompt(tok, T)
    for rep in range(int(os.environ.get("REPS", "3"))):
        for r in stream_generate(m, tok, ids, max_tokens=1, sampler=s):
            pass
        print(f"T={T} rep{rep} n={len(ids)} prompt_tps={r.prompt_tps:.1f}", flush=True)
