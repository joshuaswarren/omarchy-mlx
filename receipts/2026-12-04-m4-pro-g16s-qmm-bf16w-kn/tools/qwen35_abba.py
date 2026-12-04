# End-to-end prefill ABBA and greedy token digest check on Qwen3.5-4B-MLX-4bit.
# Arms differ only in environment variables (MLX_OMARCHY_QMM_BF16W_KN, MLX_OMARCHY_QMM_FUSED_Q4).
import hashlib
import os
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

SEED = "The quick brown fox jumps over the lazy dog near the river bank. "


def build_prompt(tok, target):
    rep = 8
    while True:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": "Summarize the following text. " + SEED * rep}],
            add_generation_prompt=True,
        )
        if len(ids) >= target:
            return ids[:target]
        rep *= 2


m, tok = load("mlx-community/Qwen3.5-4B-MLX-4bit")
s = make_sampler(temp=0.0)
for _ in stream_generate(m, tok, build_prompt(tok, 64), max_tokens=1, sampler=s):
    pass
for T in [int(x) for x in os.environ.get("TG", "1024,2048,4096").split(",")]:
    ids = build_prompt(tok, T)
    for rep in range(int(os.environ.get("REPS", "3"))):
        out_toks = []
        for r in stream_generate(m, tok, ids, max_tokens=8, sampler=s):
            out_toks.append(r.token)
        h = hashlib.sha256(",".join(map(str, out_toks)).encode()).hexdigest()[:12]
        print(f"T={T} rep{rep} pp={r.prompt_tps:.1f} sha={h}", flush=True)
