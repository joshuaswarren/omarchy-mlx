"""Per-step bit parity probe: greedy decode of a pinned prompt, sha256 (first 16 hex) of each step's full float32 logprob
vector, plus the generated ids. Same prompt construction as scripts/bench_decode.py (chat template, EOS ids cleared so the
length is exactly --tokens). One process per call, offline. Usage: parity.py --model M --prompt-file F --out OUT.json"""
import argparse
import hashlib
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw-prompt", action="store_true", help="skip the chat template (models that ship none)")
    a = ap.parse_args()
    import mlx.core as mx
    import numpy as np
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.utils import load

    model, tok = load(a.model)
    with open(a.prompt_file, encoding="utf-8") as fh:
        text = fh.read()
    prompt = text
    if not a.raw_prompt and hasattr(tok, "apply_chat_template"):
        prompt = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
    if isinstance(prompt, str):
        prompt = tok.encode(prompt, add_special_tokens=(getattr(tok, "bos_token", None) is None or not prompt.startswith(tok.bos_token)))
    tok.eos_token_ids = set()
    mx.random.seed(0)
    steps, ids = [], []
    for r in stream_generate(model, tok, mx.array(prompt), max_tokens=a.tokens, sampler=make_sampler(temp=0.0)):
        raw = np.array(r.logprobs.astype(mx.float32)).tobytes()
        steps.append(hashlib.sha256(raw).hexdigest()[:16])
        ids.append(int(r.token))
    out = {"model": os.path.basename(a.model), "prompt_tokens": len(prompt), "n": len(ids),
           "ids_sha": hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16], "steps": steps}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    print(json.dumps({k: out[k] for k in ("model", "prompt_tokens", "n", "ids_sha")}))


main()
