#!/usr/bin/env python3
"""Real-model Inkling-2-Mini: greedy vs LoopSpec on the Apple GPU.

Loads mlx-community/Inkling-2-Mini-oQ4e-mtp from the local HF cache, decodes one
fixed prompt for N tokens three ways (plain greedy, LoopAhead serial,
LoopSpec batched), checks token-stream identity, and reports tok/s per arm.
"""

import sys, time, os

# Opt in to the row-batch single-ms decode sdpa (SDPA_ROWS kernels) for
# this benchmark process; an explicit 0 stays a kill switch.
os.environ.setdefault("MLX_OMARCHY_SDPA_SINGLE_MS_ROWS", "1")

sys.path.insert(0, "/tmp/wg1-ink")
import mlx.core as mx
from mlx_lm.utils import load

MODEL = "mlx-community/Inkling-2-Mini-oQ4e-mtp"
PROMPT = "The theory of plate tectonics explains"
N = 64

model, tokenizer = load(MODEL)
mx.set_default_device(mx.gpu)
tokens = tokenizer.encode(PROMPT)
print(f"prompt tokens: {len(tokens)}; device: {mx.default_device()}")


def run(fn, label):
    cache = model.make_cache()
    t0 = time.perf_counter()
    out = [int(t) for t, _, _ in fn(mx.array(tokens), model, max_tokens=N, prompt_cache=cache)]
    dt = time.perf_counter() - t0
    ids = tokenizer.decode(out)
    print(f"{label:10s} {dt:6.2f}s  {N / dt:6.2f} tok/s  ids_sha={hash(tuple(out)) & 0xffffff:x}")
    return out, dt


from omarchy_mlx.inkling2_loopspec.loopspec import loopspec_generate_step
try:
    from mlx_lm.models.inkling2.loopahead import loopahead_generate_step
    la_out, la_t = run(loopahead_generate_step, "loopahead")
except Exception as e:
    la_out = None
    print("loopahead unavailable:", e)

plain_cache = model.make_cache()
out = []
t0 = time.perf_counter()
cur = mx.array(tokens)
logits = model(cur[None], cache=plain_cache)
tok = int(mx.argmax(logits[0, -1, : model.args.text.unpadded_vocab_size], axis=-1).item())
out.append(tok)
mx.eval([c.state for c in plain_cache])
while len(out) < N:
    logits = model(mx.array([[out[-1]]]), cache=plain_cache)
    tok = int(mx.argmax(logits[0, -1, : model.args.text.unpadded_vocab_size], axis=-1).item())
    out.append(tok)
    mx.eval([c.state for c in plain_cache])
pt = time.perf_counter() - t0
print(f"{'plain':10s} {pt:6.2f}s  {N / pt:6.2f} tok/s  ids_sha={hash(tuple(out)) & 0xffffff:x}")

ls_out, ls_t = run(loopspec_generate_step, "loopspec")
print("exact-vs-plain: loopspec", ls_out == out, "| loopahead", (la_out == out) if la_out else "n/a")
