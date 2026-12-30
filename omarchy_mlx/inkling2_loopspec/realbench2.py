import sys, time, os

# Opt in to the row-batch single-ms decode sdpa (SDPA_ROWS kernels) for
# this benchmark process; an explicit 0 stays a kill switch.
os.environ.setdefault("MLX_OMARCHY_SDPA_SINGLE_MS_ROWS", "1")
sys.path.insert(0, "/tmp/wg1-ink")
import mlx.core as mx
from mlx_lm.utils import load
MODEL = "mlx-community/Inkling-2-Mini-oQ4e-mtp"
PROMPT = "The theory of plate tectonics explains"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 256
model, tokenizer = load(MODEL)
tokens = tokenizer.encode(PROMPT)
UNPAD = model.args.text.unpadded_vocab_size

def greedy(n):
    cache = model.make_cache()
    out = []
    t0 = time.perf_counter()
    logits = model(mx.array(tokens)[None], cache=cache)
    tok = int(mx.argmax(logits[0, -1, :UNPAD], axis=-1).item()); out.append(tok)
    while len(out) < n:
        logits = model(mx.array([[out[-1]]]), cache=cache)
        tok = int(mx.argmax(logits[0, -1, :UNPAD], axis=-1).item()); out.append(tok)
        mx.eval([c.state for c in cache])
    return out, time.perf_counter() - t0

from omarchy_mlx.inkling2_loopspec.loopspec import loopspec_generate_step
def loopspec(n):
    cache = model.make_cache()
    stats = {}
    t0 = time.perf_counter()
    out = [int(t) for t, _, _ in loopspec_generate_step(mx.array(tokens), model, max_tokens=n, prompt_cache=cache, stats=stats)]
    return out, time.perf_counter() - t0, stats

base, t_plain = greedy(N)
ls, t_ls, stats = loopspec(N)
print(f"plain    {N/t_plain:7.2f} tok/s")
print(f"loopspec {N/t_ls:7.2f} tok/s  ratio {t_plain/t_ls:5.2f}x  exact={ls == base}")
print("stats:", stats)
print("text head:", tokenizer.decode(ls[:40]))
