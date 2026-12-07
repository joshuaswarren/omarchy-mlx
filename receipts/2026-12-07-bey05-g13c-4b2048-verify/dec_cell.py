import os, sys, time, hashlib
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step

MODEL = sys.argv[1]
PTOK = int(sys.argv[2])       # prompt tokens (context fill)
GEN = int(sys.argv[3])        # generated tokens to time
model, tok = load(MODEL)
ids = mx.array(list(range(997, 997 + PTOK)))
# warmup: prefill + a few decode steps, all caches hot
it = generate_step(ids, model, max_tokens=4)
for _ in it: pass
mx.synchronize()
# timed leg
it = generate_step(ids, model, max_tokens=GEN)
first = next(it); mx.synchronize()
t0 = time.perf_counter(); n = 1; out_ids = [int(first[0] if isinstance(first, tuple) else first)]
for tok_ in it:
    n += 1
    out_ids.append(int(tok_[0] if isinstance(tok_, tuple) else tok_))
mx.synchronize()
dt = time.perf_counter() - t0
sha = hashlib.sha256(",".join(map(str, out_ids)).encode()).hexdigest()[:16]
print("RESULT tok_s=%.2f n=%d ids=%s model=%s ptok=%d" % ((n-1)/dt if dt>0 else 0, n-1, sha, os.path.basename(MODEL), PTOK))
