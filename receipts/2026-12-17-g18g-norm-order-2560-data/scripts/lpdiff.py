"""Compare saved first-token logprob vectors across prefill steps: count differing entries and the largest difference,
in absolute terms, in ulps of the float32 value, and whether the top-1 and top-5 token sets agree."""
import sys

import numpy as np

base_path, *others = sys.argv[1:]
a = np.load(base_path).reshape(-1)
print(f"base {base_path.split('/')[-1]}: {a.size} logprobs, top1={int(a.argmax())}")
for p in others:
    b = np.load(p).reshape(-1)
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    ulp = d / np.maximum(np.spacing(np.abs(a).astype(np.float32)).astype(np.float64), 1e-45)
    top5 = set(np.argsort(-a)[:5].tolist()) == set(np.argsort(-b)[:5].tolist())
    print(f"{p.split('/')[-1]}: differing={int((a != b).sum())}  max_abs={d.max():.3e}  "
          f"max_abs_in_top100={d[np.argsort(-a)[:100]].max():.3e}  max_ulp={ulp.max():.1f}  "
          f"top1_equal={int(a.argmax()) == int(b.argmax())}  top5_set_equal={top5}")
