import numpy as np, sys, json
d = sys.argv[1]
def lp(x): x = x.astype(np.float64); x -= x.max(-1, keepdims=True); return x - np.log(np.exp(x).sum(-1, keepdims=True))
for c in map(int, sys.argv[2:]):
    R = lp(np.load(f"{d}/lg-{c}-R.npy")); row = {"ctx": c}
    top = np.argsort(-R, -1)[:, :20]
    for arm in "SO":
        L = lp(np.load(f"{d}/lg-{c}-{arm}.npy")); kl = (np.exp(R) * (R - L)).sum(-1)
        dt = np.abs(np.take_along_axis(L, top, -1) - np.take_along_axis(R, top, -1))
        row[arm] = {"kl_mean": float(kl.mean()), "kl_max": float(kl.max()), "top20_mean_dlp": float(dt.mean()), "top20_max_dlp": float(dt.max()), "top1_flips": int((L.argmax(-1) != R.argmax(-1)).sum())}
    print("ACC", json.dumps(row))
