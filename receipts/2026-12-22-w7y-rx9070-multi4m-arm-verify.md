# RX 9070 (RADV GFX1201) — Multi-4M R2S15 arm isolation: admission verified, no headroom — w7y

RSI-1 sprint probe (Joshua #12799/#12812). Profile-first, one concrete
hypothesis, token-id parity, matched interleaved timing. Receipts-only;
no code changes.

## Environment

- Host: aarch64 + AMD Radeon RX 9070 eGPU (a 14-inch M2 Max host running
  Omarchy), `RADV GFX1201` (Mesa 26.3.x),
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json` (mandatory —
  the loader otherwise picks the Apple M2 iGPU on this dual-GPU host).
- Wheel: `mlx-omarchy 0.33.0.dev202612211702+diag.9ff3f62` (GPU profiling
  compiled in); venv `~/.venvs/w7w-prokv-diag`, mlx-lm
  `0.31.4.dev132+g94cdcae13`.
- Model: `Qwen3.8-9B-mlx-4Bit` (the w7w census model; hybrid GDN,
  lm_head 248320x4096 q4 g64).
- GPU lock `/tmp/m2-gpu.lock`; `MLX_DISABLE_COMPILE=1`, `HF_HUB_OFFLINE=1`,
  greedy temp=0.

## Fresh decode profile (xray-ingested, 64 tokens, ctx~70)

`MLX_OMARCHY_GPU_PROFILE` NDJSON -> `coreglass xray` ranked bottlenecks.
Decode window 2364.7 ms wall, 1992.98 ms GPU-busy (84%): the remaining ~16%
is inter-dispatch gap on a serial dependent chain (see "open lever" below).

| share | kernel | n | avg |
|---|---|---|---|
| 30% | `QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2` | 4032 | 149 us |
| 26% | `QmmVecQ4SwigluBF16R2S32W2FastP2` | 2016 | 255 us |
| 15% | `QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M` | 1512 | 198 us |
| 9%  | `QmmVecQ4WordSubgroupBF16R2S32W2FastB1` (lm_head) | 63 | 2880 us |
| 5%  | `QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast3M` | 504 | 211 us |
| 5%  | `SdpaDecodeNativeRopeOutgateBF16Hd256` | 504 | 190 us |
| 8%  | GDN trio (ConvDecode + GatedDeltaSg32 + FastNormGatedOnly) | 4536 | ~35 us |

## Hypothesis under test

`QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M` — the fused 4-member
30-cols/WG tile — reached RADV GFX1201 as a passenger of #2673
(`qmm_g14c_fast_only_default_part` admission). A first isolation already
exists: `receipts/2026-12-11-radv-gfx1201-multi4m-r2s15.md` ran an 8-leg
round-level ABBA of the same env gate on the same host and model and
measured +4.16% tok/s for the ON arm (70.43 vs 67.62, 8/8 pairs,
bit-identical streams, dispatch swap verified). What that round-level
method could not do on this host is cancel banding: rounds drift ~2x
between each other, so a 4% signal sits inside the noise floor unless
every leg is lucky. This sprint's hypothesis was that a finer method
might flip the sign — i.e. that the December result could be a banding
artifact and the G13C-tuned 30-col pick could actually be wrong on
RADV's wave64 scheduler. `MLX_OMARCHY_MULTI_4M_R2S15=0` re-routes the
4-member group to the generic multi fallback (`R2S16W2UpfrontFast`,
32 cols/WG).

**Hypothesis:** the 4M arm might cost decode time on RADV.
**Result: FALSIFIED — the arm is the better pick; keep it.** This probe
confirms the December-11 receipt with a finer method (per-token
interleaving inside one stream, per-dispatch GPU-time attribution).

## Method (same-stream interleaved, banding-proof)

Per-token lever toggling: `MLX_OMARCHY_MULTI_4M_R2S15` is read live per
eval (`qmm_g13c_multi_4m_r2s15_default_part` calls `omarchy::env_str` on
every admission decision — the flip is verified per window below, not
assumed), so alternating it *every token inside one 96-token decode
stream* makes both arms see identical host clock banding. GPU_PROFILE
spans are attributed to per-token windows by host-side CLOCK_MONOTONIC
markers (same clock as the profiler submission stamps).

## Result

Identical dispatch counts each arm per decode token (24 multi-4M
dispatches = 24 layers; only the tile differs). One asymmetry: the OFF
aggregate n=1176 covers 48 decode windows plus one 24-dispatch prefill
pass — the prompt eval at token 0 runs under whichever arm token 0
carries (OFF), so window 0 contains 48 R2S16 dispatches (24 prefill +
24 decode). ON n=1152 = 48 decode windows exactly.

Per-dispatch GPU time:

| arm | kernel | n | total | mean | min | p25 | median | p75 | max |
|---|---|---|---|---|---|---|---|---|---|
| ON  | `R2S15W2UpfrontFast4M` | 1152 | 152.2 ms | **132.1 us** | 74.5 | 82.5 | 101.2 | 135.0 | 1199.4 |
| OFF | `R2S16W2UpfrontFast` | 1176 | 181.3 ms | **154.2 us** | 78.1 | 94.8 | 129.1 | 175.8 | 3696.7 |

Paired windows (adjacent OFF/ON tokens share the same band — the point of
the design): 48 pairs, **46/48 show OFF slower**, median OFF/ON ratio
**1.201** (min 0.195 at the marked ON spike, window 15; max 3.009 at the
prefill-inflated window 0 pair). The other pair at or below 1.0 is window
27 (0.888). The distributions overlap because banding modulates both arms
together; the pairing is what removes it. Excluding the marked pairs 0 and
15, per-window medians are OFF 2.5505 ms vs ON 2.1155 ms.

The table's means are not matched work: OFF includes the 24 prefill
dispatches in window 0. Dropping pair 0 from both arms leaves 47 pairs,
1128 dispatches each: OFF 149.07 us vs ON 131.04 us. On that matched work
the R2S15-4M tile takes **12.1% less GPU time** per dispatch, 0.43 ms/token
saved, ~1.4% of decode GPU-busy. The ON arm still carries the window-15
spike there; dropping pair 15 as well gives 149.87 vs 121.36 us, 19.0% less,
0.68 ms/token, ~2.2%. Flip verified: the `4M` kernel is absent from every OFF-arm
window and vice versa — the delta is the named pair only.

**Token parity:** an 8-round process probe (4 ON / 4 OFF full rounds,
ctx 512, 48 tokens each) produced greedy toksha `7e122cc5a5c00c51` on
every round of both arms: the token ids are identical. Logits were not
compared, so this is not a measured 0-ULP result. The expectation that
the arms are 0-ULP rests on the per-lane K accumulation order being
unchanged.

## Per-window data (auditable; raw NDJSON noted below)

Per-token-window 4M-group GPU total, us (24 dispatches each; OFF = even
tokens, ON = odd tokens):

```
OFF: 13136* 7918 5009 5460 4485 4035 5098 4510 4334 2546 2517 2536
     2520 2522 2567 2697 5065 4664 4679 5182 4933 4572 4811 5217
     5050 5359 4607 4373 3027 2555 2529 2534 2520 2510 2510 2518
     2514 2523 2520 2516 2517 2510 2519 2537 2516 2502 2497 2511
ON:  4365 4627 4016 4775 4223 3986 4537 4058 2122 2105 2099 2104
     2107 2093 2172 13832* 4113 3558 3734 4220 3323 3233 4513 3477
     3887 4394 3557 4922 2125 2111 2110 2108 2093 2096 2118 2090
     2111 2113 2102 2100 2085 2092 2099 2101 2099 2094 2086 2092
```

`*` OFF window 0 includes the 24-dispatch prefill pass; ON window 15
(13832 us) caught a host banding spike — the pair ratio 0.195 is the
banding artifact, not arm behavior. The steady-state tail (last ~19
pairs) is the clean read: OFF ~2.50 ms vs ON ~2.10 ms, ratio ~1.19-1.21.

Paired OFF/ON ratios, in order:
`3.009* 1.711 1.247 1.143 1.062 1.012 1.124 1.112 2.042 1.210 1.199
1.205 1.196 1.205 1.182 0.195* 1.231 1.311 1.253 1.228 1.485 1.414
1.066 1.500 1.299 1.220 1.295 0.888 1.424 1.211 1.198 1.202 1.204
1.197 1.185 1.204 1.191 1.194 1.199 1.198 1.208 1.200 1.200 1.208
1.199 1.195 1.197 1.201`

## Verdict

Falsified dead-end for a speedup sprint: the shipped default is already
the better arm on RADV; there is nothing to change. ~1.4% of decode GPU
time on matched work is already banked by the admission. The December-11
receipt measured +4.16% e2e tok/s for the same arm; this probe does not
measure where the rest of that gain comes from.

## Remaining open lever (for the next sprint)

~16% of the decode window is GPU-idle between dispatches (~240
dispatches/token, ~25 us submission turnaround each on this eGPU path).
That exceeds every per-kernel gap left in the profile. The only past
attempt at the dispatch layer (`rx9070-coalesce`, submission batching)
regressed ~35% e2e and its tree is gone — a correctly-shaped submission
pipelining experiment is the only remaining lever sized to clear a 3%
e2e bar, but it is host-queue work, not a shader arm.

## Evidence

Probe and attribution scripts below; raw `GPU_PROFILE` NDJSON
(`w7y_4mt_prof.ndjson`, 6.1 MB) and window marks
(`w7y_4mt_marks.jsonl`) archived at
`~/scratch/w7y-4m-verify-evidence/` on the measurement host and the
lane's home copy (not `/tmp`, which the host reboot policy clears).

### Probe (`w7y_probe_4m_tok.py`)

```python
#!/usr/bin/env python3
# Per-token interleaved lever probe: MLX_OMARCHY_MULTI_4M_R2S15 toggled every
# token inside ONE decode stream -> both arms see identical host banding.
import json, os, sys, time, hashlib
MODEL = "/home/joshuawarren/models/Qwen3.8-9B-mlx-4Bit"
TOKENS = int(os.environ.get("PROBE_TOKENS","96"))
CTX = 512
MARKS = os.environ.get("PROBE_MARKS","/tmp/w7y_4mt_marks.jsonl")
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler
model, tok = load(MODEL)
ids = tok.encode("The history of France begins in antiquity.")
ids = (ids * (CTX // len(ids) + 1))[:CTX]
sampler = make_sampler(temp=0.0)
mx.random.seed(0)
mf = open(MARKS,"w")
def mark(p):
    mf.write(json.dumps({"t":time.monotonic_ns(),"p":p})+"\n"); mf.flush()
# warmup on arm1
os.putenv("MLX_OMARCHY_MULTI_4M_R2S15","1")
cache = make_prompt_cache(model)
it = generate_step(mx.array(ids), model, prompt_cache=cache, sampler=sampler)
for _ in range(8): next(it)
mx.synchronize()
# measured stream, per-token arm toggle
cache = make_prompt_cache(model)
it = generate_step(mx.array(ids), model, prompt_cache=cache, sampler=sampler)
toks=[]
for i in range(TOKENS):
    arm = i % 2  # 1 -> lever ON (4M), 0 -> OFF
    os.putenv("MLX_OMARCHY_MULTI_4M_R2S15", str(arm))
    mark("tok%d_a%d_start" % (i, arm))
    tid, _ = next(it)
    mark("tok%d_a%d_end" % (i, arm))
    toks.append(int(tid))
mx.synchronize()
sha = hashlib.sha256(b"".join(t.to_bytes(4,"little") for t in toks)).hexdigest()[:16]
print(json.dumps({"toks": TOKENS, "toksha": sha}))
```

### Attribution (`w7y_4mt_attr.py`)

```python
import json
prof, marks = "w7y_4mt_prof.ndjson", "w7y_4mt_marks.jsonl"
names=None; meta=None; disp=[]; subs={}
for line in open(prof):
    try: r=json.loads(line)
    except: continue
    if r["k"]=="meta": meta=r
    elif r["k"]=="kn": names=r["names"]
    elif r["k"]=="d": disp.append(r)
    elif r["k"]=="s": subs[r["s"]]=r["t"]
marks={m["p"]:m["t"] for m in (json.loads(l) for l in open(marks))}
wins=[]
for i in range(96):
    s=marks.get("tok%d_a%d_start"%(i,i%2)); e=marks.get("tok%d_a%d_end"%(i,i%2))
    if s and e: wins.append((i,i%2,s,e))
tot={};cnt={}
for i,arm,s,e in wins:
    for d in disp:
        st=subs.get(d.get("s"))
        if st is None or not(s<=st<=e): continue
        nm=names[d["e"]]; ns=(d["t1"]-d["t0"])*meta["period_ns"]
        k=(arm,nm); tot[k]=tot.get(k,0)+ns; cnt[k]=cnt.get(k,0)+1
for (arm,nm),t in sorted(tot.items(),key=lambda x:(x[0][0],-x[1])):
    if t/1e6>3: print("arm%d %9.1fms n=%5d avg=%6.1fus %s"%(arm,t/1e6,cnt[(arm,nm)],t/cnt[(arm,nm)]/1e3,nm[:70]))
print("--- token counts:", len(wins))
```
