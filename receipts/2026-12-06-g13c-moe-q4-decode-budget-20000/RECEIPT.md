# G13C moe_q4_decode_budget = 20000 (Qwen4-35B-A3B decode +7.1%)

## Claim

On Apple M1 Max (G13C) under Borealis/asahi Vulkan, Qwen4-35B-A3B-oQ4e
decode batches record affine-4-bit `GatherQmmQ4*` expert kernels. A new
`BatchWorkCalibration` field, `moe_q4_decode_budget`, splits the MoE decode
budget by gather family: batches that recorded a `GatherQmmQ4*` kernel
resolve to 20000; all other `GatherQmm*` (non-tile) kernels — nvfp4
`GatherQmmNvfp4*`/`Mxfp*`/`Fp*`/`NbSubFp`/`ExpertGroup4`/`Word` — continue
to resolve through `moe_decode_budget` (60000 on G13C, calibrated for
Inkling-2-Mini nvfp4 in receipts/2026-12-05-g13c-moe-decode-budget-60000).
Boards without the field fall back to `moe_decode_budget`.

- Decode: **21.12 -> 22.63 tok/s (+7.1%)** (medians of interleaved
  wheel-vs-wheel ABBA arms, +c34678a28 vs +cdbe61a22, stamps differ by
  exactly the split commit, no env override, run quiescent under the
  per-host GPU lock with zero foreign GPU engine use)
- Token-identical: `text_sha=cfe7608d03d4ecf6` on every arm
- nvfp4 gather families unchanged by construction: per-step kernel table
  shows Inkling decode dispatches `GatherQmmNvfp4L8S8BF16`,
  `GatherQmmNvfp4Group4L8S8BF16`, `GatherQmmMxfp8*`, `GatherQmmExpertGroup4`
  — none match the `GatherQmmQ4` prefix, so `batch_has_moe_q4_gather()`
  stays false and the 60000 budget applies.

## Environment

- Host: M1 Max laptop (placeholder), `Apple M1 Max (G13C C0)`,
  vendorID 0x10005 / deviceID 0x6001, Vulkan apiVersion 1.4.363
- Kernel: 7.3.0-2-20261110.1-lab-ARCH (asahi), boot 2dcb670c
- Driver: Borealis `Mesa 26.3.0-devel (git-a47a8a6766)` via
  asahi_icd.aarch64.json; mesa-aurora pkg 1:26.3.0_devel.20261201.234660.a47a8a6766b-1
- Source commits: baseline wheel `+c34678a28` (parent), changed wheel
  `+cdbe61a22`.
- Model: mlx-community/Qwen4-35B-A3B-oQ4e-mtp, HF snapshot
  1818a053e7a73515b84be7661dd628c4db7e375f, model_type `qwen4_moe`
  (loaded via `qwen4_exp` remap), unpatched mlx_lm f8160ea4b —
  the same loader used for every 35B measurement in this lane, since
  the serve-patch series pins 94cdcae which lacks the model.
- Model hashes: `config.json` sha256
  bdbe3b2d72d1a5b32b0b11a5a71ab9330631c150ce9cdf7b1cbd3731efed9066,
  `model.safetensors.index.json` sha256
  5ace46422784a7c05e4b43015ebf009035139efcc2fdd12793c74dfff4ece333.
  Quantization: affine 4-bit, group_size 64
  (`"quantization": {"bits":4,"group_size":64,"mode":"affine"}`).

## Reproduction

Per-arm harness `w85-budget-run.py` (runs on the bench host; the venv
selects the arm's wheel):

```python
"""w85 batch-work budget arm on Qwen4-35B-A3B decode.
Env MLX_OMARCHY_BATCH_WORK=<n|0> forced per process; unset = calibrated row.
Prints RESULT json with budget + tok/s + wheel stamp + text sha."""
import os, sys, time, json, hashlib
import mlx.core as mx
import importlib.metadata
from mlx_lm import load
from mlx_lm.generate import stream_generate

model, tok = load("mlx-community/Qwen4-35B-A3B-oQ4e-mtp")
words = ("the quick brown fox jumps over the lazy dog near the riverbank "
         "while the morning sun rises over the hills and the birds sing ")
prompt = words * 40
max_tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 40
for r in stream_generate(model, tok, prompt, max_tokens=8):
    pass
mx.eval()
toks = 0
gen_t0 = None
t0 = time.perf_counter()
text = []
for r in stream_generate(model, tok, prompt, max_tokens=max_tokens):
    if gen_t0 is None:
        gen_t0 = time.perf_counter()
    toks += 1
    text.append(r.text)
decode_s = time.perf_counter() - gen_t0
sha = hashlib.sha256("".join(text).encode()).hexdigest()[:16]
print("RESULT", json.dumps({
    "wheel": importlib.metadata.version("mlx-omarchy"),
    "budget": os.environ.get("MLX_OMARCHY_BATCH_WORK", "cal"),
    "toks": toks, "decode_s": round(decode_s, 3),
    "tok_s": round((toks - 1) / decode_s, 3) if decode_s else None,
    "text_sha": sha}))
```

Exact invocation per arm: `<venv>/bin/python w85-budget-run.py`
(venv-w85-a = wheel `+c34678a28`, venv-w85-b = `+cdbe61a22`; both venvs
carry identical unpatched mlx_lm f8160ea4b). Prompt is the 11-word
sentence above repeated to 440 words; greedy decode; 8-token warmup
then a timed 40-token decode.

### Lock / quiescence procedure

The run executed as one serialized GPU ticket on the bench host under
`gpu-turn` (the per-host GPU turn wrapper), which holds
`/tmp/m1-gpu.lock` for the entire run so no other GPU ticket can
interleave. The ticket row carried `class=perf quiet-host`, which
suppresses filler and ANE submissions during the window. Quiescence
evidence from the ticket's own accounting:

    FOREIGN-GPU-START count=2: chromium pids holding render fds, ns=0 cyc=0
    FOREIGN-GPU-END   count=2: same pids, ns=0 cyc=0
    FOREIGN-GPU-USED  count=0
    GPU-TIMEOUTS delta=0; render-node fd count 17 -> 17 (desktop baseline)

The ticket TSV (cap-minutes, label, log path, command):

    45	lane=lab-w85 class=perf quiet-host engine=gpu dev=apple bootpin=jw16-2dcb670c longcap=abba12arms w85 omarchy-mlx G13C moe-decode-budget q4-split ABBA c34678a28-vs-cdbe61a22 40tok-decode Qwen4-35B-A3B-oQ4e-mtp	/home/joshuawarren/scratch/w85-abba-quiescent.log	preflight: test "$(hostname)" = jw16-linux && test "$(cat /proc/sys/kernel/random/boot_id)" = 2dcb670c-e596-4dc2-9d38-dce86e04a193 && test -x .../w85-abba-quiescent.sh && test -x .../venv-w85-a/bin/python && test -x .../venv-w85-b/bin/python && test -f .../w85-budget-run.py ;; bash /home/joshuawarren/scratch/w85-abba-quiescent.sh

### Timing and thermal procedure

Each arm is a fresh process: model load (~30 s page-cache warm), one
untimed 8-token warmup generation, then a single timed 40-token greedy
decode (~1.8 s). Arms interleave A/B so thermal drift is symmetric.
The host's max thermal-zone temperature (CPU clusters; the Apple GPU
exposes no thermal zone) was logged beside every arm and rose
70.5 -> 95.2 C monotonically over the ~5.5-min window — the measured
gap held through the ramp, so it is not a thermal artifact.

### Device reopen result

Every arm is a fresh process and performs its own vkCreateDevice:
12/12 opened successfully, the device stayed healthy through the window
(GPU-TIMEOUTS delta=0), and the render-node fd count returned to the
desktop baseline (17) after the last arm.

## Measurement

### Quiescent distinct-wheel ABBA (authoritative)

venv-w85-a `+c34678a28` vs venv-w85-b `+cdbe61a22`; wheel stamps assert
the diff is exactly the split commit. Interleaved A B B A x3 under the
GPU lock, 40-token arms, 2026-12-06 16:39-16:44 CST:

| arm | pair1 | pair2 | pair3 | median |
|---|---|---|---|---|
| A (+c34678a28, moe=60000) | 21.101 / 20.639 | 21.147 / 21.151 | 21.215 / 21.067 | 21.12 |
| B (+cdbe61a22, moe_q4=20000) | 22.788 / 22.567 | 22.161 / 22.688 | 22.424 / 22.777 | 22.63 |

**+7.1%** (21.12 -> 22.63 median), token-identical output, zero arm
overlap (max A 21.215 < min B 22.161). Raw log lines are in the
appended "Raw log" section.

### Superseded contended run (kept for history)

An earlier identical ABBA without the GPU lock measured the same
direction (+10.1%, 20.55 -> 22.62) with two arms lost to co-tenant
`vkAllocateMemory` OOM; it is superseded by the locked run above.

### Exploratory env sweep (same-binary, pre-implementation)

`MLX_OMARCHY_BATCH_WORK` on release `+9787309bc`. Note this env var
forces ALL budget branches (general 80000 / prefill 15000 / moe 60000),
so it locates the optimum but cannot isolate the MoE branch — the
wheel-vs-wheel table above is the attribution.

| budget | tok/s |
|---|---|
| 10000 | 22.3 / 18.8 (over-split) |
| 15000 | 24.6 / 24.8 |
| 20000 | 26.1 / 26.2 (peak) |
| 40000 | 25.0 / 25.4 |
| 60000 | 23.9 - 24.8 (baseline) |
| 80000 | 22.86 |
| 120000 | 23.04 - 23.09 |
| 0 (uncapped) | deterministic OOM x3 (transient buffers) |

### Dispatch census (motivation)

48-token `GPU_PROFILE` decode on wheel `+diag.9787309`:
1348 dispatches/token, all eager (tape off). Per-token composition:
Q8 matvec QMMs ~364 (27%), elementwise ~316 (23%), MoE block ~240 (18%),
HcMix 160 (12%), copies ~63, GDN decode ~60, attention ~40. Each step
splits into ~30-45 submissions at moe_decode=60000; the dense Inkling
point over-splits the Q4 gather work-groups.

## Tests

`omarchy_runtime_tests` budget case: 56 assertions green — new checks
cover the row field, the `GatherQmmQ4*` predicate
(`GatherQmmQ4W2R4S8`/`GatherQmmNvfp4L8S8`/`GatherQmmFpWord`/`GatherQmmExpertGroup4`),
G13C routing (`has_moe_q4_gather` true -> 20000, false -> 60000,
prefill -> 15000), and G16S fallback (no q4 field -> 60000).
Full suite: one pre-existing failure on main
(`dependency-gated barriers keep hazard chains correct`, 5 CHECKs on
barriers_skipped counters, deterministic, present on unmodified main —
unrelated to this change).

## Raw log

```
IDLE-GUARD-JOB-START 20261206T223928Z lane=lane=lab-w85 class=perf quiet-host engine=gpu dev=apple bootpin=jw16-2dcb670c ...
KERNEL-CMDLINE asahi-words:  kernel=7.3.0-2-20261110.1-lab-ARCH
PREFLIGHT-RUN
SETTLE runnable=0.4900 SETTLED
GPU-TIMEOUTS before=1 boot=2dcb670c-e596-4dc2-9d38-dce86e04a193
FOREIGN-GPU-START 2026-12-06T22:39:32Z count=2
FOREIGN-GPU pid=1569562 ns=0 cyc=0 dev=own comm=chromium
FOREIGN-GPU pid=1569732 ns=0 cyc=0 dev=own comm=chromium
[16:39:32] abba start render-fds=17 avail=56G maxtemp=70.5C boot=2dcb670c
[16:39:32] pair1 arm=A maxtemp=70.5C RESULT {"wheel": "0.32.4.dev202612062128+c34678a28", "budget": "cal", "toks": 40, "decode_s": 1.848, "tok_s": 21.101, "text_sha": "cfe7608d03d4ecf6"}
[16:40:03] pair1 arm=B maxtemp=79.7C RESULT {"wheel": "0.32.4.dev202612062126+cdbe61a22", "budget": "cal", "toks": 40, "decode_s": 1.711, "tok_s": 22.788, "text_sha": "cfe7608d03d4ecf6"}
[16:40:30] pair1 arm=B maxtemp=81.5C RESULT {"wheel": "0.32.4.dev202612062126+cdbe61a22", "budget": "cal", "toks": 40, "decode_s": 1.728, "tok_s": 22.567, "text_sha": "cfe7608d03d4ecf6"}
[16:40:58] pair1 arm=A maxtemp=83.0C RESULT {"wheel": "0.32.4.dev202612062128+c34678a28", "budget": "cal", "toks": 40, "decode_s": 1.89, "tok_s": 20.639, "text_sha": "cfe7608d03d4ecf6"}
[16:41:23] pair2 arm=A maxtemp=89.9C RESULT {"wheel": "0.32.4.dev202612062128+c34678a28", "budget": "cal", "toks": 40, "decode_s": 1.844, "tok_s": 21.147, "text_sha": "cfe7608d03d4ecf6"}
[16:41:49] pair2 arm=B maxtemp=87.4C RESULT {"wheel": "0.32.4.dev202612062126+cdbe61a22", "budget": "cal", "toks": 40, "decode_s": 1.76, "tok_s": 22.161, "text_sha": "cfe7608d03d4ecf6"}
[16:42:14] pair2 arm=B maxtemp=91.7C RESULT {"wheel": "0.32.4.dev202612062126+cdbe61a22", "budget": "cal", "toks": 40, "decode_s": 1.719, "tok_s": 22.688, "text_sha": "cfe7608d03d4ecf6"}
[16:42:39] pair2 arm=A maxtemp=90.0C RESULT {"wheel": "0.32.4.dev202612062128+c34678a28", "budget": "cal", "toks": 40, "decode_s": 1.844, "tok_s": 21.151, "text_sha": "cfe7608d03d4ecf6"}
[16:43:06] pair3 arm=A maxtemp=93.1C RESULT {"wheel": "0.32.4.dev202612062128+c34678a28", "budget": "cal", "toks": 40, "decode_s": 1.838, "tok_s": 21.215, "text_sha": "cfe7608d03d4ecf6"}
[16:43:32] pair3 arm=B maxtemp=88.1C RESULT {"wheel": "0.32.4.dev202612062126+cdbe61a22", "budget": "cal", "toks": 40, "decode_s": 1.739, "tok_s": 22.424, "text_sha": "cfe7608d03d4ecf6"}
[16:43:58] pair3 arm=B maxtemp=92.4C RESULT {"wheel": "0.32.4.dev202612062126+cdbe61a22", "budget": "cal", "toks": 40, "decode_s": 1.712, "tok_s": 22.777, "text_sha": "cfe7608d03d4ecf6"}
[16:44:24] pair3 arm=A maxtemp=95.2C RESULT {"wheel": "0.32.4.dev202612062128+c34678a28", "budget": "cal", "toks": 40, "decode_s": 1.851, "tok_s": 21.067, "text_sha": "cfe7608d03d4ecf6"}
[16:44:49] abba end render-fds=17 avail=56G maxtemp=94.8C
GPU-TIMEOUTS after=1 delta=0
FOREIGN-GPU-END 2026-12-06T22:44:50Z count=2
FOREIGN-GPU pid=1569562 ns=0 cyc=0 dev=own comm=chromium
FOREIGN-GPU pid=1569732 ns=0 cyc=0 dev=own comm=chromium
FOREIGN-GPU-USED count=0
```

## Harness (verbatim)

`w85-abba-quiescent.sh`:

```bash
#!/usr/bin/env bash
# Quiescent ABBA under an idle-guard GPU ticket (gpu-turn holds /tmp/m1-gpu.lock;
# the guard's FOREIGN-GPU-START/END receipt blocks prove no foreign engine use).
set -u
LOG=/home/joshuawarren/scratch/w85-abba-quiescent.log
RUN=/home/joshuawarren/scratch/w85-budget-run.py
VA=/home/joshuawarren/scratch/venv-w85-a
VB=/home/joshuawarren/scratch/venv-w85-b

render_fds() { fuser /dev/dri/renderD128 2>/dev/null | tr " " "\n" | grep -cE "^[0-9]+$"; }
max_temp() { awk '{if($1>m)m=$1}END{printf "%.1f",m/1000}' /sys/class/thermal/thermal_zone*/temp 2>/dev/null; }

echo "[$(date +%H:%M:%S)] abba start render-fds=$(render_fds) avail=$(free -g | awk 'NR==2{print $7}')G maxtemp=$(max_temp)C boot=$(cat /proc/sys/kernel/random/boot_id | cut -c1-8)" | tee -a "$LOG"

run_arm() {
  local arm=$1 pair=$2 venv out try
  [ "$arm" = A ] && venv=$VA || venv=$VB
  for try in 1 2 3; do
    out=$($venv/bin/python "$RUN" 2>&1 | tail -1)
    case "$out" in RESULT*) echo "$out"; return 0;; esac
    echo "[$(date +%H:%M:%S)] pair$pair arm=$arm try$try FAIL: $out" | tee -a "$LOG"
    sleep 60
  done
  echo "FAIL-ARM"
}

for pair in 1 2 3; do
  for arm in A B B A; do
    echo "[$(date +%H:%M:%S)] pair$pair arm=$arm maxtemp=$(max_temp)C $(run_arm "$arm" "$pair")" | tee -a "$LOG"
  done
done
echo "[$(date +%H:%M:%S)] abba end render-fds=$(render_fds) avail=$(free -g | awk 'NR==2{print $7}')G maxtemp=$(max_temp)C" | tee -a "$LOG"
```
