#!/usr/bin/env bash
# Inkling-2-Mini on the 16-inch M1 Max with the #2114 wheel (cra/venv-rpc from cs-ab.sh): why the pipelined decode of
# the default arm emits other chat tokens than MLX_OMARCHY_INKLING_CONV_SDPA=0 and runs slower. One process per arm
# runs cs_dbg.py (64 tokens per prompt, synchronous and pipelined) with MLX_OMARCHY_KV_TRACE=1:
#   d  default (the fused decode attention)
#   e  MLX_OMARCHY_INKLING_CONV_SDPA=0
#   dk MLX_OMARCHY_KV_DIRECT=0 (the cache update keeps its paste dispatch)
#   ek MLX_OMARCHY_INKLING_CONV_SDPA=0 MLX_OMARCHY_KV_DIRECT=0
# Then per prompt: the first token index where each run differs from e's synchronous tokens, the pipelined ms per
# token, and the KV-direct windows that wrote in place against those that copied the cache first.
set -uo pipefail
: "${WORK:=$HOME/scratch/work}"
V=$WORK/cra/venv-rpc
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
sha256sum cs_dbg.py decode_steady.py mlx_provenance.py
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
"$V/bin/python" mlx_provenance.py | grep -E '"(verified|dist_version)"' | tr -d '\n '
echo
for arm in d e dk ek; do
  case "$arm" in
    d) envs=() ;;
    e) envs=(MLX_OMARCHY_INKLING_CONV_SDPA=0) ;;
    dk) envs=(MLX_OMARCHY_KV_DIRECT=0) ;;
    *) envs=(MLX_OMARCHY_INKLING_CONV_SDPA=0 MLX_OMARCHY_KV_DIRECT=0) ;;
  esac
  env "${envs[@]}" MLX_OMARCHY_KV_TRACE=1 timeout 600 "$V/bin/python" -u cs_dbg.py "$arm" 64 \
    > "$WORK/cs-dbg-$arm.jsonl" 2> "$WORK/cs-dbg-$arm.err"
  echo "$arm exit $?"
done
python3 - "$WORK" <<'PY'
import json, pathlib, re, sys
w = pathlib.Path(sys.argv[1])
runs = {}
for arm in ("d", "e", "dk", "ek"):
    for line in (w / f"cs-dbg-{arm}.jsonl").read_text().splitlines():
        r = json.loads(line)
        runs[(arm, r["prompt"])] = r
    seg, counts = None, {}
    for line in (w / f"cs-dbg-{arm}.err").read_text(errors="replace").splitlines():
        m = re.match(r"MARK \S+ (\S+) (sync|async|end)", line)
        if m:
            seg = None if m.group(2) == "end" else (m.group(1), m.group(2))
            continue
        m = re.search(r"\[kv-inplace\] env=\d donatable=(\d) data_uses=(-?\d+)", line)
        if m and seg:
            key = (arm,) + seg + (m.group(1),)
            counts[key] = counts.get(key, 0) + 1
    for (a, p, mode, don), c in sorted(counts.items()):
        print(f"kv-inplace {a} {p} {mode}: donatable={don} x{c}")


def first_diff(x, y):
    return next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)


for p in ("chat", "code", "eng"):
    ref = runs[("e", p)]["sync"]
    print(f"{p} (prompt {runs[('e', p)]['prompt_len']} tokens): first index differing from e sync")
    for arm in ("d", "e", "dk", "ek"):
        r = runs[(arm, p)]
        print(f"  {arm}: sync {first_diff(ref, r['sync'])} async {first_diff(ref, r['async'])} "
              f"async ms/token {r['async_ms']}")
PY
echo "== done"
