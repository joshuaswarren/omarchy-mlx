#!/usr/bin/env bash
# Inkling-2-Mini plain decode on the 16-inch M1 Max against the G13C MoE decode submission budget, second pass:
# default (moe_decode_budget 60000); MLX_OMARCHY_BATCH_WORK = 160000 / 200000 / 0 (uncapped). One process per arm
# (the budget is read once per process), two passes, the second in reverse order. Each process: decode_steady.py,
# 3 prompts, 8 warm tokens, 3 rounds of 64 tokens, plus --trace for dispatches and submissions per token. Wheel:
# cra/venv (ffc7a50). System Vulkan ICD. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
HEAD_SHA=ffc7a501bdea665fdaa69bd02d467311ad1ea7cb
V=$WORK/cra/venv
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
sha256sum decode_steady.py mlx_provenance.py check_digests.py
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
out=$("$V/bin/python" mlx_provenance.py)
echo "venv: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "${HEAD_SHA:0:7}"; then
  echo "provenance failed"
  exit 1
fi
arms=(default BATCH_WORK=160000 BATCH_WORK=200000 BATCH_WORK=0)
order=("${arms[@]}")
for ((i = ${#arms[@]} - 1; i >= 0; i--)); do
  order+=("${arms[i]}")
done
n=0
for arm in "${order[@]}"; do
  n=$((n + 1))
  envs=()
  [ "$arm" = default ] || envs=("MLX_OMARCHY_$arm")
  log=$WORK/bw2-$n.log
  echo "== arm $arm load $(cut -d' ' -f1-3 /proc/loadavg)"
  env "${envs[@]}" timeout 600 "$V/bin/python" -u decode_steady.py --rounds 3 --tokens 64 --warm 8 --trace \
    --provenance "$WORK/mlx_provenance.py" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]' > "$log"
  rc=${PIPESTATUS[0]}
  echo "decode exit $rc" >> "$log"
  grep -E '^(chat|code|eng) \| A |^trace arm A' "$log"
  echo "decode exit $rc"
done
python3 check_digests.py "$WORK"/bw2-*.log
python3 -c 'import glob, json, sys
d = {}
for f in sorted(glob.glob(sys.argv[1] + "/bw2-*.log")):
    for line in open(f):
        if line.startswith("{\"round\""):
            r = json.loads(line)
            d.setdefault(r["prompt"], set()).add(r["digest"])
print("digests per prompt across all processes:", {p: len(v) for p, v in sorted(d.items())})' "$WORK"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg)"
