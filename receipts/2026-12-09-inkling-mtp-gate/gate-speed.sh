#!/usr/bin/env bash
# wFK: Inkling-2-Mini MTP with the plain-decode gate vs main's MTP, 16-inch M1 Max, diagnostics wheel of main
# ea2f98a (profiler off). A = venv-diag's mlx_lm (main's MTP patch); B = the same mlx_lm with gate_mtp.py as
# mlx_lm/models/inkling2/mtp.py, loaded through PYTHONPATH. gate_speed.py runs 8 prompts x 256 greedy tokens, plain
# and MTP in each process; runs go A B B A. The row refuses unless A's and B's mtp.py differ, and each leg's
# gate_speed.py refuses unless it imported that leg's mtp.py (sha256). The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
NEW_SHA=ea2f98a1dd5170b8cd670b59326bee6c9556056e
B=$HOME/scratch/wfk-p2/mtpx
V=$B/venv-diag
D=$B/base
O=$B/gate-mlxlm
L=$B/logs/gate
M=$HOME/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
[ "$(cat "$B/diag-build.done" 2>/dev/null)" = "$NEW_SHA diag" ] || { echo "refuse: diag build not done"; exit 1; }
cd "$HOME/scratch/wfk-p2" || exit 1
SITE=$(ls -d "$V"/lib/python3*/site-packages)
mkdir -p "$O" "$L"
rm -f "$L"/*.jsonl
rsync -a --delete --bwlimit=40000 "$SITE/mlx_lm/" "$O/mlx_lm/" || exit 1
cp gate_mtp.py "$O/mlx_lm/models/inkling2/mtp.py" || exit 1
sha256sum gate_speed.py
A_SHA=$(sha256sum < "$SITE/mlx_lm/models/inkling2/mtp.py" | cut -d' ' -f1)
B_SHA=$(sha256sum < gate_mtp.py | cut -d' ' -f1)
O_SHA=$(sha256sum < "$O/mlx_lm/models/inkling2/mtp.py" | cut -d' ' -f1)
echo "A mtp.py $A_SHA (venv-diag), B mtp.py $B_SHA (gate_mtp.py), overlay copy $O_SHA"
[ "$A_SHA" != "$B_SHA" ] || { echo "refuse: A and B mtp.py are the same file"; exit 1; }
[ "$O_SHA" = "$B_SHA" ] || { echo "refuse: the overlay does not hold gate_mtp.py"; exit 1; }
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
out=$("$V/bin/python" mlx_provenance.py --expect-wheel "$(ls "$D"/dist/mlx_omarchy-*.whl)")
echo "venv-diag: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "${NEW_SHA:0:7}"; then
  echo "provenance failed"
  exit 1
fi
i=0
for leg in A B B A; do
  i=$((i + 1))
  echo "== run $i leg $leg load $(cut -d' ' -f1 /proc/loadavg)"
  if [ "$leg" = B ]; then
    PYTHONPATH=$O timeout 1200 "$V/bin/python" -u gate_speed.py --model "$M" --tokens 256 \
      --expect-mtp-sha256 "$B_SHA" 2>&1 | grep -vE "^\[transformers\]" | tee "$L/run$i-$leg.jsonl"
  else
    timeout 1200 "$V/bin/python" -u gate_speed.py --model "$M" --tokens 256 \
      --expect-mtp-sha256 "$A_SHA" 2>&1 | grep -vE "^\[transformers\]" | tee "$L/run$i-$leg.jsonl"
  fi
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "refuse: leg $leg run $i failed"; exit 1; }
done
echo "== exit load after $(cut -d' ' -f1-3 /proc/loadavg)"
