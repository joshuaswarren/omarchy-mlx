#!/usr/bin/env bash
# Inkling-2-Mini chat prompt on the 16-inch M1 Max with the #2114 wheel (cra/venv-rpc): cs_dbg2.py's decode variants
# for the default arm (d) and for MLX_OMARCHY_INKLING_CONV_SDPA=0 (e), each against e's synchronous tokens from
# cs-dbg.sh (cs-dbg-e.jsonl). Shows which part of the pipelined greedy decode changes d's tokens.
set -uo pipefail
: "${WORK:=$HOME/scratch/work}"
V=$WORK/cra/venv-rpc
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
sha256sum cs_dbg2.py decode_steady.py cs-dbg-e.jsonl
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
for arm in d e; do
  if [ "$arm" = e ]; then envs=(MLX_OMARCHY_INKLING_CONV_SDPA=0); else envs=(); fi
  env "${envs[@]}" timeout 600 "$V/bin/python" -u cs_dbg2.py cs-dbg-e.jsonl > "$WORK/cs-dbg2-$arm.jsonl" 2> "$WORK/cs-dbg2-$arm.err"
  echo "$arm exit $?"
  python3 -c 'import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    print(sys.argv[2], r["variant"], "first_diff", r["first_diff"])' "$WORK/cs-dbg2-$arm.jsonl" "$arm"
done
echo "== done"
