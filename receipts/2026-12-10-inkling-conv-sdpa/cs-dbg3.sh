#!/usr/bin/env bash
# Inkling-2-Mini chat prompt on the 16-inch M1 Max with the #2114 wheel (cra/venv-rpc), split prefill: cs_dbg3.py's
# plain, hold and check runs for the default arm (d) and, as a control, for MLX_OMARCHY_INKLING_CONV_SDPA=0 (e),
# against e's synchronous tokens from cs-dbg.sh (cs-dbg-e.jsonl).
set -uo pipefail
: "${WORK:=$HOME/scratch/work}"
V=$WORK/cra/venv-rpc
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
sha256sum cs_dbg3.py decode_steady.py cs-dbg-e.jsonl
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
for arm in d e; do
  if [ "$arm" = e ]; then envs=(MLX_OMARCHY_INKLING_CONV_SDPA=0); else envs=(); fi
  env "${envs[@]}" timeout 600 "$V/bin/python" -u cs_dbg3.py cs-dbg-e.jsonl > "$WORK/cs-dbg3-$arm.jsonl" 2> "$WORK/cs-dbg3-$arm.err"
  echo "$arm exit $?"
  sed "s/^/$arm /" "$WORK/cs-dbg3-$arm.jsonl"
done
echo "== done"
