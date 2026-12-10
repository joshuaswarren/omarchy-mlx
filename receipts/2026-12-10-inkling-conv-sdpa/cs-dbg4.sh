#!/usr/bin/env bash
# Inkling-2-Mini chat prompt on the 16-inch M1 Max with the #2114 wheel (cra/venv-rpc): cs_dbg4.py captures the first
# fused decode-attention call that differs from the unfused chain after a split prefill (cs-call.npz) and searches
# one-ulp changes of the chain's intermediates for the one that reproduces the fused output.
set -uo pipefail
: "${WORK:=$HOME/scratch/work}"
V=$WORK/cra/venv-rpc
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
sha256sum cs_dbg4.py decode_steady.py
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
timeout 900 "$V/bin/python" -u cs_dbg4.py "$WORK/cs-call.npz" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]'
echo "exit ${PIPESTATUS[0]}"
echo "== done"
