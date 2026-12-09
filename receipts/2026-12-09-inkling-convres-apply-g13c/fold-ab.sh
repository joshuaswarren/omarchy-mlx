#!/usr/bin/env bash
# wFK: do the coherent last-WG folds cost more than the dispatch they save in Inkling-2-Mini plain decode on the
# 16-inch M1 Max? Diagnostics wheel of main ea2f98a (profiler off). decode_steady.py arms rotate in one process (env
# read at each eval boundary): A = default; B = MLX_OMARCHY_INKLING_CONVRES_FUSED=0 (post-attention and post-MLP
# conv-norm as split + NormApply); C = MLX_OMARCHY_INKLING_ROUTER_FUSED=0 (router scores + separate top-k);
# D = both. 3 prompts, 5 scored rounds of 64 tokens after 8 warm, token digests must match arm A. The guard row
# holds /tmp/m1-gpu.lock.
set -uo pipefail
NEW_SHA=ea2f98a1dd5170b8cd670b59326bee6c9556056e
B=$HOME/scratch/wfk-p2/mtpx
V=$B/venv-diag
D=$B/base
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
[ "$(cat "$B/diag-build.done" 2>/dev/null)" = "$NEW_SHA diag" ] || { echo "refuse: diag build not done"; exit 1; }
cd "$HOME/scratch/wfk-p2" || exit 1
sha256sum decode_steady.py mlx_provenance.py
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
out=$("$V/bin/python" mlx_provenance.py --expect-wheel "$(ls "$D"/dist/mlx_omarchy-*.whl)")
echo "venv-diag: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "${NEW_SHA:0:7}"; then
  echo "provenance failed"
  exit 1
fi
echo "load before $(cut -d' ' -f1-3 /proc/loadavg)"
timeout 1500 "$V/bin/python" -u decode_steady.py --rounds 5 --tokens 64 --warm 8 --trace \
  --ab MLX_OMARCHY_INKLING_CONVRES_FUSED=0 --ab MLX_OMARCHY_INKLING_ROUTER_FUSED=0 \
  --ab MLX_OMARCHY_INKLING_CONVRES_FUSED=0,MLX_OMARCHY_INKLING_ROUTER_FUSED=0 --provenance "$HOME/scratch/wfk-p2/mlx_provenance.py" 2>&1 \
  | grep -vE '^\[notice\]|^\[transformers\]'
echo "decode exit ${PIPESTATUS[0]}"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg)"
