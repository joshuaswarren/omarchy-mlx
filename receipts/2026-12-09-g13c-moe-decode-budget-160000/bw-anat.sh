#!/usr/bin/env bash
# Command-buffer GPU spans of Inkling-2-Mini plain decode on the 16-inch M1 Max with the MoE decode submission
# budget at 160000 work-groups (MLX_OMARCHY_BATCH_WORK=160000) against the 60000 default, for the 33.3 ms
# per-submission cap. Diagnostics wheel of main ea2f98a (mtpx/venv-diag, GPU profiler compiled in), buffer-mode
# profile (one tick pair per command buffer), chat prompt, 160 tokens, first 32 skipped. buf_spans.py reports the
# decode window: command buffers per token and GPU span percentiles. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
NEW_SHA=ea2f98a1dd5170b8cd670b59326bee6c9556056e
B=$WORK/mtpx
L=$B/logs/bwanat
V=$B/venv-diag
M=$HOME/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
[ "$(cat "$B/diag-build.done" 2>/dev/null)" = "$NEW_SHA diag" ] || { echo "refuse: diag build not done"; exit 1; }
mkdir -p "$L"
rm -f "$L"/*.jsonl
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
cd "$WORK" || exit 1
sha256sum mtp_profile.py buf_spans.py
out=$("$V/bin/python" mlx_provenance.py)
echo "venv-diag: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "${NEW_SHA:0:7}"; then
  echo "provenance failed"
  exit 1
fi
CHAT="Explain in clear technical detail how Apple Silicon unified memory, SIMD group reductions, and speculative \
decoding with multi-token prediction work together to speed up local LLM inference."
for arm in default 160000; do
  envs=()
  [ "$arm" = default ] || envs=("MLX_OMARCHY_BATCH_WORK=$arm")
  echo "== arm $arm load $(cut -d' ' -f1 /proc/loadavg)"
  env "${envs[@]}" MLX_OMARCHY_GPU_PROFILE="$L/$arm.jsonl" MLX_OMARCHY_GPU_PROFILE_DISPATCH=0 timeout 900 \
    "$V/bin/python" -u mtp_profile.py --model "$M" --mode plain --prompt "$CHAT" --tokens 160 --skip 32 \
    --markers "$L/$arm-markers.jsonl" --events "$L/$arm-events.jsonl" 2>&1 | grep -vE "^\[transformers\]" | tail -1
  echo "profile exit ${PIPESTATUS[0]}"
  "$V/bin/python" buf_spans.py "$L/$arm.jsonl" "$L/$arm-markers.jsonl"
done
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg)"
