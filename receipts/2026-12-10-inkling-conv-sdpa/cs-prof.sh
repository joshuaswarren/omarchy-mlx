#!/usr/bin/env bash
# #2114 on the 16-inch M1 Max: why Inkling-2-Mini decode is slower with mx.fast.inkling_conv_sdpa_decode although it
# has 40 fewer waves per token. Diagnostics wheel of CS_SHA (GPU profiler compiled in, built on the 13-inch M1) in
# cra/venv-csd with mlx-lm 0.32.0 and the CS tree's patch series (cra/csb). Per arm (d default, e
# MLX_OMARCHY_INKLING_CONV_SDPA=0): a buffer-mode GPU profile (GPU busy and span per token) and a dispatch-mode
# profile (per-kernel GPU durations; the timestamps slow each token) of mtp_profile.py's plain greedy decode
# (chat prompt, 96 tokens, first 32 skipped), each analyzed by profile_analyze.py. Exit 1 when a step fails.
set -uo pipefail
: "${WORK:=$HOME/scratch/work}"
B=$WORK/cra
V=$B/venv-csd
CS_SHA=8b17dcfcb6f268ef8f8b39134570ecb8b2ed5d9d
ARM=MLX_OMARCHY_INKLING_CONV_SDPA=0
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
M=$HOME/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62
L=$WORK/cs-prof
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
[ -d "$M" ] || { echo "refuse: no model snapshot at $M"; exit 1; }
test "$(git -C "$B/csb" rev-parse HEAD)" = "$CS_SHA" || { echo "refuse: cra/csb is not at $CS_SHA"; exit 1; }
sha256sum mtp_profile.py profile_analyze.py mlx_provenance.py rbw/*+diag."${CS_SHA:0:7}"-*.whl || exit 1
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
mkdir -p "$L"
w=$(ls rbw/mlx_omarchy-*+diag."${CS_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
s=$(ls rbw/mlx-*+diag."${CS_SHA:0:7}"-py3-none-any.whl)
if [ ! -e "$V" ]; then
  python3 -m venv --system-site-packages "$V" || exit 1
  printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
    > "$V/lib/python3.14/site-packages/omarchy-system-deps.pth"
  "$V/bin/python" -m pip install -q --no-deps "$w" "$s" "$LMWHL" 2>&1 | grep -v '^\[notice\]'
  (cd "$B/csb" && bash scripts/apply-mlx-lm-patches.sh "$V") > "$L/apply.log" 2>&1
  tail -1 "$L/apply.log"
  if grep -q "does not apply" "$L/apply.log"; then
    echo "refuse: patch series did not apply"
    exit 1
  fi
fi
out=$("$V/bin/python" mlx_provenance.py --expect-wheel "$w")
echo "venv-csd: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+diag.${CS_SHA:0:7}"; then
  echo "provenance failed"
  exit 1
fi
CHAT="Explain in clear technical detail how Apple Silicon unified memory, SIMD group reductions, and speculative \
decoding with multi-token prediction work together to speed up local LLM inference."
for arm in d e; do
  if [ "$arm" = e ]; then envs=("$ARM"); else envs=(); fi
  for mode in buf disp; do
    if [ "$mode" = buf ]; then penv=(MLX_OMARCHY_GPU_PROFILE_DISPATCH=0); else penv=(); fi
    p=$L/$mode-$arm
    rm -f "$p.jsonl" "$p-markers.jsonl" "$p-events.jsonl"
    echo "== $mode profile arm $arm load $(cut -d' ' -f1-3 /proc/loadavg)"
    env "${envs[@]}" "${penv[@]}" MLX_OMARCHY_GPU_PROFILE="$p.jsonl" timeout 900 "$V/bin/python" -u mtp_profile.py \
      --model "$M" --mode plain --prompt "$CHAT" --tokens 96 --skip 32 --markers "$p-markers.jsonl" \
      --events "$p-events.jsonl" > "$p-run.log" 2>&1
    rc=$?
    tail -3 "$p-run.log"
    echo "profile exit $rc"
    [ "$rc" = 0 ] || exit 1
    python3 profile_analyze.py "$p.jsonl" --markers "$p-markers.jsonl" --top 400 > "$p-analyze.log" 2>&1 || exit 1
    sed -n '/GPU busy fraction/,/top kernels/p' "$p-analyze.log" | head -4
    grep -E 'decode: dispatches' "$p-analyze.log"
    grep -E '^   (SdpaDecodeSingleMs|InklingQkvrNorm|InklingRelLogitsMask)' "$p-analyze.log"
  done
done
echo "== done"
