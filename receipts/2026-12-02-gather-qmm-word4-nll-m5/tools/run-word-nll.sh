#!/bin/bash
# Teacher-forced NLL A/B for the gather_qmm word routes on the M5 (G17C), for the WORD / WORD2 default-on decision.
# Model: mlx-community/Qwen3.5-35B-A3B-4bit (256 experts, affine 4-bit group 64, bf16), decode m == 1.
# Arms: D4 default, W4 MLX_OMARCHY_GATHER_QMM_WORD=1, D4b default again (determinism);
#       D2 / W2: the same model with every expert re-quantized in memory to 2-bit group 64, default vs WORD2=1.
# 48 prefixes x 64 steps = 3072 scored positions per arm; bound +-0.02 nats (the H91 threshold).
# Usage: run-word-nll.sh TREE OUTDIR
set -uo pipefail
TREE=$1 O=$2
D=$HOME/wdn/nll
MODEL=$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.5-35B-A3B-4bit-sync
P=/opt/inkling-venv/bin/python3
[ -e "$O" ] && { echo "ABORT: $O exists"; exit 1; }
mkdir -p "$O"
L=$O/run.log
say() { echo "NLL $*" | tee -a "$L"; }
export PYTHONPATH=$TREE VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
say "start $(date -u +%FT%TZ) kernel=$(uname -r) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id) load1=$(cut -d' ' -f1 /proc/loadavg)"
say "tree $TREE mlx $("$P" -m mlx --version 2>&1 | grep -v '^\[omarchy\]') libmlx $(sha256sum "$TREE/mlx/lib/libmlx.so" | cut -c1-16)"
say "nll_pair $(sha256sum "$D/nll_pair.py" | cut -c1-16) nll_cmp $(sha256sum "$D/nll_cmp.py" | cut -c1-16) text $(sha256sum "$D/wiki10.txt" | cut -c1-16)"
# shellcheck disable=SC2086
for arm in ${ARMS:-D4 W4 D4b D2 W2}; do
  case $arm in
    D4|D4b) envv=(MLX_AB_UNUSED=1); rq=() ;;
    W4) envv=(MLX_OMARCHY_GATHER_QMM_WORD=1); rq=() ;;
    D2) envv=(MLX_AB_UNUSED=1); rq=(--requant-experts 2:64) ;;
    W2) envv=(MLX_OMARCHY_GATHER_QMM_WORD2=1); rq=(--requant-experts 2:64) ;;
  esac
  say "== arm $arm env ${envv[*]} ${rq[*]} $(date -u +%T) memfree_g=$(free -g | awk '/^Mem/{print $7}')"
  env "${envv[@]}" timeout 3000 "$P" "$D/nll_pair.py" "$MODEL" "$D/wiki10.txt" "$O/$arm.npz" --prefixes 48 --first 0 "${rq[@]}" \
    > "$O/$arm.out" 2> "$O/$arm.err"
  say "arm $arm rc=$? $(grep -a -E 'NLL mean|REQUANT' "$O/$arm.out" | tr '\n' ' ' | cut -c1-260)"
done
for c in "W4 D4" "D4b D4" "W2 D2"; do
  read -r x y <<< "$c"
  [ -f "$O/$x.npz" ] && [ -f "$O/$y.npz" ] || continue
  say "compare $x minus $y"
  "$P" "$D/nll_cmp.py" "$O/$x.npz" "$O/$y.npz" --label "$x minus $y" --bound 0.02 2>&1 | tee -a "$L"
done
say "end $(date -u +%FT%TZ)"
