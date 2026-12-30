#!/usr/bin/env bash
# usage: nor_model.sh HOSTNAME setup | check | abba TAG MODEL PAIRS BLOCKS NULLS
#   setup  venv from the lab wheel (no GPU)
#   check  differential unit test on the GPU and a short two-arm generation, no speed
#   abba   greedy decode, the flags named in NOR_FLAG at 0 against 1, one process
set -euo pipefail
exec 2>&1
cd "$(dirname "$0")"
[ "$(hostname)" = "$1" ]; shift
if [ "$(hostname)" = jw16-linux ]; then icd=asahi; else icd=aurora; fi
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/${icd}_icd.aarch64.json HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
sha256sum -c --quiet MODEL-SHA256SUMS
py=venv/bin/python
if [ "$1" = setup ]; then
  [ -x $py ] || python3 -m venv venv
  $py -m pip install -q --no-deps --force-reinstall mlx_omarchy-*.whl
  site=$($py -c 'import site; print(site.getsitepackages()[0])')
  # Own wheel first, packaged mlx-lm and tokenizers after it.
  ls -d /usr/lib/omarchy-mlx/venv/lib/python3.*/site-packages > "$site/zz-packaged.pth"
  $py -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, mx.__file__, "mlx_lm", mlx_lm.__version__, mlx_lm.__file__)'
  exit
fi
echo "utc: $(date -u +%FT%TZ) kernel: $(uname -r) boot: $(cat /proc/sys/kernel/random/boot_id) load: $(cut -d' ' -f1-3 /proc/loadavg)"
pacman -Q vulkan-aurora
sha256sum /usr/lib/libvulkan_${icd}.so
$py mlx_provenance.py || { echo NOR-PROVENANCE-FAIL; exit 1; }
if [ "$1" = check ]; then
  model=$2 pairs=$3
  timeout 400 ./omarchy_fused_chain_tests -s -tc="*nibble-or twins are bit-exact*" > chk1.log || { tail -40 chk1.log; echo NOR-CHECK-FAIL; exit 1; }
  grep -E 'not admitted|test cases:|assertions:' chk1.log || true
  ! grep -q 'not admitted' chk1.log || { echo 'a base tile was not admitted'; echo NOR-CHECK-FAIL; exit 1; }
  grep -qE 'test cases: +1 \| +1 passed' chk1.log || { echo NOR-CHECK-FAIL; exit 1; }
  rm -f chk3.json
  timeout 600 $py nor_abba.py --model "$model" --tokens 48 --blocks 1 --null-blocks 0 --pairs "$pairs" --json chk3.json > chk3.log || { cat chk3.log; echo NOR-CHECK-FAIL; exit 1; }
  grep -E '^(mlx|ROUTE|IDS)' chk3.log
  echo "NOR-CHECK-PASS $(date -u +%FT%TZ)"
else
  tag=$2 model=$3 pairs=$4 blocks=$5 nulls=$6
  echo "model $model config sha256 $(sha256sum "$model/config.json" | cut -c1-16)"
  [ ! -e "abba-$tag.json" ] || { echo "abba-$tag.json exists"; exit 1; }
  timeout 1700 $py nor_abba.py --model "$model" --blocks "$blocks" --null-blocks "$nulls" --pairs "$pairs" --json "abba-$tag.json"
  echo "load-after: $(cat /proc/loadavg)"
  echo "NOR-ABBA-DONE $(date -u +%FT%TZ)"
fi
