#!/bin/bash
# wG3 setup on <lab-host>: coreglass venv + local target config
set -euo pipefail
ROOT="${RECEIPT_WS:-$HOME/scratch/wG3-rx9070}"
cd "$ROOT" || { echo "cd failed: $ROOT" >&2; exit 1; }
rm -rf venv
python3 -m venv venv 2>&1 | tail -2
if [ ! -x venv/bin/pip ]; then
  echo "venv without pip; bootstrapping"
  python3 -m venv --without-pip venv
  curl -sS https://bootstrap.pypa.io/get-pip.py -o get-pip.py && venv/bin/python get-pip.py 2>&1 | tail -2
fi
venv/bin/pip install --quiet ./coreglass-src.tar.gz 2>&1 | tail -3
echo "--- coreglass entry ---"
venv/bin/coreglass --help 2>&1 | head -6

mkdir -p ~/.config/coreglass
cat > ~/.config/coreglass/hosts.toml <<'EOF'
[m2-rx9070]
ssh = "local"
env = { VK_ICD_FILENAMES = "/usr/share/vulkan/icd.d/radeon_icd.json", MLX_OMARCHY_FOREIGN_ICD = "/usr/share/vulkan/icd.d/radeon_icd.json", MLX_OMARCHY_ALLOW_NON_APPLE = "1" }
quiet = false
EOF
echo "--- doctor (profiling capability probe) ---"
venv/bin/coreglass doctor m2-rx9070 --json 2>&1 | head -60