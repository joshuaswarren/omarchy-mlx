#!/usr/bin/env bash
# B60 only; three arms of the causal Xe16 skip, interleaved three times
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
export MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/intel_icd.json
export MLX_DISABLE_COMPILE=1
cd "${WORKDIR:?}" || exit 1
PY="${VENV:?}/bin/python"
{
for rep in 1 2 3; do
  echo "T128-default"; flock -x /tmp/b60-gpu.lock $PY sdpa_time.py
  echo "T256-causal"; MLX_OMARCHY_XE16_CAUSAL_T256=1 flock -x /tmp/b60-gpu.lock $PY sdpa_time.py
  echo "skip-off"; MLX_OMARCHY_NO_XE16_CAUSAL_SKIP=1 flock -x /tmp/b60-gpu.lock $PY sdpa_time.py
done
} > time.out 2>&1
echo done > time.flag
