#!/usr/bin/env bash
# which switch turns Jay off? count compile dumps per variant (tiny mlx op, Intel ICD only)
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
export MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/intel_icd.json
export MLX_DISABLE_COMPILE=1 MESA_SHADER_CACHE_DISABLE=true
PY=/path/to/venv/bin/python
cd "$PWD" || exit 1
run() {  # label, env...
  local label="$1"; shift
  env INTEL_DEBUG=cs "$@" flock -x /tmp/b60-gpu.lock "$PY" jt.py > jt3.out 2>&1
  echo "$label lines=$(wc -l < jt3.out) jay=$(grep -c 'Jay SIMD' jt3.out) simdlines=$(grep -c -i 'simd' jt3.out) | $(grep -m1 -i 'shader' jt3.out | cut -c1-80)"
}
run default
run INTEL_JAY=0 INTEL_JAY=0
run anv_disable_jay anv_disable_jay=true
run INTEL_DEBUG_nojay INTEL_DEBUG=cs,no-jay
