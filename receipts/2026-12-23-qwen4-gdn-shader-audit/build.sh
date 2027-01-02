#!/usr/bin/env bash
# Build orig, nobarrier (batch fix only) and fixed with the repo's glslc flags.
set -euo pipefail
cd "$(dirname "$0")"
python3 - <<'EOF'
s = open("fixed.comp").read()
c = ("      // Every lane must finish reading s_kv before the next step rewrites it.\n"
     "      barrier();\n")
assert s.count(c) == 1
open("nobarrier.comp", "w").write(s.replace(c, ""))
EOF
for v in orig nobarrier fixed; do
  glslc -O --target-env=vulkan1.3 -DGDN_VJP_SAVE=1 "$v.comp" -o "$v.SAVE.spv"
  glslc -O --target-env=vulkan1.3 "$v.comp" -o "$v.BACK.spv"
  spirv-val --target-env vulkan1.3 "$v.SAVE.spv"
  spirv-val --target-env vulkan1.3 "$v.BACK.spv"
  echo "built $v"
done
