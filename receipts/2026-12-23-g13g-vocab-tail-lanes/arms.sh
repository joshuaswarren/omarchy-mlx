# Arm strings for tail_bench. Groups per row of the wide lane passes:
# 256 lanes / (L lanes per subgroup * W/32 subgroups per workgroup).
ll() {
  local n=$1 L=$2 W=$3 d=$4
  local g=$((256 / (L * W / 32)))
  echo "lse:$n=c@ll_max_L${L}W${W}_$d.spv@$g,c@ll_sum_L${L}W${W}_$d.spv@$g,m@ll_merge_$d.spv@1"
}
lse_base() { echo "lse:base=s@lse_base_$1.spv@1"; }
lse_chunk() { echo "lse:chunk=c@lse_chunk_$1.spv@$2,m@lse_comb_$1.spv@1"; }
ll_arms() {
  local L W
  for L in 2 4 8; do
    for W in 32 128; do ll "ll_L${L}W${W}" $L $W $1; done
  done
}
arg_arms() {
  echo "arg:base=s@arg_base_$1.spv@1"
  echo "arg:chunk=c@arg_chunk_$1.spv@$2,m@arg_comb.spv@1"
}
