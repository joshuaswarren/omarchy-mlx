// Extra RMSNorm workgroups stream the next projection's packed weights.
// Each lane owns a scratch word so its reads stay observable without atomics.
layout(set = 0, binding = 2, std430) readonly buffer PackedQ4 {
  uvec4 values[];
} next_q4;
layout(set = 0, binding = 4, std430) writeonly buffer PrefetchSink {
  uint words[];
} sink;

void prefetch_q4() {
  uint lane = (gl_WorkGroupID.x - params.output_size) * gl_WorkGroupSize.x +
      gl_LocalInvocationID.x;
  uint stride = (gl_NumWorkGroups.x - params.output_size) * gl_WorkGroupSize.x;
  uvec4 acc = uvec4(0);
  for (uint i = lane; i < params.aux_size; i += stride) {
    acc ^= next_q4.values[i];
  }
  sink.words[lane] = acc.x ^ acc.y ^ acc.z ^ acc.w;
}
