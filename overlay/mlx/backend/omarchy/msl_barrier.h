// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// The barriers of a translated Metal kernel.
//
// GLSL's plain barrier() orders workgroup memory only: glslang and glslc both
// write OpControlBarrier with AcquireRelease | WorkgroupMemory (0x108). A
// Metal kernel that passes mem_flags::mem_device asks for its buffer writes to
// be ordered, so that barrier has to name buffer memory. controlBarrier() of
// GL_KHR_memory_scope_semantics does, in one instruction, the same one the
// metal2vk route compiles to.
//
//   mem_threadgroup, mem_none      barrier()             0x108
//   mem_device                     controlBarrier(...)   0x48
//   mem_device | mem_threadgroup   controlBarrier(...)   0x148
//
// mem_none is a barrier without a memory. Vulkan refuses ordered semantics
// that name none, so it takes the workgroup form, as metal2vk's does.
// simdgroup_barrier is the same with the subgroup as its scope.
//
// Text in, text out, so that a host test exercises what the translator does.

#pragma once

#include <regex>
#include <string>

namespace mlx::core::omarchy {

// Rewrites each barrier whose argument is spelled with mem_flags::mem_none,
// mem_device and mem_threadgroup. Any other argument (a variable, another
// memory) is left as it is, and the kernel is refused later on that name.
inline std::string lower_msl_barriers(const std::string& source) {
  static const std::regex call(
      R"(\b(threadgroup|simdgroup)_barrier\s*\(\s*)"
      R"((mem_flags::mem_(?:none|device|threadgroup))"
      R"((?:\s*\|\s*mem_flags::mem_(?:none|device|threadgroup))*)\s*\))");
  std::string out;
  auto rest = source.cbegin();
  for (std::sregex_iterator it(source.begin(), source.end(), call), end;
       it != end;
       ++it) {
    const std::string flags = (*it)[2];
    const bool device = flags.find("mem_device") != std::string::npos;
    const bool shared =
        !device || flags.find("mem_threadgroup") != std::string::npos;
    const bool workgroup = (*it)[1] == "threadgroup";
    out.append(rest, (*it)[0].first);
    if (workgroup && !device) {
      out += "barrier()";
    } else {
      const std::string scope =
          workgroup ? "gl_ScopeWorkgroup" : "gl_ScopeSubgroup";
      out += "controlBarrier(" + scope + ", " + scope + ", ";
      out += device ? "gl_StorageSemanticsBuffer" : "";
      out += device && shared ? " | " : "";
      out += shared ? "gl_StorageSemanticsShared" : "";
      out += ", gl_SemanticsAcquireRelease)";
    }
    rest = (*it)[0].second;
  }
  out.append(rest, source.cend());
  return out;
}

// True when the text needs GL_KHR_memory_scope_semantics.
inline bool uses_scoped_barrier(const std::string& glsl) {
  return glsl.find("controlBarrier(") != std::string::npos;
}

} // namespace mlx::core::omarchy
