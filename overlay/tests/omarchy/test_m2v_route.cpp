// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// CPU tests for the metal2vk routing policy, the m2v-compile reflection
// contract, the ahead-of-time cache layout, and the subprocess error
// mapping. No GPU, no Vulkan: m2v_route.cpp is deliberately free of both.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include "m2v_route.h"

#include <sys/stat.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

namespace {

// Sets a variable for the scope and restores the previous state after.
class EnvVar {
 public:
  EnvVar(const char* name, const std::string& value) : name_(name) {
    if (const char* previous = std::getenv(name); previous != nullptr) {
      previous_ = previous;
    }
    setenv(name, value.c_str(), 1);
  }
  EnvVar(const EnvVar&) = delete;
  EnvVar& operator=(const EnvVar&) = delete;
  ~EnvVar() {
    if (previous_.has_value()) {
      setenv(name_.c_str(), previous_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  std::optional<std::string> previous_;
};

class ScopedDir {
 public:
  ScopedDir() {
    const auto base =
        std::filesystem::temp_directory_path() / "mlx-m2v-route-tests";
    std::filesystem::create_directories(base);
    path_ = base / std::to_string(counter_++);
    std::filesystem::create_directories(path_);
    path_string_ = path_.string();
  }
  ~ScopedDir() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }
  ScopedDir(const ScopedDir&) = delete;
  ScopedDir& operator=(const ScopedDir&) = delete;
  const std::string& path() const {
    return path_string_;
  }
  std::string file(const std::string& name) const {
    return (path_ / name).string();
  }

 private:
  inline static int counter_ = 0;
  std::filesystem::path path_;
  std::string path_string_;
};

const char* kWorkedExample = R"json({
 "module": "block_sum_f32.spv",
 "capabilities": ["Shader"],
 "extensions": ["SPV_KHR_non_semantic_info"],
 "uses_cooperative_matrix": false,
 "workgroup_size_spec_constant_ids": [0, 1, 2],
 "push_constant_regions": {
  "PushConstantRegionOffset": {"offset": 0, "size": 12},
  "PushConstantRegionGroupOffset": {"offset": 16, "size": 12}
 },
 "name": "block_sum_f32",
 "kernel": {
  "name": "block_sum_f32",
  "workgroup_size": null,
  "args": [
   {"ordinal": 0, "kind": "storage_buffer", "set": 0, "binding": 0,
    "metal_name": "values", "metal_type": "device const float*"},
   {"ordinal": 1, "kind": "storage_buffer", "set": 0, "binding": 1,
    "metal_name": "partials", "metal_type": "device float*"},
   {"ordinal": 2, "kind": "pod_push_constant", "offset": 32, "size": 4,
    "metal_name": "count", "metal_type": "const uint"}
  ]
 },
 "toolchain": {"clang": "clang version 23.1.1", "opt": "LLVM",
  "clspv": "LLVM", "clspv_sha256": "00", "include_sha256": "46",
  "clspv_patches_sha256": "95", "sources_sha256": "36"}
})json";

using mlx::core::omarchy::m2v::GateTable;
using mlx::core::omarchy::m2v::Route;

GateTable test_table() {
  return GateTable{
      {"verified_kernel", {"verified", "test"}},
      {"unverified_kernel", {"unverified", "test"}},
      {"failed_kernel", {"failed", "test"}},
  };
}

} // namespace

TEST_CASE("kernel base names") {
  using mlx::core::omarchy::m2v::kernel_base_name;
  CHECK(kernel_base_name(
            "custom_kernel_omlx_qwen35_moe_router_topk__bfloat16_t_512_8_"
            "bfloat16_t_uint32_t_bfloat16_t") == "omlx_qwen35_moe_router_topk");
  CHECK(kernel_base_name(
            "custom_kernel_qwen35_gated_delta_step__bfloat16_t_float_128_128_"
            "16_32__bfloat16_t") == "qwen35_gated_delta_step");
  CHECK(kernel_base_name(
            "custom_kernel_omlx_gdn_sigmoid_probe_float_float") ==
        "omlx_gdn_sigmoid_probe_float_float");
  CHECK(kernel_base_name("user_kernel") == "user_kernel");
}

TEST_CASE("kernel entry names") {
  using mlx::core::omarchy::m2v::kernel_entry_name;
  const std::string templated =
      "template <typename T_, int G>\n"
      "[[kernel]] void custom_kernel_a__bfloat16_t_8_16(\n"
      "  device float* x [[buffer(0)]]) { }\n"
      "template [[host_name(\"custom_kernel_a__bfloat16_t_8_16\")]] [[kernel]]"
      " decltype(custom_kernel_a__bfloat16_t_8_16<float, 8>)"
      " custom_kernel_a__bfloat16_t_8_16<float, 8>;\n";
  CHECK(kernel_entry_name(templated) == "custom_kernel_a__bfloat16_t_8_16");
  const std::string plain =
      "[[kernel]] void custom_kernel_probe_float_float(\n"
      "  device float* x [[buffer(0)]]) { }\n";
  CHECK(kernel_entry_name(plain) == "custom_kernel_probe_float_float");
  CHECK(kernel_entry_name("no kernels here").empty());
}

TEST_CASE("route decision order") {
  const auto table = test_table();
  using mlx::core::omarchy::m2v::decide_route;

  {
    EnvVar backend("MLX_OMARCHY_METAL_KERNEL_BACKEND", "");
    EnvVar kernel("MLX_OMARCHY_M2V_KERNEL_VERIFIED_KERNEL", "");
    CHECK(decide_route("verified_kernel", table) == Route::Translator);
    CHECK(decide_route("unknown_kernel", table) == Route::Translator);
  }
  {
    EnvVar backend("MLX_OMARCHY_METAL_KERNEL_BACKEND", "auto");
    CHECK(decide_route("verified_kernel", table) == Route::M2v);
    CHECK(decide_route("unverified_kernel", table) == Route::Translator);
    CHECK(decide_route("failed_kernel", table) == Route::Translator);
    CHECK(decide_route("unknown_kernel", table) == Route::Translator);
  }
  {
    EnvVar backend("MLX_OMARCHY_METAL_KERNEL_BACKEND", "m2v");
    CHECK(decide_route("verified_kernel", table) == Route::M2v);
    CHECK(decide_route("unverified_kernel", table) == Route::M2v);
    CHECK(decide_route("failed_kernel", table) == Route::Translator);
    CHECK(decide_route("unknown_kernel", table) == Route::Translator);
  }
  {
    EnvVar backend("MLX_OMARCHY_METAL_KERNEL_BACKEND", "auto");
    EnvVar kernel("MLX_OMARCHY_M2V_KERNEL_VERIFIED_KERNEL", "translator");
    CHECK(decide_route("verified_kernel", table) == Route::Translator);
  }
  {
    EnvVar backend("MLX_OMARCHY_METAL_KERNEL_BACKEND", "translator");
    EnvVar kernel("MLX_OMARCHY_M2V_KERNEL_UNKNOWN_KERNEL", "m2v");
    CHECK(decide_route("unknown_kernel", table) == Route::M2v);
  }
  {
    EnvVar backend("MLX_OMARCHY_METAL_KERNEL_BACKEND", "auto");
    EnvVar kernel("MLX_OMARCHY_M2V_KERNEL_VERIFIED_KERNEL", "refuse");
    CHECK(decide_route("verified_kernel", table) == Route::Refuse);
  }
  {
    EnvVar backend("MLX_OMARCHY_METAL_KERNEL_BACKEND", "auto");
    EnvVar kernel("MLX_OMARCHY_M2V_KERNEL_UNVERIFIED_KERNEL", "m2v");
    CHECK(decide_route("unverified_kernel", table) == Route::M2v);
  }
  SUBCASE("unknown values fail loudly") {
    bool threw = false;
    try {
      EnvVar backend("MLX_OMARCHY_METAL_KERNEL_BACKEND", "maybe");
      decide_route("verified_kernel", table);
    } catch (const std::exception& error) {
      threw = true;
      CHECK(std::string(error.what()).find(
                "MLX_OMARCHY_METAL_KERNEL_BACKEND=maybe") !=
            std::string::npos);
    }
    CHECK(threw);
  }
  {
    bool threw = false;
    try {
      EnvVar backend("MLX_OMARCHY_METAL_KERNEL_BACKEND", "auto");
      EnvVar kernel("MLX_OMARCHY_M2V_KERNEL_VERIFIED_KERNEL", "no");
      decide_route("verified_kernel", table);
    } catch (const std::exception& error) {
      threw = true;
      CHECK(std::string(error.what()).find(
                "MLX_OMARCHY_M2V_KERNEL_VERIFIED_KERNEL=no") !=
            std::string::npos);
    }
    CHECK(threw);
  }
}

TEST_CASE("gate table parsing") {
  using mlx::core::omarchy::m2v::gate_table;
  using mlx::core::omarchy::m2v::parse_gate_table_file;
  const auto& table = gate_table();
  CHECK(table.size() >= 33);
  const auto& topk = table.at("omlx_qwen35_moe_router_topk");
  CHECK(topk.state == "verified");
  CHECK_FALSE(topk.evidence.empty());
  CHECK(table.at("qwen3_5_ragged_sdpa_2p2_bf16_v256_b4").state == "verified");
  CHECK(table.at("omlx_verify_attn_wide_partial").state == "verified");
  CHECK(table.at("omlx_verify_attn_gqa_partial").state == "failed");

  SUBCASE("an override file replaces the table") {
    ScopedDir dir;
    const std::string path = dir.file("policy.json");
    {
      std::ofstream out(path);
      out << R"json({"kernels": {"k": {"state": "verified",
        "evidence": "e"}}})json";
    }
    const auto overridden = parse_gate_table_file(path);
    CHECK(overridden.size() == 1);
    CHECK(overridden.at("k").state == "verified");
  }
  SUBCASE("a missing override file names the path") {
    CHECK_THROWS_WITH(
        parse_gate_table_file("/nonexistent/policy.json"),
        doctest::Contains("cannot read the metal2vk gate table"));
  }
  SUBCASE("a malformed entry names the kernel") {
    ScopedDir dir;
    const std::string path = dir.file("policy.json");
    {
      std::ofstream out(path);
      out << R"json({"kernels": {"k": {"state": "sometimes"}}})json";
    }
    CHECK_THROWS_WITH(
        parse_gate_table_file(path),
        doctest::Contains("unknown state: sometimes"));
  }
}

TEST_CASE("reflection parsing") {
  using mlx::core::omarchy::m2v::parse_reflection;
  const auto reflection = parse_reflection(kWorkedExample);
  CHECK(reflection.name == "block_sum_f32");
  CHECK_FALSE(reflection.uses_cooperative_matrix);
  REQUIRE(reflection.workgroup_size_spec_constant_ids.has_value());
  CHECK(*reflection.workgroup_size_spec_constant_ids ==
        std::array<int, 3>{0, 1, 2});
  CHECK_FALSE(reflection.workgroup_size.has_value());
  REQUIRE(reflection.args.size() == 3);
  CHECK(reflection.args[0].kind == "storage_buffer");
  CHECK(reflection.args[0].binding == 0);
  CHECK(reflection.args[0].metal_name == "values");
  CHECK(reflection.args[2].kind == "pod_push_constant");
  CHECK(reflection.args[2].offset == 32);
  CHECK(reflection.args[2].size == 4);
  REQUIRE(reflection.push_constant_regions.size() == 2);
  int group_offset_end = -1;
  int plain_offset_end = -1;
  for (const auto& region : reflection.push_constant_regions) {
    if (region.name == "PushConstantRegionGroupOffset") {
      group_offset_end = region.offset + region.size;
    }
    if (region.name == "PushConstantRegionOffset") {
      plain_offset_end = region.offset + region.size;
    }
  }
  CHECK(group_offset_end == 28);
  CHECK(plain_offset_end == 12);

  SUBCASE("malformed documents name the problem") {
    CHECK_THROWS(parse_reflection("{\"no_name\": 1}"));
    CHECK_THROWS(parse_reflection("{\"name\": 7}"));
    CHECK_THROWS(parse_reflection("{\"name\": \"k\", "
                                  "\"workgroup_size\": [1, 2]}"));
    CHECK_THROWS(parse_reflection("{not json"));
  }
}

TEST_CASE("dispatch validation") {
  using mlx::core::omarchy::m2v::parse_reflection;
  using mlx::core::omarchy::m2v::validate_dispatch;
  auto storage_only = R"json({
    "name": "k",
    "uses_cooperative_matrix": false,
    "workgroup_size_spec_constant_ids": [0, 1, 2],
    "push_constant_regions": {
      "PushConstantRegionOffset": {"offset": 0, "size": 12},
      "PushConstantRegionGroupOffset": {"offset": 16, "size": 12}},
    "kernel": {"name": "k", "workgroup_size": null, "args": [
      {"ordinal": 0, "kind": "storage_buffer", "set": 0, "binding": 0},
      {"ordinal": 1, "kind": "storage_buffer", "set": 0, "binding": 1}]}})json";
  const auto good = parse_reflection(storage_only);
  CHECK(validate_dispatch(good, 2, {256, 1, 1}, false).empty());
  CHECK_FALSE(validate_dispatch(good, 1, {256, 1, 1}, false).empty());

  SUBCASE("the worked example carries a POD argument") {
    const auto example = parse_reflection(kWorkedExample);
    const std::string reason = validate_dispatch(example, 3, {256, 1, 1}, false);
    CHECK(reason.find("pod_push_constant") != std::string::npos);
    CHECK(reason.find("storage-buffer") != std::string::npos);
  }
  SUBCASE("moved bindings are refused") {
    auto moved = std::string(storage_only);
    moved.replace(
        moved.find("\"binding\": 1"), 12, "\"binding\": 5");
    const std::string reason =
        validate_dispatch(parse_reflection(moved), 2, {256, 1, 1}, false);
    CHECK(reason.find("binds at slot 5") != std::string::npos);
  }
  SUBCASE("dropped arguments leave sparse ordinals over dense bindings") {
    auto sparse = std::string(storage_only);
    sparse.replace(sparse.find("\"ordinal\": 1"), 12, "\"ordinal\": 5");
    const auto reflection = parse_reflection(sparse);
    CHECK(validate_dispatch(reflection, 6, {256, 1, 1}, false).empty());
    const std::string reason = validate_dispatch(reflection, 5, {256, 1, 1}, false);
    CHECK(reason.find("beyond the kernel's 5 buffers") != std::string::npos);
  }
  SUBCASE("ordinals out of order are refused") {
    auto swapped = std::string(storage_only);
    swapped.replace(swapped.find("\"ordinal\": 0"), 12, "\"ordinal\": 3");
    const std::string reason =
        validate_dispatch(parse_reflection(swapped), 4, {256, 1, 1}, false);
    CHECK(reason.find("out of order") != std::string::npos);
  }
  SUBCASE("an oversized push constant block is refused") {
    auto big = std::string(storage_only);
    big.replace(
        big.find("\"PushConstantRegionOffset\": {\"offset\": 0, \"size\": 12}"),
        53,
        "\"PushConstantRegionOffset\": {\"offset\": 0, \"size\": 200}");
    const std::string reason =
        validate_dispatch(parse_reflection(big), 2, {256, 1, 1}, false);
    CHECK(reason.find("push constant block") != std::string::npos);
  }
  SUBCASE("a fixed workgroup size must match the dispatch") {
    const auto fixed = parse_reflection(R"json({
      "name": "k",
      "uses_cooperative_matrix": false,
      "workgroup_size": [8, 8, 1],
      "push_constant_regions": {},
      "kernel": {"name": "k", "args": [
        {"ordinal": 0, "kind": "storage_buffer", "set": 0, "binding": 0}]}})json");
    CHECK(validate_dispatch(fixed, 1, {8, 8, 1}, false).empty());
    const std::string reason = validate_dispatch(fixed, 1, {256, 1, 1}, false);
    CHECK(reason.find("fixes the workgroup size") != std::string::npos);
  }
  SUBCASE("cooperative matrix needs the f32 8x8 device shape") {
    auto coop = std::string(storage_only);
    coop.replace(coop.find("false"), 5, "true");
    const std::string reason =
        validate_dispatch(parse_reflection(coop), 2, {256, 1, 1}, false);
    CHECK(reason.find("cooperative matrix") != std::string::npos);
    CHECK(validate_dispatch(parse_reflection(coop), 2, {256, 1, 1}, true)
              .empty());
  }
  SUBCASE("a declared capability needs its device feature") {
    using mlx::core::omarchy::m2v::M2vDeviceFeatures;
    auto with_caps = [&storage_only](const std::string& caps) {
      auto doc = std::string(storage_only);
      doc.replace(
          doc.find("\"name\": \"k\","), 12,
          "\"name\": \"k\", \"capabilities\": " + caps + ",");
      return parse_reflection(doc);
    };
    const auto variable_pointers =
        with_caps(R"json(["Shader", "VariablePointers"])json");
    CHECK(validate_dispatch(variable_pointers, 2, {256, 1, 1}, false)
              .find("VariablePointers") != std::string::npos);
    M2vDeviceFeatures features;
    features.variable_pointers = true;
    features.variable_pointers_storage_buffer = true;
    CHECK(validate_dispatch(
              variable_pointers, 2, {256, 1, 1}, false, features)
              .empty());
  }
  SUBCASE("sparse texture capabilities need their device features") {
    using mlx::core::omarchy::m2v::M2vDeviceFeatures;
    auto with_caps = [&storage_only](const std::string& caps) {
      auto doc = std::string(storage_only);
      doc.replace(
          doc.find("\"name\": \"k\","), 12,
          "\"name\": \"k\", \"capabilities\": " + caps + ",");
      return parse_reflection(doc);
    };
    const auto residency = with_caps(R"json(["Shader", "SparseResidency"])json");
    const std::string residency_reason =
        validate_dispatch(residency, 2, {256, 1, 1}, false);
    CHECK(residency_reason.find("SparseResidency") != std::string::npos);
    M2vDeviceFeatures half;
    half.sparse_residency = true;
    CHECK_FALSE(
        validate_dispatch(residency, 2, {256, 1, 1}, false, half).empty());
    half.shader_resource_residency = true;
    CHECK(validate_dispatch(residency, 2, {256, 1, 1}, false, half).empty());
    const auto min_lod = with_caps(R"json(["Shader", "MinLod"])json");
    const std::string min_lod_reason =
        validate_dispatch(min_lod, 2, {256, 1, 1}, false);
    CHECK(min_lod_reason.find("MinLod") != std::string::npos);
    M2vDeviceFeatures min_lod_features;
    min_lod_features.shader_resource_min_lod = true;
    CHECK(validate_dispatch(min_lod, 2, {256, 1, 1}, false, min_lod_features)
              .empty());
  }
  SUBCASE("a capability needing an unenabled feature refuses") {
    auto doc = std::string(storage_only);
    doc.replace(
        doc.find("\"name\": \"k\","), 12,
        "\"name\": \"k\", \"capabilities\": [\"Int8\"],");
    const std::string reason =
        validate_dispatch(parse_reflection(doc), 2, {256, 1, 1}, false);
    CHECK(reason.find("Int8") != std::string::npos);
  }
  SUBCASE("an unmapped capability refuses") {
    auto doc = std::string(storage_only);
    doc.replace(
        doc.find("\"name\": \"k\","), 12,
        "\"name\": \"k\", \"capabilities\": [\"Float64\"],");
    const std::string reason =
        validate_dispatch(parse_reflection(doc), 2, {256, 1, 1}, false);
    CHECK(reason.find("Float64") != std::string::npos);
    auto unknown = std::string(doc);
    unknown.replace(unknown.find("Float64"), 7, "NotARealCap");
    CHECK(validate_dispatch(parse_reflection(unknown), 2, {256, 1, 1}, false)
              .find("NotARealCap") != std::string::npos);
  }
  SUBCASE("atomic float add needs both storage-class feature bits") {
    using mlx::core::omarchy::m2v::M2vDeviceFeatures;
    auto doc = std::string(storage_only);
    doc.replace(
        doc.find("\"name\": \"k\","), 12,
        "\"name\": \"k\", \"capabilities\": [\"AtomicFloat32AddEXT\"],");
    const auto reflection = parse_reflection(doc);
    // No bits: refused, naming the capability.
    CHECK(validate_dispatch(reflection, 2, {256, 1, 1}, false)
              .find("AtomicFloat32AddEXT") != std::string::npos);
    M2vDeviceFeatures features;
    // The reflection does not say which storage class the atomic touches,
    // so the buffer bit alone (and the shared bit alone) still refuses.
    features.shader_buffer_float32_atomic_add = true;
    CHECK_FALSE(
        validate_dispatch(reflection, 2, {256, 1, 1}, false, features).empty());
    features.shader_buffer_float32_atomic_add = false;
    features.shader_shared_float32_atomic_add = true;
    CHECK_FALSE(
        validate_dispatch(reflection, 2, {256, 1, 1}, false, features).empty());
    features.shader_buffer_float32_atomic_add = true;
    CHECK(
        validate_dispatch(reflection, 2, {256, 1, 1}, false, features).empty());
  }
  SUBCASE("int64 atomics need both storage-class feature bits") {
    using mlx::core::omarchy::m2v::M2vDeviceFeatures;
    auto doc = std::string(storage_only);
    doc.replace(
        doc.find("\"name\": \"k\","), 12,
        "\"name\": \"k\", \"capabilities\": [\"Int64Atomics\"],");
    const auto reflection = parse_reflection(doc);
    CHECK(validate_dispatch(reflection, 2, {256, 1, 1}, false)
              .find("Int64Atomics") != std::string::npos);
    M2vDeviceFeatures features;
    features.shader_buffer_int64_atomics = true;
    CHECK_FALSE(
        validate_dispatch(reflection, 2, {256, 1, 1}, false, features).empty());
    features.shader_shared_int64_atomics = true;
    CHECK(
        validate_dispatch(reflection, 2, {256, 1, 1}, false, features).empty());
  }
  SUBCASE("VulkanMemoryModelDeviceScope needs memory model and device scope") {
    using mlx::core::omarchy::m2v::M2vDeviceFeatures;
    auto doc = std::string(storage_only);
    doc.replace(
        doc.find("\"name\": \"k\","), 12,
        "\"name\": \"k\", \"capabilities\": [\"VulkanMemoryModel\", "
        "\"VulkanMemoryModelDeviceScope\"],");
    const auto reflection = parse_reflection(doc);
    CHECK(validate_dispatch(reflection, 2, {256, 1, 1}, false)
              .find("VulkanMemoryModel") != std::string::npos);
    M2vDeviceFeatures features;
    features.vulkan_memory_model = true;
    CHECK(validate_dispatch(reflection, 2, {256, 1, 1}, false, features)
              .find("VulkanMemoryModelDeviceScope") != std::string::npos);
    features.vulkan_memory_model_device_scope = true;
    CHECK(
        validate_dispatch(reflection, 2, {256, 1, 1}, false, features).empty());
  }
  SUBCASE("GroupNonUniform capabilities need compute stage and op bit") {
    using mlx::core::omarchy::m2v::M2vDeviceFeatures;
    const std::pair<const char*, bool M2vDeviceFeatures::*> cases[] = {
        {"GroupNonUniform", &M2vDeviceFeatures::subgroup_basic},
        {"GroupNonUniformVote", &M2vDeviceFeatures::subgroup_vote},
        {"GroupNonUniformArithmetic", &M2vDeviceFeatures::subgroup_arithmetic},
        {"GroupNonUniformBallot", &M2vDeviceFeatures::subgroup_ballot},
        {"GroupNonUniformShuffle", &M2vDeviceFeatures::subgroup_shuffle},
        {"GroupNonUniformShuffleRelative",
         &M2vDeviceFeatures::subgroup_shuffle_relative},
        {"GroupNonUniformClustered", &M2vDeviceFeatures::subgroup_clustered},
        {"GroupNonUniformQuad", &M2vDeviceFeatures::subgroup_quad},
    };
    for (const auto& [cap, member] : cases) {
      auto doc = std::string(storage_only);
      doc.replace(
          doc.find("\"name\": \"k\","), 12,
          std::string("\"name\": \"k\", \"capabilities\": [\"") + cap +
              "\"],");
      const auto reflection = parse_reflection(doc);
      // Neither compute stage nor op bit: refused.
      CHECK(validate_dispatch(reflection, 2, {256, 1, 1}, false).find(cap) !=
            std::string::npos);
      // Op bit without compute stage: refused (VUID-RuntimeSpirv-None-06343).
      M2vDeviceFeatures features;
      features.*member = true;
      CHECK_FALSE(
          validate_dispatch(reflection, 2, {256, 1, 1}, false, features)
              .empty());
      // Compute stage without op bit: refused.
      features.*member = false;
      features.subgroup_compute_stage = true;
      CHECK_FALSE(
          validate_dispatch(reflection, 2, {256, 1, 1}, false, features)
              .empty());
      // Both: admitted.
      features.*member = true;
      CHECK(validate_dispatch(reflection, 2, {256, 1, 1}, false, features)
                .empty());
    }
  }
  SUBCASE("StorageBuffer8BitAccess capability needs storageBuffer8BitAccess") {
    using mlx::core::omarchy::m2v::M2vDeviceFeatures;
    auto doc = std::string(storage_only);
    doc.replace(
        doc.find("\"name\": \"k\","), 12,
        "\"name\": \"k\", \"capabilities\": [\"StorageBuffer8BitAccess\"],");
    const auto reflection = parse_reflection(doc);
    CHECK(validate_dispatch(reflection, 2, {256, 1, 1}, false)
              .find("StorageBuffer8BitAccess") != std::string::npos);
    M2vDeviceFeatures features;
    features.storage_buffer_8bit_access = true;
    CHECK(
        validate_dispatch(reflection, 2, {256, 1, 1}, false, features).empty());
  }
}

namespace {

std::vector<uint32_t> spv_header() {
  return {0x07230203u, 0x00010500u, 0u, 100u, 0u};
}

void spv_emit(
    std::vector<uint32_t>& words,
    uint16_t op,
    std::initializer_list<uint32_t> ops) {
  words.push_back(
      (static_cast<uint32_t>(ops.size() + 1) << 16) | static_cast<uint32_t>(op));
  words.insert(words.end(), ops.begin(), ops.end());
}

} // namespace

TEST_CASE("SPIR-V inspection and instruction-level dispatch validation") {
  using mlx::core::omarchy::CoopmatScope;
  using mlx::core::omarchy::CoopmatShape;
  using mlx::core::omarchy::CoopmatType;
  using mlx::core::omarchy::m2v::inspect_spirv;
  using mlx::core::omarchy::m2v::M2vDeviceFeatures;
  using mlx::core::omarchy::m2v::parse_reflection;
  using mlx::core::omarchy::m2v::validate_dispatch;

  const auto base_reflection = parse_reflection(R"json({
    "name": "k",
    "capabilities": ["Shader"],
    "uses_cooperative_matrix": false,
    "workgroup_size_spec_constant_ids": [0, 1, 2],
    "push_constant_regions": {},
    "kernel": {"name": "k", "workgroup_size": null, "args": [
      {"ordinal": 0, "kind": "storage_buffer", "set": 0, "binding": 0}]}})json");

  SUBCASE("malformed or truncated SPIR-V fails closed") {
    const auto bad_short = inspect_spirv({0x07230203u, 0u, 0u});
    CHECK_FALSE(bad_short.valid);
    CHECK_FALSE(
        validate_dispatch(
            base_reflection, 1, {64, 1, 1}, false, {}, &bad_short)
            .empty());
    auto bad_len = spv_header();
    bad_len.push_back((10u << 16) | 17u);  // claims 10 words, only 1 present
    const auto truncated = inspect_spirv(bad_len);
    CHECK_FALSE(truncated.valid);
    CHECK_FALSE(
        validate_dispatch(
            base_reflection, 1, {64, 1, 1}, false, {}, &truncated)
            .empty());
  }

  SUBCASE("8-bit and 16-bit storage buffers require their access features") {
    // StorageBuffer variable containing RuntimeArray of int8.
    auto spv8 = spv_header();
    spv_emit(spv8, 21, {1, 8, 0});       // %1 = OpTypeInt 8 0
    spv_emit(spv8, 29, {2, 1});          // %2 = OpTypeRuntimeArray %1
    spv_emit(spv8, 30, {3, 2});          // %3 = OpTypeStruct %2
    spv_emit(spv8, 32, {4, 12, 3});      // %4 = OpTypePointer StorageBuffer %3
    spv_emit(spv8, 59, {4, 5, 12});      // %5 = OpVariable %4 StorageBuffer
    const auto facts8 = inspect_spirv(spv8);
    REQUIRE(facts8.valid);
    CHECK(facts8.uses_storage_buffer_8bit);
    CHECK_FALSE(facts8.uses_storage_buffer_16bit);

    // Int8 capability alone is not enough when storageBuffer8BitAccess is off.
    M2vDeviceFeatures features;
    features.shader_int8 = true;
    const std::string reason = validate_dispatch(
        base_reflection, 1, {64, 1, 1}, false, features, &facts8);
    CHECK(reason.find("storageBuffer8BitAccess") != std::string::npos);
    features.storage_buffer_8bit_access = true;
    CHECK(validate_dispatch(
              base_reflection, 1, {64, 1, 1}, false, features, &facts8)
              .empty());

    // Uniform + BufferBlock struct containing float16.
    auto spv16 = spv_header();
    spv_emit(spv16, 71, {3, 3});          // OpDecorate %3 BufferBlock
    spv_emit(spv16, 22, {1, 16});         // %1 = OpTypeFloat 16
    spv_emit(spv16, 29, {2, 1});          // %2 = OpTypeRuntimeArray %1
    spv_emit(spv16, 30, {3, 2});          // %3 = OpTypeStruct %2
    spv_emit(spv16, 32, {4, 2, 3});       // %4 = OpTypePointer Uniform %3
    spv_emit(spv16, 59, {4, 5, 2});       // %5 = OpVariable %4 Uniform
    const auto facts16 = inspect_spirv(spv16);
    REQUIRE(facts16.valid);
    CHECK_FALSE(facts16.uses_storage_buffer_8bit);
    CHECK(facts16.uses_storage_buffer_16bit);
    CHECK(validate_dispatch(
              base_reflection, 1, {64, 1, 1}, false, {}, &facts16)
              .find("storageBuffer16BitAccess") != std::string::npos);
    M2vDeviceFeatures f16;
    f16.storage_buffer_16bit_access = true;
    CHECK(validate_dispatch(
              base_reflection, 1, {64, 1, 1}, false, f16, &facts16)
              .empty());
  }

  SUBCASE("Device memory scope under VulkanMemoryModel needs device scope") {
    auto spv_dev = spv_header();
    spv_emit(spv_dev, 21, {1, 32, 0});       // %1 = uint32
    spv_emit(spv_dev, 43, {1, 2, 1});        // %2 = Scope::Device (1)
    spv_emit(spv_dev, 43, {1, 3, 0x48});     // %3 = AcquireRelease | Uniform
    spv_emit(spv_dev, 54, {1, 4, 0, 1});     // OpFunction
    spv_emit(spv_dev, 225, {2, 3});          // OpMemoryBarrier %2 %3
    spv_emit(spv_dev, 56, {});               // OpFunctionEnd
    const auto facts_dev = inspect_spirv(spv_dev);
    REQUIRE(facts_dev.valid);
    CHECK(facts_dev.uses_device_memory_scope);

    // vulkanMemoryModel enabled without vulkanMemoryModelDeviceScope -> refuse.
    M2vDeviceFeatures features;
    features.vulkan_memory_model = true;
    const std::string reason = validate_dispatch(
        base_reflection, 1, {64, 1, 1}, false, features, &facts_dev);
    CHECK(reason.find("vulkanMemoryModelDeviceScope") != std::string::npos);
    features.vulkan_memory_model_device_scope = true;
    CHECK(validate_dispatch(
              base_reflection, 1, {64, 1, 1}, false, features, &facts_dev)
              .empty());

    // Workgroup memory scope does not need vulkanMemoryModelDeviceScope.
    auto spv_wg = spv_header();
    spv_emit(spv_wg, 21, {1, 32, 0});
    spv_emit(spv_wg, 43, {1, 2, 2});         // %2 = Scope::Workgroup (2)
    spv_emit(spv_wg, 43, {1, 3, 0x108});
    spv_emit(spv_wg, 54, {1, 4, 0, 1});
    spv_emit(spv_wg, 224, {2, 2, 3});        // OpControlBarrier wg, wg
    spv_emit(spv_wg, 56, {});
    const auto facts_wg = inspect_spirv(spv_wg);
    REQUIRE(facts_wg.valid);
    CHECK_FALSE(facts_wg.uses_device_memory_scope);
    features.vulkan_memory_model_device_scope = false;
    CHECK(validate_dispatch(
              base_reflection, 1, {64, 1, 1}, false, features, &facts_wg)
              .empty());
  }

  SUBCASE("extended subgroup operand widths need shaderSubgroupExtendedTypes") {
    // OpGroupNonUniformIAdd on int16 -> extended type.
    auto spv_i16 = spv_header();
    spv_emit(spv_i16, 21, {1, 16, 0});       // %1 = int16
    spv_emit(spv_i16, 21, {2, 32, 0});       // %2 = uint32
    spv_emit(spv_i16, 43, {2, 3, 3});        // %3 = Scope::Subgroup
    spv_emit(spv_i16, 43, {1, 4, 1});        // %4 = int16(1)
    spv_emit(spv_i16, 54, {2, 5, 0, 2});
    spv_emit(spv_i16, 349, {1, 6, 3, 0, 4}); // OpGroupNonUniformIAdd %1
    spv_emit(spv_i16, 56, {});
    const auto facts_i16 = inspect_spirv(spv_i16);
    REQUIRE(facts_i16.valid);
    CHECK(facts_i16.uses_subgroup_extended_types);
    CHECK(validate_dispatch(
              base_reflection, 1, {64, 1, 1}, false, {}, &facts_i16)
              .find("shaderSubgroupExtendedTypes") != std::string::npos);
    M2vDeviceFeatures ext;
    ext.shader_subgroup_extended_types = true;
    CHECK(validate_dispatch(
              base_reflection, 1, {64, 1, 1}, false, ext, &facts_i16)
              .empty());

    // OpGroupNonUniformAllEqual on float16 value -> extended type.
    auto spv_ae = spv_header();
    spv_emit(spv_ae, 20, {1});               // %1 = bool
    spv_emit(spv_ae, 22, {2, 16});           // %2 = float16
    spv_emit(spv_ae, 21, {3, 32, 0});        // %3 = uint32
    spv_emit(spv_ae, 43, {3, 4, 3});         // %4 = Scope::Subgroup
    spv_emit(spv_ae, 46, {2, 5});            // %5 = OpConstantNull %2 (f16)
    spv_emit(spv_ae, 54, {3, 6, 0, 3});
    spv_emit(spv_ae, 336, {1, 7, 4, 5});     // OpGroupNonUniformAllEqual %5
    spv_emit(spv_ae, 56, {});
    const auto facts_ae = inspect_spirv(spv_ae);
    REQUIRE(facts_ae.valid);
    CHECK(facts_ae.uses_subgroup_extended_types);

    // OpGroupNonUniformFAdd on float32 -> NOT extended type.
    auto spv_f32 = spv_header();
    spv_emit(spv_f32, 22, {1, 32});          // %1 = float32
    spv_emit(spv_f32, 21, {2, 32, 0});       // %2 = uint32
    spv_emit(spv_f32, 43, {2, 3, 3});        // %3 = Scope::Subgroup
    spv_emit(spv_f32, 46, {1, 4});           // %4 = float32(0)
    spv_emit(spv_f32, 54, {2, 5, 0, 2});
    spv_emit(spv_f32, 350, {1, 6, 3, 0, 4}); // OpGroupNonUniformFAdd %1
    spv_emit(spv_f32, 56, {});
    const auto facts_f32 = inspect_spirv(spv_f32);
    REQUIRE(facts_f32.valid);
    CHECK_FALSE(facts_f32.uses_subgroup_extended_types);
    CHECK(validate_dispatch(
              base_reflection, 1, {64, 1, 1}, false, {}, &facts_f32)
              .empty());
  }

  SUBCASE("cooperative-matrix MulAdd shapes match advertised device shapes") {
    auto build_coop_spv = [](uint16_t ab_op,
                             uint32_t ab_width,
                             bool ab_bf16,
                             uint32_t m,
                             uint32_t n,
                             uint32_t k,
                             uint32_t mask) {
      auto spv = spv_header();
      spv_emit(spv, 21, {1, 32, 0});            // %1 = uint32
      if (ab_op == 22 && ab_bf16) {
        spv_emit(spv, 22, {2, ab_width, 0});    // %2 = bfloat16
      } else if (ab_op == 22) {
        spv_emit(spv, 22, {2, ab_width});       // %2 = float
      } else {
        spv_emit(spv, 21, {2, ab_width, 0});    // %2 = int
      }
      spv_emit(spv, 22, {3, 32});               // %3 = float32 accum
      spv_emit(spv, 43, {1, 10, 3});            // %10 = Scope::Subgroup
      spv_emit(spv, 43, {1, 11, m});            // %11 = M
      spv_emit(spv, 43, {1, 12, n});            // %12 = N
      spv_emit(spv, 43, {1, 13, k});            // %13 = K
      spv_emit(spv, 43, {1, 14, 0});            // %14 = MatrixA
      spv_emit(spv, 43, {1, 15, 1});            // %15 = MatrixB
      spv_emit(spv, 43, {1, 16, 2});            // %16 = MatrixAccumulator
      spv_emit(spv, 4456, {20, 2, 10, 11, 13, 14});  // A: MxK
      spv_emit(spv, 4456, {21, 2, 10, 13, 12, 15});  // B: KxN
      spv_emit(spv, 4456, {22, 3, 10, 11, 12, 16});  // C/R: MxN f32
      spv_emit(spv, 46, {20, 30});              // %30 = null A
      spv_emit(spv, 46, {21, 31});              // %31 = null B
      spv_emit(spv, 46, {22, 32});              // %32 = null C
      spv_emit(spv, 54, {1, 40, 0, 1});
      if (mask == 0) {
        spv_emit(spv, 4459, {22, 41, 30, 31, 32});
      } else {
        spv_emit(spv, 4459, {22, 41, 30, 31, 32, mask});
      }
      spv_emit(spv, 56, {});
      return spv;
    };

    const auto coop_reflection = parse_reflection(R"json({
      "name": "k",
      "capabilities": ["Shader", "CooperativeMatrixKHR"],
      "uses_cooperative_matrix": true,
      "workgroup_size_spec_constant_ids": [0, 1, 2],
      "push_constant_regions": {},
      "kernel": {"name": "k", "workgroup_size": null, "args": [
        {"ordinal": 0, "kind": "storage_buffer", "set": 0, "binding": 0}]}})json");

    const CoopmatShape f32_8{
        8, 8, 8, CoopmatType::Float32, CoopmatType::Float32,
        CoopmatType::Float32, CoopmatType::Float32, CoopmatScope::Subgroup,
        false};
    const CoopmatShape f16_8{
        8, 8, 8, CoopmatType::Float16, CoopmatType::Float16,
        CoopmatType::Float32, CoopmatType::Float32, CoopmatScope::Subgroup,
        false};
    const CoopmatShape bf16_16{
        16, 16, 16, CoopmatType::BFloat16, CoopmatType::BFloat16,
        CoopmatType::Float32, CoopmatType::Float32, CoopmatScope::Subgroup,
        false};

    // f16 8x8x8 -> f32 module: refused on an f32-only device even when
    // cooperative_matrix_f32_8 is true; admitted on an f16-only device even
    // when cooperative_matrix_f32_8 is false.
    const auto f16_facts = inspect_spirv(build_coop_spv(22, 16, false, 8, 8, 8, 0));
    REQUIRE(f16_facts.valid);
    REQUIRE(f16_facts.cooperative_matrix_shapes.size() == 1);
    CHECK(f16_facts.cooperative_matrix_shapes[0] == f16_8);

    M2vDeviceFeatures f32_only;
    f32_only.cooperative_matrix = true;
    f32_only.cooperative_matrix_shapes = {f32_8};
    CHECK(validate_dispatch(
              coop_reflection, 1, {64, 1, 1}, true, f32_only, &f16_facts)
              .find("8x8x8 f16xf16+f32->f32") != std::string::npos);

    M2vDeviceFeatures f16_only;
    f16_only.cooperative_matrix = true;
    f16_only.cooperative_matrix_shapes = {f16_8};
    CHECK(validate_dispatch(
              coop_reflection, 1, {64, 1, 1}, false, f16_only, &f16_facts)
              .empty());

    // bf16 16x16x16 -> f32 module matches bf16_16 only.
    const auto bf16_facts =
        inspect_spirv(build_coop_spv(22, 16, true, 16, 16, 16, 0));
    REQUIRE(bf16_facts.valid);
    REQUIRE(bf16_facts.cooperative_matrix_shapes.size() == 1);
    CHECK(bf16_facts.cooperative_matrix_shapes[0] == bf16_16);
    CHECK_FALSE(validate_dispatch(
                    coop_reflection, 1, {64, 1, 1}, false, f16_only, &bf16_facts)
                    .empty());
    M2vDeviceFeatures bf16_dev;
    bf16_dev.cooperative_matrix = true;
    bf16_dev.cooperative_matrix_shapes = {bf16_16};
    CHECK(validate_dispatch(
              coop_reflection, 1, {64, 1, 1}, false, bf16_dev, &bf16_facts)
              .empty());

    // Unsupported component type (unsigned int8 -> Other) never aliases onto
    // an Other entry in the device's advertised shapes.
    const auto u8_facts =
        inspect_spirv(build_coop_spv(21, 8, false, 16, 16, 16, 0));
    REQUIRE(u8_facts.valid);
    REQUIRE(u8_facts.cooperative_matrix_shapes.size() == 1);
    CHECK(u8_facts.cooperative_matrix_shapes[0].a == CoopmatType::Other);
    M2vDeviceFeatures other_dev;
    other_dev.cooperative_matrix = true;
    other_dev.cooperative_matrix_shapes = {u8_facts.cooperative_matrix_shapes[0]};
    CHECK_FALSE(validate_dispatch(
                    coop_reflection, 1, {64, 1, 1}, false, other_dev, &u8_facts)
                    .empty());
  }
}

TEST_CASE("push constants a module reads") {
  using mlx::core::omarchy::m2v::fill_push_constants;
  using mlx::core::omarchy::m2v::parse_reflection;
  using mlx::core::omarchy::m2v::validate_dispatch;
  auto with_regions = [](const std::string& regions) {
    return parse_reflection(R"json({
      "name": "k",
      "uses_cooperative_matrix": false,
      "workgroup_size_spec_constant_ids": [0, 1, 2],
      "push_constant_regions": {)json" + regions + R"json(},
      "kernel": {"name": "k", "workgroup_size": null, "args": [
        {"ordinal": 0, "kind": "storage_buffer", "set": 0, "binding": 0}]}})json");
  };
  SUBCASE("threadgroups_per_grid receives the group counts") {
    const auto reflection = with_regions(R"json(
      "PushConstantRegionOffset": {"offset": 0, "size": 12},
      "PushConstantNumWorkgroups": {"offset": 16, "size": 12},
      "PushConstantRegionGroupOffset": {"offset": 32, "size": 12})json");
    CHECK(validate_dispatch(reflection, 1, {128, 1, 1}, false).empty());
    std::array<uint32_t, 16> words{};
    fill_push_constants(
        reflection,
        {5, 3, 2},
        reinterpret_cast<unsigned char*>(words.data()),
        sizeof(words));
    const std::array<uint32_t, 16> expected = {
        0, 0, 0, 0, 5, 3, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    CHECK(words == expected);
    std::array<uint32_t, 4> small{};
    CHECK_THROWS(fill_push_constants(
        reflection,
        {5, 3, 2},
        reinterpret_cast<unsigned char*>(small.data()),
        sizeof(small)));
  }
  SUBCASE("a region the route does not fill is refused") {
    const std::string reason = validate_dispatch(
        with_regions(R"json(
          "PushConstantGlobalSize": {"offset": 0, "size": 12})json"),
        1,
        {128, 1, 1},
        false);
    CHECK(reason.find("PushConstantGlobalSize") != std::string::npos);
  }
}

TEST_CASE("cache key") {
  using mlx::core::omarchy::m2v::aot_cache_key;
  CHECK(aot_cache_key("hello", "k") ==
        "50a96fa44679a8f1108d673d612dbdd78a0ec66baf413338a4a4c6f294e0a051");
  CHECK(aot_cache_key("hello", "k") == aot_cache_key("hello", "k"));
  CHECK(aot_cache_key("hello", "k") != aot_cache_key("hello", "j"));
  CHECK(aot_cache_key("hello ", "k") != aot_cache_key("hello", "k"));
}

// A fake m2v-compile driven by bash: parses --out and writes the artifact
// pair, then exits with the code named in its path.
class FakeTool {
 public:
  FakeTool(const std::string& behaviour, int exit_code)
      : dir_(), script_(dir_.file("m2v-compile")) {
    std::ofstream out(script_);
    out << "#!/usr/bin/env bash\n"
        << "set -euo pipefail\n"
        << "out=\"\"; name=\"\"\n"
        << "while [[ $# -gt 0 ]]; do case \"$1\" in\n"
        << "  --out) out=\"$2\"; shift 2;;\n"
        << "  --name) name=\"$2\"; shift 2;;\n"
        << "  *) shift;;\n"
        << "esac; done\n"
        << behaviour << "\n"
        << "exit " << exit_code << "\n";
    out.close();
    chmod(script_.c_str(), 0755);
  }
  const std::string& path() const {
    return script_;
  }

 private:
  ScopedDir dir_;
  std::string script_;
};

TEST_CASE("module resolution against a fake tool") {
  using namespace mlx::core::omarchy::m2v;
  // Own the AOT directory so subcases cannot leak entries into the default
  // location next to this binary.
  ScopedDir aot_root;
  EnvVar aot("MLX_OMARCHY_M2V_AOT_DIR", aot_root.path());
  const std::string msl = "[[kernel]] void custom_kernel_k() { }";
  const std::string entry = "custom_kernel_k";
  const std::string reflection =
      R"({"name": "custom_kernel_k", "uses_cooperative_matrix": false,)"
      R"("workgroup_size_spec_constant_ids": [0, 1, 2],)"
      R"("push_constant_regions": {},)"
      R"("kernel": {"name": "custom_kernel_k", "workgroup_size": null,)"
      R"("args": [{"ordinal": 0, "kind": "storage_buffer", "set": 0,)"
      R"("binding": 0}]}})";

  SUBCASE("success compiles once, then the AOT copy answers") {
    FakeTool tool(
        "printf '\\003\\002\\043\\007\\000\\000\\000\\000\\000\\000\\000"
        "\\000' > \"$out/$name.spv\"\n"
        "cat > \"$out/$name.json\" <<'JSONEOF'\n" +
            std::string(reflection) +
            "\nJSONEOF\n"
            "printf '{\"status\": \"ok\", \"cache\": \"miss\", \"name\": "
            "\"%s\", \"spv\": \"%s.spv\", \"json\": \"%s.json\"}' "
            "\"$name\" \"$name\" \"$name\"\n",
        0);
    EnvVar tool_env("MLX_OMARCHY_M2V_COMPILE", tool.path());
    const auto module = resolve_module(msl, entry);
    CHECK(module.key == aot_cache_key(msl, entry));
    REQUIRE(module.spv.size() == 3);
    CHECK(module.spv.front() == 0x07230203u);
    CHECK(module.reflection.name == entry);
    // Break the tool: the AOT copy must still resolve.
    EnvVar no_tool("MLX_OMARCHY_M2V_COMPILE", "/nonexistent/m2v-compile");
    const auto again = resolve_module(msl, entry);
    CHECK(again.key == module.key);
  }
  SUBCASE("refusal by name") {
    FakeTool tool(
        "printf '{\"status\": \"refused\", \"refused\": \"tensor<\", "
        "\"kernel\": \"k\"}'\n",
        3);
    EnvVar tool_env("MLX_OMARCHY_M2V_COMPILE", tool.path());
    CHECK_THROWS_WITH(
        resolve_module(msl, entry),
        doctest::Contains(("metal2vk refuses kernel " + entry).c_str()));
  }
  SUBCASE("compile error surfaces the diagnostic") {
    FakeTool tool(
        "echo 'error: clang failed somewhere (log: /tmp/x)' >&2\n", 4);
    EnvVar tool_env("MLX_OMARCHY_M2V_COMPILE", tool.path());
    CHECK_THROWS_WITH(
        resolve_module(msl, entry),
        doctest::Contains("m2v-compile failed: error: clang failed"));
  }
  SUBCASE("spirv-val failure") {
    FakeTool tool("echo 'error: error: line 12: invalid' >&2\n", 5);
    EnvVar tool_env("MLX_OMARCHY_M2V_COMPILE", tool.path());
    CHECK_THROWS_WITH(
        resolve_module(msl, entry),
        doctest::Contains("failed spirv-val"));
  }
  SUBCASE("usage error") {
    FakeTool tool("echo 'error: no such file: /nope' >&2\n", 2);
    EnvVar tool_env("MLX_OMARCHY_M2V_COMPILE", tool.path());
    CHECK_THROWS_WITH(
        resolve_module(msl, entry),
        doctest::Contains("rejected the call"));
  }
  SUBCASE("no tool anywhere names the kernel") {
    // The variable unset and a PATH without the tool: the not-installed
    // machine.
    EnvVar no_tool("MLX_OMARCHY_M2V_COMPILE", "");
    EnvVar path("PATH", "/usr/bin:/bin");
    CHECK_THROWS_WITH(
        resolve_module(msl, entry),
        doctest::Contains("no ahead-of-time module is shipped"));
  }
  SUBCASE("a failing kernel runs the tool once per process") {
    const std::string counter = aot_root.file("runs");
    FakeTool tool(
        "echo run >> '" + counter +
            "'\n"
            "echo 'error: clang failed once' >&2\n",
        4);
    EnvVar tool_env("MLX_OMARCHY_M2V_COMPILE", tool.path());
    const std::string unique_msl = "[[kernel]] void custom_kernel_once() { }";
    for (int attempt = 0; attempt < 3; ++attempt) {
      CHECK_THROWS_WITH(
          cached_module(unique_msl, "custom_kernel_once"),
          doctest::Contains("m2v-compile failed: error: clang failed once"));
    }
    std::ifstream runs(counter);
    int lines = 0;
    for (std::string line; std::getline(runs, line);) {
      ++lines;
    }
    CHECK(lines == 1);
  }
}

TEST_CASE("the subprocess wall-clock cap kills a wedged tool") {
  using namespace mlx::core::omarchy::m2v;
  ScopedDir dir;
  FakeTool tool("sleep 30\n", 0);
  const std::string msl_path = dir.file("kernel.metal");
  {
    std::ofstream out(msl_path);
    out << "[[kernel]] void k() { }";
  }
  const auto run =
      run_m2v_compile(tool.path(), msl_path, dir.path(), "k", 1, 1);
  CHECK(run.exit_code == 4);
  CHECK(run.diagnostics.find("wall-clock cap") != std::string::npos);
}

TEST_CASE("route counters and the once-only fallback log") {
  using namespace mlx::core::omarchy::m2v;
  record_route("counter_kernel", Route::M2v);
  record_route("counter_kernel", Route::M2v);
  record_route("counter_kernel", Route::Translator);
  const auto before = route_counters().per_kernel.at("counter_kernel");
  CHECK(before.m2v_dispatches == 2);
  CHECK(before.translator_dispatches == 1);
  record_fallback("custom_kernel_counter_kernel__x", "some reason");
  CHECK(route_counters().per_kernel.at("counter_kernel").fallbacks == 1);
  log_fallback_once("custom_kernel_counter_kernel__x", "some reason");
  log_fallback_once("custom_kernel_counter_kernel__x", "some reason");
  CHECK(route_counters().per_kernel.at("counter_kernel").fallbacks == 1);
  const std::string summary = route_summary();
  CHECK(summary.find("counter_kernel") != std::string::npos);
  CHECK(summary.find("m2v=2") != std::string::npos);
}
