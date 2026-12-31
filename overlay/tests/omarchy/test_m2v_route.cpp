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
  SUBCASE("SparseTexture maps onto the enabled sparseBinding feature") {
    using mlx::core::omarchy::m2v::M2vDeviceFeatures;
    auto doc = std::string(storage_only);
    doc.replace(
        doc.find("\"name\": \"k\","), 12,
        "\"name\": \"k\", \"capabilities\": [\"SparseTexture\"],");
    const std::string reason =
        validate_dispatch(parse_reflection(doc), 2, {256, 1, 1}, false);
    CHECK(reason.find("SparseTexture") != std::string::npos);
    M2vDeviceFeatures features;
    features.sparse_binding = true;
    CHECK(validate_dispatch(
              parse_reflection(doc), 2, {256, 1, 1}, false, features)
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
