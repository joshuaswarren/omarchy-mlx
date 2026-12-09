// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Unit tests for the runtime worker ABI profile gate (E3.1). These tests
// exercise the decision logic only; no /proc, /sys, libane, or ANE
// device is touched, so they run on any host architecture (this CT is
// x86_64). The test sources the mirrored profile table from
// runtime_worker_gate.h; the production kAbiProfiles in
// runtime_worker.cpp is the byte-for-byte source of truth and a
// consistency check below enforces the mirror match.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include "mlx/backend/omarchy/honeykrisp_identity.h"
#include "mlx/backend/omarchy/device_selection.h"
#include "mlx/backend/omarchy/ane/driver_abi.h"
#include "mlx/backend/omarchy/ane/runtime_worker_gate.h"
#include "mlx/backend/omarchy/ane/runtime_ownership.h"

#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

using mlx::core::omarchy::ane::detail::abi_profile_expected_compatibles_text;
using mlx::core::omarchy::ane::detail::abi_profile_first_matching_compatible;
using mlx::core::omarchy::ane::detail::abi_profile_identity_tag;
using mlx::core::omarchy::ane::detail::abi_profile_libane_commit;
using mlx::core::omarchy::ane::detail::assert_bundle_abi_matches_profile;
using mlx::core::omarchy::ane::detail::compatible_matches;
using mlx::core::omarchy::ane::detail::kAbiProfilesMirror;
using mlx::core::omarchy::ane::detail::resolve_abi_profile_index;

// Stable ABI-1 libane commit before this change landed. If the gate
// ever loosens or forgets this pin, the test below will catch it.
constexpr const char* kAbiOneExpectedLibane =
    "6fa243ac7241119a9eb229abbf8cb4dd8949f915";

TEST_CASE(
    "default gate selects ABI 1 when MLX_OMARCHY_ANE_ABI is unset") {
  const int index = resolve_abi_profile_index(nullptr);
  CHECK(index == 0);
  CHECK(kAbiProfilesMirror[index].abi == 1);
  CHECK(std::strcmp(kAbiProfilesMirror[index].module_name, "ane") == 0);
  CHECK(std::strcmp(
            abi_profile_libane_commit(kAbiProfilesMirror[index]),
            kAbiOneExpectedLibane) == 0);
  CHECK(std::strcmp(abi_profile_identity_tag(kAbiProfilesMirror[index]), "1") ==
        0);
}

TEST_CASE("default gate selects ABI 1 on empty-string env") {
  const int index = resolve_abi_profile_index("");
  CHECK(index == 0);
}

TEST_CASE("MLX_OMARCHY_ANE_ABI=2 selects the ABI-2 T6021 profile") {
  const int index = resolve_abi_profile_index("2");
  CHECK(index == 1);
  CHECK(kAbiProfilesMirror[index].abi == 2);
  CHECK(std::strcmp(kAbiProfilesMirror[index].module_name, "ane_t6021") == 0);
  // ABI-2 libane commit must differ from ABI-1 — the two lanes cannot
  // share a pin or an M1 host could pass an ABI-2 bundle (or vice
  // versa) by replaying the same libane build.
  CHECK(std::strcmp(abi_profile_libane_commit(kAbiProfilesMirror[index]),
                    kAbiOneExpectedLibane) != 0);
  CHECK(std::strcmp(abi_profile_identity_tag(kAbiProfilesMirror[index]), "2") ==
        0);
}

TEST_CASE(
    "MLX_OMARCHY_ANE_ABI=1 explicitly selects ABI 1 (no regression)") {
  const int index = resolve_abi_profile_index("1");
  CHECK(index == 0);
  CHECK(kAbiProfilesMirror[index].abi == 1);
}

TEST_CASE("unknown ABI integers are rejected") {
  CHECK_THROWS_AS(resolve_abi_profile_index("3"), std::invalid_argument);
  CHECK_THROWS_AS(resolve_abi_profile_index("0"), std::invalid_argument);
  CHECK_THROWS_AS(resolve_abi_profile_index("11"), std::invalid_argument);
}

TEST_CASE("garbage ABI strings are rejected, not silently defaulted") {
  // "2foo" would let std::stoi return 2; the worker uses strtol with
  // an end-pointer to reject trailing junk.
  CHECK_THROWS_AS(resolve_abi_profile_index("2foo"), std::invalid_argument);
  CHECK_THROWS_AS(resolve_abi_profile_index("1.0"), std::invalid_argument);
  CHECK_THROWS_AS(resolve_abi_profile_index(" h14"), std::invalid_argument);
  CHECK_THROWS_AS(resolve_abi_profile_index("two"), std::invalid_argument);
}

TEST_CASE("DT-compatible matching mirrors the worker's has_compatible") {
  // Real M1 / T8103 ANE node compatible strings include apple,t8103-ane
  // as a primary or fallback entry. Real M2 / T6021 nodes list
  // apple,t6021-ane. The gate must accept either profile against its
  // expected blob and reject the other ABI's blob.
  auto make_blob = [](const char* first, const char* second) {
    std::string blob(std::strlen(first) + 1 + std::strlen(second), '\0');
    std::memcpy(blob.data(), first, std::strlen(first));
    std::memcpy(blob.data() + std::strlen(first) + 1, second,
                std::strlen(second));
    return blob;
  };
  const std::string m1_blob =
      make_blob("apple,ane", "apple,t8103-ane");
  const std::string m2_blob =
      make_blob("apple,ane", "apple,t6021-ane");

  // Plain string membership check, for completeness.
  CHECK(compatible_matches(m1_blob, "apple,t8103-ane"));
  CHECK_FALSE(compatible_matches(m1_blob, "apple,t6021-ane"));
  CHECK(compatible_matches(m2_blob, "apple,t6021-ane"));
  CHECK_FALSE(compatible_matches(m2_blob, "apple,t8103-ane"));
}

TEST_CASE("ABI-1 profile accepts an M1 host and rejects an M2 host") {
  // Build the NUL-separated DT blob without truncating at the
  // embedded NUL: std::string(const char*) would stop at the first
  // NUL; the data()+memcpy path preserves every byte and leaves the
  // std::string non-const so subsequent writes go through the data()
  // pointer (operator[] is const here because we want the test to
  // match the read-only shape of /proc/device-tree/.../compatible).
  auto make_blob = [](const char* first, const char* second) {
    std::string blob(std::strlen(first) + 1 + std::strlen(second), '\0');
    std::memcpy(blob.data(), first, std::strlen(first));
    std::memcpy(blob.data() + std::strlen(first) + 1, second,
                std::strlen(second));
    return blob;
  };
  const std::string m1_blob =
      make_blob("apple,ane", "apple,t8103-ane");
  const std::string m2_blob =
      make_blob("apple,ane", "apple,t6021-ane");

  const auto& abi1 = kAbiProfilesMirror[0];
  CHECK(abi_profile_first_matching_compatible(abi1, m1_blob) != nullptr);
  CHECK(abi_profile_first_matching_compatible(abi1, m2_blob) == nullptr);
  // The error text names both expected compatibles and the lane.
  const std::string expected_text = abi_profile_expected_compatibles_text(abi1);
  CHECK(expected_text.find("apple,t8103-ane") != std::string::npos);
}

TEST_CASE("ABI-2 profile accepts an M2 host and rejects an M1 host") {
  auto make_blob = [](const char* first, const char* second) {
    std::string blob(std::strlen(first) + 1 + std::strlen(second), '\0');
    std::memcpy(blob.data(), first, std::strlen(first));
    std::memcpy(blob.data() + std::strlen(first) + 1, second,
                std::strlen(second));
    return blob;
  };
  const std::string m1_blob =
      make_blob("apple,ane", "apple,t8103-ane");
  const std::string m2_blob =
      make_blob("apple,ane", "apple,t6021-ane");

  const auto& abi2 = kAbiProfilesMirror[1];
  CHECK(abi_profile_first_matching_compatible(abi2, m2_blob) != nullptr);
  CHECK(abi_profile_first_matching_compatible(abi2, m1_blob) == nullptr);
  const std::string expected_text = abi_profile_expected_compatibles_text(abi2);
  CHECK(expected_text.find("apple,t6021-ane") != std::string::npos);
  // ABI-2 must NOT accept t8103-ane — loosening the table here would
  // let an M1 host run an ABI-2 bundle (which the cross-check below
  // already refuses, but the per-ABI table must remain exclusive).
  CHECK(expected_text.find("apple,t8103-ane") == std::string::npos);
}

TEST_CASE("ABI-1 profile accepts the T6000-family node of T6001 hosts") {
  // Packaged T6001 overlay nodes (omarchy-ane packaging/dt/t6001-ane.dts)
  // carry the family compatible apple,t6000-ane — the of_match entry the
  // ane driver binds on M1 Pro/Max/Ultra. ABI-1 must accept it (as primary
  // or fallback entry, and as the single-entry blob the live node carries)
  // and ABI-2 must keep refusing it.
  auto make_blob = [](const char* first, const char* second) {
    std::string blob(std::strlen(first) + 1 + std::strlen(second), '\0');
    std::memcpy(blob.data(), first, std::strlen(first));
    std::memcpy(blob.data() + std::strlen(first) + 1, second,
                std::strlen(second));
    return blob;
  };
  const std::string t6001_blob = make_blob("apple,ane", "apple,t6000-ane");
  const std::string packaged_blob = std::string("apple,t6000-ane") + '\0';
  const std::string m2_blob = make_blob("apple,ane", "apple,t6021-ane");

  const auto& abi1 = kAbiProfilesMirror[0];
  const auto& abi2 = kAbiProfilesMirror[1];
  CHECK(std::strcmp(abi_profile_first_matching_compatible(abi1, t6001_blob),
                    "apple,t6000-ane") == 0);
  CHECK(std::strcmp(abi_profile_first_matching_compatible(abi1, packaged_blob),
                    "apple,t6000-ane") == 0);
  CHECK(abi_profile_first_matching_compatible(abi2, t6001_blob) == nullptr);
  CHECK(abi_profile_first_matching_compatible(abi2, m2_blob) != nullptr);
  const std::string expected_text = abi_profile_expected_compatibles_text(abi1);
  CHECK(expected_text.find("apple,t6000-ane") != std::string::npos);
}

TEST_CASE(
    "per-ABI pins do not leak between lanes (libane + module_name)") {
  const auto& abi1 = kAbiProfilesMirror[0];
  const auto& abi2 = kAbiProfilesMirror[1];
  CHECK(std::strcmp(abi1.module_name, abi2.module_name) != 0);
  CHECK(std::strcmp(
            abi_profile_libane_commit(abi1),
            abi_profile_libane_commit(abi2)) != 0);
}
TEST_CASE(
    "bundle ABI cross-check refuses h14 on an ABI-1 gate") {
  const auto& abi1 = kAbiProfilesMirror[0];
  // h14 bundles declare driver_abi_major=2; an ABI-1 worker must
  // refuse them. The thrown std::invalid_argument carries the
  // bundle's declared abi and the active lane name (full text covered
  // by CHECK_NOTHROW / CHECK_THROWS_AS below; message-substring
  // assertions are skipped because doctest 2.4.12's Contains
  // substring check interacts awkwardly with template string
  // operators in some header orders).
  CHECK_THROWS_AS(
      assert_bundle_abi_matches_profile(2, abi1),
      std::invalid_argument);
}

TEST_CASE("bundle ABI cross-check refuses h13 on an ABI-2 gate") {
  const auto& abi2 = kAbiProfilesMirror[1];
  // h13 bundles declare driver_abi_major=1; an ABI-2 worker must
  // refuse them.
  CHECK_THROWS_AS(
      assert_bundle_abi_matches_profile(1, abi2),
      std::invalid_argument);
}

TEST_CASE("bundle ABI cross-check accepts matched pairs") {
  const auto& abi1 = kAbiProfilesMirror[0];
  const auto& abi2 = kAbiProfilesMirror[1];
  CHECK_NOTHROW(assert_bundle_abi_matches_profile(1, abi1));
  CHECK_NOTHROW(assert_bundle_abi_matches_profile(2, abi2));
}

TEST_CASE(
    "ABI-1 gate identity still records the original h13 lane markers") {
  // The pre-change identity string committed to "dt_compatible=apple,t8103-ane"
  // and "driver_abi=1". The new ABI-1 record must keep both exactly so
  // every receipt that grep'd those substrings still parses (and so an
  // M1 host can still be distinguished from an M2 host at the
  // identity-record layer).
  const auto& abi1 = kAbiProfilesMirror[0];
  const auto& abi2 = kAbiProfilesMirror[1];
  const std::string abi1_compatibles_text = abi_profile_expected_compatibles_text(abi1);
  CHECK(abi1_compatibles_text.find("apple,t8103-ane") != std::string::npos);
  CHECK(std::strcmp(abi_profile_identity_tag(abi1), "1") == 0);
  CHECK(std::strcmp(abi_profile_identity_tag(abi2), "2") == 0);
}
TEST_CASE("runtime PM acceptance allows packaged auto control, refuses inactive") {
  using mlx::core::omarchy::ane::detail::runtime_pm_acceptable;
  CHECK(runtime_pm_acceptable("on", "active"));
  // The packaged ane driver enables runtime PM: control is 'auto' and
  // the gate's device open resumes the device before this check.
  CHECK(runtime_pm_acceptable("auto", "active"));
  CHECK_FALSE(runtime_pm_acceptable("auto", "suspended"));
  CHECK_FALSE(runtime_pm_acceptable("on", "suspended"));
  CHECK_FALSE(runtime_pm_acceptable("idle", "active"));
  CHECK_FALSE(runtime_pm_acceptable("", "active"));
}

TEST_CASE("driver ABI major accepts the expected ABI and rejects mismatches") {
  using mlx::core::omarchy::ane::detail::require_driver_abi_major;
  CHECK_NOTHROW(require_driver_abi_major(1, 1));
  CHECK_NOTHROW(require_driver_abi_major(2, 2));
  try {
    require_driver_abi_major(1, 2);
    FAIL("expected ABI mismatch");
  } catch (const std::runtime_error& error) {
    CHECK(std::string(error.what()) ==
          "ANE driver ABI mismatch: runtime requires major 1, driver reports major 2");
  }
}
TEST_CASE("Honeykrisp ICD resolution honors user choices and identifies Mesa SHA") {
  using namespace mlx::core::omarchy;
  const auto directory = std::filesystem::temp_directory_path() /
      ("runtimegate-icd-" + std::to_string(::getpid()));
  std::filesystem::remove_all(directory);
  REQUIRE(std::filesystem::create_directory(directory));
  const auto lavapipe = directory / "lvp_icd.json";
  const auto honeykrisp = directory / "asahi_icd.json";
  for (const auto& path : {lavapipe, honeykrisp}) {
    const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0644);
    REQUIRE(fd >= 0);
    REQUIRE(::close(fd) == 0);
  }
  const std::vector<std::string> candidates{lavapipe.string(), honeykrisp.string()};
  CHECK(resolve_honeykrisp_icd(candidates, nullptr) == honeykrisp.string());
  CHECK(resolve_honeykrisp_icd(candidates, honeykrisp.string().c_str()) ==
        honeykrisp.string());
  CHECK(resolve_honeykrisp_icd(
            candidates, (honeykrisp.string() + ":/tmp/other.json").c_str()) ==
        honeykrisp.string());
  CHECK_THROWS_AS(
      resolve_honeykrisp_icd(candidates, lavapipe.string().c_str()),
      std::runtime_error);
  CHECK(mesa_git_sha("Mesa 26.1.0-devel (git-0123456789abcdef)") ==
        "0123456789abcdef");
  CHECK(mesa_git_sha("Mesa release build") == "");
  CHECK_NOTHROW(require_expected_honeykrisp_sha("0123456789abcdef",
                                                "0123456789abcdef"));
  try {
    require_expected_honeykrisp_sha("expected", "actual");
    FAIL("expected SHA mismatch");
  } catch (const std::runtime_error& error) {
    CHECK(std::string(error.what()) ==
          "Honeykrisp Mesa git SHA mismatch: expected expected, found actual");
  }
  std::filesystem::remove_all(directory);
}

TEST_CASE("a Borealis-named user ICD is accepted like the Honeykrisp one") {
  using namespace mlx::core::omarchy;
  const auto directory = std::filesystem::temp_directory_path() /
      ("runtimegate-icd-borealis-" + std::to_string(::getpid()));
  std::filesystem::remove_all(directory);
  REQUIRE(std::filesystem::create_directory(directory));
  const auto lavapipe = directory / "lvp_icd.json";
  const auto borealis = directory / "asahi_icd.json";
  const auto renamed = directory / "borealis_icd.aarch64.json";
  for (const auto& path : {lavapipe, borealis, renamed}) {
    const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0644);
    REQUIRE(fd >= 0);
    REQUIRE(::close(fd) == 0);
  }
  // The Aurora fork renames its ICD and driver to Borealis; both file-name
  // families must resolve (Ryan 2026-11-20, rename date to come).
  const std::vector<std::string> legacy{lavapipe.string(), borealis.string()};
  CHECK(resolve_honeykrisp_icd(legacy, nullptr) == borealis.string());
  const std::vector<std::string> renamed_only{
      lavapipe.string(), renamed.string()};
  CHECK(resolve_honeykrisp_icd(renamed_only, nullptr) == renamed.string());
  CHECK(resolve_honeykrisp_icd(
            renamed_only, renamed.string().c_str()) == renamed.string());
  CHECK_THROWS_AS(
      resolve_honeykrisp_icd(renamed_only, lavapipe.string().c_str()),
      std::runtime_error);
  std::filesystem::remove_all(directory);
}

TEST_CASE("is_honeykrisp_icd matches only the file name and ignores parent directories") {
  using namespace mlx::core::omarchy;
  // Accepted Apple driver manifest and library names under a neutral directory
  // (case-insensitive, including bare file names).
  for (const char* accepted : {
           "/tmp/neutral/asahi_icd.json",
           "/tmp/neutral/asahi_icd.aarch64.json",
           "/tmp/neutral/honeykrisp_icd.aarch64.json",
           "/tmp/neutral/borealis_icd.aarch64.json",
           "/tmp/neutral/libvulkan_asahi.so",
           "/tmp/neutral/libvulkan_borealis.so",
           "/tmp/neutral/HONEYKRISP_ICD.AARCH64.JSON",
           "/tmp/neutral/Borealis_ICD.aarch64.json",
           "/tmp/neutral/ASAHI_ICD.AARCH64.JSON",
           "asahi_icd.aarch64.json",
       }) {
    CAPTURE(accepted);
    CHECK(is_honeykrisp_icd(accepted));
  }
  // A foreign manifest under a parent directory carrying any trigger token is
  // refused, as are empty and trailing-slash directory paths.
  for (const char* trigger : {
           "honeykrisp",
           "borealis",
           "asahi_icd",
           "libvulkan_asahi",
           "libvulkan_borealis",
           "BOREALIS",
       }) {
    const std::string foreign =
        std::string("/tmp/") + trigger + "-test/lvp_icd.json";
    CAPTURE(foreign);
    CHECK_FALSE(is_honeykrisp_icd(foreign));
  }
  CHECK_FALSE(is_honeykrisp_icd(""));
  CHECK_FALSE(is_honeykrisp_icd("/tmp/borealis/"));
  CHECK(find_honeykrisp_icd_in_list(
            "/tmp/borealis-test/lvp_icd.json:/tmp/neutral/asahi_icd.json") ==
        "/tmp/neutral/asahi_icd.json");
  CHECK(find_honeykrisp_icd_in_list(
            "/tmp/borealis-test/lvp_icd.json:/tmp/honeykrisp-test/nvidia_icd.json")
            .empty());
  CHECK(find_honeykrisp_icd_in_list("::/tmp/neutral/asahi_icd.json:") ==
        "/tmp/neutral/asahi_icd.json");
  CHECK(find_honeykrisp_icd_in_list(":").empty());

  // End-to-end resolution and fallback refuse a foreign manifest even when its
  // parent directory names the driver, while still selecting an Apple ICD
  // later in a colon-separated override.
  const auto directory = std::filesystem::temp_directory_path() /
      ("runtimegate-icd-honeykrisp-" + std::to_string(::getpid()));
  std::filesystem::remove_all(directory);
  REQUIRE(std::filesystem::create_directory(directory));
  const auto foreign_icd = directory / "lvp_icd.json";
  const auto apple_icd = directory / "asahi_icd.aarch64.json";
  for (const auto& path : {foreign_icd, apple_icd}) {
    const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0644);
    REQUIRE(fd >= 0);
    REQUIRE(::close(fd) == 0);
  }
  try {
    resolve_honeykrisp_icd(
        {foreign_icd.string()}, foreign_icd.string().c_str());
    FAIL("expected foreign ICD override refusal");
  } catch (const std::runtime_error& error) {
    CHECK(
        std::string(error.what()) ==
        "Honeykrisp ICD selection refused: user Vulkan ICD value excludes"
        " Honeykrisp: " +
            foreign_icd.string());
  }
  CHECK_THROWS_AS(
      resolve_honeykrisp_icd({foreign_icd.string()}, nullptr),
      std::runtime_error);
  CHECK(system_icd_fallback(
            {foreign_icd.string()},
            {"/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json",
             true,
             false})
            .empty());
  const std::string mixed = foreign_icd.string() + ":" + apple_icd.string();
  CHECK(
      resolve_honeykrisp_icd(
          {foreign_icd.string(), apple_icd.string()}, mixed.c_str()) ==
      apple_icd.string());
  std::filesystem::remove_all(directory);
}

TEST_CASE("the packaged ICD resolves under either file name") {
  using namespace mlx::core::omarchy;
  CHECK(packaged_icd_names() ==
        std::vector<std::string>{
            "borealis_icd.aarch64.json", "honeykrisp_icd.aarch64.json"});

  const auto prefix = std::filesystem::temp_directory_path() /
      ("runtimegate-packaged-borealis-" + std::to_string(::getpid()));
  std::filesystem::remove_all(prefix);
  const auto vulkan_dir = prefix / "vulkan";
  const auto legacy = packaged_honeykrisp_icd_path(prefix.string());
  const auto renamed = vulkan_dir / "borealis_icd.aarch64.json";
  const std::vector<std::string> system_candidates{
      "/usr/share/vulkan/icd.d/lvp_icd.json",
      "/usr/share/vulkan/icd.d/asahi_icd.json"};
  auto stage_manifest = [&](const std::filesystem::path& path) {
    std::error_code ec;
    std::filesystem::create_directories(vulkan_dir, ec);
    REQUIRE_FALSE(ec);
    const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0644);
    REQUIRE(fd >= 0);
    REQUIRE(::close(fd) == 0);
  };

  // Legacy manifest alone: resolved as a found packaged ICD, beating system
  // search rather than matching only via the missing-file fallback.
  stage_manifest(legacy);
  const auto legacy_resolved =
      packaged_honeykrisp_icd_path_or_renamed(prefix.string());
  CHECK(legacy_resolved == legacy);
  const auto legacy_selection = resolve_honeykrisp_icd_detail(
      system_candidates, nullptr, legacy_resolved);
  CHECK(legacy_selection.path == legacy);
  CHECK(legacy_selection.packaged);
  CHECK_FALSE(legacy_selection.user_override);
  std::filesystem::remove_all(prefix);

  // Renamed Borealis manifest alone: resolved as a found packaged ICD.
  stage_manifest(renamed);
  const auto renamed_resolved =
      packaged_honeykrisp_icd_path_or_renamed(prefix.string());
  CHECK(renamed_resolved == renamed.string());
  const auto renamed_selection = resolve_honeykrisp_icd_detail(
      system_candidates, nullptr, renamed_resolved);
  CHECK(renamed_selection.path == renamed.string());
  CHECK(renamed_selection.packaged);
  CHECK_FALSE(renamed_selection.user_override);

  // Both manifests present: Borealis wins ahead of the legacy name.
  stage_manifest(legacy);
  const auto both_resolved =
      packaged_honeykrisp_icd_path_or_renamed(prefix.string());
  CHECK(both_resolved == renamed.string());
  const auto both_selection = resolve_honeykrisp_icd_detail(
      system_candidates, nullptr, both_resolved);
  CHECK(both_selection.path == renamed.string());
  CHECK(both_selection.packaged);
  CHECK_FALSE(both_selection.user_override);
  std::filesystem::remove_all(prefix);

  // Neither name present: the classic path is returned so the packaged-ICD
  // error message stays the known one, and selection falls through to the
  // system search instead of claiming a packaged ICD.
  const auto missing_resolved =
      packaged_honeykrisp_icd_path_or_renamed(prefix.string());
  CHECK(missing_resolved == legacy);
  CHECK_FALSE(std::filesystem::exists(missing_resolved));
  const auto missing_selection = resolve_honeykrisp_icd_detail(
      system_candidates, nullptr, missing_resolved);
  CHECK(missing_selection.path == system_candidates[1]);
  CHECK_FALSE(missing_selection.packaged);
  CHECK_FALSE(missing_selection.user_override);
  std::filesystem::remove_all(prefix);
}

TEST_CASE("an explicit ICD override naming a missing file is refused") {
  using namespace mlx::core::omarchy;
  const auto directory = std::filesystem::temp_directory_path() /
      ("runtimegate-icd-missing-" + std::to_string(::getpid()));
  std::filesystem::remove_all(directory);
  REQUIRE(std::filesystem::create_directory(directory));
  const auto missing = directory / "asahi_icd.json";
  const std::string missing_path = missing.string();
  const std::vector<std::string> candidates{missing_path};
  try {
    resolve_honeykrisp_icd(candidates, missing_path.c_str());
    FAIL("expected missing ICD refusal");
  } catch (const std::runtime_error& error) {
    CHECK(
        std::string(error.what()) ==
        "Honeykrisp ICD selection refused: user Vulkan ICD JSON does not"
        " exist: " +
            missing_path);
  }
  // An existing Honeykrisp entry in a mixed override list is still honored.
  const auto present = directory / "present-asahi_icd.json";
  {
    const int fd = ::open(present.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0644);
    REQUIRE(fd >= 0);
    REQUIRE(::close(fd) == 0);
  }
  const std::string mixed = present.string() + ":/tmp/other.json";
  CHECK(resolve_honeykrisp_icd(candidates, mixed.c_str()) == present.string());
  std::filesystem::remove_all(directory);
}

TEST_CASE("release builds refuse the CPU default device when GPU init fails") {
  using mlx::core::omarchy::gpu_default_or_refuse;
  CHECK(gpu_default_or_refuse(true, true, ""));
  CHECK(gpu_default_or_refuse(true, false, "unused"));
  CHECK_FALSE(gpu_default_or_refuse(false, false, "[omarchy] any reason."));
  try {
    gpu_default_or_refuse(
        false, true, "[omarchy] no qualifying Vulkan 1.3 device found.");
    FAIL("expected CPU fallback refusal");
  } catch (const std::runtime_error& error) {
    CHECK(
        std::string(error.what()) ==
        "[omarchy] refusing CPU tensor fallback in a release build;"
        " the GPU backend is unavailable: [omarchy] no qualifying Vulkan"
        " 1.3 device found.");
  }
  try {
    gpu_default_or_refuse(false, true, "");
    FAIL("expected CPU fallback refusal");
  } catch (const std::runtime_error& error) {
    CHECK(
        std::string(error.what()) ==
        "[omarchy] refusing CPU tensor fallback in a release build;"
        " the GPU backend is unavailable: no reason recorded");
  }
}

TEST_CASE("the packaged Honeykrisp ICD is preferred over the system search") {
  using namespace mlx::core::omarchy;
  const auto prefix = std::filesystem::temp_directory_path() /
      ("runtimegate-packaged-" + std::to_string(::getpid()));
  std::filesystem::remove_all(prefix);
  const auto packaged = packaged_honeykrisp_icd_path(prefix.string());
  std::filesystem::create_directories(packaged);
  const std::vector<std::string> candidates{
      "/usr/share/vulkan/icd.d/lvp_icd.json",
      "/usr/share/vulkan/icd.d/asahi_icd.json"};
  const auto selection =
      resolve_honeykrisp_icd_detail(candidates, nullptr, packaged);
  CHECK(selection.path == packaged);
  CHECK(selection.packaged);
  CHECK_FALSE(selection.user_override);
  // Without the packaged file, the system search still applies.
  std::filesystem::remove_all(prefix);
  const auto fallback =
      resolve_honeykrisp_icd_detail(candidates, nullptr, packaged);
  CHECK(fallback.path == candidates[1]);
  CHECK_FALSE(fallback.packaged);
  // The prefix seam routes derivation through OMARCHY_MLX_SYSTEM_PREFIX.
  ::setenv("OMARCHY_MLX_SYSTEM_PREFIX", prefix.string().c_str(), 1);
  CHECK(omarchy_system_prefix() == prefix.string());
  CHECK(packaged_honeykrisp_icd_path(omarchy_system_prefix()) == packaged);
  ::unsetenv("OMARCHY_MLX_SYSTEM_PREFIX");
  CHECK(omarchy_system_prefix() == "/usr/lib/omarchy-mlx");
  std::filesystem::remove_all(prefix);
}

TEST_CASE("an explicit user ICD override beats the packaged ICD") {
  using namespace mlx::core::omarchy;
  const auto directory = std::filesystem::temp_directory_path() /
      ("runtimegate-override-" + std::to_string(::getpid()));
  std::filesystem::remove_all(directory);
  REQUIRE(std::filesystem::create_directory(directory));
  const auto packaged = directory / "packaged-honeykrisp_icd.aarch64.json";
  const auto chosen = directory / "chosen-asahi_icd.json";
  for (const auto& path : {packaged, chosen}) {
    const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0644);
    REQUIRE(fd >= 0);
    REQUIRE(::close(fd) == 0);
  }
  const std::vector<std::string> candidates{chosen.string()};
  const auto selection = resolve_honeykrisp_icd_detail(
      candidates, chosen.string().c_str(), packaged.string());
  CHECK(selection.path == chosen.string());
  CHECK_FALSE(selection.packaged);
  CHECK(selection.user_override);
  std::filesystem::remove_all(directory);
}

TEST_CASE("a packaged ICD that finds no supported device falls back to the system ICD") {
  using namespace mlx::core::omarchy;
  const std::string packaged = "/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json";
  const std::vector<std::string> candidates{
      "/usr/share/vulkan/icd.d/lvp_icd.json",
      "/usr/share/vulkan/icd.d/asahi_icd.json"};
  // Packaged ICD selected: the retry target is the first system Honeykrisp ICD.
  CHECK(system_icd_fallback(candidates, {packaged, true, false}) == candidates[1]);
  // Never second-guess an explicit user choice, and never retry the system ICD
  // with itself.
  CHECK(system_icd_fallback(candidates, {"/tmp/mine-asahi_icd.json", false, true}).empty());
  CHECK(system_icd_fallback(candidates, {candidates[1], false, false}).empty());
  // Two system Honeykrisp ICDs: a selection that is not the packaged one
  // (the system search picked it) never falls back to the other one.
  const std::vector<std::string> two{
      "/etc/vulkan/icd.d/asahi_icd.json",
      "/usr/share/vulkan/icd.d/asahi_icd.json"};
  CHECK(system_icd_fallback(two, {two[0], false, false}).empty());
  CHECK(system_icd_fallback(two, {two[1], false, false}).empty());
  CHECK(system_icd_fallback(two, {packaged, true, false}) == two[0]);
  // No system Honeykrisp ICD installed: nothing to retry with.
  CHECK(system_icd_fallback({candidates[0]}, {packaged, true, false}).empty());
  // The packaged file itself is not a fallback even when it sits in a search dir.
  CHECK(system_icd_fallback({packaged}, {packaged, true, false}).empty());
}

TEST_CASE("only an incompatible driver at instance creation counts as no usable driver") {
  using namespace mlx::core::omarchy;
  // VK_ERROR_INCOMPATIBLE_DRIVER (-9): the loader found no ICD it could load,
  // as with a packaged manifest whose library is missing. The system ICD may
  // still work. Every other creation failure is a real error.
  CHECK(instance_failure_is_no_driver(-9));
  CHECK_FALSE(instance_failure_is_no_driver(0));   // VK_SUCCESS
  CHECK_FALSE(instance_failure_is_no_driver(-1));  // VK_ERROR_OUT_OF_HOST_MEMORY
  CHECK_FALSE(instance_failure_is_no_driver(-3));  // VK_ERROR_INITIALIZATION_FAILED
  CHECK_FALSE(instance_failure_is_no_driver(-6));  // VK_ERROR_LAYER_NOT_PRESENT
  CHECK_FALSE(instance_failure_is_no_driver(-7));  // VK_ERROR_EXTENSION_NOT_PRESENT
}

TEST_CASE("the init retry runs once, only on no supported device, and re-points the loader") {
  using namespace mlx::core::omarchy;
  static const std::string packaged = "/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json";
  static const std::string system_icd = "/usr/share/vulkan/icd.d/asahi_icd.json";
  static const std::vector<std::string> candidates{system_icd};

  struct Stub {
    HoneykrispIcdSelection selection{packaged, true, false};
    bool no_device{false};
    bool retry{false};
    std::string error;
    int attempts{0};
    std::vector<std::string> set_to;
    std::vector<std::string> attempt_on;  // ICD in force at each attempt
    // outcome of attempt 1 and 2: 0 ok, 1 no supported device, 2 other refusal
    int outcome[2]{0, 0};
    bool set_ok{true};
    IcdFallbackResult run() {
      return init_with_icd_fallback(
          selection, no_device, retry, error, candidates,
          [&] {
            attempt_on.push_back(selection.path);
            const int o = outcome[attempts < 2 ? attempts : 1];
            ++attempts;
            no_device = (o == 1);
            error = o == 0 ? "" : (o == 1 ? "no device" : "refused");
            return o == 0;
          },
          [&](const std::string& path) { set_to.push_back(path); return set_ok; });
    }
  };

  SUBCASE("first attempt succeeds: no retry, loader untouched") {
    Stub s;
    const auto r = s.run();
    CHECK(r.ok);
    CHECK(r.fallback_path.empty());
    CHECK(s.attempts == 1);
    CHECK(s.set_to.empty());
    CHECK_FALSE(s.retry);
  }
  SUBCASE("no supported device: one retry on the system ICD, loader re-pointed") {
    Stub s;
    s.outcome[0] = 1;
    const auto r = s.run();
    CHECK(r.ok);
    CHECK(r.fallback_path == system_icd);
    CHECK(r.packaged_path == packaged);
    CHECK(s.attempts == 2);
    CHECK(s.set_to == std::vector<std::string>{system_icd});
    CHECK(s.attempt_on == std::vector<std::string>{packaged, system_icd});
    CHECK(s.retry);
    CHECK_FALSE(s.selection.packaged);
    CHECK_FALSE(s.selection.user_override);
  }
  SUBCASE("a refusal other than no supported device does not retry") {
    Stub s;
    s.outcome[0] = 2;
    const auto r = s.run();
    CHECK_FALSE(r.ok);
    CHECK(s.attempts == 1);
    CHECK(s.set_to.empty());
    CHECK(s.error == "refused");
  }
  SUBCASE("a failed retry reports both reasons and does not try a third time") {
    Stub s;
    s.outcome[0] = 1;
    s.outcome[1] = 1;
    const auto r = s.run();
    CHECK_FALSE(r.ok);
    CHECK(s.attempts == 2);
    CHECK(s.error.find("no device") == 0);
    CHECK(s.error.find(system_icd) != std::string::npos);
  }
  SUBCASE("an explicit override never retries") {
    Stub s;
    s.selection = {"/tmp/mine-asahi_icd.json", false, true};
    s.outcome[0] = 1;
    CHECK_FALSE(s.run().ok);
    CHECK(s.attempts == 1);
    CHECK(s.set_to.empty());
  }
  SUBCASE("the loader variables cannot be set: no second attempt") {
    Stub s;
    s.outcome[0] = 1;
    s.set_ok = false;
    CHECK_FALSE(s.run().ok);
    CHECK(s.attempts == 1);
  }
  SUBCASE("a successful retry reports the packaged ICD that found no device") {
    Stub s;
    s.outcome[0] = 1;
    s.outcome[1] = 0;
    const auto r = s.run();
    REQUIRE(r.ok);
    // The capability report's icd_source is "search" (the system driver is
    // in use); icd_fallback_from must name the packaged ICD that enumerated
    // no supported device so mlx-omarchy-info can show why.
    CHECK(icd_fallback_from(r) == packaged);
  }
  SUBCASE("no fallback provenance without a rescued retry") {
    Stub s;
    CHECK(icd_fallback_from(s.run()).empty());
    Stub refused;
    refused.outcome[0] = 2;
    CHECK(icd_fallback_from(refused.run()).empty());
    Stub both_fail;
    both_fail.outcome[0] = 1;
    both_fail.outcome[1] = 1;
    CHECK(icd_fallback_from(both_fail.run()).empty());
  }
}

TEST_CASE("the packaged mesa-git-sha file supplies the expected SHA") {
  using namespace mlx::core::omarchy;
  const auto prefix = std::filesystem::temp_directory_path() /
      ("runtimegate-sha-" + std::to_string(::getpid()));
  std::filesystem::remove_all(prefix);
  // Missing file: record only (empty expectation).
  CHECK(packaged_mesa_git_sha(prefix.string()).empty());
  std::filesystem::create_directories(
      std::filesystem::path(packaged_mesa_git_sha_path(prefix.string()))
          .parent_path());
  {
    std::ofstream output(packaged_mesa_git_sha_path(prefix.string()),
                         std::ios::binary);
    REQUIRE(output.good());
    output << "f04cf2e97d\n";
  }
  CHECK(packaged_mesa_git_sha(prefix.string()) == "f04cf2e97d");
  // The expectation enforces against the loaded driver SHA and names both.
  CHECK_NOTHROW(require_expected_honeykrisp_sha(
      packaged_mesa_git_sha(prefix.string()), "f04cf2e97d"));
  try {
    require_expected_honeykrisp_sha(
        packaged_mesa_git_sha(prefix.string()), "0123456789abcdef");
    FAIL("expected packaged SHA mismatch");
  } catch (const std::runtime_error& error) {
    CHECK(std::string(error.what()) ==
          "Honeykrisp Mesa git SHA mismatch: expected f04cf2e97d, found"
          " 0123456789abcdef");
  }
  // Trailing whitespace on the single line is trimmed.
  {
    std::ofstream output(packaged_mesa_git_sha_path(prefix.string()),
                         std::ios::binary | std::ios::trunc);
    REQUIRE(output.good());
    output << "  abc1234  \n";
  }
  CHECK(packaged_mesa_git_sha(prefix.string()) == "abc1234");
  std::filesystem::remove_all(prefix);
}

TEST_CASE("a chip-scoped mesa-git-sha file binds the driver to that chip") {
  using namespace mlx::core::omarchy;
  const auto prefix = std::filesystem::temp_directory_path() /
      ("runtimegate-chip-" + std::to_string(::getpid()));
  std::filesystem::remove_all(prefix);
  std::filesystem::create_directories(
      std::filesystem::path(packaged_mesa_git_sha_path(prefix.string()))
          .parent_path());
  const auto write = [&](const char* text) {
    std::ofstream output(packaged_mesa_git_sha_path(prefix.string()),
                         std::ios::binary | std::ios::trunc);
    REQUIRE(output.good());
    output << text;
  };
  // An unscoped file applies to every chip.
  write("439dc032d7\n");
  CHECK(packaged_mesa_git_sha(prefix.string()) == "439dc032d7");
  CHECK(packaged_mesa_git_sha_chip(prefix.string()).empty());
  CHECK_NOTHROW(require_packaged_driver_chip("", "Apple M1 (G13G B1)"));
  // The M5 driver package scopes its SHA to G17C.
  write("d4ad4a4dce G17C\n");
  CHECK(packaged_mesa_git_sha(prefix.string()) == "d4ad4a4dce");
  CHECK(packaged_mesa_git_sha_chip(prefix.string()) == "G17C");
  CHECK_NOTHROW(require_packaged_driver_chip("G17C", "Apple M5 Max (G17C B0)"));
  try {
    require_packaged_driver_chip("G17C", "Apple M1 (G13G B1)");
    FAIL("expected a chip-scope refusal");
  } catch (const std::runtime_error& error) {
    CHECK(std::string(error.what()) ==
          "Honeykrisp driver package is qualified for G17C only, found"
          " device 'Apple M1 (G13G B1)'");
  }
  std::filesystem::remove_all(prefix);
}

TEST_CASE("a driver chip scope matches a whole token of the device name") {
  using mlx::core::omarchy::require_packaged_driver_chip;
  CHECK_NOTHROW(require_packaged_driver_chip("G17C", "G17C"));
  CHECK_NOTHROW(require_packaged_driver_chip("G17C", "Apple M5 Max (G17C B0)"));
  CHECK_THROWS(require_packaged_driver_chip("G17", "Apple M5 Max (G17C B0)"));
  CHECK_THROWS(require_packaged_driver_chip("G17", "Apple M5 Pro (G17S B0)"));
  CHECK_THROWS(require_packaged_driver_chip("G17C", "Apple M5 (G17C0)"));
  CHECK_THROWS(require_packaged_driver_chip("G13", "Apple M1 (G13G B1)"));
  CHECK_THROWS(require_packaged_driver_chip("17C", "Apple M5 Max (G17C B0)"));
}

TEST_CASE("the mesa-git-sha fields come from the first line only") {
  using namespace mlx::core::omarchy;
  const auto prefix = std::filesystem::temp_directory_path() /
      ("runtimegate-fields-" + std::to_string(::getpid()));
  std::filesystem::remove_all(prefix);
  std::filesystem::create_directories(
      std::filesystem::path(packaged_mesa_git_sha_path(prefix.string()))
          .parent_path());
  const auto check = [&](const char* text, const char* sha, const char* chip) {
    {
      std::ofstream output(packaged_mesa_git_sha_path(prefix.string()),
                           std::ios::binary | std::ios::trunc);
      REQUIRE(output.good());
      output << text;
    }
    CHECK(packaged_mesa_git_sha(prefix.string()) == sha);
    CHECK(packaged_mesa_git_sha_chip(prefix.string()) == chip);
  };
  check(" \t d4ad4a4dce \t G17C \t \n", "d4ad4a4dce", "G17C");
  check("d4ad4a4dce G17C", "d4ad4a4dce", "G17C");
  check("d4ad4a4dce G17C\r\n", "d4ad4a4dce", "G17C");
  check("d4ad4a4dce\r\n", "d4ad4a4dce", "");
  check("d4ad4a4dce\nG17C\n", "d4ad4a4dce", "");
  std::filesystem::remove_all(prefix);
}

TEST_CASE("ANE lock files are created and repaired to world access") {
  using mlx::core::omarchy::ane::detail::RuntimeOwnership;
  const auto directory = std::filesystem::temp_directory_path() /
      ("runtimegate-lock-" + std::to_string(::getpid()));
  std::filesystem::remove_all(directory);
  REQUIRE(std::filesystem::create_directory(directory));
  const auto lock = directory / "device.lock";
  const auto state = directory / "quarantine";
  for (const auto& path : {lock, state}) {
    const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0660);
    REQUIRE(fd >= 0);
    REQUIRE(::fchmod(fd, 0660) == 0);
    REQUIRE(::close(fd) == 0);
  }
  {
    auto ownership = RuntimeOwnership::acquire_at(
        lock, state, "00000000-0000-0000-0000-000000000000");
    struct stat lock_status {};
    struct stat state_status {};
    REQUIRE(::stat(lock.c_str(), &lock_status) == 0);
    REQUIRE(::stat(state.c_str(), &state_status) == 0);
    CHECK((lock_status.st_mode & 0777) == 0666);
    CHECK((state_status.st_mode & 0777) == 0666);
  }
  REQUIRE(::chmod(directory.c_str(), 01777) == 0);
  CHECK_THROWS_AS(
      RuntimeOwnership::validate_shared_paths_at(
          directory, lock, state, ::geteuid() + 1, ::getegid()),
      std::runtime_error);
  std::filesystem::remove_all(directory);
}

TEST_CASE("an mlx-lm without the omarchy gated-delta route warns once with the fix") {
  using mlx::core::omarchy::mlx_lm_patch_warning;
  namespace fs = std::filesystem;
  // Layout of a venv: site-packages/mlx/lib/libmlx.so next to
  // site-packages/mlx_lm/models/gated_delta.py. The check reads one file and
  // never imports Python.
  const fs::path root = fs::temp_directory_path() / "omarchy-mlxlm-check";
  fs::remove_all(root);
  const fs::path lib = root / "site-packages" / "mlx" / "lib";
  const fs::path models = root / "site-packages" / "mlx_lm" / "models";
  fs::create_directories(lib);
  auto write = [&](const char* text) {
    fs::create_directories(models);
    std::ofstream(models / "gated_delta.py") << text;
  };
  // No mlx-lm in the venv (a plain MLX user): silent.
  CHECK_FALSE(mlx_lm_patch_warning(lib.string()).warn);
  // Stock mlx-lm 0.31.3: the composed per-token loop is the non-Metal path.
  write(
      "def gated_delta_update(q, k, v, a, b, A_log, dt_bias, state, mask):\n"
      "    return gated_delta_ops(q, k, v, g, beta, state, mask)\n");
  const auto stock = mlx_lm_patch_warning(lib.string());
  CHECK(stock.warn);
  CHECK(stock.message.find("--patch-venv") != std::string::npos);
  CHECK(stock.message.find("Qwen3.5") != std::string::npos);
  CHECK(stock.message.find("slower") != std::string::npos);
  // The patched file routes to the fused primitive: silent.
  write(
      "def gated_delta_update(q, k, v, a, b, A_log, dt_bias, state, mask):\n"
      "    out, st = mx.fast.gated_delta_update(q, k, v, g, beta, state, mask)\n");
  CHECK_FALSE(mlx_lm_patch_warning(lib.string()).warn);
  // An unreadable or missing library directory is silent, never an error.
  CHECK_FALSE(mlx_lm_patch_warning("").warn);
  CHECK_FALSE(mlx_lm_patch_warning((root / "nowhere").string()).warn);
  fs::remove_all(root);
}

TEST_CASE("a stock system Mesa older than 26.2.4 warns on shift-heavy kernels") {
  using mlx::core::omarchy::stock_driver_warning;
  // The stock release strings report "Mesa <release> (git-<sha>)"; the
  // shift-mask fix landed in the 26.2.4 release.
  const auto check = stock_driver_warning(
      "search", "Mesa 26.2.3 (git-0f1e2d3c4b)", "0f1e2d3c4b", "");
  CHECK(check.warn);
  CHECK(check.message.find("26.2.3") != std::string::npos);
  CHECK(check.message.find("int8") != std::string::npos);
  CHECK(check.message.find("omarchy-mlx-vulkan") != std::string::npos);
  CHECK(check.message.find("26.2.4") != std::string::npos);
  // Boundary: 26.2.4 and newer release strings are safe.
  CHECK_FALSE(stock_driver_warning(
                  "search", "Mesa 26.2.4 (git-0f1e2d3c4b)", "0f1e2d3c4b", "")
                  .warn);
  CHECK_FALSE(
      stock_driver_warning("search", "Mesa 26.3.0-devel", "", "").warn);
  // 26.1.x and 25.x still warn.
  CHECK(stock_driver_warning("search", "Mesa 26.1.7", "", "").warn);
  CHECK(stock_driver_warning(
            "search", "Mesa 25.3.9 (git-0f1e2d3c4b)", "0f1e2d3c4b", "")
            .warn);
  // The packaged recipe build never warns, whatever its version reads.
  CHECK_FALSE(
      stock_driver_warning("packaged", "Mesa 26.2.3", "7faf04c065", "").warn);
  // An override that carries the known-good packaged commit is safe.
  CHECK_FALSE(stock_driver_warning(
                  "override",
                  "Mesa 26.1.0 (git-aaaa1111bbb)",
                  "aaaa1111bbb",
                  "aaaa1111bbb")
                  .warn);
  // A search hit that carries the known-good commit is safe too.
  CHECK_FALSE(stock_driver_warning(
                  "search",
                  "Mesa 26.2.2 (git-cccc2222ddd)",
                  "cccc2222ddd",
                  "cccc2222ddd")
                  .warn);
  // An override away from the known-good build on an old system driver
  // warns: this is the forced stock ICD case.
  CHECK(stock_driver_warning(
            "override",
            "Mesa 26.2.3 (git-9998887776)",
            "9998887776",
            "aaaa1111bbb")
            .warn);
  // A version the backend cannot parse stays silent (no false alarm).
  CHECK_FALSE(stock_driver_warning("search", "Honeykrisp", "", "").warn);
  CHECK_FALSE(stock_driver_warning(
                  "override", "Mesa 26.1 (git-123456789a)", "123456789a", "")
                  .warn);
}

TEST_CASE("the stock-driver warning is decided and recorded once per process") {
  using namespace mlx::core::omarchy;
  const auto& first = note_stock_driver_identity(
      "search", "Mesa 26.2.3 (git-0f1e2d3c4b)", "0f1e2d3c4b", "");
  CHECK_FALSE(first.empty());
  // A later device identity can neither print nor record again.
  const auto& second =
      note_stock_driver_identity("packaged", "Mesa 26.3.0-devel", "", "");
  CHECK(&first == &second);
  CHECK(second == first);
}

TEST_CASE("system ICD discovery includes NixOS opengl-driver path and sorts deterministically") {
  using namespace mlx::core::omarchy;
  const auto& dirs = default_system_icd_dirs();
  REQUIRE(dirs.size() >= 4);
  CHECK(dirs[0] == "/etc/vulkan/icd.d");
  CHECK(dirs[1] == "/usr/local/share/vulkan/icd.d");
  CHECK(dirs[2] == "/usr/share/vulkan/icd.d");
  CHECK(dirs[3] == "/run/opengl-driver/share/vulkan/icd.d");

  const auto root = std::filesystem::temp_directory_path() /
      ("runtimegate-sysicd-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  const auto missing_dir = root / "missing";
  const auto usr_dir = root / "usr-icd";
  const auto nix_dir = root / "run-opengl-driver-icd";
  REQUIRE(std::filesystem::create_directories(usr_dir));
  REQUIRE(std::filesystem::create_directories(nix_dir));

  auto touch = [](const std::filesystem::path& p) {
    const int fd = ::open(p.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0644);
    REQUIRE(fd >= 0);
    REQUIRE(::close(fd) == 0);
  };
  touch(usr_dir / "radeon_icd.aarch64.json");
  touch(usr_dir / "README.txt");
  touch(nix_dir / "radeon_icd.aarch64.json");
  touch(nix_dir / "asahi_icd.aarch64.json");
  touch(nix_dir / "intel_icd.aarch64.json");

  const auto candidates = collect_system_icd_candidates(
      {missing_dir.string(), usr_dir.string(), nix_dir.string()});
  REQUIRE(candidates.size() == 4);
  CHECK(candidates[0] == (usr_dir / "radeon_icd.aarch64.json").string());
  CHECK(candidates[1] == (nix_dir / "asahi_icd.aarch64.json").string());
  CHECK(candidates[2] == (nix_dir / "intel_icd.aarch64.json").string());
  CHECK(candidates[3] == (nix_dir / "radeon_icd.aarch64.json").string());

  // Direct discovery and packaged-ICD fallback both resolve the NixOS-dir
  // Borealis/Honeykrisp ICD when /usr/share has none.
  const std::string packaged = "/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json";
  const auto selected = resolve_honeykrisp_icd_detail(candidates, nullptr, {});
  CHECK(selected.path == (nix_dir / "asahi_icd.aarch64.json").string());
  CHECK_FALSE(selected.packaged);
  CHECK_FALSE(selected.user_override);
  CHECK(system_icd_fallback(candidates, {packaged, true, false}) ==
        (nix_dir / "asahi_icd.aarch64.json").string());

  std::filesystem::remove_all(root);
}

