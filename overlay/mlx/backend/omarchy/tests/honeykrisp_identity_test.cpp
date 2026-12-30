// Test-first contract for the foreign-ICD escape hatch on the omarchy
// identity gate. Run with tests/run-identity-tests.sh; exits nonzero on the
// first failed expectation.
//
// Contract (Main decision 2026-11-22 01:15 CST):
//   1. default-refuses: with no hatch, a user ICD that excludes
//      Honeykrisp/Borealis is refused.
//   2. hatch-accepts-named-discrete: with MLX_OMARCHY_FOREIGN_ICD naming the
//      exact user ICD, that ICD is accepted and the selection is marked
//      foreign.
//   3. hatch-still-refuses-CPU: the hatch never accepts a software/CPU ICD
//      (llvmpipe, lavapipe, swrast, softpipe, swiftshader).
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "../honeykrisp_identity.h"

namespace {

using mlx::core::omarchy::HoneykrispIcdSelection;
using mlx::core::omarchy::resolve_honeykrisp_icd_detail;

std::string write_json(const std::filesystem::path& dir,
                       const std::string& name, const std::string& library) {
  std::filesystem::create_directories(dir);
  const auto file = dir / name;
  std::ofstream out(file);
  out << "{\"file_format_version\":\"1.0.0\",\"ICD\":{"
      << "\"library_path\":\"" << library << "\"}}\n";
  return file.string();
}

int failures = 0;

void expect_throws(const std::string& what, const char* needle,
                   const std::vector<std::string>& candidates,
                   const char* user_files, const std::string& packaged,
                   const char* foreign) {
  try {
    (void)resolve_honeykrisp_icd_detail(candidates, user_files, packaged,
                                        foreign);
    std::cout << "FAIL " << what << " (accepted, expected refusal)\n";
    failures++;
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(needle) == std::string::npos) {
      std::cout << "FAIL " << what << " (refusal message misses '" << needle
                << "': " << e.what() << ")\n";
      failures++;
    } else {
      std::cout << "ok " << what << "\n";
    }
  }
}

void expect_selects(const std::string& what,
                    const HoneykrispIcdSelection& selection,
                    const std::string& path, bool user_override,
                    bool foreign) {
  if (selection.path != path || selection.user_override != user_override ||
      selection.foreign != foreign) {
    std::cout << "FAIL " << what << " (path=" << selection.path
              << " user_override=" << selection.user_override
              << " foreign=" << selection.foreign << ")\n";
    failures++;
  } else {
    std::cout << "ok " << what << "\n";
  }
}

}  // namespace

int main() {
  const auto dir = std::filesystem::temp_directory_path() /
                   "omarchy-identity-hatch-test";
  std::filesystem::remove_all(dir);
  const auto intel = write_json(dir, "intel_icd.json",
                                "/usr/lib/x86_64-linux-gnu/libvulkan_intel.so");
  const auto lvp = write_json(dir, "lavapipe_icd.json",
                              "/usr/lib/x86_64-linux-gnu/libvulkan_lavapipe.so");

  // 1. default-accepts-hardware-discrete (#623): a non-Apple hardware ICD is
  // accepted by default (marked foreign), while a software/CPU ICD stays refused.
  {
    const auto selection = resolve_honeykrisp_icd_detail(
        {}, intel.c_str(), "", nullptr);
    expect_selects("default-accepts-hardware-discrete", selection, intel, true,
                   true);
  }
  expect_throws("default-refuses-software-icd", "software", {}, lvp.c_str(),
                "", nullptr);
  {
    const auto selection = resolve_honeykrisp_icd_detail(
        {lvp, intel}, nullptr, "", nullptr);
    expect_selects("auto-candidates-accept-hardware-skip-software", selection,
                   intel, false, true);
  }
  // and the packaged/system path still resolves when no user override exists
  {
    const auto packaged = write_json(
        dir, "honeykrisp_icd.aarch64.json",
        "/usr/lib/omarchy-mlx/vulkan/libvulkan_honeykrisp.so");
    const auto selection = resolve_honeykrisp_icd_detail({}, nullptr,
                                                         packaged, nullptr);
    expect_selects("packaged-path-unaffected", selection, packaged, false,
                   false);
    if (!selection.packaged) {
      std::cout << "FAIL packaged-path-unaffected (packaged flag clear)\n";
      failures++;
    }
  }

  // System-first policy (JOSHUA #12780): with both a system Honeykrisp
  // ICD (vulkan-aurora) and the packaged private driver present, the
  // system ICD wins; the packaged ICD is selected only when no system
  // Honeykrisp ICD exists.
  {
    const auto packaged = write_json(
        dir, "honeykrisp_icd.aarch64.json",
        "/usr/lib/omarchy-mlx/vulkan/libvulkan_honeykrisp.so");
    const auto asahi = write_json(dir, "asahi_icd.aarch64.json",
                                  "/usr/lib/libvulkan_asahi.so");
    const auto selection = resolve_honeykrisp_icd_detail(
        {asahi}, nullptr, packaged, nullptr);
    expect_selects("system-icd-beats-packaged", selection, asahi, false,
                   false);
    if (selection.packaged) {
      std::cout << "FAIL system-icd-beats-packaged (packaged flag set)\n";
      failures++;
    }
    // The aurora names count as Honeykrisp-system too (the 20261215
    // vulkan-aurora release renamed the manifest aurora_icd and its
    // library libvulkan_aurora). The manifest name alone selects; a
    // library name spelled libvulkan_aurora does as well.
    {
      const auto aurora = write_json(dir, "aurora_icd.aarch64.json",
                                     "/usr/lib/libvulkan_aurora.so");
      const auto aurora_sel = resolve_honeykrisp_icd_detail(
          {aurora}, nullptr, packaged, nullptr);
      expect_selects("system-icd-aurora-manifest", aurora_sel, aurora,
                     false, false);
      if (aurora_sel.packaged) {
        std::cout << "FAIL system-icd-aurora-manifest (packaged flag set)\n";
        failures++;
      }
      const auto aurora_lib = write_json(
          dir, "libvulkan_aurora.aarch64.json", "libvulkan_aurora.so");
      const auto aurora_lib_sel = resolve_honeykrisp_icd_detail(
          {aurora_lib}, nullptr, packaged, nullptr);
      expect_selects("system-icd-aurora-library-name", aurora_lib_sel,
                     aurora_lib, false, false);
      if (aurora_lib_sel.packaged) {
        std::cout << "FAIL system-icd-aurora-library-name (packaged set)\n";
        failures++;
      }
    }
    // Search order still applies: /etc/vulkan/icd.d entries precede
    // /usr/share/vulkan/icd.d in the candidate list.
    const auto etc_asahi = write_json(dir, "etc_asahi_icd.json",
                                      "/etc/vulkan/icd.d/libvulkan_asahi.so");
    const auto sel2 = resolve_honeykrisp_icd_detail(
        {etc_asahi, asahi}, nullptr, packaged, nullptr);
    expect_selects("system-icd-search-order", sel2, etc_asahi, false,
                   false);
  }

  // 2. hatch-accepts-named-discrete: hatch == the user ICD path is accepted
  // and marked foreign.
  {
    const auto selection = resolve_honeykrisp_icd_detail(
        {}, intel.c_str(), "", intel.c_str());
    expect_selects("hatch-accepts-named-discrete", selection, intel, true,
                   true);
  }

  // 3. hatch-still-refuses-CPU: a software ICD is refused even when named.
  expect_throws("hatch-still-refuses-CPU", "software", {}, lvp.c_str(), "",
                lvp.c_str());

  // 3b. the real Mesa lavapipe JSON names its library libvulkan_lvp.so;
  // the marker filter must catch that spelling too (wB1 review finding).
  const auto real_lvp = write_json(dir, "lvp_icd.x86_64.json",
                                   "libvulkan_lvp.so");
  expect_throws("hatch-refuses-real-mesa-lvp-json", "software", {},
                real_lvp.c_str(), "", real_lvp.c_str());

  // 3c. a symlink named by the hatch is refused outright: the alias could
  // resolve anywhere, so it never even reaches the content filter.
  {
    const auto sub = dir / "alias";
    std::filesystem::create_directories(sub);
    const auto alias = sub / "intel_icd.json";
    std::filesystem::create_symlink(real_lvp, alias);
    expect_throws("hatch-refuses-symlink-to-software-icd", "does not match",
                  {}, alias.string().c_str(), "", alias.string().c_str());
  }

  // 4. hatch mismatch: a user ICD other than the named one stays refused.
  expect_throws("hatch-mismatch-refuses", "does not match", {}, intel.c_str(),
                "", lvp.c_str());

  // 4b. relative raw strings never match the hatch: weakly_canonical would
  // silently bind them to the process cwd (wB1 second-round finding). The
  // file exists at the cwd, so only the absolute rule can refuse it.
  {
    const auto cwd_file = std::filesystem::current_path() /
        "w7b-rel-icd.json";
    std::ofstream(cwd_file)
        << "{\"ICD\":{\"library_path\":"
           "\"/usr/lib/x86_64-linux-gnu/libvulkan_intel.so\"}}\n";
    expect_throws("hatch-refuses-relative-pair", "does not match", {},
                  "w7b-rel-icd.json", "", "w7b-rel-icd.json");
    std::filesystem::remove(cwd_file);
  }

  // 4c. a symlink named by the hatch is refused outright: the alias could
  // resolve anywhere (wB1 second-round finding).
  {
    const auto sub = dir / "hwalias";
    std::filesystem::create_directories(sub);
    const auto alias = sub / "intel_icd.json";
    std::filesystem::create_symlink(intel, alias);
    expect_throws("hatch-refuses-symlink-override", "does not match", {},
                  alias.string().c_str(), "", alias.string().c_str());
    expect_throws("hatch-refuses-symlink-hatch", "does not match", {},
                  intel.c_str(), "", alias.string().c_str());
  }

  // 4d. a symlinked parent directory is refused too: is_symlink checks only
  // the last component, so /linkdir/nvidia_icd.json passed while linkdir
  // resolved elsewhere (wB1 third-round finding).
  {
    const auto real_dir = dir / "icd2";
    std::filesystem::create_directories(real_dir);
    const auto nvreal = real_dir / "nvidia_icd.json";
    std::ofstream(nvreal) << "{\"ICD\":{\"library_path\":"
        "\"/usr/lib/x86_64-linux-gnu/libvulkan_intel.so\"}}\n";
    const auto linkdir = dir / "linkdir";
    std::filesystem::create_directory_symlink(real_dir, linkdir);
    expect_throws("hatch-refuses-dir-symlink-parent", "does not match", {},
                  (linkdir / "nvidia_icd.json").string().c_str(), "",
                  (linkdir / "nvidia_icd.json").string().c_str());
  }

  // honeykrisp names stay accepted with and without the hatch.
  {
    const auto hk = write_json(dir, "honeykrisp_icd.aarch64.json",
                               "/usr/lib/omarchy-mlx/vulkan/libvulkan.so");
    const auto selection =
        resolve_honeykrisp_icd_detail({}, hk.c_str(), "", hk.c_str());
    expect_selects("honeykrisp-override-still-accepted", selection, hk, true,
                   false);
  }

  // System ICD search directories include NixOS's /run/opengl-driver path
  // and collect_system_icd_candidates sorts entries deterministically per dir.
  {
    const auto& dirs = mlx::core::omarchy::default_system_icd_dirs();
    if (dirs.size() < 4 ||
        dirs[0] != "/etc/vulkan/icd.d" ||
        dirs[1] != "/usr/local/share/vulkan/icd.d" ||
        dirs[2] != "/usr/share/vulkan/icd.d" ||
        dirs[3] != "/run/opengl-driver/share/vulkan/icd.d") {
      std::cout << "FAIL default-system-icd-dirs\n";
      failures++;
    } else {
      std::cout << "ok default-system-icd-dirs\n";
    }
    const auto nix_dir = dir / "run-opengl-driver";
    const auto radeon = write_json(nix_dir, "radeon_icd.aarch64.json",
                                   "/run/opengl-driver/lib/libvulkan_radeon.so");
    const auto asahi = write_json(nix_dir, "asahi_icd.aarch64.json",
                                  "/run/opengl-driver/lib/libvulkan_asahi.so");
    const auto candidates = mlx::core::omarchy::collect_system_icd_candidates(
        {(dir / "missing").string(), nix_dir.string()});
    if (candidates.size() != 2 || candidates[0] != asahi ||
        candidates[1] != radeon) {
      std::cout << "FAIL collect-system-icd-candidates-sorted\n";
      failures++;
    } else {
      std::cout << "ok collect-system-icd-candidates-sorted\n";
    }
    const auto sel = resolve_honeykrisp_icd_detail(candidates, nullptr, "", nullptr);
    expect_selects("nixos-system-icd-direct-discovery", sel, asahi, false, false);
    const std::string packaged =
        "/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json";
    const auto fb = mlx::core::omarchy::system_icd_fallback(
        candidates, {packaged, true, false, false});
    if (fb != asahi) {
      std::cout << "FAIL nixos-system-icd-fallback\n";
      failures++;
    } else {
      std::cout << "ok nixos-system-icd-fallback\n";
    }
  }

  // Aurora update incident (M5 Max, 2026-12-19): vulkan-aurora 27.0.0-devel
  // renamed its manifest aurora_icd.aarch64.json while the packaged recipe
  // driver from December 7 (libvulkan_asahi.so, no M5 support) stayed in
  // /usr/lib/omarchy-mlx/vulkan. Same file names as the host, in one system
  // directory next to the software ICDs a stock install also ships.
  {
    const auto sys = dir / "incident" / "usr-share-vulkan-icd.d";
    const auto aurora = write_json(sys, "aurora_icd.aarch64.json",
                                   "/usr/lib/libvulkan_aurora.so");
    const auto lvp_json = write_json(sys, "lvp_icd.json",
                                     "/usr/lib/libvulkan_lvp.so");
    const auto virtio = write_json(sys, "virtio_icd.json",
                                   "/usr/lib/libvulkan_virtio.so");
    const auto packaged = write_json(
        dir / "incident" / "omarchy-mlx-vulkan", "honeykrisp_icd.aarch64.json",
        "/usr/lib/omarchy-mlx/vulkan/libvulkan_asahi.so");
    const auto candidates =
        mlx::core::omarchy::collect_system_icd_candidates({sys.string()});
    if (candidates != std::vector<std::string>{aurora, lvp_json, virtio}) {
      std::cout << "FAIL incident-candidates-order\n";
      failures++;
    }
    const auto selection =
        resolve_honeykrisp_icd_detail(candidates, nullptr, packaged, nullptr);
    expect_selects("incident-aurora-beats-stale-bundle", selection, aurora,
                   false, false);
    if (selection.packaged) {
      std::cout << "FAIL incident-aurora-beats-stale-bundle (packaged set)\n";
      failures++;
    }
    // A selection that did land on the bundle (an older rule, or an explicit
    // packaged path) retries onto aurora, not onto the software ICDs.
    const auto fb = mlx::core::omarchy::system_icd_fallback(
        candidates, {packaged, true, false, false});
    if (fb != aurora) {
      std::cout << "FAIL incident-fallback-picks-aurora (" << fb << ")\n";
      failures++;
    } else {
      std::cout << "ok incident-fallback-picks-aurora\n";
    }
    // The whole retry: the bundle enumerates no device, aurora does.
    HoneykrispIcdSelection state{packaged, true, false, false};
    bool no_device = false;
    bool retry = false;
    std::string error;
    std::string seen_icd;
    const auto result = mlx::core::omarchy::init_with_icd_fallback(
        state, no_device, retry, error, candidates,
        [&] {
          no_device = false;
          if (state.path == packaged) {
            error = "[omarchy] no Vulkan physical devices found.";
            no_device = true;
            return false;
          }
          seen_icd = state.path;
          return true;
        },
        [](const std::string&) { return true; });
    if (!result.ok || result.fallback_path != aurora || seen_icd != aurora ||
        mlx::core::omarchy::icd_fallback_from(result) != packaged) {
      std::cout << "FAIL incident-retry-reaches-aurora\n";
      failures++;
    } else {
      std::cout << "ok incident-retry-reaches-aurora\n";
    }
  }

  // The next rename: the packaged driver finds no device and no system
  // manifest is recognisable as Honeykrisp. A foreign manifest is never
  // adopted as the fallback (identity policy), so discovery fails, and the
  // error must say which manifests were seen and how to pin one, instead
  // of the bare "no Vulkan physical devices found" that crash-looped a
  // service 1,583 times.
  {
    const auto sys = dir / "rename" / "icd.d";
    const auto renamed = write_json(sys, "silicon_icd.aarch64.json",
                                    "/usr/lib/libvulkan_silicon.so");
    const auto lvp_json = write_json(sys, "lvp_icd.json",
                                     "/usr/lib/libvulkan_lvp.so");
    const std::string packaged =
        "/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json";
    HoneykrispIcdSelection state{packaged, true, false, false};
    bool no_device = false;
    bool retry = false;
    std::string error;
    int attempts = 0;
    const auto result = mlx::core::omarchy::init_with_icd_fallback(
        state, no_device, retry, error, {renamed, lvp_json},
        [&] {
          ++attempts;
          error = "[omarchy] no Vulkan physical devices found.";
          no_device = true;
          return false;
        },
        [](const std::string&) { return true; });
    const bool names_manifest =
        error.find("silicon_icd.aarch64.json") != std::string::npos;
    const bool names_workaround =
        error.find("VK_DRIVER_FILES") != std::string::npos;
    const bool skips_software = error.find("lvp_icd.json") == std::string::npos;
    if (result.ok || attempts != 1 || !names_manifest || !names_workaround ||
        !skips_software) {
      std::cout << "FAIL unrecognised-system-icd-error-is-actionable ("
                << error << ")\n";
      failures++;
    } else {
      std::cout << "ok unrecognised-system-icd-error-is-actionable\n";
    }
  }

  // A packaged manifest without file_format_version is skipped by the
  // Vulkan loader; refusing loudly beats silently falling back to the
  // system ICD.
  {
    const auto bare = dir / "borealis_icd.aarch64.json";
    std::ofstream(bare) << "{\"ICD\":{\"library_path\":\"/usr/lib/x.so\"}}\n";
    expect_throws("packaged-manifest-missing-format-version",
                  "file_format_version", {}, nullptr, bare.string(), nullptr);
  }

  std::filesystem::remove_all(dir);
  if (failures != 0) {
    std::cout << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "identity-hatch tests pass\n";
  return 0;
}
