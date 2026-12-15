# Install

Back to the [README](../README.md). The one-line script is in the README.

## The Omarchy package

The packages are published in the `[omarchy]` pacman repository at
`https://pkgs.omarchy.org/edge/$arch`. A fresh install from the Omarchy
Mac installer writes that repository into `/etc/pacman.conf`. A build
that does not list it cannot find the packages, and they are not in the
AUR. On such a build, use the script below. On 2026-10-25 the
repository serves 0.7.28-4. Release 0.7.32 is proposed in
[omarchy-pkgs#839](https://github.com/omacom/omarchy-pkgs/pull/839); the
newest release, v0.7.33, is not packaged yet.

Where the repository is configured, `omarchy-mac-ml` is the meta
package. It pulls in `omarchy-mlx` (the runtime, as a system venv under
`/usr/lib/omarchy-mlx` with launchers in `/usr/bin`),
the Aurora driver packages (`vulkan-aurora`, which carries the
Honeykrisp ICD in the standard loader path; the legacy private
`omarchy-mlx-vulkan` ICD under `/usr/lib/omarchy-mlx/vulkan/` is being
retired), and the ANE packages. The system Mesa driver stays installed
for the desktop. The
system install builds offline from the vendored, hash-locked wheel set
attached to each release.

The Omarchy menu row for this package, Install > AI > MLX + Core ML
(Apple Silicon), is proposed in
[omacom/omarchy#14805](https://github.com/omacom/omarchy/pull/14805) and
may not be in your build. The Mac platform repository's menu has the row
Install > AI > MLX (Apple GPU), added in
[omacom/omarchy-mac#385](https://github.com/omacom/omarchy-mac/pull/385)
(merged 2026-09-12). It runs the script below and does not install the
private driver. A build from another fork may carry neither row. A fork build can also list its own `[omarchy]` repository, which does not serve these packages; `pacman -Si omarchy-mac-ml` is the check. The official edge `aarch64/omarchy.db` lists `omarchy-mlx 0.7.28-4` and `omarchy-mlx-vulkan 0.7.28-4`; anything else is a different repo (issue #104).

## Install with the script

On an Arch install for an M1-class Mac or an M2 Max, the script sets
up a private venv under `~/.local/share/mlx-omarchy` and puts the
launchers in `~/.local/bin`. It registers MLX Chat in the launcher
menu. It installs `lapack`, `blas`, and `openblas`. It leaves the
system Mesa driver installed and does not install `omarchy-mlx-vulkan`.
The runtime then uses the system Honeykrisp driver. Use Mesa 26.2.4 or
newer. Older Mesa can return wrong results from int8 and other
shift-heavy kernels, and the runtime prints a warning. The known
differences from the packaged driver are in
the shipped driver notes. The legacy private ICD
(`omarchy-mlx-vulkan`, being retired) remains installable from the
`[omarchy]` repository as a fallback on hosts without `vulkan-aurora`.

Prefill can be much slower on the system driver. On issue #104, a
user benchmarked Qwen3.5-9B 4-bit on an M1 Pro (32 GB, on battery,
v0.7.32, `mlx_lm.benchmark -p 512 -g 128 -n 3`). The report gives
20.5 prompt tok/s on the system Mesa 26.2.4 driver against 151.0
with the private ICD, and 23.0 against 23.8 generation tok/s. The
report also notes that the system driver does not expose
`VK_KHR_cooperative_matrix` and the private ICD does. That is the reporter's
measurement on their machine
([issue #104 comment](https://github.com/joshuaswarren/omarchy-mlx/issues/104#issuecomment-6108693960));
this repository has not reproduced it.
Keep `vulkan-aurora` current instead; the private ICD package is being
retired (JOSHUA #12780).

```bash
curl -fsSL https://raw.githubusercontent.com/joshuaswarren/omarchy-mlx/main/install.sh | bash
```

The flags: `--ane` sets up ANE device ownership. Use `--voice` for the
optional speech packages. Use `--uninstall` to remove it. The script
picks the latest release, checks the wheel against the release
`SHA256SUMS`, and requires Python 3.14 on aarch64.

## From a release wheel

Releases attach wheels named
`mlx_omarchy-<version>-cp314-cp314-linux_aarch64.whl` for Apple
Silicon and `mlx_omarchy-<version>-cp311-cp311-linux_x86_64.whl` for
x86_64 dev boxes, plus a `SHA256SUMS` covering every asset. Example for
v0.7.10:

```bash
python3.14 -m venv ~/.venvs/mlx
~/.venvs/mlx/bin/pip install "https://github.com/joshuaswarren/omarchy-mlx/releases/download/v0.7.10/mlx_omarchy-0.32.4.dev202610012048+6cff5ea-cp314-cp314-linux_aarch64.whl"
~/.venvs/mlx/bin/pip install --no-deps mlx-lm==0.31.3
~/.venvs/mlx/bin/pip install "transformers[sentencepiece]==5.16.1" numpy protobuf pyyaml jinja2 huggingface_hub soundfile
# Required: apply the mlx-lm serve patches (see below). Without this line a hybrid model such as
# Qwen3.6-35B-A3B reads its prompt about 4 times slower (44 against 181 tokens per second, 16-inch M1 Max).
curl -fsSL https://raw.githubusercontent.com/joshuaswarren/omarchy-mlx/main/install.sh | bash -s -- --patch-venv ~/.venvs/mlx
```

The `--no-deps` on `mlx-lm` matters. It depends on upstream `mlx`,
which would clobber this wheel. On x86_64 there is no ANE. Use Python
3.11 for the x86_64 wheel and a Vulkan 1.3 driver. Set
`MLX_OMARCHY_ALLOW_NON_APPLE=1` before importing the module.

The wheel includes the native runtime and aarch64 ANE assets. It does
not include the mlx-lm serve patches. Those patches (the GDN fast routes,
the greedy prune, and the rest of the installer's patch set) live in this
repository, and the last line of the block above applies them. Without
them, `mlx_lm.server` runs the stock upstream path, and the backend prints
`[omarchy] warning: The mlx-lm in this environment has no omarchy serve
patches` the first time it opens the GPU. The warning reads one file
beside the loaded library; `MLX_OMARCHY_NO_MLXLM_WARNING=1` silences it.

`--patch-venv` downloads the patch series that matches the venv's mlx-lm
(0.31.3, or 0.32.0 through 0.32.2) and applies it. It does not install launchers.
The full script install also adds `mlx-omarchy-serve`; its `serve` command
prints the patch status at launch.

The wheels ship GPU kernels, not the driver. The Omarchy package path
brings the Honeykrisp driver with it (the system `vulkan-aurora` ICD;
the legacy private `omarchy-mlx-vulkan` ICD remains only as a fallback
on hosts without a system Honeykrisp ICD). A script or wheel install
uses the system driver. It leaves the system Mesa driver installed. See
[docs/install-omarchy.md](install-omarchy.md).

The demo video is 2:47, unedited. It runs from the one-line install to
a streamed answer on an M1.

[demo](https://github.com/user-attachments/assets/7b2326f0-4679-4784-9622-e403b99be853)

## Fedora with the Borealis driver

The M1 Pro, M2, M4 Pro and A18 Pro rows run the release wheel on Fedora
44 and 45 (aarch64) with aurora's Mesa Borealis Vulkan driver and Linux
7.3. The system driver is used as is. Its ICD file,
`asahi_icd.aarch64.json`, passes the ICD check, and the backend admits
its driver ID (35). Do not install `omarchy-mlx-vulkan`, and leave
`VK_DRIVER_FILES` and `MLX_OMARCHY_ALLOW_NON_APPLE` unset.

Fedora 45 ships Python 3.15 as `python3`, and the wheel is `cp314`
only. The wheel also needs the Fortran runtime:

```bash
sudo dnf install python3.14 libgfortran
```

Then follow [From a release wheel](#from-a-release-wheel).
`~/.venvs/mlx/bin/python -c "import mlx.core as mx; print(mx.default_device())"`
prints `Device(gpu, 0)`. Results:
[receipts/2026-11-13-m1pro-m2-m4pro-a18pro-linux](../receipts/2026-11-13-m1pro-m2-m4pro-a18pro-linux/README.md).
