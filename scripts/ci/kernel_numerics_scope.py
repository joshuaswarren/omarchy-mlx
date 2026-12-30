#!/usr/bin/env python3
"""kernel_numerics_scope: can this change move a kernel's bits?

The FP16 bit-parity job (.github/workflows/kernel-numerics.yml) builds the
differential binaries and runs them, which takes minutes. The numerics spec
job runs in seconds on every pull request and asks this script whether the
change touches an input of those binaries, of the gate or of the job itself,
so the build is skipped only when it provably cannot matter.

The binaries are scripts/prepare-mlx.sh over the mlx.lock archive, patches/,
overlay/ (the backend, the shaders, the differential cases and
fused_parity.json) and the reviewed MSL bodies under
tools/kernel_recheck/sources, which the script hashes into the tree. The
skip rule is sound only while it knows every one of those inputs, so
tests/test_kernel_numerics_scope.py reads prepare-mlx.sh and holds this list
to each path the script uses. Nothing else on the list is an input to them:
scripts/ci/ and tests/ hold the gate and its tests, and the workflow is
listed so an edit to this skip rule is itself exercised.

Usage:
  kernel_numerics_scope.py --head SHA [--base-ref REF] [--github-output FILE]

Prints each changed kernel input, then kernels=true or kernels=false. With
--github-output the verdict is also appended to FILE as `kernels=<verdict>`.
An unknown base (a new branch, a manual run) is a change. A diff that cannot
be computed exits 2: the job fails, and a required check that did not run
blocks the merge instead of passing it. Only the two commits' trees are
compared, so a shallow checkout plus the base commit is all the history the
job needs.

Exit: 0 decided, 2 cannot decide.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

KERNEL_INPUTS = (
    "overlay/",
    "patches/",
    "tools/kernel_recheck/sources/",
    "mlx.lock",
    "scripts/prepare-mlx.sh",
    "scripts/ci/fused_parity_gate.py",
    "scripts/ci/kernel_numerics_scope.py",
    "tests/test_fused_parity_gate.py",
    "tests/test_kernel_numerics_scope.py",
    ".github/workflows/kernel-numerics.yml",
)


def changed_files(base, head, root=ROOT):
    """Paths that differ between the trees of `base` and `head`; no history beyond the two commits is read.
    For a pull request `head` is the merge commit GitHub builds from the pull request onto `base`, so this is
    the pull request's change; for a push it is the pushed change. A rename is two paths. Raises RuntimeError
    when git cannot name them."""
    diff = subprocess.run(["git", "-C", str(root), "diff", "--name-only", "--no-renames", base, head],
                          capture_output=True, text=True, check=False)
    if diff.returncode != 0:
        raise RuntimeError("git diff %s %s: %s" % (base, head, diff.stderr.strip()))
    return [line for line in diff.stdout.splitlines() if line]


def is_kernel_input(path, item):
    """A file input is that file alone. A directory input (trailing slash) is the directory and everything
    below it, so a change to the directory itself counts too."""
    if not item.endswith("/"):
        return path == item
    return path == item[:-1] or path.startswith(item)


def kernel_inputs(paths):
    """The changed paths that are, or are under, an input of the parity binaries, the gate or the job."""
    return sorted(p for p in paths if any(is_kernel_input(p, i) for i in KERNEL_INPUTS))


def main(argv=None):
    parser = argparse.ArgumentParser(description="did a change touch a kernel numerics input?")
    parser.add_argument("--head", required=True, help="the commit the change ends at")
    parser.add_argument("--base-ref", default="",
                        help="the commit the change starts from; empty or all zeros means unknown")
    parser.add_argument("--github-output", help="append kernels=<verdict> to this file")
    parser.add_argument("--root", default=str(ROOT), help="the checkout to diff in")
    args = parser.parse_args(argv)
    base = args.base_ref.strip()
    try:
        if not base or set(base) == {"0"}:
            inputs = ["(unknown base, so every kernel input counts as changed)"]
        else:
            inputs = kernel_inputs(changed_files(base, args.head, args.root))
    except (RuntimeError, OSError) as err:
        print("kernel-numerics: cannot decide whether kernel inputs changed: %s" % err, file=sys.stderr)
        return 2
    for path in inputs:
        print("kernel-numerics: kernel input changed: " + path)
    verdict = "true" if inputs else "false"
    print("kernel-numerics: kernels=" + verdict)
    if args.github_output:
        with open(args.github_output, "a") as output:
            output.write("kernels=%s\n" % verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
