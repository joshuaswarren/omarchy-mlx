"""Does the loaded MLX build carry the MLX_OMARCHY_GDN_SEQ_PF config key?

`mx.config.scoped_update` accepts any key, known or not. A script that pins
MLX_OMARCHY_GDN_SEQ_PF against a build without the prefetch therefore runs
the same kernel in both arms and cannot tell: a parity check reports zero
mismatched bits and an A/B reports a plausible speedup, both for nothing.

The one observable difference is in the binary. The sequential
gated_delta dispatcher reads the key by name, so the name is a string in
the MLX library. This module scans the library files for it. A hit proves
the name is compiled in, not that a given dispatch read it; no hit proves
there is nothing to measure.
"""

import glob
import os

import mlx.core as mx

FLAG = "MLX_OMARCHY_GDN_SEQ_PF"


def library_files(package_dir):
    """Candidate MLX library files: libmlx*, *.dylib, *.so in and under lib/."""
    files = []
    for root in (package_dir, os.path.join(package_dir, "lib")):
        for pattern in ("libmlx*", "*.dylib", "*.so"):
            files += sorted(glob.glob(os.path.join(root, pattern)))
    return [f for f in files if os.path.isfile(f)]


def build_has_flag(flag=FLAG, package_dir=None):
    """True when an MLX library file carries `flag`'s name."""
    if package_dir is None:
        package_dir = os.path.dirname(os.path.abspath(mx.__file__))
    needle = flag.encode()
    for path in library_files(package_dir):
        with open(path, "rb") as f:
            if needle in f.read():
                return True
    return False


def require_flag(flag=FLAG):
    """Exit with a named message when the build cannot run the prefetch."""
    if not build_has_flag(flag):
        raise SystemExit(
            "this MLX build has no %s: both arms would run the same kernel, "
            "so there is nothing to check or time here" % flag)
