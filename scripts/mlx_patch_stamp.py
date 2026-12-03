#!/usr/bin/env python3
"""The apply-mlx-lm-patches completion check, shared by the diag profiling harnesses.

d-0102 p1: SC-11, SC-12 and GAP-E profiled a venv whose mlx-lm carried no
omarchy patches and reported 800 dispatch launches per token where the
patched prod path runs 205. Every harness that profiles mlx-lm must refuse
to run unless apply-mlx-lm-patches.sh finished on the mlx_lm package it will
import. The script writes mlx_lm/.omarchy-serve-patches (series and mlx-lm
version) only after its last step, in every layout (checkout, install.sh
prefix, tester kits), so that record is the stamp.
"""
import os
import sys

STAMP_NAME = ".omarchy-serve-patches"


def stamp_path(mlx_lm_file):
    return os.path.join(os.path.dirname(os.path.abspath(mlx_lm_file)), STAMP_NAME)


def require_stamp(mlx_lm_module=None):
    """Exit 3 unless the mlx_lm this process will use carries the stamp."""
    if mlx_lm_module is None:
        import mlx_lm as mlx_lm_module
    p = stamp_path(mlx_lm_module.__file__)
    if os.path.exists(p):
        return p
    sys.stderr.write(
        "refusing: this venv's mlx_lm carries no %s record, so it is not the "
        "apply-mlx-lm-patches build; profiling it produces wrong dispatch "
        "counts (d-0102 p1: SC-11/SC-12/GAP-E measured 800 launches/token on "
        "an unpatched mlx-lm where prod runs 205). Run scripts/"
        "apply-mlx-lm-patches.sh on this venv first.\n" % STAMP_NAME)
    raise SystemExit(3)


if __name__ == "__main__":
    require_stamp()
