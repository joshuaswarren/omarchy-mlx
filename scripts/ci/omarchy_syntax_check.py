#!/usr/bin/env python3
"""omarchy_syntax_check: compile-gate driver for CI.

Configures nothing and links nothing: it reads compile_commands.json from
a configured build dir, selects the omarchy backend and test translation units,
rewrites each compile to -fsyntax-only, and runs them in parallel. This
is the deep counterpart of scripts/check_compute_kernel_wiring.py: the
text gate catches enum/dispatch/shader drift in about a second; this
catches anything only a real C++ frontend sees (missing declarations,
type errors, bad includes) in a couple of minutes on a 4-core runner.

Limitation: it validates the preprocessor state of the configured build.
With glslang (no GL_EXT_bfloat16) the runner configures with
MLX_OMARCHY_BF16_DIRECT off, so the bf16 direct GEMM compile path is
validated only by real shaderc/glslc builds (dev boxes, the 16-inch M1 Max gates).

Usage:
  omarchy_syntax_check.py <build_dir> [--jobs N] [--cxx COMPILER]
                          [--require-tests]
  --cxx substitutes its value for the compiler token compile_commands
  recorded, so one configured build can gate both g++ and clang++.
  --require-tests fails when the database carries no test translation unit:
  a build configured without the test target leaves the test sweep empty, and
  an empty sweep must not report success. CI passes it for that reason.
Exit: 0 all translation units pass, 1 any failure / no units found / (with
--require-tests) no test units found.
"""
import argparse
import json
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OMARCHY_MARKER = "/mlx/backend/omarchy/"
# Test translation units were outside this sweep until a 3870-line test file
# was found to have stopped compiling with nothing able to notice: only 22 of
# the 88 test targets are built by any workflow, so the rest are never compiled.
TESTS_MARKER = "/mlx/tests/omarchy/"


def syntax_only_command(entry, cxx=None):
    """Rewrite one compile_commands entry into a -fsyntax-only command."""
    arguments = entry.get("arguments")
    if arguments is None:
        arguments = shlex.split(entry["command"])
    cmd = []
    tokens = iter(arguments)
    for token in tokens:
        if token in {"-o", "-MF", "-MT", "-MQ", "-MJ"}:
            next(tokens)
        elif token not in {"-c", "-M", "-MM", "-MD", "-MMD", "-MP", "-MG"}:
            cmd.append(token)
    if cxx is not None:
        cmd[0] = cxx
    return cmd + ["-fsyntax-only"], entry["directory"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("build_dir")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument(
        "--cxx",
        help="check with this compiler instead of the one compile_commands "
             "recorded (e.g. clang++ on a g++-configured build)")
    ap.add_argument(
        "--require-tests",
        action="store_true",
        help="fail when no %s translation unit is in the database, so a build "
             "without the test target cannot pass with the test sweep empty"
             % TESTS_MARKER.rstrip("/"))
    args = ap.parse_args()

    db_path = Path(args.build_dir) / "compile_commands.json"
    if not db_path.is_file():
        sys.exit("omarchy-syntax-check: %s not found (configure first)" % db_path)
    entries = [
        e for e in json.loads(db_path.read_text())
        if OMARCHY_MARKER in e["file"] or TESTS_MARKER in e["file"]
    ]
    if not entries:
        sys.exit("omarchy-syntax-check: no omarchy translation units in %s"
                 % db_path)
    if args.require_tests and not any(TESTS_MARKER in e["file"] for e in entries):
        sys.exit("omarchy-syntax-check: --require-tests but no %s translation "
                 "units in %s (configure a build that compiles the test target; "
                 "an empty test sweep must not pass)" % (TESTS_MARKER, db_path))

    jobs = [
        (e["file"],) + syntax_only_command(e, args.cxx) for e in entries
    ]

    def run(job):
        src, cmd, cwd = job
        p = subprocess.run(cmd, cwd=cwd, check=False,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return src, p.returncode, p.stderr.decode("utf-8", "replace")

    failures = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for src, rc, err in pool.map(run, jobs):
            name = (src.split(OMARCHY_MARKER)[-1] if OMARCHY_MARKER in src
                    else "tests/" + src.split(TESTS_MARKER)[-1])
            if rc == 0:
                print("ok   %s" % name)
            else:
                failures.append(name)
                print("FAIL %s\n%s" % (name, err))
    print("omarchy-syntax-check: %d/%d translation units pass"
          % (len(jobs) - len(failures), len(jobs)))
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
