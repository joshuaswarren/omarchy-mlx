"""One-line breaks of the Apple-norm policy in a COPY of device.h; the standalone test must fail each time."""
import os
import shutil
import subprocess
import sys

SRC = "$WORKDIR/overlay/mlx/backend/omarchy"
COPY = "$WORKDIR/mut/omarchy"
TEST = "$WORKDIR/norm_policy_test.cpp"
STUB = "$WORKDIR/stub"
OVERLAY = "$WORKDIR/overlay"

MUTANTS = [
    ("width not required for G18G", 'return (row_length == 4096u || row_length == 2560u || row_length == 2048u) &&\n      device_name.find("G18G") != std::string::npos;',
     'return device_name.find("G18G") != std::string::npos;'),
    ("wrong part", 'device_name.find("G18G") != std::string::npos;\n}\n\n} // namespace',
     'device_name.find("G17C") != std::string::npos;\n}\n\n} // namespace'),
    ("2560 dropped", "(row_length == 4096u || row_length == 2560u || row_length == 2048u) &&", "(row_length == 4096u || row_length == 2048u) &&"),
    ("4096 dropped", "(row_length == 4096u || row_length == 2560u || row_length == 2048u) &&", "(row_length == 2560u || row_length == 2048u) &&"),
    ("2048 dropped", "(row_length == 4096u || row_length == 2560u || row_length == 2048u) &&", "(row_length == 4096u || row_length == 2560u) &&"),
    ("cutoff off by one", "return row_length < 2048u || rows <= 64u || all_rows;", "return row_length < 2048u || rows <= 65u || all_rows;"),
    ("2048 exempt from the cutoff", "return row_length < 2048u || rows <= 64u || all_rows;", "return row_length < 2560u || rows <= 64u || all_rows;"),
    ("all_rows ignored", "return row_length < 2048u || rows <= 64u || all_rows;", "return row_length < 2048u || rows <= 64u;"),
    ("cutoff removed for everyone", "return row_length < 2048u || rows <= 64u || all_rows;", "return true;"),
    ("env sense inverted", '      env != nullptr && env[0] != \'\\0\') {\n    return std::strcmp(env, "0") != 0;\n  }\n  return (row_length == 4096u',
     '      env != nullptr && env[0] != \'\\0\') {\n    return std::strcmp(env, "0") == 0;\n  }\n  return (row_length == 4096u'),
    ("env ignored", 'if (const char* env = std::getenv("MLX_OMARCHY_NORM_APPLE_ALL_ROWS");\n      env != nullptr && env[0] != \'\\0\') {',
     'if (const char* env = std::getenv("MLX_OMARCHY_NORM_APPLE_ALL_ROWS");\n      false && env != nullptr && env[0] != \'\\0\') {'),
    ("4096 not served", "row_length != 2560u &&\n      row_length != 4096u) {\n    return false;\n  }\n  return row_length < 2048u || rows <= 64u || all_rows;",
     "row_length != 2560u) {\n    return false;\n  }\n  return row_length < 2048u || rows <= 64u || all_rows;"),
    ("unserved widths admitted", "  if (row_length != 256u && row_length != 2048u && row_length != 2560u &&\n      row_length != 4096u) {\n    return false;\n  }\n  return row_length < 2048u || rows <= 64u || all_rows;",
     "  return row_length < 2048u || rows <= 64u || all_rows;"),
]


def run():
    env = dict(os.environ)
    env.pop("MLX_OMARCHY_NORM_APPLE_ALL_ROWS", None)
    exe = "$WORKDIR/mut/norm_policy_test_mut"
    if os.path.exists(exe):
        os.remove(exe)
    c = subprocess.run(["g++", "-std=c++20", "-O0", f"-I{STUB}", f"-I{COPY}", f"-I{OVERLAY}", TEST, "-o", exe],
                       capture_output=True, text=True, check=False)
    if c.returncode != 0:
        return "COMPILE-ERROR", c.stderr.splitlines()[:2]
    r = subprocess.run([exe], capture_output=True, text=True, env=env, check=False)
    return ("pass" if r.returncode == 0 else "fail"), r.stdout.strip().splitlines()[-1:]


def main():
    os.makedirs("$WORKDIR/mut", exist_ok=True)
    if os.path.exists(COPY):
        shutil.rmtree(COPY)
    shutil.copytree(SRC, COPY, ignore=shutil.ignore_patterns("shaders", "*.cpp", "*.comp"))
    path = os.path.join(COPY, "gather_tile_policy.h")
    original = open(path).read()
    print("baseline:", run())
    killed = 0
    for name, old, new in MUTANTS:
        if original.count(old) != 1:
            print(f"BAD MATCH ({original.count(old)}): {name}")
            continue
        open(path, "w").write(original.replace(old, new))
        try:
            status, tail = run()
        finally:
            open(path, "w").write(original)
        killed += status in ("fail", "COMPILE-ERROR")
        print(f"{'killed  ' if status != 'pass' else 'SURVIVED'}  {name:36s} {status} {tail}")
    print(f"killed {killed} of {len(MUTANTS)}")
    return 0


sys.exit(main())
