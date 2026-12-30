#!/usr/bin/env python3
"""Compile every qmm_vec.comp target of main and of the branch; report any SPIR-V that differs. CPU only."""
import concurrent.futures as cf
import hashlib
import re
import subprocess
import sys


def targets(cmake):
    out = {}
    for m in re.finditer(r"^omarchy_shader\((\S+) shaders/qmm_vec\.comp([^)]*)\)", open(cmake).read(), re.M):
        out[m.group(1)] = m.group(2).split()
    return out


def build(job):
    side, name, flags = job
    p = subprocess.run(["glslc", "-O", "--target-env=vulkan1.3", *flags, f"{side}/shaders/qmm_vec.comp", "-o", "-"],
                       capture_output=True)
    if p.returncode:
        sys.exit(f"{side} {name}: {p.stderr.decode()[:400]}")
    return side, name, hashlib.sha256(p.stdout).hexdigest()


sides = {s: targets(f"{s}/CMakeLists.txt") for s in ("main", "branch")}
jobs = [(s, n, f) for s, t in sides.items() for n, f in t.items()]
with cf.ThreadPoolExecutor(4) as ex:
    got = {(s, n): h for s, n, h in ex.map(build, jobs)}
common = sorted(set(sides["main"]) & set(sides["branch"]))
flags_changed = [n for n in common if sides["main"][n] != sides["branch"][n]]
differ = [n for n in common if got["main", n] != got["branch", n]]
print(f"targets main {len(sides['main'])} branch {len(sides['branch'])}; common {len(common)}; "
      f"flags changed {flags_changed}; SPIR-V differs {differ}")
for n in sorted(set(sides["branch"]) - set(sides["main"])):
    print("new", n, got["branch", n])
print("removed", sorted(set(sides["main"]) - set(sides["branch"])))
