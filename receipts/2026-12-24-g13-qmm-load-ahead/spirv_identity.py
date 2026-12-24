#!/usr/bin/env python3
"""Compile every CMake build of qmm_coopmat.comp from two shader files and compare the SPIR-V bytes. CPU only.

usage: spirv_identity.py CMakeLists.txt OLD.comp NEW.comp
"""
import concurrent.futures
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

cmake, old, new = map(Path, sys.argv[1:4])
text = re.sub(r"#[^\n]*", "", cmake.read_text())
sets = {}
builds = {}
for m in re.finditer(r"\b(set|omarchy_shader)\(\s*([^()]*)\)", text):
    words = m.group(2).split()
    args = []
    for w in words[1:]:
        ref = re.fullmatch(r"\$\{(\w+)\}", w)
        args += sets.get(ref.group(1), [w]) if ref else [w]
    if m.group(1) == "set":
        sets[words[0]] = args
    elif any(a.endswith("/qmm_coopmat.comp") for a in args):
        builds[words[0]] = [a for a in args if a.startswith("-")]


def compile_one(item):
    name, flags = item
    digests = []
    with tempfile.TemporaryDirectory() as tmp:
        for src in (old, new):
            out = Path(tmp) / "o.spv"
            subprocess.run(["glslc", "-O", "--target-env=vulkan1.3", *flags, str(src), "-o", str(out)], check=True)
            digests.append(hashlib.sha256(out.read_bytes()).hexdigest())
    return name, digests[0] == digests[1]


with concurrent.futures.ThreadPoolExecutor(4) as pool:
    results = dict(pool.map(compile_one, builds.items()))
bad = sorted(n for n, same in results.items() if not same)
print(f"{len(results)} builds, {len(results) - len(bad)} byte-identical, different: {bad or 'none'}")
sys.exit(bool(bad) or not results)
