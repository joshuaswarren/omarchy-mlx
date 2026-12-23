"""Dispatch census of one traced prefill: kernel enum names from compute.h at the wheel's commit, dispatch counts per
kernel between the PREFILL-BEGIN/PREFILL-END sentinels, and the grids seen. Usage: trace_census.py COMPUTE_H TRACE_ERR [--check N=Name]"""
import collections
import re
import sys


def enum_names(text):
    m = re.search(r"enum class ComputeKernel\s*:\s*\w+\s*\{(.*?)\n\};", text, re.S)
    body = re.sub(r"//[^\n]*|/\*.*?\*/", "", m.group(1), flags=re.S)
    names, nxt = {}, 0
    for tok in (t.strip() for t in body.split(",")):
        if not tok:
            continue
        name, _, val = tok.partition("=")
        name = name.strip().split()[-1]
        if val.strip():
            nxt = int(val.strip(), 0)
        names[nxt] = name
        nxt += 1
    return names


def timed_region(lines):
    out, on = [], False
    for ln in lines:
        if ln.startswith("PREFILL-BEGIN"):
            on = True
        elif ln.startswith("PREFILL-END"):
            on = False
        elif on:
            out.append(ln)
    return out


def census(lines, names):
    kernels, grids, submits = collections.Counter(), collections.defaultdict(collections.Counter), 0
    for ln in lines:
        m = re.search(r"DISPATCH kernel=(\d+) count=(\d+) gx=(\d+) gy=(\d+) gz=(\d+)", ln)
        if m:
            k = int(m.group(1))
            kernels[k] += 1
            grids[k][(int(m.group(3)), int(m.group(4)), int(m.group(5)))] += 1
        elif "SUBMIT t=" in ln:
            submits += 1
    return kernels, grids, submits


def main():
    names = enum_names(open(sys.argv[1]).read())
    args = sys.argv[3:]
    show_all = "--all" in args
    for a in args:
        if a.startswith("--check") or a == "--all":
            continue
        n, _, want = a.partition("=")
        got = names.get(int(n))
        assert got == want, f"enum {n}: expected {want}, got {got}"
        print(f"enum check ok: {n} = {got}")
    lines = open(sys.argv[2], errors="replace").read().splitlines()
    region = timed_region(lines)
    kernels, grids, submits = census(region, names)
    total = sum(kernels.values())
    print(f"timed region: {len(region)} lines, {total} dispatches, {submits} submits")
    print(f"{'n':>6} {'enum':>5}  kernel / most common grid (gx,gy,gz) x times")
    for k, n in kernels.most_common(None if show_all else 24):
        g, c = grids[k].most_common(1)[0]
        print(f"{n:6d} {k:5d}  {names.get(k, '?')}  {g} x{c}")


main()
