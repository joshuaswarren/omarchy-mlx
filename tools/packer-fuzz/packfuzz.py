#!/usr/bin/env python3
# AGX3 packer fuzz driver: generate seeded random small compute shaders,
# compile with glslc, probe vkCreateComputePipelines on the local device,
# and log every refuse with its seed and spv hash.
#
# The generator's interface is fixed at 2 SSBOs (binding 0 in, binding 1
# out), so every probe runs `packfuzz blob.spv 2` — matching the #662
# harness convention and avoiding its known descriptor-count artifact
# (a shader declaring binding 2 fails -13 for the layout, not the packer).
#
# usage: packfuzz.py [--start SEED] [--count N] [--out DIR] [--keep-all]
# exit 0 = ran clean, 1 = at least one refuse (corpus kept in OUT/refused/)

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "gen_fuzz_shader.py")
PROBE = os.path.join(HERE, "packfuzz")
GLSLC = os.environ.get("GLSLC", "glslc")


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--keep-all", action="store_true",
                    help="keep every generated .comp/.spv, not just refuses")
    ap.add_argument("--no64", action="store_true",
                    help="generate only 32-bit shaders (control group)")
    a = ap.parse_args()
    if a.no64:
        os.environ["FUZZ_NO64"] = "1"

    work = os.path.join(a.out, "work")
    refused = os.path.join(a.out, "refused")
    os.makedirs(work, exist_ok=True)
    os.makedirs(refused, exist_ok=True)

    # sanity sentinel: an empty compute shader must create a pipeline; if it
    # fails the whole run's negative results are suspect (device/driver down)
    sen = os.path.join(work, "_sentinel.comp")
    with open(sen, "w") as f:
        f.write("#version 460\nlayout(local_size_x=1) in;\nvoid main(){}\n")
    if sh([GLSLC, "--target-env=vulkan1.3", "-o", sen + ".spv", sen]).returncode != 0:
        print("SENTINEL glslc failed — toolchain broken, aborting", file=sys.stderr)
        return 2
    r = sh([PROBE, sen + ".spv", "2"])
    if r.returncode != 0:
        print("SENTINEL refused — device/driver unreachable, aborting\n" + r.stdout + r.stderr,
              file=sys.stderr)
        return 2
    device = next((l.split(": ", 1)[1] for l in r.stdout.splitlines()
                   if l.startswith("device:")), "unknown")
    print(f"sentinel ok on {device}")

    log = open(os.path.join(a.out, "run.jsonl"), "a")
    n_refuse = n_genfail = n_ok = 0
    t0 = time.time()
    for seed in range(a.start, a.start + a.count):
        comp = os.path.join(work, f"s{seed}.comp")
        spv = comp + ".spv"
        src = sh(["python3", GEN, str(seed)]).stdout
        with open(comp, "w") as f:
            f.write(src)
        c = sh([GLSLC, "--target-env=vulkan1.3", "-o", spv, comp])
        if c.returncode != 0:
            rec = {"seed": seed, "result": "genfail", "err": c.stderr[:400]}
            log.write(json.dumps(rec) + "\n")
            n_genfail += 1
            continue
        spv_sha = hashlib.sha256(open(spv, "rb").read()).hexdigest()[:16]
        spv_len = os.path.getsize(spv)
        r = sh([PROBE, spv, "2"])
        ok = r.returncode == 0
        rec = {"seed": seed, "result": "ok" if ok else "refused",
               "rc": r.returncode, "spv_sha256": spv_sha, "spv_bytes": spv_len}
        log.write(json.dumps(rec) + "\n")
        if ok:
            n_ok += 1
            if not a.keep_all:
                os.unlink(comp)
                os.unlink(spv)
            continue
        n_refuse += 1
        os.rename(comp, os.path.join(refused, f"s{seed}.comp"))
        os.rename(spv, os.path.join(refused, f"s{seed}.spv"))
    log.close()
    print(f"done: {n_ok} ok, {n_refuse} refused, {n_genfail} genfail "
          f"({time.time() - t0:.0f}s, seeds {a.start}..{a.start + a.count - 1}, {device})")
    return 1 if n_refuse else 0


if __name__ == "__main__":
    sys.exit(main())
