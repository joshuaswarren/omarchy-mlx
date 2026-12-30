"""Every existing qmm_vec.comp build, compiled from main and from the branch: are the SPIR-V bytes equal?
usage: identity.py REPO MAIN_COMMIT BRANCH_COMMIT"""
import concurrent.futures as cf, hashlib, os, pathlib, re, subprocess, sys, tempfile
repo, main, branch = sys.argv[1:4]
D = "overlay/mlx/backend/omarchy"
git = lambda *a: subprocess.run(["git", "-C", repo, *a], check=True, capture_output=True).stdout
tmp = pathlib.Path(tempfile.mkdtemp(prefix="j5id"))
for name, c in (("main", main), ("branch", branch)):
    (tmp / name).mkdir()
    subprocess.run(["tar", "-x", "-C", str(tmp / name)], input=git("archive", c, f"{D}/shaders"), check=True)
cm = git("show", f"{main}:{D}/CMakeLists.txt").decode()
cm = re.sub(r"(?m)^\s*#.*$", "", cm)
targets, skipped = {}, []
for m in re.finditer(r"omarchy_shader\(\s*(\S+)\s+shaders/qmm_vec\.comp\b([^)]*)\)", cm):
    if "${" in m.group(1) + m.group(2):
        skipped.append(m.group(1)); continue
    targets[m.group(1)] = m.group(2).split()
def build(which, name, defs):
    out = tmp / which / f"{name}.spv"
    p = subprocess.run(["glslc", "-O", "--target-env=vulkan1.3", *defs, str(tmp / which / D / "shaders/qmm_vec.comp"), "-o", str(out)], capture_output=True, text=True)
    return hashlib.sha256(out.read_bytes()).hexdigest() if p.returncode == 0 else "FAIL " + p.stderr.strip().splitlines()[0][-120:]
with cf.ThreadPoolExecutor(12) as ex:
    a = {n: ex.submit(build, "main", n, d) for n, d in targets.items()}
    b = {n: ex.submit(build, "branch", n, d) for n, d in targets.items()}
a = {n: f.result() for n, f in a.items()}; b = {n: f.result() for n, f in b.items()}
fail = [n for n in targets if a[n].startswith("FAIL") or b[n].startswith("FAIL")]
diff = [n for n in targets if n not in fail and a[n] != b[n]]
print(f"targets {len(targets)} identical {len(targets) - len(fail) - len(diff)} different {len(diff)} failed {len(fail)} skipped-variable {len(skipped)}")
print("different:", diff[:10]); print("failed:", [(n, a[n][:140]) for n in fail[:5]]); print("skipped:", skipped[:10])
