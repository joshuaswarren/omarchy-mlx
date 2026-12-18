"""Create source archives of current main with only the RTX 5060 Ti row edited (dense, prefill) for row-built wheels.
Each archive is extracted into a fresh directory (never an existing one) and re-packed; git state is untouched."""
import hashlib
import os
import subprocess
import tarfile

import sys
BASE = sys.argv[1]  # git archive of the base commit
ROW = '{"RTX 5060 Ti", 30000, 10000, 80000, 20000},'
VARIANTS = {
    "old15k": (15000, 10000),   # the row before #2592 (dense 15000), prefill unchanged
    "p3000": (30000, 3000),
    "p5000": (30000, 5000),
}
for tag, (dense, prefill) in VARIANTS.items():
    d = f"{sys.argv[2]}/src-{tag}"  # fresh directory under the given work dir
    os.mkdir(d)  # fails if present: no stale state
    with tarfile.open(BASE) as t:
        t.extractall(d)
    p = f"{d}/overlay/mlx/backend/omarchy/encoder.h"
    with open(p, encoding="utf-8") as f:
        s = f.read()
    assert s.count(ROW) == 1, (tag, s.count(ROW))
    with open(p, "w", encoding="utf-8") as f:
        f.write(s.replace(ROW, f'{{"RTX 5060 Ti", {dense}, {prefill}, 80000, 20000}},'))
    out = f"{sys.argv[2]}/src-{tag}.tar.gz"
    subprocess.run(["tar", "czf", out, "-C", d, "."], check=True)
    h = hashlib.sha256(open(out, "rb").read()).hexdigest()[:16]
    print(tag, dense, prefill, out, h)
