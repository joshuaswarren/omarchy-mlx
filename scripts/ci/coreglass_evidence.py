"""Apply the pinned Coreglass checker to MLX evidence, changed kernels and changed ANE code.

ANE code is C++ and compiled programs, which Coreglass does not select as
kernels, so one bundle covers all of it. After a change, `git add`, run the
code on a Mac under Omarchy, and record the run in ANE_BUNDLE with the source_sha256 that
`coreglass_evidence.py --ane-digest` prints.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from tools.ci.check_spec_evidence import SIDECAR, check, git_paths


ANE_BUNDLE = Path("overlay/tests/omarchy/ane/ane-safety.spec-evidence.json")
# What the ANE runs and what submits it. Callers of the worker are not listed.
ANE_SOURCES = (
    "ane-compiler.lock",
    "overlay/mlx/backend/omarchy/ane",
    "overlay/tools/ane-export/ane_export.py",
    "overlay/tools/ane-export/h13_package_to_bundle.py",
    "overlay/tools/mlx-omarchy-ane-worker",
    "overlay/tools/mlx-omarchy-parakeet/share/mlx-omarchy/parakeet-1",
)
# What one run of the MLX runtime can show. The pack's timeout-recovery,
# watchdog and power-gate invariants test the driver, in omarchy-ane.
ANE_REQUIRED = {"ANE-TM-TIMEOUT-RANGE", "ANE-TM-HEADROOM", "ANE-FORBIDDEN-ACCESS"}


def ane_digest():
    return hashlib.sha256(subprocess.check_output(["git", "ls-files", "-s", "-z", "--", *ANE_SOURCES])).hexdigest()


def check_ane(files, baseline):
    """Require a fresh bundle once ANE code differs from `baseline`. check() has judged its observations."""
    changed = git_paths("diff", "--name-only", "--no-renames", "-z", baseline, "--", *ANE_SOURCES)
    if ANE_BUNDLE not in files:
        if changed:
            raise ValueError(f"ANE safety spec bundle is missing: {', '.join(map(str, sorted(changed)))} "
                             f"changed; provide {ANE_BUNDLE}")
        return
    doc = json.loads(ANE_BUNDLE.read_text(encoding="utf-8"))
    if doc.get("source_sha256") != ane_digest():
        raise ValueError(f"ANE safety spec bundle is stale: source_sha256 in {ANE_BUNDLE} does not match "
                         "the ANE sources; run them again and record the new observations")
    if doc.get("prov") != "measured":
        raise ValueError(f"{ANE_BUNDLE}: prov must be measured")
    missing = ANE_REQUIRED - {obs["invariant"] for obs in doc["observations"]}
    if missing:
        raise ValueError(f"{ANE_BUNDLE}: missing {', '.join(sorted(missing))}")


def main(baseline, ane_baseline):
    files = git_paths("ls-files", "-z")
    changed = git_paths("diff", "--name-only", "--no-renames", "-z", baseline, "--")
    # Coreglass selects kernel extensions and recognizes v1 evidence anywhere
    # in tracked JSON. Even legacy kernels must match any submitted sidecar.
    submitted = {p for p in files if p in changed or p.suffix.lower() == ".json"
                 or p.with_name(p.name + SIDECAR) in files}
    check(submitted, changed_examples=changed)
    check_ane(files, ane_baseline)


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--ane-digest"]:
            print(ane_digest())
        else:
            main(*sys.argv[1:])
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Coreglass evidence: {exc}")
