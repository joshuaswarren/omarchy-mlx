"""Apply the pinned Coreglass checker to MLX evidence and changed kernels."""
import subprocess
import sys

from tools.ci.check_spec_evidence import SIDECAR, check, git_paths


def main(baseline):
    files = git_paths("ls-files", "-z")
    changed = git_paths("diff", "--name-only", "--no-renames", "-z", baseline, "--")
    # Coreglass selects kernel extensions and recognizes v1 evidence anywhere
    # in tracked JSON. Even legacy kernels must match any submitted sidecar.
    submitted = {p for p in files if p in changed or p.suffix.lower() == ".json"
                 or p.with_name(p.name + SIDECAR) in files}
    check(submitted, changed_examples=changed)


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Coreglass evidence: {exc}")
