# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""tools/ci/ci-squeal-install.sh moves the git dir out of the checkout.

Squeal keeps pytest's temp dir under <git dir>/squeal with a random name. Inside the checkout, a script that a test starts
from tmp_path is a new project input on every run, and Squeal never records a result for that test file.
curl and node are stand-ins, so nothing is downloaded.
"""
import hashlib
import io
import os
import subprocess
import tarfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "ci" / "ci-squeal-install.sh"
CLI = "squeal-squeal-v0.1.812/plugins/claude-code/dist/cli/squeal.mjs"


def git(repo, *args):
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    return subprocess.run(["git", *ident, *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def test_the_git_dir_leaves_the_checkout_and_the_repository_still_works(tmp_path):
    repo, temp, shims = (tmp_path / name for name in ("checkout", "runner-temp", "shims"))
    for path in (repo, temp, shims):
        path.mkdir()
    git(repo, "init", "-q")
    (repo / "file").write_text("x")
    git(repo, "add", "file")
    git(repo, "commit", "-qm", "first")
    head = git(repo, "rev-parse", "HEAD")

    archive = tmp_path / "squeal.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.addfile(tarfile.TarInfo(CLI), io.BytesIO())
    for name, body in (("curl", f'cp "{archive}" "$3"'), ("node", "echo 0.1.812")):
        (shims / name).write_text(f"#!/bin/bash\n{body}\n")
        (shims / name).chmod(0o755)

    env_file = tmp_path / "github-env"
    env = dict(os.environ, PATH=f"{shims}:{os.environ['PATH']}", RUNNER_TEMP=str(temp), GITHUB_RUN_ID="1",
               GITHUB_ENV=str(env_file), SQUEAL_PIN_SHA256=hashlib.sha256(archive.read_bytes()).hexdigest())
    subprocess.run(["bash", str(SCRIPT)], cwd=repo, env=env, check=True, capture_output=True, text=True)

    git_dir = Path(git(repo, "rev-parse", "--absolute-git-dir")).resolve()
    assert repo.resolve() not in git_dir.parents
    assert temp.resolve() in git_dir.parents
    assert git(repo, "rev-parse", "HEAD") == head
    assert git(repo, "status", "--short") == ""
    assert f"SQUEAL_CLI={temp}/squeal-1/{CLI}" in env_file.read_text().splitlines()
