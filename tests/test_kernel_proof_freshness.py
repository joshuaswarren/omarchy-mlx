# Copyright © 2027 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Rules of the Lean kernel-proof freshness gate, offline against synthetic
repositories, plus the committed receipt held to the same rules."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/ci"))
sys.path.insert(0, str(ROOT / "proofs"))
import kernel_proof_freshness as freshness  # noqa: E402
import verify_pin  # noqa: E402

T_PRE = "2026-12-19T12:00:00+00:00"  # committed before the receipt: counts nothing
T0 = "2026-12-20T12:00:00+00:00"  # the receipt's verified_at
T1 = "2026-12-21T12:00:00+00:00"
T2 = "2026-12-22T12:00:00+00:00"
T3 = "2026-12-23T12:00:00+00:00"


def git_identity():
    """The checkout's identity, or a synthetic one where none is configured (CI):
    fixture commits are local-only, but a local identity guard still reads them."""
    def config(key):
        proc = subprocess.run(["git", "config", key], capture_output=True, text=True, check=False)
        return proc.stdout.strip()
    return config("user.name") or "gate", config("user.email") or "gate@example.invalid"


def git(repo, *args, date=None, check=True):
    env = dict(os.environ)
    name, email = git_identity()
    env.update(GIT_AUTHOR_NAME=name, GIT_AUTHOR_EMAIL=email,
               GIT_COMMITTER_NAME=name, GIT_COMMITTER_EMAIL=email)
    if date:
        env.update(GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
    proc = subprocess.run(["git", "-C", str(repo), *args], env=env,
                          capture_output=True, text=True, check=False)
    if check and proc.returncode != 0:
        raise AssertionError("git %s failed: %s" % (" ".join(args), proc.stderr.strip()))
    return proc


def verdict(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = freshness.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class TempRepo:
    """A throwaway checkout: commits are (message, files, committer date)."""

    def __enter__(self):
        self.path = Path(tempfile.mkdtemp())
        git(self.path, "init", "-q", "-b", "main")
        return self

    def __exit__(self, *exc):
        shutil.rmtree(self.path, ignore_errors=True)

    def commit(self, message, files, date=T0):
        for name, content in files.items():
            path = self.path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        git(self.path, "add", "-A")
        git(self.path, "commit", "-q", "-m", message, date=date)

    def merge(self, message, date=T3):
        # The pull request GitHub builds: a merge commit of the base tip and the
        # branch tip, made with plumbing so local merge wrappers and hooks stay
        # out of the fixture. Its tree is the branch's tree: the pull request's
        # diff against the base tip is exactly the branch's change.
        base = git(self.path, "rev-parse", "HEAD").stdout.strip()
        side = git(self.path, "rev-parse", "side").stdout.strip()
        tree = git(self.path, "rev-parse", "side^{tree}").stdout.strip()
        sha = git(self.path, "commit-tree", tree, "-p", base, "-p", side,
                  "-m", message, date=date).stdout.strip()
        git(self.path, "reset", "--hard", sha)

    def branch(self, name):
        git(self.path, "checkout", "-q", "-b", name)

    def checkout(self, name):
        git(self.path, "checkout", "-q", name)

    def head(self):
        proc = git(self.path, "rev-parse", "HEAD", check=False)
        return proc.stdout.strip() if proc.returncode == 0 else "0" * 40  # unborn branch

    def write_receipt(self, verified_at=T0, commit=None):
        doc = {"schema": freshness.SCHEMA, "verified_at": verified_at,
               "commit": commit or self.head(),
               "toolchain": "leanprover/lean4:v4.35.0", "proofs": ["Replay"]}
        path = self.path / "receipts/kernel-proof.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")

    def check(self, *extra):
        return verdict("check", "--root", str(self.path), *extra)


class InBundleTests(unittest.TestCase):
    def test_every_bundle_path_and_everything_under_it_counts(self):
        changed = ["mlx.lock", "proofs/Replay.lean", "proofs", "proofs/lakefile.toml",
                   "overlay/mlx/backend/omarchy/device.h",
                   "overlay/mlx/backend/omarchy/shaders/qmm_coopmat.comp"]
        self.assertEqual([p for p in changed if freshness.in_bundle(p)], changed)

    def test_a_prefix_match_stops_at_a_slash(self):
        # proofs/ is a bundle path; proofs_notes/ is not. mlx.lock is one; mlx.lock.json is not.
        # The bundle is the omarchy backend only; overlay/mlx/backend/metal is not.
        outside = ["proofs_notes/x.lean", "mlx.lock.json", "overlay/mlx/backend/metal/x.cpp",
                   "overlay/mlx/backend/omarchy_extra/x.cpp", "receipts/kernel-proof.json"]
        self.assertEqual([p for p in outside if freshness.in_bundle(p)], [])

    def test_the_bundle_is_what_replay_proofs_rebuilds_on(self):
        # A source the Lean workflow does not rebuild on must not stale the receipt,
        # and a source it does rebuild on must: every bundle path is one of the
        # workflow's sources (the workflow itself and its own file are not).
        sources = (ROOT / ".github/workflows/replay-proofs.yml").read_text()
        for item in freshness.BUNDLE:
            self.assertTrue("'%s'" % item in sources or "'%s**'" % item in sources, item)


class ReceiptContractTests(unittest.TestCase):
    def receipt(self, **fields):
        doc = {"schema": freshness.SCHEMA, "verified_at": "2027-01-01T08:00:00Z",
               "commit": "a" * 40, "toolchain": "leanprover/lean4:v4.35.0",
               "proofs": ["Replay"]}
        doc.update(fields)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kernel-proof.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            return freshness.load_receipt(path)

    def test_a_valid_receipt_returns_the_utc_instant_and_commit(self):
        verified_at, commit = self.receipt(verified_at="2027-01-01T10:00:00+02:00")
        self.assertEqual(commit, "a" * 40)
        self.assertEqual(verified_at.isoformat(), "2027-01-01T08:00:00+00:00")

    def test_every_unbelievable_receipt_is_named(self):
        cases = [
            ({"schema": "coreglass/v1"}, "schema"),
            ({"verified_at": None}, "ISO 8601"),
            ({"verified_at": "December 1st"}, "ISO 8601"),
            ({"verified_at": "2027-01-01T08:00:00"}, "needs a timezone"),
            ({"verified_at": "2032-01-01T08:00:00Z"}, "in the future"),
            ({"commit": "abc123"}, "40-hex"),
            ({"commit": "A" * 40}, "40-hex"),
        ]
        for fields, expected in cases:
            with self.assertRaises(freshness.ReceiptError) as refused:
                self.receipt(**fields)
            self.assertIn(expected, str(refused.exception), fields)

    def test_a_slightly_future_verified_at_is_tolerated_for_clock_skew(self):
        verified_at, _ = self.receipt(verified_at="2027-01-01T09:00:00Z")
        self.assertEqual(verified_at.isoformat(), "2027-01-01T09:00:00+00:00")

    def test_missing_and_unreadable_are_gate_failures(self):
        with self.assertRaises(freshness.ReceiptError) as refused:
            freshness.load_receipt(Path(tempfile.gettempdir()) / "no-such-receipt.json")
        self.assertEqual(str(refused.exception), "missing")

    def test_a_receipt_without_verified_at_is_a_gate_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kernel-proof.json"
            path.write_text(json.dumps({"schema": freshness.SCHEMA, "commit": "a" * 40}),
                            encoding="utf-8")
            with self.assertRaises(freshness.ReceiptError) as refused:
                freshness.load_receipt(path)
        self.assertIn("verified_at is missing", str(refused.exception))

    def test_invalid_json_is_a_gate_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kernel-proof.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(freshness.ReceiptError) as refused:
                freshness.load_receipt(path)
        self.assertIn("invalid JSON", str(refused.exception))


class FreshnessTests(unittest.TestCase):
    def test_a_missing_receipt_fails_named(self):
        with TempRepo() as repo:
            repo.commit("docs: start", {"docs/a.md": "a"})
            code, out, err = repo.check()
        self.assertEqual(code, 1)
        self.assertIn("fresh=false", out)
        self.assertIn("is missing", err)
        self.assertIn("kernel_proof_freshness.py refresh", err)

    def test_no_kernel_spec_change_after_the_receipt_is_fresh(self):
        with TempRepo() as repo:
            repo.commit("docs: start", {"docs/a.md": "a"})
            repo.write_receipt()
            code, out, err = repo.check()
        self.assertEqual((code, err), (0, ""))
        self.assertIn("fresh=true", out)

    def test_one_kernel_spec_pull_request_after_the_receipt_is_fresh_and_named(self):
        with TempRepo() as repo:
            repo.write_receipt()
            repo.commit("omarchy: fold the norm (#2830)", {"overlay/mlx/backend/omarchy/device.h": "x"}, T1)
            code, out, err = repo.check()
        self.assertEqual((code, err), (0, ""))
        self.assertIn("pr#2830 omarchy: fold the norm (#2830)", out)
        self.assertIn("fresh=true", out)

    def test_two_kernel_spec_pull_requests_after_the_receipt_fail_by_name(self):
        with TempRepo() as repo:
            repo.write_receipt()
            repo.commit("omarchy: fold the norm (#2825)", {"overlay/mlx/backend/omarchy/device.h": "x"}, T1)
            repo.commit("mlx: bump lock (#2830)", {"mlx.lock": "lock"}, T2)
            code, out, err = repo.check()
        self.assertEqual(code, 1)
        self.assertIn("fresh=false", out)
        self.assertIn("stale: 2 kernel spec changes", err)
        self.assertIn("pr#2825", err)
        self.assertIn("pr#2830", err)
        self.assertIn("kernel_proof_freshness.py refresh", err)

    def test_commits_of_one_squash_merged_pull_request_count_once(self):
        # A squash merge is one commit, but a manual same-PR double commit must not
        # count as two changes either.
        with TempRepo() as repo:
            repo.write_receipt()
            repo.commit("omarchy: fold the norm (#300)", {"overlay/mlx/backend/omarchy/device.h": "x"}, T1)
            repo.commit("omarchy: fold the norm, fixup (#300)", {"overlay/mlx/backend/omarchy/device.h": "y"}, T1)
            code, out, err = repo.check()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.count("merged kernel spec change"), 1)

    def test_unattributed_commits_count_as_their_own_change(self):
        # A direct push to main cannot dodge the gate: two unattributed kernel spec
        # commits after the receipt are as stale as two pull requests.
        with TempRepo() as repo:
            repo.write_receipt()
            repo.commit("omarchy: fold the norm", {"overlay/mlx/backend/omarchy/device.h": "x"}, T1)
            repo.commit("mlx: bump lock", {"mlx.lock": "lock"}, T2)
            code, out, err = repo.check()
        self.assertEqual(code, 1)
        self.assertIn("commit:", out)
        self.assertIn("stale: 2 kernel spec changes", err)

    def test_changes_outside_the_bundle_never_count(self):
        # Docs, serve and the receipt refresh itself move the receipt's world not at all.
        with TempRepo() as repo:
            repo.commit("receipts: kernel-proof refresh", {"receipts/kernel-proof.json": "{}"}, T1)
            repo.commit("docs: parity contract", {"docs/parity-contract.md": "x"}, T1)
            repo.commit("serve: route", {"serve/route.py": "x"}, T2)
            repo.write_receipt()
            code, out, err = repo.check()
        self.assertEqual((code, err), (0, ""))
        self.assertNotIn("merged kernel spec change", out)

    def test_a_merge_commit_counts_its_pull_request_once(self):
        # A pre-squash merge commit names its pull request in the subject; the branch
        # commits it brought in predate the receipt and count nothing.
        with TempRepo() as repo:
            repo.commit("docs: start", {"docs/a.md": "a"}, T_PRE)
            repo.branch("side")
            repo.commit("omarchy: fold the norm", {"overlay/mlx/backend/omarchy/device.h": "x"}, T_PRE)
            repo.checkout("main")
            repo.write_receipt()
            repo.merge("Merge pull request #2615 from joshuaswarren/side", T1)
            code, out, err = repo.check()
        self.assertEqual((code, err), (0, ""))
        self.assertIn("pr#2615", out)
        self.assertNotIn("commit:", out)

    def test_a_shallow_checkout_cannot_decide(self):
        # A truncated history would silently undercount and pass a stale receipt:
        # two merged kernel spec pull requests, of which the clone sees only the tip.
        with TempRepo() as full:
            full.write_receipt()
            full.commit("omarchy: one (#101)", {"overlay/mlx/backend/omarchy/device.h": "x"}, T1)
            full.commit("omarchy: two (#102)", {"mlx.lock": "lock"}, T2)
            with tempfile.TemporaryDirectory() as tmp:
                clone = Path(tmp) / "clone"
                git(Path(tmp), "clone", "-q", "--depth", "1",
                    "file://%s" % full.path.resolve(), str(clone))
                shutil.copyfile(full.path / "receipts/kernel-proof.json",
                                clone / "receipts/kernel-proof.json")
                code, out, err = verdict("check", "--root", str(clone))
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("shallow", err)
        self.assertIn("fetch the full history", err)

    def test_a_github_output_file_receives_the_verdict(self):
        with TempRepo() as repo:
            repo.commit("docs: start", {"docs/a.md": "a"})
            target = repo.path / "output"
            repo.write_receipt()
            code, _, _ = repo.check("--github-output", str(target))
            self.assertEqual((code, target.read_text()), (0, "fresh=true\n"))
            repo.commit("omarchy: one (#101)", {"overlay/mlx/backend/omarchy/device.h": "x"}, T1)
            repo.commit("omarchy: two (#102)", {"overlay/mlx/backend/omarchy/device.h": "y"}, T2)
            code, _, _ = repo.check("--github-output", str(target))
            self.assertEqual((code, target.read_text()), (1, "fresh=true\nfresh=false\n"))

    def test_a_git_failure_cannot_decide(self):
        # An unreadable history exits 2 and decides nothing: a required check that
        # errored blocks the merge instead of passing it.
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "kernel-proof.json"
            receipt.write_text(json.dumps({"schema": freshness.SCHEMA, "verified_at": T0,
                                           "commit": "a" * 40}), encoding="utf-8")
            target = Path(tmp) / "output"
            code, out, err = verdict("check", "--root", tmp, "--receipt", str(receipt),
                                     "--github-output", str(target))
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertFalse(target.exists())
        self.assertIn("cannot decide", err)


class PullRequestPredictionTests(unittest.TestCase):
    def merge_ref(self, receipt_older_pr=None, pr_files=None):
        """A receipt, optionally one kernel spec pull request already merged after it,
        then the pull request GitHub builds: HEAD is its merge commit."""
        with TempRepo() as repo:
            repo.commit("docs: start", {"docs/a.md": "a"})
            repo.write_receipt()
            if receipt_older_pr:
                repo.commit(receipt_older_pr, {"overlay/mlx/backend/omarchy/device.h": "x"}, T1)
            repo.branch("side")
            repo.commit("omarchy: side change", pr_files or {"serve/side.py": "x"}, T2)
            repo.checkout("main")
            repo.merge("Merge pull request #900 from joshuaswarren/side", T3)
            code, out, err = repo.check("--pull-request")
        return code, out, err

    def test_the_pull_request_is_the_second_kernel_spec_change_and_fails_before_merge(self):
        code, out, err = self.merge_ref(receipt_older_pr="omarchy: one (#101)",
                                        pr_files={"overlay/mlx/backend/omarchy/device.h": "y"})
        self.assertEqual(code, 1)
        self.assertIn("this pull request changes the kernel spec bundle: "
                      "overlay/mlx/backend/omarchy/device.h", out)
        self.assertIn("stale: 2 kernel spec changes", err)
        self.assertIn("pr#101", err)
        self.assertIn("this pull request", err)

    def test_the_pull_request_is_the_first_kernel_spec_change_and_passes(self):
        code, out, err = self.merge_ref(pr_files={"overlay/mlx/backend/omarchy/device.h": "y"})
        self.assertEqual((code, err), (0, ""))
        self.assertIn("counted as merged", out)
        self.assertIn("fresh=true", out)

    def test_a_pull_request_outside_the_bundle_is_never_counted(self):
        code, out, err = self.merge_ref(receipt_older_pr="omarchy: one (#101)",
                                        pr_files={"serve/side.py": "y"})
        self.assertEqual((code, err), (0, ""))
        self.assertNotIn("this pull request", out)
        self.assertIn("pr#101", out)
        self.assertIn("fresh=true", out)

    def test_the_pr_merge_commit_is_walked_from_its_base_so_it_is_not_counted_twice(self):
        # The merged history is walked from the merge commit's first parent (the base
        # branch tip): neither the merge commit nor the branch commits behind it may
        # appear as merged changes.
        code, out, err = self.merge_ref(receipt_older_pr="omarchy: one (#101)",
                                        pr_files={"proofs/Replay.lean": "theorem x : True := trivial"})
        self.assertEqual(code, 1)
        self.assertEqual(out.count("merged kernel spec change"), 1)
        self.assertNotIn("commit:", out)
        self.assertIn("proofs/Replay.lean", out)


class RefreshTests(unittest.TestCase):
    def stage_reviewed_sources(self, repo, break_pin=None):
        """The reviewed sources at their pinned digests, committed, plus the two
        files the receipt copies its toolchain and targets from."""
        for name in verify_pin.PINS:
            path = repo.path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, path)
        (repo.path / "proofs").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "proofs/verify_pin.py", repo.path / "proofs/verify_pin.py")
        if break_pin:
            with open(repo.path / break_pin, "a", encoding="utf-8") as pin:
                pin.write("\n# drift\n")
        (repo.path / "proofs/lean-toolchain").write_text("leanprover/lean4:v4.35.0\n", encoding="utf-8")
        (repo.path / "proofs/lakefile.toml").write_text(
            'name = "vulkanproofs"\ndefaultTargets = ["Replay", "Dispatch", "Barrier"]\n', encoding="utf-8")
        repo.commit("proofs: reviewed sources", {}, T0)

    def refresh(self, repo, *extra):
        return verdict("refresh", "--root", str(repo.path), "--receipt",
                       str(repo.path / "receipts/kernel-proof.json"),
                       "--now", "2027-01-01T08:00:00Z", *extra)

    def test_refresh_writes_a_receipt_check_accepts(self):
        with TempRepo() as repo:
            self.stage_reviewed_sources(repo)
            code, out, err = self.refresh(repo)
            self.assertEqual((code, err), (0, ""))
            self.assertIn("refreshed", out)
            doc = json.loads((repo.path / "receipts/kernel-proof.json").read_text())
            self.assertEqual(doc["schema"], freshness.SCHEMA)
            self.assertEqual(doc["verified_at"], "2027-01-01T08:00:00Z")
            self.assertEqual(doc["commit"], repo.head())
            self.assertEqual(doc["toolchain"], "leanprover/lean4:v4.35.0")
            self.assertEqual(doc["proofs"], ["Replay", "Dispatch", "Barrier"])
            code, out, err = repo.check()
        self.assertEqual((code, err), (0, ""))

    def test_refresh_refuses_pinned_drift(self):
        with TempRepo() as repo:
            self.stage_reviewed_sources(repo, break_pin="mlx.lock")
            code, out, err = self.refresh(repo)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("mlx.lock drifted", err)
        self.assertIn("verify_pin.py", err)
        self.assertFalse((repo.path / "receipts/kernel-proof.json").exists())

    def test_refresh_refuses_uncommitted_reviewed_sources(self):
        with TempRepo() as repo:
            self.stage_reviewed_sources(repo)
            (repo.path / "overlay/mlx/backend/omarchy/device.h").write_text("edited\n")
            code, out, err = self.refresh(repo)
        self.assertEqual(code, 1)
        self.assertIn("uncommitted changes", err)
        self.assertIn("device.h", err)
        self.assertFalse((repo.path / "receipts/kernel-proof.json").exists())

    def test_refresh_refuses_a_missing_pinned_source(self):
        with TempRepo() as repo:
            self.stage_reviewed_sources(repo)
            (repo.path / "mlx.lock").unlink()
            repo.commit("mlx: remove the lock", {}, T1)
            code, out, err = self.refresh(repo)
        self.assertEqual(code, 1)
        self.assertIn("mlx.lock drifted", err)

    def test_refresh_without_a_repository_cannot_decide(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = verdict("refresh", "--root", tmp, "--receipt",
                                     os.path.join(tmp, "kernel-proof.json"),
                                     "--now", "2027-01-01T08:00:00Z")
        self.assertEqual(code, 2)
        self.assertIn("cannot refresh", err)


class CommittedReceiptTests(unittest.TestCase):
    def test_the_committed_receipt_parses(self):
        verified_at, commit = freshness.load_receipt(ROOT / "receipts/kernel-proof.json")
        self.assertEqual(verified_at.tzinfo is not None, True)
        self.assertRegex(commit, r"[0-9a-f]{40}")

    def test_the_committed_receipt_is_fresh_in_full_history(self):
        shallow = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--is-shallow-repository"],
                                 capture_output=True, text=True, check=False).stdout.strip()
        if shallow != "false":
            self.skipTest("a shallow checkout cannot count merged pull requests")
        code, out, err = verdict("check", "--root", str(ROOT))
        self.assertEqual((code, err), (0, ""))
        self.assertIn("fresh=true", out)


class UsageTests(unittest.TestCase):
    def test_a_command_is_required(self):
        with self.assertRaises(SystemExit) as exited:
            verdict()
        self.assertEqual(exited.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
