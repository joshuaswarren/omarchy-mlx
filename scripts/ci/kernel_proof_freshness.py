#!/usr/bin/env python3
# Copyright © 2027 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""kernel_proof_freshness: is the Lean kernel-proof receipt current?

The Lean 4 proofs in proofs/ (Replay, Dispatch, Barrier) model the omarchy
backend sources. receipts/kernel-proof.json records the last verified
`lake build`: when it ran (verified_at), the checkout it verified (commit),
the toolchain and the proof targets. A proof is a claim about the sources,
so it goes stale when kernel spec pull requests merge without a re-run.

.github/workflows/kernel-proof-freshness.yml runs this gate on every pull
request and push to main and fails when the receipt is

- missing or unreadable: there is no receipt to believe, or it does not
  parse as kernel-proof/v1 with a valid verified_at and a 40-hex commit; or
- stale: more than one merged kernel spec change is newer than verified_at.
  The contract is "the receipt must be newer than the last 2 merged PRs
  touching the kernel spec bundle", so the second one makes it stale.

The kernel spec bundle is the Lean proofs and every source they model, the
same paths .github/workflows/replay-proofs.yml rebuilds the proofs on:
mlx.lock, overlay/mlx/backend/omarchy/ and proofs/. A pull request that
touches none of them never counts: docs, receipts and the rest of the tree
can move freely.

A merged kernel spec change is one pull request, recognized in the history
that landed on the branch's first-parent line — a squash merge leaves one
commit whose subject ends "(#N)", a merge commit leaves one whose subject
contains "pull request #N", and the branch commits a merge brought in are
its diff, never separate entries. Unattributed commits — a direct push to
main — each count as their own change, so the rule cannot be walked around
without opening a pull request. Counting is deliberately fail-closed:
history that cannot be read exits 2, and history that cannot be attributed
still counts.

On a pull request (--pull-request) the gate also counts the pull request
itself: the second kernel spec pull request since the receipt fails in the
pull request, before it merges, instead of turning main red after it. GitHub
builds the pull request as a merge commit (HEAD) whose first parent is the
base branch tip, so the merged history is walked from that first parent and
the pull request is the diff between the two — its own merge commit is never
counted twice.

Refreshing the receipt, after a clean `lake build` in proofs/:

  python3 scripts/ci/kernel_proof_freshness.py refresh

refuses to write while a pinned source is uncommitted or has drifted from
the reviewed digests in proofs/verify_pin.py: the receipt records a verified
build of the reviewed sources, not of a working tree under edit.

Usage:
  kernel_proof_freshness.py check [--pull-request] [--receipt PATH]
      [--github-output FILE] [--root DIR]
  kernel_proof_freshness.py refresh [--receipt PATH] [--root DIR]
      [--now ISO8601]

Exit: 0 fresh, 1 missing/invalid/stale receipt (gate failure),
      2 cannot decide (git or filesystem failure, usage error).
"""
import argparse
import json
import re
import subprocess
import sys
import tomllib
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RECEIPT_REL = Path("receipts/kernel-proof.json")
SCHEMA = "kernel-proof/v1"

# The kernel spec bundle: the Lean proofs and the sources they model, the
# same paths replay-proofs.yml rebuilds the proofs on. The receipt file
# itself is deliberately not in the bundle: refreshing it must not count as
# a change that stales itself.
BUNDLE = ("mlx.lock", "overlay/mlx/backend/omarchy/", "proofs/")

# The contract: the receipt must be newer than the last 2 merged kernel
# spec pull requests, so at most this many changes may be newer than it.
MAX_CHANGES_NEWER = 1

# A verified_at this far in the future cannot be an honest build time.
FUTURE_TOLERANCE = timedelta(days=1)

# What refresh holds the receipt to: the reviewed sources, plus the two
# files the receipt copies its toolchain and proof targets from.
PINS = "proofs/verify_pin.py"
DIRTY_CHECK = ("proofs/lean-toolchain", "proofs/lakefile.toml")

LOG_FORMAT = "%H%x1f%ct%x1f%s"
SQUASH_PR = re.compile(r"\(#(\d+)\)\s*$")
MERGE_PR = re.compile(r"\bpull request #(\d+)\b", re.IGNORECASE)
SHA_40 = re.compile(r"[0-9a-f]{40}")


class ReceiptError(Exception):
    """The receipt is missing or unreadable: a gate failure, not a tool error."""


def run_git(root, *args):
    proc = subprocess.run(["git", "-C", str(root), *args],
                          capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError("git %s: %s" % (" ".join(args), proc.stderr.strip()))
    return proc.stdout


def parse_instant(text, field):
    """An ISO 8601 instant with a timezone, as UTC; ReceiptError names the failure."""
    try:
        moment = datetime.fromisoformat(str(text).strip().replace("Z", "+00:00"))
    except ValueError:
        raise ReceiptError("%s is not an ISO 8601 timestamp: %r" % (field, text)) from None
    if moment.tzinfo is None:
        raise ReceiptError("%s needs a timezone; write it like 2027-01-01T08:00:00Z" % field)
    return moment.astimezone(timezone.utc)


def fmt_instant(moment):
    return moment.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def load_receipt(path):
    """The receipt's (verified_at, commit); ReceiptError says why it cannot be believed."""
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ReceiptError("missing") from None
    except OSError as err:
        raise ReceiptError("unreadable: %s" % err) from None
    try:
        doc = json.loads(raw)
    except ValueError as err:
        raise ReceiptError("invalid JSON: %s" % err) from None
    if not isinstance(doc, dict):
        raise ReceiptError("a JSON object is required")
    if doc.get("schema") != SCHEMA:
        raise ReceiptError("schema is %r, expected %r" % (doc.get("schema"), SCHEMA))
    if "verified_at" not in doc:
        raise ReceiptError("verified_at is missing")
    verified_at = parse_instant(doc["verified_at"], "verified_at")
    if verified_at - datetime.now(timezone.utc) > FUTURE_TOLERANCE:
        raise ReceiptError("verified_at %s is more than a day in the future" % doc["verified_at"])
    commit = doc.get("commit")
    if not isinstance(commit, str) or not SHA_40.fullmatch(commit):
        raise ReceiptError("commit must be the full 40-hex commit the build verified")
    return verified_at, commit


def in_bundle(path):
    """A file input is that file alone; a directory input (trailing slash) is
    the directory and everything below it, so a change to the directory itself counts too."""
    for item in BUNDLE:
        if item.endswith("/"):
            if path == item[:-1] or path.startswith(item):
                return True
        elif path == item:
            return True
    return False


def ensure_full_history(root):
    """A shallow checkout cannot count merged kernel spec pull requests back to the
    receipt: it would silently undercount and pass a stale receipt. Refuse instead —
    a required check that cannot decide blocks the merge instead of passing it."""
    proc = subprocess.run(["git", "-C", str(root), "rev-parse", "--is-shallow-repository"],
                          capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError("git rev-parse --is-shallow-repository: %s" % proc.stderr.strip())
    if proc.stdout.strip() == "true":
        raise RuntimeError("the checkout is shallow: merged kernel spec pull requests since "
                           "the receipt cannot be counted; fetch the full history (fetch-depth: 0)")


def merged_changes(root, verified_at, start):
    """Kernel spec changes merged after verified_at, newest first, as (id, subject).
    One change per pull request when the history names it, one per commit when it does not."""
    # --first-parent: the changes that landed on the branch, one entry per pull
    # request — a squash merge is its commit, a merge commit is named by its
    # subject, and the branch commits it brought in are its diff, never separate
    # entries. Without it, git's history simplification can drop the merge commit
    # whose tree matches its second parent for the pathspec.
    out = run_git(root, "log", "--first-parent", "--format=" + LOG_FORMAT, start, "--", *BUNDLE)
    since = int(verified_at.timestamp())
    changes = []
    seen = set()
    for line in out.splitlines():
        if not line:
            continue
        try:
            sha, epoch, subject = line.split("\x1f", 2)
            epoch = int(epoch)
        except ValueError as err:
            raise RuntimeError("unreadable git log line %r: %s" % (line, err)) from None
        if epoch < since:
            continue
        named = SQUASH_PR.search(subject) or MERGE_PR.search(subject)
        cid = "pr#" + named.group(1) if named else "commit:" + sha[:12]
        if cid not in seen:
            seen.add(cid)
            changes.append((cid, subject))
    return changes


def pr_bundle_paths(root):
    """Bundle paths the pull request GitHub builds (HEAD is its merge commit) changes:
    the diff between the base branch tip (first parent) and the merge commit."""
    parents = run_git(root, "rev-list", "--parents", "-n", "1", "HEAD").split()
    if len(parents) < 2:
        raise RuntimeError("HEAD %s has no parent commit to diff the pull request against" % parents[0])
    out = run_git(root, "diff", "--name-only", "--no-renames", parents[1], parents[0])
    return [path for path in out.splitlines() if path and in_bundle(path)]


def receipt_rel(receipt, root):
    try:
        return Path(receipt).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return str(receipt)


def record(github_output, fresh):
    if github_output:
        with open(github_output, "a", encoding="utf-8") as output:
            output.write("fresh=%s\n" % ("true" if fresh else "false"))


def check(root, receipt, pull_request, github_output):
    """0 fresh, 1 missing/invalid/stale, 2 cannot decide."""
    name = receipt_rel(receipt, root)
    try:
        verified_at, commit = load_receipt(receipt)
    except ReceiptError as err:
        print("kernel-proof: fresh=false")
        record(github_output, False)
        print("kernel-proof: receipt %s is %s." % (name, err), file=sys.stderr)
        print("kernel-proof: refresh it after a clean `lake build` in proofs/: "
              "python3 scripts/ci/kernel_proof_freshness.py refresh", file=sys.stderr)
        return 1
    try:
        ensure_full_history(root)
        changes = merged_changes(root, verified_at, "HEAD^1" if pull_request else "HEAD")
        pr_paths = pr_bundle_paths(root) if pull_request else []
    except (RuntimeError, OSError) as err:
        print("kernel-proof: cannot decide receipt freshness: %s" % err, file=sys.stderr)
        return 2

    print("kernel-proof: receipt %s: verified_at=%s commit=%s"
          % (name, fmt_instant(verified_at), commit[:12]))
    for cid, subject in changes:
        print("kernel-proof: merged kernel spec change newer than the receipt: %s %s" % (cid, subject))
    if pr_paths:
        print("kernel-proof: this pull request changes the kernel spec bundle: %s (counted as merged)"
              % ", ".join(pr_paths))

    newer = len(changes) + (1 if pr_paths else 0)
    fresh = newer <= MAX_CHANGES_NEWER
    print("kernel-proof: fresh=%s" % ("true" if fresh else "false"))
    record(github_output, fresh)
    if fresh:
        return 0
    names = ["%s %s" % (cid, subject) for cid, subject in changes[:10]]
    if len(changes) > 10:
        names.append("and %d more" % (len(changes) - 10))
    if pr_paths:
        names.append("this pull request")
    print("kernel-proof: stale: %d kernel spec changes are newer than the receipt "
          "(at most %d allowed): %s" % (newer, MAX_CHANGES_NEWER, "; ".join(names)), file=sys.stderr)
    print("kernel-proof: the Lean proofs in proofs/ are older than the last 2 merged pull requests "
          "touching the kernel spec bundle (mlx.lock, overlay/mlx/backend/omarchy/, proofs/).",
          file=sys.stderr)
    print("kernel-proof: re-run the proofs (`lake build` in proofs/) and refresh the receipt: "
          "python3 scripts/ci/kernel_proof_freshness.py refresh", file=sys.stderr)
    return 1


def reviewed_pins(root):
    """The reviewed source digests in proofs/verify_pin.py."""
    proofs = str(Path(root) / "proofs")
    if proofs not in sys.path:
        sys.path.insert(0, proofs)
    import verify_pin
    return verify_pin.PINS


def pin_drift(root, pins):
    """Pinned sources missing from, or no longer matching, the reviewed digests."""
    drifted = []
    for name, digest in pins.items():
        path = Path(root) / name
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            drifted.append(name)
    return drifted


def dirty_sources(root, pins):
    """Reviewed sources with uncommitted changes: a receipt would record a tree under edit."""
    out = run_git(root, "status", "--porcelain", "--", PINS, *DIRTY_CHECK, *pins)
    return [line[3:].strip() for line in out.splitlines() if line.strip()]


def proof_targets(root):
    """defaultTargets of proofs/lakefile.toml, the proofs the build verified."""
    with open(Path(root) / "proofs" / "lakefile.toml", "rb") as lakefile:
        targets = tomllib.load(lakefile).get("defaultTargets", [])
    if not targets:
        raise RuntimeError("proofs/lakefile.toml has no defaultTargets")
    return targets


def refresh(root, receipt, now):
    """0 written, 1 refused (uncommitted or drifted reviewed sources), 2 cannot decide."""
    try:
        pins = reviewed_pins(root)
        dirty = dirty_sources(root, pins)
        drifted = pin_drift(root, pins)
        verified_at = parse_instant(now, "--now") if now else datetime.now(timezone.utc)
        verified_at = verified_at.replace(microsecond=0)
        commit = run_git(root, "rev-parse", "HEAD").strip()
        toolchain = (Path(root) / "proofs" / "lean-toolchain").read_text(encoding="utf-8").strip()
        targets = proof_targets(root)
    except (RuntimeError, OSError) as err:
        print("kernel-proof: cannot refresh the receipt: %s" % err, file=sys.stderr)
        return 2
    except ReceiptError as err:
        print("kernel-proof: cannot refresh the receipt: %s" % err, file=sys.stderr)
        return 2
    if dirty:
        print("kernel-proof: refresh refused: uncommitted changes to %s — commit the reviewed "
              "sources first." % ", ".join(dirty), file=sys.stderr)
        return 1
    if drifted:
        print("kernel-proof: refresh refused: %s drifted from the reviewed digests in %s — review "
              "the Lean model and update the pins before refreshing the receipt."
              % (", ".join(drifted), PINS), file=sys.stderr)
        return 1
    doc = {
        "schema": SCHEMA,
        "verified_at": fmt_instant(verified_at),
        "commit": commit,
        "toolchain": toolchain,
        "proofs": targets,
    }
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print("kernel-proof: receipt %s refreshed: verified_at=%s commit=%s toolchain=%s"
          % (receipt_rel(receipt, root), doc["verified_at"], commit[:12], toolchain))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="is the Lean kernel-proof receipt current?")
    parser.add_argument("command", nargs="?", choices=("check", "refresh"),
                        help="check the receipt against the merged history, or write it")
    parser.add_argument("--pull-request", action="store_true",
                        help="count the pull request GitHub builds (HEAD is its merge commit)")
    parser.add_argument("--receipt", help="the receipt (default receipts/kernel-proof.json under --root)")
    parser.add_argument("--root", default=str(ROOT), help="the checkout to read")
    parser.add_argument("--github-output", help="append fresh=<verdict> to this file")
    parser.add_argument("--now", help="refresh only: the verified_at to write (ISO 8601, default now)")
    args = parser.parse_args(argv)
    if args.command is None:
        parser.error("a command is required: check or refresh")
    root = Path(args.root)
    receipt = Path(args.receipt) if args.receipt else root / RECEIPT_REL
    if args.command == "refresh":
        return refresh(root, receipt, args.now)
    return check(root, receipt, args.pull_request, args.github_output)


if __name__ == "__main__":
    sys.exit(main())
