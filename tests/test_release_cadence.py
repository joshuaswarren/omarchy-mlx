"""Run the workflow's Bash against local Git history and recorded GitHub API shapes."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/release-cadence-check.yml"
STEP = yaml.safe_load(WORKFLOW.read_text())["jobs"]["check"]["steps"][-1]["run"]
STABLE = {"tag_name": "v0.7.53", "published_at": "2026-11-24T00:36:38Z", "draft": False, "prerelease": False}
KIT = dict(STABLE, tag_name="m3-7-j613-capture-kit", published_at="2026-11-24T20:46:02Z")
ISSUE = {
    "number": 42,
    "user": {"login": "github-actions[bot]"},
    "title": "Release cadence: main is ahead of the latest release",
}
UNRELATED = [
    dict(ISSUE, number=1, pull_request={}),
    dict(ISSUE, number=2, user={"login": "alice"}),
    dict(ISSUE, number=3, title="Other"),
]
TAG_TIME = 1_795_478_400  # 2026-11-24 00:00 UTC, before publication
FIVE_DAYS = 5 * 86400

# Only API writes reach stdout. Emit a separate JSON array for each page, like gh.
FIXTURE = r'''
date() {
  if [[ $1 == +%s ]]; then echo "$NOW"; else command date "$@"; fi
}
gh() {
  case "$*" in
    *--method*) echo "$*" ;;
    */releases\?*) echo "$RELEASES"; if [[ $* == *--paginate* ]]; then echo "$PAGE2"; fi ;;
    */issues\?*) echo "$ISSUES"; return "$ISSUE_EXIT" ;;
    *) echo "Unexpected gh call: $*" >&2; return 1 ;;
  esac
}
'''


def check(tmp_path, *, releases=(STABLE,), page2=(), age=FIVE_DAYS, commits=0, issues=(), issue_exit=0):
    env = {
        "PATH": os.environ["PATH"],
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_COMMITTER_DATE": f"@{TAG_TIME} +0000",
        "GITHUB_REPOSITORY": "owner/repo",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_RUN_ID": "1",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "NOW": str(TAG_TIME + age),
        "RELEASES": json.dumps(releases),
        "PAGE2": json.dumps(page2),
        "ISSUES": json.dumps(issues),
        "ISSUE_EXIT": str(issue_exit),
    }

    def git(*args):
        subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
                       cwd=tmp_path, env=env, check=True)

    git("init", "-q", "-b", "main")
    git("commit", "-qm", "release", "--allow-empty")
    git("tag", STABLE["tag_name"])
    for _ in range(commits):
        git("commit", "-qm", "change", "--allow-empty")
    git("tag", KIT["tag_name"])
    return subprocess.run(
        ["bash", "-c", FIXTURE + STEP], cwd=tmp_path, env=env, text=True, capture_output=True, check=False
    )


def test_newest_published_version_across_pages_ignores_full_kit_release(tmp_path):
    older = dict(STABLE, tag_name="v0.7.52", published_at="2026-11-23T21:18:47Z")
    result = check(
        tmp_path,
        releases=[KIT, older, dict(KIT, tag_name="v0.7.54", draft=True)],
        page2=[STABLE, dict(KIT, tag_name="v0.7.55", prerelease=True), dict(KIT, tag_name="vendor")],
        commits=26,
        issues=UNRELATED,
    )
    assert result.returncode == 0, result.stderr
    assert "Latest stable tag: v0.7.53 " in (tmp_path / "summary").read_text()
    assert result.stdout.startswith("api --method POST repos/owner/repo/issues ")
    assert "Main has 26 commits" in result.stdout
    assert "/compare/v0.7.53...main" in result.stdout


@pytest.mark.parametrize("releases", [[], [KIT], [dict(STABLE, tag_name="v0.7.99")]])
def test_no_version_release_or_missing_local_tag_fails_without_writing(tmp_path, releases):
    result = check(tmp_path, releases=releases, issues=[ISSUE])
    assert result.returncode != 0
    assert "No published stable version release" in result.stderr or "tag was not fetched" in result.stderr
    assert not result.stdout


def test_failed_issue_lookup_cannot_create_a_duplicate(tmp_path):
    result = check(tmp_path, age=FIVE_DAYS + 1, issue_exit=1)
    assert result.returncode != 0
    assert not result.stdout


def test_overdue_by_age_updates_only_the_bot_issue(tmp_path):
    result = check(tmp_path, age=FIVE_DAYS + 1, issues=[*UNRELATED, ISSUE])
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("api --method PATCH repos/owner/repo/issues/42 --raw-field body=")


def test_at_both_limits_closes_only_the_bot_issue(tmp_path):
    result = check(tmp_path, commits=25, issues=[*UNRELATED, ISSUE])
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "api --method PATCH repos/owner/repo/issues/42 --raw-field state=closed --silent"


def test_healthy_without_bot_issue_does_not_write(tmp_path):
    result = check(tmp_path, issues=UNRELATED)
    assert result.returncode == 0, result.stderr
    assert not result.stdout
