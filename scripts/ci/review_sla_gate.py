#!/usr/bin/env python3
"""review_sla_gate: fail pull requests left unreviewed past the review SLA.

Evaluates a pull request (or sweeps all open pull requests) against a review SLA
window (default 24 hours). A PR passes when it is a draft, still within the SLA
window, or has a qualifying review on its current head commit; it fails with a
clear SLA-breach message when left unreviewed past the SLA window.

Qualifying reviews:
  - A formal non-bot GitHub review (APPROVED or CHANGES_REQUESTED), or a
    COMMENTED review from a non-author OWNER/MEMBER/COLLABORATOR, whose
    commit_id matches the current head SHA.
  - A maintainer (OWNER/MEMBER/COLLABORATOR, non-bot) verdict comment matching
    `GREEN on <sha>`, `CHANGES on <sha>`, or `VERDICT: GREEN|CHANGES ... <sha>`
    whose SHA prefix matches the current head SHA.

Automated bot reviews (e.g. kilo-code-bot), outsider comments, PENDING/DISMISSED
reviews, plain non-verdict comments, and commits pushed to a never-reviewed PR
do not clear or reset the review SLA clock.

Usage:
  review_sla_gate.py check-pr --repo OWNER/REPO --pr N [--sla-hours 24]
  review_sla_gate.py sweep    --repo OWNER/REPO [--sla-hours 24] [--publish-status]
  review_sla_gate.py check-fixture PATH [--sla-hours 24] [--now ISO]
  review_sla_gate.py negative-control

Exit codes: 0 pass, 1 review SLA breached (or negative-control failure), 2 error.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_SLA_HOURS = 24.0
STATUS_CONTEXT = "review-sla"
API_BASE = "https://api.github.com"
HTTP_TIMEOUT_S = 20.0
MAX_PAGES = 20
MAX_STATUS_DESC = 140

_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}/[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"')
# Matches verdict.sh / repo_pr_sla.py comment format: "GREEN on <sha>",
# "CHANGES on <sha>", or "VERDICT: CHANGES (lane, head <sha>)".
_VERDICT_RE = re.compile(r"\W*(?:VERDICT:\s*)?(?:GREEN|CHANGES)\b[^\n]*?\b([0-9a-f]{7,40})\b")
_REVIEWER_ROLES = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
_FORMAL_REVIEW_STATES = frozenset({"APPROVED", "CHANGES_REQUESTED"})


@dataclass(frozen=True)
class ReviewRecord:
    at: float
    kind: str
    reviewer: str
    commit_sha: str | None


@dataclass(frozen=True)
class SlaOutcome:
    number: int
    title: str
    url: str
    head_sha: str
    status: str  # "draft" | "reviewed" | "within_sla" | "breached"
    passed: bool
    sla_hours: float
    elapsed_hours: float
    overdue_hours: float
    wait_since: str
    reviewed_at: str | None
    reviewer: str | None
    review_kind: str | None
    message: str


def _parse_iso_epoch(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _format_iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _format_sla(hours: float) -> str:
    return f"{int(hours)}h" if hours.is_integer() else f"{hours:.1f}h"


def _validate_sla_hours(raw: Any) -> float:
    if isinstance(raw, bool):
        raise ValueError("sla_hours must be a positive number")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid sla_hours {raw!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"sla_hours must be positive and finite, got {raw!r}")
    return val


def _validate_repo(repo: str) -> str:
    cleaned = repo.strip()
    if not _REPO_RE.fullmatch(cleaned):
        raise ValueError(f"invalid repository slug: {repo!r}")
    return cleaned


def _user_info(item: dict[str, Any]) -> tuple[str, str]:
    user = item.get("user") if isinstance(item.get("user"), dict) else item.get("author")
    if not isinstance(user, dict):
        return "", ""
    login = str(user.get("login") or "").strip()
    user_type = str(user.get("type") or "").strip()
    return login, user_type


def _is_bot(login: str, user_type: str) -> bool:
    low = login.lower()
    return user_type.lower() == "bot" or low.endswith("[bot]") or low.endswith("-bot")


def _association(item: dict[str, Any]) -> str:
    return str(item.get("author_association") or item.get("authorAssociation") or "").strip().upper()


def _sha_matches(head_sha: str, candidate: str | None) -> bool:
    if not head_sha or not candidate:
        return False
    h = head_sha.strip().lower()
    c = candidate.strip().lower()
    if len(h) < 7 or len(c) < 7:
        return False
    return h.startswith(c) or c.startswith(h)


def _extract_head_sha(pr: dict[str, Any]) -> str:
    head = pr.get("head")
    if isinstance(head, dict) and isinstance(head.get("sha"), str):
        return head["sha"].strip()
    oid = pr.get("headRefOid")
    return oid.strip() if isinstance(oid, str) else ""


def _collect_qualifying_reviews(
    pr_author: str,
    reviews: list[dict[str, Any]],
    comments: list[dict[str, Any]],
) -> list[ReviewRecord]:
    found: list[ReviewRecord] = []
    author_low = pr_author.lower()

    for item in reviews:
        if not isinstance(item, dict):
            continue
        state = str(item.get("state") or "").strip().upper()
        if state in ("", "PENDING", "DISMISSED"):
            continue
        ts = _parse_iso_epoch(item.get("submitted_at") or item.get("submittedAt"))
        if ts is None:
            continue
        login, user_type = _user_info(item)
        if _is_bot(login, user_type):
            continue
        assoc = _association(item)
        body = str(item.get("body") or "")
        commit_obj = item.get("commit")
        commit_id = item.get("commit_id") or (commit_obj.get("oid") if isinstance(commit_obj, dict) else None)
        commit_sha = commit_id.strip() if isinstance(commit_id, str) and commit_id.strip() else None

        verdict_match = _VERDICT_RE.match(body) if assoc in _REVIEWER_ROLES else None
        if verdict_match is not None:
            found.append(ReviewRecord(at=ts, kind="verdict", reviewer=login or "reviewer", commit_sha=verdict_match.group(1)))
            continue
        if state in _FORMAL_REVIEW_STATES:
            found.append(ReviewRecord(at=ts, kind=state, reviewer=login or "reviewer", commit_sha=commit_sha))
            continue
        if state == "COMMENTED" and login.lower() != author_low and assoc in _REVIEWER_ROLES:
            found.append(ReviewRecord(at=ts, kind="COMMENTED", reviewer=login or "reviewer", commit_sha=commit_sha))

    for item in comments:
        if not isinstance(item, dict):
            continue
        if _association(item) not in _REVIEWER_ROLES:
            continue
        login, user_type = _user_info(item)
        if _is_bot(login, user_type):
            continue
        ts = _parse_iso_epoch(item.get("created_at") or item.get("createdAt"))
        if ts is None:
            continue
        match = _VERDICT_RE.match(str(item.get("body") or ""))
        if match is not None:
            found.append(ReviewRecord(at=ts, kind="verdict", reviewer=login or "reviewer", commit_sha=match.group(1)))

    found.sort(key=lambda rec: rec.at)
    return found


def _ready_timestamp(created_at: float, events: list[dict[str, Any]]) -> float:
    ready_at = created_at
    for ev in events:
        if not isinstance(ev, dict) or ev.get("event") != "ready_for_review":
            continue
        ts = _parse_iso_epoch(ev.get("created_at") or ev.get("createdAt"))
        if ts is not None and ts > ready_at:
            ready_at = ts
    return ready_at


def evaluate_pr(
    pr: dict[str, Any],
    reviews: list[dict[str, Any]],
    comments: list[dict[str, Any]],
    events: list[dict[str, Any]],
    *,
    sla_hours: float = DEFAULT_SLA_HOURS,
    now: float | None = None,
    head_commit_at: str | None = None,
) -> SlaOutcome:
    """Pure review-SLA evaluation for one pull request."""
    sla = _validate_sla_hours(sla_hours)
    if not isinstance(pr, dict):
        raise ValueError("pr must be a JSON object")
    number = pr.get("number")
    if not isinstance(number, int) or isinstance(number, bool) or number <= 0:
        raise ValueError(f"invalid PR number: {number!r}")

    created_at = _parse_iso_epoch(pr.get("created_at") or pr.get("createdAt"))
    if created_at is None:
        raise ValueError(f"PR #{number} is missing a valid created_at timestamp")

    now_ts = time.time() if now is None else float(now)
    title = str(pr.get("title") or f"PR #{number}").strip()
    url = str(pr.get("html_url") or pr.get("url") or "").strip()
    head_sha = _extract_head_sha(pr)
    short_sha = head_sha[:12] if head_sha else "unknown"
    is_draft = pr.get("draft") is True or pr.get("isDraft") is True
    sla_label = _format_sla(sla)

    if is_draft:
        return SlaOutcome(
            number=number,
            title=title,
            url=url,
            head_sha=head_sha,
            status="draft",
            passed=True,
            sla_hours=sla,
            elapsed_hours=0.0,
            overdue_hours=0.0,
            wait_since=_format_iso(created_at),
            reviewed_at=None,
            reviewer=None,
            review_kind=None,
            message=f"PASS: PR #{number} is a draft; review SLA ({sla_label}) applies once ready for review.",
        )

    ready_at = _ready_timestamp(created_at, events)
    head_ts = _parse_iso_epoch(head_commit_at)
    pr_author, _ = _user_info(pr)
    qualifying = _collect_qualifying_reviews(pr_author, reviews, comments)

    def _covers_head(rec: ReviewRecord) -> bool:
        if _sha_matches(head_sha, rec.commit_sha):
            return True
        if rec.commit_sha is None and rec.kind in _FORMAL_REVIEW_STATES:
            return head_ts is None or rec.at >= head_ts
        return False

    head_reviews = [rec for rec in qualifying if _covers_head(rec)]
    decision = str(pr.get("review_decision") or pr.get("reviewDecision") or "").strip().upper()
    if head_reviews or decision == "APPROVED":
        first = head_reviews[0] if head_reviews else ReviewRecord(at=now_ts, kind="APPROVED", reviewer="reviewer", commit_sha=head_sha)
        prior = [rec.at for rec in qualifying if rec.at < first.at and not _covers_head(rec)]
        if prior:
            eff_head = min(head_ts, first.at) if head_ts is not None else max(prior)
            wait_since = max(ready_at, max(prior), eff_head)
        else:
            wait_since = ready_at
        wait_h = max(0.0, (first.at - wait_since) / 3600.0)
        if wait_h <= sla:
            detail = f"in {wait_h:.1f}h (within {sla_label} review SLA)"
        else:
            detail = f"after {wait_h:.1f}h (SLA {sla_label} resolved by review)"
        return SlaOutcome(
            number=number,
            title=title,
            url=url,
            head_sha=head_sha,
            status="reviewed",
            passed=True,
            sla_hours=sla,
            elapsed_hours=round(wait_h, 3),
            overdue_hours=0.0,
            wait_since=_format_iso(wait_since),
            reviewed_at=_format_iso(first.at),
            reviewer=first.reviewer,
            review_kind=first.kind,
            message=f"PASS: PR #{number} reviewed on head {short_sha} by {first.reviewer} ({first.kind}) {detail}.",
        )

    if qualifying:
        last_review_at = qualifying[-1].at
        eff_head = min(head_ts, now_ts) if head_ts is not None else last_review_at
        wait_since = max(ready_at, last_review_at, eff_head)
    else:
        wait_since = ready_at

    elapsed_h = max(0.0, (now_ts - wait_since) / 3600.0)
    if elapsed_h > sla:
        overdue_h = elapsed_h - sla
        msg = (
            f"FAIL: Review SLA breached on PR #{number} (head {short_sha}): "
            f"unreviewed for {elapsed_h:.1f}h ({elapsed_h / 24.0:.2f}d), "
            f"{overdue_h:.1f}h ({overdue_h / 24.0:.2f}d) overdue past the {sla_label} review SLA "
            f"(waiting since {_format_iso(wait_since)}). "
            f"Submit a GitHub review or verdict comment (GREEN/CHANGES on {short_sha}) to satisfy the SLA."
        )
        return SlaOutcome(
            number=number,
            title=title,
            url=url,
            head_sha=head_sha,
            status="breached",
            passed=False,
            sla_hours=sla,
            elapsed_hours=round(elapsed_h, 3),
            overdue_hours=round(overdue_h, 3),
            wait_since=_format_iso(wait_since),
            reviewed_at=None,
            reviewer=None,
            review_kind=None,
            message=msg,
        )

    remaining_h = sla - elapsed_h
    return SlaOutcome(
        number=number,
        title=title,
        url=url,
        head_sha=head_sha,
        status="within_sla",
        passed=True,
        sla_hours=sla,
        elapsed_hours=round(elapsed_h, 3),
        overdue_hours=0.0,
        wait_since=_format_iso(wait_since),
        reviewed_at=None,
        reviewer=None,
        review_kind=None,
        message=(
            f"PASS: PR #{number} (head {short_sha}) unreviewed for {elapsed_h:.1f}h, "
            f"within {sla_label} review SLA ({remaining_h:.1f}h remaining)."
        ),
    )


def status_description(outcome: SlaOutcome) -> str:
    sla_label = _format_sla(outcome.sla_hours)
    if outcome.status == "breached":
        desc = (
            f"Review SLA breached: unreviewed {outcome.elapsed_hours:.1f}h "
            f"({outcome.overdue_hours:.1f}h / {outcome.overdue_hours / 24.0:.2f}d overdue, SLA {sla_label})"
        )
    elif outcome.status == "reviewed":
        desc = f"Review SLA met: reviewed on {outcome.head_sha[:12]} ({outcome.review_kind})"
    elif outcome.status == "draft":
        desc = f"Draft PR: review SLA ({sla_label}) starts when marked ready"
    else:
        rem = max(0.0, outcome.sla_hours - outcome.elapsed_hours)
        desc = f"Within {sla_label} review SLA ({outcome.elapsed_hours:.1f}h elapsed, {rem:.1f}h left)"
    return desc[:MAX_STATUS_DESC]


class GitHubApiError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class GitHubClient:
    def __init__(self, token: str | None = None, api_base: str = API_BASE):
        self.token = (token or "").strip()
        self.api_base = api_base.rstrip("/")

    def _request(self, method: str, url: str, payload: dict[str, Any] | None = None) -> tuple[Any, dict[str, str]]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "omarchy-mlx-review-sla-gate",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
                raw = resp.read().decode("utf-8")
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                return (json.loads(raw) if raw else None), hdrs
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise GitHubApiError(exc.code, f"GitHub API {method} {url} -> HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise GitHubApiError(0, f"GitHub API {method} {url} failed: {exc.reason}") from exc

    def get_json(self, path: str) -> Any:
        data, _ = self._request("GET", f"{self.api_base}{path}")
        return data

    def get_paginated(self, path: str) -> list[dict[str, Any]]:
        sep = "&" if "?" in path else "?"
        url: str | None = f"{self.api_base}{path}{sep}per_page=100"
        rows: list[dict[str, Any]] = []
        for _ in range(MAX_PAGES):
            if not url:
                break
            page, headers = self._request("GET", url)
            if not isinstance(page, list):
                break
            rows.extend(item for item in page if isinstance(item, dict))
            match = _NEXT_LINK_RE.search(headers.get("link", ""))
            url = match.group(1) if match else None
        return rows

    def get_commit_statuses(self, repo: str, sha: str) -> list[dict[str, Any]]:
        data = self.get_json(f"/repos/{repo}/commits/{sha}/statuses?per_page=30")
        return [row for row in data if isinstance(row, dict)] if isinstance(data, list) else []

    def post_commit_status(
        self, repo: str, sha: str, *, state: str, description: str, context: str, target_url: str | None = None
    ) -> None:
        payload: dict[str, Any] = {"state": state, "description": description[:MAX_STATUS_DESC], "context": context}
        if target_url:
            payload["target_url"] = target_url
        self._request("POST", f"/repos/{repo}/statuses/{sha}", payload=payload)


def fetch_and_evaluate_pr(
    client: GitHubClient,
    repo: str,
    pr_or_number: int | dict[str, Any],
    *,
    sla_hours: float,
    now: float | None = None,
) -> SlaOutcome:
    pr = client.get_json(f"/repos/{repo}/pulls/{pr_or_number}") if isinstance(pr_or_number, int) else pr_or_number
    if pr.get("draft") is True or pr.get("isDraft") is True:
        return evaluate_pr(pr, [], [], [], sla_hours=sla_hours, now=now)
    number = pr["number"]
    reviews = client.get_paginated(f"/repos/{repo}/pulls/{number}/reviews")
    comments = client.get_paginated(f"/repos/{repo}/issues/{number}/comments")
    events = client.get_paginated(f"/repos/{repo}/issues/{number}/events")

    head_sha = _extract_head_sha(pr)
    pr_author, _ = _user_info(pr)
    qualifying = _collect_qualifying_reviews(pr_author, reviews, comments)
    head_commit_at = None
    # Fetch commit timestamp only when a prior review exists for an older SHA so
    # re-review timing uses the new head's commit time without an extra API call on the common path.
    if head_sha and qualifying and not any(_sha_matches(head_sha, rec.commit_sha) for rec in qualifying):
        commit = client.get_json(f"/repos/{repo}/commits/{head_sha}")
        if isinstance(commit, dict):
            cinfo = commit.get("commit") if isinstance(commit.get("commit"), dict) else {}
            committer = cinfo.get("committer") if isinstance(cinfo.get("committer"), dict) else {}
            author = cinfo.get("author") if isinstance(cinfo.get("author"), dict) else {}
            head_commit_at = committer.get("date") or author.get("date")

    return evaluate_pr(
        pr, reviews, comments, events, sla_hours=sla_hours, now=now, head_commit_at=head_commit_at
    )


def publish_outcome_status(
    client: GitHubClient,
    repo: str,
    outcome: SlaOutcome,
    *,
    target_url: str | None = None,
) -> bool:
    """Publish idempotent commit status for `STATUS_CONTEXT`; returns True if posted."""
    if not outcome.head_sha:
        return False
    desired_state = "success" if outcome.passed else "failure"
    desc = status_description(outcome)
    try:
        existing = client.get_commit_statuses(repo, outcome.head_sha)
        latest = next((row for row in existing if row.get("context") == STATUS_CONTEXT), None)
        if latest and latest.get("state") == desired_state:
            if desired_state == "success" or latest.get("description") == desc:
                return False
        client.post_commit_status(
            repo,
            outcome.head_sha,
            state=desired_state,
            description=desc,
            context=STATUS_CONTEXT,
            target_url=target_url,
        )
        return True
    except GitHubApiError as exc:
        if exc.status == 403:
            print(f"review-sla: warning: cannot publish commit status on {outcome.head_sha[:12]} (HTTP 403)", file=sys.stderr)
            return False
        raise


def _append_summary(path: str | None, markdown: str) -> None:
    if not path:
        return
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(markdown.rstrip() + "\n")


def run_negative_control() -> int:
    """Verify planted breached PRs fail and compliant PRs pass through evaluate_pr."""
    t0 = 1_798_500_000.0
    head = "abcdef1234567890abcdef1234567890abcdef12"
    old = "0123456789abcdef0123456789abcdef01234567"

    def ts(hours: float) -> str:
        return _format_iso(t0 + hours * 3600.0)

    def pr_doc(num: int, *, draft: bool = False) -> dict[str, Any]:
        return {
            "number": num,
            "title": f"Planted PR #{num}",
            "html_url": f"https://github.com/joshuaswarren/omarchy-mlx/pull/{num}",
            "draft": draft,
            "created_at": ts(0.0),
            "user": {"login": "joshuaswarren", "type": "User"},
            "head": {"sha": head},
        }

    cases = [
        (
            "unreviewed-past-sla",
            False,
            "breached",
            evaluate_pr(pr_doc(1), [], [], [], sla_hours=24.0, now=t0 + 30 * 3600.0),
        ),
        (
            "reviewed-within-sla-verdict",
            True,
            "reviewed",
            evaluate_pr(
                pr_doc(2),
                [],
                [{"body": f"GREEN on {head}", "created_at": ts(4.0), "author_association": "OWNER", "user": {"login": "joshuaswarren", "type": "User"}}],
                [],
                sla_hours=24.0,
                now=t0 + 30 * 3600.0,
            ),
        ),
        (
            "reviewed-within-sla-github-approval",
            True,
            "reviewed",
            evaluate_pr(
                pr_doc(3),
                [{"state": "APPROVED", "submitted_at": ts(5.0), "commit_id": head, "author_association": "COLLABORATOR", "user": {"login": "alice", "type": "User"}}],
                [],
                [],
                sla_hours=24.0,
                now=t0 + 30 * 3600.0,
            ),
        ),
        (
            "bot-only-review-past-sla",
            False,
            "breached",
            evaluate_pr(
                pr_doc(4),
                [{"state": "COMMENTED", "submitted_at": ts(0.1), "commit_id": head, "author_association": "NONE", "user": {"login": "kilo-code-bot", "type": "Bot"}}],
                [],
                [],
                sla_hours=24.0,
                now=t0 + 30 * 3600.0,
            ),
        ),
        (
            "outsider-verdict-past-sla",
            False,
            "breached",
            evaluate_pr(
                pr_doc(5),
                [],
                [{"body": f"GREEN on {head}", "created_at": ts(1.0), "author_association": "NONE", "user": {"login": "stranger", "type": "User"}}],
                [],
                sla_hours=24.0,
                now=t0 + 30 * 3600.0,
            ),
        ),
        (
            "stale-commit-review-new-head-past-sla",
            False,
            "breached",
            evaluate_pr(
                pr_doc(6),
                [],
                [{"body": f"CHANGES on {old}", "created_at": ts(2.0), "author_association": "OWNER", "user": {"login": "joshuaswarren", "type": "User"}}],
                [],
                head_commit_at=ts(4.0),
                sla_hours=24.0,
                now=t0 + 30 * 3600.0,
            ),
        ),
        (
            "draft-pr-past-sla",
            True,
            "draft",
            evaluate_pr(pr_doc(7, draft=True), [], [], [], sla_hours=24.0, now=t0 + 72 * 3600.0),
        ),
        (
            "unreviewed-within-sla",
            True,
            "within_sla",
            evaluate_pr(pr_doc(8), [], [], [], sla_hours=24.0, now=t0 + 6 * 3600.0),
        ),
    ]

    failures = []
    for name, want_passed, want_status, outcome in cases:
        if outcome.passed != want_passed or outcome.status != want_status:
            failures.append(f"{name}: expected passed={want_passed} status={want_status}, got {outcome.passed}/{outcome.status}")
        elif not want_passed and "SLA breached" not in outcome.message:
            failures.append(f"{name}: breach message missing 'SLA breached': {outcome.message}")

    if failures:
        for line in failures:
            print(f"negative-control FAIL: {line}", file=sys.stderr)
        return 1
    print(f"negative-control: OK ({len(cases)} planted cases verified)")
    return 0


def _resolve_now(raw: str | None) -> float | None:
    if raw is None:
        return None
    ts = _parse_iso_epoch(raw)
    if ts is None:
        raise ValueError(f"invalid --now timestamp: {raw!r}")
    return ts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PR review SLA CI gate")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pr = sub.add_parser("check-pr", help="Check review SLA for a single GitHub PR")
    p_pr.add_argument("--repo", required=True, help="owner/repo")
    p_pr.add_argument("--pr", required=True, type=int, help="PR number")
    p_pr.add_argument("--sla-hours", type=float, default=DEFAULT_SLA_HOURS)
    p_pr.add_argument("--now", default=None, help="Override UTC ISO timestamp")
    p_pr.add_argument("--publish-status", action="store_true", help="Publish commit status on PR head SHA")
    p_pr.add_argument("--target-url", default=None, help="Workflow run URL for commit status")
    p_pr.add_argument("--summary-file", default=None, help="Append markdown summary to file")
    p_pr.add_argument("--no-fail-exit", action="store_true", help="Exit 0 even when breached (for event status sync)")
    p_pr.add_argument("--json", action="store_true", help="Output JSON")

    p_sweep = sub.add_parser("sweep", help="Evaluate all open PRs in a repository")
    p_sweep.add_argument("--repo", required=True, help="owner/repo")
    p_sweep.add_argument("--sla-hours", type=float, default=DEFAULT_SLA_HOURS)
    p_sweep.add_argument("--now", default=None, help="Override UTC ISO timestamp")
    p_sweep.add_argument("--publish-status", action="store_true", help="Publish commit status on each open PR head SHA")
    p_sweep.add_argument("--target-url", default=None, help="Workflow run URL for commit status")
    p_sweep.add_argument("--summary-file", default=None, help="Append markdown summary to file")
    p_sweep.add_argument("--fail-on-breach", action="store_true", help="Exit 1 if any open PR breached review SLA")
    p_sweep.add_argument("--json", action="store_true", help="Output JSON")

    p_fix = sub.add_parser("check-fixture", help="Evaluate an offline JSON fixture")
    p_fix.add_argument("path", help="Path to JSON fixture with pr, reviews, comments, events")
    p_fix.add_argument("--sla-hours", type=float, default=DEFAULT_SLA_HOURS)
    p_fix.add_argument("--now", default=None, help="Override UTC ISO timestamp")
    p_fix.add_argument("--json", action="store_true", help="Output JSON")

    sub.add_parser("negative-control", help="Run planted SLA pass/fail controls offline")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.cmd == "negative-control":
            return run_negative_control()

        sla_hours = _validate_sla_hours(args.sla_hours)
        now = _resolve_now(args.now)

        if args.cmd == "check-fixture":
            doc = json.loads(Path(args.path).read_text(encoding="utf-8"))
            outcome = evaluate_pr(
                doc["pr"],
                doc.get("reviews", []),
                doc.get("comments", []),
                doc.get("events", []),
                sla_hours=sla_hours,
                now=now,
                head_commit_at=doc.get("head_commit_at"),
            )
            if args.json:
                print(json.dumps(asdict(outcome), indent=2, sort_keys=True))
            else:
                print(outcome.message)
            return 0 if outcome.passed else 1

        repo = _validate_repo(args.repo)
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        client = GitHubClient(token=token)

        if args.cmd == "check-pr":
            if args.pr <= 0:
                raise ValueError("--pr must be a positive integer")
            outcome = fetch_and_evaluate_pr(client, repo, args.pr, sla_hours=sla_hours, now=now)
            if args.publish_status:
                publish_outcome_status(client, repo, outcome, target_url=args.target_url)
            _append_summary(args.summary_file, f"### Review SLA\n\n- {outcome.message}\n")
            if args.json:
                print(json.dumps(asdict(outcome), indent=2, sort_keys=True))
            else:
                print(outcome.message)
            if outcome.passed or args.no_fail_exit:
                return 0
            return 1

        if args.cmd == "sweep":
            open_prs = client.get_paginated(f"/repos/{repo}/pulls?state=open")
            outcomes = [
                fetch_and_evaluate_pr(client, repo, pr, sla_hours=sla_hours, now=now)
                for pr in open_prs
            ]
            if args.publish_status:
                for outcome in outcomes:
                    publish_outcome_status(client, repo, outcome, target_url=args.target_url)
            breached = [o for o in outcomes if not o.passed]
            summary_lines = [
                f"### Review SLA sweep ({_format_sla(sla_hours)} SLA)",
                "",
                f"Checked {len(outcomes)} open PR(s): {len(breached)} breached, {len(outcomes) - len(breached)} compliant.",
                "",
            ]
            for outcome in sorted(outcomes, key=lambda o: (o.passed, -o.overdue_hours, o.number)):
                summary_lines.append(f"- {outcome.message}")
            _append_summary(args.summary_file, "\n".join(summary_lines) + "\n")
            if args.json:
                print(json.dumps([asdict(o) for o in outcomes], indent=2, sort_keys=True))
            else:
                print("\n".join(summary_lines[2:]))
            return 1 if (args.fail_on_breach and breached) else 0

    except (ValueError, KeyError, OSError, json.JSONDecodeError, GitHubApiError) as exc:
        print(f"review-sla: error: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
