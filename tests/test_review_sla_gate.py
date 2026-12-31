"""Tests for the PR review SLA CI gate and its GitHub Actions workflow."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

try:
    import yaml
except ImportError:  # bare runner without requirements-dev.txt
    yaml = None

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "ci" / "review_sla_gate.py"
WORKFLOW = ROOT / ".github" / "workflows" / "review-sla.yml"

sys.path.insert(0, str(ROOT / "scripts" / "ci"))
import review_sla_gate as gate  # noqa: E402

T0 = datetime(2026, 12, 29, 0, 0, 0, tzinfo=timezone.utc).timestamp()
HEAD_SHA = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
OLD_SHA = "1111111222222233333334444444555555556666"


def iso(offset_hours: float) -> str:
    return datetime.fromtimestamp(T0 + offset_hours * 3600.0, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def make_pr(
    *,
    number: int = 4200,
    created_h: float = 0.0,
    head_sha: str = HEAD_SHA,
    draft: bool = False,
    author: str = "joshuaswarren",
    review_decision: str = "",
) -> dict:
    return {
        "number": number,
        "title": f"Test PR #{number}",
        "html_url": f"https://github.com/joshuaswarren/omarchy-mlx/pull/{number}",
        "draft": draft,
        "created_at": iso(created_h),
        "user": {"login": author, "type": "User"},
        "head": {"sha": head_sha},
        "review_decision": review_decision,
    }


def make_review(
    *,
    state: str = "APPROVED",
    at_h: float = 4.0,
    commit_id: str | None = HEAD_SHA,
    login: str = "reviewer1",
    user_type: str = "User",
    association: str = "COLLABORATOR",
    body: str = "",
) -> dict:
    return {
        "state": state,
        "submitted_at": iso(at_h),
        "commit_id": commit_id,
        "body": body,
        "user": {"login": login, "type": user_type},
        "author_association": association,
    }


def make_comment(
    *,
    body: str,
    at_h: float = 4.0,
    login: str = "joshuaswarren",
    user_type: str = "User",
    association: str = "OWNER",
) -> dict:
    return {
        "body": body,
        "created_at": iso(at_h),
        "user": {"login": login, "type": user_type},
        "author_association": association,
    }


class ReviewSlaEvaluationTests(unittest.TestCase):
    def test_unreviewed_past_sla_fails_with_clear_message(self):
        outcome = gate.evaluate_pr(
            make_pr(number=3100, created_h=0.0),
            reviews=[],
            comments=[],
            events=[],
            sla_hours=24.0,
            now=T0 + 30.0 * 3600.0,
        )
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.status, "breached")
        self.assertAlmostEqual(outcome.elapsed_hours, 30.0, places=3)
        self.assertAlmostEqual(outcome.overdue_hours, 6.0, places=3)
        self.assertIn("SLA breached", outcome.message)
        self.assertIn("#3100", outcome.message)
        self.assertIn("30.0h", outcome.message)
        self.assertIn("6.0h", outcome.message)
        self.assertIn("24h", outcome.message)

    def test_unreviewed_at_exact_sla_boundary_passes_and_one_second_past_fails(self):
        at_limit = gate.evaluate_pr(
            make_pr(created_h=0.0),
            reviews=[],
            comments=[],
            events=[],
            sla_hours=24.0,
            now=T0 + 24.0 * 3600.0,
        )
        self.assertTrue(at_limit.passed)
        self.assertEqual(at_limit.status, "within_sla")

        past_limit = gate.evaluate_pr(
            make_pr(created_h=0.0),
            reviews=[],
            comments=[],
            events=[],
            sla_hours=24.0,
            now=T0 + 24.0 * 3600.0 + 1.0,
        )
        self.assertFalse(past_limit.passed)
        self.assertEqual(past_limit.status, "breached")

    def test_reviewed_within_sla_via_verdict_comment_passes(self):
        comment = make_comment(
            body=f"GREEN on {HEAD_SHA}\nModel: openai/codex\nLane: w82\n\nLooks clean.",
            at_h=6.0,
        )
        outcome = gate.evaluate_pr(
            make_pr(created_h=0.0),
            reviews=[],
            comments=[comment],
            events=[],
            sla_hours=24.0,
            now=T0 + 36.0 * 3600.0,
        )
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.status, "reviewed")
        self.assertIn("within 24h review SLA", outcome.message)

    def test_reviewed_within_sla_via_changes_verdict_passes(self):
        comment = make_comment(
            body=f"CHANGES on {HEAD_SHA[:10]}\nModel: anthropic/claude\n\nFix edge case.",
            at_h=8.0,
        )
        outcome = gate.evaluate_pr(
            make_pr(created_h=0.0),
            reviews=[],
            comments=[comment],
            events=[],
            sla_hours=24.0,
            now=T0 + 30.0 * 3600.0,
        )
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.status, "reviewed")

    def test_reviewed_within_sla_via_github_approval_passes(self):
        review = make_review(state="APPROVED", at_h=5.0, commit_id=HEAD_SHA)
        outcome = gate.evaluate_pr(
            make_pr(created_h=0.0),
            reviews=[review],
            comments=[],
            events=[],
            sla_hours=24.0,
            now=T0 + 48.0 * 3600.0,
        )
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.status, "reviewed")

    def test_reviewed_after_sla_breach_resolves_and_passes(self):
        comment = make_comment(body=f"GREEN on {HEAD_SHA}", at_h=30.0)
        outcome = gate.evaluate_pr(
            make_pr(created_h=0.0),
            reviews=[],
            comments=[comment],
            events=[],
            sla_hours=24.0,
            now=T0 + 31.0 * 3600.0,
        )
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.status, "reviewed")
        self.assertIn("resolved by review", outcome.message)

    def test_bot_review_does_not_satisfy_sla(self):
        bot_review = make_review(
            state="COMMENTED",
            at_h=0.1,
            login="kilo-code-bot",
            user_type="Bot",
            association="NONE",
        )
        bot_comment = make_comment(
            body=f"GREEN on {HEAD_SHA}",
            at_h=0.2,
            login="kilo-code-bot",
            user_type="Bot",
            association="OWNER",
        )
        outcome = gate.evaluate_pr(
            make_pr(created_h=0.0),
            reviews=[bot_review],
            comments=[bot_comment],
            events=[],
            sla_hours=24.0,
            now=T0 + 30.0 * 3600.0,
        )
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.status, "breached")

    def test_outsider_verdict_and_author_non_verdict_comments_do_not_satisfy_sla(self):
        comments = [
            make_comment(body=f"GREEN on {HEAD_SHA}", at_h=2.0, login="outsider", association="NONE"),
            make_comment(body="Rebased on main, ready for another look.", at_h=28.0),
            make_comment(body="These changes on the parser look fine.", at_h=29.0),
        ]
        self_comment_review = make_review(
            state="COMMENTED",
            at_h=2.0,
            login="joshuaswarren",
            association="OWNER",
            body="",
        )
        dismissed = make_review(state="DISMISSED", at_h=3.0)
        pending = make_review(state="PENDING", at_h=3.0)
        outcome = gate.evaluate_pr(
            make_pr(created_h=0.0),
            reviews=[self_comment_review, dismissed, pending],
            comments=comments,
            events=[],
            sla_hours=24.0,
            now=T0 + 30.0 * 3600.0,
        )
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.status, "breached")

    def test_draft_pr_passes_and_ready_for_review_starts_clock(self):
        draft_outcome = gate.evaluate_pr(
            make_pr(created_h=0.0, draft=True),
            reviews=[],
            comments=[],
            events=[],
            sla_hours=24.0,
            now=T0 + 72.0 * 3600.0,
        )
        self.assertTrue(draft_outcome.passed)
        self.assertEqual(draft_outcome.status, "draft")

        # Opened as draft at 0h, marked ready at 60h -> at 64h only 4h elapsed -> PASS.
        ready_fresh = gate.evaluate_pr(
            make_pr(created_h=0.0, draft=False),
            reviews=[],
            comments=[],
            events=[{"event": "ready_for_review", "created_at": iso(60.0)}],
            sla_hours=24.0,
            now=T0 + 64.0 * 3600.0,
        )
        self.assertTrue(ready_fresh.passed)
        self.assertEqual(ready_fresh.status, "within_sla")
        self.assertAlmostEqual(ready_fresh.elapsed_hours, 4.0, places=3)

        # Marked ready at 60h -> at 90h, 30h elapsed -> BREACHED.
        ready_stale = gate.evaluate_pr(
            make_pr(created_h=0.0, draft=False),
            reviews=[],
            comments=[],
            events=[{"event": "ready_for_review", "created_at": iso(60.0)}],
            sla_hours=24.0,
            now=T0 + 90.0 * 3600.0,
        )
        self.assertFalse(ready_stale.passed)
        self.assertEqual(ready_stale.status, "breached")
        self.assertAlmostEqual(ready_stale.overdue_hours, 6.0, places=3)

    def test_new_commit_after_prior_review_gets_fresh_window_then_breaches(self):
        old_verdict = make_comment(body=f"CHANGES on {OLD_SHA}", at_h=6.0)
        # New head committed at 40h; checked at 44h -> 4h waiting -> PASS.
        fresh_re_review = gate.evaluate_pr(
            make_pr(created_h=0.0, head_sha=HEAD_SHA),
            reviews=[],
            comments=[old_verdict],
            events=[],
            head_commit_at=iso(40.0),
            sla_hours=24.0,
            now=T0 + 44.0 * 3600.0,
        )
        self.assertTrue(fresh_re_review.passed)
        self.assertEqual(fresh_re_review.status, "within_sla")
        self.assertAlmostEqual(fresh_re_review.elapsed_hours, 4.0, places=3)

        # Still unreviewed at 70h -> 30h since 40h -> BREACHED.
        stale_re_review = gate.evaluate_pr(
            make_pr(created_h=0.0, head_sha=HEAD_SHA),
            reviews=[],
            comments=[old_verdict],
            events=[],
            head_commit_at=iso(40.0),
            sla_hours=24.0,
            now=T0 + 70.0 * 3600.0,
        )
        self.assertFalse(stale_re_review.passed)
        self.assertEqual(stale_re_review.status, "breached")
        self.assertAlmostEqual(stale_re_review.overdue_hours, 6.0, places=3)

    def test_pushing_without_any_prior_review_does_not_reset_clock(self):
        # Never reviewed; author pushes a new commit at 23h; checked at 26h -> 26h since created_at -> BREACHED.
        outcome = gate.evaluate_pr(
            make_pr(created_h=0.0, head_sha=HEAD_SHA),
            reviews=[],
            comments=[],
            events=[],
            head_commit_at=iso(23.0),
            sla_hours=24.0,
            now=T0 + 26.0 * 3600.0,
        )
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.status, "breached")
        self.assertAlmostEqual(outcome.elapsed_hours, 26.0, places=3)

    def test_invalid_sla_or_missing_created_at_fails_closed(self):
        with self.assertRaises(ValueError):
            gate.evaluate_pr(make_pr(), [], [], [], sla_hours=0.0, now=T0)
        bad_pr = make_pr()
        bad_pr["created_at"] = ""
        with self.assertRaises(ValueError):
            gate.evaluate_pr(bad_pr, [], [], [], sla_hours=24.0, now=T0)

    def test_publish_status_is_idempotent_and_truncates_description(self):
        outcome = gate.evaluate_pr(
            make_pr(number=999, created_h=0.0),
            reviews=[],
            comments=[],
            events=[],
            sla_hours=24.0,
            now=T0 + 48.0 * 3600.0,
        )
        desc = gate.status_description(outcome)
        self.assertLessEqual(len(desc), 140)
        self.assertIn("SLA breached", desc)

        client = mock.Mock()
        client.get_commit_statuses.return_value = [
            {"context": gate.STATUS_CONTEXT, "state": "failure", "description": desc}
        ]
        posted = gate.publish_outcome_status(
            client, "joshuaswarren/omarchy-mlx", outcome, target_url="https://example.invalid/run/1"
        )
        self.assertFalse(posted)
        client.post_commit_status.assert_not_called()

        client.get_commit_statuses.return_value = []
        posted = gate.publish_outcome_status(
            client, "joshuaswarren/omarchy-mlx", outcome, target_url="https://example.invalid/run/1"
        )
        self.assertTrue(posted)
        client.post_commit_status.assert_called_once()

    def test_fetch_and_evaluate_skips_extra_api_calls_for_draft_pr(self):
        client = mock.Mock()
        outcome = gate.fetch_and_evaluate_pr(
            client,
            "joshuaswarren/omarchy-mlx",
            make_pr(number=888, created_h=0.0, draft=True),
            sla_hours=24.0,
            now=T0 + 72.0 * 3600.0,
        )
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.status, "draft")
        client.get_paginated.assert_not_called()
        client.get_json.assert_not_called()


class ReviewSlaCliAndWorkflowTests(unittest.TestCase):
    def test_negative_control_cli_passes(self):
        proc = subprocess.run(
            [sys.executable, "-P", str(SCRIPT), "negative-control"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("negative-control: OK", proc.stdout)

    def test_check_fixture_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            breached_path = Path(tmp) / "breached.json"
            reviewed_path = Path(tmp) / "reviewed.json"
            breached_path.write_text(
                json.dumps({"pr": make_pr(number=501, created_h=0.0), "reviews": [], "comments": [], "events": []}),
                encoding="utf-8",
            )
            reviewed_path.write_text(
                json.dumps(
                    {
                        "pr": make_pr(number=502, created_h=0.0),
                        "reviews": [],
                        "comments": [make_comment(body=f"GREEN on {HEAD_SHA}", at_h=4.0)],
                        "events": [],
                    }
                ),
                encoding="utf-8",
            )

            fail_run = subprocess.run(
                [sys.executable, "-P", str(SCRIPT), "check-fixture", str(breached_path), "--sla-hours", "24", "--now", iso(30.0)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(fail_run.returncode, 1, fail_run.stdout + fail_run.stderr)
            self.assertIn("SLA breached", fail_run.stdout + fail_run.stderr)

            pass_run = subprocess.run(
                [sys.executable, "-P", str(SCRIPT), "check-fixture", str(reviewed_path), "--sla-hours", "24", "--now", iso(30.0)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(pass_run.returncode, 0, pass_run.stdout + pass_run.stderr)
            self.assertIn("PASS:", pass_run.stdout)

    def test_workflow_structure_and_security_contract(self):
        raw = WORKFLOW.read_text(encoding="utf-8")
        # Always enforce the key triggers and script-injection guard even without PyYAML.
        for required in ("pull_request:", "pull_request_review:", "issue_comment:", "schedule:", "workflow_dispatch:", "name: review-sla"):
            self.assertIn(required, raw)
        if yaml is None:
            return
        doc = yaml.safe_load(raw)
        events = doc.get("on", doc.get(True))
        self.assertIn("pull_request", events)
        self.assertNotIn("paths", events["pull_request"] or {})
        self.assertIn("pull_request_review", events)
        self.assertIn("issue_comment", events)
        self.assertIn("schedule", events)
        self.assertIn("workflow_dispatch", events)

        jobs = doc["jobs"]
        self.assertIn("review-sla", jobs)
        pr_job = jobs["review-sla"]
        self.assertEqual(pr_job.get("name"), "review-sla")
        pr_perms = pr_job.get("permissions", {})
        self.assertEqual(pr_perms.get("contents"), "read")
        self.assertEqual(pr_perms.get("pull-requests"), "read")
        self.assertEqual(pr_perms.get("issues"), "read")
        self.assertNotIn("statuses", pr_perms)

        # No untrusted github.event expressions interpolated directly in any run block.
        for job_name, job in jobs.items():
            for step in job.get("steps", []):
                run_cmd = step.get("run", "")
                self.assertNotIn(
                    "${{ github.event.",
                    run_cmd,
                    f"Job {job_name} interpolates github.event directly inside run:",
                )


if __name__ == "__main__":
    unittest.main()
