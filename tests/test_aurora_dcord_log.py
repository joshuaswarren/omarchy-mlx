"""Offline checks for the Aurora G41 Discord importer."""

import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/aurora-dcord-log.py"
FIXTURE = ROOT / "tests/fixtures/aurora-discord-export.json"
SCHEMA = json.loads((ROOT / "paris/aurora-coordination-log.schema.json").read_text())
importer = runpy.run_path(str(SCRIPT))
coordination_log = importer["coordination_log"]


class AuroraCoordinationLogTests(unittest.TestCase):
    def test_only_aurora_bots_and_standalone_goal_in_time_order(self):
        export = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(
            coordination_log(export),
            [
                {
                    "timestamp": "2026-12-01T15:30:00+00:00",
                    "agent_id": "1002",
                    "summary": "M5 Max vs M4: #g41 metrics ready — 8 groups.",
                },
                {
                    "timestamp": "2026-12-01T16:00:00+00:00",
                    "agent_id": "1001",
                    "summary": "[G41] Build complete. Handing off to QA.",
                },
            ],
        )

    def test_raw_discord_array_keeps_late_goal_in_bounded_summary(self):
        message = {
            "author": {"id": 123, "username": "aurora_qa", "bot": True},
            "timestamp": "2026-12-01T16:00:00.123Z",
            "content": "other work " * 50 + "G41: rerun required. " + "details " * 50,
        }
        (row,) = coordination_log([message])
        self.assertEqual(set(row), set(SCHEMA["required"]))
        self.assertEqual(row["agent_id"], "123")
        self.assertIn("G41: rerun required.", row["summary"])
        self.assertEqual(len(row["summary"]), SCHEMA["properties"]["summary"]["maxLength"])
        self.assertTrue(row["summary"].startswith("…"))
        self.assertTrue(row["summary"].endswith("…"))

    def test_roster_and_fractional_seconds(self):
        relay = json.loads(FIXTURE.read_text(encoding="utf-8"))["messages"][-1]
        later = {**relay, "timestamp": "2026-12-01T16:15:00.123Z", "content": "G41 update"}
        rows = coordination_log([later, relay], agent_ids=[1004, "1004"])
        self.assertEqual([row["summary"] for row in rows], [relay["content"], "G41 update"])

    def test_no_matches_for_empty_or_non_text_messages(self):
        self.assertEqual(coordination_log([]), [])
        messages = [
            {"author": None, "content": "G41"},
            {"author": {"id": "1001", "name": "Aurora", "isBot": True}, "content": None},
        ]
        self.assertEqual(coordination_log(messages), [])

    def test_matching_messages_require_an_id_and_unambiguous_time(self):
        message = json.loads(FIXTURE.read_text(encoding="utf-8"))["messages"][0]
        with self.assertRaisesRegex(ValueError, "timestamp"):
            coordination_log([{**message, "timestamp": "2026-12-01T10:00:00"}])
        del message["author"]["id"]
        with self.assertRaisesRegex(ValueError, "author ID"):
            coordination_log([message])

    def test_cli_roster_replaces_name_matching_and_reruns_replace_the_log(self):
        self.assertEqual(importer["DEFAULT_OUTPUT"], ROOT / "paris/aurora-coordination-log.jsonl")
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "nested/log.jsonl"
            command = [
                sys.executable,
                SCRIPT,
                FIXTURE,
                "--output",
                log,
                "--agent-id",
                "1001",
                "--agent-id",
                "1004",
            ]
            for _ in range(2):
                subprocess.run(command, check=True, capture_output=True)
            rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["agent_id"] for row in rows], ["1001", "1004"])

    def test_bad_export_does_not_replace_last_good_log(self):
        with tempfile.TemporaryDirectory() as directory:
            export = Path(directory) / "export.json"
            log = Path(directory) / "log.jsonl"
            log.write_text("previous\n")
            export.write_text('{"messages": null}')
            result = subprocess.run(
                [sys.executable, SCRIPT, export, "-o", log],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("messages array", result.stderr)
            self.assertEqual(log.read_text(), "previous\n")


if __name__ == "__main__":
    unittest.main()
