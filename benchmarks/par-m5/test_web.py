"""Browser-free contract checks for the pinned WebKit runners."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, call, patch

import web


class WebTest(unittest.TestCase):
    def test_final_scores_only(self):
        cases = (
            ("Speedometer", "#home .start-tests-button", '[data-visible-section="summary"] #result-number', 10),
            ("JetStream", "#status a.button", "#result-summary.done .score", 64),
        )
        for name, start, done, count in cases:
            with self.subTest(name=name):
                page = Mock()
                samples = [45.6789] * count
                page.evaluate.return_value = [45.6789, samples]
                self.assertEqual(web.measure(page, name, "index.html"), (45.6789, samples))
                page.goto.assert_called_once_with("index.html")
                self.assertEqual(page.locator.call_args_list, [call(start), call(done)])
                page.locator.return_value.click.assert_called_once_with()
                self.assertGreater(page.locator.return_value.wait_for.call_args.kwargs["timeout"], 0)

    def test_refuse_partial_or_invalid_scores(self):
        page = Mock()
        for name, count in (("Speedometer", 10), ("JetStream", 64)):
            for invalid in (None, True, "1", 0, -1, math.inf, math.nan):
                for result in ([invalid, [1] * count], [1, [invalid] + [1] * (count - 1)]):
                    page.evaluate.return_value = result
                    with self.assertRaisesRegex(ValueError, name):
                        web.measure(page, name, "index.html")
            page.evaluate.return_value = [1, [1] * (count - 1)]
            with self.assertRaisesRegex(ValueError, name):
                web.measure(page, name, "index.html")

    def test_headless_receipts_match_stdout(self):
        chromium = MagicMock()
        browser = chromium.launch.return_value
        browser.__enter__.return_value = browser
        browser.version = "test"
        browser.new_page.return_value.evaluate.side_effect = [
            "renderer", [12.5, [12.5] * 10], "renderer", [99, [99] * 64],
        ]
        stdout = io.StringIO()
        with (tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(stdout),
              contextlib.redirect_stderr(io.StringIO()), patch.object(web, "serve") as serve):
            out = Path(tmp) / "receipts"
            serve.return_value.__enter__.return_value = "index.html"
            rows = [web.capture(chromium, tmp, name, {"source": "test"}) for name in web.SUITES]
            with patch.object(web, "run", return_value=rows) as run:
                web.main(["--offline", "--out", str(out)])
                with self.assertRaisesRegex(ValueError, "new directory"):
                    web.main(["--out", str(out)])
                run.assert_called_once_with(True)
            self.assertEqual(chromium.launch.call_count, 2)
            for launch in chromium.launch.call_args_list:
                self.assertIs(launch.kwargs["headless"], True)
            self.assertEqual(browser.__exit__.call_count, 2)
            files = [json.loads((out / f"{metric}.json").read_text()) for metric in ("speedometer", "jetstream")]
            self.assertEqual(files, json.loads(stdout.getvalue()))
            self.assertEqual([(r["benchmark"], r["version"], r["score"]) for r in files],
                             [("Speedometer", "3.0", 12.5), ("JetStream", "2.0", 99)])
            self.assertEqual(len(files[0]["iteration_scores"]), 10)
            self.assertEqual(len(files[1]["subtest_scores"]), 64)
            for row in files:
                self.assertEqual(row["source"], "test")
                self.assertEqual(row["archive_sha256"], web.SUITES[row["benchmark"]].sha256)

    def test_timeout_never_reads_or_publishes_a_score(self):
        page = Mock()
        page.locator.return_value.wait_for.side_effect = TimeoutError
        with tempfile.TemporaryDirectory() as tmp, patch.object(web, "run") as run:
            run.side_effect = lambda _: web.measure(page, "JetStream", "index.html")
            out = Path(tmp) / "failed"
            with self.assertRaises(TimeoutError):
                web.main(["--out", str(out)])
            self.assertFalse(out.exists())
            page.evaluate.assert_not_called()
