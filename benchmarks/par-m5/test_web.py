"""Browser-free contract checks for the pinned WebKit runners."""

import contextlib
import hashlib
import io
import json
import math
import tarfile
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

    def test_require_m5_max_unless_smoke(self):
        with (patch("platform.system", return_value="Darwin"), patch("platform.machine", return_value="arm64"),
              patch("subprocess.run", return_value=Mock(stdout="test")), patch.object(web, "version", return_value="test"),
              patch("subprocess.check_output", return_value="Apple M5 Pro") as sysctl):
            with self.assertRaisesRegex(ValueError, "M5 Max"):
                web.provenance(False, False)
            self.assertTrue(web.provenance(False, True)["smoke_test"])
            sysctl.return_value = "Apple M5 Max"
            self.assertFalse(web.provenance(False, False)["smoke_test"])
        with (patch("platform.system", return_value="Linux"), patch("platform.machine", return_value="aarch64"),
              patch.object(Path, "is_file", return_value=True), patch.object(web, "version", return_value="test"),
              patch.object(Path, "read_text", return_value="Apple MacBook Pro (14-inch, M5 Max, 2026)\0")):
            self.assertEqual(web.provenance(True, False)["chip"], "Apple MacBook Pro (14-inch, M5 Max, 2026)")

    @unittest.skipUnless(hasattr(tarfile, "data_filter"), "uv script uses Python 3.12+")
    def test_headless_receipts_match_stdout(self):
        api = MagicMock()
        api.Error = RuntimeError
        chromium = api.sync_playwright.return_value.__enter__.return_value.chromium
        browser = chromium.launch.return_value
        browser.__enter__.return_value = browser
        browser.version = "test"
        browser.new_page.return_value.evaluate.side_effect = [
            "renderer", [12.5, [12.5] * 10], "renderer", [99, [99] * 64],
        ]
        stdout = io.StringIO()
        with (tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(stdout),
              contextlib.redirect_stderr(io.StringIO()), patch.dict("sys.modules", {"playwright.sync_api": api}),
              patch.object(web, "provenance", return_value={"source": "test"}),
              patch.object(web, "conditions", return_value={"on_ac": True}),
              patch.object(web, "GPU_LOCK", Path(tmp) / "lock"), patch.object(Path, "home", return_value=Path(tmp)),
              patch.dict(web.SUITES), patch("subprocess.run") as install):
            out = Path(tmp) / "receipts"
            cache = Path(tmp) / ".cache/par-m5"
            cache.mkdir(parents=True)
            for name, suite in web.SUITES.items():
                archive = io.BytesIO()
                with tarfile.open(fileobj=archive, mode="w:gz") as tar:
                    tar.addfile(tarfile.TarInfo(f"{name}-{suite.commit}/index.html"))
                data = archive.getvalue()
                digest = hashlib.sha256(data).hexdigest()
                (cache / digest).write_bytes(data)
                web.SUITES[name] = suite._replace(sha256=digest, size=len(data))
            web.main(["--offline", "--out", str(out)])
            install.assert_not_called()
            with self.assertRaisesRegex(ValueError, "new directory"):
                web.main(["--out", str(out)])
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
                self.assertTrue(row["conditions_before"]["on_ac"])
                self.assertEqual(row["archive_sha256"], web.SUITES[row["benchmark"]].sha256)

    def test_second_write_failure_does_not_publish_first_receipt(self):
        with (tempfile.TemporaryDirectory() as tmp, patch.object(web, "run") as run,
              patch.object(Path, "write_text", side_effect=[1, OSError("disk full")])):
            run.return_value = [{"benchmark": name} for name in web.SUITES]
            with self.assertRaisesRegex(OSError, "disk full"):
                web.main(["--out", str(Path(tmp) / "failed")])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_timeout_never_reads_or_publishes_a_score(self):
        page = Mock()
        page.locator.return_value.wait_for.side_effect = TimeoutError
        with tempfile.TemporaryDirectory() as tmp, patch.object(web, "run") as run:
            run.side_effect = lambda *_: web.measure(page, "JetStream", "index.html")
            out = Path(tmp) / "failed"
            with self.assertRaises(TimeoutError):
                web.main(["--out", str(out)])
            self.assertFalse(out.exists())
            page.evaluate.assert_not_called()
