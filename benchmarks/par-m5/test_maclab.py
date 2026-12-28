import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import maclab


class CacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        self.digest = hashlib.sha256(b"pinned").hexdigest()
        self.file = {"id": "one", "url": "https://example.org/input", "sha256": self.digest, "size": 6}
        self.bset = {"files": {"omarchy": [self.file, {"id": "unselected"}]}}
        self.metrics = [{"omarchy": {"files": ["one"]}}] * 2

    @patch("urllib.request.urlopen")
    def test_shared_input_once_then_offline_and_corrupt(self, get):
        get.return_value = io.BytesIO(b"pinned")
        maclab.prepare(self.cache, self.bset, self.metrics, False)
        self.assertEqual((self.cache / self.digest).read_bytes(), b"pinned")
        maclab.prepare(self.cache, self.bset, self.metrics, True)
        (self.cache / self.digest).write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "corrupt"):
            maclab.prepare(self.cache, self.bset, self.metrics, True)
        get.assert_called_once()
        self.assertEqual(get.call_args.args[0].full_url, self.file["url"])
        self.assertGreater(get.call_args.kwargs["timeout"], 0)
        get.return_value = io.BytesIO(b"pinned")
        maclab.prepare(self.cache, self.bset, self.metrics, False)
        self.assertEqual((self.cache / self.digest).read_bytes(), b"pinned")
        self.assertEqual(get.call_count, 2)

    @patch("urllib.request.urlopen")
    def test_bad_download_never_published(self, get):
        for data in (b"short", b"forged", b"too large"):
            get.return_value = io.BytesIO(data)
            with self.assertRaises(ValueError):
                maclab.prepare(self.cache, self.bset, self.metrics, False)
            self.assertEqual(list(self.cache.iterdir()), [])

    @patch("urllib.request.urlopen")
    def test_missing_offline_never_fetches(self, get):
        with self.assertRaisesRegex(ValueError, "offline"):
            maclab.load(self.cache, True)
        get.assert_not_called()
