"""Exercise G42's capture and comparison contract without a video device."""

import importlib.machinery
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "bench" / "vaapi-vidodecode-parity"
loader = importlib.machinery.SourceFileLoader("video_parity", str(SCRIPT))
suite = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
loader.exec_module(suite)

VA = {"backend": "vaapi", "model": "apple,j873g", "render": "/dev/dri/renderD128",
      "environment": {"LIBVA_DRIVER_NAME": "v4l2_request"}}
VT = {"backend": "videotoolbox", "model": "Mac18,5", "macos": "27.2.1"}


def capture(hw, seconds, baseline=None):
    """Synthetic FFmpeg output, including two outliers to distinguish median from mean."""
    def ffmpeg(cmd, **kwargs):
        elapsed = next(samples)
        return subprocess.CompletedProcess(cmd, 0, f"SHA256={'b' * 64}\nframe=240\nprogress=end\n",
                                           f"bench: utime=0.5s rtime={elapsed}s\n")

    samples = iter([0.2, seconds, 10, seconds, 0.1, seconds] * 4)
    with (patch.object(suite, "device", return_value=hw.copy()),
          patch.object(suite, "unit_tag", return_value="e" * 64),
          patch.object(suite, "check_clip", return_value="a" * 64),
          patch.object(suite, "output", return_value="ffmpeg test"),
          patch.object(suite, "state", return_value={"avd_bound": True}),
          patch.object(suite.time, "sleep"), patch.object(suite.subprocess, "run", ffmpeg),
          patch.object(suite.sys, "stderr")):
        return suite.measure(Path("."), "c" * 40, baseline)


class VideoParityTests(unittest.TestCase):
    def test_requires_hardware_frames_for_every_pass(self):
        for hw, pixel_format in ((VA, "vaapi"), (VT, "videotoolbox_vld")):
            for warmup in (True, False):
                cmd = suite.command(hw, "clip.mp4", warmup)
                self.assertEqual(cmd[cmd.index("-hwaccel") + 1], hw["backend"])
                self.assertEqual(cmd[cmd.index("-hwaccel_output_format") + 1], pixel_format)
                self.assertIn("hwdownload,format=nv12", cmd)
                self.assertIn("-noauto_conversion_filters", cmd)
                self.assertEqual("hash" in cmd, warmup)
                self.assertEqual(VA["render"] in cmd, hw == VA)

    def test_invalid_ffmpeg_results(self):
        for code, progress, stderr, warmup in [
            (1, "frame=240\nprogress=end", "rtime=1s", False),
            (0, "frame=239\nprogress=end", "rtime=1s", False),
            (0, "frame=240", "rtime=1s", False),
            (0, "frame=240\nprogress=end", "rtime=0s", False),
            (0, "frame=240\nprogress=end", "rtime=1s", True),
        ]:
            result = subprocess.CompletedProcess([], code, progress, stderr)
            with patch.object(suite.subprocess, "run", return_value=result), self.assertRaises(ValueError):
                suite.decode(Path("."), VA, "h264-1080p", warmup)

    def test_missing_v4l2_driver_diagnosis(self):
        err = "no V4L2 Request API decoder found\nFailed to initialise VAAPI connection"
        result = subprocess.CompletedProcess([], 251, "", err)
        with patch.object(suite.subprocess, "run", return_value=result), self.assertRaisesRegex(
            ValueError, "no V4L2 Request API decoder found"
        ):
            suite.decode(Path("."), VA, "h264-1080p", True)

    def test_failed_initialization_never_becomes_a_score(self):
        with patch.object(suite, "decode", side_effect=ValueError("no device")) as decode:
            report = capture(VA, 1)
        decode.assert_called_once()
        self.assertNotIn("unit_tag", report)
        self.assertEqual(report["status"], "unavailable")
        self.assertEqual(report["categories"]["h264-1080p"]["status"], "failed")
        self.assertEqual(report["categories"]["hevc-2160p"]["status"], "not_run")
        for row in report["categories"].values():
            self.assertIsNone(row["percent_of_videotoolbox"])
            self.assertIsNone(row["meets_target"])
        with self.assertRaises(ValueError):
            suite.compare(report, capture(VT, 2))

    def test_exact_threshold_and_one_miss(self):
        mac = capture(VT, 2.788)
        result = capture(VA, 1, mac)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(len(result["categories"]), 4)
        for row in result["categories"].values():
            self.assertEqual(row["percent_of_videotoolbox"], 278.8)
            self.assertEqual(row["vaapi_fps"], 240)
        mac["categories"]["hevc-2160p"] = capture(VT, 2.787)["categories"]["hevc-2160p"]
        result = suite.compare(capture(VA, 1), mac)
        self.assertEqual(result["status"], "below_target")
        self.assertEqual(result["categories"]["hevc-2160p"]["percent_of_videotoolbox"], 278.7)
        self.assertTrue(result["categories"]["h264-1080p"]["meets_target"])

    def test_same_unit_only_and_no_matching_tag_in_receipt(self):
        linux, mac = capture(VA, 1), capture(VT, 3)
        receipt = suite.compare(linux, mac)
        self.assertTrue(receipt["same_machine"])
        self.assertNotIn(mac["unit_tag"], json.dumps(receipt))
        mac["unit_tag"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "different mini"):
            suite.compare(linux, mac)
        with self.assertRaisesRegex(ValueError, "different mini"):
            capture(VA, 1, mac)

    def test_rejects_incomparable_reference(self):
        linux, mac = capture(VA, 1), capture(VT, 3)
        for key, value in [("macos", "27.2"), ("backend", "vaapi"), ("model", "Mac18,4")]:
            with patch.dict(mac["device"], {key: value}), self.assertRaises(ValueError):
                suite.compare(linux, mac)
        row = mac["categories"]["h264-1080p"]
        for key, value in [("clip_sha256", "f" * 64), ("nv12_sha256", "f" * 64),
                           ("seconds", [1]), ("seconds", [float("nan")] * 5),
                           ("seconds", [True] * 5), ("median_fps", 100)]:
            with patch.dict(row, {key: value}), self.assertRaises(ValueError):
                suite.compare(linux, mac)
        with patch.dict(mac, {"timed": ["ffmpeg", "-hwaccel", "auto"]}), self.assertRaises(ValueError):
            suite.compare(linux, mac)
        del mac["categories"]["hevc-1080p"]
        with self.assertRaises(ValueError):
            suite.compare(linux, mac)

    def test_offline_cli_writes_below_target_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            linux, mac, receipt = (Path(tmp) / name for name in ("va.json", "vt.json", "out.json"))
            linux.write_text(json.dumps(capture(VA, 2)))
            mac.write_text(json.dumps(capture(VT, 3)))
            result = subprocess.run([SCRIPT, "compare", linux, mac, "-o", receipt], check=False)
            self.assertEqual(result.returncode, 1)
            data = json.loads(receipt.read_text())
            self.assertEqual(data["categories"]["h264-1080p"]["percent_of_videotoolbox"], 150)


if __name__ == "__main__":
    unittest.main()
