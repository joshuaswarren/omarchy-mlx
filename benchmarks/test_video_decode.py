"""Offline contract tests. All timings and receipt values here are synthetic."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import video_decode as video

H264 = video.CLIPS["decode-h264-1080p"]
VA = """[VAAPI @ 0xa] VAAPI driver: v4l2-request (test).
[graph -1 input from stream 0:0 @ 0xc] w:1920 h:1080 pixfmt:vaapi tb:1/15360
"""
VT = """[graph -1 input from stream 0:0 @ 0xc] w:1920 h:1080 pixfmt:videotoolbox_vld tb:1/15360
Output #0, null, to 'pipe:':
  Stream #0:0: Video: wrapped_avframe, 1 reference frame, videotoolbox_vld(tv, bt709), 1920x1080
"""
STATS = """bench: utime=0.120s stime=0.130s rtime=2.000s
Input stream #0:0 (video): 600 packets read (5232146 bytes); 600 frames decoded; 0 decode errors;
"""


class DecodeTest(unittest.TestCase):
    def test_render_node_selects_integrated_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            drm = Path(tmp)
            for node, vendor in (("renderD128", "other"), ("renderD129", "apple")):
                device = drm / node / "device"
                device.mkdir(parents=True)
                (device / "uevent").write_text(f"OF_COMPATIBLE_0={vendor},agx-test\n")
                if vendor == "other":
                    with self.assertRaisesRegex(ValueError, "render node"):
                        video.render_node(drm)
            self.assertEqual(video.render_node(drm), Path("/dev/dri/renderD129"))

    def test_uncommitted_script_cannot_claim_head(self):
        with (patch("subprocess.check_output", side_effect=["a" * 40, b"other revision"]),
              self.assertRaisesRegex(ValueError, "local edits")):
            video.source_revision()

    def test_cache_verifies_size_and_contents_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.write_bytes(b"abc")
            clip = video.Clip("test", 1, video.digest(source), 3, source.as_uri())
            cache = Path(tmp) / "cache"
            with patch.object(video, "CLIPS", {"test": clip}):
                video.prepare(cache)
                source.unlink()
                video.prepare(cache)
                for bad in (b"xyz", b"ab"):
                    (cache / clip.sha256).write_bytes(bad)
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        video.prepare(cache)

    def test_only_accept_complete_hardware_decodes(self):
        for system, surface in (("Linux", VA), ("Darwin", VT)):
            self.assertEqual(video.timing(system, H264, surface + STATS), (0.12, 2.0))
            for log in (STATS, surface + STATS.replace("600 frames", "599 frames"),
                        surface + STATS.replace("0 decode errors", "1 decode errors"),
                        surface + STATS.replace("0.120s", "1.010s"),
                        surface + STATS.replace("2.000s", "0.000s"),
                        surface + STATS + "falling back to software",
                        surface + STATS + "No device available for decoder",
                        surface + VT.replace("videotoolbox_vld", "yuv420p") + STATS):
                with self.subTest(log=log), self.assertRaises(ValueError):
                    video.timing(system, H264, log)
        with self.assertRaisesRegex(ValueError, "output surfaces"):
            video.timing("Darwin", H264, VT.replace("frame, videotoolbox_vld", "frame, nv12") + STATS)
        with self.assertRaisesRegex(ValueError, "driver"):
            video.timing("Linux", H264, VA.replace("v4l2-request", "other") + STATS)

    def test_linux_checks_readback_outside_timing(self):
        sums = "#hash: MD5\n" + "".join(f"0, 0, 0, 1, 1, {i:032x}\n" for i in range(30))
        hw = subprocess.CompletedProcess([], 0, sums, VA)
        sw = subprocess.CompletedProcess([], 0, sums, "")
        timed = subprocess.CompletedProcess([], 0, "", VA + STATS)
        with (patch.object(video, "render_node", return_value="render-node"),
              patch("subprocess.run", side_effect=[hw, sw, timed]) as run):
            video.measure("ffmpeg", "Linux", "clip", H264)
            readback, reference, measured = [call.args[0] for call in run.call_args_list]
            self.assertIn("hwdownload,format=nv12", readback)
            self.assertIn("none", reference)
            self.assertIn("render-node", measured)
            self.assertIn("-benchmark", measured)
            self.assertNotIn("-vf", measured)
            self.assertEqual(measured[-3:], ["-f", "null", "-"])
        sw.stdout = sums.replace("0000", "ffff")
        with (patch.object(video, "render_node", return_value="render-node"),
              patch("subprocess.run", side_effect=[hw, sw]), self.assertRaisesRegex(ValueError, "readback")):
            video.measure("ffmpeg", "Linux", "clip", H264)

    def test_macos_requests_hardware_output(self):
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, "", VT + STATS)) as run:
            video.measure("ffmpeg", "Darwin", "clip", H264)
            args = run.call_args.args[0]
            self.assertEqual(args[args.index("-hwaccel") + 1], "videotoolbox")
            self.assertEqual(args[args.index("-hwaccel_output_format") + 1], "videotoolbox_vld")
            self.assertTrue(run.call_args.kwargs["check"])
            self.assertGreater(run.call_args.kwargs["timeout"], 0)


def receipt(system, times):
    rows = []
    for (metric, clip), wall in zip(video.CLIPS.items(), times, strict=True):
        row = video.metadata(system, metric, clip)
        rows.append(dict(row, user_s=0.1, wall_s=wall, value=clip.frames / wall))
    return {"pair": "1" * 32, "source": "2" * 40, "system": system, "maclab": video.MACLAB,
            "ffmpeg": "9.1", "ffmpeg_sha256": "3" * 64, "rows": rows}


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.linux = receipt("Linux", [1.0, 3.0])
        self.mac = receipt("Darwin", [4.0, 3.0])

    def test_cli_geometric_mean_pairs_by_metric(self):
        self.mac["rows"].reverse()
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("linux.json", "macos.json")]
            for path, data in zip(paths, (self.linux, self.mac), strict=True):
                path.write_text(json.dumps(data))
            cmd = [sys.executable, video.__file__, "compare", *paths]
            score = json.loads(subprocess.check_output(cmd, timeout=10))
            self.assertEqual(score["ratios"], {"decode-h264-1080p": 4.0, "decode-hevc-4k": 1.0})
            self.assertAlmostEqual(score["HW Video Decode"], 200.0)
            paths[0].write_text('{"pair":"conflict",' + json.dumps(self.linux)[1:])
            result = subprocess.run(cmd, check=False, capture_output=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
            self.assertIn(b"duplicate", result.stderr)

    def test_no_score_for_mismatched_or_incomplete_receipts(self):
        rows = self.mac["rows"]
        for change in ({"pair": "4" * 32}, {"source": "5" * 40}, {"system": "Linux"},
                       {"maclab": "wrong"}, {"rows": rows[:1]}, {"rows": [rows[0], rows[0]]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                video.compare(self.linux, self.mac | change)

    def test_no_score_for_bad_measurements(self):
        a, b = self.mac["rows"]
        for change in ({"value": True}, {"value": float("nan")}, {"value": -1}, {"value": 999},
                       {"reason": "fell_back"}, {"wall_s": 0}, {"user_s": 3}, {"unit": "ms"},
                       {"api": "software"}, {"sha256": "wrong"}, {"frames": 599}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                video.compare(self.linux, dict(self.mac, rows=[a | change, b]))
