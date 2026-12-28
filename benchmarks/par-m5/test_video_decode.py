import contextlib
import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import video_decode as video


def metric(key, version, frames):
    return {"id": key, "category": "Video", "version": version, "settings": {"frames": frames},
            "unit": "frames/s", "macos": {"api": "VideoToolbox", "files": ["ffmpeg", version]},
            "omarchy": {"api": "VA-API (V4L2 request)", "files": [version]}}


METRICS = [metric("decode-h264-1080p", "bbb-1080p-10s", 600),
           metric("decode-hevc-4k", "jellyfin-4k-8bit-40m", 1797)]


def native_output(directory, rates):
    side = directory.name
    out = directory / "video"
    cond = {"on_ac": True, "cpu_busy_percent": 2, "backlight_percent": 50,
            "low_power_mode": False, "power_profile": "balanced", "refused": None}
    (out / "bench-conditions.json").write_text(json.dumps(cond))
    rows, log = [], ""
    for m, fps in zip(METRICS, rates, strict=True):
        rows.append({"metric": m["id"], "version": m["version"], "set": "bench-4", "api": m[side]["api"],
                     "category": "Video", "unit": "frames/s", "higher_is_better": True,
                     "value": fps, "seconds": 30, "reason": None})
        frames = m["settings"]["frames"]
        if side == "macos":
            log += f"$ ffmpeg -benchmark\nOutput #0: Video: wrapped_avframe, videotoolbox_vld\nframe= {frames}\n"
        else:
            log += ("-- ffmpeg decode: exit 0 after 4.0 s\nVAAPI driver: v4l2-request\n"
                    f"[input from stream 0:0] w:1920 h:1080 pixfmt:vaapi\n{frames} frames decoded; 0 decode errors\n")
        log += f"bench: utime=0.100s stime=0.050s rtime={frames / fps:.6f}s\n"
    (out / "bench.json").write_text(json.dumps(rows))
    if side == "macos":
        (out / "bench.log").write_text(log + "put back: true\n")
        return ""
    return log


class VideoDecodeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.mac, self.linux = self.base / "macos", self.base / "omarchy"
        for directory in (self.mac, self.linux):
            directory.mkdir()
            (directory / "pair").write_text("p01\n")
            (directory / "source").write_text("a" * 40)
            (directory / "maclab").write_text(video.maclab.COMMIT)
        spec = self.base / video.BENCH / "sets/bench-4.json"
        spec.parent.mkdir(parents=True)
        spec.write_text(json.dumps({"metrics": METRICS}))
        self.enterContext(patch.object(video, "MANIFEST", video.sha256(spec)))

    def pair(self, linux_rates=(278.8, 278.8)):
        for directory, rates in ((self.mac, (100, 100)), (self.linux, linux_rates)):
            out = directory / "video"
            out.mkdir(exist_ok=True)
            (out / "command.log").write_text(native_output(directory, rates))
            (out / "timings.json").write_text(json.dumps(video.readings(directory, video.manifest(self.base))))
            (out / "complete").write_text(video.now())

    def compare(self, code):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                result = video.main(["compare", str(self.base)])
            except SystemExit as exc:
                result = exc.code
        self.assertEqual(result, code, out.getvalue())
        if code == 2:
            self.assertNotIn("PASS", out.getvalue())
        return out.getvalue()

    def test_target_inclusive_and_geometric_not_arithmetic(self):
        self.pair()
        self.assertIn("PASS HW Video Decode: M5 Max=278.800000%", self.compare(0))
        self.pair((278.799, 278.8))
        self.assertIn("FAIL", self.compare(1))
        self.pair((200, 360))  # arithmetic mean 280%, geometric mean below target
        self.assertIn("268.328157%", self.compare(1))
        self.pair((200, 400))
        self.assertIn("282.842712%", self.compare(0))

    def test_reject_partial_fallback_wrong_api_and_bad_values(self):
        self.pair()
        path = self.linux / "video/bench.json"
        a, b = video.load(path)
        path.write_text(json.dumps([b, a]))
        self.compare(0)
        for rows in ([a], [a, a], [a, b, b], [a, dict(b, reason="fell_back")],
                     [a, dict(b, api="VideoToolbox")], [a, dict(b, set="bench-3")],
                     [a, dict(b, unit="s")], [a, dict(b, version="other")]):
            with self.subTest(rows=rows):
                path.write_text(json.dumps(rows))
                self.compare(2)
        for bad in (False, None, 0, -1, "1", float("nan"), float("inf"), 999):
            path.write_text(json.dumps([a, dict(b, value=bad)]))
            self.compare(2)

    def test_require_same_boot_pair_and_provenance(self):
        self.pair()
        for key in ("pair", "source", "maclab", "video/complete"):
            path = self.mac / key
            original = path.read_bytes()
            if key == "video/complete":
                path.unlink()
            else:
                path.write_text("b" * 40)
            self.compare(2)
            path.write_bytes(original)

    def test_require_native_timing_and_valid_conditions(self):
        self.pair()
        for name, old, bad in (("bench.log", "put back: true", "put back: false"),
                               ("bench.log", "utime=0.100s", "utime=9.000s"),
                               ("bench.log", "bench:", "2 decode errors\nbench:"),
                               ("bench.log", "videotoolbox_vld", "yuv420p"),
                               ("bench.log", "frame= 600", "frame= 599"),
                               ("bench.log", "rtime=", "missing="),
                               ("bench-conditions.json", '"low_power_mode": false', '"low_power_mode": true')):
            path = self.mac / "video" / name
            original = path.read_text()
            path.write_text(original.replace(old, bad, 1))
            self.compare(2)
            path.write_text(original)

    def test_check_timing_receipt_and_vaapi_surfaces(self):
        self.pair()
        path = self.linux / "video/command.log"
        original = path.read_text()
        for marker, replacement in (("pixfmt:vaapi", "pixfmt:nv12"), ("v4l2-request", "unknown"),
                                    ("0 decode errors", "1 decode errors")):
            path.write_text(original.replace(marker, replacement, 1))
            self.compare(2)
        path.write_text(original)
        (self.mac / "video/timings.json").write_text("{}")
        self.compare(2)

    def test_linux_requires_the_max_board_and_pinned_ffmpeg(self):
        with (patch("os.geteuid", return_value=1000), patch("platform.system", return_value="Linux"),
              patch("platform.machine", return_value="aarch64"), patch.object(Path, "read_bytes") as read,
              patch.object(Path, "glob", return_value=[Path("device")]) as devices,
              patch.object(video, "output") as query):
            read.return_value = b"apple,t6050\0"
            with self.assertRaisesRegex(ValueError, "M5 Max"):
                video.preflight()
            read.return_value = b"apple,k114c\0apple,t6050\0"
            query.side_effect = ["18", "ffmpeg version 9.10", "18", "ffmpeg version n9.1-1"]
            with self.assertRaisesRegex(ValueError, "FFmpeg 9.1"):
                video.preflight()
            self.assertEqual(video.preflight(), "omarchy")
            devices.return_value = []
            query.side_effect = ["18", "ffmpeg version 9.1"]
            with self.assertRaisesRegex(ValueError, "media device"):
                video.preflight()

    def test_no_execution_for_modified_mac_lab_inputs(self):
        self.pair()
        (self.base / video.BENCH / "sets/bench-4.json").write_text("{}")
        self.compare(2)
        (self.base / video.BENCH / "bench.py").write_text("# different runner")
        with patch.object(subprocess, "run") as run, self.assertRaisesRegex(ValueError, "runner"):
            video.run_native(self.base, "omarchy", self.linux / "video", [])
        run.assert_not_called()

    def test_failed_runner_preserves_log_without_completion_marker(self):
        with (patch.object(video, "preflight", return_value="macos"),
              patch.object(video, "assets", return_value=[]),
              patch.object(video, "output", side_effect=["a" * 40, ""]),
              patch("builtins.open", side_effect=lambda *_: (self.base / "lock").open("a")),
              patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 3)),
              self.assertRaisesRegex(ValueError, "runner exited 3")):
            video.capture(self.base)
        out = self.mac / "video"
        self.assertIn("exit 3", (out / "command.log").read_text())
        self.assertFalse((out / "complete").exists())
        self.assertFalse((out / "artifacts").is_symlink())

    def test_capture_calls_both_native_runners_and_retains_raw_times(self):
        runner = self.base / video.BENCH / "bench.py"
        runner.write_bytes(b"# inert simulated runner\n")
        self.enterContext(patch.object(video.maclab, "RUNNER", hashlib.sha256(runner.read_bytes()).hexdigest()))
        self.enterContext(patch.object(video, "assets", return_value=[{"name": "ffmpeg"}]))
        self.enterContext(patch.object(video, "output", side_effect=lambda *cmd: "a" * 40 if "HEAD" in cmd else ""))
        self.enterContext(patch.object(video, "gpu", return_value="G17C B1"))
        self.enterContext(patch.object(video, "sha256", return_value="f" * 64))
        self.enterContext(patch("builtins.open", side_effect=lambda *_: (self.base / "lock").open("a")))
        for directory, rates in ((self.mac, (100, 100)), (self.linux, (300, 300))):
            def fake(cmd, *, input, stdout, directory=directory, rates=rates, **kwargs):
                if directory == self.mac:
                    self.assertEqual(cmd, [self.base / "localbench", self.mac / "video", *video.METRICS])
                    self.assertEqual(json.loads(input), [{"name": "ffmpeg"}])
                else:
                    self.assertEqual(cmd[:10], ["sudo", "-n", "timeout", "-k", "60s", "3600s",
                                                "/usr/bin/python3", "-IB", "-", "--set"])
                    self.assertEqual(cmd[10], self.base / video.BENCH / "sets/bench-4.json")
                    self.assertEqual(cmd[11:15], ["--list", "full", "--only", ",".join(video.METRICS)])
                    self.assertEqual(cmd[cmd.index("--out") + 1], self.linux / "video/bench.json")
                    self.assertEqual(Path(cmd[cmd.index("--work") + 1]).parent, Path("/var/tmp"))
                    self.assertIn(b"os.environ['PATH']='/usr/bin'", input)
                    self.assertTrue(input.endswith(runner.read_bytes()))
                stdout.write(native_output(directory, rates))
                return subprocess.CompletedProcess(cmd, 0)

            with (patch.object(video, "preflight", return_value=directory.name),
                  patch.object(subprocess, "run", side_effect=fake), contextlib.redirect_stdout(io.StringIO())):
                self.assertEqual(video.main(["capture", str(self.base)]), 0)
                with self.assertRaises(FileExistsError):
                    video.capture(self.base)
            times = video.load(directory / "video/timings.json")
            self.assertEqual(times["decode-h264-1080p"]["rtime_s"], 600 / rates[0])
            self.assertEqual(times["decode-hevc-4k"]["frames"], 1797)
        self.assertIn("PASS", self.compare(0))
