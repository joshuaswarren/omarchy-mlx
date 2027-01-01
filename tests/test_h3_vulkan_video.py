"""Offline tests for the H3 Vulkan Video writer (no model, driver or FFmpeg)."""

from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.tensorfold import h3_vulkan_video as video


@pytest.fixture(autouse=True)
def ffmpeg_on_path(monkeypatch):
    monkeypatch.setattr(video.shutil, "which", lambda name: f"/fake/{name}")


def test_preflight_runs_a_bounded_real_encode(monkeypatch):
    def run(cmd, **kwargs):
        assert cmd[cmd.index("-init_hw_device") + 1] == "vulkan=h3:Apple"
        assert cmd[cmd.index("-filter_hw_device") + 1] == "h3"
        assert cmd[cmd.index("-vf") + 1] == "format=nv12,hwupload"
        assert cmd[cmd.index("-c:v") + 1] == "h264_vulkan"
        assert cmd[cmd.index("-video_size") + 1] == "768x448"
        assert cmd[cmd.index("-frames:v") + 1] == "1"
        assert cmd[-3:] == ["-f", "null", "-"]
        assert len(kwargs["input"]) == 768 * 448 * 3
        assert kwargs["check"] and kwargs["timeout"] == 15

    monkeypatch.setattr(video.subprocess, "run", run)
    video.check_vulkan_video(768, 448, 24)


@pytest.mark.parametrize("width,height", [(0, 12), (13, 12), (12, 13)])
def test_preflight_rejects_invalid_nv12_size(width, height):
    with pytest.raises(ValueError, match="positive even dimensions"):
        video.check_vulkan_video(width, height, 24)


def test_preflight_names_missing_ffmpeg(monkeypatch):
    monkeypatch.setattr(video.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="h264_vulkan on PATH"):
        video.check_vulkan_video(768, 448, 24)


def test_encode_uploads_rgb_and_preserves_video_length(tmp_path, monkeypatch):
    output = tmp_path / "output with spaces.mp4"
    audio = tmp_path / "audio with spaces.wav"
    rgb = np.arange(4 * 6 * 8 * 3, dtype=np.uint8).reshape((4, 6, 8, 3))

    def run(cmd, **kwargs):
        assert cmd[cmd.index("-pixel_format") + 1] == "rgb24"
        assert cmd[cmd.index("-framerate") + 1] == "25"
        assert cmd[cmd.index("-frames:v") + 1] == "4"
        assert str(audio) in cmd
        assert cmd[cmd.index("-af") + 1] == "apad,atrim=duration=0.160000"
        assert cmd[cmd.index("-c:a") + 1] == "aac"
        assert "-shortest" not in cmd
        assert bytes(kwargs["input"]) == rgb.tobytes()
        assert kwargs["check"] and kwargs["timeout"] > 0
        assert not output.exists()
        Path(cmd[-1]).write_bytes(b"new-mp4")

    monkeypatch.setattr(video.subprocess, "run", run)
    video.encode_vulkan_mp4(output, rgb, 25, audio)
    assert output.read_bytes() == b"new-mp4"
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("timed_out", [False, True])
def test_failure_never_falls_back_or_replaces_existing_output(tmp_path, monkeypatch, timed_out):
    output = tmp_path / "output.mp4"
    output.write_bytes(b"old-mp4")
    rgb = np.zeros((1, 4, 4, 3), dtype=np.uint8)
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        Path(cmd[-1]).write_bytes(b"partial")
        if timed_out:
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        raise subprocess.CalledProcessError(1, cmd, stderr=b"no encode queue")

    monkeypatch.setattr(video.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="exceeded" if timed_out else "no encode queue"):
        video.encode_vulkan_mp4(output, rgb, 24, None)
    assert len(calls) == 1
    assert output.read_bytes() == b"old-mp4"
    assert list(tmp_path.iterdir()) == [output]


def test_success_without_an_output_is_not_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(video.subprocess, "run", lambda *a, **kw: None)
    rgb = np.zeros((1, 4, 4, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="empty MP4"):
        video.encode_vulkan_mp4(tmp_path / "output.mp4", rgb, 24, None)
    assert list(tmp_path.iterdir()) == []
