"""H.264 export through FFmpeg's Vulkan Video encoder on the Apple device."""

from pathlib import Path
import shutil
import subprocess
import tempfile


def _ffmpeg(ffmpeg, width, height, fps, frames, audio_wav=None):
    # Select the Apple GPU by name, not by enumeration index (an eGPU can be 0).
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-abort_on", "empty_output_stream",
        "-init_hw_device", "vulkan=h3:Apple", "-filter_hw_device", "h3",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0",
    ]
    if audio_wav is not None:
        cmd += ["-i", str(audio_wav)]
    cmd += ["-map", "0:v:0"]
    if audio_wav is not None:
        # Keep the software writer's duration rule: trim/pad the audio to the
        # picture instead of using -shortest, which can drop the last frame.
        cmd += [
            "-map", "1:a:0", "-af", f"apad,atrim=duration={frames / fps:.6f}",
            "-c:a", "aac", "-b:a", "192k",
        ]
    cmd += [
        "-vf", "format=nv12,hwupload", "-c:v", "h264_vulkan", "-bf", "0",
        "-qp", "18", "-frames:v", str(frames),
    ]
    return cmd


def _encoder():
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Vulkan Video export requires FFmpeg with h264_vulkan on PATH")
    return ffmpeg


def _run(cmd, data, timeout):
    try:
        subprocess.run(cmd, input=data, stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, check=True, timeout=timeout)
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode(errors="replace").strip()
        raise RuntimeError(
            f"Apple Vulkan H.264 encode failed (FFmpeg exit {exc.returncode}). "
            f"Check that the Apple ICD exposes Vulkan H.264 encode and FFmpeg "
            f"has h264_vulkan. {detail[-1200:]}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Apple Vulkan H.264 encode exceeded {timeout}s") from exc


def check_vulkan_video(width, height, fps):
    """Require an actual encode before spending time on H3 inference."""
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError("Vulkan H.264 export requires positive even dimensions for NV12")
    cmd = _ffmpeg(_encoder(), width, height, fps, 1)
    _run([*cmd, "-f", "null", "-"], bytes(width * height * 3), timeout=15)


def encode_vulkan_mp4(output, video, fps, audio_wav):
    """Encode contiguous RGB24 frames and mux a WAV using the Apple Vulkan ICD."""
    frames, height, width, _ = video.shape
    cmd = _ffmpeg(_encoder(), width, height, fps, frames, audio_wav)
    output = Path(output)
    # Keep a previously rendered file intact if the codec or muxer fails.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".h3-vk-") as tmp:
        staged = Path(tmp) / "video.mp4"
        _run([*cmd, str(staged)], memoryview(video).cast("B"),
             timeout=max(60, round(10 * frames / fps)))
        if not staged.is_file() or staged.stat().st_size == 0:
            raise RuntimeError("Apple Vulkan H.264 encode produced an empty MP4")
        staged.replace(output)
