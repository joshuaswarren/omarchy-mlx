"""Run Mac Lab's two bench-4 video cases on one boot, or compare both boots."""

import argparse
import fcntl
import hashlib
import json
import math
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import NamedTuple


class Clip(NamedTuple):
    version: str
    frames: int
    sha256: str
    size: int
    url: str


# omacom/omarchy-maclab, internal/agent/tests/bench/sets/bench-4.json.
# Use the same content-addressed files across boots. No lab daemon or root access.
MACLAB = "a4dad465fb9ff4572f5d8586186ed2598dfa86dd"
CLIPS = {
    "decode-h264-1080p": Clip(
        "bbb-1080p-10s", 600,
        "e131ad42621442758a3acb899bfbdfeeab0b40c7e2f7c7e66683f58a09a99aee", 5238714,
        "https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/1080/Big_Buck_Bunny_1080_10s_5MB.mp4",
    ),
    "decode-hevc-4k": Clip(
        "jellyfin-4k-8bit-40m", 1797,
        "9156b1936fef2aad06fc20ba38b29027e8459dce6c58d7183b2ea64aaebd72c9", 147414390,
        "https://repo.jellyfin.org/test-videos/SDR/HEVC%208bit/Test%20Jellyfin%204K%20HEVC%208bit%2040M.mp4",
    ),
}
API = {"Linux": "VA-API (V4L2 request)", "Darwin": "VideoToolbox"}
CHECK_FRAMES = 30
MAX_USER_CPU = 0.5  # Mac Lab's fallback check, including software inside VideoToolbox.


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, clip):
    if not path.is_file():
        raise ValueError(f"missing {clip.version}: run prepare with the same --cache first")
    if path.stat().st_size != clip.size or digest(path) != clip.sha256:
        raise ValueError(f"incorrect size or SHA-256 for {clip.version}")


def prepare(cache):
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    for clip in CLIPS.values():
        path = cache / clip.sha256
        if path.exists():
            verify(path, clip)
            continue
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            staged = Path(tmp) / "clip"
            request = urllib.request.Request(
                clip.url, headers={"User-Agent": "omarchy-mlx/video-decode (Mac Lab bench-4)"}
            )
            with urllib.request.urlopen(request, timeout=120) as src, staged.open("xb") as dst:
                while block := src.read(1024 * 1024):
                    if dst.tell() + len(block) > clip.size:
                        raise ValueError(f"oversized {clip.version}")
                    dst.write(block)
            verify(staged, clip)
            staged.replace(path)


def render_node(drm=Path("/sys/class/drm")):
    # Select the integrated GPU even if another render device enumerated first.
    for info in drm.glob("renderD*/device/uevent"):
        if re.search(r"^OF_COMPATIBLE_\d+=apple,agx", info.read_text(), re.MULTILINE):
            return Path("/dev/dri") / info.parents[1].name
    raise ValueError("no Apple GPU render node")


def check_surfaces(system, log):
    if re.search(r"failed setup for format|hwaccel initiali[sz]ation returned error|"
                 r"no device available for decoder|falling back to software|software decoding",
                 log, re.IGNORECASE):
        raise ValueError("FFmpeg reported software fallback")
    # Verbose output reports the actual pixel format at every graph setup,
    # including any mid-stream switch to software frames.
    formats = re.findall(r"input from stream [^\]]+\] w:\d+ h:\d+ pixfmt:(\w+)", log)
    expected = "vaapi" if system == "Linux" else "videotoolbox_vld"
    if set(formats) != {expected}:
        raise ValueError(f"expected {expected} hardware surfaces")
    if system == "Linux" and not re.search(r"VAAPI driver: v4l2-request\b", log, re.IGNORECASE):
        raise ValueError("expected the v4l2-request VA driver")
    if system == "Darwin":
        # Verbose FFmpeg can insert "1 reference frame," before the format.
        output = log.partition("Output #0")[2]
        if not re.search(r"Video: wrapped_avframe, (?:\d+ reference frames?, )?videotoolbox_vld\b", output):
            raise ValueError("expected VideoToolbox output surfaces")


def timing(system, clip, log):
    check_surfaces(system, log)
    counts = re.findall(r"\(video\): .*?; (\d+) frames decoded; (\d+) decode errors", log)
    if not counts or counts[-1] != (str(clip.frames), "0") or any(errors != "0" for _, errors in counts):
        raise ValueError(f"expected {clip.frames} frames and no decode errors, got {counts}")
    match = re.search(r"bench:\s+utime=([\d.]+)s .*?rtime=([\d.]+)s", log)
    if not match:
        raise ValueError("missing FFmpeg benchmark times")
    user, wall = map(float, match.groups())
    if wall <= 0 or user > MAX_USER_CPU * wall:
        raise ValueError("invalid elapsed time or possible software decode")
    return user, wall


def frame_sums(output):
    return [line.rsplit(",", 1)[-1].strip() for line in output.splitlines()
            if line and not line.startswith("#")]


def measure(ffmpeg, system, path, clip):
    base = [ffmpeg, "-hide_banner", "-nostdin", "-v", "verbose", "-xerror"]
    video = ["-i", path, "-map", "0:v:0", "-fps_mode", "passthrough"]

    def run(args):
        return subprocess.run(base + args, capture_output=True, text=True, check=True, timeout=900)

    if system == "Linux":
        hw = ["-hwaccel", "vaapi", "-hwaccel_device", render_node(), "-hwaccel_output_format", "vaapi"]
        # Check actual pixels before timing; the timed run leaves surfaces on device.
        check = ["-frames:v", str(CHECK_FRAMES), "-f", "framemd5", "-"]
        readback = run(hw + video + ["-vf", "hwdownload,format=nv12"] + check)
        check_surfaces(system, readback.stderr)
        reference = run(["-hwaccel", "none"] + video + ["-pix_fmt", "nv12"] + check)
        sums = frame_sums(readback.stdout)
        if len(sums) != CHECK_FRAMES or sums != frame_sums(reference.stdout):
            raise ValueError(f"VA-API readback differs from software for {clip.version}")
    else:
        hw = ["-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld"]
    result = run(["-benchmark"] + hw + video + ["-f", "null", "-"])
    return timing(system, clip, result.stderr)


def metadata(system, metric, clip):
    return {"set": "bench-4", "metric": metric, "version": clip.version, "sha256": clip.sha256,
            "category": "Video", "unit": "frames/s", "api": API[system], "frames": clip.frames,
            "higher_is_better": True, "reason": None}


def source_revision():
    script = Path(__file__).resolve()
    root = script.parent.parent
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, timeout=10).strip()
    committed = subprocess.check_output(["git", "show", f"{source}:{script.relative_to(root)}"],
                                        cwd=root, timeout=10)
    if script.read_bytes() != committed:
        raise ValueError("run the committed benchmark without local edits")
    return source


def capture(cache, pair):
    system = platform.system()
    if system not in API or platform.machine() not in ("aarch64", "arm64"):
        raise ValueError("requires native ARM64 Linux or macOS")
    if system == "Linux" and not any(Path("/dev").glob("media[0-9]*")):
        raise ValueError("no media device")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("FFmpeg 9.1 required")
    version = subprocess.check_output([ffmpeg, "-version"], text=True, timeout=10)
    if not re.match(r"ffmpeg version n?9\.1(?:[ -]|$)", version):
        raise ValueError("FFmpeg 9.1 required on both boots")
    source = source_revision()
    for clip in CLIPS.values():
        verify(cache / clip.sha256, clip)
    rows = []
    with open("/tmp/m1-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for metric, clip in CLIPS.items():
            user, wall = measure(ffmpeg, system, cache / clip.sha256, clip)
            rows.append(dict(metadata(system, metric, clip), user_s=user, wall_s=wall,
                             value=clip.frames / wall))
    return {"pair": pair, "source": source, "maclab": MACLAB, "system": system,
            "os_release": platform.release(), "ffmpeg": "9.1", "ffmpeg_sha256": digest(Path(ffmpeg)),
            "rows": rows}


def readings(data, system):
    if (data["system"] != system or data["maclab"] != MACLAB or data["ffmpeg"] != "9.1"
            or not re.fullmatch(r"[0-9a-f]{64}", data["ffmpeg_sha256"])):
        raise ValueError(f"wrong platform or benchmark revision for {system}")
    values = {}
    for row in data["rows"]:
        metric = row["metric"]
        if metric in values or metric not in CLIPS:
            raise ValueError(f"duplicate or unknown metric: {metric}")
        clip = CLIPS[metric]
        for key, expected in metadata(system, metric, clip).items():
            if type(row[key]) is not type(expected) or row[key] != expected:
                raise ValueError(f"wrong {key} for {metric}")
        user, wall, fps = row["user_s"], row["wall_s"], row["value"]
        if (not all(type(x) in (int, float) and math.isfinite(x) for x in (user, wall, fps))
                or wall <= 0 or not 0 <= user <= MAX_USER_CPU * wall
                or fps <= 0 or fps != clip.frames / wall):
            raise ValueError(f"invalid measurement for {metric}")
        values[metric] = fps
    if values.keys() != CLIPS.keys():
        raise ValueError(f"incomplete {system} receipt")
    return values


def compare(linux, macos):
    for key, pattern in (("pair", r"[0-9a-f]{32}"), ("source", r"[0-9a-f]{40}")):
        if not re.fullmatch(pattern, linux[key]) or linux[key] != macos[key]:
            raise ValueError(f"invalid or mismatched {key}")
    a, b = readings(linux, "Linux"), readings(macos, "Darwin")
    ratios = {metric: a[metric] / b[metric] for metric in CLIPS}
    return {"ratios": ratios, "HW Video Decode": 100 * statistics.geometric_mean(ratios.values())}


def unique_keys(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate receipt key: {key}")
        data[key] = value
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("prepare", help="download and verify both clips")
    run = commands.add_parser("run", help="measure one boot offline")
    for cmd in (stage, run):
        cmd.add_argument("--cache", type=Path, default=Path.home() / ".cache/par-m5")
    run.add_argument("--pair", required=True, help="anonymous 32-character lowercase hex label shared by both boots")
    run.add_argument("--out", type=Path, required=True, help="new JSON file")
    score = commands.add_parser("compare", help="score two receipts from the same Mac")
    score.add_argument("linux", type=Path)
    score.add_argument("macos", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.cache)
    elif args.command == "run":
        if not re.fullmatch(r"[0-9a-f]{32}", args.pair) or args.out.exists():
            parser.error("use a 32-character lowercase hex pair label and a new output path")
        data = capture(args.cache.resolve(), args.pair)
        readings(data, data["system"])
        with args.out.open("x") as out:
            json.dump(data, out, indent=2, allow_nan=False)
            out.write("\n")
    else:
        result = compare(*(json.loads(path.read_text(), object_pairs_hook=unique_keys)
                           for path in (args.linux, args.macos)))
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, OverflowError, subprocess.SubprocessError) as exc:
        sys.exit(f"video decode: {exc}")
