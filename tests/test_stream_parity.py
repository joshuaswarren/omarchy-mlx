"""Exercise the native kernels and parity arithmetic without a hardware claim."""

import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "bench"
RUNNER = BENCH / "stream-parity"
STREAM = BENCH / "stream.c"


def test_native_kernels_validate_partial_last_block(tmp_path):
    binary = tmp_path / "stream"
    subprocess.run(
        ["cc", "-std=c11", "-pthread", "-O3", "-DSTREAM_ARRAY_SIZE=1000003", STREAM, "-o", binary],
        check=True,
        timeout=30,
    )
    run = json.loads(subprocess.check_output([binary], timeout=15))
    assert run["validated_elements"] == 1000003
    assert run["threads"] == 12
    assert run["warmups"] == 2
    assert set(run["elapsed_ns"]) == {"Copy", "Triad"}
    for times in run["elapsed_ns"].values():
        assert len(times) == 10 and min(times) > 0


def sample(system):
    mac = system == "macOS"
    return {
        "host": {"os": system, "model": "Apple Mac mini (M6)", "version": "27.2.1" if mac else "Linux"},
        "device_tag": "a" * 64,
        "provenance": {
            "source_sha256": hashlib.sha256(STREAM.read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
            "binary_sha256": ("b" if mac else "c") * 64,
            "commit": "d" * 40,
            "build_command": "clang -O3 -std=c11 -pthread stream.c -o stream",
        },
        "started_utc": "unit test",
        "idle_seconds": 10,
        "before": {},
        "after": {},
        "benchmark": {
            "validated_elements": 1 << 26,
            "threads": 12,
            "warmups": 2,
            "elapsed_ns": {
                "Copy": [20_000_000] * 9 + [9_880_000 if mac else 10_000_000],
                "Triad": [15_000_000 if mac else 12_000_000] * 10,
            },
        },
    }


def compare(tmp_path, mac, linux):
    (tmp_path / "mac.json").write_text(json.dumps(mac))
    (tmp_path / "linux.json").write_text(json.dumps(linux))
    return subprocess.run(
        [RUNNER, "--baseline", "mac.json", "--linux", "linux.json", "--receipt", "result.json"],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_exact_boundary_effective_bytes_and_redaction(tmp_path):
    mac = sample("macOS")
    run = compare(tmp_path, mac, sample("Linux"))
    assert run.returncode == 0, run.stderr
    assert run.stdout == (tmp_path / "result.json").read_text()
    assert mac["device_tag"] not in run.stdout
    result = json.loads(run.stdout)
    assert result["passed"] is True
    assert result["target_percent"] == 98.8
    assert result["results"] == {
        "Copy": {"percent": 98.8, "passed": True},
        "Triad": {"percent": 125.0, "passed": True},
    }
    assert result["linux"]["best_gb_s"] == {
        "Copy": (1 << 26) * 16 / 10_000_000,
        "Triad": (1 << 26) * 24 / 12_000_000,
    }


@pytest.mark.parametrize("name", ["Copy", "Triad"])
def test_one_nanosecond_miss_fails_even_when_rounded_up(tmp_path, name):
    mac, linux = sample("macOS"), sample("Linux")
    mac["benchmark"]["elapsed_ns"][name] = [9_880_000] * 10
    linux["benchmark"]["elapsed_ns"][name] = [10_000_001] * 10
    run = compare(tmp_path, mac, linux)
    assert run.returncode == 1
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["passed"] is False
    assert result["results"][name]["passed"] is False


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("host.os", "Linux"),
        ("host.version", "27.0.1"),
        ("host.model", "Apple M6"),
        ("device_tag", "e" * 64),
        ("provenance.source_sha256", "e" * 64),
        ("provenance.binary_sha256", "c" * 64),
        ("benchmark.validated_elements", 1024),
        ("benchmark.threads", 4),
        ("benchmark.warmups", 0),
        ("benchmark.elapsed_ns.Copy", [0] * 10),
        ("benchmark.elapsed_ns.Triad", [True] * 10),
        ("benchmark.elapsed_ns.Triad", [1] * 9),
        ("benchmark.elapsed_ns", {"Copy": [1] * 10}),
    ],
)
def test_incompatible_capture_is_not_scored(tmp_path, field, invalid):
    mac = sample("macOS")
    target = mac
    *keys, last = field.split(".")
    for key in keys:
        target = target[key]
    target[last] = invalid
    run = compare(tmp_path, mac, sample("Linux"))
    assert run.returncode == 2
    assert not (tmp_path / "result.json").exists()


def test_capture_is_private_and_not_a_parity_pass(tmp_path, monkeypatch, capsys):
    main = runpy.run_path(str(RUNNER))["main"]
    capture = tmp_path / "linux.json"
    monkeypatch.setattr(sys, "argv", [str(RUNNER), "--capture", str(capture)])
    monkeypatch.setitem(main.__globals__, "measure", lambda: sample("Linux"))
    assert main() == 0
    assert capture.stat().st_mode & 0o077 == 0
    assert json.loads(capture.read_text()) == sample("Linux")
    public = capsys.readouterr().out
    assert "device_tag" not in public and "passed" not in public
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2  # never clobber a prior capture
