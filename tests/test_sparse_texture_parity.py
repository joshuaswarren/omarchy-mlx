"""The sparse texture gate accepts equal pages and names every planted defect."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "overlay/tests/omarchy"
BASELINE = SUITE / "metal/sparse_texture_baseline.json"
SPEC = importlib.util.spec_from_file_location(
    "sparse_texture_parity", ROOT / "scripts/ci/sparse_texture_parity.py"
)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)

SMALL = ("1x1", "3x1", "127x129")


def write_run(directory, backend):
    directory.mkdir()
    cases = []
    for name in gate.case_names():
        (directory / f"{name}.bin").write_bytes(gate.source_texels(name.split("-")[1]))
        sparse = name.startswith("sparse-")
        cases.append(
            {
                "name": name,
                "sparse_image": sparse,
                "sparse_binds": int(sparse),
                "upload_mismatches": 0,
            }
        )
    result = {
        "schema": "sparse-texture-parity-v1",
        "backend": backend,
        "device": "Apple GPU",
        "driver": "driver",
        "apple_gpu": True,
        "cases": cases,
    }
    (directory / "result.json").write_text(json.dumps(result))
    return directory


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(gate, "EXTENTS", SMALL)


@pytest.fixture
def baseline(small, tmp_path):
    return gate.record(write_run(tmp_path / "metal", "metal"))


@pytest.fixture
def vulkan(small, tmp_path):
    return write_run(tmp_path / "vulkan", "vulkan")


def edit(directory, change):
    path = directory / "result.json"
    result = json.loads(path.read_text())
    change(result)
    path.write_text(json.dumps(result))


def test_equal_pages_pass_and_report_matched_counts(baseline, vulkan):
    report, defects = gate.check(baseline, [vulkan, vulkan])
    assert defects == []
    total = 2 * sum(gate.texel_count(name) for name in gate.case_names())
    assert f"**{total} / {total} texels match Metal; 0 failures.**" in report


def test_one_wrong_texel_fails_with_its_count(baseline, vulkan):
    path = vulkan / "sparse-127x129.bin"
    page = bytearray(path.read_bytes())
    page[-1] ^= 1
    path.write_bytes(page)
    assert gate.check(baseline, [vulkan])[1] == [
        "run 1: sparse-127x129 matches Metal on 16382 of 16383 texels"
    ]


def test_a_longer_page_fails(baseline, vulkan):
    path = vulkan / "dense-3x1.bin"
    path.write_bytes(path.read_bytes() + b"\0")
    assert len(gate.check(baseline, [vulkan])[1]) == 1


def test_a_different_metal_page_fails(baseline, vulkan):
    changed = copy.deepcopy(baseline)
    changed["cases"][-1]["sha256"] = "0" * 64
    assert gate.check(changed, [vulkan])[1] == [
        "run 1: sparse-127x129 matches Metal on 0 of 16383 texels"
    ]


def test_dense_fallback_fails(baseline, vulkan):
    edit(vulkan, lambda r: r["cases"][-1].update(sparse_image=False, sparse_binds=0))
    assert gate.check(baseline, [vulkan])[1] == [
        "run 1: vulkan: sparse-127x129 used sparse_image=False with 0 sparse binds"
    ]


def test_software_device_fails(baseline, vulkan):
    edit(vulkan, lambda r: r.update(apple_gpu=False, device="llvmpipe"))
    assert gate.check(baseline, [vulkan])[1] == [
        "run 1: vulkan: 'llvmpipe' is not an Apple GPU"
    ]


def test_missing_case_fails(baseline, vulkan):
    edit(vulkan, lambda r: r["cases"].pop())
    assert (
        "run 1: sparse-127x129 matches Metal on 0 of 16383 texels"
        in gate.check(baseline, [vulkan])[1]
    )


def test_record_refuses_a_wrong_metal_page(small, tmp_path):
    run = write_run(tmp_path / "metal", "metal")
    (run / "sparse-3x1.bin").write_bytes(b"\0\0\0")
    with pytest.raises(ValueError, match="sparse-3x1 differs from the uploaded texels"):
        gate.record(run)


def test_record_refuses_a_vulkan_run(vulkan):
    with pytest.raises(ValueError, match="the result is from 'vulkan'"):
        gate.record(vulkan)


def test_committed_baseline_is_complete_and_current():
    baseline = json.loads(BASELINE.read_text())
    assert gate.structure_defects(baseline, "metal") == []
    for case in baseline["cases"]:
        assert case["texels"] == gate.texel_count(case["name"])
        extent = case["name"].split("-")[1]
        assert case["sha256"] == gate.sha256(gate.source_texels(extent))
    for name in gate.SOURCES:
        digest = hashlib.sha256((SUITE / name).read_bytes()).hexdigest()
        assert baseline["sources"][name] == digest, f"{name} changed: record the baseline again"


def test_gate_extents_are_the_suite_extents():
    header = (SUITE / "sparse_texture_cases.h").read_text()
    block = header.split("kExtents[] = {")[1].split("};")[0]
    assert tuple(f"{w}x{h}" for w, h in re.findall(r"\{(\d+), (\d+)\}", block)) == gate.EXTENTS


def write_formats(directory, change=lambda report: None):
    directory.mkdir()
    report = {
        "schema": "sparse-format-report-v1",
        "source_commit": "abc",
        "device": "Apple GPU",
        "driver": "driver",
        "image": "2D",
        "sparse_residency_image_2d": True,
        "formats_queried": 207,
        "residency_formats": ["VK_FORMAT_R8_UINT", "VK_FORMAT_R16_UINT"],
        "formats": [
            {
                "format": name,
                "sparse_residency": "supported" if page else "unsupported",
                "page_texels": page,
                "parity_tested": name == gate.UPLOAD_FORMAT,
            }
            for name, page in (
                ("VK_FORMAT_R8_UINT", [256, 256, 1]),
                ("VK_FORMAT_R16_UINT", [256, 128, 1]),
                ("VK_FORMAT_R32G32B32_UINT", None),
            )
        ],
    }
    change(report)
    (directory / "formats.json").write_text(json.dumps(report))
    return directory


def run_formats(tmp_path, *directories):
    output = tmp_path / "report.json"
    command = [sys.executable, gate.__file__, "formats", "--output", output]
    for directory in directories:
        command += ["--vulkan", directory]
    return subprocess.run(command, capture_output=True, text=True), output


def test_format_report_lists_each_format_and_the_gaps(tmp_path):
    run, output = run_formats(
        tmp_path, write_formats(tmp_path / "1"), write_formats(tmp_path / "2")
    )
    assert run.returncode == 0, run.stderr
    report = json.loads(output.read_text())
    assert [(e["format"], e["sparse_residency"]) for e in report["formats"]] == [
        ("VK_FORMAT_R8_UINT", "supported"),
        ("VK_FORMAT_R16_UINT", "supported"),
        ("VK_FORMAT_R32G32B32_UINT", "unsupported"),
    ]
    assert report["totals"] == {
        "enabled": 3,
        "sparse_residency_supported": 2,
        "sparse_residency_unsupported": 1,
        "supported_without_parity_test": 1,
    }
    assert "**No sparse residency:** `R32G32B32_UINT`" in run.stdout
    assert "**No texel parity case:** `R16_UINT`" in run.stdout


@pytest.mark.parametrize("text, defect", [
    (None, "is missing"),
    ("", "is empty"),
    ("{", "is not JSON"),
    ("{}", "has the wrong schema"),
    ('{"schema": "sparse-format-report-v1", "formats": []}', "lists no formats"),
])
def test_missing_or_empty_format_report_fails(tmp_path, text, defect):
    good = write_formats(tmp_path / "1")
    bad = write_formats(tmp_path / "2")
    (bad / "formats.json").unlink()
    if text is not None:
        (bad / "formats.json").write_text(text)
    run, output = run_formats(tmp_path, good, bad)
    assert run.returncode == 1
    assert defect in run.stderr
    assert not output.exists()


@pytest.mark.parametrize("change, defect", [
    (lambda r: r["formats"][1].pop("sparse_residency"), "sparse residency status None"),
    (lambda r: r["formats"][1].update(page_texels=None), "is supported with page size None"),
    (lambda r: r["formats"].append(r["formats"][1]), "lists a format twice"),
    (lambda r: r.update(formats_queried=2), "more formats than the suite queried"),
    (lambda r: r["formats"].pop(0), "the suite uploaded []"),
    (lambda r: r["formats"].pop(1), "VK_FORMAT_R16_UINT has sparse residency but no report entry"),
    (
        lambda r: r["formats"][1].update(sparse_residency="unsupported", page_texels=None),
        "VK_FORMAT_R16_UINT has sparse residency but is reported unsupported",
    ),
    (lambda r: r.pop("residency_formats"), "names no format with sparse residency"),
    (lambda r: r.update(residency_formats=[]), "names no format with sparse residency"),
])
def test_malformed_format_report_fails(tmp_path, change, defect):
    run, _ = run_formats(tmp_path, write_formats(tmp_path / "1", change))
    assert run.returncode == 1
    assert defect in run.stderr


def test_an_omission_by_both_processes_fails(tmp_path):
    def omit(report):
        report["formats"].pop(1)

    run, output = run_formats(
        tmp_path, write_formats(tmp_path / "1", omit), write_formats(tmp_path / "2", omit)
    )
    assert run.returncode == 1
    assert "VK_FORMAT_R16_UINT has sparse residency but no report entry" in run.stderr
    assert not output.exists()


def test_processes_must_report_the_same_formats(tmp_path):
    other = write_formats(tmp_path / "2", lambda r: r["formats"].pop())
    run, _ = run_formats(tmp_path, write_formats(tmp_path / "1"), other)
    assert run.returncode == 1
    assert "the processes report different formats" in run.stderr


def test_hardware_job_requires_the_format_report():
    workflow = (ROOT / ".github/workflows/sparse-texture-parity.yml").read_text()
    hardware = workflow.split("\n  hardware:\n")[1]
    assert "name: vulkan_sparse_texture_parity" in hardware
    assert "sparse_texture_parity.py formats" in hardware
    upload = hardware.split("name: sparse-format-report\n")[1]
    assert "sparse-format-report.json" in upload
    assert "if-no-files-found: error" in upload


def test_sparse_format_report_job_grades_the_hardware_report_on_main():
    workflow = (ROOT / ".github/workflows/sparse-texture-parity.yml").read_text()
    job = workflow.split("\n  sparse-format-report:\n")[1]
    assert "needs: [build, hardware]" in job
    assert "if: ${{ !cancelled() }}" in job
    assert (
        "github.event_name != 'pull_request' && github.ref == 'refs/heads/main'"
        " && 'sparse-format-report' || 'software-format-report'" in job
    )
    assert 'sparse_texture_parity.py" formats' in job
    assert "continue-on-error" not in job


def test_lab_machine_never_runs_pull_request_code():
    workflow = (ROOT / ".github/workflows/sparse-texture-parity.yml").read_text()
    hosted, hardware = workflow.split("\n  hardware:\n")
    assert "github.event_name != 'pull_request' && github.ref == 'refs/heads/main'" in hardware
    assert "runs-on: [self-hosted" not in hosted


def test_gpu_lock_holder_keeps_a_timeout_ancestor():
    # The lab's idle-guard probe reclaims GPU-lock users whose parent chain has
    # no sshd/gpu-turn/systemd-run/timeout/guard-job/tmux ancestor and SIGTERMs
    # them. A bare `flock` as the step shell's own child was killed that way
    # (run 52982784700, exit 143); the outer `timeout` keeps `timeout` on the
    # flock's parent chain. The inner timeout still caps the suites at 60 s.
    workflow = (ROOT / ".github/workflows/sparse-texture-parity.yml").read_text()
    hardware = workflow.split("\n  hardware:\n")[1]
    assert (
        "timeout -k 5s 420s flock -w 300 -E 75 /tmp/m1-gpu.lock \\\n" in hardware
    )
    assert "timeout -k 5s 60s bash -euo pipefail -c" in hardware
