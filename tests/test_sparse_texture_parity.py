"""The sparse texture gate accepts equal pages and names every planted defect."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re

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


def test_lab_machine_never_runs_pull_request_code():
    workflow = (ROOT / ".github/workflows/sparse-texture-parity.yml").read_text()
    hosted, hardware = workflow.split("\n  hardware:\n")
    assert "github.event_name != 'pull_request' && github.ref == 'refs/heads/main'" in hardware
    assert "runs-on: [self-hosted" not in hosted
