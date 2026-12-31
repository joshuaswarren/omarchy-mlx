"""The sparse texture gate accepts equal pages and names every planted defect."""

import importlib.util
import json
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "sparse_texture_parity", ROOT / "scripts/ci/sparse_texture_parity.py"
)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)

SMALL = ("1x1", "3x1", "127x129")


def texels(extent):
    """Python twin of sparse_texture::texels."""
    width, height = map(int, extent.split("x"))
    mask = 0xFFFFFFFF
    seed = (width * 65537 & mask) ^ height
    out = bytearray(width * height)
    for i in range(len(out)):
        x = (i * 0x9E3779B1 + seed) & mask
        x ^= x >> 15
        x = x * 0x85EBCA77 & mask
        x ^= x >> 13
        out[i] = x >> 24
    return bytes(out)


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "PAGES", {k: gate.PAGES[k] for k in SMALL})
    monkeypatch.setattr(
        gate, "CASES", [f"{mode}-{e}" for mode in ("dense", "sparse") for e in SMALL]
    )
    dirs = {}
    for backend in ("metal", "vulkan"):
        directory = dirs[backend] = tmp_path / backend
        directory.mkdir()
        cases = []
        for name in gate.CASES:
            mode, extent = name.split("-")
            (directory / f"{name}.bin").write_bytes(texels(extent))
            sparse = mode == "sparse"
            cases.append(
                {"name": name, "sparse_image": sparse, "sparse_binds": int(sparse)}
            )
        (directory / "result.json").write_text(
            json.dumps(
                {
                    "schema": "sparse-texture-parity-v1",
                    "backend": backend,
                    "device": "Apple M1 Max",
                    "driver": "driver",
                    "apple_gpu": True,
                    "cases": cases,
                }
            )
        )
    return dirs


def edit(directory, change):
    path = directory / "result.json"
    result = json.loads(path.read_text())
    change(result)
    path.write_text(json.dumps(result))


def defects(runs):
    return gate.compare(runs["metal"], [runs["vulkan"]])[1]


def test_equal_pages_pass_and_report_matched_counts(runs):
    report, found = gate.compare(runs["metal"], [runs["vulkan"], runs["vulkan"]])
    assert found == []
    total = 4 * sum(gate.PAGES[e][0] for e in SMALL)
    assert f"**{total} / {total} texels match Metal; 0 failures.**" in report


def test_one_wrong_texel_fails(runs):
    path = runs["vulkan"] / "sparse-127x129.bin"
    page = bytearray(path.read_bytes())
    page[-1] ^= 1
    path.write_bytes(page)
    assert "run 1: sparse-127x129 matches Metal on 16382 of 16383 texels" in defects(runs)


def test_the_same_wrong_page_on_both_sides_fails(runs):
    for directory in runs.values():
        (directory / "sparse-3x1.bin").write_bytes(b"\0\0\0")
    assert defects(runs) == [
        "metal: sparse-3x1 differs from the uploaded texels",
        "run 1: vulkan: sparse-3x1 differs from the uploaded texels",
    ]


@pytest.mark.parametrize("backend", ["metal", "vulkan"])
def test_dense_fallback_fails(runs, backend):
    edit(runs[backend], lambda r: r["cases"][-1].update(sparse_image=False, sparse_binds=0))
    assert len(defects(runs)) == 1
    assert "used sparse_image=False with 0 sparse binds" in defects(runs)[0]


def test_software_device_fails(runs):
    edit(runs["vulkan"], lambda r: r.update(apple_gpu=False, device="llvmpipe"))
    assert defects(runs) == ["run 1: vulkan: 'llvmpipe' is not an Apple GPU"]


def test_missing_case_fails(runs):
    edit(runs["vulkan"], lambda r: r["cases"].pop())
    assert "run 1: sparse-127x129 matches Metal on 0 of 16383 texels" in defects(runs)


def test_a_vulkan_run_is_not_a_baseline(runs):
    found = gate.compare(runs["vulkan"], [runs["vulkan"]])[1]
    assert found == ["metal: result.json is from 'vulkan'"]


def test_pinned_extents_are_the_suite_extents():
    header = (ROOT / "overlay/tests/omarchy/sparse_texture_cases.h").read_text()
    block = header.split("kExtents[] = {")[1].split("};")[0]
    assert [f"{w}x{h}" for w, h in re.findall(r"\{(\d+), (\d+)\}", block)] == list(gate.PAGES)


def test_lab_machine_never_runs_pull_request_code():
    workflow = (ROOT / ".github/workflows/sparse-texture-parity.yml").read_text()
    hardware = workflow.split("\n  hardware:\n")[1]
    assert "github.event_name != 'pull_request' && github.ref == 'refs/heads/main'" in hardware
    assert "runs-on: [self-hosted" not in workflow.split("\n  hardware:\n")[0]
