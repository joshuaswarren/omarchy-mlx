# SPDX-License-Identifier: MIT
# Copyright 2026 Joshua Warren
"""Shared fixture: the torch-mlx-vulkan backend module loaded exactly once
(it registers itself as a dynamo backend, so a second import collides).
The conftest imports clean without torch: the skips live in the fixture
body, so torch-less machines skip the tests instead of erroring at
collection."""
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def mlx_vulkan():
    torch = pytest.importorskip("torch")
    mx = pytest.importorskip("mlx.core")
    path = (Path(__file__).resolve().parents[1] / "tools"
            / "torch-mlx-vulkan" / "mlx_vulkan.py")
    spec = importlib.util.spec_from_file_location("mlx_vulkan_under_test",
                                                  path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_QUARANTINE_FILE = Path(__file__).with_name("quarantine.txt")


def pytest_collection_modifyitems(items):
    """Mute quarantined tests to xfail(strict=False) — see quarantine.txt."""
    if not _QUARANTINE_FILE.exists():
        return
    quarantined = {
        line.strip()
        for line in _QUARANTINE_FILE.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    if not quarantined:
        return
    mark = pytest.mark.xfail(
        reason="quarantined: red twice in 7 days (tests/quarantine.txt)",
        strict=False,
    )
    for item in items:
        if item.nodeid in quarantined:
            item.add_marker(mark)
