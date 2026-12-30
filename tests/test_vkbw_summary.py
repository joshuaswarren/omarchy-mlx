"""Summarize saved Vulkan CSV without running the benchmark."""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "vkbw" / "summarize.py"
HEADER = "suite,op,width_bytes,wg,subgroup,size_mib,stride_bytes,gbs_median,gbs_min,gbs_max,ms_per_pass,check\n"


def test_failed_bandwidth_check_is_not_counted_in_medians_or_ratios(tmp_path):
    original = tmp_path / "a-run1.csv"
    passing = tmp_path / "b-run1.csv"
    failing = tmp_path / "b-run2.csv"
    original.write_text(HEADER + "A,read,4,128,default,4,4,20,20,20,1,ok\n")
    passing.write_text(HEADER + "A,read,4,128,default,4,4,40,40,40,1,ok\n")
    failing.write_text(HEADER + "A,read,4,128,default,4,4,900,900,900,1,BAD\n")

    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(original), str(passing), str(failing)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "CHECK FAILED in 1 cases" in result.stdout
    assert "| 4 | 4 | 4 | 20.0 [20.0-20.0] | 40.0 [40.0-40.0] | 2.00 |" in result.stdout


@pytest.mark.parametrize("measurement", ["nan", "inf", "-inf", "1e999", "-3", "0", "", "not-a-number"])
def test_ok_checksum_cannot_admit_invalid_bandwidth(tmp_path, measurement):
    a, b, invalid = (tmp_path / name for name in ("a-run1.csv", "b-run1.csv", "b-run2.csv"))
    a.write_text(HEADER + "A,read,4,128,default,4,4,20,20,20,1,ok\n")
    b.write_text(HEADER + "A,read,4,128,default,4,4,40,40,40,1,ok\n")
    invalid.write_text(HEADER + f"A,read,4,128,default,4,4,{measurement},40,40,1,ok\n")

    result = subprocess.run([sys.executable, str(SCRIPT), str(a), str(b), str(invalid)],
                            capture_output=True, text=True, timeout=10)

    assert result.returncode == 1
    assert "invalid gbs_median" in result.stderr and str(invalid) in result.stderr
    assert "Traceback" not in result.stderr
    assert "| 4 | 4 | 4 | 20.0 [20.0-20.0] | 40.0 [40.0-40.0] | 2.00 |" in result.stdout


def test_a_missing_bandwidth_cell_does_not_invent_a_ratio(tmp_path):
    a, b = (tmp_path / name for name in ("a-run1.csv", "b-run1.csv"))
    a.write_text(HEADER + "B,read,8,64,default,64,8,20,20,20,1,ok\n")
    b.write_text(HEADER + "B,read,8,64,default,64,8,nan,40,40,1,ok\n")

    result = subprocess.run([sys.executable, str(SCRIPT), str(a), str(b)],
                            capture_output=True, text=True, timeout=10)

    assert result.returncode == 1
    assert "| 8 | 64 | default | 20.0 [20.0-20.0] | - | - |" in result.stdout


def test_positive_real_runs_still_produce_a_comparison(tmp_path):
    a, b = (tmp_path / name for name in ("a-run1.csv", "b-run1.csv"))
    a.write_text(HEADER + "A,copy,4,128,default,4,4,2.05e1,20,21,1,ok\n")
    b.write_text(HEADER + "A,copy,4,128,default,4,4,41,40,42,1,ok\n")

    result = subprocess.run([sys.executable, str(SCRIPT), str(a), str(b)],
                            capture_output=True, text=True, timeout=10)

    assert result.returncode == 0 and not result.stderr
    assert "| 4 | 4 | 4 | 20.5 [20.5-20.5] | 41.0 [41.0-41.0] | 2.00 |" in result.stdout
