"""Summarize saved Vulkan CSV without running the benchmark."""

import subprocess
import sys
from pathlib import Path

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
