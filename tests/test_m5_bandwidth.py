"""tools/vkbw/m5_bandwidth.py: M5 Max bandwidth as a percentage of spec.

Pure parsing/formatting pins, plus a fake-vkbw subprocess case that checks the
CLI refuses a device other than the requested M5 Max.
"""
import importlib.util
import json
import stat
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "tools" / "vkbw" / "m5_bandwidth.py"
HEADER = ("# vkbw device: Apple M5 Max (G17C B1) (integrated)\n"
          "# driver: Borealis Mesa 27.0.0-devel (git-d3ab9bb2a0), Borealis | api 1.4.370\n"
          "suite,op,width_bytes,wg,subgroup,size_mib,stride_bytes,gbs_median,gbs_min,gbs_max,ms_per_pass,check\n")

spec = importlib.util.spec_from_file_location("m5_bandwidth", SCRIPT)
mb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mb)


def test_parse_listing_and_find_m5_device():
    listing = ("0: Apple M5 Max (G17C B1) (integrated) api 1.4.370\n"
               "1: llvmpipe (LLVM 23.1.7, 128 bits) (cpu) api 1.4.363\n")
    devices = mb.parse_listing(listing)
    assert devices[0][:3] == (0, "Apple M5 Max (G17C B1)", "integrated")
    assert mb.find_device(listing, "Apple M5 Max") == 0
    assert mb.find_device(listing, "llvmpipe") == 1


def test_find_device_refuses_a_non_m5_machine():
    listing = "0: llvmpipe (LLVM 23.1.7, 128 bits) (cpu) api 1.4.363\n"
    with pytest.raises(ValueError, match="Apple M5 Max"):
        mb.find_device(listing, "Apple M5 Max")


def test_parse_csv_rejects_a_failed_checksum(tmp_path):
    p = tmp_path / "run.csv"
    p.write_text(HEADER + "A,read,16,128,default,512,16,577.0,570,580,1,ok\n"
                          "A,read,4,128,default,512,4,900.0,900,900,1,BAD\n")
    with pytest.raises(ValueError, match="checksum failed"):
        mb.parse_csv(p)


@pytest.mark.parametrize("value", ["nan", "inf", "0", "-3", "not-a-number", ""])
def test_parse_csv_rejects_an_invalid_bandwidth(tmp_path, value):
    p = tmp_path / "run.csv"
    p.write_text(HEADER + f"A,read,16,128,default,512,16,{value},570,580,1,ok\n")
    with pytest.raises(ValueError, match="invalid gbs_median"):
        mb.parse_csv(p)


def test_peak_and_percent_of_spec(tmp_path):
    p = tmp_path / "run.csv"
    p.write_text(HEADER + "A,read,16,128,default,512,16,571.0,560,580,1,ok\n"
                          "A,read,16,128,default,512,16,577.0,570,581,1,ok\n"
                          "A,copy,16,128,default,512,16,527.0,520,530,2,ok\n")
    _meta, rows = mb.parse_csv(p)
    r = mb.peak_by_op(rows, "read")
    assert r["gbs_median"] == 577.0
    s = mb.summarize_peak([571.0, 577.0, 580.0], 614.0)
    assert s["median"] == 577.0
    assert s["min"] == 571.0 and s["max"] == 580.0
    assert s["pct"] == pytest.approx(577.0 / 614.0 * 100.0)
    assert "load 16 B" in mb.format_explanation(r)


def _fake_vkbw(path, device_name):
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "if '--list' in sys.argv:\n"
        f"    print('0: {device_name} (integrated) api 1.4.370')\n"
        "    print('1: llvmpipe (LLVM 23.1.7, 128 bits) (cpu) api 1.4.363')\n"
        "    sys.exit(0)\n"
        "csv = sys.argv[sys.argv.index('--csv') + 1]\n"
        "open(csv, 'w').write("
        "'# vkbw device: " + device_name + " (integrated)\\n'\n"
        "'# driver: test driver | api 1.4.370\\n'\n"
        "'suite,op,width_bytes,wg,subgroup,size_mib,stride_bytes,gbs_median,gbs_min,gbs_max,ms_per_pass,check\\n'\n"
        "'A,read,16,128,default,512,16,577.0,570,580,1,ok\\n')\n"
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def test_cli_refuses_a_non_m5_device(tmp_path):
    fake = tmp_path / "vkbw"
    _fake_vkbw(fake, "llvmpipe")
    proc = mb.subprocess.run(
        [sys.executable, str(SCRIPT), "--vkbw", str(fake), "--runs", "1"],
        capture_output=True, text=True, check=False)
    assert proc.returncode == 2
    assert "matches 'Apple M5 Max'" in proc.stderr


def test_cli_reports_percentage_on_the_matching_device(tmp_path):
    fake = tmp_path / "vkbw"
    _fake_vkbw(fake, "Apple M5 Max (G17C B1)")
    out = tmp_path / "csv"
    proc = mb.subprocess.run(
        [sys.executable, str(SCRIPT), "--vkbw", str(fake), "--runs", "1",
         "--out-dir", str(out)],
        capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert f"read peak: 577.0 GB/s = {577.0 / 614.0 * 100:.1f}% of spec" in proc.stdout
    assert "device: Apple M5 Max (G17C B1) (integrated)" in proc.stdout
    assert (out / "m5-bandwidth-run1.csv").exists()

def test_cli_writes_a_g04_result_receipt(tmp_path):
    fake = tmp_path / "vkbw"
    _fake_vkbw(fake, "Apple M5 Max (G17C B1)")
    out = tmp_path / "csv"
    receipt = tmp_path / "receipts" / "result.json"
    proc = mb.subprocess.run(
        [sys.executable, str(SCRIPT), "--vkbw", str(fake), "--runs", "1",
         "--out-dir", str(out), "--json", str(receipt)],
        capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(receipt.read_text())
    assert result["goal_id"] == "G04"
    assert result["measured_gbps"] == 577.0
    assert result["theoretical_gbps"] == 614.0
    assert result["percent_of_spec"] == round(577.0 / 614.0 * 100, 1)
    assert result["buffer_mib"] == 512
    assert result["runs"] == 1
