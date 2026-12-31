"""tools/vkbw/g04_gate.py: receipt validation and the 5% CI gate.

Builds a tiny synthetic receipt (two vkbw CSVs + result.json + SHA256SUMS),
then checks the validate path re-derives the median and rejects tampering,
and the assert path passes within tolerance and fails beyond it.
"""
import importlib.util
import json
import subprocess
import sys

REPO = __import__("pathlib").Path(__file__).resolve().parent.parent
SCRIPT = REPO / "tools" / "vkbw" / "g04_gate.py"

spec = importlib.util.spec_from_file_location("g04_gate", SCRIPT)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

HEADER = ("# vkbw device: Apple M5 Max (G17C B1) (integrated)\n"
          "# driver: Borealis Mesa 27.0.0-devel (git-d3ab9bb2a0), Borealis | api 1.4.370\n"
          "suite,op,width_bytes,wg,subgroup,size_mib,stride_bytes,"
          "gbs_median,gbs_min,gbs_max,ms_per_pass,check\n")


def run_gate(*argv):
    return subprocess.run([sys.executable, str(SCRIPT), *argv],
                          capture_output=True, text=True, check=False)


def make_csv(path, peaks, device="Apple M5 Max (G17C B1) (integrated)"):
    lines = [f"# vkbw device: {device}\n",
             "# driver: Borealis Mesa 27.0.0-devel, Borealis | api 1.4.370\n", HEADER]
    # 46 rows like the archived receipt: 38 reads + 8 copies at 512 MiB.
    for i in range(38):
        gbs = peaks[i % len(peaks)]
        lines.append(f"A,read,2,128,default,512,{2 * (i + 1)},{gbs},"
                     f"{gbs - 5},{gbs + 5},1.0,ok\n")
    for i in range(8):
        lines.append(f"A,copy,2,128,default,512,{2 * (i + 1)},400.0,"
                     f"395.0,405.0,1.0,ok\n")
    path.write_text("".join(lines))


def make_receipt(tmp_path, peaks, spec_gbps=614.0, measured=None):
    for run, peak in enumerate(peaks, 1):
        make_csv(tmp_path / f"m5-bandwidth-run{run}.csv", [peak])
    rows = [46, 46]
    import statistics
    median = round(statistics.median(peaks), 2)
    result = {
        "goal_id": "G04", "runs": len(peaks),
        "measured_gbps": measured if measured is not None else median,
        "theoretical_gbps": spec_gbps,
        "percent_of_spec": round(100 * (measured or median) / spec_gbps, 1),
    }
    (tmp_path / "result.json").write_text(json.dumps(result) + "\n")
    sums = tmp_path / "SHA256SUMS"
    import hashlib
    entries = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
               for p in sorted(tmp_path.iterdir())]
    sums.write_text("".join(entries))
    return result, rows


def test_validate_passes_on_a_consistent_receipt(tmp_path):
    make_receipt(tmp_path, [500.0, 510.0])
    proc = run_gate("validate", str(tmp_path))
    assert proc.returncode == 0, proc.stderr
    assert "505.00 GB/s" in proc.stdout


def test_validate_rejects_tampered_result(tmp_path):
    make_receipt(tmp_path, [500.0, 510.0], measured=999.0)
    proc = run_gate("validate", str(tmp_path))
    assert proc.returncode == 1
    assert "measured_gbps" in proc.stderr


def test_validate_rejects_bad_checksum(tmp_path):
    make_receipt(tmp_path, [500.0, 510.0])
    csv = tmp_path / "m5-bandwidth-run1.csv"
    csv.write_text(csv.read_text().replace("500.0", "900.0"))
    proc = run_gate("validate", str(tmp_path))
    assert proc.returncode == 1


def test_validate_rejects_wrong_goal_id(tmp_path):
    result, _ = make_receipt(tmp_path, [500.0, 510.0])
    path = tmp_path / "result.json"
    bad = dict(result, goal_id="G99")
    path.write_text(json.dumps(bad) + "\n")
    sums = tmp_path / "SHA256SUMS"
    import hashlib
    lines = [line for line in sums.read_text().splitlines(True)
             if "result.json" not in line]
    lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  "
                 f"result.json\n")
    sums.write_text("".join(lines))
    proc = run_gate("validate", str(tmp_path))
    assert proc.returncode == 1


def test_assert_passes_within_five_percent(tmp_path):
    ref = tmp_path / "ref.json"
    fresh = tmp_path / "fresh.json"
    ref.write_text(json.dumps({"measured_gbps": 563.65}) + "\n")
    fresh.write_text(json.dumps({"measured_gbps": 563.65 * 1.04,
                                 "percent_of_spec": 95.5,
                                 "theoretical_gbps": 614,
                                 "device": "Apple M5 Max"}) + "\n")
    proc = run_gate("assert", str(fresh), "--ref", str(ref), "--tol-pct", "5")
    assert proc.returncode == 0, proc.stderr
    assert "PASS" in proc.stdout
    assert "614 GB/s" in proc.stdout


def test_assert_fails_beyond_five_percent(tmp_path):
    ref = tmp_path / "ref.json"
    fresh = tmp_path / "fresh.json"
    ref.write_text(json.dumps({"measured_gbps": 563.65}) + "\n")
    fresh.write_text(json.dumps({"measured_gbps": 400.0,
                                 "percent_of_spec": 65.1,
                                 "theoretical_gbps": 614,
                                 "device": "Apple M5 Max"}) + "\n")
    proc = run_gate("assert", str(fresh), "--ref", str(ref), "--tol-pct", "5")
    assert proc.returncode == 1
    assert "29.0%" in proc.stderr


def test_assert_rejects_non_finite_measurement(tmp_path):
    ref = tmp_path / "ref.json"
    fresh = tmp_path / "fresh.json"
    ref.write_text(json.dumps({"measured_gbps": 563.65}) + "\n")
    fresh.write_text(json.dumps({"measured_gbps": None,
                                 "percent_of_spec": 0,
                                 "theoretical_gbps": 614}) + "\n")
    proc = run_gate("assert", str(fresh), "--ref", str(ref))
    assert proc.returncode == 1
    assert "measured_gbps" in proc.stderr
