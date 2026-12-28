"""G42 harness contracts, using synthetic fio output, no storage benchmark."""

import hashlib
import json
import plistlib
import runpy
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "bench/nvme-fio-parity"
bench = runpy.run_path(str(SCRIPT))


def fixture(side, rate):
    meta = {
        "os": "Darwin" if side == "macos" else "Linux",
        "version": "27.2.1" if side == "macos" else "test-kernel",
        "model": "M6 Mac mini",
        "ssd": "APPLE SSD TEST",
        "machine_sha256": "a" * 64,
        "commit": "b" * 40,
        "fio_version": "fio-3.43",
        "fio_sha256": ("c" if side == "macos" else "d") * 64,
        "idle_seconds": 10,
        "command": bench["fio_command"](),
    }
    data = {"fio version": meta["fio_version"], "global options": bench["GLOBAL"].copy(), "jobs": []}
    for options in bench["JOBS"]:
        job = {"jobname": options["name"], "job options": options.copy(), "error": 0}
        direction = "read" if options["rw"].endswith("read") else "write"
        key = "bw_bytes" if options["bs"] == "1m" else "iops"
        job[direction] = {"runtime": 10000, "io_bytes": 2**31, "short_ios": 0, key: rate}
        data["jobs"].append(job)
    return meta, data


def encode(meta, data):
    raw = json.dumps(data, indent=1).encode() + b"\n"
    meta["raw_sha256"] = hashlib.sha256(raw).hexdigest()
    return meta, raw


class NvmeParity(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "result"
        self.mac = fixture("macos", 1000)
        self.linux = fixture("linux", 1123)

    def replay(self, expected):
        for side, capture in (("macos", self.mac), ("linux", self.linux)):
            meta, raw = encode(*capture)
            (self.root / f"{side}.json").write_text(json.dumps(meta))
            (self.root / f"{side}.fio.json").write_bytes(raw)
        result = subprocess.run(
            [str(SCRIPT), "--baseline", self.root, "--linux", self.root, "--out", self.out],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(result.returncode, expected, result.stderr)
        if expected == 2:
            self.assertFalse(self.out.exists())
            return result.stderr
        receipt = json.loads((self.out / "receipt.json").read_bytes())
        self.assertEqual(receipt, json.loads(result.stdout))
        for side in ("macos", "linux"):
            attachment = receipt["attachments"][side]
            meta = json.loads((self.out / attachment["metadata"]).read_bytes())
            self.assertNotIn("machine_sha256", meta)
            raw = (self.out / attachment["raw"]).read_bytes()
            self.assertEqual(raw, (self.root / f"{side}.fio.json").read_bytes())
            self.assertEqual(attachment["sha256"], hashlib.sha256(raw).hexdigest())
        return receipt

    def test_inclusive_per_job_gate_and_raw_attachments(self):
        receipt = self.replay(0)
        self.assertTrue(receipt["passed"])
        self.assertEqual(receipt["target_percent"], 112.3)
        self.assertEqual(
            {k: v["metric"] for k, v in receipt["results"].items()},
            {
                "seq-read": "bw_bytes",
                "seq-write": "bw_bytes",
                "rand-read": "iops",
                "rand-write": "iops",
            },
        )
        for row in receipt["results"].values():
            self.assertEqual(row["percent"], 112.3)

    def test_one_unrounded_miss_fails_even_with_other_wins(self):
        self.linux[1]["jobs"][1]["read"]["bw_bytes"] = 2000
        self.linux[1]["jobs"][4]["write"]["iops"] = 1122.99999
        receipt = self.replay(1)
        self.assertFalse(receipt["passed"])
        self.assertFalse(receipt["results"]["rand-write"]["passed"])

    def test_wrong_denominator(self):
        for field, value in (
            ("version", "27.2"),
            ("os", "Linux"),
            ("machine_sha256", "0" * 64),
            ("ssd", "APPLE SSD OTHER"),
            ("fio_sha256", self.linux[0]["fio_sha256"]),
        ):
            with self.subTest(field=field):
                self.mac = fixture("macos", 1000)
                self.mac[0][field] = value
                self.replay(2)

    def test_short_wrong_or_failed_jobs_never_pass(self):
        for change in (
            lambda data: data["jobs"].pop(),
            lambda data: data["jobs"][0]["write"].update(io_bytes=0),
            lambda data: data["jobs"][2].update(error=5),
            lambda data: data["jobs"][3]["job options"].update(bs="8k"),
            lambda data: data["global options"].update(direct="0"),
            lambda data: data["jobs"][1]["read"].update(runtime=100),
            lambda data: data["jobs"][2]["write"].update(short_ios=1),
            lambda data: data["jobs"][3]["read"].update(iops=float("nan")),
            lambda data: data["jobs"][3]["read"].update(iops=0),
        ):
            meta, data = fixture("macos", 1000)
            change(data)
            with self.subTest(change=change), self.assertRaises(ValueError):
                bench["Capture"](*encode(meta, data))

    def test_raw_attachment_must_match_digest(self):
        meta, raw = encode(*self.mac)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            bench["Capture"](meta, raw + b" ")

    @patch("platform.machine", return_value="arm64")
    def test_mac_discovery_checks_physical_store_and_redacts_serial(self, _machine):
        disk = {
            "Internal": True,
            "SolidState": True,
            "BusProtocol": "Apple Fabric",
            "MediaName": "APPLE SSD TEST",
        }
        responses = [
            b"27.2.1",
            b"Mac18,5",
            plistlib.dumps([{"IOPlatformSerialNumber": "PRIVATE"}]),
            b"/dev/disk3s5 1 2 3 4 /",
            plistlib.dumps({"APFSPhysicalStores": [{"APFSPhysicalStore": "disk0s2"}]}),
            plistlib.dumps({"ParentWholeDisk": "disk0"}),
            plistlib.dumps(disk),
        ]
        with (
            patch("platform.system", return_value="Darwin"),
            patch("subprocess.check_output", side_effect=responses),
        ):
            host = bench["identify"](self.root)
        self.assertNotIn("PRIVATE", str(host))
        self.assertEqual(host["ssd"], "APPLE SSD TEST")
        disk["Internal"] = False
        responses[-1] = plistlib.dumps(disk)
        with (
            patch("platform.system", return_value="Darwin"),
            patch("subprocess.check_output", side_effect=responses),
            self.assertRaisesRegex(ValueError, "internal"),
        ):
            bench["identify"](self.root)

    def test_capture_only_writes_inside_disposable_directory_and_cleans_on_failure(self):
        host = {"os": "Linux", "filesystem": "btrfs"}
        payload = self.root / "payload"
        payload.write_text("untouched")

        def fail(args, cwd, timeout):
            self.assertEqual(Path(cwd).parent, self.root)
            self.assertEqual((Path(cwd) / "payload").stat().st_size, 2**31)
            self.assertIn("--allow_file_create=0", args)
            self.assertIn("--filename=payload", args)
            self.assertIn("--direct=1", args)
            self.assertEqual(args.count("--stonewall"), 4)
            self.assertEqual(args.count("--bs=4k"), 2)
            self.assertEqual(args.count("--bs=1m"), 3)
            raise subprocess.TimeoutExpired(args, timeout)

        with (
            patch.dict(
                bench["capture"].__globals__,
                identify=lambda work: host,
                command=lambda *args: "fio-3.43",
                server_activity=dict,
                LOCKS=(),
            ),
            patch("shutil.which", return_value=str(SCRIPT)),
            patch("time.sleep"),
            patch("shutil.disk_usage") as usage,
            patch("subprocess.check_output", side_effect=fail),
            self.assertRaises(subprocess.TimeoutExpired),
        ):
            usage.return_value.free = 8 * 2**30
            bench["capture"](self.root, "a" * 40, None)
        self.assertEqual(list(self.root.iterdir()), [payload])
        self.assertEqual(payload.read_text(), "untouched")


if __name__ == "__main__":
    unittest.main()
