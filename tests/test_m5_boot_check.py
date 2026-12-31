"""Tests for scripts/ci/m5_boot_check.py and its workflow.

One test per observable contract of the M5 Max default-boot check: each
detection from its facts, the gate's recompute over the receipt's own flags,
the reboot proof (boot hash changed, uptime within bound, method honest), the
privacy rule (the collectors' Redactor finds nothing to strip), the EDID
reader's refusal to surface a serial, the exit-code precedence, and the
workflow's job graph (the gate is the verdict and nothing can skip it, PR
code never reaches the lab machine).

Stdlib unittest plus PyYAML for the workflow file; no network, no mlx, no
hardware: every path here runs on a dev box.
"""

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import m5_boot_check as mbc  # path import of the CI module

SCRIPT = ROOT / "scripts/ci/m5_boot_check.py"
WORKFLOW = ROOT / ".github/workflows/m5-boot.yml"


def good_receipt() -> dict:
    """A hardware receipt in its passing state (method systemctl-reboot)."""
    return {
        "schema": mbc.SCHEMA,
        "data_kind": "hardware",
        "host": {"placeholder": "m5_max"},
        "reboot": {"method": "systemctl-reboot", "commanded_by_ci": True},
        "boot": {"boot_hash": "aaaaaaaaaaaaaaaa", "uptime_s": 240.5,
                 "kernel": "7.3.0", "boot_time_utc": "2026-12-31T00:00:00+00:00"},
        "devices": {
            "wifi": {"phy_count": 1, "interfaces": [
                {"name": "wlan0", "operstate": "up", "up": True, "carrier": 1,
                 "driver": "brcmfmac"}]},
            "ethernet": {"interfaces": [
                {"name": "eth0", "operstate": "up", "carrier": 1,
                 "speed_mbps": 10000, "duplex": "full", "driver": "apple_eth"}]},
            "display": {"connectors": [
                {"connector": "card1-eDP-1", "status": "connected",
                 "enabled": "enabled", "preferred_mode": "3024x1964",
                 "mode_count": 1, "five_k_modes": [],
                 "edid": {"manufacturer": "APP", "model_year": 2026,
                          "monitor_name": None}},
                {"connector": "card1-DP-3", "status": "connected",
                 "enabled": "enabled", "preferred_mode": "5120x2880",
                 "mode_count": 2, "five_k_modes": ["5120x2880"],
                 "edid": {"manufacturer": "APP", "model_year": 2026,
                          "monitor_name": "StudioDisplay"}}]},
            "mlx_nax": {"data_kind": "hardware", "rc": 0,
                        "device": "Apple M5 Max (G17C B1)", "mlx_version": "0",
                        "numerical_result": "1.0", "matmul_size": 1024,
                        "compute_header_found": True,
                        "kernel_counts": {"Add": 2, "MatmulF16Coopmat16Nax": 1},
                        "nax_kernel_counts": {"MatmulF16Coopmat16Nax": 1},
                        "nax_dispatches": 1, "nax_env_knobs": {},
                        "provenance": "provenance: mlx 0 verified=match", "error_tail": []},
        },
        "detected": {"wifi": True, "ethernet": True, "display": True,
                     "mlx_nax": True},
    }


PRE = {"boot_hash": "0123456789abcdef"}


class DetectionTests(unittest.TestCase):
    def test_wifi_needs_a_phy_and_an_associated_interface(self):
        r = good_receipt()
        self.assertTrue(mbc.recompute_detected(r["devices"])["wifi"])
        r["devices"]["wifi"]["interfaces"][0]["operstate"] = "down"  # up, not associated
        self.assertFalse(mbc.recompute_detected(r["devices"])["wifi"])
        r["devices"]["wifi"]["interfaces"][0]["operstate"] = "up"
        r["devices"]["wifi"]["interfaces"][0]["up"] = False  # carrier without admin up
        self.assertFalse(mbc.recompute_detected(r["devices"])["wifi"])
        r["devices"]["wifi"]["interfaces"][0]["up"] = True
        r["devices"]["wifi"]["phy_count"] = 0
        self.assertFalse(mbc.recompute_detected(r["devices"])["wifi"])

    def test_ethernet_needs_carrier_up_and_a_gigabit_or_faster_link(self):
        r = good_receipt()
        eth = r["devices"]["ethernet"]["interfaces"][0]
        self.assertTrue(mbc.recompute_detected(r["devices"])["ethernet"])
        for field, value in (("carrier", 0), ("operstate", "down"),
                             ("speed_mbps", 100), ("speed_mbps", -1),
                             ("speed_mbps", None), ("driver", None)):
            old = eth[field]
            eth[field] = value
            self.assertFalse(mbc.recompute_detected(r["devices"])["ethernet"],
                             f"{field}={value!r} must fail the link")
            eth[field] = old
        eth["speed_mbps"] = 2500  # the USB adapter is a wired link too
        self.assertTrue(mbc.recompute_detected(r["devices"])["ethernet"])

    def test_display_needs_a_connected_connector_offering_5k(self):
        r = good_receipt()
        five_k = r["devices"]["display"]["connectors"][1]
        self.assertTrue(mbc.recompute_detected(r["devices"])["display"])
        five_k["status"] = "disconnected"
        self.assertFalse(mbc.recompute_detected(r["devices"])["display"])
        five_k["status"] = "connected"
        five_k["enabled"] = "disabled"  # no compositor: still detected
        self.assertTrue(mbc.recompute_detected(r["devices"])["display"])
        five_k["five_k_modes"] = []
        self.assertFalse(mbc.recompute_detected(r["devices"])["display"])

    def test_mlx_nax_needs_the_m5_device_a_nax_dispatch_no_knob_and_provenance(self):
        r = good_receipt()
        mlx = r["devices"]["mlx_nax"]
        self.assertTrue(mbc.recompute_detected(r["devices"])["mlx_nax"])
        for field, value in (("device", "Apple M1 Max"), ("device", None),
                             ("nax_dispatches", 0), ("provenance", None),
                             ("nax_env_knobs", {"MLX_OMARCHY_NAX": "1"})):
            old = mlx[field]
            mlx[field] = value
            self.assertFalse(mbc.recompute_detected(r["devices"])["mlx_nax"],
                             f"{field}={value!r} must fail")
            mlx[field] = old

    def test_nax_knobs_ignore_the_trace_tap(self):
        env = {"MLX_OMARCHY_TRACE_DISPATCH": "1", "MLX_DISABLE_COMPILE": "1",
               "MLX_OMARCHY_NAX": "1", "MLX_ENABLE_NAX_FASTPATH": "1",
               "VK_ICD_FILENAMES": "/x.json"}
        self.assertEqual(mbc.nax_knobs(env),
                         {"MLX_OMARCHY_NAX": "1", "MLX_ENABLE_NAX_FASTPATH": "1"})


class GateTests(unittest.TestCase):
    def test_complete_receipt_passes(self):
        self.assertEqual(mbc.check_receipt(good_receipt(), pre_reboot=PRE), [])

    def test_structural_defects_are_3(self):
        for mutate in (
                lambda r: r.__setitem__("schema", "other"),
                lambda r: r.__delitem__("boot"),
                lambda r: r["boot"].__setitem__("boot_hash", ""),
                lambda r: r["boot"].__setitem__("uptime_s", None),
                lambda r: r["devices"].__delitem__("display"),
                lambda r: r["devices"]["display"]["connectors"][1].pop("five_k_modes"),
                lambda r: r["devices"]["wifi"].__setitem__("phy_count", "1"),
                lambda r: r["devices"]["mlx_nax"].__setitem__("nax_env_knobs", []),
                lambda r: r["reboot"].__setitem__("method", "warm"),
                lambda r: r["detected"].pop("wifi")):
            r = good_receipt()
            mutate(r)
            findings = mbc.check_receipt(r, pre_reboot=PRE, allow_synthetic=True)
            self.assertTrue(findings and all(f.startswith("malformed") for f in findings),
                            findings)
            self.assertEqual(mbc.exit_code(findings), mbc.EXIT_MALFORMED)

    def test_synthetic_receipt_is_refused_unless_allowed(self):
        r = good_receipt()
        r["data_kind"] = "synthetic_self_test"
        findings = mbc.check_receipt(r, pre_reboot=PRE)
        self.assertEqual(mbc.exit_code(findings), mbc.EXIT_MALFORMED)
        self.assertEqual(mbc.check_receipt(r, pre_reboot=PRE, allow_synthetic=True), [])

    def test_flag_disagreeing_with_its_facts_is_4(self):
        r = good_receipt()
        r["devices"]["wifi"]["interfaces"][0]["operstate"] = "down"
        findings = mbc.check_receipt(r, pre_reboot=PRE)
        self.assertTrue(any("disagrees with its facts" in f for f in findings), findings)
        self.assertEqual(mbc.exit_code(findings), mbc.EXIT_NOT_DETECTED)

    def test_hand_edited_true_over_a_false_fact_cannot_pass(self):
        r = good_receipt()
        r["devices"]["mlx_nax"]["nax_dispatches"] = 0
        r["detected"]["mlx_nax"] = True
        findings = mbc.check_receipt(r, pre_reboot=PRE)
        self.assertEqual(mbc.exit_code(findings), mbc.EXIT_NOT_DETECTED)

    def test_each_missing_detection_is_4(self):
        for dev in mbc.DEVICES:
            r = good_receipt()
            r["detected"][dev] = False
            r["devices"] = {"wifi": r["devices"]["wifi"], "ethernet": r["devices"]["ethernet"],
                            "display": r["devices"]["display"], "mlx_nax": r["devices"]["mlx_nax"]}
            # Make the fact false as well so the flag agrees: the finding is "not detected".
            if dev == "wifi":
                r["devices"]["wifi"]["interfaces"][0]["operstate"] = "down"
            elif dev == "ethernet":
                r["devices"]["ethernet"]["interfaces"][0]["carrier"] = 0
            elif dev == "display":
                r["devices"]["display"]["connectors"][1]["five_k_modes"] = []
            else:
                r["devices"]["mlx_nax"]["nax_dispatches"] = 0
            findings = mbc.check_receipt(r, pre_reboot=PRE)
            self.assertEqual(findings, [f"{dev}: not detected"], findings)
            self.assertEqual(mbc.exit_code(findings), mbc.EXIT_NOT_DETECTED)

    def test_reboot_proof_needs_a_changed_boot_hash_and_a_fresh_uptime(self):
        same = {"boot_hash": good_receipt()["boot"]["boot_hash"]}
        r = good_receipt()
        findings = mbc.check_receipt(r, pre_reboot=same)
        self.assertEqual(mbc.exit_code(findings), mbc.EXIT_REBOOT_UNPROVEN)
        self.assertIn("reboot: boot hash unchanged since the reboot job", findings)
        self.assertTrue(any("no pre-reboot" in f for f in
                            mbc.check_receipt(r, pre_reboot=None)))
        stale = good_receipt()
        stale["boot"]["uptime_s"] = 1801
        findings = mbc.check_receipt(stale, pre_reboot=PRE)
        self.assertEqual(mbc.exit_code(findings), mbc.EXIT_REBOOT_UNPROVEN)
        self.assertEqual(mbc.check_receipt(stale, pre_reboot=PRE, max_uptime_s=3600), [])

    def test_external_reboot_uses_uptime_alone_and_is_labelled_not_commanded(self):
        r = good_receipt()
        r["reboot"] = {"method": "external", "commanded_by_ci": False}
        self.assertIs(r["reboot"]["commanded_by_ci"], False)
        self.assertEqual(mbc.check_receipt(r, pre_reboot=None), [])
        r["boot"]["uptime_s"] = 7200
        findings = mbc.check_receipt(r, pre_reboot=None)
        self.assertEqual(mbc.exit_code(findings), mbc.EXIT_REBOOT_UNPROVEN)

    def test_measure_only_is_5_unless_explicitly_accepted(self):
        r = good_receipt()
        r["reboot"] = {"method": "none", "commanded_by_ci": False}
        findings = mbc.check_receipt(r, pre_reboot=None)
        self.assertEqual(mbc.exit_code(findings), mbc.EXIT_REBOOT_UNPROVEN)
        self.assertEqual(mbc.check_receipt(r, pre_reboot=None, allow_stale_boot=True), [])

    def test_commanded_by_ci_must_follow_the_method(self):
        for method, commanded in (("systemctl-reboot", False),
                                  ("external", True), ("none", True)):
            r = good_receipt()
            r["reboot"] = {"method": method, "commanded_by_ci": commanded}
            findings = mbc.check_receipt(r, pre_reboot=PRE)
            self.assertEqual(mbc.exit_code(findings), mbc.EXIT_MALFORMED, findings)

    def test_exit_code_precedence(self):
        # A receipt that is both unproven and leaking reports the leak.
        self.assertEqual(mbc.exit_code(["reboot: x", "identity: y"]), mbc.EXIT_PRIVACY)
        self.assertEqual(mbc.exit_code(["reboot: x", "wifi: not detected"]),
                         mbc.EXIT_REBOOT_UNPROVEN)
        self.assertEqual(mbc.exit_code(["malformed: x", "reboot: y"]), mbc.EXIT_MALFORMED)
        self.assertEqual(mbc.exit_code([]), mbc.EXIT_OK)


class PrivacyTests(unittest.TestCase):
    def test_a_clean_receipt_has_nothing_to_redact(self):
        self.assertEqual(mbc.privacy_findings(good_receipt()), [])

    def test_host_identity_in_the_receipt_is_6(self):
        host = socket.gethostname()
        for plant in (
                lambda r: r["host"].__setitem__("note", f"see {host}"),
                lambda r: r["devices"]["ethernet"].__setitem__("peer", "192.0.2.1"),
                lambda r: r["devices"]["ethernet"].__setitem__("peer", "203.0.113.9"),
                lambda r: r["devices"]["ethernet"].__setitem__("gw", "fe80::1%eth0"),
                lambda r: r["devices"]["wifi"].__setitem__("addr", "00:11:22:33:44:55"),
                lambda r: r["host"].__setitem__("serial", "C02XY9876543"),
                lambda r: r["boot"].__setitem__("boot_hash", "0f0e0d0c-0b0a-0908-0706-050403020100")):
            r = good_receipt()
            plant(r)
            findings = mbc.check_receipt(r, pre_reboot=PRE, hostname=host)
            self.assertEqual(mbc.exit_code(findings), mbc.EXIT_PRIVACY, findings)
            self.assertTrue(findings[0].startswith("identity:"), findings)

    def test_placeholder_survives_a_runner_whose_user_is_runner(self):
        # GitHub-hosted runners run as user `runner` with hostnames like
        # fv-az1234-5; the Redactor's username and alias rules must find
        # nothing in the probe's own words (regression: `m5-boot-runner`).
        self.assertEqual(mbc.privacy_findings(
            good_receipt(), hostname="fv-az1234-5", username="runner"), [])
        self.assertEqual(mbc.privacy_findings(
            good_receipt(), hostname="m5max-lab-01", username="agent"), [])
        leaky = good_receipt()
        leaky["host"]["placeholder"] = "m5-boot-runner"
        self.assertEqual(mbc.exit_code(mbc.privacy_findings(
            leaky, hostname="fv-az1234-5", username="runner")), mbc.EXIT_PRIVACY)

    def test_boot_hash_is_a_digest_the_redactor_leaves_alone(self):
        a, b = mbc.boot_hash("0f0e0d0c-0b0a-0908-0706-050403020100"), \
            mbc.boot_hash("11111111-2222-3333-4444-555555555555")
        self.assertRegex(a, r"^[0-9a-f]{16}$")
        self.assertNotEqual(a, b)
        self.assertEqual(mbc.boot_hash("  abc  \n"), mbc.boot_hash("abc"))
        self.assertIsNone(mbc.boot_hash(""))
        self.assertIsNone(mbc.boot_hash(None))

    def test_edid_reader_never_surfaces_a_serial(self):
        edir = bytearray(128)
        edir[0:8] = mbc.EDID_HEADER
        edir[8:10] = bytes([0x06, 0x10])  # APP
        edir[12:16] = b"SERL"
        edir[16], edir[17] = 0xFF, 36
        edir[54 + 3:54 + 5] = b"\x00\xFF"  # serial descriptor: must be ignored
        edir[59:59 + 6] = b"SER123"
        facts = mbc.edid_facts(bytes(edir))
        self.assertEqual(facts, {"manufacturer": "APP", "model_year": 2026,
                                 "monitor_name": None})
        self.assertEqual(mbc.edid_facts(None),
                         {"manufacturer": None, "model_year": None, "monitor_name": None})
        self.assertEqual(mbc.edid_facts(b"\x00" * 128)["manufacturer"], None)

    def test_host_facts_carry_no_hostname_or_address(self):
        r = good_receipt()
        text = json.dumps(r["host"])
        self.assertNotIn(socket.gethostname(), text)
        self.assertEqual(mbc.privacy_findings(r), [])


class SysfsTests(unittest.TestCase):
    def test_virtual_and_wireless_interfaces_are_not_wired_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            net = Path(tmp) / "sys/class/net"
            for name, typ, driver in (("lo", "772", None), ("br0", "1", None),
                                      ("veth0", "1", None), ("eth0", "1", "nic"),
                                      ("wlan0", "1", "brcmfmac")):
                (net / name / "device").mkdir(parents=True)
                (net / name / "type").write_text(typ + "\n")
                (net / name / "operstate").write_text("up\n")
                (net / name / "carrier").write_text("1\n")
                (net / name / "speed").write_text("1000\n")
                if driver:
                    (Path(tmp) / "drivers" / driver).mkdir(parents=True)
                    (net / name / "device/driver").symlink_to(
                        f"../../../../drivers/{driver}")
            (net / "wlan0/phy80211").symlink_to("../../ieee80211/phy0")
            wired = mbc.ethernet_facts(tmp)["interfaces"]
            self.assertEqual([i["name"] for i in wired], ["eth0"])
            wifi = mbc.wifi_facts(tmp)["interfaces"]
            self.assertEqual([i["name"] for i in wifi], ["wlan0"])
            self.assertEqual(wifi[0]["driver"], "brcmfmac")


class CliTests(unittest.TestCase):
    """The documented exit codes, through the real CLI."""

    def gate(self, path: str, *extra: str) -> int:
        return subprocess.run([sys.executable, str(SCRIPT), "gate", "--receipt", path,
                               *extra], capture_output=True, text=True, check=False).returncode

    def test_missing_is_2_and_malformed_is_3(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.gate(os.path.join(tmp, "absent.json")), mbc.EXIT_MISSING)
            bad = Path(tmp) / "bad.json"
            bad.write_text("{")
            self.assertEqual(self.gate(str(bad)), mbc.EXIT_MALFORMED)

    def test_boot_subcommand_writes_a_label_the_gate_can_compare(self):
        # Over the fixture tree: macOS has no procfs, and the label must be
        # a pure function of the boot_id the kernel would publish.
        with tempfile.TemporaryDirectory() as tmp:
            root = mbc._fixture_root(Path(tmp))
            out = Path(tmp) / "pre.json"
            proc = subprocess.run([sys.executable, str(SCRIPT), "boot",
                                   "--root", str(root), "--out", str(out)],
                                  capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            facts = json.loads(out.read_text())
            self.assertEqual(facts["boot_hash"], mbc.boot_hash(
                "0f0e0d0c-0b0a-0908-0706-050403020100"))
            self.assertEqual(facts["uptime_s"], 240.5)
            self.assertEqual(facts["kernel"], "7.3.0-k114c-ARCH-m5-3in1r2")
            r = good_receipt()
            r["boot"]["boot_hash"] = facts["boot_hash"]
            self.assertEqual(mbc.exit_code(mbc.check_receipt(r, pre_reboot=facts)),
                             mbc.EXIT_REBOOT_UNPROVEN, "same boot must not pass")

    def test_self_test_and_negative_controls_pass(self):
        for flag in ("--self-test", "--negative-controls"):
            proc = subprocess.run([sys.executable, str(SCRIPT), flag],
                                  capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


class WorkflowTests(unittest.TestCase):
    data: ClassVar = None

    @classmethod
    def setUpClass(cls):
        try:
            import yaml
        except ImportError:  # pragma: no cover - pyyaml is in requirements-dev
            raise unittest.SkipTest("pyyaml not installed") from None
        cls.data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        cls.triggers = cls.data.get("on", cls.data.get(True))
        cls.jobs = cls.data["jobs"]

    def test_tooling_triggers_the_hosted_contracts(self):
        required = {
            ".github/workflows/m5-boot.yml",
            "scripts/ci/m5_boot_check.py",
            "scripts/bench_nax_decode_prefill.py",
            "scripts/mlx_provenance.py",
            "scripts/collect_common.py",
            "scripts/caps_sim_guard.py",
            "tests/test_m5_boot_check.py",
        }
        for event in ("pull_request", "push"):
            paths = set(self.triggers[event]["paths"])
            self.assertTrue(required <= paths, required - paths)

    def test_contracts_run_both_hosted_oses_with_every_control(self):
        job = self.jobs["contracts"]
        self.assertEqual(job["strategy"]["matrix"]["os"], ["ubuntu-24.04", "macos-15"])
        self.assertIs(job["strategy"]["fail-fast"], False)
        runs = "\n".join(s.get("run", "") for s in job["steps"])
        self.assertIn("--self-test", runs)
        self.assertIn("--negative-controls", runs)
        self.assertIn("tests.test_m5_boot_check", runs)
        self.assertNotIn("m5-max", json.dumps(job))
        # Without PyYAML this class skips as one and CI reads green with the
        # job graph unverified; neither hosted image ships it.
        self.assertIn("pip install pyyaml", runs)

    def test_hardware_jobs_are_dispatch_main_repo_pinned_and_needs_contracts(self):
        guard = ("github.event_name == 'workflow_dispatch' && "
                 "github.ref == 'refs/heads/main' && "
                 "github.repository == 'joshuaswarren/omarchy-mlx'")
        reboot, verify = self.jobs["reboot"], self.jobs["verify"]
        self.assertEqual(reboot["if"], guard)
        self.assertEqual(reboot["needs"], "contracts")
        for job in (reboot, verify):
            self.assertEqual(job["runs-on"], ["self-hosted", "linux", "arm64", "m5-max"])
            self.assertLessEqual(job["timeout-minutes"], 45)
        self.assertEqual(verify["needs"], "reboot")
        self.assertNotIn("if", verify, "verify follows reboot: skipped with it, never always()")

    def test_reboot_job_labels_then_reboots_only_for_systemctl_reboot(self):
        job = self.jobs["reboot"]
        runs = [s.get("run", "") for s in job["steps"]]
        self.assertIn("m5_boot_check.py boot --out", "\n".join(runs))
        reboot_steps = [s for s in job["steps"] if "systemctl reboot" in s.get("run", "")]
        self.assertEqual(len(reboot_steps), 1)
        self.assertEqual(reboot_steps[0]["if"], "inputs.reboot_method == 'systemctl-reboot'")
        self.assertIn("sudo -n true", reboot_steps[0]["run"])
        self.assertIn("--on-active", reboot_steps[0]["run"])
        for step in job["steps"]:
            if step.get("uses", "").startswith("actions/upload-artifact"):
                self.assertEqual(step["if"], "always()")
                self.assertEqual(step["with"]["if-no-files-found"], "error")

    def test_gate_is_the_last_step_and_nothing_can_skip_it(self):
        job = self.jobs["verify"]
        gate = job["steps"][-1]
        self.assertEqual(gate["if"], "always()")
        self.assertIn("m5_boot_check.py gate", gate["run"])
        self.assertIn("--pre-reboot", gate["run"])
        self.assertNotIn("--allow-synthetic", gate["run"])
        self.assertNotIn("--allow-stale-boot", gate["run"])
        self.assertNotIn("sudo", "\n".join(s.get("run", "") for s in job["steps"]))

    def test_concurrency_never_cancels_a_hardware_run(self):
        self.assertIs(self.data["concurrency"]["cancel-in-progress"], False)

    def test_inputs_reach_the_shell_only_inside_quotes(self):
        seen = 0
        for job in ("reboot", "verify"):
            for step in self.jobs[job]["steps"]:
                for line in step.get("run", "").splitlines():
                    for m in re.finditer(r"\$\{\{ inputs\.[a-z_]+ \}\}", line):
                        seen += 1
                        self.assertTrue(line[m.start() - 1] == '"' and line[m.end()] == '"',
                                        f"unquoted input interpolation: {line.strip()}")
        self.assertGreaterEqual(seen, 2)


if __name__ == "__main__":
    unittest.main()
