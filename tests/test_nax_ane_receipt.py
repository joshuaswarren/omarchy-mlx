"""Tests for scripts/ci/nax_ane_receipt.py and its workflow.

One test per observable contract of the CI receipt gate: the rate rule, the
ANE default-enabled flag as a function of its facts, the assembler's
refusals, the gate's exit codes (in-process and through the real CLI), the
leg's host/model facts (no hostname, no absolute path), and the workflow's
job graph (the gate is the verdict and nothing can skip it).

Stdlib unittest plus PyYAML for the workflow file; no network, no mlx, no
hardware: every path here runs on a dev box.
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import nax_ane_receipt as nar  # noqa: E402 - path import of the CI module

SCRIPT = ROOT / "scripts/ci/nax_ane_receipt.py"
WORKFLOW = ROOT / ".github/workflows/nax-ane-bench.yml"


def assemble(nax_leg, ane_leg, tmp, name="receipt.json", kind="synthetic_self_test"):
    """Assemble two leg dicts (or None for a missing file) into a receipt."""
    d = Path(tmp)
    args = {"out": str(d / name), "data_kind": kind}
    for key, leg in (("nax", nax_leg), ("ane", ane_leg)):
        if leg is None:
            args[key] = str(d / f"missing-{key}.json")
        else:
            p = d / f"{key}.json"
            p.write_text(json.dumps(leg))
            args[key] = str(p)
    with contextlib.redirect_stdout(io.StringIO()):
        rc = nar.command_assemble(argparse_ns(args))
    return rc, (d / name)


def argparse_ns(values):
    return mock.Mock(**values)


def gate(receipt_path, allow_synthetic=False):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        rc = nar.gate_file(Path(receipt_path), allow_synthetic=allow_synthetic,
                           quiet=True)
    return rc, err.getvalue()


class RateRuleTests(unittest.TestCase):
    def test_only_positive_finite_numbers_are_rates(self):
        for good in (1, 47.31, 0.5):
            with self.subTest(value=good):
                self.assertTrue(nar.is_rate(good))
        for bad in (True, False, "47.31", None, 0, -1.0, float("nan"),
                    float("inf"), float("-inf"), [1.0], {"v": 1.0}):
            with self.subTest(value=bad):
                self.assertFalse(nar.is_rate(bad))


class AneFlagTests(unittest.TestCase):
    FACTS: ClassVar[dict] = {"placed_env": None, "smoke": {"ane": "match"},
                             "busy_ns_delta": 40}

    def test_true_only_with_all_three_facts(self):
        flag, basis = nar.ane_default_enabled(self.FACTS)
        self.assertTrue(flag)
        self.assertEqual(len(basis), 3)

    def test_each_missing_fact_flips_the_flag(self):
        for broken in ({"placed_env": "AC"}, {"placed_env": ""},
                       {"smoke": {"ane": "absent"}}, {"smoke": {"ane": "mismatch"}},
                       {"smoke": {"ane": "unavailable"}}, {"smoke": None},
                       {"busy_ns_delta": 0}, {"busy_ns_delta": -5},
                       {"busy_ns_delta": None}, {"busy_ns_delta": True},
                       {"busy_ns_delta": 1.5}):
            with self.subTest(broken=broken):
                flag, _ = nar.ane_default_enabled({**self.FACTS, **broken})
                self.assertFalse(flag)
        self.assertFalse(nar.ane_default_enabled(None)[0])


class AssembleTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

    def test_complete_legs_yield_headlines_and_facts(self):
        rc, path = assemble(nar.synthetic_leg("mlx_nax"), nar.synthetic_leg("ane"), self.tmp)
        self.assertEqual(rc, nar.EXIT_OK)
        paths = json.loads(path.read_text())["paths"]
        self.assertEqual(paths["mlx_nax"]["decode_tok_s"], 1.25)  # median of 1.0, 1.5
        self.assertEqual(paths["mlx_nax"]["prefill_tok_s"], 2.0)
        self.assertIs(paths["mlx_nax"]["nax_verified"], True)
        self.assertIs(paths["mlx_nax"]["default_enabled"], True)
        self.assertIs(paths["ane"]["default_enabled"], True)
        self.assertEqual(paths["ane"]["facts"], {
            "placed_env": None, "ane_smoke": "match", "ane_busy_ns_delta": 40})
        # rows ride along verbatim with their context and digest
        self.assertEqual([r["ctx"] for r in paths["ane"]["rows"]], [128, 512])

    def test_missing_leg_is_written_as_not_run(self):
        rc, path = assemble(nar.synthetic_leg("mlx_nax"), None, self.tmp, kind="hardware")
        self.assertEqual(rc, nar.EXIT_OK)
        entry = json.loads(path.read_text())["paths"]["ane"]
        self.assertIs(entry["ran"], False)
        self.assertIn("leg artifact missing", entry["reason"])

    def test_no_leg_at_all_refuses_to_write(self):
        rc, path = assemble(None, None, self.tmp, name="none.json")
        self.assertEqual(rc, nar.EXIT_MISSING)
        self.assertFalse(path.exists())

    def test_nonzero_harness_exit_refuses_the_path_even_with_rows(self):
        leg = nar.synthetic_leg("ane")
        leg["harness_rc"] = 3
        leg["harness_tail"] = ["REQUIRED NAX kernels did not appear"]
        _, path = assemble(nar.synthetic_leg("mlx_nax"), leg, self.tmp)
        entry = json.loads(path.read_text())["paths"]["ane"]
        self.assertIs(entry["ran"], False)
        self.assertIn("harness exit 3", entry["reason"])
        self.assertIn("REQUIRED NAX", entry["reason"])

    def test_a_bad_row_refuses_the_path_by_name(self):
        for row_value in (float("nan"), None, True, 0, "12"):
            leg = nar.synthetic_leg("ane")
            leg["rows"][1]["prefill_tps"] = row_value
            with self.subTest(value=row_value):
                rc, path = assemble(nar.synthetic_leg("mlx_nax"), leg, self.tmp)
                self.assertEqual(rc, nar.EXIT_OK)
                entry = json.loads(path.read_text())["paths"]["ane"]
                self.assertIs(entry["ran"], False)
                self.assertIn("row 1", entry["reason"])
                self.assertIn("prefill_tps", entry["reason"])

    def test_leg_labelled_for_the_other_path_is_refused(self):
        _, path = assemble(nar.synthetic_leg("mlx_nax"),
                           nar.synthetic_leg("mlx_nax"), self.tmp)
        entry = json.loads(path.read_text())["paths"]["ane"]
        self.assertIs(entry["ran"], False)
        self.assertIn("not 'ane'", entry["reason"])

    def test_receipt_is_valid_json_with_no_nan_token(self):
        leg = nar.synthetic_leg("ane")
        leg["ane"]["busy_ns_delta"] = None
        _, path = assemble(nar.synthetic_leg("mlx_nax"), leg, self.tmp)
        text = path.read_text()
        self.assertNotIn("NaN", text)
        self.assertIsNone(json.loads(text)["paths"]["ane"]["facts"]["ane_busy_ns_delta"])


class GateTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        _, self.good = assemble(nar.synthetic_leg("mlx_nax"),
                                nar.synthetic_leg("ane"), self.tmp)
        self.base = json.loads(self.good.read_text())

    def gate(self, mutate=None, allow_synthetic=True, name="planted.json"):
        receipt = json.loads(json.dumps(self.base))
        if mutate:
            mutate(receipt)
        p = self.tmp / name
        p.write_text(json.dumps(receipt))
        return gate(p, allow_synthetic=allow_synthetic)

    def test_complete_receipt_passes(self):
        self.assertEqual(self.gate()[0], nar.EXIT_OK)

    def test_missing_receipt_is_2(self):
        self.assertEqual(gate(self.tmp / "absent.json")[0], nar.EXIT_MISSING)

    def test_synthetic_receipt_is_refused_without_the_flag(self):
        self.assertEqual(self.gate(allow_synthetic=False)[0], nar.EXIT_MALFORMED)

    def test_structural_defects_are_3(self):
        def drop_path(key):
            return lambda r: r["paths"].pop(key)
        def set_path(key, field, value):
            return lambda r: r["paths"][key].update({field: value})
        defects = {
            "schema": lambda r: r.update(schema="x.v1"),
            "data_kind": lambda r: r.update(data_kind="guess"),
            "source_commit": lambda r: r.pop("source_commit"),
            "paths": lambda r: r.pop("paths"),
            "mlx_nax missing": drop_path("mlx_nax"),
            "ane missing": drop_path("ane"),
            "ane label": set_path("ane", "label", "mlx_nax"),
            "ane not run": lambda r: r["paths"]["ane"].update(ran=False, reason="x"),
            "ane decode null": set_path("ane", "decode_tok_s", None),
            "ane prefill nan": set_path("ane", "prefill_tok_s", float("nan")),
            "ane decode bool": set_path("ane", "decode_tok_s", True),
            "ane decode string": set_path("ane", "decode_tok_s", "1.25"),
            "ane decode zero": set_path("ane", "decode_tok_s", 0),
            "nax prefill inf": set_path("mlx_nax", "prefill_tok_s", float("inf")),
            "nax unverified": set_path("mlx_nax", "nax_verified", False),
            "nax provenance": set_path("mlx_nax", "provenance", "provenance: v=unverified"),
            "ane provenance": set_path("ane", "provenance", None),
        }
        for name, mutate in defects.items():
            with self.subTest(defect=name):
                self.assertEqual(self.gate(mutate)[0], nar.EXIT_MALFORMED, name)

    def test_ane_not_default_enabled_is_4(self):
        defects = {
            "flag false": lambda r: r["paths"]["ane"].update(default_enabled=False),
            "flag missing": lambda r: r["paths"]["ane"].pop("default_enabled"),
            "flag truthy string": lambda r: r["paths"]["ane"].update(default_enabled="true"),
            "flag true, no facts": lambda r: r["paths"]["ane"].pop("facts"),
            "flag true, placed env set": lambda r: r["paths"]["ane"]["facts"].update(placed_env="AC"),
            "flag true, smoke absent": lambda r: r["paths"]["ane"]["facts"].update(ane_smoke="absent"),
            "flag true, busy delta zero": lambda r: r["paths"]["ane"]["facts"].update(ane_busy_ns_delta=0),
            "flag true, busy delta null": lambda r: r["paths"]["ane"]["facts"].update(ane_busy_ns_delta=None),
        }
        for name, mutate in defects.items():
            with self.subTest(defect=name):
                rc, err = self.gate(mutate)
                self.assertEqual(rc, nar.EXIT_ANE_NOT_DEFAULT, name)
                self.assertIn("ANE", err)

    def test_ane_flag_disagreeing_with_its_facts_fails_4(self):
        # The assembler wrote false (delta 0); a hand-set true must not pass.
        def plant(r):
            r["paths"]["ane"]["default_enabled"] = True
            r["paths"]["ane"]["facts"]["ane_busy_ns_delta"] = 0
        self.assertEqual(self.gate(plant)[0], nar.EXIT_ANE_NOT_DEFAULT)

    def test_not_json_is_3(self):
        p = self.tmp / "junk.json"
        p.write_text("{")
        self.assertEqual(gate(p)[0], nar.EXIT_MALFORMED)


class CliTests(unittest.TestCase):
    """Exit codes a job actually sees, through the real CLI."""

    def run_cli(self, *argv):
        return subprocess.run([sys.executable, str(SCRIPT), *argv],
                              capture_output=True, text=True, check=False, timeout=300)

    def test_self_test_exits_0(self):
        proc = self.run_cli("--self-test")
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("checks passed", proc.stdout)

    def test_negative_controls_exits_0(self):
        proc = self.run_cli("--negative-controls")
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("cases as documented", proc.stdout)
        # every case line is a control verdict; none may be the control's own FAIL
        self.assertNotIn("negative-controls: FAIL", proc.stdout)
        self.assertIn("negative-controls: ok   want 2 got 2", proc.stdout)
        self.assertIn("negative-controls: ok   want 4 got 4", proc.stdout)

    def test_gate_without_receipt_is_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = self.run_cli("gate", "--receipt", os.path.join(tmp, "nope.json"))
        self.assertEqual(proc.returncode, nar.EXIT_MISSING)
        self.assertIn("receipt missing", proc.stderr)

    def test_no_subcommand_is_3_with_usage(self):
        proc = self.run_cli()
        self.assertEqual(proc.returncode, nar.EXIT_MALFORMED)
        self.assertIn("usage:", proc.stderr)

    def test_leg_refuses_unknown_path_before_touching_anything(self):
        # argparse's usage error (exit 2) fires before any file is written.
        proc = self.run_cli("leg", "--path", "gpu", "--model", "m", "--out", "x.json")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("invalid choice", proc.stderr)
        self.assertFalse(Path("x.json").exists())


class LegFactsTests(unittest.TestCase):
    def test_model_label_is_public_identity_only(self):
        cases = {
            "/srv/u/hub/models--org--name/snapshots/abc": ("org/name", "abc"),
            "org/name": ("org/name", ""),
            "/srv/models/qwen4-4bit": ("models", "qwen4-4bit"),
            "plain": ("plain", ""),
        }
        for model, (label, snapshot) in cases.items():
            with self.subTest(model=model):
                got = nar.model_label(model, None)
                self.assertEqual((got["label"], got["snapshot"]), (label, snapshot))
                self.assertNotIn("/home", json.dumps(got))

    def test_explicit_model_label_wins(self):
        got = nar.model_label("/x/y/rev", "org/name")
        self.assertEqual(got, {"label": "org/name", "snapshot": "rev"})

    def test_host_facts_carry_no_hostname_or_address(self):
        import socket
        facts = nar.host_facts("ane-runner")
        self.assertEqual(set(facts), {"placeholder", "system", "release", "machine"})
        self.assertNotIn(socket.gethostname(), json.dumps(facts))
        self.assertNotIn(".", facts["placeholder"])

    def test_env_knobs_keep_only_backend_selection(self):
        env = {"MLX_OMARCHY_PLACED": "AC", "VK_ICD_FILENAMES": "/x.json",
               "HF_HUB_OFFLINE": "1", "HOME": "/srv/u", "GH_TOKEN": "secret",
               "MLX_DISABLE_COMPILE": "1", "PATH": "/bin"}
        got = nar.env_knobs(env)
        self.assertEqual(got, {"MLX_OMARCHY_PLACED": "AC", "VK_ICD_FILENAMES": "/x.json",
                               "HF_HUB_OFFLINE": "1", "MLX_DISABLE_COMPILE": "1"})

    def test_ane_busy_ns_reads_a_fake_sysfs_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(nar.ane_busy_ns(root=root)["busy_ns"])
            acc = root / "sys/class/accel/accel0/device"
            acc.mkdir(parents=True)
            (acc / "ane_stats").write_text("busy_ns 12345\nrev 0\nidle_ns 9\n")
            got = nar.ane_busy_ns(root=root)
            self.assertEqual(got["busy_ns"], 12345)
            self.assertTrue(got["stats_path"].endswith("ane_stats"))

    def test_read_kv_ignores_non_integer_lines_and_missing_files(self):
        self.assertEqual(nar.read_kv(None), {})
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "stats"
            p.write_text("busy_ns 7\nname foo\nother -3\n")
            self.assertEqual(nar.read_kv(str(p)), {"busy_ns": 7, "other": -3})
            self.assertEqual(nar.read_kv(str(Path(tmp) / "gone")), {})

    def test_busy_baseline_is_sampled_after_the_smoke(self):
        # The smoke runs the device; its own ANE work must stay out of the
        # delta. Order: smoke, baseline, harness, after.
        calls = []
        counter = {"n": 0}

        def smoke():
            calls.append("smoke")
            return {"ane": "match"}

        def busy():
            calls.append(f"busy{counter['n']}")
            counter["n"] += 1
            return {"stats_path": "/x/ane_stats", "busy_ns": 100 * counter["n"]}

        facts = nar.ane_facts_open(smoke=smoke, busy=busy)
        calls.append("harness")
        nar.ane_facts_close(facts, busy=busy)
        self.assertEqual(calls, ["smoke", "busy0", "harness", "busy1"])
        self.assertEqual((facts["busy_ns_before"], facts["busy_ns_after"],
                          facts["busy_ns_delta"]), (100, 200, 100))
        self.assertEqual(facts["smoke"], {"ane": "match"})

    def test_counter_must_belong_to_one_device_for_the_entire_leg(self):
        for change in ("same", "other-node", "rebound"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                devices = root / "sys/class/accel"
                first = devices / "accel0/device/ane_stats"
                first.parent.mkdir(parents=True)
                first.write_text("busy_ns 100\n")

                def sample():
                    return nar.ane_busy_ns(root=root)

                facts = nar.ane_facts_open(smoke=lambda: {"ane": "match"}, busy=sample)
                second = first
                if change != "same":
                    # Keep the old file alive so its inode cannot be reused.
                    first.rename(root / "old")
                    if change == "other-node":
                        second = devices / "accel1/device/ane_stats"
                        second.parent.mkdir(parents=True)
                second.write_text("busy_ns 200\n")
                nar.ane_facts_close(facts, busy=sample)
                self.assertEqual(facts["busy_ns_delta"], 100 if change == "same" else None)
                self.assertEqual(nar.ane_default_enabled(facts)[0], change == "same")
                self.assertNotIn("_counter_id", facts)

    def test_unmeasured_busy_counter_leaves_delta_null(self):
        def busy():
            return {"stats_path": None, "busy_ns": None}
        facts = nar.ane_facts_open(smoke=lambda: {"ane": "match"}, busy=busy)
        nar.ane_facts_close(facts, busy=busy)
        self.assertIsNone(facts["busy_ns_delta"])
        self.assertFalse(nar.ane_default_enabled(facts)[0])

    def test_ane_smoke_unavailable_when_the_tool_is_missing(self):
        with mock.patch.object(nar, "ANE_SMOKE", Path("/nonexistent/ane_smoke.py")):
            got = nar.run_ane_smoke()
        self.assertEqual(got["ane"], "unavailable")
        self.assertIn("error", got)

    def test_ane_smoke_parses_the_json_line(self):
        fake = Path(self.enterContext(tempfile.TemporaryDirectory())) / "smoke.py"
        fake.write_text("import json; print('noise'); "
                        "print(json.dumps({'ane': 'match', 'chip': 't8103'}))\n")
        with mock.patch.object(nar, "ANE_SMOKE", fake):
            got = nar.run_ane_smoke()
        self.assertEqual(got, {"ane": "match", "chip": "t8103"})

    def test_source_commit_is_a_sha_or_unknown(self):
        got = nar.source_commit(ROOT)
        self.assertTrue(got == "unknown" or nar.COMMIT_RE.match(got), got)
        self.assertEqual(nar.source_commit(Path("/nonexistent")), "unknown")


class WorkflowTests(unittest.TestCase):
    """The job graph: the gate is the verdict and nothing can skip it."""

    @classmethod
    def setUpClass(cls):
        try:
            import yaml
        except ImportError:  # pragma: no cover - pyyaml is in requirements-dev
            raise unittest.SkipTest("pyyaml not installed") from None
        cls.data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        cls.triggers = cls.data.get("on", cls.data.get(True))
        cls.jobs = cls.data["jobs"]

    def test_receipt_tooling_triggers_the_hosted_tests(self):
        required = {
            ".github/workflows/nax-ane-bench.yml",
            "scripts/ci/nax_ane_receipt.py",
            "scripts/bench_nax_decode_prefill.py",
            "tests/test_nax_ane_receipt.py",
        }
        for event in ("pull_request", "push"):
            with self.subTest(event=event):
                self.assertFalse(required - set(self.triggers[event]["paths"]))
        self.assertEqual(self.triggers["push"]["branches"], ["main"])

    def test_every_script_the_workflow_names_exists(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        for rel in ("scripts/ci/nax_ane_receipt.py",
                    "tests/test_nax_ane_receipt.py",
                    "tests/test_bench_nax_decode_prefill.py",
                    "scripts/bench_nax_decode_prefill.py", "tools/ane_smoke.py"):
            with self.subTest(path=rel):
                self.assertIn(rel, text)
                self.assertTrue((ROOT / rel).is_file())

    def test_gate_tests_run_both_hosted_oses_with_the_controls(self):
        job = self.jobs["gate-tests"]
        self.assertEqual(job["strategy"]["matrix"]["os"], ["ubuntu-24.04", "macos-15"])
        self.assertIs(job["strategy"]["fail-fast"], False)
        runs = "\n".join(s.get("run", "") for s in job["steps"])
        self.assertIn("--self-test", runs)
        self.assertIn("--negative-controls", runs)
        self.assertIn("tests.test_nax_ane_receipt", runs)

    def test_hardware_legs_are_dispatch_only_and_self_hosted(self):
        for name, label, path in (("mlx-nax-leg", "omarchy-nax", "mlx_nax"),
                                  ("ane-leg", "omarchy-ane", "ane")):
            with self.subTest(job=name):
                job = self.jobs[name]
                self.assertEqual(job["runs-on"],
                                 ["self-hosted", "linux", "arm64", label])
                self.assertEqual(job["if"], "github.event_name == 'workflow_dispatch'")
                run = "\n".join(s.get("run", "") for s in job["steps"])
                self.assertIn(f"leg --path {path}", run)
                uploads = [s for s in job["steps"] if s.get("if") == "always()"
                           and "upload-artifact" in str(s.get("uses"))]
                self.assertEqual(len(uploads), 1, "the leg artifact uploads even on failure")
        nax_run = "\n".join(s.get("run", "") for s in self.jobs["mlx-nax-leg"]["steps"])
        ane_run = "\n".join(s.get("run", "") for s in self.jobs["ane-leg"]["steps"])
        self.assertNotIn("MLX_OMARCHY_PLACED", nax_run + ane_run,
                         "the ANE leg must not opt placement in: that flips the flag")

    def test_receipt_job_needs_both_legs_and_always_runs(self):
        job = self.jobs["receipt"]
        self.assertEqual(job["needs"], ["mlx-nax-leg", "ane-leg"])
        self.assertTrue(job["if"].startswith("always()"))
        names = [s.get("name") for s in job["steps"]]
        gate_idx = names.index("Gate (the job's verdict)")
        self.assertEqual(gate_idx, len(job["steps"]) - 1, "the gate is the last step")
        self.assertEqual(job["steps"][gate_idx]["if"], "always()")
        gate_run = job["steps"][gate_idx]["run"]
        self.assertIn("nax_ane_receipt.py gate", gate_run)
        self.assertNotIn("--allow-synthetic", gate_run)
        upload_idx = names.index("Upload the receipt")
        self.assertLess(upload_idx, gate_idx, "the receipt is uploaded before the gate")
        self.assertEqual(job["steps"][upload_idx]["if"], "always()")
        download = job["steps"][names.index("Download the leg artifacts")]
        self.assertIs(download["continue-on-error"], True,
                      "a leg that never ran must still reach the gate")

    def test_inputs_reach_the_shell_through_env_only(self):
        # An input interpolated into `run:` is a script-injection vector.
        for job in self.jobs.values():
            for s in job["steps"]:
                self.assertNotIn("${{ inputs.", s.get("run", ""), job)
                for value in (s.get("env") or {}).values():
                    if isinstance(value, str) and "${{ inputs." in value:
                        self.assertTrue(value.startswith("${{ inputs."), value)

    def test_concurrency_never_cancels_a_hardware_run(self):
        self.assertIs(self.data["concurrency"]["cancel-in-progress"], False)


if __name__ == "__main__":
    unittest.main()
