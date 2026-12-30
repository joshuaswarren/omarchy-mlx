import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, patch

import llama
import maclab
import run

CONDITIONS = {"on_ac": True, "cpu_busy_percent": 2, "backlight_percent": 50}
ROOT = Path(__file__).resolve().parents[2]
G41_FIXTURE = Path(__file__).resolve().parent / "fixtures/g41-m5-gpu-llama"
VULKANINFO = """WARNING: [Loader Message] Code 0 : Loader in application code
SUMMARY:
========
GPU0:
        deviceName        = Apple M5 Max (G17C B1)
        driverName        = Borealis
        driverInfo        = Mesa 27.0.0-devel (git d3ab9bb2a08)
        apiVersion        = 1.4.370
        deviceType        = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
GPU1:
        deviceName        = llvmpipe (LLVM 23.1.5, 256 bits)
        driverName        = llvmpipe
        driverInfo        = Mesa 27.0.0-devel (git d3ab9bb2a08)
        apiVersion        = 1.4.370
        deviceType        = PHYSICAL_DEVICE_TYPE_CPU
"""
DEVICE_LINE = (
    "ggml_vulkan: 0 = Apple M5 Max (G17C B1) (Apple M1-NPU driver) | uma: 1 | fp16: 1 "
    "| bf16: 1 | warp size: 32 | shared memory: 32768 | int dot: 1 | matrix cores: none"
)
SOFTWARE_LINE = "ggml_vulkan: 0 = llvmpipe (LLVM 23.1.5, 256 bits) | uma: 0 | fp16: 1"
MODEL = {
    "build_commit": "unknown",
    "build_number": 0,
    "gpu_info": "Apple M5 Max (G17C B1)",
    "backends": "Vulkan",
    "model_type": "3B Q4_K - Medium",
    "model_size": 1915305312,
    "model_n_params": 3116784640,
    "n_batch": 2048,
    "n_ubatch": 512,
    "n_threads": 4,
    "n_gpu_layers": 999,
    "flash_attn": 1,
}
FLAGS = ["-ngl", "999", "-t", "4", "--poll", "0", "-fa", "1"]
EXPECTED_ARGV = {
    "llama-prompt-gpu": ["llama-bench", "-m", "model.gguf", "-p", "512", "-n", "0", *FLAGS, "-o", "jsonl", "-v"],
    "llama-gen-gpu": ["llama-bench", "-m", "model.gguf", "-p", "0", "-n", "128", *FLAGS, "-o", "jsonl", "-v"],
}
WORKLOAD = {
    "tool": "llama-bench",
    "llama_cpp": "b12651",
    "model": {
        "version": "SmolLM3-3B",
        "quantization": "Q4_K_M",
        "sha256": "8334b850b7bd46238c16b0c550df2138f0889bf433809008cc17a8b05761863e",
        "size": 1915305312,
    },
    "tarball_sha256": {
        "macos": "264fd872de61679c45ad57e1e21c2a2a54e29b35734ecf3d50f24166447ab8d2",
        "omarchy": "138f97d9d448b7a55c4b839366bba6e2ac7fba634f9160c9a4775a2051a1c7cb",
    },
    # Literally what each pinned runner runs: the Linux runner once per
    # metric, the macOS runner once for both (tools.go llamaGPU).
    "argv": {
        "omarchy": [
            ["llama-bench", "-m", "<model>", "-p", "512", "-n", "0", *FLAGS, "-o", "jsonl", "-v"],
            ["llama-bench", "-m", "<model>", "-p", "0", "-n", "128", *FLAGS, "-o", "jsonl", "-v"],
        ],
        "macos": [
            ["llama-bench", "-m", "<model>", "-p", "512", "-n", "128", *FLAGS, "-o", "json", "-v"],
        ],
    },
}


def llama_bench(prompt, gen, rate, device=DEVICE_LINE):
    """llama-bench -v output: the device lines, the offload line, one JSONL row."""
    row = dict(
        MODEL,
        n_prompt=prompt,
        n_gen=gen,
        avg_ts=rate,
        stddev_ts=0.25,
        samples_ts=[rate] * 5,
    )
    return "\n".join(
        [
            device,
            "ggml_vulkan: 1 = llvmpipe (LLVM 23.1.5, 256 bits) | uma: 0 | fp16: 1",
            "ggml_vulkan: selecting device 0",
            "load_tensors: offloaded 37/37 layers to GPU",
            f"| llama.cpp | {rate} |",
            json.dumps(row),
        ]
    )


def score_path(base):
    return subprocess.run(
        [sys.executable, llama.__file__, "score", base],
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )


def rows(side, rates):
    return [
        {
            "metric": metric,
            "value": rate,
            "unit": "tokens/s",
            "version": "b12651",
            "set": "bench-4",
            "category": "AI",
            "higher_is_better": True,
            "api": llama.API[side],
            "reason": None,
        }
        for metric, rate in zip(llama.METRICS, rates, strict=True)
    ]


def conditions(side):
    extra = {"low_power_mode": False} if side == "macos" else {"power_profile": "balanced"}
    return {**CONDITIONS, **extra}


def provenance(side, digest="0" * 64):
    common = {
        "chip": "Apple M5 Max",
        "source": "a" * 40,
        "maclab": maclab.COMMIT,
        "bench_sha256": digest,
        "api": llama.API[side],
        "workload": WORKLOAD,
    }
    if side == "macos":
        return dict(common, os="27.2.1", hw_model="Mac17,11", trace=None)
    return dict(
        common,
        kernel="7.3.0-k114c-ARCH-m5-3in1r2",
        **{
            "mesa-aurora": "1:27.0.0_devel.20261220.243657.d3ab9bb2a08-3",
            "vulkan-aurora": "1:27.0.0_devel.20261220.243657.d3ab9bb2a08-3",
        },
        vulkan={
            "device_name": "Apple M5 Max (G17C B1)",
            "driver_name": "Borealis",
            "driver_info": "Mesa 27.0.0-devel (git d3ab9bb2a08)",
            "api_version": "1.4.370",
            "device_type": "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU",
            "icd": ["aurora_icd.aarch64.json"],
        },
        trace={"device": DEVICE_LINE, "offloaded": [[37, 37], [37, 37]]},
        reopened=True,
        temp_c_before=41.0,
        temp_c_after=55.5,
        displays={"edp": ["connected"], "external": 0},
    )


def write_capture(base, side, rates, **prov):
    out = base / side / "gpu"
    out.mkdir(parents=True, exist_ok=True)
    for key, value in {"pair": "p01", "source": "a" * 40, "maclab": maclab.COMMIT}.items():
        (out.parent / key).write_text(value)
    (out / "complete").touch()
    run.save(out / "bench-conditions.json", conditions(side))
    run.save(out / "bench.json", rows(side, rates))
    digest = hashlib.sha256((out / "bench.json").read_bytes()).hexdigest()
    run.save(out / "gpu.json", {**provenance(side, digest), **prov})
    return out


class LlamaTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = write_capture(self.base, "macos", [1000, 100])
        write_capture(self.base, "omarchy", [1013, 101.3])

    def score(self, rc):
        result = score_path(self.base)
        self.assertEqual(result.returncode, rc, result.stderr + result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        return result

    def test_checked_in_g41_fixture_passes_at_target(self):
        result = score_path(G41_FIXTURE)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("PASS GPU Compute AI", result.stderr)
        self.assertIn("target=101.3%", result.stderr)
        receipt = json.loads(result.stdout)
        self.assertEqual(receipt["gpu_compute_ai_percent"], 101.3)
        self.assertEqual(receipt["chip"], "Apple M5 Max")
        self.assertEqual(receipt["workload"], WORKLOAD)
        self.assertEqual(receipt["omarchy"]["vulkan"]["device_type"], "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU")
        self.assertEqual(receipt["omarchy"]["api"], "Vulkan")
        self.assertEqual(receipt["macos"]["api"], "Metal")
        self.assertEqual(receipt["macos"]["tokens_per_s"]["llama-gen-gpu"], 100)
        self.assertEqual(receipt["omarchy"]["tokens_per_s"]["llama-gen-gpu"], 101.3)
        self.assertTrue(receipt["omarchy"]["reopened"])

    def test_ci_job_scores_the_checked_in_g41_receipt(self):
        workflow = (ROOT / ".github/workflows/par-m5.yml").read_text()
        self.assertIn("gpu-llama-receipt-gate:", workflow)
        self.assertIn(
            "python3 benchmarks/par-m5/llama.py score "
            "benchmarks/par-m5/fixtures/g41-m5-gpu-llama",
            workflow,
        )

    def test_g41_fixture_fails_below_target_for_prompt_or_generation(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for i, (rates, name) in enumerate(
            [([1000, 101.3], "prompt pp512"), ([1013, 100], "generation tg128")]
        ):
            base = Path(tmp.name) / str(i)
            write_capture(base, "macos", [1000, 100])
            write_capture(base, "omarchy", rates)
            result = score_path(base)
            self.assertEqual(result.returncode, 1, result.stderr + result.stdout)
            self.assertIn("FAIL GPU Compute AI", result.stderr)
            self.assertIn(name, result.stderr)

    def test_equality_and_unrounded_miss(self):
        result = self.score(0)
        self.assertIn("M5 Max=101.300000%", result.stderr)
        write_capture(self.base, "omarchy", [1013, 101.29999999])
        result = self.score(1)
        self.assertIn("FAIL GPU Compute AI", result.stderr)
        self.assertNotIn("M5 Max=101.300000%", result.stderr)
        self.assertFalse(json.loads(result.stdout)["passed"])

    def test_geometric_not_arithmetic_or_per_metric(self):
        # Ratios 0.5 and 2.0: arithmetic mean 125%, geometric mean only 100%.
        write_capture(self.base, "omarchy", [500, 200])
        self.assertIn("FAIL GPU Compute AI: M5 Max=100.000000%", self.score(1).stderr)
        write_capture(self.base, "omarchy", [500, 250])
        self.assertIn("PASS GPU Compute AI: M5 Max=111.803399%", self.score(0).stderr)

    def test_missing_duplicate_fallback_and_bad_measurements(self):
        good = rows("omarchy", [1013, 101.3])
        for bad in [
            good[:1],
            [good[0], good[0]],
            [dict(good[0], reason="fell_back", value=None), good[1]],
            [dict(good[0], api="Metal"), good[1]],
            [dict(good[0], api=None), good[1]],
            [dict(good[0], version="b12650"), good[1]],
            [dict(good[0], unit="ms"), good[1]],
            [dict(good[0], category="GPU"), good[1]],
            [dict(good[0], higher_is_better=False), good[1]],
            [dict(good[0], value=0), good[1]],
            [dict(good[0], value=-5), good[1]],
            [dict(good[0], value="1013"), good[1]],
            [dict(good[0], set="bench-3"), good[1]],
        ]:
            with self.subTest(bad=bad[0]):
                run.save(self.out / "bench.json", bad)
                with self.assertRaises(ValueError):
                    llama.replay(self.out.parent)

    def test_unmatched_incomplete_and_busy_runs_refused(self):
        (self.out.parent / "pair").write_text("p02")
        self.score(2)
        (self.out.parent / "pair").write_text("p01")
        (self.out / "complete").unlink()
        self.score(2)
        (self.out / "complete").touch()
        run.save(
            self.out / "bench-conditions.json",
            dict(conditions("omarchy"), cpu_busy_percent=17),
        )
        self.score(2)
        run.save(self.out / "bench-conditions.json", conditions("omarchy"))
        (self.out / "gpu.json").unlink()
        self.score(2)

    def test_provenance_must_describe_the_same_paired_run(self):
        digest = hashlib.sha256((self.out / "bench.json").read_bytes()).hexdigest()
        for prov in [
            {"chip": "Apple M5 Pro"},
            {"kernel": ""},
            {"source": "abc"},
            {"source": "b" * 40},  # another checkout's commit
            {"maclab": "0" * 40},
            {"api": "Metal"},
            {"reopened": False},
            {"vulkan": {"device_name": "llvmpipe (LLVM 23.1.5, 256 bits)", "driver_name": "llvmpipe"}},
            {"vulkan": {"device_name": "Apple M4 Max (G16C B1)", "driver_name": "Borealis"}},
            {"vulkan": {"device_name": "Apple M5 Max (G17C B1)", "driver_name": "radv"}},
            {"vulkan": dict(provenance("omarchy")["vulkan"], device_type=None)},
            {"vulkan": dict(provenance("omarchy")["vulkan"], device_type="PHYSICAL_DEVICE_TYPE_CPU")},
            {"trace": {"device": DEVICE_LINE, "offloaded": [[36, 37], [37, 37]]}},
            {"trace": None},
            {"bench_sha256": "0" * 64},
            {"workload": dict(WORKLOAD, llama_cpp="b12650")},
        ]:
            with self.subTest(prov=prov):
                run.save(self.out / "gpu.json", {**provenance("omarchy", digest), **prov})
                self.score(2)
        write_capture(self.base, "omarchy", [1013, 101.3])
        for prov in [
            {"os": "27.2.0"},
            {"hw_model": "Mac16,7"},
            {"chip": "Apple M4"},
            {"source": "b" * 40},
            {"workload": dict(WORKLOAD, tool="llama-cli")},
        ]:
            with self.subTest(macos=prov):
                write_capture(self.base, "macos", [1000, 100], **prov)
                self.score(2)

    def test_vulkaninfo_parser_selects_the_hardware_m5_max(self):
        devices = llama.vulkan_devices(VULKANINFO)
        self.assertEqual(
            [d["deviceName"] for d in devices][:2],
            ["Apple M5 Max (G17C B1)", "llvmpipe (LLVM 23.1.5, 256 bits)"],
        )
        self.assertEqual(
            llama.apple_gpu(devices),
            {
                "device_name": "Apple M5 Max (G17C B1)",
                "driver_name": "Borealis",
                "driver_info": "Mesa 27.0.0-devel (git d3ab9bb2a08)",
                "api_version": "1.4.370",
                "device_type": "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU",
            },
        )
        for text in [
            "",
            "SUMMARY:\nGPU0:\n        deviceName        = llvmpipe (LLVM 23.1.5, 256 bits)\n",
            VULKANINFO.replace("Apple M5 Max (G17C B1)", "Apple M5 Pro (G16C B1)"),
            VULKANINFO.replace("Apple M5 Max (G17C B1)", "Apple M5 Max (G17C B1) software"),
            VULKANINFO.replace("driverName        = Borealis", "driverName        = llvmpipe"),
            VULKANINFO.replace(
                "deviceName        = Apple M5 Max (G17C B1)",
                "deviceName        = Apple M4 Max (G16C B1)",
            ),
            VULKANINFO.replace(
                "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU", "PHYSICAL_DEVICE_TYPE_CPU"
            ),
            VULKANINFO.replace("        deviceType        = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU\n", ""),
        ]:
            with self.subTest(text=text[:80]):
                self.assertIsNone(llama.apple_gpu(llama.vulkan_devices(text)))

    def test_vulkan_identity_refuses_without_vulkaninfo_or_device(self):
        class Host:
            def __init__(self, code=0, text=VULKANINFO, which=True):
                self.code, self.text, self.installed = code, text, which
                self.reads = []

            def which(self, name):
                return "/usr/bin/vulkaninfo" if self.installed else None

            def glob(self, pattern):
                self.reads.append(pattern)
                return ["usr/share/vulkan/icd.d/aurora_icd.aarch64.json"] if pattern.startswith("usr/") else []

            def run(self, cmd, **kw):
                return SimpleNamespace(code=self.code, out=self.text, seconds=0.1)

        host = Host()
        self.assertEqual(
            llama.vulkan_identity(host),
            {
                "device_name": "Apple M5 Max (G17C B1)",
                "driver_name": "Borealis",
                "driver_info": "Mesa 27.0.0-devel (git d3ab9bb2a08)",
                "api_version": "1.4.370",
                "device_type": "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU",
                "icd": ["aurora_icd.aarch64.json"],
            },
        )
        self.assertEqual(
            host.reads, ["usr/share/vulkan/icd.d/*.json", "etc/vulkan/icd.d/*.json"]
        )
        with self.assertRaisesRegex(ValueError, "vulkaninfo"):
            llama.vulkan_identity(Host(which=False))
        with self.assertRaisesRegex(ValueError, "M5 Max G17C"):
            llama.vulkan_identity(Host(code=1, text="ERROR"))
        with self.assertRaisesRegex(ValueError, "M5 Max G17C"):
            llama.vulkan_identity(
                Host(text=VULKANINFO.replace("Apple M5 Max (G17C B1)", "Apple M4 Max (G16C B1)"))
            )

    def test_offload_trace_requires_every_layer_on_device_zero(self):
        text = llama_bench(512, 0, 1500) + "\n" + llama_bench(0, 128, 90)
        trace = llama.offload_trace(text)
        self.assertEqual(trace["offloaded"], [[37, 37], [37, 37]])
        self.assertEqual(trace["device"], DEVICE_LINE)
        for bad in [
            "",
            "offloaded 37/37 layers to GPU",
            llama_bench(512, 0, 1500, device=SOFTWARE_LINE),
            llama_bench(512, 0, 1500, device="ggml_vulkan: 0 = Apple M5 Max (G17C B1) software | uma: 1"),
            "ggml_vulkan: 0 = Apple M5 Max (G17C B1)\nload_tensors: offloaded 36/37 layers to GPU",
            llama_bench(512, 0, 1500),  # one run only: the other metric never measured
            (
                "ggml_vulkan: 0 = Apple M5 Max (G17C B1)\nload_tensors: offloaded 37/37 layers to GPU"
                "\nload_tensors: offloaded 36/37 layers to GPU"
            ),
        ]:
            with self.subTest(bad=bad[:60]):
                self.assertIsNone(llama.offload_trace(bad))

    def test_staged_runner_is_pinned_before_execution(self):
        with self.assertRaisesRegex(ValueError, "wrong Mac Lab"):
            maclab.runner(b"raise RuntimeError('unexpected execution')")

    def test_localbench_receives_only_llama_gpu_metrics(self):
        (self.base / "macos/assets.json").write_text("[]")
        (self.base / "artifacts").mkdir()
        out = self.base / "macos/gpu"
        identity = {
            "os": "27.2.1",
            "hw_model": "Mac17,11",
            "chip": "Apple M5 Max",
            "source": "a" * 40,
        }
        with (
            patch.object(llama, "macos_identity", return_value=identity),
            patch.object(llama, "workload_from", return_value=WORKLOAD),
            patch.object(llama.subprocess, "run") as command,
        ):
            command.return_value.returncode = 0
            llama.macos(self.base, out, io.StringIO())
        self.assertEqual(
            command.call_args.args[0], [self.base / "localbench", out, *llama.METRICS]
        )
        self.assertEqual(
            command.call_args.kwargs,
            {"stdin": ANY, "stdout": ANY, "stderr": ANY, "timeout": 3660, "check": True},
        )
        self.assertTrue((out / "artifacts").is_symlink())
        info = maclab.read_json(out / "gpu.json")
        self.assertEqual((info["os"], info["api"], info["workload"]), ("27.2.1", "Metal", WORKLOAD))
        answers = {
            "sw_vers": "27.2.0\n",
            "sysctl": "Mac17,11\n",
        }
        with (
            patch.object(llama.platform, "system", return_value="Darwin"),
            patch.object(llama.platform, "machine", return_value="arm64"),
            patch.object(
                llama.subprocess, "check_output", side_effect=lambda cmd, **kw: answers[cmd[0]]
            ),
            self.assertRaisesRegex(ValueError, "27.2.1"),
        ):
            llama.macos_identity(llama.HERE)
        with (
            patch.object(llama.platform, "system", return_value="Darwin"),
            patch.object(llama.platform, "machine", return_value="x86_64"),
            self.assertRaisesRegex(ValueError, "arm64 macOS"),
        ):
            llama.macos_identity(llama.HERE)

    @unittest.skipUnless(
        os.getenv("PAR_M5_TEST_REFERENCE") == "1", "CI checks pinned llama.cpp runner"
    )
    def test_pinned_runner_argv_and_llama_jsonl(self):
        # Real bench-4 settings, the pinned llama-bench argument builder, its
        # JSONL parser and Vulkan verdict; the binary and the device are faked.
        bench = self.base / "omarchy-maclab/internal/agent/tests/bench"
        (bench / "sets").mkdir(parents=True)
        for path, sha, size in [
            ("bench.py", maclab.RUNNER, 68571),
            maclab.BENCH4,
        ]:
            src = maclab.fetch(self.base, False, path, f"{maclab.BASE}/{path}", sha, size)
            (bench / path).write_bytes(src.read_bytes())
        lab = maclab.runner((bench / "bench.py").read_bytes())
        commands = []
        seen_env = []
        device = DEVICE_LINE

        def fake_run(cmd, **kwargs):
            seen_env.append(dict(os.environ))
            commands.append(cmd)
            if cmd[0] == "vulkaninfo":
                return lab.Ran(0, VULKANINFO, 0.1)
            prompt, gen = int(cmd[cmd.index("-p") + 1]), int(cmd[cmd.index("-n") + 1])
            return lab.Ran(0, llama_bench(prompt, gen, 1500 if prompt else 90, device), 60)

        (self.base / "artifacts").mkdir()
        out = self.base / "omarchy/gpu"
        patches = (
            patch.object(run, "check_host"),
            patch.object(
                run, "conditions", return_value=dict(CONDITIONS, power_profile="balanced")
            ),
            patch.object(maclab, "prepare"),
            patch.object(maclab, "runner", return_value=lab),
            patch.object(lab, "cool_down", return_value=(0, 40)),
            patch.object(lab.Ctx, "program", return_value="llama-bench"),
            patch.object(lab.Ctx, "file", return_value="model.gguf"),
            patch.object(lab.Ctx, "libs", return_value={}),
            patch.object(lab.Host, "cpus", return_value=18),
            patch.object(lab.Host, "which", side_effect=lambda x: "/usr/bin/" + x),
            patch.object(lab.Host, "run", side_effect=fake_run),
            patch.object(llama, "git_source", return_value="a" * 40),
            patch.object(
                llama,
                "package_versions",
                return_value={"mesa-aurora": "27", "vulkan-aurora": "27"},
            ),
            patch.object(llama, "displays", return_value={"edp": ["connected"], "external": 0}),
            patch.dict(
                os.environ,
                {"VK_DRIVER_FILES": "/opt/packaged-icd.json", "GGML_VK_VISIBLE_DEVICES": "1"},
            ),
        )
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            # The inherited Vulkan selection must reach neither the runner nor
            # vulkaninfo, and comes back afterwards.
            with (out / "command.log").open("w+") as log:
                llama.linux(self.base, out, log)
            rates = llama.replay(out.parent)
            self.assertTrue(all("VK_DRIVER_FILES" not in e for e in seen_env))
            self.assertTrue(all("GGML_VK_VISIBLE_DEVICES" not in e for e in seen_env))
            self.assertIn("VK_DRIVER_FILES", os.environ)
            good = commands.copy()
            info = llama.plain(maclab.read_json(out / "gpu.json"))
            self.assertEqual(info["workload"], WORKLOAD)
            # A software device 0 is a fallback, never a measurement.
            device = SOFTWARE_LINE
            for name in ("bench.json", "gpu.json"):
                (out / name).unlink()
            with (
                (out / "command.log").open("w+") as log,
                self.assertRaisesRegex(ValueError, "incomplete GPU run"),
            ):
                llama.linux(self.base, out, log)
            fallback = maclab.read_json(out / "bench.json")
            # The device itself still reopens; the trace is what refuses the run.
            after = maclab.read_json(out / "gpu.json")
            self.assertTrue(after["reopened"])
            self.assertIsNone(after["trace"])
        self.assertEqual([r["reason"] for r in fallback], ["fell_back", "fell_back"])
        self.assertEqual(list(rates.values()), [1500, 90])
        # vulkaninfo --summary before the run and again after it: the reopen check.
        self.assertEqual(
            good,
            [
                ["vulkaninfo", "--summary"],
                EXPECTED_ARGV["llama-prompt-gpu"],
                EXPECTED_ARGV["llama-gen-gpu"],
                ["vulkaninfo", "--summary"],
            ],
        )
        self.assertTrue(info["reopened"])
        self.assertEqual(info["vulkan"]["device_name"], "Apple M5 Max (G17C B1)")
        self.assertEqual(info["trace"], {"device": DEVICE_LINE, "offloaded": [[37, 37], [37, 37]]})


if __name__ == "__main__":
    unittest.main()
