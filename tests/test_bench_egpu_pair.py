"""Two-eGPU slot benchmark and receipt contracts. Every input here is a fixture, never a hardware result."""

import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import bench_egpu_pair as pair
from scripts.ci import egpu_pair_receipt as gate
from tests.test_bench_egpu_slots import FakeCard, FakeServer, inventory

ROOT = Path(__file__).resolve().parents[1]
BUS = "0001:05:00.0"


def measured(*, chunk_sleeps=(0.001, 0.002), dispatches=(7, 7)):
    """Run every arm against fake servers, one fresh server per member card, and gate the result."""
    receipt = gate.synthetic()
    cards = [FakeCard([41.0]), FakeCard([43.0])]
    samplers = [pair.slots_bench.Sampler(card) for card in cards]
    started = []

    @contextmanager
    def servers(members):
        rates = pair.single_rates(singles) if len(members) == 2 else None
        shares = {n: gate.split(n, rates[n]) if rates else [n] for n in gate.LEVELS}
        fakes = []
        for position, member in enumerate(members):
            fake = FakeServer(chunk_sleep=chunk_sleeps[member], dispatch_per_request=dispatches[member])
            fake.cold_requests = shares[gate.LEVELS[0]][position]
            fake.wave_sizes = [fake.cold_requests]
            for slots in gate.LEVELS:
                fake.wave_sizes += [shares[slots][position]] * (gate.REPEATS + 1)
            fakes.append(fake)
        for fake in fakes:
            fake.peers = fakes
            fake.start()
        started.append((members, fakes))
        try:
            yield [fake.port for fake in fakes]
        finally:
            for fake in fakes:
                fake.stop()

    singles = []
    real = pair.measure_arm

    def recording(ports, members, shares_at, samplers, _residency):
        resident = [3000.0 if card in members else 10.0 for card in range(2)]
        arm = real(ports, members, shares_at, samplers, lambda: resident)
        singles.append(arm)
        return arm

    for sampler in samplers:
        sampler.start()
    try:
        with patch.object(pair, "measure_arm", recording), patch.object(pair, "require_exclusive"):
            receipt["arms"] = pair.measure(servers, cards, samplers)
    finally:
        for sampler in samplers:
            sampler.stop.set()
            sampler.join()
    receipt["temperature"]["samples"] = [sorted(s.samples, key=lambda r: r["t_ns"]) for s in samplers]
    receipt["summary"] = gate.summarize(receipt)
    return receipt, started


def test_every_arm_and_level_reaches_a_gated_report():
    receipt, started = measured()
    assert [members for members, _ in started] == [(0,), (1,), (0, 1)]
    summary = receipt["summary"]
    assert [row["slots"] for row in summary["pair"]] == [4, 8, 16]
    for row in summary["pair"]:
        assert sum(row["shares"]) == row["slots"] and min(row["shares"]) >= 1
        assert row["compute_dispatches"] == [[7 * share for share in row["shares"]]] * gate.REPEATS
        assert row["peak_c"] == [41.0, 43.0]
    text = gate.report(receipt)
    assert text.startswith("## Agent slots on two pooled eGPUs") and "41.0 / 43.0" in text


def test_a_pooled_wave_reaches_both_servers_with_distinct_slots():
    receipt, _ = measured()
    parts = receipt["arms"][2]["levels"][2]["rounds"][0]["parts"]
    ids = [[s["slot"] for s in part["slots"]] for part in parts]
    assert sorted(ids[0] + ids[1]) == list(range(16)) and ids[0] and ids[1]


def test_a_card_that_never_dispatched_fails_the_run():
    with pytest.raises(ValueError, match="no Vulkan compute dispatches"):
        measured(dispatches=(7, 0))


@pytest.mark.parametrize(
    ("slots", "rates", "shares"),
    [(4, [1, 1], [2, 2]), (16, [300, 100], [12, 4]), (8, [100, 300], [2, 6]), (4, [1000, 1], [3, 1]), (4, [1, 1000], [1, 3])],
)
def test_split_follows_the_rates_and_never_idles_a_card(slots, rates, shares):
    assert gate.split(slots, rates) == shares


def test_scaling_is_against_the_faster_single_card():
    summary = gate.synthetic(rates=(40.0, 20.0))["summary"]
    for row, first, second in zip(summary["scaling"], *summary["singles"], strict=True):
        assert row["best_single_card"] == 0
        assert row["scaling"] == row["pair_tok_s"] / max(first["aggregate_tok_s"], second["aggregate_tok_s"])


def test_a_pool_that_does_not_scale_is_reported_as_such():
    # Constant per-slot rates: the pooled wave waits for the slow card, so it cannot beat card 0.
    receipt = gate.synthetic(rates=(40.0, 20.0))
    assert receipt["summary"]["scales_at_every_level"] is False
    assert "does **not** beat" in gate.report(receipt)


def test_negative_controls_reject_every_planted_defect():
    assert gate.negative_controls() == []


# --- Exclusive, cool cards ----------------------------------------------------------


def test_vram_counts_only_the_named_card():
    info = f"drm-driver:\txe\ndrm-pdev:\t{BUS}\ndrm-total-vram0:\t17 MiB\ndrm-total-gtt:\t900 MiB\n"
    assert pair.vram_kib(info, BUS) == 17 * 1024
    assert pair.vram_kib(info, "0001:09:00.0") == 0
    assert pair.vram_kib("pos:\t0\nflags:\t02\n", BUS) == 0


def test_foreign_clients_flags_a_resident_model_but_not_a_compositor(tmp_path):
    for pid, held in ((101, "12 MiB"), (102, "17000 MiB"), (os.getpid(), "9000 MiB")):
        path = tmp_path / str(pid) / "fdinfo"
        path.mkdir(parents=True)
        (path / "7").write_text(f"drm-pdev:\t{BUS}\ndrm-total-vram0:\t{held}\n")
    card = SimpleNamespace(bus=BUS, info={"vendor_id": 0x8086}, device=SimpleNamespace(name="B60"))
    assert pair.foreign_clients(card, proc=tmp_path) == [102]
    with patch.object(pair, "foreign_clients", return_value=[102]), pytest.raises(RuntimeError, match="in use by 1 other"):
        pair.require_exclusive([card])


def test_foreign_clients_matches_the_nvidia_bus_with_its_long_domain():
    card = SimpleNamespace(bus="0001:09:00.0", info={"vendor_id": 0x10DE})
    with patch.object(pair, "command", return_value="00000001:09:00.0, 4242\n00000002:01:00.0, 7"):
        assert pair.foreign_clients(card) == [4242]


def test_exclusive_check_catches_an_nvidia_client_that_is_not_listed():
    card = SimpleNamespace(
        bus="0001:09:00.0", info={"vendor_id": 0x10DE}, device=SimpleNamespace(name="5060"), nvidia=lambda field: "900"
    )
    with patch.object(pair, "command", return_value=""), pytest.raises(RuntimeError, match="900 MiB in use"):
        pair.require_exclusive([card])


def test_residency_counts_a_client_once_across_its_descriptors(tmp_path):
    fdinfo = tmp_path / "102" / "fdinfo"
    fdinfo.mkdir(parents=True)
    for descriptor in ("7", "8"):
        (fdinfo / descriptor).write_text(f"drm-pdev:\t{BUS}\ndrm-total-vram0:\t3000 MiB\n")
    assert pair.resident_mib(SimpleNamespace(bus=BUS, info={"vendor_id": 0x8086}), proc=tmp_path) == 3000


def test_harness_and_gate_agree_on_the_server_flags():
    assert pair.slots_bench.server_command("m")[4:] == gate.SERVER_FLAGS


def test_cool_down_waits_then_times_out():
    assert pair.cool_down([FakeCard([70.0, 45.0]), FakeCard([40.0])], interval=0) == [45.0, 40.0]
    with pytest.raises(TimeoutError, match="did not cool"):
        pair.cool_down([FakeCard([70.0])], timeout=0, interval=0)


# --- Server ownership ---------------------------------------------------------------


def test_each_server_is_pinned_to_its_own_card_and_stopped(tmp_path):
    seen, stopped = [], []
    cards = [SimpleNamespace(device=SimpleNamespace(index=i)) for i in (3, 5)]

    def popen(argv, **kwargs):
        seen.append(kwargs["env"][pair.DEVICE_INDEX_ENV])
        return SimpleNamespace(pid=len(seen))

    with (
        patch.object(pair.subprocess, "Popen", popen),
        patch.object(pair.slots_bench, "wait_healthy", lambda log, process: 9000 + process.pid),
        patch.object(pair.slots_bench, "stop_server", lambda process: stopped.append(process.pid)),
    ):
        with pair.pinned_servers((0, 1), cards=cards, model="m", log_dir=tmp_path) as ports:
            assert ports == [9001, 9002]
        assert seen == ["3", "5"] and stopped == [1, 2]
        with (
            pytest.raises(RuntimeError, match="arm 0-1: wave timed out"),
            pair.pinned_servers((0, 1), cards=cards, model="m", log_dir=tmp_path),
        ):
            raise TimeoutError("wave timed out")
        assert stopped == [1, 2, 3, 4]
    assert pair.DEVICE_INDEX_ENV not in os.environ


# --- The whole benchmark with only the hardware edges faked ----------------------------


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """benchmark() with real Cards from select_cards; returns (synthetic receipt, output path)."""
    fixture = gate.synthetic()
    mx, data, _ = inventory()
    cards = pair.select_cards(mx, data, count=2)
    (tmp_path / "mlx" / "lib").mkdir(parents=True)
    (tmp_path / "mlx" / "lib" / "libmlx.so").write_bytes(pair.DEVICE_INDEX_ENV.encode())
    series = iter(fixture["temperature"]["samples"])

    class Sampler:
        error = None

        def __init__(self, card):
            self.samples = next(series)
            self.stop = SimpleNamespace(set=lambda: None)
            self.start = self.join = lambda: None

    workload = {k: fixture["workload"][k] for k in ("model_type", "model_sha256", "quantization_sha256")}
    monkeypatch.setattr(type(cards[0]), "temperature", lambda self: 40.0)
    monkeypatch.setattr(pair.slots_bench, "check_environment", lambda: None)
    monkeypatch.setattr(pair.slots_bench, "Sampler", Sampler)
    monkeypatch.setattr(pair.mlx_provenance, "provenance_line", lambda prov: "line")
    monkeypatch.setattr(pair, "verified_runtime", lambda: fixture["runtime"])
    monkeypatch.setattr(pair, "distribution", lambda name: SimpleNamespace(locate_file=lambda sub: tmp_path / sub))
    monkeypatch.setattr(pair, "version", lambda name: fixture["mlx_lm"])
    monkeypatch.setattr(pair, "command", lambda *args, **kwargs: "a" * 40)
    monkeypatch.setattr(pair, "snapshot", lambda model, prompt: workload)
    monkeypatch.setattr(pair, "discover", lambda info: cards)
    monkeypatch.setattr(pair, "require_exclusive", lambda cards: None)
    monkeypatch.setattr(pair, "reopen", lambda card: None)
    monkeypatch.setattr(pair, "measure", lambda servers, cards, samplers: fixture["arms"])
    for key, value in fixture["env"].items():
        monkeypatch.setenv(key, value)
    for index in (1, 2):
        monkeypatch.setenv(f"EGPU_FIRMWARE_{index}", "fw")
    return fixture, tmp_path / "egpu-pair.json"


def test_benchmark_assembles_a_receipt_the_gate_accepts(staged):
    _, output = staged
    receipt = pair.benchmark(Path("model"), output)
    assert [d["device_type"] for d in receipt["devices"]] == ["discrete", "discrete"]
    assert gate.report(receipt).startswith("## Agent slots on two pooled eGPUs")


def test_a_rejected_measurement_keeps_its_raw_waves(staged):
    fixture, output = staged
    fixture["arms"][2]["start_c"] = [40.0, 90.0]
    with pytest.raises(ValueError, match="warm card"):
        pair.benchmark(Path("model"), output)
    assert '"arms"' in output.with_suffix(".raw.json").read_text() and not output.exists()


# --- Workflow -----------------------------------------------------------------------


def test_workflow_never_takes_the_gpu_and_gates_before_upload():
    text = (ROOT / ".github/workflows/egpu-pair.yml").read_text()
    hardware = text.split("\n  publish:\n", 1)[1]
    assert "github.ref == 'refs/heads/main'" in hardware
    assert "flock" not in hardware and "bench_egpu_pair.py" not in hardware
    assert hardware.index("sha256sum -c") < hardware.index("egpu_pair_receipt.py") < hardware.index("upload-artifact")
