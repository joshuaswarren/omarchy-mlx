"""Contracts of the two-eGPU pool harness and its receipt gate.

The gate must recompute every published number from the raw waves and samples,
and a pool that does not scale must still produce a receipt.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "scripts")]

import bench_egpu_pair_llama as bench  # noqa: E402
from ci import egpu_pair_llama_receipt as gate  # noqa: E402

TOKENS = 64
REPEATS = 3
PORTS = {"b60": 18060, "nvidia": 18061}
PER_SLOT_WALL = {"b60": 0.25, "nvidia": 0.10}  # seconds per slot, per card


def slot_wall(card: str, slots_on_card: int) -> int:
    return int(PER_SLOT_WALL[card] * slots_on_card * 1e9)


def make_wave(round_index: int, shares: dict[str, int]) -> dict:
    slots = []
    index = 0
    for card, count in shares.items():
        for _ in range(count):
            slots.append(
                {
                    "slot": index,
                    "endpoint": f"http://127.0.0.1:{PORTS[card]}",
                    "wall_ns": slot_wall(card, count),
                    "tokens": TOKENS,
                }
            )
            index += 1
    wall_ns = max(row["wall_ns"] for row in slots)
    return {
        "round": round_index,
        "wall_ns": wall_ns,
        "slots": slots,
        "aggregate_tok_s": gate.wave_aggregate(slots, wall_ns),
        "thermal": {},
    }


def make_arm(name: str, level: int, shares: dict[str, int], clock: float) -> tuple[dict, list[dict]]:
    start, end = clock, clock + 100.0
    samples = [
        {"t": start + 1.0, "nvidia_temp_c": 60.0, "nvidia_power_w": 120.0, "b60_pkg_c": 55.0, "b60_vram_c": 58.0},
        {"t": start + 50.0, "nvidia_temp_c": 71.5, "nvidia_power_w": 140.0, "b60_pkg_c": 63.0, "b60_vram_c": 66.0},
        {"t": end - 1.0, "nvidia_temp_c": 66.0, "nvidia_power_w": 130.0, "b60_pkg_c": 60.0, "b60_vram_c": 62.0},
    ]
    arm = {
        "name": name,
        "level": level,
        "shares": dict(shares),
        "start_c": {card: 30.0 for card in shares},
        "rounds": [make_wave(index, shares) for index in range(REPEATS)],
        "argv": {card: ["llama-server"] for card in shares},
        "window": [start, end],
        "thermal": {key: gate.peak(samples, key) for key in gate.THERMAL_KEYS},
    }
    return arm, samples


def make_receipt(levels=(4, 8, 16)) -> dict:
    arms: list[dict] = []
    samples: list[dict] = []
    clock = 1000.0
    for level in levels:
        singles = {}
        for card in PORTS:
            arm, arm_samples = make_arm(card, level, {card: level}, clock)
            clock += 200.0
            arms.append(arm)
            samples.extend(arm_samples)
            singles[card] = bench.median([wave["aggregate_tok_s"] for wave in arm["rounds"]])
        shares = dict(
            zip(PORTS, bench.split_shares(level, [singles[card] for card in PORTS]), strict=True)
        )
        pool, pool_samples = make_arm("pool", level, shares, clock)
        clock += 200.0
        arms.append(pool)
        samples.extend(pool_samples)

    prompt = "List the integers from 1 to 200 in order.\n1, 2, 3,"
    return {
        "schema": gate.SCHEMA,
        "source_commit": "a" * 40,
        "started_utc": "2026-12-31T05:00:00+00:00",
        "kernel": "7.3.0-6-2-egpu-ARCH",
        "command": "python3 scripts/bench_egpu_pair_llama.py --model m.gguf",
        "levels": list(levels),
        "tokens": TOKENS,
        "repeats": REPEATS,
        "model": {"path": "m.gguf", "sha256": "b" * 64},
        "prompt": {"text": prompt, "sha256": hashlib.sha256(prompt.encode()).hexdigest()},
        "cards": [
            {"name": "b60", "pci": "0001:05:00.0", "port": PORTS["b60"]},
            {"name": "nvidia", "pci": "0001:09:00.0", "port": PORTS["nvidia"]},
        ],
        "arms": arms,
        "thermal_samples": samples,
    }


# --------------------------------------------------------------------------- #
# pure helpers
# --------------------------------------------------------------------------- #
def test_split_shares_is_proportional_and_keeps_one_slot_per_card():
    assert bench.split_shares(4, [256.0, 640.0]) == [1, 3]
    assert bench.split_shares(8, [256.0, 640.0]) == [2, 6]
    assert bench.split_shares(16, [256.0, 640.0]) == [5, 11]
    assert sum(bench.split_shares(16, [1.0, 1.0])) == 16
    assert bench.split_shares(2, [1.0, 1000.0]) == [1, 1]


@pytest.mark.parametrize(
    "slots,rates",
    [(1, [1.0, 1.0]), (4, [0.0, 1.0]), (4, [1.0, -1.0]), (4, [1.0]), (4, [1.0, 1.0, 1.0])],
)
def test_split_shares_rejects_bad_input(slots, rates):
    with pytest.raises(ValueError):
        bench.split_shares(slots, rates)


def test_wave_aggregate_counts_the_slowest_slot():
    rows = [
        {"tokens": 64, "wall_ns": 1_000_000_000},
        {"tokens": 64, "wall_ns": 2_000_000_000},
    ]
    assert bench.wave_aggregate(rows, 2_000_000_000) == pytest.approx(64.0)
    assert bench.per_slot_rates(rows) == pytest.approx([64.0, 32.0])
    with pytest.raises(ValueError):
        bench.wave_aggregate(rows, 0)


def test_peak_ignores_missing_keys():
    samples = [{"a": 1.0}, {"a": 3.0}, {"b": 9.0}]
    assert bench.peak(samples, "a") == 3.0
    assert bench.peak(samples, "missing") is None


# --------------------------------------------------------------------------- #
# receipt gate
# --------------------------------------------------------------------------- #
def test_gate_recomputes_the_table_and_reports_scaling():
    summary = gate.summarize(make_receipt())
    assert summary["cards"] == ["b60", "nvidia"]
    level4 = summary["levels"][0]
    assert level4["shares"] == {"b60": 1, "nvidia": 3}
    assert level4["scales"] is True
    assert level4["scaling_vs_faster_card"] > 1.0
    assert level4["singles"]["nvidia"] == pytest.approx(640.0)
    # the published table is rendered from the same summary
    assert "pool vs faster card" in gate.table(summary)


def test_a_pool_that_does_not_scale_is_still_a_receipt():
    receipt = make_receipt(levels=(4,))
    pool = next(arm for arm in receipt["arms"] if arm["name"] == "pool")
    for wave in pool["rounds"]:
        wave["wall_ns"] = 10_000_000_000
        wave["aggregate_tok_s"] = gate.wave_aggregate(wave["slots"], wave["wall_ns"])
    summary = gate.summarize(receipt)
    assert summary["levels"][0]["scales"] is False


@pytest.mark.parametrize(
    "defect,message",
    [
        ("aggregate", "stored aggregate"),
        ("short", "short completion"),
        ("endpoint", "unknown endpoint"),
        ("shares", "proportional split"),
        ("thermal", "peak disagrees"),
        ("prompt", "prompt hash"),
        ("schema", "wrong receipt schema"),
        ("pool", "pool arm is missing"),
        ("slots", "wrong slot count"),
    ],
)
def test_gate_rejects_each_planted_defect(defect, message):
    receipt = make_receipt(levels=(4,))
    pool = next(arm for arm in receipt["arms"] if arm["name"] == "pool")
    single = next(arm for arm in receipt["arms"] if arm["name"] == "b60")

    if defect == "aggregate":
        single["rounds"][0]["aggregate_tok_s"] += 1.0
    elif defect == "short":
        single["rounds"][0]["slots"][0]["tokens"] = TOKENS - 1
    elif defect == "endpoint":
        single["rounds"][0]["slots"][0]["endpoint"] = "http://127.0.0.1:9999"
    elif defect == "shares":
        pool["shares"] = {"b60": 2, "nvidia": 2}
        pool["rounds"] = [make_wave(index, pool["shares"]) for index in range(REPEATS)]
    elif defect == "thermal":
        single["thermal"]["nvidia_temp_c"] = single["thermal"]["nvidia_temp_c"] + 1.0
    elif defect == "prompt":
        receipt["prompt"]["sha256"] = "c" * 64
    elif defect == "schema":
        receipt["schema"] = "egpu-pair-v2"
    elif defect == "pool":
        receipt["arms"] = [arm for arm in receipt["arms"] if arm["name"] != "pool"]
    elif defect == "slots":
        single["rounds"][0]["slots"].pop()

    with pytest.raises(ValueError, match=message):
        gate.summarize(receipt)


def test_gate_rejects_a_receipt_measured_from_an_unknown_commit():
    receipt = make_receipt(levels=(4,))
    receipt["source_commit"] = "not-a-commit"
    with pytest.raises(ValueError, match="invalid source commit"):
        gate.summarize(receipt)
