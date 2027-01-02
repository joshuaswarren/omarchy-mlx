"""Hardware-aware auto-sizing (G27): the model tier a 16 GB host can hold
with a zero-OOM KV budget.

serve/mlx_omarchy_serve/autosize.py adds one decision on top of
budget.estimate_required: the largest model tier with a candidate whose
estimate at the minimum context fits the host's budgetable memory. These
tests pin that decision for the 16 GiB RAM profile (the acceptance case),
the hardware-awareness around it, the eligibility a zero-OOM claim rests
on, and the context cap the budget allows. The `recommend` line that
reports it is tested in tests/test_serve_cli.py.
"""

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "serve"))

from mlx_omarchy_serve import autosize, budget, catalog  # noqa: E402

GiB = 1024 ** 3
CATALOG = REPO_ROOT / "serve" / "mlx_omarchy_serve" / "catalog.json"
SIXTEEN_GIB = 16 * GiB
BUDGETABLE_16 = SIXTEEN_GIB - budget.SAFETY_RESERVE_BYTES
# MemAvailable on the 16 GB M1 before its pair start
# (receipts/2026-11-26-qwen35-4b-8192-16gb/README.md, "Baseline system MemAvailable").
MEASURED_16GB_BASELINE = int(11.46 * GiB)
# The context qualified for a 16 GB host (receipts/2026-11-26-qwen35-4b-8192-16gb).
QUALIFIED_16GB_CONTEXT = 8192
MODEL_LIMIT = 262144


def entry(entry_id, weights_gib, kv_per_token, priority, **over):
    """A catalog-shaped chat entry with no catalog memory floor, so the
    arithmetic alone decides. Weights and KV rate mirror a bundled class."""
    base = {
        "id": entry_id,
        "repo": f"mlx-community/{entry_id}",
        "revision": "b" * 40,
        "kind": "chat",
        "license": "Apache-2.0",
        "family": "test-family",
        "priority": priority,
        "quant": {"bits": 4, "group_size": 64, "mode": "affine"},
        "memory": {"weights_bytes": int(weights_gib * GiB),
                   "kv_bytes_per_token": kv_per_token,
                   "peak_estimate_bytes": None},
        "context": {"max_tokens": MODEL_LIMIT, "trained_tokens": None},
        "capability": {"arch": None, "min_mem_gib": None},
        "qualification": {
            "generation": {"status": "qualified", "receipt": "r.md", "date": "2026-09-20"},
            "http": {"status": "qualified", "receipt": "http.md", "date": "2026-09-20"},
            "managed": {"status": "qualified", "receipt": "managed.md", "date": "2026-09-20"},
        },
        "recommended": True,
        "serve": {"backend": "mlx-lm", "module": None},
        "availability": {"size_bytes": int(weights_gib * GiB), "refreshed_at": None},
    }
    base.update(over)
    return base


# Curated order, as the CLI ranks it (priority ascending).
FOUR_BIT_27B = entry("test-27b-4bit", 14.95, 64 * 1024, priority=1)
EIGHT_BIT_27B = entry("test-27b-8bit", 27.48, 64 * 1024, priority=2)
TWO_BIT_27B = entry("test-27b-2bit", 8.01, 64 * 1024, priority=4)
NINE_B = entry("test-9b-4bit", 5.54, 32 * 1024, priority=10)
FOUR_B = entry("test-4b-4bit", 2.83, 32 * 1024, priority=13)
SHAPES = [FOUR_BIT_27B, EIGHT_BIT_27B, TWO_BIT_27B, NINE_B, FOUR_B]


def gib(value: int) -> float:
    return round(value / GiB, 2)


class SixteenGibProfileTests(unittest.TestCase):
    """The acceptance case: a 16 GB RAM profile gets the right model tier."""

    def test_selects_the_largest_tier_that_fits_and_nothing_larger(self):
        sizing = autosize.select_tier(SHAPES, SIXTEEN_GIB)
        # The 2-bit 27B (8 GiB of weights) is the largest class the budget holds.
        self.assertEqual(sizing.tier, "large")
        self.assertEqual(sizing.entry["id"], "test-27b-2bit")
        self.assertEqual(sizing.budgetable_bytes, BUDGETABLE_16)
        self.assertEqual(sizing.floor_context, budget.DEFAULT_CONTEXT_TOKENS)
        # 8.01 GiB weights + 2.00 workspace (25%) + 0.25 KV (4096 x 64 KiB)
        # + 0.67 prefill scratch: an mlx-lm entry carries its chunk.
        self.assertEqual(gib(sizing.floor_bytes), 10.93)
        self.assertLessEqual(sizing.floor_bytes, BUDGETABLE_16)
        self.assertGreaterEqual(sizing.context_cap, sizing.floor_context)
        # Nothing was set aside by eligibility: the arithmetic decided.
        self.assertEqual(sizing.ineligible, {})

    def test_four_bit_27b_is_refused_at_every_context_by_arithmetic(self):
        # Weights plus the bare workspace floor already exceed the budget, so
        # no smaller context rescues the 4-bit 27B on this host.
        self.assertGreater(
            FOUR_BIT_27B["memory"]["weights_bytes"] + budget.WORKSPACE_MIN_BYTES,
            BUDGETABLE_16)
        self.assertEqual(
            budget.max_fitting_context(FOUR_BIT_27B, MODEL_LIMIT, BUDGETABLE_16), 0)
        sizing = autosize.select_tier([FOUR_BIT_27B], SIXTEEN_GIB)
        self.assertIsNone(sizing.tier)
        self.assertIsNone(sizing.entry)
        self.assertEqual(gib(sizing.smallest_bytes), 19.6)

    def test_zero_oom_holds_at_the_reported_cap(self):
        sizing = autosize.select_tier([TWO_BIT_27B], SIXTEEN_GIB)
        est = budget.entry_estimate(TWO_BIT_27B, sizing.context_cap)
        self.assertTrue(est.kv_known)
        self.assertLessEqual(est.total, BUDGETABLE_16)
        # Every KV byte of the capped context is inside that estimate.
        self.assertEqual(est.kv, 64 * 1024 * sizing.context_cap)
        # The entry's own limit is not affordable: the cap is what keeps it zero-OOM.
        self.assertLess(sizing.context_cap, MODEL_LIMIT)
        self.assertGreater(
            budget.entry_estimate(TWO_BIT_27B, MODEL_LIMIT).total, BUDGETABLE_16)

    def test_tier_follows_the_hardware(self):
        eight_gib = autosize.select_tier(SHAPES, 8 * GiB)
        self.assertEqual((eight_gib.tier, eight_gib.entry["id"]), ("compact", "test-4b-4bit"))
        baseline = autosize.select_tier(SHAPES, MEASURED_16GB_BASELINE)
        self.assertEqual((baseline.tier, baseline.entry["id"]), ("standard", "test-9b-4bit"))
        self.assertEqual(autosize.select_tier(SHAPES, SIXTEEN_GIB).tier, "large")
        # 32 GiB: the 8-bit 27B still needs about 35 GiB, so large holds on.
        self.assertEqual(autosize.select_tier(SHAPES, 32 * GiB).tier, "large")
        self.assertEqual(autosize.select_tier(SHAPES, 64 * GiB).tier, "extended")

    def test_measured_16gb_baseline_drops_to_the_9b_and_keeps_8192(self):
        sizing = autosize.select_tier(SHAPES, MEASURED_16GB_BASELINE)
        self.assertEqual(sizing.budgetable_bytes, MEASURED_16GB_BASELINE - budget.SAFETY_RESERVE_BYTES)
        self.assertEqual(gib(sizing.floor_bytes), 7.72)
        self.assertGreaterEqual(sizing.context_cap, QUALIFIED_16GB_CONTEXT)
        self.assertEqual(
            budget.max_fitting_context(TWO_BIT_27B, MODEL_LIMIT, sizing.budgetable_bytes), 0)

    def test_describe_names_tier_entry_and_cap(self):
        line = autosize.describe(autosize.select_tier(SHAPES, SIXTEEN_GIB), "not recommended")
        self.assertTrue(line.startswith(
            "auto-size: 16.00 GiB memory, 14.00 GiB budgetable -> tier large "
            "(weights <= 16 GiB): test-27b-2bit fits from 4096 tokens (10.93 GiB); "
            "zero-OOM context cap "), line)
        self.assertTrue(line.endswith(" tokens [not recommended]"), line)
        plain = autosize.describe(autosize.select_tier(SHAPES, SIXTEEN_GIB))
        self.assertEqual(plain, line[: -len(" [not recommended]")])


class ZeroOomEligibilityTests(unittest.TestCase):
    """What a zero-OOM claim refuses to stand on."""

    def test_unknown_kv_rate_is_never_a_zero_oom_pick(self):
        guessed = entry("test-unknown-kv", 1.0, None, priority=1)
        # It would "fit" under the flat UNKNOWN_KV_MARGIN guess ...
        self.assertFalse(budget.entry_estimate(guessed, 4096).kv_known)
        self.assertLessEqual(budget.entry_estimate(guessed, 4096).total, BUDGETABLE_16)
        # ... and is still passed over, with the reason recorded.
        sizing = autosize.select_tier([guessed, FOUR_B], SIXTEEN_GIB)
        self.assertEqual(sizing.entry["id"], "test-4b-4bit")
        self.assertEqual(sizing.ineligible, {"test-unknown-kv": "kv_bytes_per_token unknown"})

    def test_unknown_weights_are_ineligible(self):
        blank = entry("test-blank", 1.0, 32 * 1024, priority=1,
                      memory={"weights_bytes": None, "kv_bytes_per_token": 32 * 1024,
                              "peak_estimate_bytes": None})
        sizing = autosize.select_tier([blank], SIXTEEN_GIB)
        self.assertIsNone(sizing.tier)
        self.assertEqual(sizing.ineligible, {"test-blank": "weights unknown"})

    def test_catalog_memory_floor_is_respected_and_is_about_the_host(self):
        floored = entry("test-floored", 1.0, 32 * 1024, priority=1,
                        capability={"arch": None, "min_mem_gib": 19})
        sizing = autosize.select_tier([floored, FOUR_B], SIXTEEN_GIB)
        self.assertEqual(sizing.entry["id"], "test-4b-4bit")
        self.assertEqual(sizing.ineligible["test-floored"], "catalog min_mem_gib 19")
        # One GiB short of the floor is still out; at the floor the same entry is in.
        self.assertEqual(autosize.select_tier([floored], 19 * GiB - 1).tier, None)
        self.assertEqual(autosize.select_tier([floored], 19 * GiB).entry["id"], "test-floored")

    def test_no_tier_fits_a_small_host_and_says_what_would(self):
        sizing = autosize.select_tier(SHAPES, 4 * GiB)
        self.assertIsNone(sizing.tier)
        self.assertIsNone(sizing.entry)
        self.assertEqual((sizing.floor_context, sizing.floor_bytes, sizing.context_cap),
                         (0, 0, 0))
        self.assertEqual(sizing.smallest_bytes, budget.entry_estimate(FOUR_B, 4096).total)
        self.assertEqual(gib(sizing.smallest_bytes), 4.62)
        self.assertEqual(
            autosize.describe(sizing),
            "auto-size: 4.00 GiB memory, 2.00 GiB budgetable -> no tier fits; "
            "the smallest candidate needs 4.62 GiB at its minimum context")

    def test_only_ineligible_candidates_is_said_out_loud(self):
        sizing = autosize.select_tier([], SIXTEEN_GIB)
        self.assertIsNone(sizing.tier)
        self.assertIsNone(sizing.smallest_bytes)
        self.assertEqual(
            autosize.describe(sizing),
            "auto-size: 16.00 GiB memory, 14.00 GiB budgetable -> no tier: "
            "no eligible candidate")
        # The same verdict when the catalog floor, not the KV rate, is why.
        floored = entry("test-floored", 1.0, 32 * 1024, priority=1,
                        capability={"arch": None, "min_mem_gib": 19})
        self.assertTrue(autosize.describe(
            autosize.select_tier([floored], SIXTEEN_GIB)).endswith("no eligible candidate"))


class TierLadderTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual([name for name, _ in autosize.TIERS],
                         ["compact", "standard", "large", "extended"])
        for weights, tier in ((4 * GiB, "compact"), (4 * GiB + 1, "standard"),
                              (8 * GiB, "standard"), (8 * GiB + 1, "large"),
                              (16 * GiB, "large"), (16 * GiB + 1, "extended"),
                              (410 * GiB, "extended")):
            self.assertEqual(autosize.tier_name(weights), tier, weights)

    def test_budgetable_keeps_the_safety_reserve_and_never_goes_negative(self):
        self.assertEqual(autosize.budgetable_bytes(SIXTEEN_GIB), BUDGETABLE_16)
        self.assertEqual(autosize.budgetable_bytes(budget.SAFETY_RESERVE_BYTES), 0)
        self.assertEqual(autosize.budgetable_bytes(1), 0)

    def test_floor_context_is_the_shared_minimum_or_the_entries_own_limit(self):
        self.assertEqual(autosize.floor_context(NINE_B), budget.DEFAULT_CONTEXT_TOKENS)
        small = entry("t", 1.0, 1, 1, context={"max_tokens": 512, "trained_tokens": None})
        self.assertEqual(autosize.floor_context(small), 512)
        open_ = entry("t", 1.0, 1, 1, context={"max_tokens": None, "trained_tokens": None})
        self.assertEqual(autosize.floor_context(open_), budget.DEFAULT_CONTEXT_TOKENS)

    def test_open_ended_entry_reports_the_cap_the_budget_allows(self):
        """No declared limit: the cap is bounded by the catalog schema
        ceiling, not by the 4096-token default admission falls back to."""
        open_ = entry("test-open-9b", 5.54, 32 * 1024, priority=10,
                      context={"max_tokens": None, "trained_tokens": None})
        self.assertEqual(autosize.context_limit(open_), catalog.MAX_CONTEXT_TOKENS)
        self.assertEqual(autosize.context_limit(NINE_B), MODEL_LIMIT)
        self.assertEqual(budget.resolve_context(open_["context"], None), 4096)
        sizing = autosize.select_tier([open_], SIXTEEN_GIB)
        self.assertEqual((sizing.tier, sizing.entry["id"]), ("standard", "test-open-9b"))
        self.assertEqual(sizing.context_cap, 156842)
        self.assertLessEqual(
            budget.entry_estimate(open_, sizing.context_cap).total, BUDGETABLE_16)
        self.assertGreater(
            budget.entry_estimate(open_, sizing.context_cap + 1).total, BUDGETABLE_16)


class BundledCatalogTests(unittest.TestCase):
    """The same rule over the bundled catalog, ranked as the CLI ranks it."""

    @classmethod
    def setUpClass(cls):
        cls.cat = json.loads(CATALOG.read_text(encoding="utf-8"))
        cls.by_id = {e["id"]: e for e in cls.cat["models"]}
        cls.chat = sorted((e for e in cls.cat["models"] if e["kind"] == "chat"),
                          key=lambda e: (not e["recommended"], e["priority"]))

    def test_16gib_profile_selects_large_on_the_2bit_27b(self):
        sizing = autosize.select_tier(self.chat, SIXTEEN_GIB)
        self.assertEqual((sizing.tier, sizing.entry["id"]),
                         ("large", "bonsai-2-27b-mlx-2bit"))
        # 10.26 GiB, not the fixture's 10.93: this entry routes to the module
        # backend, which launches no mlx-lm prefill chunk, so it carries no
        # scratch. The estimate follows the backend the entry really uses.
        self.assertEqual(self.by_id["bonsai-2-27b-mlx-2bit"]["serve"]["backend"], "module")
        self.assertIsNone(budget.entry_prefill_step(
            self.by_id["bonsai-2-27b-mlx-2bit"], budget.DEFAULT_CONTEXT_TOKENS))
        self.assertEqual(gib(sizing.floor_bytes), 10.26)
        self.assertEqual(sizing.context_cap, 65430)
        self.assertEqual(sizing.ineligible["qwen3.8-27b-4bit"], "catalog min_mem_gib 19")

    def test_four_bit_27b_is_refused_on_16gib_by_arithmetic_alone(self):
        big = self.by_id["qwen3.8-27b-4bit"]
        self.assertEqual(autosize.tier_name(big["memory"]["weights_bytes"]), "large")
        self.assertGreater(
            big["memory"]["weights_bytes"] + budget.WORKSPACE_MIN_BYTES, BUDGETABLE_16)
        # The same refusal without the catalog floor.
        self.assertEqual(budget.max_fitting_context(big, MODEL_LIMIT, BUDGETABLE_16), 0)
        no_floor = dict(big, capability={"arch": None, "min_mem_gib": None})
        self.assertIsNone(autosize.select_tier([no_floor], SIXTEEN_GIB).tier)

    def test_9b_is_standard_and_holds_the_16gb_qualified_context(self):
        nine = self.by_id["qwen3.5-9b-mlx-4bit"]
        self.assertEqual(autosize.tier_name(nine["memory"]["weights_bytes"]), "standard")
        cap = budget.max_fitting_context(nine, MODEL_LIMIT, BUDGETABLE_16)
        self.assertEqual(cap, 156799)
        est = budget.entry_estimate(nine, cap)
        self.assertLessEqual(est.total, BUDGETABLE_16)
        self.assertEqual(est.kv, nine["memory"]["kv_bytes_per_token"] * cap)
        self.assertGreater(budget.entry_estimate(nine, MODEL_LIMIT).total, BUDGETABLE_16)

    def test_16gb_m1_at_its_measured_baseline_lands_on_the_9b(self):
        sizing = autosize.select_tier(self.chat, MEASURED_16GB_BASELINE)
        self.assertEqual((sizing.tier, sizing.entry["id"]),
                         ("standard", "qwen3.5-9b-mlx-4bit"))
        self.assertEqual(gib(sizing.floor_bytes), 7.72)
        self.assertGreaterEqual(sizing.context_cap, QUALIFIED_16GB_CONTEXT)
        self.assertEqual(sizing.context_cap, 14292)
        bonsai = self.by_id["bonsai-2-27b-mlx-2bit"]
        self.assertEqual(
            budget.max_fitting_context(bonsai, MODEL_LIMIT, sizing.budgetable_bytes), 0)

    def test_tier_names_of_the_bundled_classes(self):
        for entry_id, tier in (
                ("qwen3.5-4b-mlx-4bit", "compact"),
                ("qwen3-4b-instruct-2507-4bit", "compact"),
                ("qwen3.5-9b-mlx-4bit", "standard"),
                ("bonsai-2-27b-mlx-2bit", "large"),
                ("qwen3.8-27b-4bit", "large"),
                ("qwen3.8-27b-8bit", "extended"),
                ("hy4.1-flash-bf16", "extended")):
            self.assertEqual(
                autosize.tier_name(self.by_id[entry_id]["memory"]["weights_bytes"]),
                tier, entry_id)


if __name__ == "__main__":
    unittest.main()
