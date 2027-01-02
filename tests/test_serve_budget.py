"""Serve budget: estimate math, context admission, reservations, fit check."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "serve"))

from mlx_omarchy_serve import budget  # noqa: E402

GiB = 1024**3


def meminfo(available_gib: float) -> str:
    kb = int(available_gib * GiB / 1024)
    return f"MemTotal:       999999999 kB\nMemAvailable:   {kb} kB\n"


def memory(weights_gib: float, kv_per_tok=None, peak=None):
    return {
        "weights_bytes": int(weights_gib * GiB),
        "kv_bytes_per_token": kv_per_tok,
        "peak_estimate_bytes": int(peak * GiB) if peak is not None else None,
    }


class EstimateTests(unittest.TestCase):
    def test_full_formula_with_known_kv(self):
        est = budget.estimate_required(memory(16.0, kv_per_tok=256 * 1024), 4096)
        kv = 256 * 1024 * 4096
        self.assertEqual(est.kv, kv)
        self.assertTrue(est.kv_known)
        self.assertEqual(est.workspace, max(int(0.25 * 16 * GiB), GiB))
        self.assertEqual(est.total, int(16 * GiB) + kv + est.workspace)

    def test_unknown_kv_adds_flat_margin(self):
        est = budget.estimate_required(memory(16.0), 4096)
        self.assertFalse(est.kv_known)
        self.assertEqual(est.kv, 0)
        expected = max(int(0.25 * 16 * GiB), GiB) + budget.UNKNOWN_KV_MARGIN
        self.assertEqual(est.workspace, expected)

    # Measured worst-chunk scratch, Qwen3-4B-Instruct-2507-4bit on a base M2 (G14G),
    # contributor-reported (no mlx_provenance line), PR #241 comment 6273955296: (context after the worst chunk, tokens in it, MiB).
    MEASURED_SCRATCH = [
        (1024, 256, 104), (1024, 512, 209), (1024, 1024, 417),
        (4096, 512, 593), (4096, 2048, 2370),
        (8192, 256, 587), (8192, 512, 1105), (16384, 512, 2199),
        # kstrat2001, Qwen3-4B-Instruct-2507-4bit at 50d4277, 8 GB base M2, v0.7.33 wheel
        # (PR #241 comment 6279687191). Contributor-reported, no mlx_provenance line: these
        # only widen the margin and are not verified-build evidence.
        (512, 512, 164), (1024, 512, 233), (1536, 512, 301), (3584, 512, 573),
    ]

    def test_prefill_scratch_covers_every_measured_point(self):
        for context, step, measured_mib in self.MEASURED_SCRATCH:
            got = budget.prefill_scratch_bytes(step, context) / 2**20
            self.assertGreaterEqual(got, measured_mib, (context, step))
            self.assertLessEqual(got, measured_mib * 1.25, (context, step))

    def test_prefill_scratch_grows_with_context_not_only_step(self):
        self.assertGreater(budget.prefill_scratch_bytes(512, 16384),
                           2 * budget.prefill_scratch_bytes(512, 4096) * 0.9)

    # Issue #2553: Inkling-2-Mini-4bit scratch is ~9.3 MB per chunk token,
    # nearly independent of context (12x the generic estimate at ctx 2048).
    # Measured M5 Max 8f6416d0, unified memory, VmHWM within 1%:
    # (chunk tokens, estimated scratch MiB from the issue's peak deltas).
    INKLING_MEASURED_SCRATCH = [
        (64, 568), (128, 1135), (256, 2271),
        (512, 4541), (1024, 9082), (2048, 18164),
    ]

    def test_inkling_per_model_scratch_covers_measured(self):
        mem = {"weights_bytes": 1, "kv_bytes_per_token": None,
               "peak_estimate_bytes": None,
               "prefill_scratch_bytes_per_token": 8084 * 1024}
        for step, measured_mib in self.INKLING_MEASURED_SCRATCH:
            got = budget.prefill_scratch_bytes(step, 2048, memory=mem) / 2**20
            self.assertGreaterEqual(got, measured_mib * 0.98, (step, got))
            self.assertLessEqual(got, measured_mib * 1.30, (step, got))

    def test_inkling_estimate_is_per_model_not_generic(self):
        # the generic formula would claim ~0.76 GiB at T=1024 ctx=2048; the
        # measured scratch is ~9.5 GiB. The per-model field must bite.
        mem = {"weights_bytes": 1, "kv_bytes_per_token": None,
               "peak_estimate_bytes": None,
               "prefill_scratch_bytes_per_token": 8084 * 1024}
        got = budget.prefill_scratch_bytes(1024, 2048, memory=mem)
        generic = budget.prefill_scratch_bytes(1024, 2048)
        self.assertGreater(got, 10 * generic)

    def test_budget_uses_catalog_scratch_field(self):
        # entry_estimate passes the entry id through: a model with the field
        # gets the per-model scratch in its admission estimate. The chunk the
        # fence cap allows at ctx 2048 is 512 rows -> ~4.5 GiB scratch, 6x the
        # generic ~0.19 GiB the old estimate produced for the same chunk.
        entry = {"id": "inkling-2-mini-4bit", "serve": {"backend": "mlx-lm"},
                 "memory": {"weights_bytes": 2**31, "kv_bytes_per_token": 24576,
                            "peak_estimate_bytes": None,
                            "prefill_scratch_bytes_per_token": 8084 * 1024}}
        from mlx_omarchy_serve.__main__ import entry_estimate
        est = entry_estimate(entry, 2048)
        generic_step = budget.effective_prefill_step(
            budget.DEFAULT_PREFILL_STEP_TOKENS, 2048)
        generic = budget.prefill_scratch_bytes(generic_step, 2048)
        self.assertGreater(est.workspace, generic * 5)

    def test_catalog_scratch_field_matches_code_table(self):
        # the catalog field and MODEL_PREFILL_TOKEN_BYTES are two copies of
        # one measured constant (the table is the bare-id fallback); when
        # both exist they must agree, or they drift silently (issue #2577
        # review). validate_catalog fails a disagreeing pair; this pins it.
        from mlx_omarchy_serve import catalog as cat_mod
        # prefer_cache=False: the test pins the bundled catalog this PR
        # ships, not whatever an older cache on this machine holds
        entry = cat_mod.load_catalog(prefer_cache=False)
        models = {m["id"]: m for m in entry["models"]}
        self.assertIn("inkling-2-mini-4bit", models)
        cat_mod.validate_catalog(entry)
        bad = json.loads(json.dumps(entry))
        next(m for m in bad["models"]
             if m["id"] == "inkling-2-mini-4bit")["memory"][
            "prefill_scratch_bytes_per_token"] += 1
        with self.assertRaises(cat_mod.CatalogError):
            cat_mod.validate_catalog(bad)

    def test_prefill_scratch_added_to_workspace(self):
        base = max(int(0.25 * 2.11 * GiB), GiB)
        est = budget.estimate_required(memory(2.11, kv_per_tok=140 * 1024), 16384, 512)
        self.assertEqual(est.workspace, base + budget.prefill_scratch_bytes(512, 16384))

    def test_step_capped_below_one_storage_binding(self):
        # one fp32 [heads, T, L] score tensor of 2 GiB failed the dispatch at
        # T=2048, L=8192 on a 24 GB machine (maxStorageBufferRange 2^31-1)
        for context in (8192, 32768, 131072, 262144):
            step = budget.effective_prefill_step(2048, context)
            self.assertLess(step * context * budget.PREFILL_CAP_HEADS * 4,
                            budget.MAX_STORAGE_BINDING_BYTES, context)
        self.assertEqual(budget.effective_prefill_step(512, 4096), 512)
        self.assertEqual(budget.effective_prefill_step(512, 300), 300)
        self.assertEqual(budget.effective_prefill_step(1, 262144), 1)

    def test_prefill_step_refuses_non_positive_context(self):
        for context in (0, -1):
            with self.assertRaises(budget.BudgetError):
                budget.effective_prefill_step(512, context)
            with self.assertRaises(budget.BudgetError):
                budget.prefill_scratch_bytes(512, context)

    def test_no_step_means_no_prefill_scratch(self):
        # omlx, module and pair callers launch no mlx-lm prefill chunk
        est = budget.estimate_required(memory(2.11, kv_per_tok=140 * 1024), 4096)
        self.assertEqual(est.workspace, max(int(0.25 * 2.11 * GiB), GiB))

    def test_prefill_step_must_be_positive(self):
        with self.assertRaises(budget.BudgetError):
            budget.estimate_required(memory(16.0), 4096, 0)

    def test_peak_override_keeps_prefill_scratch(self):
        est = budget.estimate_required(memory(16.0, peak=20.5), 8192, 2048)
        floor = max(int(0.25 * 16 * GiB), GiB) + budget.prefill_scratch_bytes(2048, 8192)
        self.assertGreaterEqual(est.total, int(16 * GiB) + est.kv + floor)

    def test_peak_estimate_overrides(self):
        est = budget.estimate_required(memory(16.0, peak=20.5), 8192)
        self.assertTrue(est.peak_override)
        self.assertEqual(est.total, int(20.5 * GiB))

    def test_peak_never_hides_context_growth(self):
        # A peak measured at a small context must not cap the estimate when
        # the requested context is large: total >= weights + kv always.
        est = budget.estimate_required(memory(1.0, kv_per_tok=1_000_000, peak=2 * GiB),
                                       1_000_000)
        self.assertGreaterEqual(est.total, int(1 * GiB) + 1_000_000 * 1_000_000)
        self.assertGreater(est.total, 2 * GiB)

    def test_peak_override_keeps_workspace_floor(self):
        # max(peak, weights+kv) alone would drop the activation margin at
        # large contexts; the unmeasured floor must survive until a
        # measured context-specific peak exists (the schema carries none).
        weights = int(1 * GiB)
        est = budget.estimate_required(memory(1.0, kv_per_tok=1_000_000, peak=2 * GiB),
                                       1_000_000)
        expected_floor = max(int(0.25 * weights), budget.WORKSPACE_MIN_BYTES)
        self.assertGreaterEqual(est.workspace, expected_floor)
        self.assertGreaterEqual(est.total,
                                weights + 1_000_000_000 + expected_floor)
        # and a generous peak still wins when it exceeds floor math
        est2 = budget.estimate_required(memory(16.0, kv_per_tok=1024, peak=40), 1024)
        self.assertEqual(est2.total, int(40 * GiB))

    def test_meminfo_nonpositive_and_empty_rejected(self):
        with self.assertRaises(budget.BudgetError):
            budget.parse_meminfo("MemAvailable:   -5 kB\n")
        with self.assertRaises(budget.BudgetError):
            budget.parse_meminfo("MemAvailable:\n")
        with self.assertRaises(budget.BudgetError):
            budget.parse_meminfo("MemAvailable:   kB\n")

    def test_moe_counts_total_weights(self):
        # 35B-A3B: admission uses the FULL 35B checkpoint, not 3B active.
        est = budget.estimate_required(memory(66.97, kv_per_tok=1024), 1024)
        self.assertEqual(est.weights, int(66.97 * GiB))


class ContextTests(unittest.TestCase):
    def test_limit_is_default(self):
        self.assertEqual(budget.resolve_context({"max_tokens": 40960}, None), 40960)

    def test_fallback_default(self):
        self.assertEqual(budget.resolve_context({"max_tokens": None}, None),
                         budget.DEFAULT_CONTEXT_TOKENS)

    def test_over_limit_is_error_not_clamp(self):
        with self.assertRaises(budget.BudgetError):
            budget.resolve_context({"max_tokens": 512}, 1024)

    def test_under_limit_ok(self):
        self.assertEqual(budget.resolve_context({"max_tokens": 1024}, 512), 512)

    def test_non_positive_context_is_error(self):
        # A non-positive context priced the KV cache at zero or below, and
        # nothing on the module or omlx path refused the estimate.
        for limit in (262144, None):
            for bad in (0, -1, -200000, True, False, 1.5):
                with self.subTest(limit=limit, bad=bad):
                    with self.assertRaisesRegex(budget.BudgetError,
                                                "--context must be a positive number"):
                        budget.resolve_context({"max_tokens": limit}, bad)
        self.assertEqual(budget.resolve_context({"max_tokens": None}, 1), 1)


class MeminfoTests(unittest.TestCase):
    def test_parses_memavailable(self):
        self.assertEqual(budget.parse_meminfo(meminfo(8.0)), int(8 * GiB))

    def test_missing_memavailable_raises(self):
        with self.assertRaises(budget.BudgetError):
            budget.parse_meminfo("MemTotal: 1 kB\n")


class AdmissionTests(unittest.TestCase):
    def test_fit_and_reject_with_reservations(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            budget.set_reservation("laya", int(1.1 * GiB), "decisions server", home)
            with unittest.mock.patch.object(budget, "mem_available",
                                            lambda: int(16 * GiB)):
                fits = budget.admit(int(11 * GiB), home)
                self.assertTrue(fits.fits)
                # 16 - 2 safety - 1.1 laya - 11 < 0 -> refuse
                over = budget.admit(int(14 * GiB), home)
                self.assertFalse(over.fits)
                self.assertIn("laya", json.dumps(budget.load_reservations(home)))

    def test_rejected_headroom_is_negative(self):
        with tempfile.TemporaryDirectory() as tmp:
            with unittest.mock.patch.object(budget, "mem_available",
                                            lambda: int(4 * GiB)):
                result = budget.admit(int(3 * GiB), Path(tmp))
                self.assertFalse(result.fits)
                self.assertLess(result.headroom, 0)

    def test_negative_reservation_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            home.mkdir(exist_ok=True)
            (home / budget.RESERVATIONS_FILE).write_text(
                json.dumps({"cheat": {"bytes": -4, "note": ""}}))
            with self.assertRaises(budget.BudgetError):
                budget.load_reservations(home)

    def test_two_phase_reservation_pending_vs_resident(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            budget.set_reservation("laya", int(1 * GiB), "before load", home,
                                   state="pending")
            budget.set_reservation("chat", int(5 * GiB), "running", home,
                                   state="resident")
            with unittest.mock.patch.object(budget, "mem_available",
                                            lambda: int(16 * GiB)):
                # resident WITHOUT a verified floor keeps its full bytes
                # held (conservative): 16 - 2 safety - 5 - 1 = 8 GiB usable
                result = budget.admit(int(8 * GiB), home)
                self.assertTrue(result.fits)
                self.assertEqual(result.reserved, int(6 * GiB))
                over = budget.admit(int(9 * GiB), home)
                self.assertFalse(over.fits)
            budget.set_reservation_state("laya", "resident", home)
            self.assertEqual(budget.load_reservations(home)["laya"]["state"], "resident")
            with self.assertRaises(budget.BudgetError):
                budget.set_reservation("x", 1, "", home, state="ghost")

    def test_resident_holds_only_unmaterialized_headroom(self):
        # laya peak 3 GiB, weights (1 GiB) verified materialized and already
        # inside MemAvailable: only the 2 GiB future KV/workspace may be held.
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            budget.set_reservation("laya", int(3 * GiB), "peak", home, state="pending")
            with unittest.mock.patch.object(budget, "mem_available",
                                            lambda: int(16 * GiB)):
                # pending: full 3 GiB held
                self.assertEqual(budget.admit(int(9 * GiB), home).reserved, int(3 * GiB))
                budget.set_reservation_state("laya", "resident", home,
                                             resident_floor_bytes=int(1 * GiB))
                # resident: only peak-minus-floor held
                result = budget.admit(int(9 * GiB), home)
                self.assertEqual(result.reserved, int(2 * GiB))
                self.assertTrue(result.fits)
                # concurrent-peak refusal: chat + laya-at-peak + safety > MemAvailable
                over = budget.admit(int(13 * GiB), home)
                self.assertFalse(over.fits)

    def test_resident_without_floor_stays_fully_reserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            budget.set_reservation("laya", int(3 * GiB), "peak", home)
            budget.set_reservation_state("laya", "resident", home)
            with unittest.mock.patch.object(budget, "mem_available",
                                            lambda: int(16 * GiB)):
                # no verified baseline: conservative full hold, never overadmit
                self.assertEqual(budget.admit(int(1 * GiB), home).reserved, int(3 * GiB))

    def test_resident_floor_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            budget.set_reservation("laya", int(3 * GiB), "peak", home)
            with self.assertRaises(budget.BudgetError):
                budget.set_reservation_state("laya", "resident", home,
                                             resident_floor_bytes=int(4 * GiB))
            with self.assertRaises(budget.BudgetError):
                budget.set_reservation("x", int(1 * GiB), "", home,
                                       resident_floor_bytes=-1)
            (home / budget.RESERVATIONS_FILE).write_text(json.dumps(
                {"bad": {"bytes": 100, "note": "", "state": "resident",
                         "resident_floor_bytes": -4}}))
            with self.assertRaises(budget.BudgetError):
                budget.load_reservations(home)

    def test_concurrent_reservation_writes_stay_consistent(self):
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            def writer(i):
                budget.set_reservation(f"svc{i}", 1024 * (i + 1), "", home)
            threads = [threading.Thread(target=writer, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            data = budget.load_reservations(home)
            self.assertEqual(len(data), 8)
            leftovers = [p.name for p in home.iterdir()
                         if p.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])

    def test_corrupt_reservations_refuse_to_guess(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            home.mkdir(exist_ok=True)
            (home / budget.RESERVATIONS_FILE).write_text("[]")
            with self.assertRaises(budget.BudgetError):
                budget.load_reservations(home)

    def test_clear_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            budget.set_reservation("laya", 1, "note", home)
            self.assertTrue(budget.clear_reservation("laya", home))
            self.assertFalse(budget.clear_reservation("laya", home))
            self.assertEqual(budget.load_reservations(home), {})

    def test_set_reservation_rejects_garbage(self):
        with self.assertRaises(budget.BudgetError):
            budget.set_reservation("", 5)
        with self.assertRaises(budget.BudgetError):
            budget.set_reservation("x", -1)

    def _seed(self, home, name, identity):
        """Write a reservation entry with an explicit process identity."""
        budget.set_reservation(name, int(6.7 * GiB), "SIGKILLed serve",
                               home, owner=budget.generate_owner(),
                               identity=identity)

    def test_dead_identity_reservation_does_not_block_admission(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            self._seed(home, "stale", {"pid": 999999, "starttime": 1})
            with unittest.mock.patch.object(budget, "mem_available",
                                            lambda: int(16 * GiB)):
                fits = budget.admit(int(11 * GiB), home)
                self.assertTrue(fits.fits, json.dumps(fits.lines))

    def test_live_identity_reservation_still_blocks_admission(self):
        ident = budget.proc_identity(os.getpid())
        self.assertIsNotNone(ident)
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            self._seed(home, "live", ident)
            with unittest.mock.patch.object(budget, "mem_available",
                                            lambda: int(16 * GiB)):
                self.assertFalse(budget.admit(int(11 * GiB), home).fits)

    def test_legacy_entry_without_identity_still_blocks_admission(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            budget.set_reservation("manual", int(6.7 * GiB), "declared", home)
            with unittest.mock.patch.object(budget, "mem_available",
                                            lambda: int(16 * GiB)):
                self.assertFalse(budget.admit(int(11 * GiB), home).fits)

    def test_unreserve_clears_dead_identity_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            self._seed(home, "stale", {"pid": 999999, "starttime": 1})
            self.assertTrue(budget.clear_reservation("stale", home))
            self.assertEqual(budget.load_reservations(home), {})

    def test_unreserve_still_refuses_live_owner(self):
        ident = budget.proc_identity(os.getpid())
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            self._seed(home, "live", ident)
            with self.assertRaises(budget.BudgetError):
                budget.clear_reservation("live", home)

    def test_identity_dead(self):
        self.assertTrue(budget.identity_dead({"pid": 999999, "starttime": 1}))
        self.assertFalse(budget.identity_dead(None))
        self.assertFalse(budget.identity_dead("garbage"))
        self.assertFalse(budget.identity_dead(budget.proc_identity(os.getpid())))

    def test_identity_dead_treats_malformed_or_nonpositive_pid_as_uncertain(self):
        # Missing, non-positive, boolean, float, or string PIDs must never read
        # as provably dead (previously {} defaulted to pid=-1 -> /proc/-1/stat
        # FileNotFoundError -> True, dropping the reservation from accounting).
        for malformed in (
            {},
            {"pid": None, "starttime": 1},
            {"pid": 0, "starttime": 1},
            {"pid": -1, "starttime": 1},
            {"pid": False, "starttime": 1},
            {"pid": True, "starttime": 1},
            {"pid": "999999", "starttime": 1},
            {"pid": 999999.5, "starttime": 1},
        ):
            with self.subTest(malformed=malformed):
                self.assertFalse(budget.identity_dead(malformed))
        self.assertIsNone(budget.proc_identity(False))
        self.assertIsNone(budget.proc_identity(True))
        self.assertIsNone(budget.proc_identity(0))
        self.assertIsNone(budget.proc_identity(-1))
        self.assertFalse(budget.identity_alive({"pid": True, "starttime": 1}))

    def test_validate_reservations_refuses_nonpositive_identity_pid(self):
        for bad_pid in (0, -1, False, True):
            with self.subTest(bad_pid=bad_pid), tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                budget.reservations_path(home).write_text(
                    json.dumps({
                        "svc": {
                            "bytes": GiB,
                            "note": "bad pid",
                            "state": "pending",
                            "identity": {"pid": bad_pid, "starttime": 1},
                        }
                    }),
                    encoding="utf-8",
                )
                with self.assertRaises(budget.BudgetError):
                    budget.load_reservations(home)

    def test_admit_and_reserve_refuses_invalid_state_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with self.assertRaisesRegex(budget.BudgetError, "reservation state"):
                budget.admit_and_reserve(
                    "gemma", GiB, owner=budget.generate_owner(), home=home,
                    state="active", available_bytes=16 * GiB,
                    gpu_client_cap_bytes=16 * GiB)
            # Refusal wrote nothing, so the reservations file stays readable.
            self.assertEqual(budget.load_reservations(home), {})


class GpuClientCapTests(unittest.TestCase):
    def test_split_cap_queries_the_ledger_device_only(self):
        import struct
        from array import array

        with tempfile.TemporaryDirectory() as tmp:
            device = Path(tmp)
            (device / "aurora").mkdir()
            (device / "driver").symlink_to("aurora")
            node = device / "gpu_memory"
            node.write_text("client_limit 0\nclient_unreclaimable_limit 300\n")
            render = device / "drm" / "renderD177"
            render.mkdir(parents=True)
            fake = Path(os.devnull)
            rdev = fake.stat().st_rdev
            (render / "dev").write_text(f"{os.major(rdev)}:{os.minor(rdev)}\n")
            original = Path.open
            features = array("Q", [0])

            def open_node(path, *args, **kwargs):
                if path.parent == Path("/dev/dri"):
                    self.assertEqual(path.name, render.name)
                    path = fake
                return original(path, *args, **kwargs)

            def reply(stream, ioctl, request):
                self.assertEqual(os.fstat(stream.fileno()).st_rdev, rdev)
                self.assertEqual(ioctl, 0x40186440)
                self.assertEqual(struct.unpack("=IIQQ", request),
                                 (0, 0, features.buffer_info()[0], 8))
                features[0] = 1 << 49

            with unittest.mock.patch.object(Path, "open", open_node), \
                    unittest.mock.patch.object(budget, "array", return_value=features), \
                    unittest.mock.patch.object(budget.fcntl, "ioctl", side_effect=reply) as query:
                driver = device / "driver"
                for name in ("aurora", "asahi", "aurora-g16", "aurora-g16-other", "other"):
                    with self.subTest(driver=name):
                        (device / name).mkdir(exist_ok=True)
                        driver.unlink()
                        driver.symlink_to(name)
                        features[0] = 0
                        query.reset_mock()
                        if name in ("aurora-g16-other", "other"):
                            self.assertEqual(budget.gpu_client_cap(node), 300)
                            query.assert_not_called()
                        else:
                            self.assertIsNone(budget.gpu_client_cap(node))
                            query.assert_called_once()
                            self.assertTrue(query.call_args.args[0].closed)
                driver.unlink()
                driver.symlink_to("aurora")
                features[0] = 1 << 48
                query.side_effect = None
                self.assertEqual(budget.gpu_client_cap(node), 300)
                query.side_effect = PermissionError
                self.assertEqual(budget.gpu_client_cap(node), 300)
                self.assertTrue(query.call_args.args[0].closed)
                (render / "dev").write_text("0:0\n")
                query.reset_mock()
                self.assertEqual(budget.gpu_client_cap(node), 300)
                query.assert_not_called()

    def test_gpu_zero_means_unlimited_and_split_caps_follow_the_backend(self):
        rows = (
            ("client_limit 0\n", False, None),
            ("client_limit 0\nheld_limit 1\nunreclaimable_limit 2\n", False, None),
            ("client_limit 0\nclient_unreclaimable_limit 0\n", False, None),
            ("client_limit 0\nclient_limit 500\n", False, 500),
            ("client_limit 500\nclient_unreclaimable_limit 700\n", False, 500),
            ("client_limit 500\nclient_unreclaimable_limit 300\n", False, 300),
            ("client_limit 500\nclient_unreclaimable_limit 300\n", True, 500),
            ("client_limit 0\nclient_unreclaimable_limit 300\n", True, None),
            ("client_limit 0\nclient_unreclaimable_limit 300\n", False, 300),
            ("client_limit bogus\nclient_unreclaimable_limit 300\n", False, 300),
            ("client_limit 700\nclient_limit bogus\n", False, 700),
            ("client_limit -1\n", False, None),
        )
        with tempfile.TemporaryDirectory() as tmp:
            node = Path(tmp) / "gpu_memory"
            for text, reclaim, expected in rows:
                with self.subTest(text=text, reclaim=reclaim):
                    node.write_text(text)
                    with unittest.mock.patch.object(budget, "_idle_vm_reclaim",
                                                    return_value=reclaim) as query:
                        self.assertEqual(budget.gpu_client_cap(node), expected)
                        if "client_unreclaimable_limit" not in text:
                            query.assert_not_called()

    def test_split_limit_applies_to_launch_pair_and_resize(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            node = home / "gpu_memory"
            node.write_text(f"client_limit 0\nclient_unreclaimable_limit {4 * GiB}\n")
            with unittest.mock.patch.object(Path, "glob", return_value=[node]):
                self.assertTrue(budget.admit_and_reserve(
                    "solo", GiB, owner="one", home=home, available_bytes=16 * GiB).fits)
                with self.assertRaisesRegex(budget.BudgetError, "per-client"):
                    budget.admit_and_reserve("big", 4 * GiB + 1, owner="two",
                                             home=home, available_bytes=16 * GiB)
                budget.admit_and_reserve_batch(
                    [("chat", 4 * GiB, ""), ("decision", 2 * GiB, "")],
                    pair_id="test", home=home, available_bytes=16 * GiB)
                before = budget.load_reservations(home)
                self.assertEqual(set(before), {"solo", "chat", "decision"})
                with self.assertRaisesRegex(budget.BudgetError, "per-client"):
                    budget.resize_reservation("chat", 4 * GiB + 1, owner=before["chat"]["owner"],
                                              home=home, available_bytes=16 * GiB)
                self.assertEqual(budget.load_reservations(home), before)

    def test_gpu_client_cap_reads_sysfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            node = Path(tmp) / "gpu_memory"
            node.write_text(
                "user_committed 941752320\nkernel_resident 50872320\n"
                "limit 10870602792\nclient_limit 8112390144\nrefused 20\n")
            self.assertEqual(budget.gpu_client_cap(node), 8112390144)
            self.assertIsNone(budget.gpu_client_cap(Path(tmp) / "missing"))
            broken = Path(tmp) / "broken"
            broken.write_text("client_limit notanumber\n")
            self.assertIsNone(budget.gpu_client_cap(broken))
            dup = Path(tmp) / "dup"
            dup.write_text("client_limit 8112390144\nclient_limit 8112390144\n")
            self.assertEqual(budget.gpu_client_cap(dup), 8112390144)
            conflict = Path(tmp) / "conflict"
            conflict.write_text("client_limit 8112390144\nclient_limit 4294967296\n")
            self.assertEqual(budget.gpu_client_cap(conflict), 4294967296)

    def test_admit_refuses_over_gpu_client_cap(self):
        # the asahi per-client GPU heap cap can forbid a model that fits
        # RAM: the E4B needs 8.67 GiB while a 15 GB machine caps each
        # client at 7.56 GiB
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with unittest.mock.patch.object(budget, "mem_available",
                                            lambda: int(16 * GiB)):
                with self.assertRaises(budget.BudgetError) as ctx:
                    budget.admit_and_reserve(
                        "gemma", int(8.67 * GiB), owner="t", home=home,
                        available_bytes=int(16 * GiB),
                        gpu_client_cap_bytes=int(7.56 * GiB))
                self.assertIn("7.56", str(ctx.exception))
                self.assertIn("8.67", str(ctx.exception))
                ok = budget.admit_and_reserve(
                    "gemma", int(6 * GiB), owner="t2", home=home,
                    available_bytes=int(16 * GiB),
                    gpu_client_cap_bytes=int(7.56 * GiB))
                self.assertTrue(ok.fits)

    def test_admit_batch_applies_gpu_client_cap_per_child(self):
        # Each worker in a pair runs in its own process / DRM client, so the
        # per-client GPU cap constrains each child individually while host RAM
        # constrains the combined sum. On a 16 GB machine (7.55 GiB per-client
        # cap, 11.84 GiB MemAvailable), compact @ 8192 (6.67 GiB chat + 1.41
        # GiB decision = 8.08 GiB total) fits; everyday (7.72 GiB chat + 1.41
        # GiB decision) must still refuse.
        cap = 8112340992  # 7.56 GiB
        avail = int(11.84 * GiB)
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            records = budget.admit_and_reserve_batch(
                [("chat-4b", int(6.67 * GiB), "chat"),
                 ("decision", int(1.41 * GiB), "decision")],
                pair_id="compact", home=home, available_bytes=avail,
                gpu_client_cap_bytes=cap)
            self.assertEqual(len(records), 2)
            self.assertEqual(set(budget.load_reservations(home)),
                             {"chat-4b", "decision"})

            with tempfile.TemporaryDirectory() as tmp2:
                home2 = Path(tmp2)
                with self.assertRaises(budget.BudgetError) as ctx:
                    budget.admit_and_reserve_batch(
                        [("chat-9b", int(7.72 * GiB), "chat"),
                         ("decision", int(1.41 * GiB), "decision")],
                        pair_id="everyday", home=home2, available_bytes=16 * GiB,
                        gpu_client_cap_bytes=cap)
                self.assertIn("7.56", str(ctx.exception))
                self.assertIn("chat-9b", str(ctx.exception))
                self.assertIn("7.72", str(ctx.exception))
                self.assertEqual(budget.load_reservations(home2), {})

    def test_resize_refuses_over_gpu_client_cap(self):
        cap = 8112340992  # 7.56 GiB
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            records = budget.admit_and_reserve_batch(
                [("chat", int(4.0 * GiB), "chat"),
                 ("decision", int(1.41 * GiB), "decision")],
                pair_id="compact", home=home, available_bytes=16 * GiB,
                gpu_client_cap_bytes=cap)
            owner = records[0]["owner"]
            # Growth within per-client cap succeeds even when combined pair
            # exceeds the per-client cap.
            resized = budget.resize_reservation(
                "chat", int(6.67 * GiB), owner=owner, home=home,
                available_bytes=16 * GiB, gpu_client_cap_bytes=cap)
            self.assertEqual(resized["bytes"], int(6.67 * GiB))
            # Growth over per-client cap refuses and retains prior bytes.
            with self.assertRaises(budget.BudgetError) as ctx:
                budget.resize_reservation(
                    "chat", int(7.72 * GiB), owner=owner, home=home,
                    available_bytes=16 * GiB, gpu_client_cap_bytes=cap)
            self.assertIn("7.56", str(ctx.exception))
            self.assertEqual(budget.load_reservations(home)["chat"]["bytes"],
                             int(6.67 * GiB))


class DeadHolderTransactionTests(unittest.TestCase):
    """A killed serve leaves its reservation in the file. The pair batch and
    the resize must skip that entry the way admit() and admit_and_reserve()
    do, and must keep counting a holder that is live or has no identity."""

    # Above the kernel's PID_MAX_LIMIT (4194304), so /proc never has it.
    DEAD = {"pid": 4194305, "starttime": 1}
    STALE_BYTES = int(6.7 * GiB)
    CHAT = 4 * GiB
    DECISION = 1 * GiB
    # 1 GiB to spare without the other holder; far too little with it.
    AVAILABLE = budget.SAFETY_RESERVE_BYTES + CHAT + DECISION + 1 * GiB
    NO_CAP = 64 * GiB

    def _hold(self, home, identity):
        budget.set_reservation("other-launch", self.STALE_BYTES, "CLI launch",
                               home, owner=budget.generate_owner(),
                               identity=identity)

    def _admit_pair(self, home, chat_bytes=CHAT):
        return budget.admit_and_reserve_batch(
            [("chat", chat_bytes, "chat"), ("decision", self.DECISION, "decision")],
            pair_id="compact", home=home, available_bytes=self.AVAILABLE,
            gpu_client_cap_bytes=self.NO_CAP)

    def _live_identity(self):
        ident = budget.proc_identity(os.getpid())
        self.assertIsNotNone(ident)
        return ident

    def test_batch_skips_dead_holder(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            self._hold(home, self.DEAD)
            records = self._admit_pair(home)
            self.assertEqual([r["name"] for r in records], ["chat", "decision"])

    def test_batch_agrees_with_single_admission_about_dead_holder(self):
        total = self.CHAT + self.DECISION
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            self._hold(home, self.DEAD)
            with unittest.mock.patch.object(budget, "mem_available",
                                            lambda: self.AVAILABLE):
                self.assertTrue(budget.admit(total, home).fits)
            self._admit_pair(home)

    def test_batch_still_counts_live_and_unidentified_holders(self):
        for label, identity in (("live", self._live_identity()), ("legacy", None)):
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                self._hold(home, identity)
                with self.assertRaisesRegex(budget.BudgetError, "pair does not fit"):
                    self._admit_pair(home)
                self.assertEqual(set(budget.load_reservations(home)),
                                 {"other-launch"})

    def test_resize_skips_dead_holder(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            owner = self._admit_pair(home, chat_bytes=2 * GiB)[0]["owner"]
            self._hold(home, self.DEAD)
            budget.resize_reservation(
                "chat", self.CHAT, owner=owner, home=home,
                available_bytes=self.AVAILABLE, gpu_client_cap_bytes=self.NO_CAP)
            self.assertEqual(budget.load_reservations(home)["chat"]["bytes"],
                             self.CHAT)

    def test_resize_still_counts_live_and_unidentified_holders(self):
        for label, identity in (("live", self._live_identity()), ("legacy", None)):
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                owner = self._admit_pair(home, chat_bytes=2 * GiB)[0]["owner"]
                self._hold(home, identity)
                with self.assertRaisesRegex(budget.BudgetError, "does not fit"):
                    budget.resize_reservation(
                        "chat", self.CHAT, owner=owner, home=home,
                        available_bytes=self.AVAILABLE,
                        gpu_client_cap_bytes=self.NO_CAP)
                self.assertEqual(budget.load_reservations(home)["chat"]["bytes"],
                                 2 * GiB)


class DiskTests(unittest.TestCase):
    def test_disk_check_compares_free_to_need(self):
        with tempfile.TemporaryDirectory() as tmp:
            free = budget.disk_free(Path(tmp))
            ok, got_free, _ = budget.disk_check(free - 1, Path(tmp))
            self.assertTrue(ok)
            self.assertEqual(got_free, free)
            ok, _, _ = budget.disk_check(free + 1, Path(tmp))
            self.assertFalse(ok)




if __name__ == "__main__":
    unittest.main()
