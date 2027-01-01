"""Tests for ESPA/LUMI 4 KiB-aligned inclusive expert cache, 1-anchor-slot/layer eviction,
overlapped H2D/SSD decode (Eq. 2), and alternating A/B double-buffered wave prefill
(arXiv:2612.29160 Section 3.2, Appendices A.2-A.4, H).
"""

from __future__ import annotations

import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from omarchy_mlx import lumi_expert_cache as lumi

SERVE_DIR = Path(__file__).resolve().parents[1] / "serve"


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, (st_dtype, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    enc = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(enc)) + enc + b"".join(blobs))


def _make_ergo_mxfp4_checkpoint(root: Path, n_layers: int = 3, n_experts: int = 8) -> dict[tuple[int, int], dict[str, np.ndarray]]:
    rng = np.random.default_rng(20261218)
    tensors: dict[str, tuple[str, np.ndarray]] = {}
    expected: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for layer in range(n_layers):
        up_w = rng.integers(0, 256, size=(n_experts, 16, 16), dtype=np.uint8)
        up_s = rng.integers(1, 255, size=(n_experts, 16, 2), dtype=np.uint8)
        dn_w = rng.integers(0, 256, size=(n_experts, 16, 16), dtype=np.uint8)
        dn_s = rng.integers(1, 255, size=(n_experts, 16, 2), dtype=np.uint8)
        tensors[f"layers.{layer}.feed_forward.up_proj"] = ("U8", up_w)
        tensors[f"layers.{layer}.feed_forward.up_proj_scale"] = ("U8", up_s)
        tensors[f"layers.{layer}.feed_forward.down_proj"] = ("U8", dn_w)
        tensors[f"layers.{layer}.feed_forward.down_proj_scale"] = ("U8", dn_s)
        for e in range(n_experts):
            expected[(layer, e)] = {
                "fc1.weight": up_w[e].view(np.uint32).copy(),
                "fc1.scales": up_s[e].copy(),
                "fc2.weight": dn_w[e].view(np.uint32).copy(),
                "fc2.scales": dn_s[e].copy(),
            }
    _write_safetensors(root / "shard-0.safetensors", tensors)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "shard-0.safetensors" for k in tensors}}),
        encoding="utf-8",
    )
    return expected


def _make_fp8_3bank_checkpoint(root: Path, n_layers: int = 2, n_experts: int = 6) -> dict[tuple[int, int], dict[str, np.ndarray]]:
    rng = np.random.default_rng(261229160)
    tensors: dict[str, tuple[str, np.ndarray]] = {}
    expected: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for layer in range(n_layers):
        for e in range(n_experts):
            banks = {}
            stem = f"model.layers.{layer}.mlp.experts.{e}"
            for proj in ("gate_proj", "up_proj", "down_proj"):
                w = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
                s = rng.standard_normal((2, 2)).astype(np.float32)
                tensors[f"{stem}.{proj}.weight"] = ("F8_E4M3", w)
                tensors[f"{stem}.{proj}.weight_scale_inv"] = ("F32", s)
                banks[f"{proj}.weight"] = w.copy()
                banks[f"{proj}.scales"] = s.copy()
            expected[(layer, e)] = banks
    _write_safetensors(root / "model.safetensors", tensors)
    return expected


def _host_copy_uploader(payload: lumi.HostExpertPayload) -> dict[str, np.ndarray]:
    return {k: np.array(v, copy=True) for k, v in payload.banks.items()}


class TestAlignedExpertPack(unittest.TestCase):
    def test_mxfp4_2bank_pack_is_4k_aligned_and_bit_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "pack"
            src.mkdir()
            expected = _make_ergo_mxfp4_checkpoint(src, n_layers=2, n_experts=6)
            bindings = lumi.discover_ergo_bindings(src, layers=[0, 1])
            pack = lumi.AlignedExpertPack.build_from_safetensors(src, dst, bindings, verify_checksum=True)
            reopened = lumi.AlignedExpertPack.open(dst)

            self.assertEqual(len(reopened.entries), 12)
            self.assertEqual(list(dst.glob("*.tmp*")), [])
            for key, exp_banks in expected.items():
                entry = reopened.entry_for(*key)
                self.assertEqual(entry.row_offset % lumi.ALIGN, 0)
                self.assertEqual(entry.row_nbytes % lumi.ALIGN, 0)
                for b in entry.banks:
                    self.assertEqual(b.offset_in_row % lumi.ALIGN, 0)
                wants = reopened.read_slices_for([key])
                with open(wants[0][0], "rb") as f:
                    f.seek(wants[0][1])
                    raw = f.read(wants[0][2])
                payload = reopened.decode_row(key, raw, verify=True)
                for bname, arr in exp_banks.items():
                    np.testing.assert_array_equal(payload.banks[bname], arr)

    def test_fp8_3bank_pack_and_shard_split_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "pack"
            src.mkdir()
            expected = _make_fp8_3bank_checkpoint(src, n_layers=2, n_experts=4)
            bindings = lumi.discover_moe_3bank_bindings(src, layers=[0, 1], num_experts=4)
            # Small shard_max_bytes forces multiple shards while keeping every row 4 KiB-aligned.
            pack = lumi.AlignedExpertPack.build_from_safetensors(
                src, dst, bindings, shard_max_bytes=64 * 1024, verify_checksum=True
            )
            shards = {e.shard for e in pack.entries.values()}
            self.assertGreater(len(shards), 1)
            for key, exp_banks in expected.items():
                entry = pack.entry_for(*key)
                self.assertEqual(entry.row_offset % lumi.ALIGN, 0)
                self.assertEqual(entry.row_nbytes % lumi.ALIGN, 0)
                wants = pack.read_slices_for([key])
                raw = os.pread(os.open(wants[0][0], os.O_RDONLY), wants[0][2], wants[0][1])
                payload = pack.decode_row(key, raw, verify=True)
                for bname, arr in exp_banks.items():
                    np.testing.assert_array_equal(payload.banks[bname], arr)

    def test_corrupt_row_fails_checksum_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "pack"
            src.mkdir()
            _make_ergo_mxfp4_checkpoint(src, n_layers=1, n_experts=2)
            pack = lumi.AlignedExpertPack.build_from_safetensors(
                src, dst, lumi.discover_ergo_bindings(src, [0]), verify_checksum=True
            )
            entry = pack.entry_for(0, 0)
            shard_path = dst / entry.shard
            blob = bytearray(shard_path.read_bytes())
            blob[entry.row_offset] ^= 0xFF
            shard_path.write_bytes(blob)

            raw = bytes(blob[entry.row_offset : entry.row_offset + entry.row_nbytes])
            with self.assertRaises(OSError):
                pack.decode_row((0, 0), raw, verify=True)

    def test_unaligned_entry_rejected(self):
        bad = lumi.ExpertRowEntry(
            layer=0,
            expert=0,
            shard="experts-00000.lumi",
            row_offset=128,
            row_nbytes=4096,
            payload_nbytes=100,
            sha256="0" * 64,
            banks=(lumi.BankSpec("fc1.weight", "U8", (4, 4), 0, 16),),
        )
        with self.assertRaises(ValueError):
            bad.validate()


class TestSafetensorsExpertSource(unittest.TestCase):
    def test_discovered_expert_must_fit_each_stacked_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stem = "layers.0.feed_forward."
            up = np.arange(24, dtype=np.uint8).reshape(3, 2, 4)
            scales = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
            down = np.full((3, 2, 4), 42, dtype=np.uint8)
            down_scales = np.full((3, 2, 2), 127, dtype=np.uint8)
            _write_safetensors(
                root / "model.safetensors",
                {
                    stem + "up_proj": ("U8", up),
                    # Reading expert 2 from this bank used to return the
                    # first four bytes of down_proj without a short read.
                    stem + "up_proj_scale": ("U8", scales),
                    stem + "down_proj": ("U8", down),
                    stem + "down_proj_scale": ("U8", down_scales),
                },
            )
            bindings = lumi.discover_ergo_bindings(root, [0])
            self.assertIn((0, 2), bindings)
            source = lumi.SafetensorsExpertSource(root, bindings)

            mock_reader = Mock(spec=lumi.mflashkv_io.ExpertReader)
            error = r"expert 2 out of bounds for .*up_proj_scale shape \(2, 2, 2\)"
            with self.assertRaisesRegex(ValueError, error):
                source.read_size((0, 2))
            with self.assertRaisesRegex(ValueError, error):
                source.read_experts([(0, 1), (0, 2)], mock_reader)
            mock_reader.read_slices.assert_not_called()

            reader = lumi.mflashkv_io.ExpertReader(force_pread=True)
            try:
                (payload,) = source.read_experts([(0, 1)], reader)
            finally:
                reader.close()
            self.assertEqual((payload.layer, payload.expert), (0, 1))
            self.assertEqual(payload.nbytes, source.read_size((0, 1)))
            np.testing.assert_array_equal(payload.banks["fc1.weight"], up[1].view(np.uint32))
            np.testing.assert_array_equal(payload.banks["fc1.scales"], scales[1])
            np.testing.assert_array_equal(payload.banks["fc2.weight"], down[1].view(np.uint32))
            np.testing.assert_array_equal(payload.banks["fc2.scales"], down_scales[1])

    def test_invalid_stacked_axis_is_rejected_before_io(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_safetensors(
                root / "model.safetensors",
                {
                    "stack": ("U8", np.zeros((2, 4), dtype=np.uint8)),
                    "scalar": ("U8", np.array(3, dtype=np.uint8)),
                    "empty": ("U8", np.empty((0, 4), dtype=np.uint8)),
                },
            )
            valid = lumi.ExpertTensorBinding("weight", "stack", stacked_axis0=True)
            for name, expert in (("stack", -1), ("scalar", 1), ("empty", 1)):
                with self.subTest(name=name, expert=expert):
                    invalid = lumi.ExpertTensorBinding("weight", name, stacked_axis0=True)
                    source = lumi.SafetensorsExpertSource(
                        root, {(0, 0): (valid,), (0, expert): (invalid,)}
                    )
                    reader = Mock(spec=lumi.mflashkv_io.ExpertReader)
                    with self.assertRaisesRegex(
                        ValueError, rf"expert {expert} out of bounds for {name} shape"
                    ):
                        source.read_experts([(0, expert)], reader)
                    reader.read_slices.assert_not_called()


class TestDraftExpertIO(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.expected = _make_ergo_mxfp4_checkpoint(root, n_layers=2, n_experts=4)
        pack = lumi.AlignedExpertPack.build_from_safetensors(
            root, root / "pack", lumi.discover_ergo_bindings(root, [0, 1])
        )
        self.cache = lumi.InclusiveExpertCache(
            pack, gpu_slots=2, host_slots=4, h2d_upload=_host_copy_uploader, force_pread=True
        )
        self.addCleanup(self.cache.close)
        self.row = pack.row_bytes
        self.routes = {1: [(0, 1)], 2: [(0, 2)], 3: [(0, 1), (0, 1)], 4: [(1, 1)]}

    def policy(self, budget=1):
        return lumi.DraftExpertPlanner(
            self.cache, self.routes, bytes_per_token=4 * self.row, max_bytes=budget * self.row
        )

    def test_tree_prices_only_marginal_cold_keys_and_keeps_ancestors(self):
        self.cache.fetch_experts(0, [2])
        policy = self.policy()
        tree = {(1,): .55, (2,): .45, (1, 3): .2, (1, 4): .3}
        # The cheaper sibling goes first. A shared expert is free, but
        # the same expert ID in another layer would exceed the byte budget.
        self.assertEqual(policy.plan_tree(tree, max_nodes=3), [(2,), (1,), (1, 3)])
        self.assertEqual(policy.plan_tree({(1,): .9, (1, 3): .8}, max_nodes=1), [(1,)])
        with self.assertRaises(ValueError):
            policy.plan_tree({(1, 2): .4}, max_nodes=1)

    def test_cold_threshold_learns_only_from_attempted_tokens(self):
        policy = self.policy()
        for _ in range(3):
            policy.record(3, 0)
        self.assertEqual(policy.prefix([1, 2]), 0)
        self.cache.fetch_experts(0, [1])
        self.assertEqual(policy.prefix([1, 2]), 1)
        self.assertEqual(self.policy(0).prefix([1, 4]), 1)
        self.assertEqual(self.policy().prefix([]), 0)

    def test_prefix_does_not_visit_tokens_after_a_rejected_proposal(self):
        visited = []

        class TrackedTokens(list):
            def __iter__(self):
                for token in super().__iter__():
                    visited.append(token)
                    yield token

        self.cache.prefetch = Mock()
        self.assertEqual(self.policy().prefix(TrackedTokens([1, 3, 4, 2])), 2)
        self.assertEqual(visited, [1, 3, 4])
        self.cache.prefetch.assert_called_once_with([(0, 1)])

    def test_equal_gain_stops_and_successful_probes_raise_the_cutoff(self):
        policy = self.policy()
        self.assertEqual(policy.plan_tree({(1,): .25}, max_nodes=1), [])
        self.assertEqual(policy.plan_tree({(1,): 0.0}, max_nodes=1), [])
        self.assertEqual(policy.plan_tree({(1,): 1.0}, max_nodes=0), [])
        # A two-token prefix has probability .5 * .5 until we observe a hit.
        self.assertEqual(policy.prefix([9, 1]), 1)
        policy.record(1, 1)
        self.assertEqual(policy.prefix([9, 1]), 2)
        with self.assertRaises(ValueError):
            policy.record(1, 2)

    def test_wrong_hint_cannot_evict_a_pinned_unified_row(self):
        cache = lumi.InclusiveExpertCache(
            self.cache.source, gpu_slots=1, host_slots=1, unified_memory=True,
            h2d_upload=_host_copy_uploader, force_pread=True,
        )
        self.addCleanup(cache.close)
        cache.fetch_experts(0, [1], keep_pinned=True)
        self.assertIsNone(cache.prefetch([(1, 1)]))
        self.assertEqual(cache.resident_gpu_keys(), [(0, 1)])
        cache.release_experts(0, [1])
        job = cache.prefetch([(1, 1)])
        assert job is not None
        job.result(timeout=2)
        self.assertEqual(cache.resident_host_keys(), [(1, 1)])
        cache.assert_invariants()
        reread = cache.fetch_experts(0, [1])[1]
        for name, arr in self.expected[0, 1].items():
            np.testing.assert_array_equal(reread[name], arr)

    def test_bad_policy_or_probability_fails_before_io(self):
        for p in (-1, float("nan"), 1.1):
            with self.assertRaises(ValueError):
                self.policy().plan_tree({(1,): p}, max_nodes=1)
        with self.assertRaises(ValueError):
            self.policy(-1)
        with self.assertRaises(ValueError):
            lumi.DraftExpertPlanner(self.cache, {}, bytes_per_token=0, max_bytes=0)
        lumi.DraftExpertPlanner(self.cache, {}, bytes_per_token=1, max_bytes=0)
        with self.assertRaises(ValueError):
            self.policy().plan_tree({(1,): .1, (1, 3): .2}, max_nodes=2)
        with self.assertRaises(ValueError):
            self.policy().plan_tree({(): 1.0}, max_nodes=1)
        with self.assertRaises(ValueError):
            self.policy().plan_tree({(1,): 1.0}, max_nodes=-1)
        self.assertFalse(self.cache.resident_host_keys())

    def test_nonblocking_prefetch_joined_by_demand_exactly_once(self):
        started, release = threading.Event(), threading.Event()
        read = self.cache._reader.read_slices
        calls = []

        def gated(wants):
            calls.append(wants)
            started.set()
            if not release.wait(3):
                raise TimeoutError("prefetch blocked the draft thread")
            return read(wants)

        self.cache._reader.read_slices = gated
        try:
            self.assertEqual(self.policy().prefix([1, 3, 4]), 2)
            self.assertTrue(started.wait(2))
            self.assertIsNone(self.cache.prefetch([(0, 1)]))
            self.assertEqual(self.cache.resident_gpu_keys(), [])
        finally:
            release.set()
        banks = self.cache.fetch_experts(0, [1])[1]
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0]), 1)
        for name, arr in self.expected[0, 1].items():
            np.testing.assert_array_equal(banks[name], arr)
        self.assertEqual(self.cache.stats.ssd_read_bytes, self.row)
        self.cache.assert_invariants()

    def test_hint_failure_retries_on_demand_without_poisoning_pins(self):
        self.cache.fetch_experts(0, [0, 1], keep_pinned=True)
        read = self.cache._reader.read_slices

        def fail_read(wants):
            raise OSError(f"read failed for {len(wants)} rows")

        self.cache._reader.read_slices = fail_read
        try:
            job = self.cache.prefetch([(1, 2)])
            assert job is not None
            job.result(timeout=2)
            with self.assertRaises(OSError):
                self.cache.fetch_experts(1, [2])
        finally:
            self.cache._reader.read_slices = read
            self.cache.release_experts(0, [0, 1])
        self.assertEqual(self.cache.stats.prefetch_failures, 1)
        self.assertIn(2, self.cache.fetch_experts(1, [2]))
        self.cache.assert_invariants()


class TestInclusiveCacheAndAnchors(unittest.TestCase):
    def test_inclusion_invariant_and_metadata_only_gpu_eviction(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "pack"
            src.mkdir()
            expected = _make_ergo_mxfp4_checkpoint(src, n_layers=2, n_experts=6)
            pack = lumi.AlignedExpertPack.build_from_safetensors(
                src, dst, lumi.discover_ergo_bindings(src, [0, 1])
            )
            # Passing gpu_slots > host_slots must cap gpu_slots <= host_slots (Appendix A.3).
            capped = lumi.InclusiveExpertCache(pack, gpu_slots=10, host_slots=4, h2d_upload=_host_copy_uploader)
            self.assertEqual(capped.gpu_slots, 4)
            capped.close()

            cache = lumi.InclusiveExpertCache(
                pack,
                gpu_slots=2,
                host_slots=6,
                anchor_per_layer=0,
                h2d_upload=_host_copy_uploader,
            )
            try:
                # Cold fetch (0, 0) and (0, 1): 2 SSD misses.
                res0 = cache.fetch_experts(0, [0, 1])
                cache.assert_invariants()
                self.assertEqual((cache.stats.gpu_hits, cache.stats.host_hits, cache.stats.ssd_misses), (0, 0, 2))
                for e in (0, 1):
                    for k, arr in expected[(0, e)].items():
                        np.testing.assert_array_equal(res0[e][k], arr)

                # Fetch (0, 2) and (0, 3): evicts (0, 0) and (0, 1) from GPU ONLY; Host retains all 4.
                cache.fetch_experts(0, [2, 3])
                cache.assert_invariants()
                self.assertEqual(set(cache.resident_gpu_keys()), {(0, 2), (0, 3)})
                self.assertEqual(set(cache.resident_host_keys()), {(0, 0), (0, 1), (0, 2), (0, 3)})
                self.assertEqual(cache.stats.gpu_evictions, 2)
                self.assertEqual(cache.stats.host_evictions, 0)

                # Re-fetch (0, 0) and (0, 1): MUST hit Host L2 (h2=2, m=0), zero extra SSD reads!
                ssd_before = cache.stats.ssd_read_bytes
                res_warm = cache.fetch_experts(0, [0, 1])
                cache.assert_invariants()
                self.assertEqual(cache.stats.host_hits, 2)
                self.assertEqual(cache.stats.ssd_read_bytes, ssd_before)
                for e in (0, 1):
                    for k, arr in expected[(0, e)].items():
                        np.testing.assert_array_equal(res_warm[e][k], arr)
            finally:
                cache.close()

    def test_one_anchor_slot_per_layer_prevents_cross_layer_thrash(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "pack"
            src.mkdir()
            _make_ergo_mxfp4_checkpoint(src, n_layers=3, n_experts=6)
            pack = lumi.AlignedExpertPack.build_from_safetensors(
                src, dst, lumi.discover_ergo_bindings(src, [0, 1, 2])
            )

            # GPU pool holds 4 slots across 3 layers: 1 anchor/layer + 1 working slot.
            anchored = lumi.InclusiveExpertCache(
                pack, gpu_slots=4, host_slots=12, anchor_per_layer=1, h2d_upload=_host_copy_uploader
            )
            flat = lumi.InclusiveExpertCache(
                pack, gpu_slots=4, host_slots=12, anchor_per_layer=0, h2d_upload=_host_copy_uploader
            )
            try:
                for c in (anchored, flat):
                    # Establish hot anchors: (0, 0) hit 4x, (1, 1) hit 4x, (2, 2) hit 4x.
                    for _ in range(4):
                        c.fetch_experts(0, [0])
                        c.fetch_experts(1, [1])
                        c.fetch_experts(2, [2])
                    # Now sweep cold experts in layer 2 (experts 3, 4, 5).
                    for cold in (3, 4, 5):
                        c.fetch_experts(2, [cold])
                    c.assert_invariants()

                # Anchored cache preserves all 3 layers' hot anchors across the cold sweep!
                self.assertIn((0, 0), anchored.resident_gpu_keys())
                self.assertIn((1, 1), anchored.resident_gpu_keys())
                self.assertIn((2, 2), anchored.resident_gpu_keys())
                self.assertGreater(anchored.stats.anchor_protections, 0)

                # Flat LRU evicts layers 0 and 1's hot experts during layer 2's cold sweep.
                self.assertNotIn((0, 0), flat.resident_gpu_keys())
                self.assertNotIn((1, 1), flat.resident_gpu_keys())
            finally:
                anchored.close()
                flat.close()

    def test_live_anchor_maps_match_per_eviction_rescan(self):
        # The maintained anchor maps must pick exactly the same victims as the
        # O(layers x cache) rescan they replace: twin caches run identical
        # traffic and must stay byte-for-byte identical, counters included.
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "pack"
            src.mkdir()
            _make_ergo_mxfp4_checkpoint(src, n_layers=4, n_experts=16)
            pack = lumi.AlignedExpertPack.build_from_safetensors(
                src, dst, lumi.discover_ergo_bindings(src, [0, 1, 2, 3])
            )

            def make_cache(*, rescan: bool, apl: int = 1):
                c = lumi.InclusiveExpertCache(
                    pack, gpu_slots=6, host_slots=18, anchor_per_layer=apl,
                    h2d_upload=_host_copy_uploader,
                )
                if rescan:
                    def protected(self, table):
                        return {
                            a for layer in {k[0] for k in table}
                            for a in (self._scan_layer_anchor_locked(layer, table),)
                            if a is not None
                        }
                    c._protected_anchors_locked = types.MethodType(protected, c)
                return c

            rng = random.Random(7)
            hot = {layer: list(range(4)) for layer in range(4)}
            script = []
            for _ in range(160):
                layer = rng.randrange(4)
                if rng.random() < 0.2:
                    hot[layer].pop(0)
                    hot[layer].append(rng.randrange(16))
                picked = [rng.choice(hot[layer]) for _ in range(rng.randrange(1, 5))]
                script.append((layer, picked))

            def drive(c):
                drng = random.Random(11)  # same hint sequence on both arms
                outs = []
                for layer, experts in script:
                    outs.append(c.fetch_experts(layer, experts))
                    if drng.random() < 0.3:
                        fut = c.prefetch([(layer, drng.randrange(16))])
                        if fut is not None:
                            fut.result()  # join so the hint order is deterministic
                return outs

            results = {}
            for tag in ("live", "rescan"):
                c = make_cache(rescan=(tag == "rescan"))
                try:
                    outs = drive(c)
                    c.assert_invariants()
                    results[tag] = (
                        outs,
                        c.resident_gpu_keys(),
                        c.resident_host_keys(),
                        c.stats,
                    )
                finally:
                    c.close()
            for (a_out, a_gpu, a_host, a_stats), (b_out, b_gpu, b_host, b_stats) in (
                (results["live"], results["rescan"]),
            ):
                self.assertEqual(a_gpu, b_gpu)
                self.assertEqual(a_host, b_host)
                for field in (
                    "gpu_hits", "host_hits", "ssd_misses", "gpu_evictions",
                    "host_evictions", "anchor_protections",
                ):
                    self.assertEqual(getattr(a_stats, field), getattr(b_stats, field), field)
                for oa, ob in zip(a_out, b_out):
                    self.assertEqual(sorted(oa), sorted(ob))
                    for e in oa:
                        for bank in oa[e]:
                            np.testing.assert_array_equal(oa[e][bank], ob[e][bank])

            # Edge twin: anchor_per_layer=0 must stay a pure LRU — inserts may
            # not fabricate anchors the rescan arm never had.
            edge = {}
            for tag in ("live", "rescan"):
                c = make_cache(rescan=(tag == "rescan"), apl=0)
                try:
                    drive(c)
                    c.assert_invariants()
                    edge[tag] = (c.resident_gpu_keys(), c.resident_host_keys())
                finally:
                    c.close()
            self.assertEqual(edge["live"], edge["rescan"])

    def test_prefetch_before_first_access_still_gets_anchor_protection(self):
        # A layer's first access is when its already-prefetched members first
        # become anchor-eligible — the rescan this replaced protected the best
        # of them at the next eviction, and the live maps must too.
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "pack"
            src.mkdir()
            _make_ergo_mxfp4_checkpoint(src, n_layers=4, n_experts=16)
            pack = lumi.AlignedExpertPack.build_from_safetensors(
                src, dst, lumi.discover_ergo_bindings(src, [0, 1, 2, 3])
            )
            cache = lumi.InclusiveExpertCache(
                pack, gpu_slots=4, host_slots=5, anchor_per_layer=1,
                h2d_upload=_host_copy_uploader,
            )
            try:
                job = cache.prefetch([(3, 7), (3, 2), (3, 3)])
                job.result()
                cache.fetch_experts(2, [4, 1])
                cache.fetch_experts(3, [1])
                host = cache.resident_host_keys()
                # Tied scores resolve to the oldest member, as the rescan did:
                # (3, 7) stays protected, (3, 2) is the LRU victim.
                self.assertIn((3, 7), host)
                self.assertNotIn((3, 2), host)
                cache.assert_invariants()
            finally:
                cache.close()

    def test_no_speculative_prefetch_only_requested_experts_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "pack"
            src.mkdir()
            _make_ergo_mxfp4_checkpoint(src, n_layers=2, n_experts=8)
            pack = lumi.AlignedExpertPack.build_from_safetensors(
                src, dst, lumi.discover_ergo_bindings(src, [0, 1])
            )
            cache = lumi.InclusiveExpertCache(pack, gpu_slots=4, host_slots=8, h2d_upload=_host_copy_uploader)
            try:
                cache.fetch_experts(0, [2, 5])
                self.assertEqual(cache.stats.ssd_misses, 2)
                self.assertEqual(set(cache.resident_host_keys()), {(0, 2), (0, 5)})
                self.assertEqual(set(cache.resident_gpu_keys()), {(0, 2), (0, 5)})
            finally:
                cache.close()

    def test_overlapped_h2d_and_ssd_decode_eq2(self):
        """Verify host-only hits (h2) launch H2D concurrently with SSD miss reads (m)."""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "pack"
            src.mkdir()
            _make_ergo_mxfp4_checkpoint(src, n_layers=1, n_experts=6)
            pack = lumi.AlignedExpertPack.build_from_safetensors(
                src, dst, lumi.discover_ergo_bindings(src, [0])
            )

            h2d_started = threading.Event()
            ssd_started = threading.Event()
            overlap_observed = {"both_in_flight": False}
            arm = {"active": False}

            def tracked_h2d(payload: lumi.HostExpertPayload):
                if arm["active"] and payload.expert == 0:
                    h2d_started.set()
                    if ssd_started.wait(timeout=2.0):
                        overlap_observed["both_in_flight"] = True
                return _host_copy_uploader(payload)

            cache = lumi.InclusiveExpertCache(
                pack, gpu_slots=2, host_slots=6, anchor_per_layer=0, h2d_upload=tracked_h2d
            )
            orig_ssd = cache._read_ssd_batch

            def tracked_ssd(keys):
                if arm["active"] and (0, 4) in keys:
                    ssd_started.set()
                    if h2d_started.wait(timeout=2.0):
                        overlap_observed["both_in_flight"] = True
                return orig_ssd(keys)

            cache._read_ssd_batch = tracked_ssd  # type: ignore[method-assign]
            try:
                # Warm (0, 0), then evict it from GPU so (0, 0) is a Host-only hit (h2).
                cache.fetch_experts(0, [0, 1])
                cache.fetch_experts(0, [2, 3])
                self.assertNotIn((0, 0), cache.resident_gpu_keys())
                self.assertIn((0, 0), cache.resident_host_keys())

                # Now fetch h2=(0, 0) together with SSD miss m=(0, 4): both MUST overlap in flight!
                arm["active"] = True
                cache.fetch_experts(0, [0, 4])
                cache.assert_invariants()
                self.assertTrue(overlap_observed["both_in_flight"], "H2D copy for h2 did not overlap with SSD read for m")
                self.assertGreaterEqual(cache.stats.overlapped_steps, 1)
            finally:
                cache.close()

    def test_inflight_h2d_refcount_prevents_host_slot_overwrite(self):
        """Appendix A.3: a host slot feeding an in-flight H2D copy must not be evicted by an SSD miss."""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "pack"
            src.mkdir()
            _make_ergo_mxfp4_checkpoint(src, n_layers=1, n_experts=4)
            pack = lumi.AlignedExpertPack.build_from_safetensors(
                src, dst, lumi.discover_ergo_bindings(src, [0])
            )

            h2d_gate = threading.Event()
            h2d_in = threading.Event()
            ref_during_h2d = {"val": 0}
            arm = {"active": False}

            cache_holder: list[lumi.InclusiveExpertCache] = []

            def gated_h2d(payload: lumi.HostExpertPayload):
                if arm["active"] and payload.expert == 0:
                    c = cache_holder[0]
                    with c._lock:
                        ref_during_h2d["val"] = c._host[(0, 0)].inflight_h2d_refs
                    h2d_in.set()
                    h2d_gate.wait(timeout=2.0)
                return _host_copy_uploader(payload)

            cache = lumi.InclusiveExpertCache(
                pack, gpu_slots=2, host_slots=3, anchor_per_layer=0, h2d_upload=gated_h2d
            )
            cache_holder.append(cache)
            orig_ssd = cache._read_ssd_batch

            def release_after_ssd(keys):
                out = orig_ssd(keys)
                if arm["active"]:
                    # Wait until h2 H2D is holding its refcount, then release after verifying.
                    h2d_in.wait(timeout=2.0)
                    h2d_gate.set()
                return out

            cache._read_ssd_batch = release_after_ssd  # type: ignore[method-assign]
            try:
                cache.fetch_experts(0, [0, 1])
                cache.fetch_experts(0, [1, 2])  # (0, 0) evicted from GPU, stays in Host (host full: 0,1,2)
                arm["active"] = True
                # Fetch h2=(0, 0) + miss=(0, 3): Host must evict (0, 2) or (0, 1), NEVER in-flight (0, 0)!
                res = cache.fetch_experts(0, [0, 3])
                self.assertIn(0, res)
                self.assertIn(3, res)
                self.assertGreaterEqual(ref_during_h2d["val"], 1)
                cache.assert_invariants()
                with cache._lock:
                    for hslot in cache._host.values():
                        self.assertEqual(hslot.inflight_h2d_refs, 0)
            finally:
                cache.close()

    def test_unified_memory_mode_avoids_duplicate_h2d_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "pack"
            src.mkdir()
            _make_ergo_mxfp4_checkpoint(src, n_layers=1, n_experts=4)
            pack = lumi.AlignedExpertPack.build_from_safetensors(
                src, dst, lumi.discover_ergo_bindings(src, [0])
            )
            cache = lumi.InclusiveExpertCache(
                pack, gpu_slots=4, host_slots=4, unified_memory=True, h2d_upload=_host_copy_uploader
            )
            try:
                cache.fetch_experts(0, [0, 1])
                self.assertEqual(cache.stats.h2d_bytes, 0)
                self.assertGreater(cache.stats.ssd_read_bytes, 0)
                cache.assert_invariants()
            finally:
                cache.close()


class TestNextLayerPrefetch(unittest.TestCase):
    """A1706: next-layer streaming prefetch warms the Host tier before the
    next layer's decode fetch, overlapping the SSD read with current-layer
    compute, and stays a no-op when the cache is already warm."""

    def _cache(self, tmp, n_layers=2, n_experts=6, **kw):
        src = Path(tmp) / "src"
        dst = Path(tmp) / "pack"
        src.mkdir()
        _make_ergo_mxfp4_checkpoint(src, n_layers=n_layers, n_experts=n_experts)
        pack = lumi.AlignedExpertPack.build_from_safetensors(
            src, dst, lumi.discover_ergo_bindings(src, list(range(n_layers)))
        )
        return lumi.InclusiveExpertCache(pack, h2d_upload=_host_copy_uploader, **kw)

    def test_next_layer_prefetch_starts_before_current_layer_compute(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = self._cache(tmp, gpu_slots=2, host_slots=8, anchor_per_layer=0)
            ssd_started = threading.Event()
            ssd_release = threading.Event()
            orig_ssd = cache._read_ssd_batch

            def gated_ssd(keys):
                if any(k[0] == 1 for k in keys):
                    ssd_started.set()
                    ssd_release.wait(timeout=2.0)  # hold the read "in flight" until released
                return orig_ssd(keys)

            cache._read_ssd_batch = gated_ssd  # type: ignore[method-assign]
            try:
                # Layer 0 decodes first; its route set predicts layer 1.
                cache.fetch_experts(0, [0, 1])
                fut = cache.prefetch_next_layer(1, [2, 3])
                # The next layer's SSD read must have *begun* before the
                # current layer's next compute (fetch) completes.
                self.assertIsNotNone(fut)
                self.assertTrue(ssd_started.wait(timeout=2.0), "prefetch never started")
                self.assertEqual(cache.stats.next_layer_prefetches, 1)
                # A second hint while one is in flight is dropped, not queued.
                self.assertIsNone(cache.prefetch_next_layer(1, [4]))
                ssd_release.set()
                fut.result(timeout=2.0)
                self.assertIn((1, 2), cache.resident_host_keys())
                self.assertIn((1, 3), cache.resident_host_keys())
                self.assertNotIn((1, 2), cache.resident_gpu_keys())  # Host only: demand still loads GPU
                # Demand fetch now hits the warmed Host tier, attributed to the prefetch.
                before = cache.stats.ssd_misses
                cache.fetch_experts(1, [2, 3])
                self.assertEqual(cache.stats.ssd_misses, before)
                self.assertEqual(cache.stats.next_layer_prefetch_hits, 2)
                cache.assert_invariants()
            finally:
                cache.close()

    def test_next_layer_prefetch_noop_when_warm_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = self._cache(tmp, gpu_slots=2, host_slots=8, anchor_per_layer=0)
            try:
                self.assertIsNone(cache.prefetch_next_layer(1, []))
                cache.fetch_experts(1, [0, 1])
                # Already host-resident: no hint, no stats.
                self.assertIsNone(cache.prefetch_next_layer(1, [0, 1]))
                self.assertEqual(cache.stats.next_layer_prefetches, 0)
            finally:
                cache.close()


class TestWavePrefillScheduler(unittest.TestCase):
    def test_wave_prefill_overlaps_next_wave_load_with_compute_and_matches_resident(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "pack"
            src.mkdir()
            expected = _make_ergo_mxfp4_checkpoint(src, n_layers=1, n_experts=10)
            pack = lumi.AlignedExpertPack.build_from_safetensors(
                src, dst, lumi.discover_ergo_bindings(src, [0])
            )

            events: list[tuple[str, int]] = []
            events_lock = threading.Lock()
            wave0_computing = threading.Event()
            wave1_loaded = threading.Event()

            cache = lumi.InclusiveExpertCache(
                pack, gpu_slots=4, host_slots=10, anchor_per_layer=0, h2d_upload=_host_copy_uploader
            )
            orig_fetch = cache.fetch_experts

            def tracked_fetch(layer, experts, *, keep_pinned=False):
                out = orig_fetch(layer, experts, keep_pinned=keep_pinned)
                with events_lock:
                    events.append(("loaded", min(experts)))
                if min(experts) == 2:
                    wave1_loaded.set()
                return out

            cache.fetch_experts = tracked_fetch  # type: ignore[method-assign]
            sched = lumi.WavePrefillScheduler(cache, wave_size=2, sync_fn=lambda _: None)
            try:
                # 6 tokens x top-2 routes hitting ONLY experts {0, 1, 2, 3, 4, 5} (experts 6..9 unrouted!).
                routes = np.array([[5, 0], [1, 4], [2, 3], [0, 2], [4, 5], [3, 1]], dtype=np.int64)
                x = np.arange(6 * 4, dtype=np.float32).reshape(6, 4)

                def _eval_expert_fn(x_vec: np.ndarray, banks: dict[str, np.ndarray]) -> np.ndarray:
                    # Deterministic bit-exact reduction over packed weights + scales.
                    w = banks["fc1.weight"].view(np.uint8).astype(np.float32)[:4, :4]
                    s = banks["fc1.scales"].astype(np.float32)[:4, 0]
                    return (x_vec @ w) + s

                def compute_wave(wave_experts, banks, flat_positions):
                    with events_lock:
                        events.append(("compute_start", min(wave_experts)))
                    if min(wave_experts) == 0:
                        wave0_computing.set()
                        # Wait briefly for wave 1 prefetch to overlap with wave 0 compute!
                        wave1_loaded.wait(timeout=2.0)
                    out_rows = np.empty((len(flat_positions), 4), dtype=np.float32)
                    flat_routes = routes.reshape(-1)
                    for i, pos in enumerate(flat_positions):
                        tok = int(pos) // 2
                        e = int(flat_routes[pos])
                        out_rows[i] = _eval_expert_fn(x[tok], banks[e])
                    with events_lock:
                        events.append(("compute_end", min(wave_experts)))
                    return out_rows

                wave_outs = sched.run_layer(0, routes, compute_wave)
                # Reassemble wave outputs into (6, 2, 4).
                got = np.empty((12, 4), dtype=np.float32)
                for _, pos, out_rows in wave_outs:
                    got[pos] = out_rows
                got = got.reshape(6, 2, 4)

                # Reference: resident evaluation over all routes directly.
                ref = np.empty((6, 2, 4), dtype=np.float32)
                for t in range(6):
                    for k in range(2):
                        e = int(routes[t, k])
                        ref[t, k] = _eval_expert_fn(x[t], expected[(0, e)])

                np.testing.assert_array_equal(got, ref)
                # Only the 6 routed experts were ever read — unrouted experts 6..9 untouched (Appendix A.4)!
                self.assertEqual(cache.stats.ssd_misses, 6)
                self.assertEqual(cache.stats.wave_count, 3)
                self.assertEqual(cache.stats.wave_prefetches, 2)
                self.assertTrue(wave1_loaded.is_set())
                # Verify Wave 1 loaded BEFORE Wave 0 finished computing (double-buffered overlap)!
                idx_w1_loaded = events.index(("loaded", 2))
                idx_w0_end = events.index(("compute_end", 0))
                self.assertLess(idx_w1_loaded, idx_w0_end, f"Wave 1 did not overlap Wave 0 compute: {events}")
                # Verify Wave 2 did NOT load before Wave 0 finished computing (Figure 3b slot-group A fence)!
                idx_w2_loaded = events.index(("loaded", 4))
                self.assertGreater(idx_w2_loaded, idx_w0_end, f"Wave 2 overwrote slot group A early: {events}")
                cache.assert_invariants()
            finally:
                sched.close()
                cache.close()


class TestErgoStreamLumiIntegration(unittest.TestCase):
    def test_ergo_expert_store_protects_layer_anchor_in_subprocess(self):
        script = r"""
import json, struct, sys, tempfile, types
from pathlib import Path
import numpy as np

sys.path.insert(0, sys.argv[1])
mlx = types.ModuleType("mlx")
core = types.ModuleType("mlx.core")
core.array = np.asarray
core.zeros = np.zeros
core.stack = np.stack
core.eval = lambda *a, **kw: None
nn = types.ModuleType("mlx.nn")
nn.Module = object
mlx.core, mlx.nn = core, nn
sys.modules["mlx"], sys.modules["mlx.core"], sys.modules["mlx.nn"] = mlx, core, nn

from mlx_omarchy_ergo.stream import ExpertStore

with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    tensors = {}
    for layer in (0, 1):
        for proj in ("up_proj", "down_proj"):
            stem = f"layers.{layer}.feed_forward.{proj}"
            tensors[stem] = np.arange(6 * 8, dtype=np.uint8).reshape(6, 2, 4)
            tensors[stem + "_scale"] = np.arange(6 * 2, dtype=np.uint8).reshape(6, 2, 1)
    hdr, blob = {}, b""
    for name, arr in tensors.items():
        raw = arr.tobytes()
        hdr[name] = {"dtype": "U8", "shape": list(arr.shape), "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    enc = json.dumps(hdr).encode()
    (d / "shard.safetensors").write_bytes(struct.pack("<Q", len(enc)) + enc + blob)
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(tensors, "shard.safetensors")}))

    # 3-entry cap (30 bytes): hot anchor (0, fc1, 0) must survive layer-1 cold sweep.
    store = ExpertStore(d, cache_bytes=30, anchor_per_layer=1)
    for _ in range(4):
        store.get(0, "fc1", 0)
    for e in (1, 2, 3, 4):
        store.get(1, "fc1", e)
    assert (0, "fc1", 0) in store.cache, f"layer-0 anchor evicted: {list(store.cache)}"
    assert store.anchor_protections > 0
    store.close()
print("ok")
"""
        r = subprocess.run([sys.executable, "-c", script, str(SERVE_DIR)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:] or r.stdout[-2000:])

    def test_lumi_streamed_switch_mlp_wave_prefill_and_decode_parity_in_subprocess(self):
        script = r"""
import json, struct, sys, tempfile, types
from pathlib import Path
import numpy as np

sys.path.insert(0, sys.argv[1])
mlx = types.ModuleType("mlx")
core = types.ModuleType("mlx.core")
core.uint32 = np.uint32
core.array = lambda a, dtype=None: np.asarray(a, dtype=dtype)
core.zeros = lambda shape, dtype=None: np.zeros(shape, dtype=dtype)
core.stack = lambda arrs: np.stack(arrs)
core.concatenate = lambda arrs, axis=0: np.concatenate(arrs, axis=axis)
core.take = lambda a, idx, axis=0: np.take(a, idx, axis=axis)
core.eval = lambda *a, **kw: None
nn = types.ModuleType("mlx.nn")
nn.Module = object
mlx.core, mlx.nn = core, nn
sys.modules["mlx"], sys.modules["mlx.core"], sys.modules["mlx.nn"] = mlx, core, nn

from omarchy_mlx import lumi_expert_cache as lumi
from mlx_omarchy_ergo.stream import LumiExpertStore, LumiStreamedSwitchMLP

class FakeSwitchLinear:
    def __init__(self, w, s):
        self.weight = w
        self.scales = s

class FakeSwitchMLP:
    def __init__(self, w1, s1, w2, s2):
        self.fc1 = FakeSwitchLinear(w1, s1)
        self.fc2 = FakeSwitchLinear(w2, s2)
    def __call__(self, x, indices):
        # Deterministic pure-numpy stand-in for SwitchMLP forward: (..., D) -> (..., K, D)
        idx = np.asarray(indices, dtype=np.int64)
        d = x.shape[-1]
        x_flat = x.reshape(-1, d)
        idx_flat = idx.reshape(x_flat.shape[0], -1)
        k = idx_flat.shape[1]
        out = np.empty((x_flat.shape[0], k, d), dtype=np.float32)
        for i in range(x_flat.shape[0]):
            for j in range(k):
                e = int(idx_flat[i, j])
                w1 = self.fc1.weight[e].view(np.uint8).astype(np.float32)[:d, :d]
                s1 = self.fc1.scales[e].astype(np.float32)[:d, 0]
                w2 = self.fc2.weight[e].view(np.uint8).astype(np.float32)[:d, :d]
                s2 = self.fc2.scales[e].astype(np.float32)[:d, 0]
                h = np.maximum(0.0, (x_flat[i] @ w1) + s1)
                out[i, j] = (h @ w2) + s2
        return out.reshape(*idx.shape, d)

rng = np.random.default_rng(77)
n_exp = 8
with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / "src"
    pack_dir = Path(tmp) / "pack"
    src.mkdir()
    up_w = rng.integers(0, 16, size=(n_exp, 4, 16), dtype=np.uint8)
    up_s = rng.integers(1, 8, size=(n_exp, 4, 2), dtype=np.uint8)
    dn_w = rng.integers(0, 16, size=(n_exp, 4, 16), dtype=np.uint8)
    dn_s = rng.integers(1, 8, size=(n_exp, 4, 2), dtype=np.uint8)
    tensors = {
        "layers.0.feed_forward.up_proj": up_w,
        "layers.0.feed_forward.up_proj_scale": up_s,
        "layers.0.feed_forward.down_proj": dn_w,
        "layers.0.feed_forward.down_proj_scale": dn_s,
    }
    hdr, blob = {}, b""
    for name, arr in tensors.items():
        raw = arr.tobytes()
        hdr[name] = {"dtype": "U8", "shape": list(arr.shape), "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    enc = json.dumps(hdr).encode()
    (src / "shard.safetensors").write_bytes(struct.pack("<Q", len(enc)) + enc + blob)
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(tensors, "shard.safetensors")}))

    binds = lumi.discover_ergo_bindings(src, [0])
    pack = lumi.AlignedExpertPack.build_from_safetensors(src, pack_dir, binds, verify_checksum=True)
    row_b = pack.row_bytes

    resident = FakeSwitchMLP(up_w.view(np.uint32), up_s, dn_w.view(np.uint32), dn_s)
    switch_copy = FakeSwitchMLP(up_w.view(np.uint32).copy(), up_s.copy(), dn_w.view(np.uint32).copy(), dn_s.copy())
    # GPU holds 4 expert rows, Host holds 8, wave_size = 2 -> 6-expert prefill runs 3 double-buffered waves!
    store = LumiExpertStore(src, [0], gpu_cache_bytes=4 * row_b, host_cache_bytes=8 * row_b, aligned_pack_dir=pack_dir, wave_size=2)
    streamed = LumiStreamedSwitchMLP(switch_copy, store, 0)

    # 1) Multi-token prefill spanning 3 waves (6 unique experts > wave_size=2).
    x_pre = rng.standard_normal((1, 5, 4)).astype(np.float32)
    idx_pre = np.array([[[5, 0], [1, 4], [2, 3], [0, 2], [4, 5]]], dtype=np.uint32)
    got_pre = streamed(x_pre, idx_pre)
    ref_pre = resident(x_pre, idx_pre)
    np.testing.assert_array_equal(got_pre, ref_pre)
    assert store.stats.wave_count == 3, store.stats
    assert store.stats.wave_prefetches == 2, store.stats
    assert store.stats.ssd_misses == 6, store.stats  # experts 6, 7 untouched

    # 2) Single-token decode hitting GPU/Host cache cleanly.
    x_dec = rng.standard_normal((1, 1, 4)).astype(np.float32)
    idx_dec = np.array([[[0, 6]]], dtype=np.uint32)
    got_dec = streamed(x_dec, idx_dec)
    ref_dec = resident(x_dec, idx_dec)
    np.testing.assert_array_equal(got_dec, ref_dec)
    assert store.stats.ssd_misses == 7
    # Inclusive cache: held reports total host-resident bytes (>= gpu_held when host_slots > gpu_slots).
    assert store.held == store.host_held == 7 * row_b, (store.held, store.host_held, store.gpu_held)
    assert store.gpu_held == 4 * row_b, store.gpu_held
    store.cache.assert_invariants()
    store.close()

    # 3) Empty-binding checkpoint must fail fast instead of falling back to row_bytes=1.
    empty_src = Path(tmp) / "empty_src"
    empty_src.mkdir()
    (empty_src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    try:
        LumiExpertStore(empty_src, [0], gpu_cache_bytes=1 << 30)
        raise AssertionError("expected ValueError on empty bindings")
    except ValueError:
        pass

    # 4) 3-bank checkpoint is discovered automatically by LumiExpertStore, and mismatched
    #    bank names are refused cleanly by LumiStreamedSwitchMLP.
    src3 = Path(tmp) / "src3"
    src3.mkdir()
    g_w = rng.integers(0, 16, size=(4, 4, 8), dtype=np.uint8)
    g_s = rng.integers(1, 8, size=(4, 4, 1), dtype=np.uint8)
    t3 = {
        "model.layers.0.mlp.experts.gate_proj.weight": g_w,
        "model.layers.0.mlp.experts.gate_proj.scales": g_s,
        "model.layers.0.mlp.experts.up_proj.weight": g_w,
        "model.layers.0.mlp.experts.up_proj.scales": g_s,
        "model.layers.0.mlp.experts.down_proj.weight": g_w,
        "model.layers.0.mlp.experts.down_proj.scales": g_s,
    }
    h3, b3 = {}, b""
    for name, arr in t3.items():
        raw = arr.tobytes()
        h3[name] = {"dtype": "U8", "shape": list(arr.shape), "data_offsets": [len(b3), len(b3) + len(raw)]}
        b3 += raw
    e3 = json.dumps(h3).encode()
    (src3 / "s.safetensors").write_bytes(struct.pack("<Q", len(e3)) + e3 + b3)
    (src3 / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(t3, "s.safetensors")}))
    store3 = LumiExpertStore(src3, [0], gpu_cache_bytes=2 * 600, host_cache_bytes=4 * 600)
    assert "gate_proj.weight" in store3.bank_names and "down_proj.scales" in store3.bank_names
    try:
        LumiStreamedSwitchMLP(FakeSwitchMLP(up_w.view(np.uint32).copy(), up_s.copy(), dn_w.view(np.uint32).copy(), dn_s.copy()), store3, 0)
        raise AssertionError("expected ValueError on bank name mismatch")
    except ValueError:
        pass
    store3.close()
print("ok")
"""
        r = subprocess.run([sys.executable, "-c", script, str(SERVE_DIR)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:] or r.stdout[-2000:])


    def test_decode_next_layer_prefetch_flag_on_starts_before_layer0_compute(self):
        script = r"""
import json, struct, sys, tempfile, types
from pathlib import Path
import numpy as np

sys.path.insert(0, sys.argv[1])
mlx = types.ModuleType("mlx")
core = types.ModuleType("mlx.core")
core.uint32 = np.uint32
core.array = lambda a, dtype=None: np.asarray(a, dtype=dtype)
core.zeros = lambda shape, dtype=None: np.zeros(shape, dtype=dtype)
core.stack = lambda arrs: np.stack(arrs)
core.concatenate = lambda arrs, axis=0: np.concatenate(arrs, axis=axis)
core.take = lambda a, idx, axis=0: np.take(a, idx, axis=axis)
core.eval = lambda *a, **kw: None
nn = types.ModuleType("mlx.nn")
nn.Module = object
mlx.core, mlx.nn = core, nn
sys.modules["mlx"], sys.modules["mlx.core"], sys.modules["mlx.nn"] = mlx, core, nn

from omarchy_mlx import lumi_expert_cache as lumi
from mlx_omarchy_ergo.stream import LumiExpertStore, LumiStreamedSwitchMLP

class FakeSwitchLinear:
    def __init__(self, w, s):
        self.weight = w; self.scales = s
class FakeSwitchMLP:
    def __init__(self, w1, s1, w2, s2):
        self.fc1 = FakeSwitchLinear(w1, s1); self.fc2 = FakeSwitchLinear(w2, s2)
    def __call__(self, x, indices):
        idx = np.asarray(indices, dtype=np.int64)
        d = x.shape[-1]; x_flat = x.reshape(-1, d)
        idx_flat = idx.reshape(x_flat.shape[0], -1); k = idx_flat.shape[1]
        out = np.empty((x_flat.shape[0], k, d), dtype=np.float32)
        for i in range(x_flat.shape[0]):
            for j in range(k):
                e = int(idx_flat[i, j])
                w1 = self.fc1.weight[e].view(np.uint8).astype(np.float32)[:d, :d]
                s1 = self.fc1.scales[e].astype(np.float32)[:d, 0]
                w2 = self.fc2.weight[e].view(np.uint8).astype(np.float32)[:d, :d]
                s2 = self.fc2.scales[e].astype(np.float32)[:d, 0]
                h = np.maximum(0.0, (x_flat[i] @ w1) + s1)
                out[i, j] = (h @ w2) + s2
        return out.reshape(*idx.shape, d)

rng = np.random.default_rng(77)
n_exp = 8
with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / "src"; pack_dir = Path(tmp) / "pack"; src.mkdir()
    tensors = {}
    for layer in (0, 1):
        up_w = rng.integers(0, 16, size=(n_exp, 4, 16), dtype=np.uint8)
        up_s = rng.integers(1, 8, size=(n_exp, 4, 2), dtype=np.uint8)
        dn_w = rng.integers(0, 16, size=(n_exp, 4, 16), dtype=np.uint8)
        dn_s = rng.integers(1, 8, size=(n_exp, 4, 2), dtype=np.uint8)
        tensors[f"layers.{layer}.feed_forward.up_proj"] = up_w
        tensors[f"layers.{layer}.feed_forward.up_proj_scale"] = up_s
        tensors[f"layers.{layer}.feed_forward.down_proj"] = dn_w
        tensors[f"layers.{layer}.feed_forward.down_proj_scale"] = dn_s
    hdr, blob = {}, b""
    for name, arr in tensors.items():
        raw = arr.tobytes()
        hdr[name] = {"dtype": "U8", "shape": list(arr.shape), "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    enc = json.dumps(hdr).encode()
    (src / "shard.safetensors").write_bytes(struct.pack("<Q", len(enc)) + enc + blob)
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(tensors, "shard.safetensors")}))

    binds = lumi.discover_ergo_bindings(src, [0, 1])
    pack = lumi.AlignedExpertPack.build_from_safetensors(src, pack_dir, binds, verify_checksum=True)
    row_b = pack.row_bytes

    # Flag OFF by default: decode issues no next-layer hints.
    store_off = LumiExpertStore(src, [0, 1], gpu_cache_bytes=8 * row_b, host_cache_bytes=16 * row_b,
                                aligned_pack_dir=pack_dir, wave_size=4, next_layer_prefetch=False)
    assert store_off.next_layer_prefetch is False, store_off.next_layer_prefetch
    m0 = LumiStreamedSwitchMLP(FakeSwitchMLP(rng.integers(0, 16, size=(n_exp, 4, 16), dtype=np.uint8).view(np.uint32),
                                            rng.integers(1, 8, size=(n_exp, 4, 2), dtype=np.uint8),
                                            rng.integers(0, 16, size=(n_exp, 4, 16), dtype=np.uint8).view(np.uint32),
                                            rng.integers(1, 8, size=(n_exp, 4, 2), dtype=np.uint8)), store_off, 0)
    m1 = LumiStreamedSwitchMLP(FakeSwitchMLP(rng.integers(0, 16, size=(n_exp, 4, 16), dtype=np.uint8).view(np.uint32),
                                            rng.integers(1, 8, size=(n_exp, 4, 2), dtype=np.uint8),
                                            rng.integers(0, 16, size=(n_exp, 4, 16), dtype=np.uint8).view(np.uint32),
                                            rng.integers(1, 8, size=(n_exp, 4, 2), dtype=np.uint8)), store_off, 1)
    x = rng.standard_normal((1, 1, 4)).astype(np.float32)
    m0(x, np.array([[[0, 1]]], dtype=np.uint32)); m1(x, np.array([[[2, 3]]], dtype=np.uint32))
    assert store_off.cache.stats.next_layer_prefetches == 0, store_off.cache.stats
    store_off.close()

    # Flag ON: layer-0 decode must start warming layer 1's last-seen experts
    # BEFORE layer-0 compute finishes. A gated SSD read proves the start.
    import threading
    started = threading.Event(); release = threading.Event()
    release.set()  # first decode + eviction run ungated
    # 4 host slots / 2 GPU slots, no anchors: token 1 fills the host tier,
    # leaving GPU headroom so a prefetch has slots to warm into; the
    # (0,4..7) sweep then evicts (0,0),(0,1),(1,2),(1,3) in LRU order.
    store = LumiExpertStore(src, [0, 1], gpu_cache_bytes=2 * row_b, host_cache_bytes=4 * row_b,
                            aligned_pack_dir=pack_dir, wave_size=4, next_layer_prefetch=True, anchor_per_layer=0)
    orig_ssd = store.cache._read_ssd_batch
    def gated_ssd(keys):
        if any(k[0] == 1 for k in keys):
            started.set(); release.wait(timeout=2.0)
        return orig_ssd(keys)
    store.cache._read_ssd_batch = gated_ssd
    layer0 = LumiStreamedSwitchMLP(FakeSwitchMLP(rng.integers(0, 16, size=(n_exp, 4, 16), dtype=np.uint8).view(np.uint32),
                                                rng.integers(1, 8, size=(n_exp, 4, 2), dtype=np.uint8),
                                                rng.integers(0, 16, size=(n_exp, 4, 16), dtype=np.uint8).view(np.uint32),
                                                rng.integers(1, 8, size=(n_exp, 4, 2), dtype=np.uint8)), store, 0)
    layer1 = LumiStreamedSwitchMLP(FakeSwitchMLP(rng.integers(0, 16, size=(n_exp, 4, 16), dtype=np.uint8).view(np.uint32),
                                                rng.integers(1, 8, size=(n_exp, 4, 2), dtype=np.uint8),
                                                rng.integers(0, 16, size=(n_exp, 4, 16), dtype=np.uint8).view(np.uint32),
                                                rng.integers(1, 8, size=(n_exp, 4, 2), dtype=np.uint8)), store, 1)
    # First decode token: layer 1 has no recorded routes, so no hint yet.
    layer0(x, np.array([[[0, 1]]], dtype=np.uint32)); layer1(x, np.array([[[2, 3]]], dtype=np.uint32))
    assert store.cache.stats.next_layer_prefetches == 0, store.cache.stats
    assert (1, 2) in store.cache.resident_host_keys() and (1, 3) in store.cache.resident_host_keys()
    # Evict layer 1's (1, 2)/(1, 3) from the Host tier with layer-0 traffic
    # only, so layer 1's last-seen route (2, 3) stays the prediction.
    layer0(x, np.array([[[4, 5]]], dtype=np.uint32))
    layer0(x, np.array([[[6, 7]]], dtype=np.uint32))
    assert (1, 2) not in store.cache.resident_host_keys() and (1, 3) not in store.cache.resident_host_keys(), store.cache.resident_host_keys()
    # Second token, run layer 0 in a thread: the prefetch for layer 1 must
    # start BEFORE layer 0's own decode completes (thread still blocked on
    # the gated layer-1 read queued behind it in the serialized io pool).
    started.clear(); release.clear()
    t = threading.Thread(target=lambda: layer0(x, np.array([[[4, 1]]], dtype=np.uint32)))
    t.start()
    assert started.wait(timeout=2.0), "next-layer prefetch did not start during layer-0 decode"
    assert t.is_alive(), "layer 0 finished before the prefetch was released"
    release.set(); t.join(timeout=2.0)
    assert not t.is_alive()
    assert store.cache.stats.next_layer_prefetches >= 1, store.cache.stats
    store.cache.assert_invariants()
    store.close()
print("ok")
"""
        r = subprocess.run([sys.executable, "-c", script, str(SERVE_DIR)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:] or r.stdout[-2000:])


if __name__ == "__main__":
    unittest.main()


class TestWaveGroupingArgsort(unittest.TestCase):
    """The one-pass argsort wave grouping matches the unique()+isin() pair
    exactly — same waves, same ascending flat positions — on shapes the
    scheduler sees in practice."""

    def _old_plan(self, idx, wave_size):
        unique = [int(e) for e in np.unique(idx)]
        waves = [unique[i : i + wave_size] for i in range(0, len(unique), wave_size)]
        positions = []
        for wave in waves:
            mask = np.isin(idx, wave)
            positions.append(np.nonzero(mask)[0])
        return waves, positions

    def test_parity_random_route_tables(self):
        rng = np.random.default_rng(0)
        for _ in range(120):
            span = int(rng.integers(1, 200))
            n = int(rng.integers(1, 4000))
            idx = rng.integers(0, span, size=n)
            wave_size = int(rng.integers(1, 20))
            store = object.__new__(lumi.WavePrefillScheduler)
            store.wave_size = wave_size
            got_waves, got_pos = store._plan_waves_with_positions(idx)
            exp_waves, exp_pos = self._old_plan(idx, wave_size)
            self.assertEqual(got_waves, exp_waves)
            self.assertEqual(len(got_pos), len(exp_pos))
            for got, exp in zip(got_pos, exp_pos):
                self.assertTrue(np.array_equal(got, exp))

    def test_routed_subset_and_empty(self):
        store = object.__new__(lumi.WavePrefillScheduler)
        store.wave_size = 2
        # Experts 6..9 unrouted (the overlap-test shape).
        idx = np.array([5, 0, 1, 4, 2, 3, 0, 2, 4, 5, 3, 1], dtype=np.int64)
        waves, positions = store._plan_waves_with_positions(idx)
        exp_waves, exp_pos = self._old_plan(idx, 2)
        self.assertEqual(waves, exp_waves)
        for got, exp in zip(positions, exp_pos):
            self.assertTrue(np.array_equal(got, exp))
        self.assertEqual(store.plan_waves(idx), exp_waves)
        # Empty input yields no waves, like np.unique on an empty array.
        empty = np.array([], dtype=np.int64)
        self.assertEqual(store.plan_waves(empty), [])
        waves, positions = store._plan_waves_with_positions(empty)
        self.assertEqual((waves, positions), ([], []))
