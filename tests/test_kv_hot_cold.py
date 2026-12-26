import sys
from pathlib import Path

import pytest

from omarchy_mlx.kv_hot_cold import MLXBlockCodec, TieredKV


class BytesCodec:
    nbytes = len

    def dump(self, file, block):
        file.write(block)

    def load(self, file):
        return file.read()


@pytest.mark.parametrize("disk", [False, True])
def test_shared_owner_lifecycle_and_namespace(tmp_path, disk):
    with TieredKV(16, BytesCodec(), cold_dir=tmp_path if disk else None) as cache:
        for session, namespace in [
            ("a", "tenant1"),
            ("b", "tenant1"),
            ("c", "tenant2"),
        ]:
            cache.open_session(session, namespace)
        cache.put("a", "prefix", b"shared")
        cache.put("a", "own", b"private")
        assert cache.get("b", "prefix") == b"shared"
        assert cache.get("c", "prefix") is None
        cache.pause("a")
        cache.pause("a")
        assert cache.hot_bytes == 6
        assert cache.tier("a", "prefix") == "hot"
        assert cache.tier("a", "own") == "cold"
        with pytest.raises(RuntimeError):
            cache.get("a", "own")
        cache.close_session("b")
        assert cache.tier("a", "prefix") == "cold"
        assert cache.hot_bytes == 0
        cache.resume("a")
        cache.resume("a")
        assert cache.get("a", "prefix") == b"shared"
        assert cache.get("a", "own") == b"private"
        assert cache.hot_bytes == 13
        cache.close_session("a")
        cache.open_session("a", "tenant1")
        assert cache.get("a", "prefix") is None
        assert cache.hot_bytes == 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("budget", [0, 1])
def test_oversized_blocks_never_admit(budget):
    with TieredKV(budget, BytesCodec()) as cache:
        cache.open_session("a", "model")
        cache.put("a", 1, b"kv")
        with pytest.raises(ValueError):
            cache.put("a", 1, b"new")
        for _ in range(3):
            assert cache.get("a", 1) == b"kv"
            assert cache.tier("a", 1) == "cold"
            assert cache.hot_bytes == 0


def test_frequency_beats_lru_on_bursty_agents():
    def hits(policy):
        with TieredKV(2, BytesCodec(), policy=policy) as cache:
            cache.open_session("owner", "model")
            cache.put("owner", "prefix", b"p")
            for _ in range(8):
                assert cache.get("owner", "prefix") == b"p"
            total = 0
            for agent in range(12):
                cache.open_session(agent, "model")
                for i in range(7):
                    cache.put(agent, (agent, i), b"s")
                total += cache.tier(agent, "prefix") == "hot"
                assert cache.get(agent, "prefix") == b"p"
                cache.pause(agent)
            return total

    assert hits("frequency") == 12
    assert hits("lru") == 0


@pytest.mark.parametrize("incoming", [b"n", b"new"])
def test_frequency_admission_spills_oldest_tied_blocks_first(incoming):
    # At this half-life, the first few ticks round to the same score.
    with TieredKV(4, BytesCodec(), half_life=1e30) as cache:
        cache.open_session("a", "model")
        for block, payload in enumerate((b"a", b"bb", b"c")):
            cache.put("a", block, payload)
        cache.put("a", "new", incoming)
        evicted = [cache.tier("a", block) for block in range(3)]
        assert evicted == ["cold", "hot" if len(incoming) == 1 else "cold", "hot"]
        assert cache.hot_bytes == 4
        assert cache.get("a", "new") == incoming


def test_decay_and_cold_access_eventually_promote_new_working_set():
    with TieredKV(1, BytesCodec(), half_life=2) as cache:
        cache.open_session("a", "model")
        cache.put("a", "old", b"o")
        for _ in range(16):
            cache.get("a", "old")
        cache.put("a", "new", b"n")
        assert cache.tier("a", "new") == "cold"
        for _ in range(5):
            assert cache.get("a", "new") == b"n"
        assert cache.tier("a", "new") == "hot"
        assert cache.get("a", "old") == b"o"


def test_failed_disk_spill_keeps_hot_block_and_cleans_partial_file(tmp_path):
    class BrokenCodec(BytesCodec):
        def dump(self, file, block):
            file.write(block[:1])
            raise OSError("short write")

    with TieredKV(8, BrokenCodec(), cold_dir=tmp_path) as cache:
        cache.open_session("a", "model")
        cache.put("a", "k", b"kv")
        with pytest.raises(OSError, match="short write"):
            cache.pause("a")
        assert not list(tmp_path.glob("*/*"))
        assert cache.hot_bytes == 2
        assert cache.get("a", "k") == b"kv"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux pathname restore")
def test_disk_mlx_materializes_once_before_discard_and_unlink(tmp_path, monkeypatch):
    import omarchy_mlx.kv_hot_cold as tiering

    mx = pytest.importorskip("mlx.core")
    codec = MLXBlockCodec()
    block = {"k": mx.arange(128), "v": mx.arange(128) + 1}
    events = []
    original_load, original_eval = mx.load, mx.eval
    original_discard = tiering._discard_pages

    def load(path, **kwargs):
        assert isinstance(path, Path) and path.exists()
        assert kwargs == {"format": "safetensors", "stream": codec.stream}
        events.append("load")
        return original_load(path, **kwargs)

    def evaluate(*arrays):
        assert len(arrays) == 2
        original_eval(*arrays)
        events.append("eval")

    def discard(file):
        assert Path(file.name).exists()
        events.append("discard")
        original_discard(file)

    with TieredKV(codec.nbytes(block), codec, cold_dir=tmp_path) as cache:
        cache.open_session("a", "model")
        cache.put("a", 0, block)
        cache.pause("a")
        cache.resume("a")
        monkeypatch.setattr(mx, "load", load)
        monkeypatch.setattr(mx, "eval", evaluate)
        monkeypatch.setattr(tiering, "_discard_pages", discard)
        reloaded = cache.get("a", 0)
        assert events == ["load", "eval", "discard"]
        assert not list(tmp_path.glob("*/*"))
        for key, expected in block.items():
            assert reloaded[key].tolist() == expected.tolist()


@pytest.mark.parametrize("disk", [False, True])
@pytest.mark.parametrize("bits", [4, 8])
def test_mlx_roundtrip_native_bf16_and_packed_planes(tmp_path, disk, bits):
    mx = pytest.importorskip("mlx.core")
    from omarchy_mlx.downshift_kv import DownshiftCache, DownshiftPolicy

    base = mx.arange(128, dtype=mx.float32).reshape(1, 1, 2, 64)
    quantized = DownshiftCache(
        3, 1 << 14, DownshiftPolicy(anchor_layers=1, sink_blocks=0), tokens_per_block=2
    )
    quantized.update(1, base.astype(mx.bfloat16), (base * -0.5).astype(mx.bfloat16))
    if bits == 4:
        quantized.downshift_cold_blocks(keep_warm_blocks=0)
    k, v = [quantized.vpt.pages(1, which)[0] for which in ("k", "v")]
    assert k.fmt.bits == v.fmt.bits == bits
    block = {
        "dense": (
            mx.array([0x8000, 0x7F80, 0x7FC1, 1], dtype=mx.uint16)
            .reshape(2, 2)
            .T.view(mx.bfloat16)
        ),
        "packed_k": quantized.slab.read(k.span),
        "packed_v": quantized.slab.read(v.span),
    }
    codec = MLXBlockCodec()
    with TieredKV(
        codec.nbytes(block), codec, cold_dir=tmp_path if disk else None
    ) as cache:
        cache.open_session("a", "model")
        cache.put("a", "block", block)
        for _ in range(2):
            cache.pause("a")
            assert cache.hot_bytes == 0
            cache.resume("a")
            reloaded = cache.get("a", "block")
            for name, before in block.items():
                after = reloaded[name]
                assert (after.shape, after.dtype) == (before.shape, before.dtype)
                assert (
                    mx.contiguous(after).view(mx.uint8).tolist()
                    == mx.contiguous(before).view(mx.uint8).tolist()
                )
