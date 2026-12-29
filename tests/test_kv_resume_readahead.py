import errno
import os
import sys

import pytest

from omarchy_mlx import mflashkv_io
from omarchy_mlx.kv_hot_cold import TieredKV


class BytesCodec:
    nbytes = len

    def dump(self, file, block):
        file.write(block)

    def load(self, file):
        return file.read()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux read-ahead")
def test_prefetch_is_bounded_and_advisory(tmp_path, monkeypatch):
    path = tmp_path / "cold"
    path.write_bytes(b"kv")
    call = []

    def advise(fd, offset, length, advice):
        call.append((os.fstat(fd).st_ino, offset, length, advice))
        raise OSError(errno.EOPNOTSUPP, "advice not supported")

    monkeypatch.setattr(os, "posix_fadvise", advise)
    mflashkv_io.prefetch_prefix(path, 4096)
    mflashkv_io.prefetch_prefix(path, 0)
    mflashkv_io.prefetch_prefix(tmp_path / "missing", 4096)
    assert call == [(path.stat().st_ino, 0, 4096, os.POSIX_FADV_WILLNEED)]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux read-ahead")
def test_iterator_prefetches_cold_unique_blocks_in_one_bounded_window(
    tmp_path, monkeypatch
):
    events = []

    class TrackingCodec(BytesCodec):
        def load(self, file):
            value = super().load(file)
            events.append(("load", value))
            return value

    def hint(path, length):
        events.append(("hint", path.read_bytes()[:1], length))

    monkeypatch.setattr(mflashkv_io, "prefetch_prefix", hint)
    with TieredKV(1, TrackingCodec(), cold_dir=tmp_path) as cache:
        cache.open_session("a", "model")
        cache.open_session("b", "other-model")
        cache.put("a", 0, b"oversized")
        cache.put("a", 1, b"c" * ((4 << 20) + 1))
        cache.put("a", 2, b"h")
        cache.put("b", 3, b"other namespace")
        assert cache.tier("a", 2) == "hot"

        consumed = []

        def blocks():
            for key in (0, 0, 1, 3, 2, 0):
                consumed.append(key)
                yield key

        it = cache.iter_blocks("a", blocks())
        assert not consumed
        assert next(it) == b"oversized"
        assert consumed == [0, 0, 1, 3]
        assert events == [
            ("hint", b"o", 9),
            ("hint", b"c", 4 << 20),
            ("load", b"oversized"),
        ]
        assert list(it) == [
            b"oversized",
            b"c" * ((4 << 20) + 1),
            None,
            b"h",
            b"oversized",
        ]
        assert [e for e in events if e[0] == "hint"] == [
            ("hint", b"o", 9),
            ("hint", b"c", 4 << 20),
            ("hint", b"o", 9),
        ]
        assert cache.hot_bytes == 1
        cache.pause("a")
        with pytest.raises(RuntimeError, match="resume"):
            next(cache.iter_blocks("a", [0]))


def test_iterator_ram_follows_get_order_and_admission():
    with TieredKV(2, BytesCodec()) as cache:
        cache.open_session("a", "model")
        cache.put("a", 0, b"kv")
        cache.pause("a")
        cache.resume("a")
        assert list(cache.iter_blocks("a", [-1, 0, 0])) == [None, b"kv", b"kv"]
        assert cache.tier("a", 0) == "hot"
