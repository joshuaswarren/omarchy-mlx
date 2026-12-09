"""Matched before/after reads for the streamed-expert path: the pread-pool reader against the MFlashKV io_uring reader.

Random 17,825,792-byte reads (one Ergo MXFP4 expert projection, the geometry stream.py reads) from a shard file,
arms alternated A B B A per round, page cache dropped for the file before every arm (POSIX_FADV_DONTNEED), every
arm of a round reading the same extents. Offsets are 4 KiB-aligned plus a fixed skew (a safetensors data offset is
8 + header length: rarely 4 KiB-aligned). Before = mflashkv_io.ExpertReader's pread fallback (stream.py's old
shape); after = its io_uring path (one session ring, pooled buffers, chunked 1 MiB commands). Both arms go through
the same read_slices() interface the wired stream.py uses.
Usage: python3 mflashkv_read_bench.py N_READS ROUNDS FILE
"""
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from omarchy_mlx import mflashkv_io

n, rounds, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
EXPERT = 17825792
SKEW = 520  # a safetensors data offset is 8 + header length: rarely 4 KiB-aligned
size = os.path.getsize(path)


def drop():
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def picks(seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        out.append(rng.randrange(0, size - EXPERT - 8192) // 4096 * 4096 + SKEW)
    return out


def pread_arm(offs):
    reader = mflashkv_io.ExpertReader()
    reader._ring = None  # force the pread fallback: this arm IS "before"
    import concurrent.futures

    reader._fallback = concurrent.futures.ThreadPoolExecutor(4)
    t = time.perf_counter()
    got = sum(len(b) for b in reader.read_slices([(path, o, EXPERT) for o in offs]))
    reader.close()
    return got, time.perf_counter() - t


def uring_arm(offs):
    reader = mflashkv_io.ExpertReader()  # the wired "after": ring, pooled buffers, 1 MiB chunks
    assert reader._ring is not None, "io_uring unavailable; the after-arm needs a liburing host"
    t = time.perf_counter()
    got = sum(len(b) for b in reader.read_slices([(path, o, EXPERT) for o in offs]))
    reader.close()
    return got, time.perf_counter() - t


mbps = {"pread x4 (before)": [], "uring pooled (after)": []}
for r in range(rounds):
    order = ["pread x4 (before)", "uring pooled (after)"] * (2 if r % 2 == 0 else 1)
    order = order + order[::-1] if r % 2 == 0 else order[::-1] + order
    for name in order:
        drop()
        offs = picks(r)  # every arm of a round reads the same extents
        arm = pread_arm if name.startswith("pread") else uring_arm
        got, dt = arm(offs)
        mbps[name].append(got / dt / 1e6)
        print("round %d %-20s %d MB in %.3f s = %.0f MB/s" % (r, name, got // 10**6, dt, got / dt / 1e6), flush=True)
for name, v in mbps.items():
    print("MEDIAN %-20s n=%d %.0f MB/s (min %.0f max %.0f)" % (name, len(v), statistics.median(v), min(v), max(v)))
