#!/usr/bin/env python3
import hashlib
import inspect
import statistics
import time
from pathlib import Path

from mlx_lm import __version__
from mlx_lm.models.cache import KVCache, LRUPromptCache

from omarchy_mlx.prompt_cache import FastPromptCache


def main():
    assert __version__ == "0.31.3", __version__
    print("ABBA x3, median thread CPU ns per lookup")
    caches = {"A": LRUPromptCache(), "B": FastPromptCache()}
    assert type(caches["A"]).fetch_nearest_cache is not type(caches["B"]).fetch_nearest_cache
    for arm, cache in caches.items():
        src = Path(inspect.getfile(type(cache)))
        print(f"{arm} {src} sha256={hashlib.sha256(src.read_bytes()).hexdigest()}")
    for size in (512, 4096, 16384):
        shared = list(range(size))
        saved = [shared + [size + i] * size for i in range(4)]
        for cache in caches.values():
            for tokens in saved:
                layer = KVCache()
                layer.offset = len(tokens)
                cache.insert_cache(size, tokens, [layer])
        queries = {
            "exact": saved[0],
            "extend": saved[1] + [-1],
            "diverge": shared + [-1],
            "miss": [-1],
        }
        for workload, tokens in queries.items():
            a, b = (cache.fetch_nearest_cache(size, tokens) for cache in caches.values())
            assert a[1] == b[1]
            assert [layer.offset for layer in a[0] or ()] == [layer.offset for layer in b[0] or ()]
            count = 100_000 if workload == "miss" else max(16, 65536 // size)
            for cache in caches.values():
                for _ in range(8):
                    cache.fetch_nearest_cache(size, tokens)
            timings = {"A": [], "B": []}
            for arm in "ABBA" * 3:
                fetch = caches[arm].fetch_nearest_cache
                start = time.thread_time_ns()
                for _ in range(count):
                    fetch(size, tokens)
                timings[arm].append((time.thread_time_ns() - start) / count)
            a, b = (statistics.median(timings[arm]) for arm in "AB")
            print(f"{size:5} {workload:7} A {a:10.0f} ns B {b:10.0f} ns {a/b:6.2f}x", flush=True)


if __name__ == "__main__":
    main()
