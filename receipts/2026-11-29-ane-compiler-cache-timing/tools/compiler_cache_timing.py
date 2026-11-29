#!/usr/bin/env python3
"""Warm vs cold ANE program load through the content-addressed compiler cache.

Two legs, both through production code paths in overlay/tools:

1. ``cached_bundle`` (coreml/bundle_cache.py) on the real H13
   ``h13-explicit-chain-add-mul`` compiler package (35 KB, two programs).
   Cold = cache miss: ``h13_package_to_bundle.adapt`` runs, the bundle is
   hashed and atomically published, then re-verified. Warm = hit: the
   stored entry is re-hashed and returned.

2. ``CompiledCache.get_or_create`` (coreml/compiled_cache.py) on the
   byte-identical Parakeet whole-encoder bundle (458,018,816-byte
   program-0.anec, sha256 13c74423…, plus the production manifest.json)
   with the production key axes from build_whole_encoder_bundle.py.
   The encoder's hwx source is not on this host, so the producer writes
   the verified container bytes directly; the measured work (bundle
   write + SHA-256 of the same artifacts + publish + verify on miss;
   SHA-256 verify on hit) is identical to production's cache path.

Each sample records wall ms and load1. ``--fadvise`` adds a third series:
a warm hit measured after POSIX_FADV_DONTNEED drops the bundle's page
cache, so the verify pass pays real disk reads.

Usage: python3 compiler_cache_timing.py --reps-cold 5 --reps-warm 9 \
       --encoder-src ~/scratch/rel-bundle --out results.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve()
TOOLS = HERE.parents[3] / "overlay" / "tools"
for entry in (str(TOOLS), str(TOOLS / "coreml"), str(TOOLS / "ane-export")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from coreml.bundle_cache import cached_bundle  # noqa: E402
from coreml.compiled_cache import (  # noqa: E402
    ArtifactDigest,
    CacheKey,
    CompiledCache,
    CompilerIdentity,
)

FIXTURE = TOOLS.parent / "tests" / "omarchy" / "ane" / "fixtures" / "h13-explicit-chain-add-mul"
WITNESS_COMMIT = "aa688df66cbc2110e0df94f0d50fb72c7fa30a18"
SHAPES = {"audio": (1, 64, 1, 1)}

# build_whole_encoder_bundle.py production key axes (whole-encoder path).
ENCODER_HWX_SHA256 = "020428fca545648f5991155e9790238a5a2043a5100e4086afde2f10f51a18ef"
CONVERTER_COMMIT = "6a963f975ae191b1b303ddf3cb5234c9e49ad837"


def load1() -> float | None:
    try:
        return float(Path("/proc/loadavg").read_text().split()[0])
    except OSError:
        return None


def drop_page_cache(path: Path) -> None:
    for file in path.rglob("*"):
        if file.is_file():
            fd = os.open(file, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, file.stat().st_size, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)


def timed(fn) -> dict:
    t0 = time.perf_counter()
    out = fn()
    ms = (time.perf_counter() - t0) * 1000
    return {"ms": ms, "load1": load1(), "out": out}


def package_cold(cache_parent: Path, tag: int) -> dict:
    """cached_bundle on a fresh cache root: adapt + publish + verify."""
    sample = timed(lambda: cached_bundle(
        FIXTURE, cache_parent / f"cold-{tag}",
        graph_source=FIXTURE / "model.mil",
        compiler_source=Path("unused-by-adapt"),
        name="cached-add-mul", source_repo="mil-hwxc",
        source_commit=WITNESS_COMMIT, model="model.mil",
        static_input_shapes=SHAPES))
    sample["hit"] = sample["out"][1]
    del sample["out"]
    return sample


def package_warm(cache_root: Path) -> dict:
    sample = timed(lambda: cached_bundle(
        FIXTURE, cache_root,
        graph_source=FIXTURE / "model.mil",
        compiler_source=Path("unused-by-adapt"),
        name="cached-add-mul", source_repo="mil-hwxc",
        source_commit=WITNESS_COMMIT, model="model.mil",
        static_input_shapes=SHAPES))
    sample["hit"] = sample["out"][1]
    del sample["out"]
    return sample


def encoder_key(program: Path) -> CacheKey:
    """Same axes as build_whole_encoder_bundle.py; the model artifact
    stands in for the archived encoder.hwx (same byte count — the key
    digest differs from production's but the measured work is identical)."""
    import hashlib

    digest = hashlib.sha256()
    with program.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            digest.update(chunk)
    return CacheKey.create(
        model_artifacts=(ArtifactDigest(
            path="program-0.anec", sha256=digest.hexdigest(),
            size=program.stat().st_size,
        ),),
        selected_function="encoder",
        static_input_shapes={
            "attention_mask": (3000, 1, 1, 1),
            "input_features": (3000, 128, 1, 1),
        },
        compiler=CompilerIdentity(
            name="hwxv2-to-anec", version=CONVERTER_COMMIT[:12],
            commit=CONVERTER_COMMIT, target="h13",
            package_schema="hwxv2",
        ),
        operations=("whole-encoder",),
        bundle_schema=4,
        driver_abi_major=1,
        firmware_identity="T8103-H13",
        frontend_version="mlx-omarchy-whole-encoder-4",
    )


def encoder_producer(src_dir: Path):
    import shutil

    def produce(bundle: Path) -> None:
        bundle.mkdir(parents=True)
        shutil.copyfile(src_dir / "program-0.anec", bundle / "program-0.anec")
        shutil.copyfile(src_dir / "manifest.json", bundle / "manifest.json")
    return produce


def encoder_cold(cache_parent: Path, tag: int, key: CacheKey, src: Path) -> dict:
    cache = CompiledCache(cache_parent / f"cold-{tag}")
    sample = timed(lambda: cache.get_or_create(key, encoder_producer(src)))
    sample["hit"] = sample["out"].hit
    del sample["out"]
    return sample


def encoder_warm(cache: CompiledCache, key: CacheKey, src: Path, drop: Path | None = None) -> dict:
    if drop is not None:
        drop_page_cache(drop)
    sample = timed(lambda: cache.get_or_create(key, encoder_producer(src)))
    sample["hit"] = sample["out"].hit
    del sample["out"]
    return sample


def summarize(samples: list[dict]) -> dict:
    ms = [s["ms"] for s in samples]
    return {
        "n": len(ms), "median_ms": statistics.median(ms),
        "min_ms": min(ms), "max_ms": max(ms),
        "load1_range": [min(s["load1"] for s in samples),
                        max(s["load1"] for s in samples)],
        "hits": sorted({s["hit"] for s in samples}),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps-cold", type=int, default=5)
    ap.add_argument("--reps-warm", type=int, default=9)
    ap.add_argument("--reps-fadvise", type=int, default=5)
    ap.add_argument("--encoder-src", type=Path, required=True,
                    help="directory with the real program-0.anec + manifest.json")
    ap.add_argument("--work", type=Path, default=Path("/tmp/ane-cache-timing"),
                    help="cache parents live here (real disk, not tmpfs)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    results: dict = {
        "host": {"arch": platform.machine(), "kernel": platform.release(),
                 "python": platform.python_version()},
        "legs": {},
    }

    with tempfile.TemporaryDirectory(dir=args.work) as parent:
        parent = Path(parent)

        # Leg 1: 35 KB real compiler package through cached_bundle.
        warm_root = parent / "pkg-warm"
        package_warm(warm_root)  # miss publishes the warm entry
        legs = {
            "cold": [package_cold(parent, i) for i in range(args.reps_cold)],
            "warm": [package_warm(warm_root) for _ in range(args.reps_warm)],
            "warm_fadvise": [],
        }
        entry = next(warm_root.glob("*/bundle"))
        for _ in range(args.reps_fadvise):
            legs["warm_fadvise"].append(
                package_warm_fadvise(warm_root, entry))
        results["legs"]["h13-explicit-chain-add-mul-35k"] = legs

        # Leg 2: 458 MB real encoder bundle through get_or_create.
        key = encoder_key(args.encoder_src / "program-0.anec")
        warm_cache = CompiledCache(parent / "enc-warm")
        warm_cache.get_or_create(key, encoder_producer(args.encoder_src))
        enc_bundle = (parent / "enc-warm" / key.digest / "bundle")
        legs = {
            "cold": [encoder_cold(parent, i, key, args.encoder_src)
                     for i in range(args.reps_cold)],
            "warm": [encoder_warm(warm_cache, key, args.encoder_src)
                     for _ in range(args.reps_warm)],
            "warm_fadvise": [encoder_warm(warm_cache, key, args.encoder_src,
                                        drop=enc_bundle)
                             for _ in range(args.reps_fadvise)],
        }
        results["legs"]["parakeet-encoder-whole-458m"] = legs

    for name, legs in results["legs"].items():
        results["legs"][name] = {
            "samples": legs,
            "summary": {k: summarize(v) for k, v in legs.items()},
        }

    args.out.write_text(json.dumps(results, indent=2) + "\n")
    for name, leg in results["legs"].items():
        for series, s in leg["summary"].items():
            print(f"{name} {series}: n={s['n']} "
                  f"median={s['median_ms']:.2f} ms "
                  f"[{s['min_ms']:.2f}..{s['max_ms']:.2f}] "
                  f"hits={s['hits']}")
    return 0


def package_warm_fadvise(cache_root: Path, bundle: Path) -> dict:
    drop_page_cache(bundle)
    return package_warm(cache_root)


if __name__ == "__main__":
    sys.exit(main())
