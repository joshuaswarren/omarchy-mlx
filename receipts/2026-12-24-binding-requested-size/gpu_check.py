"""Arrays that fit maxStorageBufferRange while their rounded allocation does not, on a real GPU.

    python gpu_check.py            # needs about 8 GB free at a 2^31 - 1 byte limit, 16 GB at 2^32 - 1

Prints one line per check and exits 1 if any fails. A wheel without the fix fails "elementwise" with the
maxStorageBufferRange refusal. Every element is compared on the host. --dry-run LIMIT runs the same checks
at a small size on any backend, to test this script.
"""
import argparse
import gc
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from mlx_provenance import installed_provenance, native_provenance, provenance_line

import mlx.core as mx

args = argparse.ArgumentParser()
args.add_argument("--dry-run", type=int, metavar="LIMIT")
dry = args.parse_args().dry_run

prov = native_provenance(upstream_cpu=True) if dry else installed_provenance()
print(provenance_line(prov), flush=True)
if not dry and prov["verified"] != "match":
    sys.exit("the loaded MLX is not the installed wheel; no result")
info = mx.device_info()
limit = dry or info["max_storage_buffer_range"]
print("device:", info.get("device_name"), "| limit:", limit, flush=True)
# Every size below derives from the limit the driver reports, so any limit
# of at least 2^31 - 1 exercises the same class. Borealis advertised
# 2^31 - 1 when this was written; the 2026-12 fleet build advertises
# 2^32 - 1, which needs about 16 GB free instead of 8.
if not dry and (limit < 2**31 - 1 or mx.default_device().type != mx.DeviceType.gpu):
    sys.exit("needs the GPU of a part with a limit of at least 2^31 - 1 bytes; no result")

items = limit // 16 * 4  # int32: the largest array that is bound; the allocator rounds it past the limit
failed = []


def counts_from(a, first):
    """Every element is first + its index."""
    host = np.asarray(a)
    step = 1 << 26
    return all(
        np.array_equal(host[i : i + step], np.arange(first + i, first + min(i + step, host.size), dtype=np.int32))
        for i in range(0, host.size, step)
    )


def check(name, run):
    try:
        ok, detail = run()
    except Exception as e:  # a refusal is a result here
        ok, detail = False, f"{type(e).__name__}: {e}"
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        failed.append(name)
    gc.collect()
    mx.synchronize()


def elementwise():
    y = mx.arange(items, dtype=mx.int32) + 1
    mx.eval(y)
    return counts_from(y, 1), f"{y.nbytes} bytes"


def concatenate():
    # Each input is copied through a view of its own part of the output (#711).
    half = items // 2
    whole = mx.concatenate([mx.arange(half, dtype=mx.int32), mx.arange(half, items, dtype=mx.int32)])
    mx.eval(whole)
    return counts_from(whole, 0), f"{whole.nbytes} bytes"


def recycled_block():
    # Same size bin, smaller request. The larger array can get this block back.
    small = mx.arange(items // 32 * 30 + 1024, dtype=mx.int32)
    mx.eval(small)
    del small
    gc.collect()
    mx.synchronize()
    big = mx.arange(items, dtype=mx.int32)
    mx.eval(big)
    return counts_from(big, 0), f"{big.nbytes} bytes"


def small_array_in_a_large_block():
    # With no closer block in the cache, a small array gets the freed logits' block, which is over the limit.
    mx.clear_cache()
    logits(4400)
    gc.collect()
    mx.synchronize()
    before = mx.get_cache_memory()
    y = mx.arange(items // 2, dtype=mx.int32)
    mx.eval(y)
    taken = before - mx.get_cache_memory()
    return counts_from(y, 0), f"{y.nbytes} bytes in a block of {taken} from the cache"


def over_the_limit():
    if dry:
        return True, "skipped in a dry run"
    try:
        mx.eval(mx.sum(mx.zeros((limit // 4 + 1,), dtype=mx.int32)))
    except Exception as e:
        works = mx.sum(mx.array([1, 2, 3])).item() == 6
        return "maxStorageBufferRange" in str(e) and works, "refused, and the stream still works" if works else str(e)
    return False, "not refused"


def logits(rows):
    """4-bit logits of `rows` positions against the same rows computed in two halves."""
    vocab, width = (1024 if dry else 248320), 512
    w, s, b = mx.quantize(mx.random.normal((vocab, width)).astype(mx.bfloat16), group_size=64, bits=4)
    x = mx.random.normal((rows, width)).astype(mx.bfloat16)

    def run(part):
        return mx.quantized_matmul(part, w, s, b, transpose=True, group_size=64, bits=4)

    whole, half = run(x), rows // 2
    mx.eval(whole)
    wrong = []
    for first in (0, half):
        part = run(x[first : first + half])
        mx.eval(part)
        # Both ends, the middle, and the rows on each side of a split at 4324.
        for r in {0, half // 2, half - 1, 4323 - first, 4324 - first}:
            if 0 <= r < half and whole[first + r].tolist() != part[r].tolist():
                wrong.append(first + r)
    return not wrong, f"{whole.nbytes} bytes" + (f", wrong rows {sorted(wrong)}" if wrong else "")


check("elementwise", elementwise)
check("concatenate", concatenate)
check("recycled block", recycled_block)
check("over the limit is refused", over_the_limit)
check("logits, 4100 rows (fit the limit, block does not)", lambda: logits(4100))
check("logits, 4400 rows (split by rows, #2756)", lambda: logits(4400))
check("small array in a block over the limit", small_array_in_a_large_block)
print("FAILED: " + ", ".join(failed) if failed else "all checks passed")
sys.exit(bool(failed))
