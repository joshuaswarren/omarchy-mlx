"""w7C: Qwen4 with the boolean-mask flash prefill route (SdpaMaskFlashCoopmatBF16SteelHd256) forced on the M5 through
MLX_OMARCHY_SDPA_FLASH_STEEL_MASK=1, run from an unpacked newer aarch64 wheel on PYTHONPATH (kitrun.sh). Compares speed and
output against the default masked composed route at 14,000 tokens (ABBA, same process), then runs the lengths that the
default refuses. The model's sparse threshold stays at its default. Nothing is written."""
import os
import sys
import time
import traceback
from pathlib import Path

import mlx.core as mx
import mlx_lm.utils as utils
import numpy as np

_load = utils.load_model


def load_model(*args, **kwargs):
    kwargs["strict"] = False  # as the serving launcher loads it
    return _load(*args, **kwargs)


utils.load_model = load_model
from mlx_lm import load  # noqa: E402
from mlx_lm.generate import BatchGenerator  # noqa: E402

SNAP = Path.home() / (".cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/"
                      "8f55c0174eea7d6ee46ccaefdc1b59b219800209")
MAX_TOKENS = 16


def flat(resp):
    out = []
    for item in resp if isinstance(resp, (list, tuple)) else [resp]:
        out.extend(item if isinstance(item, (list, tuple)) else [item])
    return out


def run(model, ids, n, flash):
    if flash:
        os.environ["MLX_OMARCHY_SDPA_FLASH_STEEL_MASK"] = "1"
    else:
        os.environ.pop("MLX_OMARCHY_SDPA_FLASH_STEEL_MASK", None)
    gen = BatchGenerator(model, completion_batch_size=32, prefill_batch_size=8, prefill_step_size=2048,
                         stream=mx.new_stream(mx.default_device()))
    t0 = time.time()
    tokens, first_lp = [], None
    try:
        gen.insert([ids[:n]], [MAX_TOKENS])
        done = False
        while not done and time.time() - t0 < 300:
            for r in flat(gen.next()):
                tokens.append(int(getattr(r, "token", -1)))
                lp = getattr(r, "logprobs", None)
                if first_lp is None and lp is not None:
                    first_lp = np.array(lp.astype(mx.float32))
                done = done or getattr(r, "finish_reason", None) is not None
        status = "OK" if done else "TIMEOUT"
    except Exception as e:
        status = f"{type(e).__name__}: {str(e)[:150]}"
        traceback.print_exc(limit=6, file=sys.stdout)
    finally:
        try:
            gen.close()
        except Exception as close_error:
            print("close:", type(close_error).__name__, close_error)
        mx.clear_cache()
    print(f"CASE n={n} flash={int(flash)}: {status} in {time.time() - t0:.1f} s, "
          f"tokens {tokens}", flush=True)
    return tokens, first_lp


if __name__ == "__main__":
    t = time.time()
    model, tokenizer = load(str(SNAP))
    print(f"loaded in {time.time() - t:.1f} s", flush=True)
    ids = tokenizer.encode(Path("/usr/lib/python3.14/LICENSE.txt").read_text())
    while len(ids) < 32000:
        ids = ids + ids
    print("mlx", mx.__version__, mx.__file__, flush=True)
    runs = {}
    for flash in (False, True, True, False):  # ABBA at 14,000 tokens: both routes fit there
        runs.setdefault(flash, []).append(run(model, ids, 14000, flash))
    (ta, la), (tb, lb) = runs[False][0], runs[True][0]
    ta, tb = [t for t in ta if t >= 0], [t for t in tb if t >= 0]  # -1 = prefill progress, not a token
    same = sum(a == b for a, b in zip(ta, tb))
    print(f"AGREE greedy tokens {same}/{min(len(ta), len(tb))}", flush=True)
    if la is not None and lb is not None:
        diff = np.abs(la - lb)
        worst = int(np.argmax(diff))
        top20 = np.argsort(-la)[:20]
        print(f"AGREE first-step logprobs: top1 {int(np.argmax(la))} vs {int(np.argmax(lb))}; max|diff| over the default "
              f"run's top-20 tokens {np.max(diff[top20]):.4f}; max|diff| over all {diff.size} tokens {diff[worst]:.3f} at "
              f"token {worst} (logprob {la[worst]:.2f} vs {lb[worst]:.2f})", flush=True)
    run(model, ids, 18300, True)  # the default refuses here (failure #4 today, chunk ending at 16,384)
    run(model, ids, 30000, True)  # the masked path runs up to 32,767 keys at batch 1
