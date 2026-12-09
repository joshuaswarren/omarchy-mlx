#!/usr/bin/env python3
"""Reproduce the omlx_verify_attn_wide_partial verification run via m2v-run
(the same .spv artifact the wheel dispatches), then run the corpus judge and
self_check negative controls."""
import os, pathlib, subprocess, sys, json
import numpy as np

SWEEP = pathlib.Path(os.environ.get("M2V_SWEEP", "~/src/metal2vk/sweep")).expanduser()
sys.path.insert(0, str(SWEEP))
import parity_common as pc
import refs_attention as ra

NAME = "omlx_verify_attn_wide_partial"
ENTRY = ("custom_kernel_omlx_verify_attn_wide_partial__bfloat16_t_8_16_"
         "bfloat16_t_bfloat16_t_bfloat16_t_uint32_tc_float_float")
RUNNER = SWEEP / "mlx-batch/m2v-run"
BASE = pathlib.Path(__file__).resolve().parent
work = BASE / "work"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1234

kern = pc.BY_NAME[NAME]
grid, tg = kern["grid"], kern["tg"]
groups = tuple(g // t for g, t in zip(grid, tg))
assert all(g % t == 0 for g, t in zip(grid, tg))

nin = len(kern["inputs"])
for i, spec in enumerate(kern["inputs"]):
    data = pc.gen_input(NAME, i, spec, seed)
    (work / f"b{i}.bin").write_bytes(data)
    pc.save_arr(work, spec[0], spec[1], data, spec[2])

for j, o in enumerate(kern["outputs"]):
    idx = nin + j
    n = int(np.prod(o[2]))
    poison = np.tile(np.frombuffer(b"\xde\xc0\xfc\x7f", np.uint8), n)[: n * 4]
    (work / f"b{idx}.bin").write_bytes(poison.tobytes())
(work / "push.bin").write_bytes(bytes(12))

bufs = [f for f in sorted(work.glob("b*.bin"), key=lambda p: int(p.stem[1:]))]
cmd = [str(RUNNER), str(BASE / "mod.spv"), ENTRY, *map(str, groups),
       "--iters", "1", "--local", *map(str, tg), "--push", str(work / "push.bin")]
for b in bufs:
    cmd += ["--buf", str(b)]
cmd += ["--dump", f"{nin}:{work/'dump_o_part.bin'}",
        "--dump", f"{nin+1}:{work/'dump_ml_part.bin'}",
        "--timeout-ms", "15000"]
print("+", " ".join(cmd), flush=True)
r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
print("rc:", r.returncode)
print(r.stdout[-800:])
print(r.stderr[-800:])

o = kern["outputs"][0]
got_o = np.fromfile(work / "dump_o_part.bin", np.float32)[: int(np.prod(o[2]))]
np.save(work / "out_o_part.npy", got_o.reshape(o[2]))
o = kern["outputs"][1]
got_ml = np.fromfile(work / "dump_ml_part.bin", np.float32)[: int(np.prod(o[2]))]
np.save(work / "out_ml_part.npy", got_ml.reshape(o[2]))

inputs = {s[0]: np.load(work / f"{s[0]}.npy") for s in kern["inputs"]}
ref = ra.ref_omlx_verify_attn_wide_partial(kern, inputs)
want = ref["o_part"].astype(np.float64)
got = got_o.astype(np.float64)
scale = np.abs(want.reshape(-1, 128)).max(axis=1)
err = np.abs(got.reshape(-1, 128) - want.reshape(-1, 128)).max(axis=1)
ratios = err / scale
print(f"o_part rows={len(ratios)} pass(<=5e-4)={int((ratios <= 5e-4).sum())} "
      f"max={ratios.max():.3e} argmax_row={int(ratios.argmax())}")
worst = np.argsort(ratios)[-5:][::-1]
for w in worst:
    print(f"  row {w}: err={err[w]:.4e} scale={scale[w]:.4e} ratio={ratios[w]:.3e}")
print("judge_o_part:", ra.judge_o_part(got_o, ref["o_part"]))
res = ra.self_check(work, work)
print("self_check:", json.dumps(res))
