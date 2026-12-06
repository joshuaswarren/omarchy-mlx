import sys, time, glob, hashlib, subprocess
from pathlib import Path
import mlx.core as mx
from mlx_lm.utils import load_model, load_tokenizer
from mlx_lm import stream_generate

# Provenance gate: prove the loaded libmlx matches the installed wheel
# (scripts/mlx_provenance.py, or a copy beside this script). Refuse to emit
# numbers on mismatch.
_here = Path(__file__).resolve().parent
_prov = next(
    (p for p in (_here / "mlx_provenance.py", Path.cwd() / "mlx_provenance.py",
                 Path.cwd() / "scripts" / "mlx_provenance.py") if p.exists()),
    None,
)
if _prov is None:
    print("PROVENANCE REFUSAL: mlx_provenance.py not found", flush=True)
    sys.exit(1)
prov = subprocess.run([sys.executable, str(_prov)], capture_output=True, text=True)
print(prov.stdout, flush=True)
if '"verified": "match"' not in prov.stdout:
    print("PROVENANCE REFUSAL: loaded binary does not match installed wheel", flush=True)
    sys.exit(1)

snap = sys.argv[1]
n_gen = int(sys.argv[2]) if len(sys.argv) > 2 else 128
prompt_toks = int(sys.argv[3]) if len(sys.argv) > 3 else 512

t0 = time.time()
model, cfg = load_model(Path(snap), lazy=True, strict=False)
bound = 0
for f in sorted(glob.glob(snap.rstrip("/") + "/model-*.safetensors")):
    for k, v in mx.load(f).items():
        if k.endswith(".global_scale"):
            t = model
            for p in k.split(".")[:-1]:
                t = t[int(p)] if p.isdigit() else getattr(t, p)
            setattr(t, "global_scale", v)
            bound += 1
print(f"LOADED bound_global_scale={bound} load_s={time.time()-t0:.1f}", flush=True)
tok = load_tokenizer(snap)

ids = tok.encode("Explain in clear technical detail how unified memory and speculative decoding interact on local accelerators. " * (prompt_toks // 12 + 2))[:prompt_toks]
prompt = mx.array(ids)

for passno in (1, 2):
    t0 = time.time(); first_t = None; last = None; out_ids = []
    for resp in stream_generate(model, tok, prompt, max_tokens=n_gen if passno == 2 else 16):
        if first_t is None:
            first_t = time.time(); ttft = first_t - t0
        out_ids.append(resp.token)
        last = resp
    sha = hashlib.sha256(",".join(map(str, out_ids)).encode()).hexdigest()[:16]
    print(f"PASS{passno} TTFT_s={ttft:.2f} prompt_tps={last.prompt_tps:.1f} gen_tps={last.generation_tps:.1f} gen_tokens={last.generation_tokens} peak_mem_GB={mx.get_peak_memory()/2**30:.2f} idsha={sha}", flush=True)
    if passno == 1: mx.reset_peak_memory()
