"""PEFT adapters end to end: load, swap and unload over HTTP on the patched mlx_lm.server.

Two references, on one tiny Gemma 4 (tests/peft_parity.py):
- the same model with W + (lora_alpha / r) * B @ A written into its weights, no LoRA layer involved;
- mlx-serve's own answers for the same files, recorded in fixtures/peft_parity_mlx_serve.json from its
  release v26.12.6 on CPU. MLX_SERVE_BIN=<binary> asks a running mlx-serve instead of the recording.
"""
import json
import math
import os
import pathlib
import subprocess
import sys
import urllib.error

import pytest

from tests import peft_parity as pp
from tests.test_apply_mlxlm_series import VERSIONS, _patched_mlx_lm, _run_patched

RECORDED = pathlib.Path(__file__).parent / "fixtures" / "peft_parity_mlx_serve.json"
SWAPS = ["base", "attn", "base", "mlp", "attn", "rslora", "base"]
EXACT = 1e-4  # float32 activations, two ways to compute the same product
ENGINES = 0.125  # mlx-serve computes in bfloat16; any other scale or adapter is off by more than 1.7

REFERENCE = r"""
import json, pathlib, sys, types
site, job = sys.argv[1], json.loads(pathlib.Path(sys.argv[1]).parent.joinpath("reference.json").read_text())
pkg = types.ModuleType("mlx_lm"); pkg.__path__ = [site]; sys.modules["mlx_lm"] = pkg
from mlx_provenance import native_provenance, provenance_line

prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), flush=True)
assert prov["verified"] == "match", prov
import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model

out = {}
for name, path in job["models"].items():
    model, _ = load_model(pathlib.Path(path))
    out[name] = []
    for prompt in job["prompts"]:
        cache, tokens, steps = make_prompt_cache(model), list(prompt.encode()), []
        for _ in range(job["steps"]):
            logits = model(mx.array([tokens]), cache=cache)[0, -1].astype(mx.float32)
            logprobs = (logits - mx.logsumexp(logits)).tolist()
            tokens = [max(range(len(logprobs)), key=logprobs.__getitem__)]
            steps.append({"token": tokens[0], "logprobs": logprobs})
        out[name].append(steps)
pathlib.Path(job["out"]).write_text(json.dumps(out))
"""


def _conventions(name):
    """Scales another reading of the config would give, apart from the right one."""
    config, scale = pp.ADAPTERS[name][1], pp.ADAPTERS[name][2]
    r, alpha = config["r"], config["lora_alpha"]
    return [s for s in (0.0, 1.0, alpha, 1 / r, alpha / r, alpha / math.sqrt(r)) if s != scale]


@pytest.fixture(scope="module", params=VERSIONS)
def answers(request, tmp_path_factory):
    """(what the server answered in each state of SWAPS, the reference for each state and scale)."""
    root = tmp_path_factory.mktemp("peft")
    site = _patched_mlx_lm(root / "venv", request.param)
    model = pp.write_model(root / "model", pp.base_weights())
    adapters = {name: str(pp.write_adapter(root / name, name)) for name in pp.ADAPTERS}
    refused = str(pp.write_adapter(root / "pissa", "attn", init_lora_weights="pissa"))

    models = {"base": str(model)}
    for name in pp.ADAPTERS:
        for scale in (pp.ADAPTERS[name][2], *_conventions(name)):
            key = f"{name}@{scale:g}"
            models[key] = str(pp.write_model(root / "merged" / key, pp.merged_weights(name, scale)))
    out = root / "reference-out.json"
    (site.parent / "reference.json").write_text(json.dumps(
        {"models": models, "prompts": pp.PROMPTS, "steps": pp.STEPS, "out": str(out)}))
    _run_patched(REFERENCE, site)

    port, log = pp.free_port(), root / "server.log"
    with open(log, "w") as stream:
        server = subprocess.Popen(
            [sys.executable, "-c", "from mlx_lm.server import main; main()", "--model", str(model),
             "--host", "127.0.0.1", "--port", str(port)],
            stdout=stream, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=str(site.parent)))

    def ask(adapter):
        body = {"model": "default_model", "max_tokens": pp.STEPS, "temperature": 0, "logprobs": True, "top_logprobs": pp.TOP}
        if adapter is not None:
            body["adapters"] = adapter
        got = []
        for prompt in pp.PROMPTS:
            steps = pp.post(port, {**body, "prompt": prompt})["choices"][0]["logprobs"]["content"]
            tops = [{e["id"]: e["logprob"] for e in step["top_logprobs"]} for step in steps]
            got.append([{"token": max(top, key=top.get), "top": top} for top in tops])
        return got

    try:
        pp.wait_ready(port, server, log)
        served = []
        for n, state in enumerate(SWAPS):
            # The first request names no adapter; "" unloads one.
            served.append(ask(adapters.get(state, "" if n else None)))
            if state == "mlp":
                with pytest.raises(urllib.error.HTTPError):
                    ask(refused)
                served.append(ask(adapters["mlp"]))
    finally:
        server.terminate()
        server.wait(timeout=30)
    states = [s for state in SWAPS for s in ([state] * 2 if state == "mlp" else [state])]
    return list(zip(states, served)), json.loads(out.read_text())


def _worst(got, reference):
    """Largest logprob difference over the steps both took from the same tokens, and the number of steps compared."""
    worst, steps = 0.0, 0
    for mine, theirs in zip(got, reference):
        for a, b in zip(mine, theirs):
            steps += 1
            want = b.get("logprobs") or {int(k): v for k, v in b["top"].items()}
            shared = [t for t in a["top"] if isinstance(want, list) or t in want]
            assert len(shared) >= pp.TOP // 2, (sorted(a["top"]), sorted(want))
            worst = max(worst, *(abs(a["top"][t] - want[t]) for t in shared))
            if a["token"] != b["token"]:
                break
    return worst, steps


def _right(name):
    return name if name == "base" else f"{name}@{pp.ADAPTERS[name][2]:g}"


def test_each_state_equals_the_merged_weights(answers):
    served, reference = answers
    for state, got in served:
        worst, steps = _worst(got, reference[_right(state)])
        assert worst < EXACT and steps == len(pp.PROMPTS) * pp.STEPS, (state, worst, steps)


def test_only_alpha_over_r_fits(answers):
    """The other readings of the config are far outside the tolerance, so the test above can fail."""
    served, reference = answers
    for state, got in served:
        for scale in [] if state == "base" else _conventions(state):
            assert _worst(got, reference[f"{state}@{scale:g}"])[0] > 100 * EXACT, (state, scale)


@pytest.fixture(scope="module")
def mlx_serve():
    binary = os.environ.get("MLX_SERVE_BIN")
    return pp.record(binary, "live") if binary else json.loads(RECORDED.read_text())


def test_mlx_serve_gives_the_same_answers(answers, mlx_serve):
    served, _ = answers
    for state, got in served:
        worst, steps = _worst(got, mlx_serve["states"][state])
        assert worst < ENGINES and steps == len(pp.PROMPTS) * pp.STEPS, (state, worst, steps)
