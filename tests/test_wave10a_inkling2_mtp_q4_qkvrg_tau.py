"""Wave 10A unit tests for Inkling-2 MTP 4-bit default, scoped BATCH_FIRST,
packed Q4 QKVRGS single-dispatch projection, and FullAttention tau=1.0 fast path.
"""

from __future__ import annotations

import ast
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PATCH_SERIES = (
    ROOT / "patches",
    ROOT / "patches" / "mlx-lm-0.32",
)


def _extract_new_file(patch_path: Path, rel_path: str) -> str:
    lines = patch_path.read_text().splitlines(keepends=True)
    out: list[str] = []
    in_file = False
    in_hunk = False
    for line in lines:
        if line.startswith("diff --git "):
            in_file = f"b/{rel_path}" in line
            in_hunk = False
            continue
        if in_file and line.startswith("@@ "):
            in_hunk = True
            continue
        if in_file and in_hunk:
            if line.startswith("+"):
                out.append(line[1:])
            elif line.startswith("\\"):
                continue
    assert out, f"{rel_path} not found in {patch_path}"
    return "".join(out)


def _apply_layers_patch_chain(series_dir: Path) -> str:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ink = tmp / "mlx_lm" / "models" / "inkling2"
        ink.mkdir(parents=True)
        (ink / "layers.py").write_text(
            _extract_new_file(
                series_dir / "mlx-lm-inkling2-loop.patch",
                "mlx_lm/models/inkling2/layers.py",
            )
        )
        chain = (
            "mlx-lm-inkling2-mtp.patch",
            "mlx-lm-inkling2-q8kv.patch",
            "mlx-lm-inkling2-q8kv-routing.patch",
            "mlx-lm-inkling2-q8kv-multitoken.patch",
            "mlx-lm-inkling2-relattn.patch",
            "mlx-lm-inkling2-qkvrg-tau.patch",
        )
        for pname in chain:
            text = (series_dir / pname).read_text()
            if "diff --git " in text:
                blocks = text.split("\ndiff --git ")
                filtered = []
                for idx, blk in enumerate(blocks):
                    b = blk if idx == 0 else "diff --git " + blk
                    hdr = "\n".join(b.splitlines()[:3])
                    if "mlx_lm/models/inkling2/layers.py" in hdr:
                        filtered.append(b)
                payload = "\n".join(filtered)
            else:
                # Filter multi-file plain unified diffs (e.g. q8kv.patch)
                parts = text.split("\n--- a/")
                filtered = []
                for idx, part in enumerate(parts):
                    p = part if idx == 0 else "--- a/" + part
                    if "mlx_lm/models/inkling2/layers.py" in "\n".join(p.splitlines()[:3]):
                        filtered.append(p)
                payload = "\n".join(filtered)
            assert payload.strip(), f"no layers.py hunk in {pname}"
            res = subprocess.run(
                ["patch", "-p1", "-d", str(tmp)],
                input=payload,
                text=True,
                capture_output=True,
            )
            assert res.returncode == 0, f"{pname} failed: {res.stdout}\n{res.stderr}"
        return (ink / "layers.py").read_text()


def test_patch_series_lockstep_and_registration():
    for fname in ("mlx-lm-inkling2-mtp.patch", "mlx-lm-inkling2-qkvrg-tau.patch"):
        p31 = (ROOT / "patches" / fname).read_text()
        p32 = (ROOT / "patches" / "mlx-lm-0.32" / fname).read_text()
        assert p31 == p32, f"{fname} drifted between 0.31 and 0.32 series"

    script = (ROOT / "scripts" / "apply-mlx-lm-patches.sh").read_text()
    assert "mlx-lm-inkling2-qkvrg-tau.patch" in script
    assert "apply mlx-lm-inkling2-qkvrg-tau.patch" in script
    assert script.index("apply mlx-lm-inkling2-relattn.patch") < script.index(
        "apply mlx-lm-inkling2-qkvrg-tau.patch"
    )


def test_mtp_patch_q4_default_and_scoped_batch_first():
    for series_dir in PATCH_SERIES:
        mtp_src = _extract_new_file(
            series_dir / "mlx-lm-inkling2-mtp.patch",
            "mlx_lm/models/inkling2/mtp.py",
        )
        ast.parse(mtp_src)
        assert 'quant_bits = 4 if mode in ("q4", "q8") else 0' in mtp_src
        assert 'if env_q in ("0", "4", "8"):' in mtp_src
        assert '_bf_set = "MLX_OMARCHY_BATCH_FIRST" not in os.environ' in mtp_src
        assert 'os.environ["MLX_OMARCHY_BATCH_FIRST"] = "64"' in mtp_src
        assert 'os.environ.pop("MLX_OMARCHY_BATCH_FIRST", None)' in mtp_src


def test_qkvrg_tau_patch_chain_clean_and_valid():
    for series_dir in PATCH_SERIES:
        layers_src = _apply_layers_patch_chain(series_dir)
        ast.parse(layers_src)
        assert "def _ensure_packed_qkvrg(self):" in layers_src
        assert 'os.environ.get("MLX_OMARCHY_INKLING_FUSED_QKV", "1") == "0"' in layers_src
        assert "hidden_states.shape[0] == 1 and hidden_states.shape[1] <= 8" in layers_src
        assert "(offset + seq_len) <= self.log_scaling_n_floor" in layers_src
        assert "gate: mx.array | None = None" in layers_src
        assert "sinks: mx.array | None = None" in layers_src
