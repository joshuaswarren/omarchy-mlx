"""Unit test for tools.kernel_recheck.arbiter_flux.gather_qkv — the per-(s, h)
q/k/v plane gather used as the composed-mx flux reference. Pure numpy, no mlx:
pins the head/plane slicing (q at h*hd, k at dim+h*hd, v at 2*dim+h*hd) and the
txt-then-img row order against an independently-written gather."""
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.kernel_recheck import defs
from tools.kernel_recheck.arbiter_flux import gather_qkv


def test_gather_qkv_matches_independent_slicing():
    d = defs.FLUX
    s_txt, s_img = d["txt"], d["img"]
    s_tot, dim, hd, heads = s_txt + s_img, d["dim"], d["hd"], d["heads"]
    assert dim == heads * hd  # the gather's plane arithmetic depends on this

    txt = np.arange(s_txt * 3 * dim, dtype=np.float32).reshape(s_txt, 3 * dim)
    img = (np.arange(s_img * 3 * dim, dtype=np.float32) + 1e6).reshape(s_img, 3 * dim)
    q, k, v = gather_qkv({"txt_qkv": [txt], "img_qkv": [img]})

    assert q.shape == k.shape == v.shape == (s_tot, heads, hd)
    for s in range(s_tot):
        src = txt[s] if s < s_txt else img[s - s_txt]
        for h in range(heads):
            assert np.array_equal(q[s, h], src[h * hd:(h + 1) * hd])
            assert np.array_equal(k[s, h], src[dim + h * hd:dim + (h + 1) * hd])
            assert np.array_equal(v[s, h], src[2 * dim + h * hd:2 * dim + (h + 1) * hd])


def test_gather_qkv_txt_rows_precede_img_rows():
    d = defs.FLUX
    s_txt, s_img = d["txt"], d["img"]
    dim = d["dim"]
    txt = np.full((s_txt, 3 * dim), 1.0, dtype=np.float32)
    img = np.full((s_img, 3 * dim), 2.0, dtype=np.float32)
    q, _, _ = gather_qkv({"txt_qkv": [txt], "img_qkv": [img]})
    assert np.all(q[:s_txt] == 1.0)
    assert np.all(q[s_txt:] == 2.0)