"""Host dispatch contracts checked against the shipped source, without builds or devices."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "overlay" / "mlx" / "backend" / "omarchy"
PRIMITIVES = (BACKEND / "primitives.cpp").read_text()


def test_empty_operands_never_enter_the_training_sdpa_vjp():
    gate = PRIMITIVES.split("bool ScaledDotProductAttention::use_fallback(", 1)[1].split(
        "bool ScaledDotProductAttentionVJP::use_fallback(", 1
    )[0]
    # Inference returns first. Training with an empty operand needs the
    # composed gradient, not a tiled accumulation that visits no tile.
    inference, training = gate.split("// Training:", 1)
    assert "if (!output_logsumexp)" in inference
    assert re.search(
        r"if\s*\([^{}]*q\.size\(\) == 0[^{}]*k\.size\(\) == 0[^{}]*v\.size\(\) == 0\)\s*"
        r"\{\s*return true;",
        training,
    )


def test_malformed_ksplit_cannot_preempt_the_exl3_slab_plan():
    host = PRIMITIVES.split("void Exl3GemvMr::eval_gpu(", 1)[1].split("// Name the kernels", 1)[0]
    assert re.search(r"exl3_ksplit_from_env\(\s*omarchy::env_str\(\"MLX_OMARCHY_EXL3_MR_KSPLIT\"\),\s*in_blocks\)", host)
    assert "if (in_split == 1)" in host and "exl3_kslab_plan_from_env(" in host
    parser = (BACKEND / "exl3_kslab.h").read_text().split("inline uint32_t exl3_ksplit_from_env(", 1)[1]
    assert "std::from_chars(env, last," in parser
    assert re.search(r"ec == std::errc\{\} && end == last && n > 1\s*\? std::min\(n, in_blocks\) : 1u", parser)


def test_qmm_rows64_checks_the_selected_shader_workgroup_width():
    shader = (BACKEND / "shaders" / "qmm_coopmat.comp").read_text()
    widths = re.search(
        r"#elif defined\(SG4\)\n#if TILE_ROWS != 64\n[^\n]*\n#endif\n"
        r"layout\(local_size_x = (\d+)\) in;\n#define WG_LANES [^\n]*\n"
        r"#else\nlayout\(local_size_x = (\d+)\) in;",
        shader,
    )
    assert widths is not None
    sg4, generic = widths.groups()
    picker = (BACKEND / "qmm_prefill_select.h").read_text().split("inline uint32_t coopmat_tile_rows(", 1)[1]
    assert f"qmm_coopmat_sg4_requested(caps) ? {sg4}u : {generic}u" in picker
    gate = picker.split("if (allow_rows64 && qmm_coopmat_rows64_requested(caps)", 1)[1].split("return 64u;", 1)[0]
    for cap in ("max_compute_work_group_invocations", "max_compute_work_group_size[0]"):
        assert f"caps.{cap} >= rows64_threads" in gate
