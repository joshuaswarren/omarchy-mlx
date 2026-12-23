"""Unit tests for tools.kernel_recheck.extract — the AST extractor that slices
kernel sources into sources/<name>.msl. extract had no tests, and resolve()
silently recorded a .format() template whose arguments were positional (or
**-expanded) as FINAL text with empty format_keys, so its {0}-style placeholders
would be stored byte-for-byte into sources/<name>.msl and PROVENANCE.json would
mislabel it, instead of failing loudly like every other unresolvable source."""
import ast
import textwrap

import pytest

from tools.kernel_recheck.extract import Resolved, extract_file, resolve, scope_maps


def _resolve_snippet(text):
    tree = ast.parse(textwrap.dedent(text))
    module, _ = scope_maps(tree)
    return resolve(tree.body[-1].value, [module])


def test_format_kwargs_are_recorded_as_format_keys():
    resolved = _resolve_snippet("TPL = 'a {x} b'\nTPL.format(x=3)")
    assert resolved == Resolved("a {x} b", ("x",))


def test_replace_chain_resolves_to_final_text():
    resolved = _resolve_snippet("TPL = 'a {x} b'\nTPL.replace('a', 'c')")
    assert resolved == Resolved("c {x} b", ())


def test_name_bound_to_a_literal_resolves():
    resolved = _resolve_snippet("SRC = 'out[i] = 1'\nSRC")
    assert resolved == Resolved("out[i] = 1", ())


def test_positional_format_args_are_not_recorded_as_final():
    # before the fix this returned Resolved('a {0} b', ()) — final text that
    # still carries a placeholder.
    assert _resolve_snippet("TPL = 'a {0} b'\nTPL.format(3)") is None


def test_kwargs_expansion_is_not_recorded_as_final():
    assert _resolve_snippet("TPL = 'a {x} b'\nTPL.format(**opts)") is None


KERNEL = textwrap.dedent("""\
    import mlx.core as mx
    TPL = "out[i] = in[i] * {scale};"

    def build():
        return mx.fast.metal_kernel(
            name="k_test",
            input_names=["in"],
            output_names=["out"],
            source=TPL.format(scale=2),
        )
""")


def test_extract_file_records_a_kwarg_formatted_kernel(tmp_path):
    path = tmp_path / "kernels.py"
    path.write_text(KERNEL)
    records = extract_file("test", path)
    assert len(records) == 1
    record = records[0]
    assert record["name"] == "k_test"
    assert record["source"] == "out[i] = in[i] * {scale};"
    assert record["format_keys"] == ["scale"]
    assert record["input_names"] == ["in"]
    assert record["output_names"] == ["out"]
    assert record["atomic_outputs"] is False


def test_extract_file_refuses_a_positionally_formatted_source(tmp_path):
    path = tmp_path / "kernels.py"
    path.write_text(KERNEL.replace("scale=2", "2"))
    with pytest.raises(SystemExit, match="cannot resolve source= of k_test"):
        extract_file("test", path)
