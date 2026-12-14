"""Unit tests for tools.kernel_recheck.dump_msl._template_value — the replica
of mlx's write_template. Upstream TemplateArg is a variant<int, bool, Dtype>
with no fourth arm: the wheel rejects any other template value outright. The
replica used to render unknown values as typename float, fabricating a
plausible MSL for a kernel the wheel can never sign — the byte-verified dump
silently lied. Unknown values must fail closed."""
import pytest

from tools.kernel_recheck.dump_msl import _template_value


def test_bools_render_as_01():
    assert _template_value(True) == ("bool", "1", "1")
    assert _template_value(False) == ("bool", "0", "0")


def test_bool_is_checked_before_int():
    # bool subclasses int; the bool arm must win
    assert _template_value(True)[0] == "bool"


def test_ints_render_as_digits():
    assert _template_value(128) == ("int", "128", "128")


def test_known_dtype_names_render_as_msl_types():
    assert _template_value("float32") == ("typename", "float", "float")
    assert _template_value("bfloat16") == ("typename", "bfloat16_t", "bfloat16_t")
    assert _template_value("uint8") == ("typename", "uint8_t", "uint8_t")


def test_unknown_string_fails_closed():
    # before the fix: ("typename", "float", "float") — a fabricated signature
    with pytest.raises(ValueError, match="not a bool, int, or known dtype"):
        _template_value("MyType")


def test_float_fails_closed():
    # before the fix: ("typename", "float", "float")
    with pytest.raises(ValueError, match="not a bool, int, or known dtype"):
        _template_value(1.5)
