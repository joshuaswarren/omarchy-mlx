"""Pure core of the lowering-coverage census, split out of coverage_census.py
(torch-free) so it can be exercised headlessly — same pattern as
census_heuristic and mlx_provenance.verify_paths."""
import re

# Internal/back-end/structural aten names that are out of lowering scope
# (autograd plumbing, backend-specific paths, sparse/nested/quantized,
# sym-* introspection, fused/foreach kernels, RNN cells, weight packing).
_OUT_OF_SCOPE = re.compile(
    r"(^_|cudnn|miopen|mkldnn|quantiz|sparse|nested|jagged|sym_|philox"
    r"|foreach|fused|thnn|weight_int|_pack|_dyn|resize|storage"
    r"|is_pinned|pin_memory|is_coalesced|is_contiguous|is_same_size"
    r"|is_strides|sparse_dim|dense_dim|is_complex|to_mkldnn|lift$|^dim$"
    r"|^name$|^stride$|^item$|^zero$|^fill$|^copy$|^set_$|_backward$)")


def census_families(lowered, aten, families, alias):
    """(missing, in_scope, grouped, rest) from lowered keys vs aten names.

    missing: sorted aten names not lowered and not alias-dropped.
    in_scope: missing names surviving the noise filter — except that a family
    which enumerates a piece must see it: the regex's _backward$ rule silently
    deleted every backwards family from the census. The regex still governs
    ungrouped survivors.
    grouped: (label, surviving ops) per family, only non-empty entries.
    rest: in_scope names no family claimed.
    """
    family_ops = {o for _, ops in families for o in ops}
    missing = sorted(set(aten) - set(lowered) - set(alias))
    in_scope = [m for m in missing
                if not _OUT_OF_SCOPE.search(m) or m in family_ops]
    grouped = []
    claimed = set()
    for label, ops in families:
        have = [o for o in ops if o in in_scope]
        claimed.update(have)
        if have:
            grouped.append((label, have))
    rest = [m for m in in_scope if m not in claimed]
    return missing, in_scope, grouped, rest
