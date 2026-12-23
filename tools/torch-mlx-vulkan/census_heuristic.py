"""Pure core of the per-op lowering census, split out of census_ptf.py so it
can be exercised headlessly (census_ptf runs live GPU probes at import time).

census(text, op, results) decides from the eager-walk log whether `op` lowered
onto the Vulkan path or fell back to CPU, mirroring what the wheel's logger
emits per node."""
import re


def lowered(text, op):
    """Whether the eager-walk log lowered `op` onto the Vulkan path.

    Same-line LOWERED matches win; otherwise every line mentioning the op must
    be a real mention — a split(op)[-1] tail check puts the FALLBACK word
    itself before the split point, so a fallback-only op would read as lowered.
    """
    needle = re.escape(op)
    hit = (re.search(needle + r"[^\n]*LOWERED", text)
           or re.search(r"LOWERED[^\n]*" + needle, text))
    if hit:
        return True
    if op not in text:
        return False
    return not any(ln.startswith("FALLBACK")
                   for ln in text.splitlines() if op in ln)


def census(text, op, results):
    lowered_flag = lowered(text, op)
    results[op] = lowered_flag
    print(f"census {op}: "
          f"{'LOWERED' if lowered_flag else 'NOT-LOWERED-IN-LOG'}")
    hits = [ln for ln in text.splitlines() if op in ln]
    for ln in hits[:6]:
        print("  log:", ln.strip()[:160])
