"""Pure core of the per-op lowering census, split out of census_ptf.py so it
can be exercised headlessly (census_ptf runs live GPU probes at import time).

census(text, op, results) decides from the eager-walk log whether `op` lowered
onto the Vulkan path or fell back to CPU, mirroring what the wheel's logger
emits per node."""
import re


def census(text, op, results):
    needle = re.escape(op)
    lowered = (re.search(needle + r"[^\n]*LOWERED", text)
               or re.search(r"LOWERED[^\n]*" + needle, text))
    if not lowered and op in text:
        # same-line LOWERED matches win; otherwise every line mentioning the
        # op must be a real mention — the old split(op)[-1] tail check put the
        # FALLBACK word itself before the split point, so a fallback-only op
        # read as lowered
        lowered = not any(ln.startswith("FALLBACK")
                          for ln in text.splitlines() if op in ln)
    results[op] = bool(lowered)
    print(f"census {op}: {'LOWERED' if lowered else 'NOT-LOWERED-IN-LOG'}")
    hits = [ln for ln in text.splitlines() if op in ln]
    for ln in hits[:6]:
        print("  log:", ln.strip()[:160])
