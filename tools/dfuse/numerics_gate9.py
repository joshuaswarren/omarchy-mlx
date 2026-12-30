#!/usr/bin/env python3
"""Numerics gate for the 9B GDU raw route at d512: greedy token overlap +
first-divergence position between ctl (composed) and on (fused) runs.
usage: numerics_gate9.py <w9D-dir> [w9A-dir w9B-dir w9C-dir]
"""
import glob
import json
import sys

bad = False
for d in sys.argv[1:]:
    ctl = sorted(glob.glob(f"{d}/*ctl*.json"))
    on = sorted(glob.glob(f"{d}/*-on*.json"))
    if not ctl or not on:
        continue
    try:
        r_c = json.load(open(ctl[0]))["per_prompt"][0]["output_ids"]
        r_o = json.load(open(on[0]))["per_prompt"][0]["output_ids"]
        if not isinstance(r_c, list) or not isinstance(r_o, list):
            raise TypeError("output_ids is not a list")
    except (KeyError, IndexError, TypeError, ValueError) as error:
        bad = True
        print(f"numerics_gate9: {d}: unreadable receipt pair "
              f"({type(error).__name__}: {error})", file=sys.stderr)
        continue
    if len(r_c) != len(r_o):
        # a length mismatch means the two arms did not run the same decode:
        # zip() below would silently compare only the shorter prefix and
        # report a wrong identical% / first_divergence for a wrong reason.
        bad = True
        print(f"numerics_gate9: {d}: output length mismatch "
              f"ctl={len(r_c)} on={len(r_o)} - the arms did not decode "
              f"the same token count", file=sys.stderr)
        continue
    if not r_c:
        bad = True
        print(f"numerics_gate9: {d}: empty output_ids pair - "
              f"neither arm decoded any token", file=sys.stderr)
        continue
    same = sum(1 for a, b in zip(r_c, r_o) if a == b)
    first = next((i for i, (a, b) in enumerate(zip(r_c, r_o)) if a != b), None)
    ident = 100.0 * same / len(r_c)
    print(f"{d.split('/')[-1]}: len={len(r_c)} identical={same} ({ident:.2f}%) "
          f"first_divergence={first}")
sys.exit(1 if bad else 0)
