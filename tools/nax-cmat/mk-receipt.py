#!/usr/bin/env python3
# mk-receipt.py — fold a captured nax-cmat run log into the receipt's
# results section: a per-leg verdict table plus the provenance lines the
# log itself carries (device + commit the receipt header still fills in).
#
#   ./run-m5.sh build && ./run-m5.sh props && ./run-m5.sh sweep \
#       2>&1 | tee run.log
#   python3 mk-receipt.py run.log
#
# Parses PASS/FAIL/SKIP/NOTE lines from naxcmat and sweep.py output.

import re
import sys


def main():
    text = open(sys.argv[1]).read() if len(sys.argv) > 1 else sys.stdin.read()
    device = next((l.strip() for l in text.splitlines()
                   if l.strip().startswith("device:")), None)
    legs, notes = [], []
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"PASS (\S+): (.*)", line)
        if m:
            legs.append((m.group(1), "PASS", m.group(2)))
            continue
        m = re.match(r"FAIL (\S+): (.*)", line)
        if m:
            legs.append((m.group(1), "FAIL", m.group(2)))
            continue
        # sweep.py format: "PASS <dims-tag>  (<inner>)" / "FAIL <dims-tag>"
        m = re.match(r"(PASS|FAIL) (\d+x\d+x\d+ \S+->\S+ sat=\d+)\s*(?:\((.*)\))?$", line)
        if m:
            legs.append((m.group(2), m.group(1), m.group(3) or ""))
            continue
        m = re.match(r"(SKIP|NOTE) (\d+x\d+x\d+ \S+->\S+ sat=\d+):? (.*)", line)
        if m:
            legs.append((m.group(2), m.group(1), m.group(3)))
            continue
        if line.startswith("mismatch"):
            notes.append(line)

    npass = sum(1 for _, v, _ in legs if v == "PASS")
    nfail = sum(1 for _, v, _ in legs if v == "FAIL")
    print("## Legs\n")
    if device:
        print("`%s`\n" % device)
    print("| leg | verdict | detail |")
    print("| --- | --- | --- |")
    for name, verdict, detail in legs:
        print("| %s | %s | %s |" % (name, verdict, detail))
    print("\n%d PASS, %d FAIL over %d legs." % (npass, nfail, len(legs)))
    if notes:
        print("\n### Mismatch details\n")
        for n in notes:
            print("- `%s`" % n)


if __name__ == "__main__":
    main()
