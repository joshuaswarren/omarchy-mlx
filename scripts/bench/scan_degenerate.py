#!/usr/bin/env python3
"""List replies that degenerate into a run of '!' (token id 0), a sign of non-finite logits."""
import json
import sys

for path in sys.argv[1:]:
    d = json.load(open(path))
    if not isinstance(d, dict):
        print(f"{path}: not a receipt object")
        continue
    bad = []
    for phase in ("cards", "gsm", "ife"):
        part = d.get(phase) if isinstance(d.get(phase), dict) else {}
        for idx, r in part.items():
            text = r.get("text", "") if isinstance(r, dict) else ""
            if isinstance(text, str) and "!!!!!!!!!!!!!!!!" in text:
                bad.append(f"{phase}{idx}@{text.find('!!!!!!!!!!!!!!!!')}")
    total = sum(len(p) for p in (d.get(k) for k in ("cards", "gsm", "ife")) if isinstance(p, dict))
    print(f"{d.get('label', '?')}: degenerate {len(bad)}/{total} {' '.join(bad)}")
