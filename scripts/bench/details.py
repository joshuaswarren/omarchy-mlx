#!/usr/bin/env python3
"""Per-model detail for the bench receipt: card outcomes and cap hits by phase."""
import json
import sys

for path in sys.argv[1:]:
    d = json.load(open(path))
    if not isinstance(d, dict):
        print(f"## {path}: not a receipt object")
        continue
    print(f"## {d.get('label', '?')}")
    cards = d.get("cards") if isinstance(d.get("cards"), dict) else {}
    def card_key(k):
        s = str(k)
        return (0, int(s)) if s.isdigit() else (1, s)
    for idx in sorted(cards, key=card_key):
        c = cards[idx]
        if not isinstance(c, dict):
            print(f"card {idx}: not a card entry")
            continue
        extra = c.get("types") or c.get("error") or c.get("promotable") or ""
        print(f"card {idx:>2} {str(c.get('expect', '?')):5} {str(c.get('category', '?')):15} "
              f"full={int(bool(c.get('full_schema')))} "
              f"{str(c.get('outcome', '?')):12} {extra!s:40.40} "
              f"tokens={c.get('tokens', '?')} cap={int(bool(c.get('truncated')))}")
    for phase in ("gsm", "ife"):
        part = d.get(phase) if isinstance(d.get(phase), dict) else {}
        if part:
            caps = [k for k, r in part.items() if isinstance(r, dict) and r.get("truncated")]
            fails = [k for k, r in part.items()
                     if not isinstance(r, dict) or not r.get("pass")]
            print(f"{phase}: pass {len(part) - len(fails)}/{len(part)} fails={fails} cap_hits={caps}")
