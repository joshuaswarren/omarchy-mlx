#!/usr/bin/env python3
"""Print the chat-model bench table (Markdown) from harness-v2 run files.

Usage: aggregate.py RUN.json [RUN.json ...]
A missing value prints as the reason it is missing, never as a number.
"""
import json
import math
import sys


def _real(value):
    """A measurement: an int, or a finite float - never a bool (json true is
    not a number) and never NaN or Infinity (json.dumps writes those into run
    files when a harness divides by zero)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and (
        not isinstance(value, float) or math.isfinite(value))


def num(value, fmt="{:.2f}"):
    if isinstance(value, bool) or isinstance(value, float) and not math.isfinite(value):
        return "not measured"
    return fmt.format(value) if isinstance(value, (int, float)) else value


def metric(perf, key, fmt="{:.2f}"):
    """One perf number, or the reason it is missing - the docstring's contract,
    kept for partial perf dicts too (a perf block without every metric, and a
    perf sub-block that is not a dict at all)."""
    value = perf.get(key) if isinstance(perf, dict) else None
    return num(value, fmt) if value is not None else "not measured"


def _load_times(turns, prefix: str) -> list:
    """load_s values for turns whose page_cache label starts with prefix; partial
    entries (missing/non-numeric load_s, missing page_cache, non-dict turns)
    are skipped so they cannot crash the row or win a min() by string order."""
    out = []
    for t in turns if isinstance(turns, list) else []:
        if not isinstance(t, dict):
            continue
        load_s, page_cache = t.get("load_s"), t.get("page_cache")
        if not _real(load_s):
            continue
        if isinstance(page_cache, str) and page_cache.startswith(prefix):
            out.append(load_s)
    return out


def row(path: str) -> list:
    d = json.load(open(path))
    if not isinstance(d, dict):
        d = {}
    turns = d.get("turns") if isinstance(d.get("turns"), list) else []
    load_error = next(
        (t["load_error"] for t in turns
         if isinstance(t, dict) and t.get("load_error")), None)
    if load_error:
        return [d.get("label") or "unlabeled",
                f"load failed: {str(load_error)[:120]}"] + [""] * 11
    cold = next(iter(_load_times(turns, "cold")), None)
    warm = _load_times(turns, "warm")
    p = d.get("perf") if isinstance(d.get("perf"), dict) else {}
    ttft = p.get("ttft_card_prompt_s") or {}
    ttft_s = (f"{ttft['median']:.2f} / {ttft['max']:.2f}"
              if isinstance(ttft, dict) and _real(ttft.get("median")) and _real(ttft.get("max"))
              else "not measured")
    cards = d.get("cards") if isinstance(d.get("cards"), dict) else {}
    want_card = [c for c in cards.values()
                 if isinstance(c, dict) and c.get("expect") == "card"]
    want_prose = [c for c in cards.values()
                  if isinstance(c, dict) and c.get("expect") == "prose"]
    gsm = d.get("gsm") if isinstance(d.get("gsm"), dict) else {}
    ife = d.get("ife") if isinstance(d.get("ife"), dict) else {}
    truncated = sum(bool(r.get("truncated", False))
                    for part in (cards, gsm, ife) for r in part.values()
                    if isinstance(r, dict))
    return [
        d.get("label") or "unlabeled",
        num(cold) if cold is not None else "not measured",
        num(min(warm)) if warm else "not measured",
        metric(p, "prefill_512_tok_s", "{:.0f}"),
        metric(p, "prefill_2048_tok_s", "{:.0f}"),
        metric((p.get("decode_after_512_tok_s") or {}) if p else {}, "median", "{:.1f}"),
        ttft_s,
        metric(p, "peak_mem_gb_mx"),
        (f"{sum(c.get('outcome') == 'valid-card' for c in want_card)}/{len(want_card)}"
         f" (+{sum(bool(c.get('promotable')) for c in want_card if c.get('outcome') != 'valid-card')} md)")
        if cards else "not run",
        f"{sum(c.get('outcome') == 'prose-only' for c in want_prose)}/{len(want_prose)}" if cards else "not run",
        f"{sum(bool(r.get('pass')) for r in gsm.values() if isinstance(r, dict))}/{len(gsm)}" if gsm else "not run",
        f"{sum(bool(r.get('pass')) for r in ife.values() if isinstance(r, dict))}/{len(ife)}" if ife else "not run",
        str(truncated),
    ]


HEAD = ["model", "cold load s", "warm restart s", "prefill 512 tok/s", "prefill 2048 tok/s",
        "decode tok/s", "TTFT card prompt p50 / max s", "peak GB (mx)", "valid cards /8 (+md-promotable)",
        "prose kept prose /8", "GSM8K", "IFE", "replies hitting cap"]

if __name__ == "__main__":
    print("| " + " | ".join(HEAD) + " |")
    print("|" + "---|" * len(HEAD))
    for arg in sys.argv[1:]:
        print("| " + " | ".join(str(c) for c in row(arg)) + " |")
