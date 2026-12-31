#!/usr/bin/env python3
"""Summarize a G25 placement leg: placed arm, control arm, live profile.
Usage: summarize.py OUT_DIR FIXTURE_DIR LABEL -> writes OUT_DIR/summary.json."""
import json
import pathlib
import sys

out, fx, label = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
summary = {"label": label}
for arm in ("armA", "armB"):
    path = out / f"{arm}.json"
    if path.exists():
        d = json.loads(path.read_text())
        summary[arm] = {k: d.get(k) for k in ("verdict", "fail_reason", "placement", "peak", "load_seconds",
                                             "decode", "prefill", "after_load", "mlx", "mlx_lm", "device_info",
                                             "plan", "vulkan_heaps_start", "vulkan_heaps_end", "meminfo_start")}
stats_path = out / "armC-stats.json"
if stats_path.exists():
    stats = json.loads(stats_path.read_text())
    planted = json.loads((fx / "planted_hot_experts.json").read_text())
    overlap = {}
    for key, row in stats["layers"].items():
        counts = row["counts"]
        k = len(planted[key])
        top = sorted(range(len(counts)), key=lambda e: -counts[e])[:k]
        hot_share = sum(counts[e] for e in planted[key]) / max(1, sum(counts))
        overlap[key] = {"top_k_overlap": round(len(set(top) & set(planted[key])) / k, 3),
                        "planted_share_of_assignments": round(hot_share, 3)}
    summary["armC_profile"] = {"tokens": stats.get("tokens"), "layers": overlap,
                               "mean_planted_share": round(sum(v["planted_share_of_assignments"] for v in overlap.values()) / max(1, len(overlap)), 3)}
(out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print("SUMMARY", label, json.dumps({k: (v.get("verdict") if isinstance(v, dict) and "verdict" in v else None) for k, v in summary.items() if k.startswith("arm")}))
