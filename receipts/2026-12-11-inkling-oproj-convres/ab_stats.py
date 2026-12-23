#!/usr/bin/env python3
"""Per-prompt decode medians of an A/B run from decode_steady.py logs, with a bootstrap interval of the ratio.

usage: ab_stats.py ARM_A ARM_B LOG...

Each LOG is one decode_steady.py process; the arm is the letter before ".log" (oc-i-3-o.log is arm o, process 3).
For each prompt the script prints the process medians of both arms in the order given, the median of each arm, the
ratio ARM_A / ARM_B of those medians, and a 95% percentile bootstrap interval of that ratio (20000 resamples of the
processes of each arm, seed 0).
"""
import pathlib
import random
import re
import statistics
import sys

LINE = re.compile(r"^(\w+) \| A \| ([0-9.]+) \|", re.MULTILINE)
NAME = re.compile(r"-\d+-([a-z])\.log$")


def main():
    arm_a, arm_b, logs = sys.argv[1], sys.argv[2], sys.argv[3:]
    runs = []
    for path in logs:
        m = NAME.search(path)
        if m is None:
            sys.exit(f"{path}: name does not end in -<process>-<arm>.log")
        text = pathlib.Path(path).read_text()
        runs.append((m.group(1), {p: float(v) for p, v in LINE.findall(text)}))
    rng = random.Random(0)
    for prompt in runs[0][1]:
        a = [r[1][prompt] for r in runs if r[0] == arm_a]
        b = [r[1][prompt] for r in runs if r[0] == arm_b]
        ratio = statistics.median(a) / statistics.median(b)
        boot = sorted(statistics.median(rng.choices(a, k=len(a))) / statistics.median(rng.choices(b, k=len(b)))
                      for _ in range(20000))
        print(f"{prompt}: {arm_a} {', '.join(f'{v:.3f}' for v in a)} | {arm_b} {', '.join(f'{v:.3f}' for v in b)}")
        print(f"{prompt}: {arm_a} median {statistics.median(a):.3f} ({len(a)}), {arm_b} median "
              f"{statistics.median(b):.3f} ({len(b)}), {arm_a}/{arm_b} {ratio:.4f}, 95% bootstrap "
              f"{boot[500]:.4f} to {boot[19499]:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
