#!/usr/bin/env python3
# selftest.py — offline classifier check: feeds sweep.py synthetic props
# tables through --list and diffs the verdict lines against expected sets.
# No GPU, no naxcmat binary — catches classifier regressions host-side.

import subprocess
import sys
import tempfile
import os

CASES = [
    # (name, props_text, expected_lines)
    ("m5-like table", """\
device: Apple M5 (api 1.4.0, driver 0x1234)
coopmat props: 8 shapes
  16x16x16 f16f16->f32/f32 sat=0 scope=3
  16x16x16 bf16bf16->f32/f32 sat=0 scope=3
  16x16x32 s8s8->s32/s32 sat=0 scope=3
  16x16x32 u8u8->s32/s32 sat=0 scope=3
  16x16x32 s8u8->s32/s32 sat=0 scope=3
  16x16x32 u8s8->s32/s32 sat=0 scope=3
  16x8x16 f32f32->f32/f32 sat=0 scope=3
  8x8x8 f32f32->f32/f32 sat=0 scope=3
""", [
    "RUNNABLE 16x16x16 f16f16->f32 sat=0",
    "RUNNABLE 16x16x16 bf16bf16->f32 sat=0",
    "RUNNABLE 16x16x32 s8s8->s32 sat=0",
    "RUNNABLE 16x16x32 u8u8->s32 sat=0",
    "RUNNABLE 16x16x32 s8u8->s32 sat=0",
    "RUNNABLE 16x16x32 u8s8->s32 sat=0",
    "RUNNABLE 16x8x16 f32f32->f32 sat=0",
    "RUNNABLE 8x8x8 f32f32->f32 sat=0",
    "sweep: 0 pass, 0 fail, 0 skip over 8 rows",
]),
    ("skip reasons", """\
coopmat props: 7 shapes
  32x8x16 f16f16->f16/f16 sat=0 scope=3
  16x16x16 f64f64->f64/f64 sat=0 scope=3
  16x16x32 e4m3s8->f32/f32 sat=0 scope=3
  16x16x16 f16f16->f32/f16 sat=0 scope=3
  16x16x16 f16f16->f32/f32 sat=0 scope=1
  16x16x32 e5m2e5m2->f32/f32 sat=1 scope=3
  16x16x32 s8s8->s64/s64 sat=0 scope=3
""", [
    "SKIP 32x8x16 f16f16->f16 sat=0: accumulator f16 outside the 32-bit harness",
    "SKIP 16x16x16 f64f64->f64 sat=0: accumulator f64 outside the 32-bit harness",
    "SKIP 16x16x32 e4m3s8->f32 sat=0: mixed fp8 operand row",
    "SKIP 16x16x16 f16f16->f32 sat=0: CType f32 != ResultType f16",
    "SKIP 16x16x16 f16f16->f32 sat=0: scope=1 is not subgroup",
    "RUNNABLE 16x16x32 e5m2e5m2->f32 sat=1",
    "SKIP 16x16x32 s8s8->s64 sat=0: accumulator s64 outside the 32-bit harness",
    "sweep: 0 pass, 0 fail, 6 skip over 7 rows",
]),
    ("dedup keeps distinct rt", """\
coopmat props: 2 shapes
  16x16x16 f16f16->f32/f32 sat=0 scope=3
  16x16x16 f16f16->f32/f16 sat=0 scope=3
""", [
    "RUNNABLE 16x16x16 f16f16->f32 sat=0",
    "SKIP 16x16x16 f16f16->f32 sat=0: CType f32 != ResultType f16",
    "sweep: 0 pass, 0 fail, 1 skip over 2 rows",
]),
    ("exact dedup", """\
coopmat props: 2 shapes
  16x16x16 f16f16->f32/f32 sat=0 scope=3
  16x16x16 f16f16->f32/f32 sat=0 scope=3
""", [
    "RUNNABLE 16x16x16 f16f16->f32 sat=0",
    "sweep: 0 pass, 0 fail, 0 skip over 1 rows",
]),
]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    fails = 0
    for name, props, expected in CASES:
        with tempfile.NamedTemporaryFile("w", suffix=".props", delete=False) as f:
            f.write(props)
            path = f.name
        try:
            r = subprocess.run(
                [sys.executable, os.path.join(here, "sweep.py"),
                 "--list", "--props-file", path],
                capture_output=True, text=True)
            got = [l.strip() for l in r.stdout.splitlines()
                   if l.strip() and not l.startswith("NOTE")]
            want = sorted(expected)
            missing = [l for l in want if l not in got]
            extra = [l for l in got if l not in want]
            if missing or extra:
                fails += 1
                print("FAIL %s" % name)
                for l in missing:
                    print("  missing: %s" % l)
                for l in extra:
                    print("  extra:   %s" % l)
            else:
                print("PASS %s" % name)
        finally:
            os.unlink(path)
    print("selftest: %d/%d cases pass" % (len(CASES) - fails, len(CASES)))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
