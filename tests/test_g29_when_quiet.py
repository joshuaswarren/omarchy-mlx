"""The G29 watcher's quiet gate, tested against a stubbed sampler.

Every hardware-leg failure on 2026-12-31 traced to watcher logic that no
test exercised: a local-pgrep substitution that reported the co-tenant
absent, a missing temperature that evaluated as 0 C, and streak progress
that carried across kinds of evidence. Each case here replays one of
those classes (or the behavior that fixed it) against `wait_for_quiet`
with `sample()` overridden; the dispatch and landing path is never run.
"""

import subprocess
from pathlib import Path
from textwrap import dedent

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci" / "g29_when_quiet.sh"

# 0 jiffies growth at 66 C: quiet. The seed sample below uses a much lower
# jiffies value, so the first delta against it is a large positive number:
# busy by the growth gate, never by the negative-delta guard.
STILL = "100000 66000"
BUSY = "999999 99000"  # grows every minute at 99 C: the thermal gate refuses
ABSENT = "exited"  # the pgrep found no serving process


def run_watcher(seq, watch_pid=None):
    """Run wait_for_quiet with sample() popping from seq; return (rc, out).

    When the queue drains the sampler reports the busy tail forever, so a
    sequence that must not fire still needs its own terminating evidence:
    the loop only ends on a QUIET-WINDOW.
    """
    queue = Path("/tmp") / f"g29-watcher-queue-{abs(hash(tuple(seq)))}"
    queue.write_text("\n".join(seq) + "\n")
    inner = dedent(
        f"""
        # The guard makes sourcing side-effect free; without it the real
        # watcher loop and dispatch would run inside the test.
        export G29_WATCHER_TEST=1
        source "{SCRIPT}"
        sleep() {{ :; }}
        sample() {{
          if [ -s "{queue}" ]; then head -n1 "{queue}"; sed -i 1d "{queue}"; else echo "{BUSY}"; fi
        }}
        wait_for_quiet
        echo "watcher-rc=$?"
        """
    )
    # The script reads WATCH_PID from $1; the empty positional is auto-detect.
    proc = subprocess.run(
        ["bash", "-c", inner, "watcher", watch_pid or ""],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def quiet_lines(out):
    return [line for line in out.splitlines() if line.startswith("QUIET-WINDOW")]


def delta_lines(out):
    return [line for line in out.splitlines() if line.startswith("delta=")]


def absent_lines(out):
    return [line for line in out.splitlines() if line.startswith("no serving pid")]


def test_fires_after_five_consecutive_still_minutes():
    rc, out, _ = run_watcher(["50000 68000", *([STILL] * 6)])
    assert rc == 0
    assert len(delta_lines(out)) == 6  # one busy seed delta, then five quiet
    assert quiet_lines(out) == ["QUIET-WINDOW (5 consecutive still minutes, delta 0, die 66C)"]


def test_negative_delta_resets_the_streak():
    # 100000 -> 99990 (pid reuse or a counter reset) must not count as quiet.
    rc, out, _ = run_watcher(["50000 68000", "100000 66000", "99990 66000", *([STILL] * 6)])
    assert rc == 0
    ds = delta_lines(out)
    assert any(d.startswith("delta=-10 ") for d in ds)
    # The window fired on five consecutive quiet deltas (+10 recovery then
    # four still minutes), so the negative delta's progress did not carry.
    assert ds[-5:] == ["delta=10 jiffies/60s die=66C"] + ["delta=0 jiffies/60s die=66C"] * 4
    assert quiet_lines(out) == ["QUIET-WINDOW (5 consecutive still minutes, delta 0, die 66C)"]


def test_missing_temperature_is_not_quiet_evidence():
    # An empty arithmetic operand would evaluate die_c as 0 C and pass the
    # thermal gate with no reading behind it (the B1 review finding).
    rc, out, _ = run_watcher(["50000 68000", "100000", *([STILL] * 6)])
    assert rc == 0
    assert "incomplete sample" in out
    # The incomplete sample prints no delta and resets the streak: exactly
    # five quiet deltas remain before the window.
    assert len(delta_lines(out)) == 5
    assert quiet_lines(out) == ["QUIET-WINDOW (5 consecutive still minutes, delta 0, die 66C)"]


def test_hot_die_is_not_quiet_even_when_still():
    rc, out, _ = run_watcher(["50000 68000", *(["100000 75500"] * 6), *([STILL] * 6)])
    assert rc == 0
    ds = delta_lines(out)
    # The hot deltas carry the current sample's 75 C reading; the fire comes
    # after exactly five clean 66 C deltas.
    assert sum("die=75C" in d for d in ds) == 6
    assert ds[-5:] == ["delta=0 jiffies/60s die=66C"] * 5
    assert quiet_lines(out) == ["QUIET-WINDOW (5 consecutive still minutes, delta 0, die 66C)"]


def test_server_absence_needs_the_full_streak():
    rc, out, _ = run_watcher([ABSENT] * 5)
    assert rc == 0
    assert len(absent_lines(out)) == 5
    assert quiet_lines(out) == ["QUIET-WINDOW (server absent for 5 consecutive minutes)"]


def test_exited_then_still_does_not_carry():
    # The review's failing input: exited x4 then three still deltas fired
    # early before the kind-isolation fix; five deltas are required now.
    rc, out, _ = run_watcher([ABSENT] * 4 + ["100000 66000", *([STILL] * 5)])
    assert rc == 0
    assert len(delta_lines(out)) == 5
    assert quiet_lines(out) == ["QUIET-WINDOW (5 consecutive still minutes, delta 0, die 66C)"]


def test_still_then_exited_does_not_carry():
    # Four still deltas then an absence: the absence must run its own full
    # streak, not inherit the still progress.
    rc, out, _ = run_watcher(["100000 66000", *([STILL] * 4), *([ABSENT] * 5)])
    assert rc == 0
    assert len(delta_lines(out)) == 4
    assert len(absent_lines(out)) == 5
    assert quiet_lines(out) == ["QUIET-WINDOW (server absent for 5 consecutive minutes)"]


def test_busy_between_absences_resets_the_absence_streak():
    # The Kilo review finding: a busy sample with no computable delta used to
    # skip the reset entirely, so an absence streak survived a busy minute.
    # Four absences, a busy minute, then only three more absences must NOT
    # fire; the sequence terminates on the still window instead.
    rc, out, _ = run_watcher([ABSENT] * 4 + [BUSY] + [ABSENT] * 3 + [STILL] * 7)
    assert rc == 0
    # The absence run restarts after the busy minute (4 + 3 lines, never a
    # fifth) and the window comes from the still deltas instead.
    assert len(absent_lines(out)) == 7
    assert "(5/5)" not in out.split("QUIET-WINDOW")[0]
    assert quiet_lines(out) == ["QUIET-WINDOW (5 consecutive still minutes, delta 0, die 66C)"]


def test_watch_pid_must_be_numeric():
    rc, out, err = run_watcher([], watch_pid="42; echo pwned")
    # The guard trips before any sampling, and the message goes to stderr.
    assert rc == 2
    assert "WATCH_PID must be numeric" in err
    assert not quiet_lines(out)


def test_numeric_watch_pid_is_accepted():
    rc, out, _ = run_watcher(["50000 68000", *([STILL] * 6)], watch_pid="4242")
    assert rc == 0
    assert "pid: 4242" in out
    assert len(quiet_lines(out)) == 1
