#!/usr/bin/env python3
"""Analyze an MLX_OMARCHY_GPU_PROFILE NDJSON stream.

Usage:
  python3 profile_analyze.py PROFILE.jsonl [--markers markers.jsonl]
      [--compute-h header-path]

Produces: GPU busy fraction, gap distribution (intra- vs inter-submission),
per-kernel totals/mean/median/share, dispatches per submission, host-side
join/submit/record costs, and the dependency proxy (fraction of consecutive
dispatch pairs with disjoint compute bindings - a lower-bound PROXY
only: transfer/fill/alias dependencies are invisible to it, so it says
nothing about which barriers are actually removable).

Kernel names come from the "kn" record the loaded library stamps at
record time (enum order in that binary's compute.h). Profiles without
one are rejected unless --compute-h overrides, since mapping an enum
index through a different commit's compute.h mislabels kernels.
meta.wheel/meta.tag identify the recording binary; --expect-wheel /
--expect-tag refuse profiles captured by a different wheel. GPU ticks
convert with meta.period_ns; unwrapping uses meta.valid_bits. Phases
come from an optional markers file written by
scripts/profile_generate.py (CLOCK_MONOTONIC ns, same clock as the
harness host timestamps).

Phase attribution contract: dispatch ("k":"d") records are written
DELAYED - when their ring slot is flushed at a join or slot reuse, long
after the work was submitted - so file order and the "op" field never
attribute anything. A dispatch belongs to the phase its SUBMISSION was
made in: look up the submit record ("k":"s") with the same id d["s"]
and canonicalize the last marker at that host time. Two unknowables
are kept distinct: "unknown (no matching submit record)" and "unknown
(submit outside named phases)". Neither is folded into a named phase
or reported as zero-cost work. Host markers are WINDOWS, not semantic
phases: an async pipeline can submit the next decode step before the
first token yields, so boundary work lands in the earlier window and
decode-window rates use inter-token intervals (n_tok - 1).
"""

import argparse
import json
import math
import re
import sys


def parse_kernel_names(header_path):
    names = []
    pattern = re.compile(r"^\s{2}(\w+),\s*(?://.*)?$")
    inside = False
    with open(header_path, "r", encoding="utf-8") as f:
        for line in f:
            if "enum class ComputeKernel" in line:
                inside = True
                continue
            if inside:
                m = pattern.match(line)
                if m:
                    names.append(m.group(1))
                elif "};" in line:
                    break
    return names


def unwrap(ticks, valid_bits):
    """Unwrap device ticks into a monotonically increasing series."""
    if not ticks:
        return []
    if valid_bits >= 64 or valid_bits == 0:
        return list(ticks)
    m = 1 << valid_bits
    half = m >> 1
    out = [ticks[0]]
    delta = 0
    for prev_raw, raw in zip(ticks, ticks[1:]):
        d = (raw - prev_raw) % m
        if d > half:
            d -= m
        delta += d
        out.append(ticks[0] + delta)
    return out


def pct(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    i = min(len(sorted_vals) - 1, int(p * (len(sorted_vals) - 1) + 0.5))
    return sorted_vals[i]


def fmt_ns(v):
    if v >= 1e6:
        return f"{v / 1e6:.3f}ms"
    if v >= 1e3:
        return f"{v / 1e3:.1f}us"
    return f"{v:.0f}ns"


def is_honeykrisp_device(device_name):
    name = (device_name or "").lower()
    return "apple" in name or "honeykrisp" in name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--markers")
    ap.add_argument("--compute-h", default=None,
                    help="enum-order fallback for profiles recorded "
                    "before kernel names were stamped into the stream")
    ap.add_argument("--timing-mode", choices=("auto", "dt1", "t1-t0"),
                    default="auto",
                    help="auto uses dt1=t1[i]-t1[i-1] (same submit) on "
                         "Apple/Honeykrisp and t1-t0 elsewhere")
    ap.add_argument("--expect-wheel", default=None,
                    help="refuse the profile unless meta.wheel matches")
    ap.add_argument("--expect-tag", default=None,
                    help="refuse the profile unless meta.tag matches")
    args = ap.parse_args()

    meta = None
    end_rec = None
    cal = None
    kn = None
    dispatches = []
    joins = []
    submits = []
    empty_subs = set()
    lineno = 0
    def is_int(v):
        return isinstance(v, int) and not isinstance(v, bool)

    # Producer integer fields are %u/PRIu64; a larger value can only come
    # from a corrupt file and would crash the float conversions below.
    def is_u64(v):
        return is_int(v) and 0 <= v < (1 << 64)

    def refuse(what, lineno):
        print(f"malformed profile line {lineno}: {what}", file=sys.stderr)
        sys.exit(2)

    try:
        with open(args.profile, "r", encoding="utf-8") as f:
            profile_lines = f.read().splitlines()
    except UnicodeDecodeError as exc:
        print(f"malformed profile: not UTF-8 text ({exc})",
              file=sys.stderr)
        sys.exit(2)

    for line in profile_lines:
        lineno += 1
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            refuse(exc, lineno)
        if not isinstance(rec, dict):
            refuse("record is not a JSON object", lineno)
        kind = rec.get("k")
        if kind == "meta":
            meta = rec
        elif kind == "d":
            if not is_int(rec.get("s")) or not is_int(rec.get("e")):
                refuse("dispatch s/e missing or not an integer", lineno)
            for field in ("h", "bar"):
                if field in rec and not is_u64(rec[field]):
                    refuse(f"dispatch {field} is not a u64 integer", lineno)
            if ("t0" in rec) != ("t1" in rec):
                refuse("dispatch has only one of t0/t1", lineno)
            if ("t0" in rec
                    and not (is_u64(rec["t0"]) and is_u64(rec["t1"]))):
                refuse("dispatch t0/t1 are not u64 integers", lineno)
            if "b" in rec and not (
                    isinstance(rec["b"], list) and all(
                        isinstance(x, (list, tuple)) and x
                        and is_int(x[0]) for x in rec["b"])):
                refuse("dispatch b is not a list of binding entries", lineno)
            dispatches.append(rec)
        elif kind == "j":
            if not is_int(rec.get("t")):
                refuse("join t missing or not an integer", lineno)
            for field in ("wait", "inval"):
                if field in rec and not is_u64(rec[field]):
                    refuse(f"join {field} is not a u64 integer", lineno)
            joins.append(rec)
        elif kind == "s":
            if not is_int(rec.get("s")) or not is_int(rec.get("t")):
                refuse("submit s/t missing or not an integer", lineno)
            if "dur" in rec and not is_u64(rec["dur"]):
                refuse("submit dur is not a u64 integer", lineno)
            submits.append(rec)
        elif kind == "q" and rec.get("close") == 0:
            if not is_int(rec.get("s")):
                refuse("queue-close s missing or not an integer", lineno)
            empty_subs.add(rec["s"])
        elif kind == "cal":
            cal = rec
        elif kind == "kn":
            kn = rec
        elif kind == "end":
            if "barriers" in rec and not (
                    is_int(rec.get("barriers"))
                    and is_int(rec.get("barriers_skipped"))):
                refuse("end barriers counts missing or not integers", lineno)
            end_rec = rec

    if meta is None:
        print("no meta line; not a profile file", file=sys.stderr)
        sys.exit(1)
    for expect, field in ((args.expect_wheel, "wheel"),
                          (args.expect_tag, "tag")):
        if expect is not None and meta.get(field) != expect:
            print(f"wheel mismatch: profile recorded by {field}="
                  f"{meta.get(field)!r}, expected {expect!r}",
                  file=sys.stderr)
            sys.exit(3)
    period = meta.get("period_ns")
    if (not isinstance(period, (int, float)) or isinstance(period, bool)
            or (isinstance(period, int) and not 0 <= period < (1 << 64))
            or not math.isfinite(period)):
        print("malformed meta: period_ns missing or not a finite number",
              file=sys.stderr)
        sys.exit(2)
    valid_bits = meta.get("valid_bits")
    if (not isinstance(valid_bits, int) or isinstance(valid_bits, bool)
            or valid_bits < 0):
        print("malformed meta: valid_bits missing or not a "
              "non-negative integer", file=sys.stderr)
        sys.exit(2)
    if "device" in meta and not isinstance(meta["device"], str):
        print("malformed meta: device is not a string", file=sys.stderr)
        sys.exit(2)
    # A q record with close=0 is a submit that carried no command buffer, so
    # no dispatch can belong to it: such a capture mislabels its records.
    for d in dispatches:
        if d["s"] in empty_subs:
            print(f"invalid capture: dispatch attributed to submission "
                  f"{d['s']}, but submission {d['s']} closed no command "
                  f"buffer (q.close=0)", file=sys.stderr)
            sys.exit(2)

    names = {}
    if kn is not None:
        embedded = kn.get("names")
        if not isinstance(embedded, list) or not all(
                isinstance(n, str) for n in embedded):
            print("malformed kn record: names missing or not a "
                  "string list", file=sys.stderr)
            sys.exit(2)
        for i, n in enumerate(embedded):
            names[i] = n
    elif args.compute_h:
        for i, n in enumerate(parse_kernel_names(args.compute_h)):
            names[i] = n
    else:
        print("profile carries no kn record and no --compute-h was "
              "given; kernel ids cannot be named without risking enum "
              "drift", file=sys.stderr)
        sys.exit(2)

    def kname(e):
        return names.get(e, f"kernel_{e}")

    has_gpu = any("t0" in d for d in dispatches)

    markers = []
    if args.markers:
        try:
            with open(args.markers, "r", encoding="utf-8") as f:
                marker_lines = f.read().splitlines()
        except UnicodeDecodeError as exc:
            print(f"malformed markers file: not UTF-8 text ({exc})",
                  file=sys.stderr)
            sys.exit(2)
        mlineno = 0
        for line in marker_lines:
            mlineno += 1
            line = line.strip()
            if not line:
                continue
            try:
                m = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"malformed markers line {mlineno}: {exc}",
                      file=sys.stderr)
                sys.exit(2)
            if (not isinstance(m, dict)
                    or not isinstance(m.get("t"), int)
                    or isinstance(m.get("t"), bool)
                    or not isinstance(m.get("p"), str)):
                print(f"malformed markers line {mlineno}: needs an "
                      "integer t and a string p", file=sys.stderr)
                sys.exit(2)
            markers.append(m)

    submit_by_s = {}
    for s in submits:
        submit_by_s[s["s"]] = s

    # Marker names canonicalize to the phase whose work they bracket.
    # tok is the per-token decode marker; the *_done markers are phase
    # boundaries where no new work is submitted.
    PHASE_OF_MARKER = {
        "load_start": "load",
        "prefill_start": "prefill",
        "decode_start": "decode",
        "tok": "decode",
        "decode": "decode",
    }

    def phase_of_host(t):
        """Canonical phase of a host timestamp, or None if unknowable."""
        if not markers or t < markers[0]["t"]:
            return None  # before the first marker no named phase owns the work
        cur = markers[0]["p"]
        for m in markers:
            if m["t"] > t:
                break
            cur = m["p"]
        return PHASE_OF_MARKER.get(cur)

    UNKNOWN_NOSUBMIT = "unknown (no matching submit record)"
    UNKNOWN_OUTSIDE = "unknown (submit outside named phases)"
    # Dispatch records are flushed late (join or slot reuse), so a
    # dispatch's phase is the phase of its SUBMISSION, resolved by the
    # submission id d["s"] against the submit record's host time. The
    # join's host time would attribute work to whenever the host got
    # around to waiting, not to when the work was submitted. Two
    # distinct unknowables are kept distinct: no submit record at all
    # vs a known submit time that falls outside the named phase
    # markers. Neither is guessed.
    for d in dispatches:
        s_rec = submit_by_s.get(d["s"])
        if s_rec is None:
            d["phase"] = UNKNOWN_NOSUBMIT
        else:
            ph = phase_of_host(s_rec["t"])
            d["phase"] = ph if ph else UNKNOWN_OUTSIDE

    out = []

    def say(s):
        out.append(s)

    use_dt1 = (
        args.timing_mode == "dt1"
        or (args.timing_mode == "auto" and is_honeykrisp_device(meta.get("device")))
    )
    say(f"== profile {args.profile}")
    say(f"   device={meta.get('device', 'unknown')} period={period}ns "
        f"valid_bits={valid_bits}"
        + (" timing=dt1" if use_dt1 else ""))
    if "wheel" in meta:
        say(f"   wheel={meta['wheel']}"
            + (f" tag={meta['tag']}" if meta.get("tag") else ""))
    if cal is not None:
        floor = cal.get("floor_ns")
        samples = cal.get("samples")

        def cal_num_ok(v):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return False
            if isinstance(v, int) and not 0 <= v < (1 << 64):
                return False
            return math.isfinite(v)
        if not cal_num_ok(floor) or not cal_num_ok(samples):
            print("malformed cal record: floor_ns/samples missing or "
                  "not a finite u64-range number", file=sys.stderr)
            sys.exit(2)
        say(f"   calibrated floor={int(floor)}ns "
            f"({int(samples)} lone-submit samples)"
            + (f" gpu_epoch={cal['gpu_epoch']}"
               if "gpu_epoch" in cal else ""))
    say(f"   dispatches={len(dispatches)} submissions={len(submits)} "
        f"joins={len(joins)}")
    if markers:
        phases = []
        for m in markers:
            if m["p"] not in phases:
                phases.append(m["p"])
        say(f"   phases={phases}")

    if has_gpu:
        # Preserve producer emission order within each submission so counter
        # wraps stay ordered and untimed dispatches break dt1 chains. Order
        # distinct submissions by their monotonic submission id d["s"]
        # (reserved under the queue mutex) so cross-submit wraps and missing
        # s-records never reorder the GPU timeline; s["t"] stays for phase
        # attribution only.
        sub_groups = {}
        for d in dispatches:
            sub_groups.setdefault(d["s"], []).append(d)
        sub_order = sorted(
            sid for sid, ds in sub_groups.items()
            if any("t0" in d and "t1" in d for d in ds)
        )
        ordered = []
        chained_prev = set()
        raw_series = []
        for sid in sub_order:
            prev_timed = False
            for d in sub_groups[sid]:
                if "t0" in d and "t1" in d:
                    if prev_timed:
                        chained_prev.add(id(d))
                    ordered.append(d)
                    raw_series.append(d["t0"])
                    raw_series.append(d["t1"])
                    prev_timed = True
                else:
                    prev_timed = False
        unwrapped = unwrap(raw_series, valid_bits)
        t0s = unwrapped[0::2]
        t1s = unwrapped[1::2]
        span = (max(t1s) - min(t0s)) if t0s else 0
        busy = 0.0
        kernels_ns = []
        prev_u1 = None
        for d, u0, u1 in zip(ordered, t0s, t1s):
            if use_dt1 and id(d) in chained_prev and prev_u1 is not None:
                dur = max(0.0, (u1 - prev_u1)) * period
            else:
                dur = max(0.0, (u1 - u0)) * period
            prev_u1 = u1
            busy += dur
            kernels_ns.append((dur, d))
        busy_frac = busy / (span * period) if span else 0.0
        say("")
        say(f"== GPU busy fraction: {busy_frac * 100:.2f}% "
            f"(busy {fmt_ns(busy)} / span {fmt_ns(span * period)})")

        # gaps between consecutive kernels on the GPU timeline
        gap_pairs = []
        raw_dt1_intra = []
        ends = {id(d): u1 for d, u1 in zip(ordered, t1s)}
        starts = {id(d): u0 for d, u0 in zip(ordered, t0s)}
        for a, b in zip(ordered, ordered[1:]):
            gap = (starts[id(b)] - ends[id(a)]) * period
            same_sub = (a["s"] == b["s"])
            if use_dt1 and same_sub and id(b) in chained_prev:
                # Already attributed to dispatch b in dt1 busy time; keep
                # separate so it is never double-counted as an unaccounted gap.
                raw_dt1_intra.append(gap)
            else:
                gap_pairs.append((gap, 1 if same_sub else 0))
        if raw_dt1_intra:
            vals = sorted(raw_dt1_intra)
            say(f"   raw intra-submission timestamp intervals "
                f"(included in dt1 busy): n={len(vals)} "
                f"total={fmt_ns(sum(vals))} "
                f"p50={fmt_ns(pct(vals, .5))} p90={fmt_ns(pct(vals, .9))} "
                f"p99={fmt_ns(pct(vals, .99))} max={fmt_ns(vals[-1])}")
        for tag, sel in (("intra-submission",
                          lambda gi: gi[1] == 1),
                         ("inter-submission",
                          lambda gi: gi[1] == 0)):
            vals = sorted(g for g, i in gap_pairs if sel(gi=(g, i)))
            if not vals:
                continue
            say(f"   gaps {tag}: n={len(vals)} total={fmt_ns(sum(vals))} "
                f"p50={fmt_ns(pct(vals, .5))} p90={fmt_ns(pct(vals, .9))} "
                f"p99={fmt_ns(pct(vals, .99))} max={fmt_ns(vals[-1])}")
        hist = {}
        for g, _ in gap_pairs:
            if g <= 0:
                key = "<=0"
            else:
                b = 1
                while g > 10 ** (b + 1):
                    b += 1
                key = f"1e{b + 1}"
            hist[key] = hist.get(key, 0) + 1
        say("   gap histogram (ns decade: count): " + str(
            dict(sorted(hist.items(), key=lambda kv: kv[0]))))

        agg = {}
        for dur, d in kernels_ns:
            a = agg.setdefault(d["e"], {"n": 0, "total": 0.0, "durs": []})
            a["n"] += 1
            a["total"] += dur
            a["durs"].append(dur)
        say("")
        say("== top kernels by cumulative GPU time")
        if busy == 0.0 and kernels_ns:
            say("   WARNING: busy time clamped to zero for every kernel "
                "(degenerate capture: zero-length tick spans or a period "
                "coarser than the kernels) - shares are meaningless")
        for e, a in sorted(agg.items(),
                           key=lambda kv: -kv[1]["total"])[:15]:
            durs = sorted(a["durs"])
            say(f"   {kname(e):<26} n={a['n']:<6} "
                f"total={fmt_ns(a['total']):<10} "
                f"share={a['total'] / busy * 100 if busy else 0.0:5.1f}% "
                f"mean={fmt_ns(a['total'] / a['n']):<9} "
                f"p50={fmt_ns(pct(durs, .5))}")

        def bufs(d):
            return {b[0] for b in d.get("b", [])}

        for tag, sel in (("decode", lambda d: d.get("phase") == "decode"),
                         ("all", lambda d: True)):
            ds = [d for d in ordered if sel(d)]
            if len(ds) < 2:
                continue
            indep = sum(1 for a, b in zip(ds, ds[1:])
                        if bufs(a).isdisjoint(bufs(b)))
            say(f"   dependency proxy [{tag}]: {indep}/{len(ds) - 1} "
                f"consecutive pairs fully disjoint "
                f"({indep / (len(ds) - 1) * 100:.1f}% - compute-binding "
                f"disjointness only; transfer/fill/alias deps invisible, "
                f"not a barrier-correctness bound)")

    # join records carry wait/inval only when the shim measured them;
    # an uninstrumented join skips the list instead of lying a zero
    waits = sorted(j["wait"] for j in joins if "wait" in j)
    invals = sorted(j["inval"] for j in joins if "inval" in j)
    subs = sorted(s["dur"] for s in submits if "dur" in s)
    recs = sorted(d["h"] for d in dispatches if "h" in d)
    say("")
    say("== host-side costs (instrumented)")
    if waits:
        say(f"   join wait    n={len(waits)} total={fmt_ns(sum(waits))} "
            f"p50={fmt_ns(pct(waits, .5))} p90={fmt_ns(pct(waits, .9))} "
            f"max={fmt_ns(waits[-1])}")
    if invals:
        say(f"   join inval   n={len(invals)} total={fmt_ns(sum(invals))} "
            f"p50={fmt_ns(pct(invals, .5))} max={fmt_ns(invals[-1])}")
    if subs:
        say(f"   submit()     n={len(subs)} total={fmt_ns(sum(subs))} "
            f"p50={fmt_ns(pct(subs, .5))} max={fmt_ns(subs[-1])}")
    if recs:
        say(f"   dispatch record (host) n={len(recs)} "
            f"total={fmt_ns(sum(recs))} p50={fmt_ns(pct(recs, .5))} "
            f"mean={fmt_ns(sum(recs) / len(recs))}")

    per_join = {}
    for d in dispatches:
        per_join[d["s"]] = per_join.get(d["s"], 0) + 1
    say("")
    say("== dispatches per submission (in submit order)")
    say("   " + str([per_join.get(s["s"], 0) for s in submits]))

    disp_bar = [d for d in dispatches if "bar" in d]
    if disp_bar:
        emitted = sum(d["bar"] for d in disp_bar)
        say("")
        say("== dependency-barrier decisions (MLX_OMARCHY_GATED_BARRIERS)")
        say(f"   dispatch barriers: emitted={emitted} "
            f"skipped={len(disp_bar) - emitted} "
            f"({(len(disp_bar) - emitted) / len(disp_bar) * 100:.1f}% "
            f"skipped)")
        if end_rec and "barriers" in end_rec:
            say(f"   all nodes incl. transfer/fill: "
                f"emitted={end_rec['barriers']} "
                f"skipped={end_rec['barriers_skipped']}")

    if markers and has_gpu:
        by_phase = {}
        for d in dispatches:
            by_phase.setdefault(d["phase"], []).append(d)
        dur_by_id = {id(d): dur for dur, d in kernels_ns}
        say("")
        say("== per host-marker window (a dispatch sits in its submission's")
        say("   window; records flush late at joins; windows are NOT")
        say("   semantic phases - an async pipeline can submit the next")
        say("   decode step before the first token yields, so boundary")
        say("   work lands in the earlier window)")
        for ph in sorted(by_phase, key=lambda p: (p.startswith("unknown"), p)):
            ds = by_phase[ph]
            dur = sum(dur_by_id.get(id(d), 0.0) for d in ds)
            joins_ph = [j for j in joins
                        if (phase_of_host(j["t"]) or UNKNOWN_OUTSIDE) == ph]
            waits_ph = [j["wait"] for j in joins_ph if "wait" in j]
            say(f"   {ph}: dispatches={len(ds)} gpu_busy={fmt_ns(dur)} "
                f"joins={len(joins_ph)} join_wait_total="
                f"{fmt_ns(sum(waits_ph)) if waits_ph else 'not measured'}")
        n_tok = sum(1 for m in markers if m["p"] == "tok")
        decode_ds = len(by_phase.get("decode", []))
        decode_subs = [s for s in submits
                       if phase_of_host(s["t"]) == "decode"]
        if n_tok >= 2:
            # Inter-token intervals, not yields: the first decode
            # submission can land inside the prefill window (async
            # pipeline), so the decode window covers n_tok - 1 steps.
            n_int = n_tok - 1
            say(f"   dispatches/decode-interval: {decode_ds / n_int:.1f} "
                f"({decode_ds} over {n_int} inter-token intervals; the "
                f"first decode submit may sit in the prefill window)")
            say(f"   submissions/decode-interval: "
                f"{len(decode_subs) / n_int:.1f} "
                f"({len(decode_subs)} over {n_int} intervals)")
            decode_waits = [j["wait"] for j in joins
                            if "wait" in j and phase_of_host(j["t"]) == "decode"]
            say(f"   join wait per decode-interval: "
                f"{fmt_ns(sum(decode_waits) / n_int) if decode_waits else 'not measured'}")
            if disp_bar:
                db = sum(d["bar"] for d in by_phase.get("decode", [])
                         if "bar" in d)
                say(f"   dispatch barriers/decode-interval: {db / n_int:.1f} "
                    f"({db} emitted over {n_int} intervals)")

    print("\n".join(out))


if __name__ == "__main__":
    main()
