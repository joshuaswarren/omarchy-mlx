"""Behavior pin for scripts/kv_state_views.window_counters stage attribution,
written before swapping the per-event linear mark scan for a stable sort plus
bisect. stage_of must attribute each dispatch to the LAST mark (in file order
for equal timestamps) whose time is <= the event time, None before any mark,
and the pin holds for arbitrary input order."""
import json

from scripts.kv_state_views import window_counters

KERNELS = ["k_a", "k_b"]


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _ev(sub, enum, n=1):
    return {"k": "d", "s": sub, "e": enum, "n": n}


def test_events_span_marks_attribute_to_latest(tmp_path):
    marks = [{"t": 100, "p": "s1"}, {"t": 200, "p": "s2"}, {"t": 300, "p": "s3"}]
    # sub timestamps 50/150/250/350 fall in None/s1/s2/s3 respectively
    subs = [{"k": "s", "s": 1, "t": 50}, {"k": "s", "s": 2, "t": 150},
            {"k": "s", "s": 3, "t": 250}, {"k": "s", "s": 4, "t": 350}]
    events = [_ev(1, 0), _ev(2, 1), _ev(3, 0), _ev(4, 1)]
    prof = tmp_path / "p.jsonl"
    _write(tmp_path / "m.jsonl", marks)
    _write(prof, subs + events)
    per, total, unresolved = window_counters(prof, tmp_path / "m.jsonl",
                                             KERNELS)
    assert total == 4 and unresolved == 0
    assert per[None] == {"k_a/n=1": 1}
    assert per["s1"] == {"k_b/n=1": 1}
    assert per["s2"] == {"k_a/n=1": 1}
    assert per["s3"] == {"k_b/n=1": 1}


def test_event_before_any_mark_lands_in_none_bucket(tmp_path):
    marks = [{"t": 100, "p": "s1"}]
    events = [_ev(1, 0)]
    subs = [{"k": "s", "s": 1, "t": 50}]
    prof = tmp_path / "p.jsonl"
    _write(prof, subs + events)
    _write(tmp_path / "m.jsonl", marks)
    per, total, _ = window_counters(prof, tmp_path / "m.jsonl", KERNELS)
    assert total == 1
    assert per[None] == {"k_a/n=1": 1}


def test_event_exactly_at_mark_time_takes_that_mark(tmp_path):
    marks = [{"t": 100, "p": "early"}, {"t": 200, "p": "late"}]
    subs = [{"k": "s", "s": 1, "t": 200}]
    prof = tmp_path / "p.jsonl"
    _write(prof, subs + [_ev(1, 0)])
    _write(tmp_path / "m.jsonl", marks)
    per, total, _ = window_counters(prof, tmp_path / "m.jsonl", KERNELS)
    assert total == 1 and per["late"] == {"k_a/n=1": 1}


def test_equal_timestamp_marks_keep_file_order(tmp_path):
    # two marks share t=150: the later one in file order must win
    marks = [{"t": 150, "p": "first"}, {"t": 150, "p": "second"},
             {"t": 300, "p": "s3"}]
    subs = [{"k": "s", "s": 1, "t": 200}]
    prof = tmp_path / "p.jsonl"
    _write(prof, subs + [_ev(1, 0)])
    _write(tmp_path / "m.jsonl", marks)
    per, total, _ = window_counters(prof, tmp_path / "m.jsonl", KERNELS)
    assert total == 1 and per["second"] == {"k_a/n=1": 1}


def test_unsorted_marks_file_still_attributes_by_file_order(tmp_path):
    # marks arrive out of time order: time only gates INCLUSION (t <= event);
    # among the included marks the LAST one in file order wins, so an event
    # past every mark takes the final file entry, not the latest timestamp
    marks = [{"t": 300, "p": "s3"}, {"t": 100, "p": "s1"},
             {"t": 200, "p": "s2a"}, {"t": 200, "p": "s2b"}]
    subs = [{"k": "s", "s": 1, "t": 50}, {"k": "s", "s": 2, "t": 150},
            {"k": "s", "s": 3, "t": 250}, {"k": "s", "s": 4, "t": 400}]
    prof = tmp_path / "p.jsonl"
    _write(prof, subs + [_ev(1, 0), _ev(2, 1), _ev(3, 0), _ev(4, 1)])
    _write(tmp_path / "m.jsonl", marks)
    per, total, _ = window_counters(prof, tmp_path / "m.jsonl", KERNELS)
    assert total == 4
    assert per[None] == {"k_a/n=1": 1}
    assert per["s1"] == {"k_b/n=1": 1}
    assert per["s2b"] == {"k_a/n=1": 1, "k_b/n=1": 1}  # t=250 and t=400
    assert "s3" not in per or not per["s3"]
