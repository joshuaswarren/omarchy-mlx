#!/usr/bin/env python3
"""chat_model_bench's checkpoint resume used to die with a raw KeyError
('turns') when a --out file carried a matching header but no turns key - a
hand-trimmed receipt artifact - because the compatibility reset only fires
on a header mismatch. A turns value that is not a list of objects would
crash the page_cache scan with AttributeError. Resume must normalize the
skeleton and refuse malformed checkpoints by name."""
import importlib.util
import json
import pathlib
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "chat_model_bench", HERE / "bench" / "chat_model_bench.py")
cmb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmb)

HEADER = {"model_id": "org/model", "revision": "abc123",
          "harness_version": cmb.HARNESS_VERSION, "label": "probe"}
TURNS = [{"boot_id": "b", "load_s": 1.5}]


class ResumeState(unittest.TestCase):
    def state_file(self, body):
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(body, tmp)
        tmp.close()
        return pathlib.Path(tmp.name)

    def test_a_missing_file_starts_fresh(self):
        with tempfile.TemporaryDirectory() as td:
            state = cmb.load_state(pathlib.Path(td) / "absent.json",
                                   "org/model", "abc123", "probe")
        self.assertEqual(state["turns"], [])
        self.assertEqual(state["model_id"], "org/model")

    def test_a_matching_header_with_turns_resumes(self):
        p = self.state_file({**HEADER, "turns": TURNS})
        try:
            state = cmb.load_state(p, "org/model", "abc123", "probe")
        finally:
            p.unlink()
        self.assertEqual(state["turns"], TURNS)

    def test_a_matching_header_without_turns_is_normalized(self):
        p = self.state_file(dict(HEADER))  # nothing to lose: empty list
        try:
            state = cmb.load_state(p, "org/model", "abc123", "probe")
        finally:
            p.unlink()
        self.assertEqual(state["turns"], [])

    def test_a_mismatched_header_resets(self):
        p = self.state_file({**HEADER, "revision": "other", "turns": TURNS})
        try:
            state = cmb.load_state(p, "org/model", "abc123", "probe")
        finally:
            p.unlink()
        self.assertEqual(state["turns"], [])

    def test_a_turns_object_is_refused_by_name(self):
        p = self.state_file({**HEADER, "turns": {"oops": True}})
        try:
            with self.assertRaises(SystemExit) as ctx:
                cmb.load_state(p, "org/model", "abc123", "probe")
        finally:
            p.unlink()
        self.assertIn("refusing to resume a hand-edited checkpoint",
                      str(ctx.exception))

    def test_a_turns_list_with_a_non_object_is_refused(self):
        p = self.state_file({**HEADER, "turns": [TURNS[0], "oops"]})
        try:
            with self.assertRaises(SystemExit):
                cmb.load_state(p, "org/model", "abc123", "probe")
        finally:
            p.unlink()

    def test_a_null_turns_resumes_empty(self):
        p = self.state_file({**HEADER, "turns": None})
        try:
            state = cmb.load_state(p, "org/model", "abc123", "probe")
        finally:
            p.unlink()
        self.assertEqual(state["turns"], [])

    def test_a_top_level_list_is_refused(self):
        p = self.state_file([{"turns": []}])
        try:
            with self.assertRaises(SystemExit) as ctx:
                cmb.load_state(p, "org/model", "abc123", "probe")
        finally:
            p.unlink()
        self.assertIn("must be a JSON object", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
