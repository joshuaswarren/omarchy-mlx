"""Bounded-I/O, single-pass, JSONL validation, and CLI tests for scripts/chain_census.py."""

import builtins
import contextlib
import errno
import importlib.util
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
COMPUTE_H = REPO_ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "compute.h"


def _load_chain_census():
    path = SCRIPTS_DIR / "chain_census.py"
    spec = importlib.util.spec_from_file_location("chain_census", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


chain_census = _load_chain_census()

SAMPLE_HEADER = (
    "enum class ComputeKernel : uint16_t {\n"
    "  ElementwiseF32,\n"
    "  CastF32F16, // trailing comment\n"
    "  // comment with }\n"
    "  CopyGeneralF16,\n"
    "  MatmulF16,\n"
    "  Count,\n"
    "};\n"
)


@contextlib.contextmanager
def forbid_unbounded_io():
    """Fail on any builtins.open or Path.read_* call during execution."""
    def _deny(name):
        def _boom(*_args, **_kwargs):
            raise AssertionError(f"forbidden unbounded I/O call: {name}")
        return _boom

    with (
        mock.patch.object(builtins, "open", side_effect=_deny("builtins.open")),
        mock.patch.object(Path, "open", side_effect=_deny("Path.open")),
        mock.patch.object(Path, "read_text", side_effect=_deny("Path.read_text")),
        mock.patch.object(Path, "read_bytes", side_effect=_deny("Path.read_bytes")),
    ):
        yield


def run_cli(argv):
    out = io.StringIO()
    err = io.StringIO()
    rc = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            chain_census.main(argv)
        except SystemExit as exc:
            rc = exc.code if isinstance(exc.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def write_valid_fixture(self):
        header = self.root / "compute.h"
        header.write_text(SAMPLE_HEADER, encoding="utf-8")

        # Include out-of-order submission timestamps, blank lines, tape & eager,
        # linked elementwise chain (len 3) and broken chains (mismatched n,
        # non-elementwise break), plus out-of-range positive enum id (e=99).
        profile_rows = [
            json.dumps({"k": "meta", "device": "test-gpu"}),
            "",
            # Sub 2 arrives earlier in file than sub 1, but has later timestamp (2000 > 1000).
            json.dumps({
                "k": "d", "s": 2, "e": 0, "op": 1, "n": 64, "tp": 1,
                "b": [[10, 0, 64], [11, 0, 64], [12, 0, 64]],
            }),
            json.dumps({
                "k": "d", "s": 2, "e": 1, "op": 2, "n": 64, "tp": 1,
                "b": [[12, 0, 64], [13, 0, 64], [14, 0, 64]],
            }),
            json.dumps({
                "k": "d", "s": 2, "e": 2, "op": 3, "n": 64, "tp": 0,
                "b": [[99, 0, 64], [14, 0, 64], [15, 0, 64]],
            }),
            # Mismatched count breaks chain.
            json.dumps({
                "k": "d", "s": 2, "e": 0, "op": 4, "n": 128, "tp": 0,
                "b": [[15, 0, 128], [16, 0, 128], [17, 0, 128]],
            }),
            # Non-elementwise MatmulF16 in token 0 (sub 1 @ t=1000).
            json.dumps({
                "k": "d", "s": 1, "e": 3, "op": 0, "n": 32, "tp": 1,
                "b": [[1, 0, 32], [2, 0, 32], [3, 0, 32]],
            }),
            # Unknown positive enum id e=99 in token 0 (renders as K99).
            json.dumps({
                "k": "d", "s": 1, "e": 99, "op": 5, "n": 16,
            }),
            # Submission timestamps emitted AFTER their dispatches.
            json.dumps({"k": "s", "s": 1, "t": 1000}),
            json.dumps({"k": "s", "s": 2, "t": 2000}),
            "   ",
            json.dumps({"k": "end", "t": 3500}),
        ]
        profile = self.root / "profile.jsonl"
        profile.write_text("\n".join(profile_rows) + "\n", encoding="utf-8")

        marker_rows = [
            "",
            json.dumps({"t": 500, "p": "load_start"}),
            json.dumps({"t": 900, "p": "decode_start"}),
            json.dumps({"t": 1500, "p": "tok"}),
            json.dumps({"t": 3000, "p": "decode_done"}),
            "  \t ",
        ]
        markers = self.root / "markers.jsonl"
        markers.write_text("\n".join(marker_rows) + "\n", encoding="utf-8")
        return profile, header, markers


class BoundedReaderTests(TempDirCase):
    def test_open_flags_include_nonblock_cloexec_nofollow_noctty(self):
        p = self.root / "ok.txt"
        p.write_text("alpha\n", encoding="utf-8")
        seen_flags = []
        real_open = os.open

        def spy_open(path, flags, *args, **kwargs):
            seen_flags.append(flags)
            return real_open(path, flags, *args, **kwargs)

        with mock.patch.object(chain_census.os, "open", side_effect=spy_open):
            with chain_census._open_regular_lines(p, max_bytes=64) as it:
                self.assertEqual(list(it), [(1, "alpha")])

        self.assertEqual(len(seen_flags), 1)
        flags = seen_flags[0]
        for attr in ("O_NONBLOCK", "O_CLOEXEC", "O_NOFOLLOW", "O_NOCTTY"):
            bit = getattr(os, attr, 0)
            if bit:
                self.assertTrue(flags & bit, f"missing {attr}")

    def test_universal_newlines_across_chunk_sizes(self):
        p = self.root / "mixed.txt"
        raw = b"one\ntwo\r\nthree\rfour\r\n\nfive"
        p.write_bytes(raw)
        expected = [(1, "one"), (2, "two"), (3, "three"), (4, "four"), (5, ""), (6, "five")]
        for chunk_size in (1, 2, 3, 5, 7, 16, 64):
            with self.subTest(chunk_size=chunk_size):
                with mock.patch.object(chain_census, "_READ_CHUNK", chunk_size):
                    with chain_census._open_regular_lines(p, max_bytes=len(raw), max_line_bytes=5) as it:
                        self.assertEqual(list(it), expected)

    def test_empty_file_and_exact_limits(self):
        empty = self.root / "empty.txt"
        empty.write_bytes(b"")
        with chain_census._open_regular_lines(empty, max_bytes=0, max_line_bytes=0) as it:
            self.assertEqual(list(it), [])

        exact = self.root / "exact.txt"
        exact.write_bytes(b"12345\n")
        with chain_census._open_regular_lines(exact, max_bytes=6, max_line_bytes=5) as it:
            self.assertEqual(list(it), [(1, "12345")])

        crlf = self.root / "crlf.txt"
        crlf.write_bytes(b"\r\n")
        with mock.patch.object(chain_census, "_READ_CHUNK", 1):
            with chain_census._open_regular_lines(crlf, max_bytes=2, max_line_bytes=0) as it:
                self.assertEqual(list(it), [(1, "")])

    def test_oversize_st_size_rejected_before_any_read(self):
        sparse = self.root / "sparse.jsonl"
        with open(sparse, "wb") as fh:
            fh.truncate(chain_census.MAX_PROFILE_BYTES + 1)
        with mock.patch.object(chain_census.os, "read", side_effect=AssertionError("read called")):
            with self.assertRaisesRegex(ValueError, f"file exceeds {chain_census.MAX_PROFILE_BYTES} bytes"):
                with chain_census._open_regular_lines(sparse, max_bytes=chain_census.MAX_PROFILE_BYTES) as it:
                    list(it)

    def test_oversize_streaming_when_st_size_understated(self):
        p = self.root / "grow.txt"
        p.write_bytes(b"1234567890")
        real_fstat = os.fstat

        def zero_size(fd):
            st = real_fstat(fd)
            return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
                                   st.st_uid, st.st_gid, 0, st.st_atime, st.st_mtime, st.st_ctime))

        with mock.patch.object(chain_census.os, "fstat", side_effect=zero_size):
            with self.assertRaisesRegex(ValueError, "file exceeds 5 bytes"):
                with chain_census._open_regular_lines(p, max_bytes=5) as it:
                    list(it)

    def test_oversize_line_rejected_with_and_without_newline(self):
        with_nl = self.root / "long_nl.txt"
        with_nl.write_bytes(b"ok\n123456\n")
        with mock.patch.object(chain_census, "_READ_CHUNK", 4):
            with self.assertRaisesRegex(ValueError, r":2 line exceeds 5 bytes"):
                with chain_census._open_regular_lines(with_nl, max_bytes=64, max_line_bytes=5) as it:
                    list(it)

        no_nl = self.root / "long_nonl.txt"
        no_nl.write_bytes(b"123456")
        with mock.patch.object(chain_census, "_READ_CHUNK", 3):
            with self.assertRaisesRegex(ValueError, r":1 line exceeds 5 bytes"):
                with chain_census._open_regular_lines(no_nl, max_bytes=64, max_line_bytes=5) as it:
                    list(it)

    def test_refuses_symlinks_fifos_dirs_invalid_paths_and_bad_utf8(self):
        target = self.root / "target.txt"
        target.write_text("hi\n", encoding="utf-8")
        sym = self.root / "sym.txt"
        os.symlink(target, sym)
        dangling = self.root / "dangling.txt"
        os.symlink(self.root / "does_not_exist", dangling)
        fifo = self.root / "pipe"
        os.mkfifo(fifo)

        for p in (sym, dangling):
            with self.assertRaisesRegex(ValueError, "refusing symlink:"):
                with chain_census._open_regular_lines(p, max_bytes=64) as it:
                    list(it)

        for p in (fifo, self.root, Path("/dev/null")):
            with self.assertRaisesRegex(ValueError, "refusing non-regular file:"):
                with chain_census._open_regular_lines(p, max_bytes=64) as it:
                    list(it)

        for bad_path in ("", "bad\x00path", None, 123):
            with self.assertRaisesRegex(ValueError, "invalid input path:"):
                with chain_census._open_regular_lines(bad_path, max_bytes=64) as it:
                    list(it)

        with self.assertRaisesRegex(ValueError, "max_bytes must be non-negative"):
            with chain_census._open_regular_lines(target, max_bytes=-1) as it:
                list(it)

        with self.assertRaisesRegex(ValueError, "max_line_bytes must be non-negative"):
            with chain_census._open_regular_lines(target, max_bytes=64, max_line_bytes=-1) as it:
                list(it)

        bad_utf8 = self.root / "bad_utf8.txt"
        bad_utf8.write_bytes(b"ok\n\xff\xfe\n")
        with self.assertRaisesRegex(ValueError, r":2 is not valid UTF-8"):
            with chain_census._open_regular_lines(bad_utf8, max_bytes=64) as it:
                list(it)

    def test_fd_closed_on_early_break_errors_and_post_close_refusal(self):
        p = self.root / "lines.txt"
        p.write_text("a\nb\nc\n", encoding="utf-8")
        unterm = self.root / "unterm.txt"
        unterm.write_bytes(b"only_line")
        opened, closed = [], []
        real_open = os.open
        real_close = os.close

        def track_open(*args, **kwargs):
            fd = real_open(*args, **kwargs)
            opened.append(fd)
            return fd

        def track_close(fd):
            closed.append(fd)
            return real_close(fd)

        with (
            mock.patch.object(chain_census.os, "open", side_effect=track_open),
            mock.patch.object(chain_census.os, "close", side_effect=track_close),
        ):
            with chain_census._open_regular_lines(p, max_bytes=64) as it:
                first = next(it)
                self.assertEqual(first, (1, "a"))
                escaped = it
            with self.assertRaisesRegex(ValueError, "reader closed:"):
                next(escaped)

            with chain_census._open_regular_lines(unterm, max_bytes=64) as it:
                only = next(it)
                self.assertEqual(only, (1, "only_line"))
                escaped_unterm = it
            with self.assertRaisesRegex(ValueError, "reader closed:"):
                next(escaped_unterm)

            with self.assertRaisesRegex(ValueError, "refusing non-regular file:"):
                with chain_census._open_regular_lines(self.root, max_bytes=64) as it:
                    list(it)

            with mock.patch.object(
                chain_census.os, "read", side_effect=OSError(errno.EIO, "read err")
            ):
                with self.assertRaisesRegex(OSError, "cannot read"):
                    with chain_census._open_regular_lines(p, max_bytes=64) as it:
                        list(it)

        self.assertEqual(len(opened), 4)
        self.assertEqual(opened, closed)


class JsonAndSchemaTests(TempDirCase):
    def test_json_depth_and_constants(self):
        # Exact depth MAX_JSON_DEPTH with extra sibling containers so total
        # brace count exceeds MAX_JSON_DEPTH (exercises the scanner past the
        # count fast path).
        ok = {"siblings": [{}, {}, {}]}
        cur = ok
        for _ in range(chain_census.MAX_JSON_DEPTH - 1):
            cur["a"] = {}
            cur = cur["a"]
        self.assertIsInstance(
            chain_census._parse_json_object(json.dumps(ok), "profile", "p", 1), dict
        )

        too_deep = {}
        cur = too_deep
        for _ in range(chain_census.MAX_JSON_DEPTH):
            cur["a"] = {}
            cur = cur["a"]
        with self.assertRaisesRegex(ValueError, "nests deeper than 32 levels"):
            chain_census._parse_json_object(json.dumps(too_deep), "profile", "p", 1)

        # Escaped quotes and backslashes inside strings do not confuse depth scan.
        escaped_quote_deep = '{"a": "\\"' + ("[" * 35) + '", "b": 1}'
        self.assertEqual(
            chain_census._parse_json_object(escaped_quote_deep, "profile", "p", 1)["b"], 1
        )
        after_escaped_bs = '{"a": "\\\\", "b": ' + ("[" * 33) + ("]" * 33) + "}"
        with self.assertRaisesRegex(ValueError, "nests deeper than 32 levels"):
            chain_census._parse_json_object(after_escaped_bs, "profile", "p", 2)

        # Very deep payload fails in linear depth scan before json.loads RecursionError.
        deep_200k = "[" * 200_000 + "]" * 200_000
        with mock.patch.object(
            chain_census.json, "loads", side_effect=AssertionError("json.loads called")
        ):
            with self.assertRaisesRegex(ValueError, "nests deeper than 32 levels"):
                chain_census._parse_json_object(deep_200k, "profile", "p", 3)

        with self.assertRaisesRegex(ValueError, "max_depth must be non-negative"):
            chain_census._parse_json_object("{}", "profile", "p", 1, max_depth=-1)

        for bad_const in (
            '{"k": "meta", "x": NaN}',
            '{"k": "meta", "x": Infinity}',
            '{"k": "meta", "x": -Infinity}',
        ):
            with self.assertRaisesRegex(ValueError, "invalid JSON constant"):
                chain_census._parse_json_object(bad_const, "profile", "p", 4)

    def test_load_profile_single_pass_ordering_and_validation(self):
        profile = self.root / "ordering.jsonl"
        rows = [
            "",
            # Dispatches for sub 2 (t=200), sub 1 (t=100), sub 3 (missing -> t=0),
            # and duplicate sub 2 timestamp where last one (t=50) must win!
            json.dumps({"k": "d", "s": 2, "e": 0, "op": 1, "n": 4}),
            json.dumps({"k": "d", "s": 1, "e": 1, "op": 2, "n": 4}),
            json.dumps({"k": "d", "s": 3, "e": 2, "op": 3, "n": 4}),
            json.dumps({"k": "d", "s": 2, "e": 0, "op": 4, "n": 4}),
            json.dumps({"k": "s", "s": 2, "t": 200}),
            json.dumps({"k": "s", "s": 1, "t": 100}),
            json.dumps({"k": "s", "s": 2, "t": 50}),
        ]
        profile.write_text("\n".join(rows) + "\n", encoding="utf-8")

        open_calls = 0
        real_open = os.open

        def spy_open(path, flags, *args, **kwargs):
            nonlocal open_calls
            open_calls += 1
            return real_open(path, flags, *args, **kwargs)

        with (
            forbid_unbounded_io(),
            mock.patch.object(chain_census.os, "open", side_effect=spy_open),
        ):
            sub_t, events = chain_census.load_profile(profile)

        self.assertEqual(open_calls, 1)
        self.assertEqual(sub_t, {2: 50, 1: 100})
        # Expected order: sub 3 (t=0), sub 2 op=1 (t=50), sub 2 op=4 (t=50), sub 1 (t=100).
        self.assertEqual([(e.s, e.op) for e in events], [(3, 3), (2, 1), (2, 4), (1, 2)])

        bad_cases = [
            ("{", "is not valid JSON"),
            ("[1, 2, 3]", "must be a JSON object, got list"),
            ('{"s": 1, "t": 100}', "missing required field 'k'"),
            ('{"k": null}', "field 'k' must be a string, got NoneType"),
            ('{"k": 1}', "field 'k' must be a string, got int"),
            ('{"k": "s", "t": 100}', "missing required field 's'"),
            ('{"k": "s", "s": 1}', "missing required field 't'"),
            ('{"k": "s", "s": true, "t": 100}', "field 's' must be an integer, got bool"),
            ('{"k": "s", "s": 1, "t": 1.5}', "field 't' must be an integer, got float"),
            ('{"k": "d", "e": 0, "op": 0, "n": 1}', "missing required field 's'"),
            ('{"k": "d", "s": 1, "op": 0, "n": 1}', "missing required field 'e'"),
            ('{"k": "d", "s": 1, "e": -1, "op": 0, "n": 1}', "field 'e' must be non-negative, got -1"),
            ('{"k": "d", "s": 1, "e": -999, "op": 0, "n": 1}', "field 'e' must be non-negative, got -999"),
            ('{"k": "d", "s": 1, "e": true, "op": 0, "n": 1}', "field 'e' must be an integer, got bool"),
            ('{"k": "d", "s": 1, "e": 0, "n": 1}', "missing required field 'op'"),
            ('{"k": "d", "s": 1, "e": 0, "op": -1, "n": 1}', "field 'op' must be non-negative, got -1"),
            ('{"k": "d", "s": 1, "e": 0, "op": "0", "n": 1}', "field 'op' must be an integer, got str"),
            ('{"k": "d", "s": 1, "e": 0, "op": 0}', "missing required field 'n'"),
            ('{"k": "d", "s": 1, "e": 0, "op": 0, "n": -2}', "field 'n' must be non-negative, got -2"),
            ('{"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "tp": true}', "field 'tp' must be an integer, got bool"),
            ('{"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "tp": -1}', "field 'tp' must be non-negative, got -1"),
            ('{"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "tp": 2}', "field 'tp' must be 0 or 1, got 2"),
            ('{"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "b": "bad"}', "field 'b' must be a list, got str"),
            ('{"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "b": null}', "field 'b' must be a list, got NoneType"),
            ('{"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "b": [1, 2, 3]}', "field 'b' entries must be 3-element lists"),
            ('{"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "b": [[true, 0, 64]]}', "field 'b' entries must be 3-element lists"),
            ('{"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "b": [[1, 0]]}', "field 'b' entries must be 3-element lists"),
            ('{"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "b": [[1, -1, 64]]}', "field 'b' entries must be 3-element lists"),
            ('{"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "b": [["x", 0, 64]]}', "field 'b' entries must be 3-element lists"),
            ('{"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "b": [[1, 0, 4], [2, 0, 4], [3, 0, 4], [null, 0, 4]]}', "field 'b' entries must be 3-element lists"),
            ('{"k": "meta", "x": NaN}', "invalid JSON constant 'NaN'"),
        ]
        for idx, (row, expected) in enumerate(bad_cases):
            with self.subTest(row=row):
                p = self.root / f"bad_prof_{idx}.jsonl"
                # Put a blank line first to verify line number is reported as line 2.
                p.write_text("\n" + row + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, rf":2 .*{expected}"):
                    chain_census.load_profile(p)

    def test_load_markers_validation_and_bounds(self):
        _profile, _header, markers = self.write_valid_fixture()
        with forbid_unbounded_io():
            bounds = chain_census.load_markers(markers)
        self.assertEqual(bounds, [(0, 900, 1500), (1, 1500, None)])

        # Without decode_start, tok markers start at index 1.
        tok_only = self.root / "tok_only.jsonl"
        tok_only.write_text('{"t": 100, "p": "tok"}\n{"t": 200, "p": "tok"}\n', encoding="utf-8")
        self.assertEqual(chain_census.load_markers(tok_only), [(1, 100, 200), (2, 200, None)])

        bad_cases = [
            ('{"t": 1000}', "missing required field 'p'"),
            ('{"p": 1, "t": 1000}', "field 'p' must be a string, got int"),
            ('{"p": "decode_start"}', "missing required field 't'"),
            ('{"p": "decode_start", "t": true}', "field 't' must be an integer, got bool"),
            ('{"p": "tok", "t": 12.5}', "field 't' must be an integer, got float"),
            ('{"p": "decode_done", "t": "bad"}', "field 't' must be an integer, got str"),
            ('{"p": "load_start", "t": Infinity}', "invalid JSON constant 'Infinity'"),
            ("[1, 2]", "must be a JSON object, got list"),
        ]
        for idx, (row, expected) in enumerate(bad_cases):
            with self.subTest(row=row):
                p = self.root / f"bad_mark_{idx}.jsonl"
                p.write_text("\n" + row + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, rf":2 .*{expected}"):
                    chain_census.load_markers(p)

    def test_kernel_names_bytes_path_and_repo_header(self):
        if COMPUTE_H.exists():
            with forbid_unbounded_io():
                names = chain_census.kernel_names(COMPUTE_H)
                names_bytes = chain_census.kernel_names(os.fsencode(COMPUTE_H))
            self.assertGreater(len(names), 10)
            self.assertEqual(names, names_bytes)
            with self.assertRaisesRegex(ValueError, "file exceeds 16 bytes"):
                chain_census.kernel_names(COMPUTE_H, max_bytes=16)

        cr_header = self.root / "cr_compute.h"
        cr_header.write_bytes(SAMPLE_HEADER.replace("\n", "\r").encode("utf-8"))
        self.assertEqual(
            chain_census.kernel_names(cr_header),
            ["ElementwiseF32", "CastF32F16", "CopyGeneralF16", "MatmulF16"],
        )
        # Trailing invalid UTF-8 or oversize line after the closing brace must
        # still be rejected rather than skipped via early break.
        trailing_bad = self.root / "trailing_bad_utf8.h"
        trailing_bad.write_bytes(SAMPLE_HEADER.encode("utf-8") + b"// \xff\xfe\n")
        with self.assertRaisesRegex(ValueError, "is not valid UTF-8"):
            chain_census.kernel_names(trailing_bad)

        trailing_long = self.root / "trailing_long.h"
        trailing_long.write_text(SAMPLE_HEADER + ("x" * 200) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "line exceeds 100 bytes"):
            chain_census.kernel_names(trailing_long, max_line_bytes=100)

        # A second ComputeKernel mention after the closing brace is ignored.
        dup_header = self.root / "dup_compute.h"
        dup_header.write_text(
            SAMPLE_HEADER + "enum class ComputeKernel {\n  ExtraKernel,\n};\n",
            encoding="utf-8",
        )
        self.assertEqual(
            chain_census.kernel_names(dup_header),
            ["ElementwiseF32", "CastF32F16", "CopyGeneralF16", "MatmulF16"],
        )

        self.assertEqual(chain_census._kernel_name(["A", "B"], 0), "A")
        self.assertEqual(chain_census._kernel_name(["A", "B"], 2), "K2")
        self.assertEqual(chain_census._kernel_name(["A", "B"], -1), "K-1")
        self.assertEqual(chain_census._kernel_name(["A", "B"], -999), "K-999")


class CliTests(TempDirCase):
    def test_detail_tokens_validation_at_parse_time(self):
        self.assertEqual(chain_census._non_negative_int(0), 0)
        self.assertEqual(chain_census._non_negative_int("3"), 3)
        for bad in (True, False, -1, -5, 1.5, "abc", "-1", "true", ""):
            with self.subTest(bad=bad):
                with self.assertRaises(chain_census.argparse.ArgumentTypeError):
                    chain_census._non_negative_int(bad)

        fifo = self.root / "fifo"
        os.mkfifo(fifo)
        # Invalid --detail-tokens must fail at CLI parse time before opening any file.
        for bad_arg in ("-1", "abc", "1.5", "true"):
            with self.subTest(bad_arg=bad_arg):
                rc, _out, err = run_cli([
                    str(fifo), "--compute-h", str(fifo), "--detail-tokens", bad_arg
                ])
                self.assertEqual(rc, 2)
                self.assertIn("--detail-tokens", err)

    def test_end_to_end_chain_census_output_and_detail_tokens_zero(self):
        profile, header, markers = self.write_valid_fixture()
        with forbid_unbounded_io():
            rc, out, err = run_cli([
                str(profile), "--compute-h", str(header), "--markers", str(markers),
            ])
        self.assertEqual(rc, 0, err)
        self.assertEqual(err, "")
        expected = (
            "dispatch events parsed: 6\n"
            "decode tokens: 2\n"
            "dispatches/token: min=2 median=4 max=4\n"
            "tape-path dispatches/token: min=1 median=2 max=2\n"
            "\n"
            "== whole-run by kernel ==\n"
            "  ElementwiseF32                     2   33.3%\n"
            "  MatmulF16                          1   16.7%\n"
            "  K99                                1   16.7%\n"
            "  CastF32F16                         1   16.7%\n"
            "  CopyGeneralF16                     1   16.7%\n"
            "\n"
            "== whole-run TAPE-path by kernel ==\n"
            "  MatmulF16                          1   16.7%\n"
            "  ElementwiseF32                     1   16.7%\n"
            "  CastF32F16                         1   16.7%\n"
            "\n"
            "== median decode token: kernel composition ==\n"
            "(token 1: 4 dispatches, 2 tape-path)\n"
            "\n"
            "-- all paths --\n"
            "  ElementwiseF32                     2   50.0%\n"
            "  CastF32F16                         1   25.0%\n"
            "  CopyGeneralF16                     1   25.0%\n"
            "\n"
            "-- tape path --\n"
            "  ElementwiseF32                     1   25.0%\n"
            "  CastF32F16                         1   25.0%\n"
            "\n"
            "== chain census, decode tokens, all paths ==\n"
            "chains>=2: 1, dispatches inside chains: 3\n"
            "  len= 3: count=    1 dispatches=    3\n"
            "  x   1 ElementwiseF32/op1+CastF32F16/op2+CopyGeneralF16/op3\n"
            "\n"
            "== token 0 dispatch sequence ==\n"
            "  T MatmulF16                op=  0 n=    32\n"
            "  e K99                      op=  5 n=    16\n"
            "\n"
            "== token 1 dispatch sequence ==\n"
            "  T ElementwiseF32           op=  1 n=    64\n"
            "  T CastF32F16               op=  2 n=    64\n"
            "  e CopyGeneralF16           op=  3 n=    64\n"
            "  e ElementwiseF32           op=  4 n=   128\n"
        )
        self.assertEqual(out, expected)

        # --detail-tokens 0 omits dispatch sequence dumps.
        rc0, out0, err0 = run_cli([
            str(profile), "--compute-h", str(header),
            "--markers", str(markers), "--detail-tokens", "0",
        ])
        self.assertEqual(rc0, 0, err0)
        self.assertEqual(
            out0, expected.split("\n== token 0 dispatch sequence ==")[0]
        )

        # Running without --markers still prints whole-run counts cleanly.
        rc_nm, out_nm, err_nm = run_cli([str(profile), "--compute-h", str(header)])
        self.assertEqual(rc_nm, 0, err_nm)
        self.assertIn("dispatch events parsed: 6\n", out_nm)
        self.assertIn("decode tokens: 0\n", out_nm)

    def test_cli_failures_exit_cleanly_without_tracebacks(self):
        profile, header, markers = self.write_valid_fixture()
        fifo = self.root / "fifo"
        os.mkfifo(fifo)
        sym = self.root / "sym"
        os.symlink(profile, sym)
        empty_header = self.root / "empty.h"
        empty_header.write_text("// no enum here\n", encoding="utf-8")

        cases = [
            ([str(fifo), "--compute-h", str(header)], "refusing non-regular file:"),
            ([str(profile), "--compute-h", str(fifo)], "refusing non-regular file:"),
            ([str(profile), "--compute-h", str(header), "--markers", str(fifo)], "refusing non-regular file:"),
            ([str(profile), "--compute-h", str(header), "--markers", ""], "invalid input path:"),
            ([str(sym), "--compute-h", str(header)], "refusing symlink:"),
            ([str(self.root), "--compute-h", str(header)], "refusing non-regular file:"),
            ([str(self.root / "missing.jsonl"), "--compute-h", str(header)], "cannot read"),
            ([str(profile), "--compute-h", str(empty_header)], "no kernel names parsed"),
        ]
        for argv, expected in cases:
            with self.subTest(argv=argv):
                rc, _out, err = run_cli(argv)
                self.assertEqual(rc, 1)
                self.assertTrue(err.startswith("chain_census: "), err)
                self.assertIn(expected, err)
                self.assertNotIn("Traceback", err)
                self.assertEqual(len(err.splitlines()), 1)

        # Unreadable file (skip if running as root).
        if hasattr(os, "geteuid") and os.geteuid() != 0:
            unreadable = self.root / "chmod000.jsonl"
            unreadable.write_text('{"k":"s","s":1,"t":1}\n', encoding="utf-8")
            unreadable.chmod(0)
            try:
                rc, _out, err = run_cli([str(unreadable), "--compute-h", str(header)])
                self.assertEqual(rc, 1)
                self.assertIn("cannot read", err)
            finally:
                unreadable.chmod(stat.S_IRUSR | stat.S_IWUSR)

    def test_subprocess_cli_smoke(self):
        profile, header, markers = self.write_valid_fixture()
        res = subprocess.run(
            [
                sys.executable, "-B", str(SCRIPTS_DIR / "chain_census.py"),
                str(profile), "--compute-h", str(header), "--markers", str(markers),
            ],
            capture_output=True, text=True, timeout=5, check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("chains>=2: 1, dispatches inside chains: 3", res.stdout)

        fifo = self.root / "sub_fifo"
        os.mkfifo(fifo)
        res_bad = subprocess.run(
            [
                sys.executable, "-B", str(SCRIPTS_DIR / "chain_census.py"),
                str(fifo), "--compute-h", str(header),
            ],
            capture_output=True, text=True, timeout=2, check=False,
        )
        self.assertEqual(res_bad.returncode, 1)
        self.assertIn("chain_census: refusing non-regular file:", res_bad.stderr)
        self.assertNotIn("Traceback", res_bad.stderr)


if __name__ == "__main__":
    unittest.main()
