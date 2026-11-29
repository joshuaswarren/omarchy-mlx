"""Bounded-I/O, symlink, FIFO, and JSON safety tests for check_tested_hardware."""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_tested_hardware as chk  # noqa: E402

DOCS = REPO_ROOT / "docs" / "TESTED-HARDWARE.md"
VALID_DOCS = b"## Apple silicon\n| SoC | Status |\n| --- | --- |\n| apple,t8103 | ok |\n"
VALID_RECORD = b'{"chip": "apple,t8103"}\n'


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = chk.main(argv)
    return code, out.getvalue(), err.getvalue()


class CheckTestedHardwareBoundsTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.dir = Path(scratch.name)
        self.good_ds = self.write("good.jsonl", VALID_RECORD)
        self.good_docs = self.write("good.md", VALID_DOCS)

    def write(self, name, data):
        path = self.dir / name
        path.write_bytes(data)
        return path

    def assert_cli_error(self, argv, *fragments):
        code, out, err = run_main(argv)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertTrue(err.startswith("error: "), err)
        self.assertNotIn("Traceback", err)
        for fragment in fragments:
            self.assertIn(fragment, err)

    def test_open_flags_and_fd_cleanup_on_success_and_errors(self):
        expected_flags = (
            os.O_RDONLY
            | chk._O_NONBLOCK
            | chk._O_CLOEXEC
            | chk._O_NOFOLLOW
            | chk._O_NOCTTY
        )
        seen_flags = []
        open_fds = set()
        real_open = os.open
        real_close = os.close

        def tracked_open(path, flags, *args, **kwargs):
            seen_flags.append(flags)
            fd = real_open(path, flags, *args, **kwargs)
            open_fds.add(fd)
            return fd

        def tracked_close(fd):
            open_fds.discard(fd)
            return real_close(fd)

        with mock.patch.object(os, "open", side_effect=tracked_open), \
                mock.patch.object(os, "close", side_effect=tracked_close):
            self.assertEqual(chk.dataset_chips(self.good_ds), ["apple,t8103"])
            self.assertEqual(chk.matrix_chips(self.good_docs), {"apple,t8103"})
            with self.assertRaises(chk.DatasetError):
                chk.dataset_chips(self.dir)
            with self.assertRaises(chk.DatasetError):
                chk.matrix_chips(self.dir)
            with self.assertRaises(chk.DatasetError):
                chk.dataset_chips(self.good_ds, max_bytes=1)
            with self.assertRaises(chk.DatasetError):
                chk.matrix_chips(self.good_docs, max_bytes=1)
            with chk._open_regular_lines(self.good_ds, 1024, 1024) as (_, lines):
                self.assertEqual(next(lines)[0], 1)

        self.assertEqual(open_fds, set())
        self.assertTrue(seen_flags)
        for flags in seen_flags:
            self.assertEqual(flags, expected_flags)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "mkfifo unavailable")
    def test_fifo_dataset_and_docs_fail_without_blocking(self):
        fifo_ds = self.dir / "ds.fifo"
        fifo_docs = self.dir / "docs.fifo"
        os.mkfifo(fifo_ds)
        os.mkfifo(fifo_docs)
        script_path = Path(chk.__file__).resolve()

        # Run direct API checks in a bounded subprocess so an O_NONBLOCK
        # regression fails fast on timeout instead of hanging the test runner.
        api_probe = (
            "import sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "import check_tested_hardware as chk\n"
            "fn = getattr(chk, sys.argv[2])\n"
            "try:\n"
            "    fn(sys.argv[3])\n"
            "except chk.DatasetError as exc:\n"
            "    print(exc)\n"
            "    sys.exit(0)\n"
            "sys.exit(2)\n"
        )
        for fn_name, target in (
            ("dataset_chips", fifo_ds),
            ("matrix_chips", fifo_docs),
        ):
            with self.subTest(api=fn_name):
                proc = subprocess.run(
                    [sys.executable, "-c", api_probe,
                     str(script_path.parent), fn_name, str(target)],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn(str(target), proc.stdout)
                self.assertIn("non-regular file", proc.stdout)

        for argv, target in (
            ([str(fifo_ds), "--docs", str(self.good_docs)], fifo_ds),
            ([str(self.good_ds), "--docs", str(fifo_docs)], fifo_docs),
        ):
            with self.subTest(cli=target.name):
                proc = subprocess.run(
                    [sys.executable, str(script_path), *argv],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(proc.stdout, "")
                self.assertTrue(proc.stderr.startswith("error: "), proc.stderr)
                self.assertIn(str(target), proc.stderr)
                self.assertIn("non-regular file", proc.stderr)
                self.assertNotIn("Traceback", proc.stderr)

    def test_directories_and_char_device_are_refused(self):
        with self.assertRaises(chk.DatasetError):
            chk.dataset_chips(self.dir)
        with self.assertRaises(chk.DatasetError):
            chk.matrix_chips(self.dir)
        self.assert_cli_error([str(self.dir), "--docs", str(self.good_docs)],
                              str(self.dir), "non-regular file")
        self.assert_cli_error([str(self.good_ds), "--docs", str(self.dir)],
                              str(self.dir), "non-regular file")

        devnull = Path(os.devnull)
        if devnull.exists():
            with self.assertRaises(chk.DatasetError):
                chk.dataset_chips(devnull)
            with self.assertRaises(chk.DatasetError):
                chk.matrix_chips(devnull)

    def test_symlinks_fail_closed(self):
        sym_ds = self.dir / "sym.jsonl"
        sym_docs = self.dir / "sym.md"
        broken = self.dir / "broken.jsonl"
        sym_ds.symlink_to(self.good_ds)
        sym_docs.symlink_to(self.good_docs)
        broken.symlink_to(self.dir / "does-not-exist.jsonl")

        for fn, target in (
            (chk.dataset_chips, sym_ds),
            (chk.matrix_chips, sym_docs),
            (chk.dataset_chips, broken),
        ):
            with self.subTest(target=target.name):
                with self.assertRaises(chk.DatasetError) as ctx:
                    fn(target)
                self.assertIn("symlink", str(ctx.exception))

        self.assert_cli_error([str(sym_ds), "--docs", str(self.good_docs)],
                              str(sym_ds), "symlink")
        self.assert_cli_error([str(self.good_ds), "--docs", str(sym_docs)],
                              str(sym_docs), "symlink")
        self.assert_cli_error([str(broken), "--docs", str(self.good_docs)],
                              str(broken), "symlink")

        if hasattr(os, "mkfifo"):
            fifo = self.dir / "linked.fifo"
            os.mkfifo(fifo)
            sym_fifo = self.dir / "sym_fifo.jsonl"
            sym_fifo.symlink_to(fifo)
            script_path = Path(chk.__file__).resolve()
            proc = subprocess.run(
                [sys.executable, str(script_path),
                 str(sym_fifo), "--docs", str(self.good_docs)],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("symlink", proc.stderr)

    def test_non_eloop_oserror_propagates_from_open(self):
        missing = self.dir / "missing.jsonl"
        with self.assertRaises(FileNotFoundError):
            chk.dataset_chips(missing)
        with self.assertRaises(FileNotFoundError):
            chk.matrix_chips(missing)

    def test_invalid_paths_and_bytes_paths(self):
        for bad in ("", "bad\x00path", b"", b"bad\x00path", 123):
            with self.subTest(bad=bad):
                with self.assertRaises(chk.DatasetError):
                    chk.dataset_chips(bad)
                with self.assertRaises(chk.DatasetError):
                    chk.matrix_chips(bad)
        self.assert_cli_error(["", "--docs", str(self.good_docs)], "invalid path")
        self.assert_cli_error(["bad\x00path", "--docs", str(self.good_docs)], "invalid path")

        self.assertEqual(
            chk.dataset_chips(os.fsencode(self.good_ds)), ["apple,t8103"]
        )
        self.assertEqual(
            chk.matrix_chips(os.fsencode(self.good_docs)), {"apple,t8103"}
        )

    def test_negative_bounds_rejected(self):
        empty = self.write("empty_neg.jsonl", b"")
        for fn in (
            lambda: chk.dataset_chips(empty, max_bytes=-1),
            lambda: chk.dataset_chips(empty, max_line_bytes=-1),
            lambda: chk.dataset_chips(empty, max_json_depth=-1),
            lambda: chk.matrix_chips(empty, max_bytes=-1),
            lambda: chk._check_json_depth("{}", max_depth=-1),
        ):
            with self.assertRaisesRegex(ValueError, "non-negative") as ctx:
                fn()
            self.assertIs(type(ctx.exception), ValueError)

    def test_oversize_dataset_and_matrix_via_fstat_and_streaming(self):
        # Sparse 3 GiB files fail immediately on fstat without reading/OOM.
        sparse_ds = self.dir / "sparse.jsonl"
        with open(sparse_ds, "wb") as fh:
            fh.truncate(3 << 30)
        sparse_docs = self.dir / "sparse.md"
        with open(sparse_docs, "wb") as fh:
            fh.truncate(3 << 30)

        with self.assertRaises(chk.DatasetError) as ctx:
            chk.dataset_chips(sparse_ds)
        self.assertIn(f"exceeds {chk.MAX_DATASET_BYTES} bytes", str(ctx.exception))
        self.assert_cli_error([str(sparse_ds), "--docs", str(self.good_docs)],
                              str(sparse_ds), "exceeds")

        with self.assertRaises(chk.DatasetError) as ctx:
            chk.matrix_chips(sparse_docs)
        self.assertIn(f"exceeds {chk.MAX_DOCS_BYTES} bytes", str(ctx.exception))
        self.assert_cli_error([str(self.good_ds), "--docs", str(sparse_docs)],
                              str(sparse_docs), "exceeds")

        # Exact byte cap succeeds; cap + 1 fails.
        ds_len = self.good_ds.stat().st_size
        self.assertEqual(
            chk.dataset_chips(self.good_ds, max_bytes=ds_len), ["apple,t8103"]
        )
        with self.assertRaises(chk.DatasetError):
            chk.dataset_chips(self.good_ds, max_bytes=ds_len - 1)

        docs_len = self.good_docs.stat().st_size
        self.assertEqual(
            chk.matrix_chips(self.good_docs, max_bytes=docs_len), {"apple,t8103"}
        )
        with self.assertRaises(chk.DatasetError):
            chk.matrix_chips(self.good_docs, max_bytes=docs_len - 1)

        # Zero-byte cap accepts empty file and rejects 1-byte file.
        empty = self.write("empty.jsonl", b"")
        one_byte = self.write("one.jsonl", b"\n")
        self.assertEqual(chk.dataset_chips(empty, max_bytes=0), [])
        with self.assertRaises(chk.DatasetError):
            chk.dataset_chips(one_byte, max_bytes=0)
        self.assertEqual(chk.matrix_chips(empty, max_bytes=0), set())
        with self.assertRaises(chk.DatasetError):
            chk.matrix_chips(one_byte, max_bytes=0)

        # Streaming cap catches file growth past fstat st_size.
        real_fstat = os.fstat

        def zero_size_fstat(fd):
            st = real_fstat(fd)
            return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
                                   st.st_uid, st.st_gid, 0, st.st_atime,
                                   st.st_mtime, st.st_ctime))

        with mock.patch.object(os, "fstat", side_effect=zero_size_fstat):
            with self.assertRaises(chk.DatasetError) as ctx:
                chk.dataset_chips(self.good_ds, max_bytes=ds_len - 1)
            self.assertIn("exceeds", str(ctx.exception))
            with self.assertRaises(chk.DatasetError) as ctx:
                chk.matrix_chips(self.good_docs, max_bytes=docs_len - 1)
            self.assertIn("exceeds", str(ctx.exception))

    def test_oversize_single_jsonl_line(self):
        # Exceeds default 1 MiB line limit without exceeding 64 MiB file limit.
        pad = b"a" * (chk.MAX_LINE_BYTES + 1)
        huge_line = self.write("huge_line.jsonl", VALID_RECORD + b"\n" + pad + b"\n")
        with self.assertRaises(chk.DatasetError) as ctx:
            chk.dataset_chips(huge_line)
        self.assertIn(f"{huge_line}:3: line exceeds {chk.MAX_LINE_BYTES} bytes",
                      str(ctx.exception))
        self.assert_cli_error([str(huge_line), "--docs", str(self.good_docs)],
                              f"{huge_line}:3: line exceeds")

        # Exceeds line limit with no trailing newline (hits pending-only branch).
        no_nl = self.write("huge_no_nl.jsonl", VALID_RECORD + b"x" * 50)
        with self.assertRaises(chk.DatasetError) as ctx:
            chk.dataset_chips(no_nl, max_line_bytes=32)
        self.assertIn(f"{no_nl}:2: line exceeds 32 bytes", str(ctx.exception))

        # Exact max_line_bytes succeeds (with and without trailing newline, across chunks).
        line_bytes = b'{"chip": "apple,t8103"}'
        exact_with_nl = self.write("exact_nl.jsonl", line_bytes + b"\n")
        exact_no_nl = self.write("exact_no_nl.jsonl", line_bytes)
        with mock.patch.object(chk, "_READ_CHUNK", 7):
            self.assertEqual(
                chk.dataset_chips(exact_with_nl, max_line_bytes=len(line_bytes)),
                ["apple,t8103"],
            )
            self.assertEqual(
                chk.dataset_chips(exact_no_nl, max_line_bytes=len(line_bytes)),
                ["apple,t8103"],
            )
            with self.assertRaises(chk.DatasetError) as ctx:
                chk.dataset_chips(exact_with_nl, max_line_bytes=len(line_bytes) - 1)
            self.assertIn(":1: line exceeds", str(ctx.exception))

        # Zero-byte line limit allows only empty lines.
        blanks = self.write("blanks.jsonl", b"\n\r\n\r")
        self.assertEqual(chk.dataset_chips(blanks, max_line_bytes=0), [])
        with self.assertRaises(chk.DatasetError):
            chk.dataset_chips(self.good_ds, max_line_bytes=0)

    def test_multichunk_universal_newlines_and_utf8_boundaries(self):
        payload = (
            b'{"chip": "apple,t8103"}\r'
            b'\n'
            b'{"chip": "apple,t6031"}\r'
            b'{"chip": "Apple M5 \xc3\xa9"}\r\r'
            b'{"chip": "linux,dummy-virt"}\n'
            b'{"chip": "apple,t6020"}'
        )
        fixture = self.write("mixed.jsonl", payload)
        expected = [
            "Apple M5 \u00e9",
            "apple,t6020",
            "apple,t6031",
            "apple,t8103",
            "linux,dummy-virt",
        ]
        for chunk_size in (1, 2, 3, 5, 7, 13, 24, 64):
            with self.subTest(chunk_size=chunk_size):
                with mock.patch.object(chk, "_READ_CHUNK", chunk_size):
                    self.assertEqual(chk.dataset_chips(fixture), expected)

        # Chunk ending right on \r followed by a single-byte \n chunk at EOF.
        crlf_eof = self.write("crlf_eof.jsonl", b'{"chip": "apple,t8103"}\r\n')
        with mock.patch.object(chk, "_READ_CHUNK", len(b'{"chip": "apple,t8103"}\r')):
            with chk._open_regular_lines(crlf_eof, 1024, 1024) as (_, lines):
                self.assertEqual(list(lines), [(1, b'{"chip": "apple,t8103"}')])

    def test_post_close_iterator_is_refused(self):
        with chk._open_regular_lines(self.good_ds, 1024, 1024) as (_, lines):
            escaped = lines
        with self.assertRaises(chk.DatasetError) as ctx:
            next(escaped)
        self.assertIn("reader closed", str(ctx.exception))

        two = self.write("two.jsonl", VALID_RECORD + VALID_RECORD)
        with chk._open_regular_lines(two, 1024, 1024) as (_, lines):
            self.assertEqual(next(lines)[0], 1)
            escaped2 = lines
        with self.assertRaises(chk.DatasetError) as ctx:
            next(escaped2)
        self.assertIn("reader closed", str(ctx.exception))

        unterminated = self.write("unterminated.jsonl", b'{"chip": "apple,t8103"}')
        with chk._open_regular_lines(unterminated, 1024, 1024) as (_, lines):
            self.assertEqual(next(lines)[0], 1)
            escaped3 = lines
        with self.assertRaises(chk.DatasetError) as ctx:
            next(escaped3)
        self.assertIn("reader closed", str(ctx.exception))

    def test_json_depth_limits_and_string_escape_handling(self):
        # Depth == 32 (outer dict + 31 nested lists) succeeds, including when
        # extra braces inside a string bypass the count fast path.
        at_limit = (
            '{"chip": "apple,t8103", "s": "{{{", "x": '
            + "[" * (chk.MAX_JSON_DEPTH - 1)
            + "1"
            + "]" * (chk.MAX_JSON_DEPTH - 1)
            + "}\n"
        ).encode("utf-8")
        ok_path = self.write("depth32.jsonl", at_limit)
        self.assertEqual(chk.dataset_chips(ok_path), ["apple,t8103"])

        # Depth == 33 (outer dict + 32 nested lists) fails cleanly.
        over_limit = (
            '{"chip": "apple,t8103", "x": '
            + "[" * chk.MAX_JSON_DEPTH
            + "1"
            + "]" * chk.MAX_JSON_DEPTH
            + "}\n"
        ).encode("utf-8")
        bad_path = self.write("depth33.jsonl", VALID_RECORD + over_limit)
        with self.assertRaises(chk.DatasetError) as ctx:
            chk.dataset_chips(bad_path)
        self.assertIn(f"{bad_path}:2: not a JSON line", str(ctx.exception))
        self.assertIn(f"exceeds {chk.MAX_JSON_DEPTH} levels", str(ctx.exception))
        self.assert_cli_error([str(bad_path), "--docs", str(self.good_docs)],
                              f"{bad_path}:2: not a JSON line")

        # Repeated-key masking cannot bypass depth check.
        masked = (
            '{"a": '
            + "[" * chk.MAX_JSON_DEPTH
            + "1"
            + "]" * chk.MAX_JSON_DEPTH
            + ', "a": 1, "chip": "apple,t8103"}\n'
        ).encode("utf-8")
        masked_path = self.write("masked.jsonl", masked)
        with self.assertRaises(chk.DatasetError) as ctx:
            chk.dataset_chips(masked_path)
        self.assertIn("exceeds 32 levels", str(ctx.exception))

        # Braces/brackets inside strings (with escaped quotes and backslashes) are ignored.
        noisy_str = (
            r'{"chip": "apple,t8103", "note": "a\\\"'
            + "{" * 50
            + "[" * 50
            + r'\\"}'
            + "\n"
        ).encode("utf-8")
        noisy_path = self.write("noisy_str.jsonl", noisy_str)
        self.assertEqual(chk.dataset_chips(noisy_path), ["apple,t8103"])

        # Escaped backslash right before closing quote ends the string properly.
        after_backslash = (
            r'{"s": "ok\\", "x": '
            + "[" * chk.MAX_JSON_DEPTH
            + "1"
            + "]" * chk.MAX_JSON_DEPTH
            + ', "chip": "apple,t8103"}\n'
        ).encode("utf-8")
        after_bs_path = self.write("after_bs.jsonl", after_backslash)
        with self.assertRaises(chk.DatasetError) as ctx:
            chk.dataset_chips(after_bs_path)
        self.assertIn("exceeds 32 levels", str(ctx.exception))

        # Unbalanced leading closers cannot drive depth negative to bypass limit.
        with self.assertRaises(ValueError):
            chk._check_json_depth("}" * 10 + "[" * (chk.MAX_JSON_DEPTH + 1))

        # 200k-deep JSON fails via depth scan before hitting json.loads recursion.
        deep_path = self.write("deep200k.jsonl", b"[" * 200_000 + b"]" * 200_000 + b"\n")
        with mock.patch.object(chk.json, "loads", side_effect=AssertionError("should not parse")):
            with self.assertRaises(chk.DatasetError) as ctx:
                chk.dataset_chips(deep_path)
        self.assertIn(f"{deep_path}:1: not a JSON line", str(ctx.exception))

    def test_non_finite_json_constants_rejected(self):
        for token in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(token=token):
                ds = self.write(
                    f"const_{token}.jsonl",
                    VALID_RECORD + f'{{"chip": "apple,t8103", "v": {token}}}\n'.encode("utf-8"),
                )
                with self.assertRaises(chk.DatasetError) as ctx:
                    chk.dataset_chips(ds)
                self.assertIn(f"{ds}:2: not a JSON line", str(ctx.exception))
                self.assertIn("non-standard JSON constant", str(ctx.exception))
                self.assert_cli_error([str(ds), "--docs", str(self.good_docs)],
                                      f"{ds}:2: not a JSON line",
                                      "non-standard JSON constant")

        # Quoted strings named "NaN"/"Infinity" remain valid JSON strings.
        quoted = self.write(
            "quoted_const.jsonl",
            b'{"chip": "apple,t8103", "a": "NaN", "b": "Infinity", "c": "-Infinity"}\n',
        )
        self.assertEqual(chk.dataset_chips(quoted), ["apple,t8103"])

    def test_invalid_utf8_line_numbering_across_line_endings(self):
        # Line 1: valid CRLF, Line 2: empty CR, Line 3: whitespace + invalid byte.
        bad = self.write("utf8_line3.jsonl", b'{"chip": "apple,t8103"}\r\n\r   \xff   \n')
        for chunk_size in (1, 4, 64):
            with self.subTest(chunk_size=chunk_size):
                with mock.patch.object(chk, "_READ_CHUNK", chunk_size):
                    with self.assertRaises(chk.DatasetError) as ctx:
                        chk.dataset_chips(bad)
                    self.assertIn(f"{bad}:3: not UTF-8 text", str(ctx.exception))

        # Invalid UTF-8 on final line without trailing newline.
        bad_eof = self.write("utf8_eof.jsonl", VALID_RECORD + b'{"chip": "\xfe"}')
        with self.assertRaises(chk.DatasetError) as ctx:
            chk.dataset_chips(bad_eof)
        self.assertIn(f"{bad_eof}:2: not UTF-8 text", str(ctx.exception))
        self.assert_cli_error([str(bad_eof), "--docs", str(self.good_docs)],
                              f"{bad_eof}:2: not UTF-8 text")

        # Invalid UTF-8 in matrix docs.
        bad_docs = self.write("bad_docs.md", b"## Apple silicon\n\x80\n")
        with self.assertRaises(chk.DatasetError) as ctx:
            chk.matrix_chips(bad_docs)
        self.assertIn(f"{bad_docs}: not UTF-8 text", str(ctx.exception))
        self.assert_cli_error([str(self.good_ds), "--docs", str(bad_docs)],
                              f"{bad_docs}: not UTF-8 text")

    def test_default_repo_matrix_and_valid_cli_pass(self):
        code, out, err = run_main([str(self.good_ds), "--docs", str(DOCS)])
        self.assertEqual(code, 0)
        self.assertIn("ok:", out)
        self.assertEqual(err, "")


if __name__ == "__main__":
    unittest.main()
