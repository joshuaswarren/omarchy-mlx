#!/usr/bin/env python3
"""Greedy batches decode through the pruned greedy head (batched serve-path head fix).

Root cause (receipts/2026-10-07-batch-decode-2): GenerationBatch._step (the
mlx-lm BatchGenerator that oMLX serves through) always projects every row
onto the full tied vocabulary and evaluates the logprobs every step. The
pruned greedy head (mx.fast.greedy_quantized_argmax, mlx-lm-greedy-prune
patch) served only generate_step, one row. At B=4 on Qwen3.8-2B the head
cost 1.38 -> 4.28 ms per step.

When every row samples greedily (sampler is greedy_sampler) and no row has
logits processors, the step takes each row's token from the greedy head (one
dispatch per row; the token equals argmax of the full logits, proof in
receipts/2026-09-23-vocab-prune.md) and leaves the logprobs lazy: the full
projection runs only if a consumer evaluates them (oMLX drops them unless the
request asked for logprobs). Any other batch keeps the upstream step. A batch
merged from lazy and eager parts evaluates its logprobs (the safe default).

Needs the mlx-lm-greedy-prune patch (_greedy_head). 0.32 line only (no
GenerationBatch in 0.31.3: nothing to patch). Opt-in: MLX_OMARCHY_BATCH_GREEDY=1
(read once at import). 16-inch M1 Max 2026-10-07: +1.9% ms/token at B=1 and +1.6% at B=4
in-process, oMLX c1 -2.5%, oMLX c4 +4.7% (receipts/2026-10-07-prefill-hotspots.md).
Usage: python3 patch-mlx-lm-batch-greedy-head.py /path/to/venv
"""
from __future__ import annotations

import ast
import errno
import os
import secrets
import stat
import sys

MARKER = "MLX_OMARCHY_BATCH_GREEDY"
MAX_SOURCE_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_TMP_ATTEMPTS = 32

HEAD_OLD = """    def head(hidden):
        token, _ = mx.fast.greedy_quantized_argmax(
            hidden, emb.weight, emb.scales, emb.biases, high, group_size=64, bits=4
        )
        logits = emb.as_linear(hidden)
        return token, (logits - mx.logsumexp(logits, keepdims=True)).squeeze(0)

    head.body = text.model
    return head
"""
HEAD_NEW = """    def token(hidden):
        return mx.fast.greedy_quantized_argmax(
            hidden, emb.weight, emb.scales, emb.biases, high, group_size=64, bits=4
        )[0]

    def head(hidden):
        logits = emb.as_linear(hidden)
        return token(hidden), (logits - mx.logsumexp(logits, keepdims=True)).squeeze(0)

    head.body = text.model
    head.token = token
    head.logits = emb.as_linear
    return head


# mlx-omarchy: greedy batches decode through the pruned greedy head with lazy
# logprobs (GenerationBatch._step). Opt-in (MLX_OMARCHY_BATCH_GREEDY=1): it
# cost B=1 and in-process B=4 time on 16-inch M1 Max and only oMLX c4 gained.
_BATCH_GREEDY = os.environ.get("MLX_OMARCHY_BATCH_GREEDY", "0") == "1"
_UNSET = object()
"""

INIT_OLD = """        self._matchers = [ss.matcher() for ss in stop_sequences]

        if self.uids:
            self._step()
"""
INIT_NEW = """        self._matchers = [ss.matcher() for ss in stop_sequences]
        self._greedy = _UNSET
        # An empty logprob list is trivially lazy, so an empty batch never
        # forces an eval on the batches extended into it.
        self._current_lazy = True
        self._next_lazy = True

        if self.uids:
            self._step()
"""

EXTEND_OLD = """        self._num_tokens.extend(batch._num_tokens)
        self._matchers.extend(batch._matchers)

    def _step(self) -> Tuple[List[int], List[mx.array]]:
"""
EXTEND_NEW = """        self._num_tokens.extend(batch._num_tokens)
        self._matchers.extend(batch._matchers)
        self._current_lazy = (getattr(self, "_current_lazy", False)
                              and getattr(batch, "_current_lazy", False))
        self._next_lazy = (getattr(self, "_next_lazy", False)
                           and getattr(batch, "_next_lazy", False))

    def _batch_greedy_head(self):
        \"\"\"The greedy head when every row samples greedily without logits
        processors, else None. Greedy: mlx-lm's greedy_sampler, or a sampler
        tagged _mlx_omarchy_greedy (oMLX's temp == 0 argmax, patch 0010).\"\"\"
        if not _BATCH_GREEDY or any(self.logits_processors):
            return None
        samplers = self.samplers or [None] * len(self.uids)
        for s in samplers:
            s = self.fallback_sampler if s is None else s
            if s is not greedy_sampler and not getattr(s, "_mlx_omarchy_greedy", False):
                return None
        if getattr(self, "_greedy", _UNSET) is _UNSET:
            self._greedy = _greedy_head(self.model)
        return self._greedy

    def _step(self) -> Tuple[List[int], List[mx.array]]:
"""

STEP_OLD = """        self._current_tokens = self._next_tokens
        self._current_logprobs = self._next_logprobs
        inputs = self._current_tokens

        # Forward pass
        logits = self.model(inputs[:, None], cache=self.prompt_cache)
"""
STEP_NEW = """        self._current_tokens = self._next_tokens
        self._current_logprobs = self._next_logprobs
        self._current_lazy = getattr(self, "_next_lazy", False)
        inputs = self._current_tokens

        greedy = self._batch_greedy_head()
        if greedy is not None:
            # [B, 1, K]: the head projection must see the same m = 1, batch = B
            # shape the model call gives it, so evaluated logprobs keep their bits.
            hidden = greedy.body(inputs[:, None], cache=self.prompt_cache)[:, -1:, :]
            self._next_tokens = mx.concatenate(
                [greedy.token(hidden[e : e + 1, 0, :]) for e in range(hidden.shape[0])]
            )
            logits = greedy.logits(hidden)[:, -1, :]
            self._next_logprobs = list(
                logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            )
            self._next_lazy = True
            mx.async_eval(self._next_tokens)
            mx.eval(inputs, [] if self._current_lazy else self._current_logprobs)
            inputs = inputs.tolist()
            for sti, ti in zip(self.tokens, inputs):
                sti.append(ti)
            return inputs, self._current_logprobs
        self._next_lazy = False

        # Forward pass
        logits = self.model(inputs[:, None], cache=self.prompt_cache)
"""

EVAL_OLD = """        mx.eval(inputs, self._current_logprobs)
        inputs = inputs.tolist()
"""
EVAL_NEW = """        mx.eval(inputs, [] if self._current_lazy else self._current_logprobs)
        inputs = inputs.tolist()
"""

def _py_dir_sort_key(name: str) -> tuple[int, tuple[int, ...], str]:
    suffix = name[len("python") :]
    parts: list[int] = []
    for part in suffix.split("."):
        if not part.isdigit():
            return (1, (), name)
        parts.append(int(part))
    return (0, tuple(parts), name)


def _find_mlx_lm_dirs(venv: str) -> list[str]:
    if not venv or "\x00" in venv:
        raise SystemExit(f"invalid venv path: {venv!r}")
    lib_dir = os.path.join(venv, "lib")
    try:
        with os.scandir(lib_dir) as it:
            py_names = sorted(
                (entry.name for entry in it if entry.name.startswith("python3")),
                key=_py_dir_sort_key,
            )
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError as exc:
        raise SystemExit(f"cannot read {lib_dir}: {exc}") from exc
    found: list[str] = []
    for name in py_names:
        candidate = os.path.join(lib_dir, name, "site-packages", "mlx_lm")
        if os.path.isdir(candidate):
            found.append(candidate)
    return found


def _read_regular_text(path: str, *, max_bytes: int = MAX_SOURCE_BYTES) -> str:
    if not path or "\x00" in path:
        raise SystemExit(f"invalid path: {path!r}")
    flags = os.O_RDONLY
    for flag_name in ("O_NONBLOCK", "O_CLOEXEC", "O_NOFOLLOW", "O_NOCTTY"):
        flags |= getattr(os, flag_name, 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SystemExit(f"{path}: refusing to read symlink") from exc
        if exc.errno in (errno.EISDIR, errno.ENXIO):
            raise SystemExit(f"{path}: not a regular file") from exc
        raise SystemExit(f"{path}: cannot open file: {exc}") from exc

    try:
        try:
            st = os.fstat(fd)
        except OSError as exc:
            raise SystemExit(f"{path}: cannot stat file: {exc}") from exc
        if not stat.S_ISREG(st.st_mode):
            raise SystemExit(f"{path}: not a regular file")
        if st.st_size > max_bytes:
            raise SystemExit(
                f"{path}: exceeds maximum size of {max_bytes} bytes"
            )
        chunks: list[bytes] = []
        total = 0
        remaining = max_bytes + 1
        while remaining > 0:
            try:
                chunk = os.read(fd, min(_READ_CHUNK_BYTES, remaining))
            except BlockingIOError as exc:
                raise SystemExit(
                    f"{path}: non-blocking read would block"
                ) from exc
            except OSError as exc:
                raise SystemExit(f"{path}: cannot read file: {exc}") from exc
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            remaining -= len(chunk)
            if total > max_bytes:
                raise SystemExit(
                    f"{path}: exceeds maximum size of {max_bytes} bytes"
                )
    finally:
        try:
            os.close(fd)
        except OSError:
            pass

    raw = b"".join(chunks)
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise SystemExit(f"{path}: invalid UTF-8: {exc}") from exc
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def _open_dir_fd(parent_dir: str) -> int:
    base_flags = getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        return os.open(parent_dir, os.O_RDONLY | base_flags)
    except OSError as exc:
        if exc.errno == errno.EACCES:
            for alt_name in ("O_SEARCH", "O_PATH"):
                alt_flag = getattr(os, alt_name, 0)
                if alt_flag:
                    try:
                        return os.open(parent_dir, alt_flag | base_flags)
                    except OSError:
                        pass
        raise SystemExit(
            f"{parent_dir}: cannot open parent directory: {exc}"
        ) from exc


def _write_text_atomic(path: str, text: str) -> None:
    if not path or "\x00" in path:
        raise SystemExit(f"invalid target path: {path!r}")
    parent, name = os.path.split(path)
    if not name or name in (".", ".."):
        raise SystemExit(f"{path}: target path must name a file")
    parent_dir = parent or "."
    data = text.encode("utf-8")

    dir_fd = _open_dir_fd(parent_dir)
    try:
        try:
            target_st = os.lstat(name, dir_fd=dir_fd)
        except FileNotFoundError as exc:
            raise SystemExit(f"{path}: target file does not exist") from exc
        except OSError as exc:
            raise SystemExit(f"{path}: cannot stat target: {exc}") from exc
        if not stat.S_ISREG(target_st.st_mode):
            raise SystemExit(f"{path}: refusing to overwrite non-regular file")
        mode = stat.S_IMODE(target_st.st_mode) & 0o777

        tmp_flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        tmp_name: str | None = None
        fd: int | None = None
        for _ in range(_TMP_ATTEMPTS):
            candidate = (
                f".batch-greedy-head.{os.getpid()}.{secrets.token_hex(8)}.tmp"
            )
            try:
                fd = os.open(candidate, tmp_flags, 0o600, dir_fd=dir_fd)
                tmp_name = candidate
                break
            except FileExistsError:
                continue
            except OSError as exc:
                raise SystemExit(
                    f"{path}: cannot create staging file: {exc}"
                ) from exc
        if fd is None or tmp_name is None:
            raise SystemExit(f"{path}: could not allocate unique staging file")

        replaced = False
        try:
            view = memoryview(data)
            written = 0
            while written < len(data):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError(errno.EIO, "short write returned zero bytes")
                written += n
            if hasattr(os, "fchown") and os.geteuid() == 0:
                try:
                    os.fchown(fd, target_st.st_uid, target_st.st_gid)
                except OSError:
                    pass
            os.fchmod(fd, mode)
            os.fsync(fd)
            close_fd = fd
            fd = None
            os.close(close_fd)
            os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            replaced = True
        except OSError as exc:
            raise SystemExit(f"{path}: atomic write failed: {exc}") from exc
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if not replaced:
                try:
                    os.unlink(tmp_name, dir_fd=dir_fd)
                except OSError:
                    pass

        try:
            os.fsync(dir_fd)
        except OSError:
            pass
    finally:
        try:
            os.close(dir_fd)
        except OSError:
            pass


def _has_top_level_os_import(tree: ast.Module, *, before_lineno: int) -> bool:
    for node in tree.body:
        if node.lineno >= before_lineno:
            break
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os" and (alias.asname is None or alias.asname == "os"):
                    return True
    return False


def _ensure_os_import(text: str, tree: ast.Module, *, before_lineno: int) -> str:
    if _has_top_level_os_import(tree, before_lineno=before_lineno):
        return text
    # Split strictly on '\n' so indices match AST lineno (splitlines() also splits
    # on form feed / Unicode line separators that Python's parser does not count).
    lines = text.split("\n")
    idx = 0
    if (
        tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        idx = 1
    while (
        idx < len(tree.body)
        and isinstance(tree.body[idx], ast.ImportFrom)
        and tree.body[idx].module == "__future__"
    ):
        idx += 1
    if idx > 0:
        insert_at = tree.body[idx - 1].end_lineno or tree.body[idx - 1].lineno
    elif tree.body:
        first = tree.body[0]
        first_line = min(
            [first.lineno, *(d.lineno for d in getattr(first, "decorator_list", ()))]
        )
        insert_at = first_line - 1
    else:
        insert_at = 0
    lines.insert(insert_at, "import os")
    return "\n".join(lines)


def patch_generate_source(text: str, path: str) -> tuple[str, str | None]:
    if MARKER in text:
        return "already_patched", None
    if "class GenerationBatch:" not in text:
        return "no_generation_batch", None
    if text.count("class GenerationBatch:") != 1:
        raise SystemExit(
            f"ambiguous GenerationBatch in {path}; refusing to patch"
        )
    if "def _greedy_head(model):" not in text:
        raise SystemExit(
            "generate.py lacks _greedy_head (apply mlx-lm-greedy-prune.patch first)"
        )
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        raise SystemExit(f"{path}: invalid Python syntax: {exc}") from exc

    greedy_pos = text.find("def _greedy_head(model):")
    greedy_lineno = next(
        (
            node.lineno
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_greedy_head"
        ),
        text.count("\n", 0, greedy_pos) + 1,
    )
    text = _ensure_os_import(text, tree, before_lineno=greedy_lineno)

    start = text.find("class GenerationBatch:")
    if start > 0 and text[start - 1] != "\n":
        raise SystemExit(
            f"unrecognized GenerationBatch in {path}; refusing to patch"
        )
    end = text.find("\nclass ", start + 1)
    if end == -1:
        end = len(text)
    head, body, tail = text[:start], text[start:end], text[end:]
    if head.count(HEAD_OLD) != 1:
        raise SystemExit(f"unrecognized _greedy_head in {path}; refusing to patch")
    head = head.replace(HEAD_OLD, HEAD_NEW, 1)
    for old, new in (
        (INIT_OLD, INIT_NEW),
        (EXTEND_OLD, EXTEND_NEW),
        (STEP_OLD, STEP_NEW),
        (EVAL_OLD, EVAL_NEW),
    ):
        if body.count(old) != 1:
            raise SystemExit(
                f"unrecognized GenerationBatch content in {path}; refusing to patch "
                "(mlx-lm version mismatch?)"
            )
        body = body.replace(old, new, 1)
    patched = head + body + tail
    try:
        patched_tree = ast.parse(patched)
    except SyntaxError as exc:
        raise SystemExit(
            f"{path}: patched output failed syntax check: {exc}"
        ) from exc
    batch_greedy_lineno = next(
        (
            node.lineno
            for node in patched_tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "_BATCH_GREEDY"
                for target in node.targets
            )
        ),
        None,
    )
    if batch_greedy_lineno is None or not _has_top_level_os_import(
        patched_tree, before_lineno=batch_greedy_lineno
    ):
        raise SystemExit(
            f"{path}: patched output missing top-level import os before _BATCH_GREEDY"
        )
    return "patched", patched


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) > 1:
        raise SystemExit("usage: patch-mlx-lm-batch-greedy-head.py [venv]")
    venv = args[0] if args else "."
    site = _find_mlx_lm_dirs(venv)
    if not site:
        raise SystemExit("mlx_lm not found under " + venv)
    q = os.path.join(site[0], "generate.py")
    text = _read_regular_text(q)
    status, patched = patch_generate_source(text, q)
    if status == "already_patched":
        print("already patched:", q)
        return 0
    if status == "no_generation_batch":
        print("no GenerationBatch (mlx-lm 0.31 line); nothing to patch:", q)
        return 0
    assert patched is not None
    _write_text_atomic(q, patched)
    print("patched:", q)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
