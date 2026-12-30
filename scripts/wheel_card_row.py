#!/usr/bin/env python3
"""wheel_card_row.py — one-command packaged-wheel qualification that prints a
Parity-card row.

Runs the card's exact cell on a packaged mlx-omarchy wheel: one discarded
warm-up plus five timed runs of decode-128 and single-forward prefill at one
context, greedy output hashed per run, then prints a ready-to-paste README
"Parity card" row and writes the full JSON receipt.

    # qualify a packaged wheel in a fresh venv (the intended contributor path):
    python3 scripts/wheel_card_row.py \
        --wheel dist/mlx_omarchy-0.32.4.dev*-py3-none-any.whl \
        --machine "M4 Pro MacBook Pro 14-inch (20-core GPU)" --model 4b

    # qualify whatever mlx is already importable in this environment:
    python3 scripts/wheel_card_row.py --installed --model 4b \
        --machine "16-inch M1 Max MacBook Pro (32-core GPU)"

    # fill the macOS columns when you have the stock-mlx numbers too:
    ... --macos-decode 104.53 --macos-prefill 660.26 --mesa 53ad9af196f5

The card's fixed rules are enforced, not options: MLX_OMARCHY_DEFER_TOKENS=0,
greedy sampling, the same prompt, 5 timed runs + 1 discarded warm-up, and an
asserted served-model revision for the pinned snapshots.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
from importlib import metadata
from itertools import islice
import json
import math
import os
from pathlib import Path
import platform
import re
import secrets
import stat
import subprocess
import sys
from statistics import median
from time import perf_counter

MODELS = {
    # label -> (HF repo, pinned revision, README display name)
    "2b": ("SiddhJagani/Qwen3.8-2B-mlx-4Bit",
           "0867d98bfb174b042d88461c0e7c97b86b34b381"),
    "4b": ("mlx-community/Qwen3-4B-Instruct-2507-4bit",
           "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"),
    "9b": ("nvythong/Qwen3.8-9B-Distill-mlx-4Bit",
           "e827c31fbd588828f43180a87ab34415a6d8a4bf"),
}
PROMPT = "The history of France begins in antiquity."
DECODE_TOKENS = 128          # card cell: "decode 128"
SAMPLES = 5                  # 5 timed runs after 1 discarded warm-up
CTX_CHOICES = (512, 2048)

MAX_HASH_FILE_BYTES = 512 << 20  # 512 MiB cap for libmlx.so / runner hashes
_HASH_READ_CHUNK = 1 << 20       # 1 MiB streaming chunk
BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")
MAX_BOOT_ID_BYTES = 256
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)


def digest(ids) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def _validate_max_bytes(max_bytes: int) -> int:
    if (
        isinstance(max_bytes, bool)
        or not isinstance(max_bytes, int)
        or max_bytes < 0
    ):
        raise ValueError(
            f"max_bytes must be a non-negative integer, got {max_bytes!r}"
        )
    return max_bytes


def _validate_fs_path(path: Path | str, *, label: str = "path") -> str:
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError(f"invalid {label}: {path!r}")
    try:
        raw = os.fspath(path)
    except TypeError as exc:
        raise ValueError(f"invalid {label}: {path!r}") from exc
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise ValueError(f"invalid {label}: {path!r}")
    try:
        os.fsencode(raw)
    except UnicodeEncodeError as exc:
        raise ValueError(f"invalid {label}: {path!r}") from exc
    return raw


def _open_regular_readonly(raw_path: str, max_bytes: int) -> int:
    fd = os.open(raw_path, os.O_RDONLY | _O_NONBLOCK | _O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refusing non-regular file: {raw_path}")
        if st.st_size > max_bytes:
            raise ValueError(f"file exceeds {max_bytes} bytes: {raw_path}")
    except BaseException:
        os.close(fd)
        raise
    return fd


def sha256_file(path: Path | str, max_bytes: int = MAX_HASH_FILE_BYTES) -> str:
    """Stream SHA-256 of a regular file up to max_bytes without blocking.

    Follows symlinks to regular files (such as soname or venv links); symlinks
    to FIFOs, devices, or directories are refused after fstat.
    """
    limit_bytes = _validate_max_bytes(max_bytes)
    raw_path = _validate_fs_path(path, label="input path")
    fd = _open_regular_readonly(raw_path, limit_bytes)
    try:
        h = hashlib.sha256()
        total = 0
        read_cap = limit_bytes + 1
        while total < read_cap:
            want = min(_HASH_READ_CHUNK, read_cap - total)
            chunk = os.read(fd, want)
            if not chunk:
                break
            total += len(chunk)
            if total > limit_bytes:
                raise ValueError(f"file exceeds {limit_bytes} bytes: {raw_path}")
            h.update(chunk)
        return h.hexdigest()
    finally:
        os.close(fd)


def live_boot_id(
    path: Path | str = BOOT_ID_PATH,
    max_bytes: int = MAX_BOOT_ID_BYTES,
) -> str:
    """Read the Linux kernel boot ID with a small non-blocking regular-file cap."""
    try:
        limit_bytes = _validate_max_bytes(max_bytes)
        raw_path = _validate_fs_path(path, label="boot_id path")
        fd = _open_regular_readonly(raw_path, limit_bytes)
        try:
            parts: list[bytes] = []
            total = 0
            read_cap = limit_bytes + 1
            while total < read_cap:
                want = min(_HASH_READ_CHUNK, read_cap - total)
                chunk = os.read(fd, want)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit_bytes:
                    return ""
                parts.append(chunk)
        finally:
            os.close(fd)
        return b"".join(parts).decode("utf-8").strip()
    except (OSError, ValueError):
        return ""


def _validate_positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(
            f"{name} must be a finite positive number, got {value!r}"
        )
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a finite positive number, got {value!r}"
        ) from exc
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(
            f"{name} must be a finite positive number, got {value!r}"
        )
    return num


def _positive_finite_float_arg(name: str):
    def _parse(raw: str) -> float:
        try:
            return _validate_positive_finite(raw, name)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
    return _parse


def _parse_out_dir(raw: str) -> Path:
    try:
        validated = _validate_fs_path(raw, label="--out path")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return Path(validated)


def _format_receipt(result: dict) -> str:
    return json.dumps(result, indent=2, default=str, allow_nan=False) + "\n"


def _write_text_atomic(path: Path | str, text: str) -> None:
    """Write text to path via a unique sibling temp file inside a pinned dir_fd.

    Behavioral differences from Path.write_text:
    - Refuses existing symlinks (ELOOP), directories (EISDIR), and non-regular
      files such as FIFOs, sockets, or devices (EINVAL) before staging rather
      than following symlinks or blocking on FIFOs.
    - Stages into a unique sibling temp file created with mode 0o666 (masked by
      the process umask, matching Path.write_text), fsyncs, closes before
      atomic os.replace, and unlinks only its own temp file on error. Replacing
      an existing regular file replaces its inode rather than preserving prior
      permissions or hard links.
    - Requires read, search, and write permission on the parent directory
      (O_RDONLY | O_DIRECTORY) and temporary space for one copy of the file.

    Threat model non-goal:
    - Defending against a hostile co-writer who already has write permission on
      the output directory is an explicit non-goal; such a writer could unlink
      or replace the receipt directly after os.replace regardless of staging.
    """
    if not isinstance(text, str):
        raise TypeError(f"output text must be str, got {type(text).__name__}")
    try:
        raw = _validate_fs_path(path, label="output path")
    except ValueError as exc:
        raise OSError(errno.EINVAL, str(exc), str(path)) from exc
    parent_str, name = os.path.split(raw)
    if not name or name in (".", ".."):
        raise OSError(errno.EINVAL, "invalid output path", raw)
    parent = parent_str or "."
    payload = text.encode("utf-8")

    dir_fd = os.open(
        parent,
        os.O_RDONLY | _O_DIRECTORY | _O_NONBLOCK | _O_CLOEXEC,
    )
    try:
        try:
            dst_st = os.lstat(name, dir_fd=dir_fd)
        except FileNotFoundError:
            dst_st = None
        if dst_st is not None:
            if stat.S_ISLNK(dst_st.st_mode):
                raise OSError(
                    errno.ELOOP,
                    "refusing to overwrite symlink",
                    raw,
                )
            if stat.S_ISDIR(dst_st.st_mode):
                raise OSError(
                    errno.EISDIR,
                    os.strerror(errno.EISDIR),
                    raw,
                )
            if not stat.S_ISREG(dst_st.st_mode):
                raise OSError(
                    errno.EINVAL,
                    "refusing to overwrite non-regular file",
                    raw,
                )

        open_flags = (
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC
        )
        fd: int | None = None
        tmp_name: str | None = None
        for _ in range(16):
            candidate = f".wheel_card_row.{secrets.token_hex(8)}.tmp"
            try:
                fd = os.open(candidate, open_flags, 0o666, dir_fd=dir_fd)
            except FileExistsError:
                continue
            tmp_name = candidate
            break
        if fd is None or tmp_name is None:
            raise OSError(
                errno.EEXIST,
                "cannot create unique temp output",
                raw,
            )

        try:
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise OSError(
                        errno.EINVAL,
                        "staged output is not a regular file",
                        raw,
                    )
                view = memoryview(payload)
                written = 0
                while written < len(view):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError(
                            errno.EIO,
                            "short write while staging output",
                            raw,
                        )
                    written += n
                os.fsync(fd)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.close(fd)
                raise
            # Close before publication so delayed close errors abort cleanly
            # without replacing an existing receipt.
            os.close(fd)
            os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name, dir_fd=dir_fd)
            raise
    finally:
        os.close(dir_fd)


def _write_receipt(path: Path | str, result: dict) -> None:
    _write_text_atomic(path, _format_receipt(result))


def check_guard() -> None:
    """Card rule: deferral off. An explicit non-zero setting is a hard stop;
    an unset variable is pinned to 0 in-process before the cell runs."""
    defer = os.environ.get("MLX_OMARCHY_DEFER_TOKENS")
    if defer is None:
        os.environ["MLX_OMARCHY_DEFER_TOKENS"] = "0"
    elif defer != "0":
        raise SystemExit(
            f"REFUSED: MLX_OMARCHY_DEFER_TOKENS={defer!r}; card cells run with =0. "
            "Re-run inside `env MLX_OMARCHY_DEFER_TOKENS=0 ...`.")


def _decode_window(with_stream):
    """One rep's (ids, window-start) for the decode leg.

    generate_step in mlx-lm today stops only at max_tokens, but a future
    mlx-lm that ends its stream at EOS (or any other early stop) would
    leave a short window. Guard for that: a short stream is a card
    refusal, not an assert - the rate formula assumes the full
    inter-token window, and a bare AssertionError killed the run with
    no receipt either way."""
    try:
        first, _ = next(with_stream)
    except StopIteration:
        raise SystemExit(
            "decode stream produced no tokens; the card needs the full "
            f"{DECODE_TOKENS}-token window for a comparable rate") from None
    t0 = perf_counter()
    seq = [int(first)]
    seq.extend(int(t) for t, _ in islice(with_stream, DECODE_TOKENS - 1))
    if len(seq) != DECODE_TOKENS:
        raise SystemExit(
            f"decode stream ended after {len(seq)} of {DECODE_TOKENS} "
            "tokens; the card needs the full window for a comparable rate")
    return seq, t0


def run_cell(model_label: str, ctx: int, out_dir: Path, local_only: bool) -> dict:
    check_guard()
    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mlx_lm import load
    from mlx_lm.generate import generate_step
    from mlx_lm.models.cache import make_prompt_cache

    mx.set_default_device(mx.gpu)
    repo, revision = MODELS[model_label]
    snap = Path(snapshot_download(repo, revision=revision,
                                  local_files_only=local_only))
    model, tokenizer = load(str(snap))
    base = tokenizer.encode(PROMPT)
    if not base:
        raise SystemExit("tokenizer produced no ids for the card prompt")

    core_so = Path(os.path.realpath(mx.__file__)).parent / "lib" / "libmlx.so"
    meta = {
        "runner": "scripts/wheel_card_row.py",
        "runner_sha256": sha256_file(Path(__file__)),
        "repo": repo, "revision": revision, "prompt": PROMPT,
        "device": mx.device_info(), "os": platform.platform(),
        "boot_id": live_boot_id(),
        "defer_tokens": os.environ.get("MLX_OMARCHY_DEFER_TOKENS"),
        "decode_tokens": DECODE_TOKENS, "warmups_discarded": 1, "samples": SAMPLES,
        "core_so_sha256": sha256_file(core_so) if core_so.is_file() else None,
        "mlx_lm": metadata.version("mlx-lm"),
        "mlx": next((metadata.version(d) for d in ("mlx-omarchy", "mlx")
                     if _has(d)), "?"),
    }

    ids = (base * (ctx // len(base) + 1))[:ctx]
    tokens = mx.array(ids)
    result = {**meta, "ctx": ctx, "input_sha256": digest(ids)}
    for mode in ("decode", "prefill"):
        samples, outputs = [], []
        for rep in range(SAMPLES + 1):
            cache = make_prompt_cache(model)
            if mode == "decode":
                with_stream = generate_step(tokens, model,
                                            max_tokens=DECODE_TOKENS,
                                            prompt_cache=cache)
                seq, t0 = _decode_window(with_stream)
                mx.synchronize()
                rate = (DECODE_TOKENS - 1) / (perf_counter() - t0)
            else:
                t0 = perf_counter()
                y = model(tokens[None], cache=cache)
                mx.eval(y)
                rate = ctx / (perf_counter() - t0)
                seq = [int(mx.argmax(y[0, -1]))]
            if rep:
                samples.append(rate)
                outputs.append(seq)
        mid = median(samples)
        result[mode] = {
            "timed_tok_s": samples, "median_tok_s": mid,
            "first_vs_median_pct": 100 * (samples[0] / mid - 1),
            "last_vs_median_pct": 100 * (samples[-1] / mid - 1),
            "output_sha256": [digest(s) for s in outputs],
            "output_ids": outputs,
            "all_outputs_identical": len({digest(s) for s in outputs}) == 1,
        }
        print(f"{mode} {model_label} ctx{ctx}: {mid:.2f} tok/s "
              f"(runs {['%.2f' % s for s in samples]})", flush=True)
    return result


def _has(dist: str) -> bool:
    try:
        metadata.version(dist)
        return True
    except metadata.PackageNotFoundError:
        return False


def mesa_pin() -> str:
    """Best-effort Mesa build pin from the live Vulkan driver, if available."""
    try:
        import mlx.core as mx
        info = str(mx.device_info())
        m = re.search(r"(?:borealis|honeykrisp|mesa)[^\"']*?([0-9a-f]{10,12})\b",
                      info, re.IGNORECASE)
        if m:
            return m.group(1)
    except Exception:
        pass
    return ""


def print_row(machine: str, model_label: str, ctx: int, result: dict,
              macos_decode: float | None, macos_prefill: float | None,
              mesa: str, pr: str) -> None:
    if macos_decode is not None:
        macos_decode = _validate_positive_finite(macos_decode, "macos_decode")
    if macos_prefill is not None:
        macos_prefill = _validate_positive_finite(macos_prefill, "macos_prefill")
    repo, revision = MODELS[model_label]
    dec = result["decode"]["median_tok_s"]
    pre = result["prefill"]["median_tok_s"]
    ids12 = result["decode"]["output_sha256"][0][:12]
    if macos_decode is not None:
        share = dec / macos_decode
        sign = "+" if share >= 1 else "−"
        share_s = f"{share*100:.1f}% ({sign}{abs(share-1)*100:.1f}%)"
    else:
        share_s = "pending"
    mac_dec = f"{macos_decode:.2f} tok/s" if macos_decode is not None else "pending"
    mac_pre = f"{macos_prefill:.2f} tok/s" if macos_prefill is not None else "pending"
    runs = f"{SAMPLES} timed / {SAMPLES}+1 runs"
    print("\nCard row (paste under the Parity card table):\n")
    print(f"| {machine} | `{repo}` (`{revision[:8]}`) | {ctx} | "
          f"{dec:.2f} tok/s | {pre:.2f} tok/s | {mac_dec} | {mac_pre} | "
          f"{share_s} | {runs} | `{ids12}` | {pr or 'pending'} | "
          f"`{mesa or 'pending'}` |")


def make_venv_and_reexec(args) -> None:
    venv = Path(args.venv).resolve()
    py = venv / "bin" / "python3"
    if not py.exists():
        import shutil
        uv = shutil.which("uv")
        print(f"[1/3] venv {venv} ({'uv' if uv else 'venv'})", flush=True)
        if uv:
            subprocess.run([uv, "venv", str(venv)], check=True)
        else:
            subprocess.run([sys.executable, "-m", "venv", str(venv)],
                           check=True)
        pkgs = [str(Path(args.wheel).resolve()), "mlx-lm", "huggingface_hub"]
        print("[2/3] install wheel + mlx-lm", flush=True)
        if uv:
            subprocess.run([uv, "pip", "install", "--python", str(py),
                            "--quiet", *pkgs], check=True)
        else:
            subprocess.run([str(py), "-m", "ensurepip", "--upgrade"],
                           check=True)
            subprocess.run([str(py), "-m", "pip", "install", "--quiet",
                            *pkgs], check=True)
    env = dict(os.environ, MLX_OMARCHY_DEFER_TOKENS="0")
    rest = ["--installed", "--machine", args.machine, "--model", args.model,
            "--ctx", str(args.ctx), "--out", str(args.out)]
    for flag, val in (("--macos-decode", args.macos_decode),
                      ("--macos-prefill", args.macos_prefill),
                      ("--mesa", args.mesa), ("--pr", args.pr)):
        if val is not None and val != "":
            rest += [flag, str(val)]
    if args.local_files_only:
        rest.append("--local-files-only")
    print("[3/3] cell run inside the wheel venv", flush=True)
    os.execve(str(py), [str(py), str(Path(__file__).resolve()), *rest], env)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--wheel", help="path to the mlx-omarchy .whl to qualify "
                     "in a fresh venv")
    src.add_argument("--installed", action="store_true",
                     help="qualify the mlx already importable in this env")
    ap.add_argument("--machine", required=True,
                    help='card "Machine" column, e.g. "M4 Pro MacBook Pro '
                         '14-inch (20-core GPU)"')
    ap.add_argument("--model", choices=sorted(MODELS), default="4b")
    ap.add_argument("--ctx", type=int, choices=CTX_CHOICES, default=512)
    ap.add_argument("--out", type=_parse_out_dir, default=Path("wheel-card-out"))
    ap.add_argument("--venv", default="wheel-card-venv")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--macos-decode",
                    type=_positive_finite_float_arg("--macos-decode"),
                    default=None,
                    help="stock-mlx macOS decode tok/s for the same cell")
    ap.add_argument("--macos-prefill",
                    type=_positive_finite_float_arg("--macos-prefill"),
                    default=None,
                    help="stock-mlx macOS prefill tok/s for the same cell")
    ap.add_argument("--mesa", default="", help="Mesa build pin (auto-detect "
                    "when omitted)")
    ap.add_argument("--pr", default="", help="PR that produced the wheel")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)

    if a.wheel:
        make_venv_and_reexec(a)
        return

    check_guard()
    try:
        a.out.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SystemExit(
            f"ERROR: cannot create output directory {a.out}: {exc}"
        ) from exc
    result = run_cell(a.model, a.ctx, a.out, a.local_files_only)
    stem = f"cardrow-{a.model}-ctx{a.ctx}"
    receipt_path = a.out / f"{stem}.json"
    try:
        _write_receipt(receipt_path, result)
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"ERROR: cannot write receipt {receipt_path}: {exc}"
        ) from exc
    print_row(a.machine, a.model, a.ctx, result,
              a.macos_decode, a.macos_prefill,
              a.mesa or mesa_pin(), a.pr)


if __name__ == "__main__":
    main()
