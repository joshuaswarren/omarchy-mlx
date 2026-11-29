#!/usr/bin/env python3
"""Check the FluidAudio TTS benchmark contract recorded in
docs/fluidaudio-tts-benchmark-contract.md against the pinned upstream
sources.

FluidAudio pin: e0c6103bc87a88d25276cad491c86e757f58c865
MiniMax corpus pin: MiniMaxAI/TTS-Multilingual-Test-Set @
cb416f0ac3658da0577e97873065e19fe6488917, text/english.txt

Modes:
  corpus   fetch the pinned upstream English file (or read --corpus-file),
           verify its sha256, apply the FluidAudio harness conversion, and
           check the 100 phrases in order against the vendored copy.
  scorer   run the three documented probes through a Python port of the
           published English scorer (TextNormalizer.normalize +
           WERCalculator.calculateWERAndCER + editDistance) and print the
           derived word/character error counts.
  anchors  grep the named timer/scorer anchors out of a FluidAudio
           checkout (--fluidaudio-src).
  all      corpus + scorer (default; offline-safe).
"""
import argparse
import contextlib
import errno
import functools
import hashlib
import http.client
import json
import os
import re
import socket
import stat
import string
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures" / "fluidaudio_tts"

FLUIDAUDIO_COMMIT = "e0c6103bc87a88d25276cad491c86e757f58c865"
MINIMAX_REVISION = "cb416f0ac3658da0577e97873065e19fe6488917"
MINIMAX_ENGLISH_URL = (
    "https://huggingface.co/datasets/MiniMaxAI/TTS-Multilingual-Test-Set"
    f"/resolve/{MINIMAX_REVISION}/text/english.txt"
)
MINIMAX_ENGLISH_SHA256 = "1020375295c73eef7ff66a611885b0ba91aaa2b6d07cfe76ca2332e05f942e30"

MAX_CORPUS_BYTES = 2 * 1024 * 1024
MAX_BRITISH_MAP_BYTES = 2 * 1024 * 1024
MAX_ANCHOR_BYTES = 4 * 1024 * 1024
READ_CHUNK_BYTES = 64 * 1024
HTTP_TIMEOUT_SECONDS = 60
MAX_JSON_DEPTH = 32

# ---------------------------------------------------------------------------
# Corpus conversion — mirrors MinimaxCorpusCommand.convert() (Swift,
# Sources/FluidAudioCLI/Commands/MinimaxCorpusCommand.swift:136-155): trim,
# skip empty, strip "<file>|" at the FIRST pipe, drop empty texts. Order is
# the upstream file order.
# ---------------------------------------------------------------------------


def minimax_phrases(raw: str) -> list:
    out = []
    for raw_line in raw.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if "|" in line:
            text = line.split("|", 1)[1].strip()
        else:
            text = line
        if text:
            out.append(text)
    return out


# ---------------------------------------------------------------------------
# Scorer port — TextNormalizer.normalize (English leaderboard path),
# Sources/FluidAudioCLI/Utils/TextNormalizer.swift:397-606, plus
# convertNumbers (:636-712) and WERCalculator.editDistance (WERCalculator.
# swift:186-248) and calculateWERAndCER (:36-96).
# ---------------------------------------------------------------------------

ADDITIONAL_DIACRITICS = {
    "œ": "oe", "Œ": "OE", "ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE",
    "ß": "ss", "ẞ": "SS", "đ": "d", "Đ": "D", "ð": "d", "Ð": "D",
    "þ": "th", "Þ": "th", "ł": "l", "Ł": "L",
}

ABBREVIATIONS = {
    "mr": "mister", "mrs": "missus", "ms": "miss", "dr": "doctor",
    "prof": "professor", "st": "saint", "jr": "junior", "sr": "senior",
    "esq": "esquire",
    "capt": "captain", "gov": "governor", "ald": "alderman", "gen": "general",
    "sen": "senator", "rep": "representative", "pres": "president",
    "rev": "reverend", "hon": "honorable", "asst": "assistant",
    "assoc": "associate", "lt": "lieutenant", "col": "colonel",
    "vs": "versus", "inc": "incorporated", "ltd": "limited", "co": "company",
    "am": "a m", "pm": "p m", "ad": "ad", "bc": "bc",
}

CONTRACTIONS = {
    "can't": "can not", "won't": "will not", "ain't": "aint",
    "let's": "let us", "n't": " not", "'re": " are", "'ve": " have",
    "'ll": " will", "'d": " would", "'m": " am", "'t": " not", "'s": " is",
    "y'all": "you all", "wanna": "want to", "gonna": "going to",
    "gotta": "got to", "i'ma": "i am going to", "imma": "i am going to",
    "woulda": "would have", "coulda": "could have", "shoulda": "should have",
    "ma'am": "madam",
    "'d been": " had been", "'s been": " has been", "'d gone": " had gone",
    "'s gone": " has gone", "'d done": " had done", "'s got": " has got",
    "it's": "it is", "that's": "that is", "there's": "there is",
    "here's": "here is", "what's": "what is", "where's": "where is",
    "who's": "who is", "how's": "how is", "i'm": "i am", "you're": "you are",
    "we're": "we are", "they're": "they are", "you've": "you have",
    "we've": "we have", "they've": "they have", "i've": "i have",
    "you'll": "you will", "we'll": "we will", "they'll": "they will",
    "i'll": "i will", "you'd": "you would", "we'd": "we would",
    "they'd": "they would", "i'd": "i would", "she's": "she is",
    "he's": "he is", "she'll": "she will", "he'll": "he will",
    "she'd": "she would", "he'd": "he would",
}

# The shared numberWords table the English path applies (TextNormalizer.swift
# :132-185) — it includes the Italian and French entries; the English
# normalizer runs the whole map.
NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100", "thousand": "1000",
    "billion": "1000000000",
    "first": "1st", "second": "2nd", "third": "3rd", "fourth": "4th",
    "fifth": "5th", "sixth": "6th", "seventh": "7th", "eighth": "8th",
    "ninth": "9th", "tenth": "10th", "eleventh": "11th", "twelfth": "12th",
    "thirteenth": "13th", "fourteenth": "14th", "fifteenth": "15th",
    "sixteenth": "16th", "seventeenth": "17th", "eighteenth": "18th",
    "nineteenth": "19th", "twentieth": "20th", "thirtieth": "30th",
    "fortieth": "40th", "fiftieth": "50th", "sixtieth": "60th",
    "seventieth": "70th", "eightieth": "80th", "ninetieth": "90th",
    "hundredth": "100th", "thousandth": "1000th",
    "uno": "1", "due": "2", "tre": "3", "quattro": "4", "cinque": "5",
    "sei": "6", "sette": "7", "otto": "8", "nove": "9", "dieci": "10",
    "undici": "11", "dodici": "12", "tredici": "13", "quattordici": "14",
    "quindici": "15", "sedici": "16", "diciassette": "17", "diciotto": "18",
    "diciannove": "19", "venti": "20", "trenta": "30", "quaranta": "40",
    "cinquanta": "50", "sessanta": "60", "settanta": "70", "ottanta": "80",
    "novanta": "90", "cento": "100", "mila": "1000", "milione": "1000000",
    "milioni": "1000000", "miliardo": "1000000000", "miliardi": "1000000000",
    "primo": "1st", "secondo": "2nd", "terzo": "3rd", "quarto": "4th",
    "quinto": "5th", "sesto": "6th", "settimo": "7th", "ottavo": "8th",
    "nono": "9th", "decimo": "10th", "undicesimo": "11th", "dodicesimo": "12th",
    "tredicesimo": "13th", "quattordicesimo": "14th", "quindicesimo": "15th",
    "sedicesimo": "16th", "diciassettesimo": "17th", "diciottesimo": "18th",
    "diciannovesimo": "19th", "ventesimo": "20th", "trentesimo": "30th",
    "centesimo": "100th",
    "zéro": "0", "un": "1", "deux": "2", "trois": "3", "quatre": "4",
    "cinq": "5", "six": "6", "sept": "7", "huit": "8", "neuf": "9",
    "dix": "10", "onze": "11", "douze": "12", "treize": "13", "quatorze": "14",
    "quinze": "15", "seize": "16", "dix-sept": "17", "dix-huit": "18",
    "dix-neuf": "19", "vingt": "20", "trente": "30", "quarante": "40",
    "cinquante": "50", "soixante": "60", "soixante-dix": "70",
    "quatre-vingts": "80", "quatre-vingt-dix": "90", "cent": "100",
    "mille": "1000", "million": "1000000", "millions": "1000000",
    "milliard": "1000000000", "milliards": "1000000000",
    "premier": "1st", "première": "1st", "deuxième": "2nd", "troisième": "3rd",
    "quatrième": "4th", "cinquième": "5th", "sixième": "6th",
    "septième": "7th", "huitième": "8th", "neuvième": "9th",
    "dixième": "10th", "onzième": "11th", "douzième": "12th",
    "treizième": "13th", "quatorzième": "14th", "quinzième": "15th",
    "seizième": "16th", "dix-septième": "17th", "dix-huitième": "18th",
    "dix-neuvième": "19th", "vingtième": "20th", "trentième": "30th",
    "centième": "100th",
}

NUMBER_VALUES = {
    "zero": 0, "oh": 0,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

MULTIPLIERS = {
    "hundred": 100,
    "thousand": 1000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}


def _longest_key_first(table: dict) -> list:
    # Swift: sorted(by: longestKeyFirst) — key length desc, lexical asc.
    return sorted(table.items(), key=lambda kv: (-len(kv[0]), kv[0]))


def _is_number_word(word: str) -> bool:
    return word in NUMBER_VALUES or word in MULTIPLIERS


def _parse_number_sequence(words: list) -> str:
    results = []
    current_sum = 0
    last_scale = 0
    for word in words:
        val = NUMBER_VALUES.get(word, MULTIPLIERS.get(word, 0))
        is_multiplier = word in MULTIPLIERS
        if is_multiplier:
            if current_sum == 0:
                current_sum = 1
            current_sum *= val
            last_scale = val
        else:
            if current_sum == 0:
                current_sum = val
                last_scale = 1
            else:
                can_merge = False
                if last_scale >= 100 and val < last_scale:
                    can_merge = True
                elif (
                    last_scale == 1
                    and current_sum % 100 >= 20
                    and current_sum % 10 == 0
                    and val < 10
                ):
                    can_merge = True
                if can_merge:
                    current_sum += val
                    last_scale = 1
                else:
                    results.append(str(current_sum))
                    current_sum = val
                    last_scale = 1
    if current_sum > 0:
        results.append(str(current_sum))
    return " ".join(results)


def convert_numbers(text: str) -> str:
    words = text.split()
    result = []
    current = []
    for word in words:
        if _is_number_word(word):
            current.append(word)
        else:
            if current:
                result.append(_parse_number_sequence(current))
                current = []
            result.append(word)
    if current:
        result.append(_parse_number_sequence(current))
    return " ".join(result)


def normalize(text: str, british_map: dict) -> str:
    """Port of TextNormalizer.normalize (English path)."""
    t = text.lower()
    for british, american in _longest_key_first(british_map):
        t = re.sub(r"\b" + re.escape(british) + r"\b", american, t)
    for abbrev, expansion in _longest_key_first(ABBREVIATIONS):
        t = re.sub(r"\b" + abbrev + r"\b", expansion, t)
    t = re.sub(r"[<\[].*?[>\]]", "", t)
    t = re.sub(r"\([^)]+?\)", "", t)
    t = re.sub(r"\b(hmm|mm|mhm|mmm|uh|um)\b", "", t)
    t = re.sub(r"\b[a-z]{1,2}-\s+", "", t)
    t = t.replace(" '", "'")
    t = t.replace(" and a half", " point five")
    t = re.sub(r"([a-z])([0-9])", r"\1 \2", t)
    t = re.sub(r"([0-9])([a-z])", r"\1 \2", t)
    t = re.sub(r"([0-9])\s+(st|nd|rd|th|s)\b", r"\1\2", t)
    t = "".join(ADDITIONAL_DIACRITICS.get(ch, ch) for ch in t)
    t = t.replace("$", " dollar ").replace("&", " and ").replace("%", " percent ")
    t = re.sub(r"[^\w\s']", " ", t)
    for contraction, expansion in _longest_key_first(CONTRACTIONS):
        t = t.replace(contraction, expansion)
    t = convert_numbers(t)
    for word, digit in _longest_key_first(NUMBER_WORDS):
        t = re.sub(r"\b" + word + r"\b", digit, t)
    t = re.sub(r"(\d),(\d)", r"\1\2", t)
    t = re.sub(r"\.([^0-9]|$)", r" \1", t)
    t = t.replace("a d", "ad")
    t = re.sub(r"\b(\d{1,2})\s+(\d{2})\s+(am|pm)\b", r"\1 \2 \3", t)
    t = t.replace("€", " euro ").replace("£", " pound ").replace("¥", " yen ")
    t = t.replace("©", " copyright ").replace("®", " registered ").replace("™", " trademark ")
    t = re.sub(r"[.$¢€£]([^0-9])", r" \1", t)
    t = re.sub(r"([^0-9])%", r"\1 ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def edit_distance(seq1: list, seq2: list) -> dict:
    """Levenshtein with the scorer's S/I/D backtrace (WERCalculator.swift:186)."""
    m, n = len(seq1), len(seq2)
    if m == 0:
        return {"total": n, "insertions": 0, "deletions": n, "substitutions": 0}
    if n == 0:
        return {"total": m, "insertions": m, "deletions": 0, "substitutions": 0}
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    i, j = m, n
    insertions = deletions = substitutions = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and seq1[i - 1] == seq2[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            substitutions += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            insertions += 1
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            deletions += 1
            j -= 1
        else:
            break
    return {
        "total": dp[m][n],
        "insertions": insertions,
        "deletions": deletions,
        "substitutions": substitutions,
    }


def wer_and_cer(hypothesis: str, reference: str, british_map: dict) -> dict:
    """Port of WERCalculator.calculateWERAndCER (:36-96)."""
    hyp = normalize(hypothesis, british_map)
    ref = normalize(reference, british_map)
    hyp_words = [w for w in hyp.split() if w]
    ref_words = [w for w in ref.split() if w]
    word_dist = edit_distance(hyp_words, ref_words)
    wer = 0.0 if not ref_words else word_dist["total"] / len(ref_words)
    hyp_chars = list(hyp.replace(" ", ""))
    ref_chars = list(ref.replace(" ", ""))
    char_dist = edit_distance(hyp_chars, ref_chars)
    cer = 0.0 if not ref_chars else char_dist["total"] / len(ref_chars)
    return {
        "wer": wer,
        "cer": cer,
        "word_errors": word_dist,
        "char_errors": char_dist,
        "ref_words": len(ref_words),
        "ref_chars": len(ref_chars),
        "normalized_hypothesis": hyp,
        "normalized_reference": ref,
    }


# ---------------------------------------------------------------------------
# Probes from the audit: a numeric phrase, punctuation, an empty transcript.
# ---------------------------------------------------------------------------

PROBES = [
    {
        "name": "numeric phrase",
        # Corpus line 13 (digit-bearing MiniMax English line) against a
        # hypothesis that spells the year out as words.
        "reference": (
            "The Harris campaign has said this “is not what she is "
            "proposing or running on” in the 2024 election."
        ),
        "hypothesis": (
            "The Harris campaign has said this is not what she is "
            "proposing or running on in the two thousand twenty four election."
        ),
    },
    {
        "name": "numeric mismatch",
        # Same corpus line 13, hypothesis reads the wrong year — pins the
        # substitution path after identical normalization.
        "reference": (
            "The Harris campaign has said this “is not what she is "
            "proposing or running on” in the 2024 election."
        ),
        "hypothesis": (
            "The Harris campaign has said this is not what she is "
            "proposing or running on in the 2025 election."
        ),
    },
    {
        "name": "punctuation",
        "reference": "I guess it comes down a simple choice. Get busy living or get busy dying.",
        "hypothesis": "i guess it comes down a simple choice get busy living or get busy dying",
    },
    {
        "name": "empty transcript",
        "reference": "I guess it comes down a simple choice.",
        "hypothesis": "",
    },
]


class ContractReadError(ValueError):
    """Raised when a local input or remote corpus fails bounded read or validation."""

    def __init__(self, message: str, *, missing: bool = False) -> None:
        super().__init__(message)
        self.missing = missing


def _mode_kind(mode: int) -> str:
    if stat.S_ISDIR(mode):
        return "directory"
    if stat.S_ISFIFO(mode):
        return "fifo"
    if stat.S_ISCHR(mode):
        return "character device"
    if stat.S_ISBLK(mode):
        return "block device"
    if stat.S_ISSOCK(mode):
        return "socket"
    if stat.S_ISREG(mode):
        return "regular file"
    return "non-regular file"


def _os_open_checked(
    raw_path: str, flags: int, display_path: str, *, dir_fd: int | None = None
) -> int:
    if "\x00" in raw_path:
        raise ContractReadError(f"invalid path with NUL byte: {display_path!r}")
    try:
        if dir_fd is None:
            return os.open(raw_path, flags)
        return os.open(raw_path, flags, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            raise ContractReadError(f"missing path: {display_path}", missing=True) from exc
        if exc.errno in (errno.ELOOP, getattr(errno, "EMLINK", -1)):
            raise ContractReadError(f"refusing symlink: {display_path}") from exc
        if exc.errno == errno.EISDIR:
            raise ContractReadError(
                f"refusing non-regular file (directory): {display_path}"
            ) from exc
        if exc.errno in (errno.EACCES, errno.EPERM):
            raise ContractReadError(
                f"unreadable path: {display_path} ({exc.strerror or exc})"
            ) from exc
        raise ContractReadError(
            f"cannot open {display_path}: {exc.strerror or exc}"
        ) from exc
    except ValueError as exc:
        raise ContractReadError(f"invalid path {display_path!r}: {exc}") from exc


def _read_regular_fd(fd: int, max_bytes: int, display_path: str) -> bytes:
    if max_bytes < 0:
        os.close(fd)
        raise ValueError("max_bytes must be non-negative")
    try:
        try:
            st = os.fstat(fd)
        except OSError as exc:
            raise ContractReadError(
                f"cannot stat {display_path}: {exc.strerror or exc}"
            ) from exc
        if not stat.S_ISREG(st.st_mode):
            raise ContractReadError(
                f"refusing non-regular file ({_mode_kind(st.st_mode)}): {display_path}"
            )
        if st.st_size > max_bytes:
            raise ContractReadError(
                f"file exceeds {max_bytes} bytes ({st.st_size} bytes): {display_path}"
            )
        chunks: list[bytes] = []
        total = 0
        limit = max_bytes + 1
        while total < limit:
            want = min(READ_CHUNK_BYTES, limit - total)
            try:
                chunk = os.read(fd, want)
            except InterruptedError:
                continue
            except BlockingIOError as exc:
                raise ContractReadError(
                    f"non-blocking read would block: {display_path}"
                ) from exc
            except OSError as exc:
                raise ContractReadError(
                    f"read error on {display_path}: {exc.strerror or exc}"
                ) from exc
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                raise ContractReadError(
                    f"file exceeds {max_bytes} bytes: {display_path}"
                )
        return b"".join(chunks)
    finally:
        os.close(fd)


def _read_regular_bytes(
    path: os.PathLike[str] | str,
    *,
    max_bytes: int,
    display_path: str | None = None,
    dir_fd: int | None = None,
) -> bytes:
    if max_bytes < 0:
        raise ValueError("max_bytes must be non-negative")
    raw = os.fsdecode(path)
    label = display_path if display_path is not None else raw
    if not raw:
        raise ContractReadError("empty path")
    if raw.endswith("/"):
        raise ContractReadError(f"refusing non-regular file (directory path): {label}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOCTTY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    fd = _os_open_checked(raw, flags, label, dir_fd=dir_fd)
    return _read_regular_fd(fd, max_bytes, label)


def _decode_utf8(raw_bytes: bytes, display_path: str) -> str:
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ContractReadError(
            f"invalid UTF-8 in {display_path}: {exc.reason} at byte {exc.start}"
        ) from exc


def _read_regular_text(
    path: os.PathLike[str] | str,
    *,
    max_bytes: int,
    display_path: str | None = None,
    dir_fd: int | None = None,
) -> str:
    label = display_path if display_path is not None else os.fsdecode(path)
    return _decode_utf8(
        _read_regular_bytes(path, max_bytes=max_bytes, display_path=label, dir_fd=dir_fd),
        label,
    )


def _open_directory_fd(
    path: os.PathLike[str] | str,
    display_path: str | None = None,
    *,
    dir_fd: int | None = None,
) -> int:
    raw = os.fsdecode(path)
    label = display_path if display_path is not None else raw
    if not raw:
        raise ContractReadError("empty path")
    if dir_fd is None:
        stripped = raw.rstrip("/")
        raw = stripped if stripped else "/"
    # Omit O_DIRECTORY so Linux returns ELOOP (not ENOTDIR) on symlinked dirs;
    # O_NONBLOCK + O_NOCTTY + fstat(S_ISDIR) immediately rejects FIFOs/devices.
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOCTTY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    fd = _os_open_checked(raw, flags, label, dir_fd=dir_fd)
    try:
        st = os.fstat(fd)
    except OSError as exc:
        os.close(fd)
        raise ContractReadError(
            f"cannot stat {label}: {exc.strerror or exc}"
        ) from exc
    if not stat.S_ISDIR(st.st_mode):
        os.close(fd)
        raise ContractReadError(
            f"refusing non-directory ({_mode_kind(st.st_mode)}): {label}"
        )
    return fd


def _read_regular_text_under(root_fd: int, rel: str, *, max_bytes: int) -> str:
    parts = Path(rel).parts
    if not parts or any(p in ("", ".", "..") or "/" in p or "\\" in p for p in parts):
        raise ContractReadError(f"invalid relative anchor path: {rel}")
    cur_fd = root_fd
    try:
        for part in parts[:-1]:
            next_fd = _open_directory_fd(part, display_path=rel, dir_fd=cur_fd)
            if cur_fd != root_fd:
                os.close(cur_fd)
            cur_fd = next_fd
        return _read_regular_text(
            parts[-1], max_bytes=max_bytes, display_path=rel, dir_fd=cur_fd
        )
    finally:
        if cur_fd != root_fd:
            os.close(cur_fd)


def _validate_https_url(url: str) -> None:
    if not isinstance(url, str) or not url:
        raise ContractReadError("empty fetch URL")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise ContractReadError(
            f"refusing URL with control/whitespace characters: {url!r}"
        )
    try:
        parsed = urllib.parse.urlsplit(url)
        _ = parsed.port
    except ValueError as exc:
        raise ContractReadError(f"invalid URL {url!r}: {exc}") from exc
    if parsed.scheme != "https":
        raise ContractReadError(
            f"refusing non-https URL scheme {parsed.scheme!r}: {url}"
        )
    if not parsed.netloc or not parsed.hostname:
        raise ContractReadError(f"refusing https URL without host: {url}")


def _first_header(headers, name: str) -> str | None:
    if headers is None:
        return None
    get = getattr(headers, "get", None)
    if callable(get):
        val = get(name)
        if val is not None:
            return val
    low = name.lower()
    items = getattr(headers, "items", None)
    if callable(items):
        for k, v in items():
            if isinstance(k, str) and k.lower() == low:
                return v
    return None


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, *, deadline: float | None = None) -> None:
        super().__init__()
        self._deadline = deadline

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            _validate_https_url(newurl)
        except ContractReadError:
            if fp is not None:
                fp.close()
            raise
        return super().redirect_request(req, fp, code, msg, headers, newurl)

    def http_error_302(self, req, fp, code, msg, headers):
        raw_loc = _first_header(headers, "location")
        if raw_loc is None:
            raw_loc = _first_header(headers, "uri")
        if raw_loc is None:
            return None
        if not isinstance(raw_loc, str) or not raw_loc:
            if fp is not None:
                fp.close()
            raise ContractReadError("empty redirect Location header")
        if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_loc):
            if fp is not None:
                fp.close()
            raise ContractReadError(
                f"refusing redirect Location with control/whitespace characters: {raw_loc!r}"
            )
        try:
            parts = urllib.parse.urlsplit(raw_loc)
        except ValueError as exc:
            if fp is not None:
                fp.close()
            raise ContractReadError(
                f"invalid redirect Location {raw_loc!r}: {exc}"
            ) from exc
        if parts.scheme not in ("https", ""):
            if fp is not None:
                fp.close()
            raise ContractReadError(
                f"refusing non-https redirect scheme {parts.scheme!r}: {raw_loc}"
            )
        if (parts.scheme == "https" or raw_loc.startswith("//")) and (
            not parts.netloc or not parts.hostname
        ):
            if fp is not None:
                fp.close()
            raise ContractReadError(
                f"refusing redirect Location without host: {raw_loc!r}"
            )
        try:
            quoted_loc = urllib.parse.quote(
                raw_loc, encoding="iso-8859-1", safe=string.punctuation
            )
        except UnicodeEncodeError as exc:
            if fp is not None:
                fp.close()
            raise ContractReadError(
                f"invalid non-Latin-1 redirect Location {raw_loc!r}: {exc}"
            ) from exc
        newurl = urllib.parse.urljoin(req.full_url, quoted_loc)
        new = self.redirect_request(req, fp, code, msg, headers, newurl)
        if new is None:
            return None

        visited = getattr(req, "redirect_dict", None)
        if visited is None:
            visited = {}
        new.redirect_dict = req.redirect_dict = visited
        if (
            visited.get(newurl, 0) >= self.max_repeats
            or sum(visited.values()) >= self.max_redirections
        ):
            if fp is not None:
                fp.close()
            raise ContractReadError(f"too many redirects fetching {req.full_url}")
        visited[newurl] = visited.get(newurl, 0) + 1

        if self._deadline is not None:
            remaining = self._deadline - time.monotonic()
            if remaining <= 0:
                if fp is not None:
                    fp.close()
                raise ContractReadError(f"fetch deadline exceeded fetching {req.full_url}")
            hop_timeout = remaining
        else:
            hop_timeout = getattr(req, "timeout", None)
            if hop_timeout is None:
                hop_timeout = HTTP_TIMEOUT_SECONDS

        # Close the redirect response without calling unbounded fp.read().
        if fp is not None:
            fp.close()
        return self.parent.open(new, timeout=hop_timeout)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _shutdown_socket(sock: object) -> None:
    shutdown = getattr(sock, "shutdown", None)
    if callable(shutdown):
        try:
            shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


class _FetchWatchdog:
    """Tracks active fetch sockets and shuts them down when aborted on timeout."""

    def __init__(self) -> None:
        self.expired = threading.Event()
        self._lock = threading.Lock()
        self._sockets: list[object] = []

    def register_socket(self, sock: object) -> None:
        if sock is None:
            return
        with self._lock:
            if self.expired.is_set():
                _shutdown_socket(sock)
                return
            if sock not in self._sockets:
                self._sockets.append(sock)

    def abort(self) -> None:
        with self._lock:
            self.expired.set()
            socks = list(self._sockets)
            self._sockets.clear()
        for sock in socks:
            _shutdown_socket(sock)

    def clear(self) -> None:
        with self._lock:
            self._sockets.clear()


def _create_bounded_connection(
    address,
    timeout,
    source_address,
    *,
    deadline: float | None,
    watchdog: _FetchWatchdog | None,
):
    host, port = address
    err: OSError | None = None
    for af, socktype, proto, _canonname, sa in socket.getaddrinfo(
        host, port, 0, socket.SOCK_STREAM
    ):
        if watchdog is not None and watchdog.expired.is_set():
            raise TimeoutError("fetch deadline exceeded")
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("fetch deadline exceeded")
            step_timeout = rem
        else:
            step_timeout = timeout
        sock = None
        try:
            sock = socket.socket(af, socktype, proto)
            if watchdog is not None:
                watchdog.register_socket(sock)
                if watchdog.expired.is_set():
                    raise TimeoutError("fetch deadline exceeded")
            if step_timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                sock.settimeout(step_timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sa)
            err = None
            return sock
        except OSError as exc:
            err = exc
            if sock is not None:
                sock.close()
    if err is not None:
        raise err
    raise OSError("getaddrinfo returns an empty list")


def _wrap_tls_socket(
    context,
    raw_sock,
    server_hostname: str | None,
    *,
    deadline: float | None,
    watchdog: _FetchWatchdog | None,
):
    if watchdog is not None and watchdog.expired.is_set():
        raw_sock.close()
        raise TimeoutError("fetch deadline exceeded")
    if deadline is not None and (deadline - time.monotonic()) <= 0:
        raw_sock.close()
        raise TimeoutError("fetch deadline exceeded")
    try:
        ssl_sock = context.wrap_socket(
            raw_sock,
            server_hostname=server_hostname,
            do_handshake_on_connect=False,
        )
    except BaseException:
        raw_sock.close()
        raise
    try:
        if watchdog is not None:
            watchdog.register_socket(ssl_sock)
            if watchdog.expired.is_set():
                raise TimeoutError("fetch deadline exceeded")
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("fetch deadline exceeded")
            ssl_sock.settimeout(rem)
        ssl_sock.do_handshake()
        return ssl_sock
    except BaseException:
        ssl_sock.close()
        raise


class _DeadlineHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(
        self,
        *,
        deadline: float | None = None,
        watchdog: _FetchWatchdog | None = None,
    ) -> None:
        super().__init__()
        self._deadline = deadline
        self._watchdog = watchdog

    def https_open(self, req):
        deadline = self._deadline
        watchdog = self._watchdog
        if deadline is None and watchdog is None:
            return self.do_open(
                http.client.HTTPSConnection, req, context=self._context
            )

        def _make_conn(host, **kwargs):
            class _BoundedHTTPSConnection(http.client.HTTPSConnection):
                def connect(self_conn):
                    if watchdog is not None and watchdog.expired.is_set():
                        raise TimeoutError("fetch deadline exceeded")
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise TimeoutError("fetch deadline exceeded")
                        self_conn.timeout = rem
                    http.client.HTTPConnection.connect(self_conn)
                    server_hostname = (
                        self_conn._tunnel_host
                        if self_conn._tunnel_host
                        else self_conn.host
                    )
                    self_conn.sock = _wrap_tls_socket(
                        self_conn._context,
                        self_conn.sock,
                        server_hostname,
                        deadline=deadline,
                        watchdog=watchdog,
                    )

            conn = _BoundedHTTPSConnection(host, **kwargs)
            # Install on the instance after __init__ because HTTPConnection.__init__
            # assigns self._create_connection = socket.create_connection.
            conn._create_connection = functools.partial(
                _create_bounded_connection,
                deadline=deadline,
                watchdog=watchdog,
            )
            return conn

        return self.do_open(_make_conn, req, context=self._context)


def _build_https_opener(
    *,
    deadline: float | None = None,
    watchdog: _FetchWatchdog | None = None,
) -> urllib.request.OpenerDirector:
    https_proxies = {
        k: v
        for k, v in urllib.request.getproxies().items()
        if k.lower() == "https"
    }
    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.ProxyHandler(https_proxies),
        urllib.request.UnknownHandler(),
        _DeadlineHTTPSHandler(deadline=deadline, watchdog=watchdog),
        urllib.request.HTTPDefaultErrorHandler(),
        _HttpsOnlyRedirectHandler(deadline=deadline),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(handler)
    return opener


def _extract_response_socket(resp) -> object:
    fp = getattr(resp, "fp", None)
    raw = getattr(fp, "raw", None)
    return getattr(raw, "_sock", None)


def _apply_remaining_timeout(resp, remaining: float) -> None:
    setter = getattr(resp, "settimeout", None)
    if callable(setter):
        try:
            setter(remaining)
        except OSError:
            pass
        return
    sock = _extract_response_socket(resp)
    sock_setter = getattr(sock, "settimeout", None)
    if callable(sock_setter):
        try:
            sock_setter(remaining)
        except OSError:
            pass


def _fetch_https_bytes_sync(
    url: str,
    *,
    max_bytes: int,
    timeout: float,
    deadline: float,
    watchdog: _FetchWatchdog,
) -> bytes:
    opener = _build_https_opener(deadline=deadline, watchdog=watchdog)
    try:
        resp = opener.open(url, timeout=timeout)
    except ContractReadError:
        raise
    except urllib.error.HTTPError as exc:
        try:
            exc.close()
        except Exception:
            pass
        if watchdog.expired.is_set() or time.monotonic() > deadline:
            raise ContractReadError(
                f"fetch deadline exceeded ({timeout}s): {url}"
            ) from exc
        raise ContractReadError(
            f"HTTP {exc.code} fetching {url}: {exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        if watchdog.expired.is_set() or time.monotonic() > deadline:
            raise ContractReadError(
                f"fetch deadline exceeded ({timeout}s): {url}"
            ) from exc
        raise ContractReadError(
            f"network error fetching {url}: {exc.reason}"
        ) from exc
    except (http.client.HTTPException, TimeoutError, OSError, ValueError) as exc:
        if watchdog.expired.is_set() or time.monotonic() > deadline:
            raise ContractReadError(
                f"fetch deadline exceeded ({timeout}s): {url}"
            ) from exc
        raise ContractReadError(f"fetch error for {url}: {exc}") from exc

    with contextlib.closing(resp):
        watchdog.register_socket(_extract_response_socket(resp))
        if watchdog.expired.is_set() or time.monotonic() > deadline:
            raise ContractReadError(f"fetch deadline exceeded ({timeout}s): {url}")
        geturl = getattr(resp, "geturl", None)
        if callable(geturl):
            final_url = geturl()
            if final_url is not None:
                _validate_https_url(final_url)
        headers = getattr(resp, "headers", None)
        if headers is not None:
            get_all = getattr(headers, "get_all", None)
            raw_cls = get_all("Content-Length") if callable(get_all) else None
            if raw_cls is None:
                single = headers.get("Content-Length")
                raw_cls = [single] if single is not None else []
            for raw_cl in raw_cls:
                if raw_cl is None:
                    continue
                try:
                    declared = int(str(raw_cl).strip())
                except ValueError:
                    continue
                if declared > max_bytes:
                    raise ContractReadError(
                        f"remote corpus Content-Length {declared} exceeds {max_bytes} bytes: {url}"
                    )
        chunks: list[bytes] = []
        total = 0
        limit = max_bytes + 1
        read1 = getattr(resp, "read1", None)
        read_fn = read1 if callable(read1) else resp.read
        try:
            while total < limit:
                remaining = deadline - time.monotonic()
                if watchdog.expired.is_set() or remaining <= 0:
                    raise ContractReadError(
                        f"fetch deadline exceeded ({timeout}s): {url}"
                    )
                _apply_remaining_timeout(resp, remaining)
                chunk = read_fn(min(READ_CHUNK_BYTES, limit - total))
                if watchdog.expired.is_set() or time.monotonic() > deadline:
                    raise ContractReadError(
                        f"fetch deadline exceeded ({timeout}s): {url}"
                    )
                if not chunk:
                    break
                if not isinstance(chunk, (bytes, bytearray)):
                    raise ContractReadError(f"non-bytes HTTP response from {url}")
                chunks.append(bytes(chunk))
                total += len(chunk)
                if total > max_bytes:
                    raise ContractReadError(
                        f"remote corpus exceeds {max_bytes} bytes: {url}"
                    )
        except ContractReadError:
            raise
        except (http.client.HTTPException, TimeoutError, OSError) as exc:
            if watchdog.expired.is_set() or time.monotonic() > deadline:
                raise ContractReadError(
                    f"fetch deadline exceeded ({timeout}s): {url}"
                ) from exc
            raise ContractReadError(f"read error fetching {url}: {exc}") from exc
        return b"".join(chunks)


def _fetch_https_bytes(
    url: str,
    *,
    max_bytes: int = MAX_CORPUS_BYTES,
    timeout: float = HTTP_TIMEOUT_SECONDS,
) -> bytes:
    """Fetch an HTTPS URL with a strict byte cap and wall-clock deadline.

    Runs the fetch in a daemon worker bounded from outside by ``done.wait(timeout)``
    so even stalled DNS resolution cannot block past the deadline, while
    ``watchdog.abort()`` shuts down sockets registered before TCP connect,
    proxy CONNECT, TLS setup, headers, redirects, chunk framing/trailers, and
    body reads.
    """
    if max_bytes < 0:
        raise ValueError("max_bytes must be non-negative")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    _validate_https_url(url)
    deadline = time.monotonic() + timeout
    watchdog = _FetchWatchdog()
    done = threading.Event()
    outcome: dict[str, object] = {}

    def _worker() -> None:
        try:
            outcome["data"] = _fetch_https_bytes_sync(
                url,
                max_bytes=max_bytes,
                timeout=timeout,
                deadline=deadline,
                watchdog=watchdog,
            )
        except BaseException as exc:
            outcome["error"] = exc
        finally:
            done.set()

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()
    try:
        wait_secs = max(0.0, deadline - time.monotonic())
        if not done.wait(wait_secs):
            watchdog.abort()
            raise ContractReadError(f"fetch deadline exceeded ({timeout}s): {url}")
        worker.join(timeout=0.05)
    finally:
        watchdog.clear()
    err = outcome.get("error")
    if isinstance(err, BaseException):
        raise err
    data = outcome.get("data")
    if not isinstance(data, bytes):
        raise ContractReadError(f"fetch worker returned no data for {url}")
    return data


_JSON_SCAN_RE = re.compile(r'\\.|["{\[\]}]')


def _check_json_depth(raw: str, max_depth: int, display_path: str) -> None:
    if raw.count("{") + raw.count("[") <= max_depth:
        return
    depth = 0
    in_string = False
    for match in _JSON_SCAN_RE.finditer(raw):
        tok = match.group(0)
        if in_string:
            if tok == '"':
                in_string = False
        elif tok == '"':
            in_string = True
        elif tok == "{" or tok == "[":
            depth += 1
            if depth > max_depth:
                raise ContractReadError(
                    f"JSON exceeds maximum nesting depth ({max_depth}): {display_path}"
                )
        elif tok == "}" or tok == "]":
            if depth > 0:
                depth -= 1


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"non-standard JSON constant: {token}")


def load_british_map(path: Path | None = None) -> dict[str, str]:
    target = (FIXTURES / "english.json") if path is None else path
    display = os.fsdecode(target)
    raw = _read_regular_text(target, max_bytes=MAX_BRITISH_MAP_BYTES, display_path=display)
    _check_json_depth(raw, MAX_JSON_DEPTH, display)
    try:
        data = json.loads(raw, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ContractReadError(f"invalid JSON in {display}: {exc}") from exc
    if not isinstance(data, dict):
        raise ContractReadError(
            f"expected JSON object in {display}, got {type(data).__name__}"
        )
    for key, val in data.items():
        if not isinstance(key, str) or not isinstance(val, str):
            raise ContractReadError(
                f"expected str -> str mapping in {display}, got "
                f"{type(key).__name__} -> {type(val).__name__} for key {key!r}"
            )
    return data


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def check_corpus(corpus_file: Path | None, fetch: bool) -> int:
    vendored_path = FIXTURES / "minimax_english_cb416f0.txt"
    vendored_read = False
    if corpus_file is not None:
        origin = os.fsdecode(corpus_file)
        try:
            raw_bytes = _read_regular_bytes(
                corpus_file, max_bytes=MAX_CORPUS_BYTES, display_path=origin
            )
            raw = _decode_utf8(raw_bytes, origin)
        except ContractReadError as exc:
            print(f"FAIL corpus ({origin}): {exc}")
            return 1
    elif fetch:
        origin = MINIMAX_ENGLISH_URL
        try:
            raw_bytes = _fetch_https_bytes(
                MINIMAX_ENGLISH_URL,
                max_bytes=MAX_CORPUS_BYTES,
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            raw = _decode_utf8(raw_bytes, origin)
        except ContractReadError as exc:
            print(f"FAIL corpus ({origin}): {exc}")
            return 1
    else:
        origin = "vendored fixture"
        try:
            raw_bytes = _read_regular_bytes(
                vendored_path, max_bytes=MAX_CORPUS_BYTES, display_path=origin
            )
            raw = _decode_utf8(raw_bytes, origin)
        except ContractReadError as exc:
            print(f"FAIL corpus ({origin}): {exc}")
            return 1
        vendored_read = True

    digest = hashlib.sha256(raw_bytes).hexdigest()
    ok = True
    if digest != MINIMAX_ENGLISH_SHA256:
        print(f"FAIL sha256 {digest} != pin {MINIMAX_ENGLISH_SHA256} ({origin})")
        ok = False
    phrases = minimax_phrases(raw)
    if len(phrases) != 100:
        print(f"FAIL phrase count {len(phrases)} != 100 ({origin})")
        ok = False
    if vendored_read:
        expected = phrases
    else:
        try:
            expected_raw = _read_regular_text(
                vendored_path, max_bytes=MAX_CORPUS_BYTES, display_path="vendored fixture"
            )
        except ContractReadError as exc:
            print(f"FAIL corpus (vendored fixture): {exc}")
            return 1
        expected = minimax_phrases(expected_raw)
    for idx, (want, got) in enumerate(zip(expected, phrases), start=1):
        if want != got:
            print(f"FAIL phrase {idx} out of order/different:\n  want: {want}\n  got:  {got}")
            ok = False
            break
    if len(phrases) != len(expected):
        ok = False
    print(
        ("PASS" if ok else "FAIL")
        + f" corpus: {len(phrases)} MiniMax English phrases in pinned order"
        + f" (sha256 {digest[:12]}…, {origin})"
    )
    return 0 if ok else 1


def run_scorer() -> int:
    try:
        british = load_british_map()
    except ContractReadError as exc:
        print(f"FAIL scorer: {exc}")
        return 1
    for probe in PROBES:
        m = wer_and_cer(probe["hypothesis"], probe["reference"], british)
        we, ce = m["word_errors"], m["char_errors"]
        print(
            f"probe[{probe['name']}]: wer={m['wer'] * 100:.2f}% "
            f"(total={we['total']} S={we['substitutions']} I={we['insertions']} "
            f"D={we['deletions']} / ref_words={m['ref_words']}) "
            f"cer={m['cer'] * 100:.2f}% "
            f"(total={ce['total']} S={ce['substitutions']} I={ce['insertions']} "
            f"D={ce['deletions']} / ref_chars={m['ref_chars']})"
        )
        print(f"  ref: {m['normalized_reference']}")
        print(f"  hyp: {m['normalized_hypothesis']}")
    return 0


# Named source anchors at the pinned FluidAudio commit — every metric in the
# doc links to one of these.
ANCHORS = [
    ("Sources/FluidAudioCLI/Commands/MinimaxCorpusCommand.swift", "cb416f0ac3658da0577e97873065e19fe6488917"),
    ("Sources/FluidAudioCLI/Commands/TtsBenchmarkCommand.swift", "let t0 = Date()"),
    ("Sources/FluidAudioCLI/Commands/TtsBenchmarkCommand.swift", "synthesizeStreaming"),
    ("Sources/FluidAudioCLI/Commands/TtsBenchmarkCommand.swift", "ttftMs = Date().timeIntervalSince(t0)"),
    ("Sources/FluidAudioCLI/Commands/TtsBenchmarkCommand.swift", "WERCalculator.calculateWERAndCER"),
    ("Sources/FluidAudioCLI/Utils/WERCalculator.swift", "static func calculateWERAndCER"),
    ("Sources/FluidAudioCLI/Utils/WERCalculator.swift", "private static func editDistance"),
    ("Sources/FluidAudioCLI/Utils/TextNormalizer.swift", "static func normalize(_ text: String)"),
    ("Sources/FluidAudio/TTS/KokoroAne/Pipeline/KokoroAneSynthesizer.swift", "let clock = ContinuousClock()"),
    ("Sources/FluidAudioCLI/Commands/ASR/Parakeet/SlidingWindow/FleursBenchmark.swift", "tree/main"),
    ("Documentation/TTS/Measurements/KokoroV3/comparison.json", "pipeline.synthesize through complete PCM"),
]


def check_anchors(src: Path) -> int:
    try:
        root_fd = _open_directory_fd(src)
    except ContractReadError as exc:
        print(f"FAIL anchor root: {exc}")
        print(f"FAIL anchors: {len(ANCHORS)} source anchors")
        return 1

    ok = True
    cache: dict[str, tuple[str | None, ContractReadError | None]] = {}
    try:
        for rel, needle in ANCHORS:
            if rel not in cache:
                try:
                    cache[rel] = (
                        _read_regular_text_under(root_fd, rel, max_bytes=MAX_ANCHOR_BYTES),
                        None,
                    )
                except ContractReadError as exc:
                    cache[rel] = (None, exc)
            text, err = cache[rel]
            if err is not None:
                if err.missing:
                    print(f"FAIL anchor missing file: {rel}")
                else:
                    print(f"FAIL anchor unreadable ({err}): {rel}")
                ok = False
                continue
            if text is None or needle not in text:
                print(f"FAIL anchor drifted: {rel}: {needle!r}")
                ok = False
    finally:
        os.close(root_fd)
    print(("PASS" if ok else "FAIL") + f" anchors: {len(ANCHORS)} source anchors")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", default="all", choices=["all", "corpus", "scorer", "anchors"])
    ap.add_argument("--corpus-file", type=Path, help="local copy of upstream text/english.txt")
    ap.add_argument("--fetch", action="store_true", help="fetch the pinned upstream corpus over the network")
    ap.add_argument("--fluidaudio-src", type=Path, help="FluidAudio checkout for the anchors mode")
    args = ap.parse_args()

    rc = 0
    if args.mode in ("all", "corpus"):
        rc |= check_corpus(args.corpus_file, args.fetch)
    if args.mode in ("all", "scorer"):
        rc |= run_scorer()
    if args.mode == "anchors":
        if args.fluidaudio_src is None:
            print("anchors mode needs --fluidaudio-src <FluidAudio checkout>")
            return 2
        rc |= check_anchors(args.fluidaudio_src)
    return rc


if __name__ == "__main__":
    sys.exit(main())
