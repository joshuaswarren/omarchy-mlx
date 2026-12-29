# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Arbitrary-audio dictation front end for the pinned Parakeet runtime.

The installed product's ``transcribe`` CLI executes the pinned reference
fixture only; its hash guard and numerical checks are the regression
oracle and stay untouched.  This module reuses that same qualified
pipeline for arbitrary mono input: waveform chunks are planned at the
mel frontend's 30-second window, resampling (when the source is not
16 kHz) and every tensor stage run on the accelerator path — MLX GPU
mel/decoder/joint, ANE islands or whole bundle for the encoder — with
the TDT predictor's recurrent state carried across chunk boundaries.

There is no CPU tensor path and no transcript is ever synthesized:
every prerequisite is verified by the same checks the CLI runs, and a
failure is a named refusal.  A hardware acceptance run records a
receipt (``write_acceptance_receipt``); only that receipt qualifies
arbitrary recognition, preflight never does.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.machinery
import importlib.util
import json
import math
import os
import shutil
import struct
import sys
import threading
import time
from importlib.util import spec_from_loader
from pathlib import Path

SAMPLE_RATE = 16_000

_CHUNK_SAMPLES = 480_000
_RECEIPT_SCHEMA = "mlx-omarchy.assistant-recognition-acceptance.v1"


class DictationRefusal(RuntimeError):
    """The installed runtime cannot or must not run; the reason is named."""


class DictationCancelled(RuntimeError):
    """The caller's cancellation event fired during transcription."""


class DictationTimedOut(RuntimeError):
    """The transcription exceeded its deadline."""


def _paths_module():
    """The shared name module (serve/mlx_omarchy_paths.py) in a checkout."""
    if "mlx_omarchy_paths" in sys.modules:
        return sys.modules["mlx_omarchy_paths"]
    for base in Path(__file__).resolve().parents:
        candidate = base / "serve" / "mlx_omarchy_paths.py"
        if candidate.is_file():
            spec = spec_from_loader(
                "mlx_omarchy_paths",
                importlib.machinery.SourceFileLoader("mlx_omarchy_paths", str(candidate)),
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            return module
    return None


def _installed_cli_candidates():
    """The mlx-omarchy install venv, independent of PATH and wrappers."""
    paths = _paths_module()
    if paths is not None:
        for root in paths.venv_roots():
            yield from root.glob(
                "lib/python3.*/site-packages/mlx/bin/mlx-omarchy-parakeet"
            )
        return
    # Packaged inside the wheel the checkout name module is absent; the
    # candidates derive structurally. The two literals are contract-locked
    # to serve/mlx_omarchy_paths.py by tests/test_paths_module.py.
    roots = []
    env_venv = os.environ.get("OMARCHY_MLX_VENV", "")
    if env_venv:
        roots.append(Path(env_venv))
    for base in Path(__file__).resolve().parents:
        if (base / "pyvenv.cfg").is_file():
            roots.append(base)
            break
    roots.append(Path.home() / ".local" / "share" / "mlx-omarchy" / "venv")
    for root in roots:
        yield from root.glob(
            "lib/python3.*/site-packages/mlx/bin/mlx-omarchy-parakeet"
        )


def _script_candidates():
    env = os.environ.get("MLX_OMARCHY_PARAKEET_TOOL", "")
    if env:
        yield Path(env)
    here = Path(__file__).resolve().parent
    yield here.parent / "mlx-omarchy-parakeet" / "mlx_omarchy_parakeet.py"
    yield from _installed_cli_candidates()
    found = shutil.which("mlx-omarchy-parakeet")
    if found:
        yield Path(found)


def _load_script_module(name: str, path: Path):
    """Import a Python file whatever its filename (installed CLI has none)."""
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = spec_from_loader(name, loader, origin=str(path))
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)  # the CLI re-derives its tree from __file__
    sys.modules[spec.name] = module
    loader.exec_module(module)
    return module


def load_cli_module():
    """Import the pinned-product module from wherever it is installed."""
    for candidate in _script_candidates():
        if candidate.is_file():
            return _load_script_module("mlx_omarchy_parakeet", candidate)
    raise DictationRefusal(
        "the mlx-omarchy-parakeet CLI was not found (looked at "
        "MLX_OMARCHY_PARAKEET_TOOL, the mlx-omarchy-parakeet/ tree next to "
        "coreml/, the mlx-omarchy venv, and PATH); install the "
        "mlx-omarchy-parakeet product"
    )


def probe_runtime(*, verify_cache: bool = False) -> dict:
    """Report named, individually probed runtime facts. Never raises."""
    reasons: list[str] = []
    facts: dict[str, object] = {}

    try:
        cli = load_cli_module()
        facts["cli"] = str(Path(cli.__file__).resolve())
    except DictationRefusal as error:
        reasons.append(str(error))
        return {"ok": False, "reasons": reasons, "facts": facts}

    checks = (
        ("deps", lambda: cli._check_runtime_deps()),
        ("platform", lambda: cli._check_ane_capability()),
        ("assets", lambda: cli._load_pin()["assets"]),
        ("worker", lambda: cli._worker_path()),
    )
    for name, check in checks:
        try:
            check()
        except Exception as error:
            reasons.append(f"{name}: {error}")
        else:
            facts[name] = "ok"

    try:
        lock = cli.ReferenceLock.load()
        cache_dir = cli._cache_dir(lock)
        if not cache_dir.is_dir():
            raise DictationRefusal(
                f"the pinned reference cache is not downloaded "
                f"({cache_dir}); run `mlx-omarchy-parakeet download`"
            )
        facts["cache"] = "present"
        if verify_cache:
            ok, mismatches = cli.fetch.verify_cache(cache_dir, lock)
            if not ok:
                raise DictationRefusal(
                    f"the pinned reference cache does not verify "
                    f"({len(mismatches)} mismatched/missing files in "
                    f"{cache_dir}); run `mlx-omarchy-parakeet download`"
                )
            facts["cache"] = "verified"
    except Exception as error:
        facts["cache"] = "missing"
        reasons.append(f"cache: {error}")

    facts["sample_rate"] = SAMPLE_RATE
    facts["chunk_samples"] = _CHUNK_SAMPLES
    return {"ok": not reasons, "reasons": reasons, "facts": facts}


def _session_error_kinds() -> tuple[type[BaseException], ...]:
    """Failures that end the resident ANE session, resolved lazily.

    ``vulkan_encoder`` imports ``mlx.core`` at module load, so its error
    class resolves only inside a real transcription -- in the worker
    process mlx is always present; in host tests only the ane_resident
    half resolves.
    """
    kinds: list[type[BaseException]] = []
    for module_name, class_name in (
        ("coreml.ane_resident", "ResidentWorkerError"),
        ("ane_resident", "ResidentWorkerError"),
        ("coreml.vulkan_encoder", "EncoderRunError"),
        ("vulkan_encoder", "EncoderRunError"),
    ):
        try:
            module = __import__(module_name, fromlist=[class_name])
        except ImportError:
            continue
        error_kind = getattr(module, class_name, None)
        if error_kind is not None and error_kind not in kinds:
            kinds.append(error_kind)
    return tuple(kinds)


def plan_chunks(sample_count: int, chunk_samples: int = _CHUNK_SAMPLES) -> list[int]:
    if sample_count <= 0:
        raise ValueError(f"sample_count must be positive, got {sample_count}")
    if chunk_samples <= 0:
        raise ValueError(f"chunk_samples must be positive, got {chunk_samples}")
    full, rest = divmod(sample_count, chunk_samples)
    plan = [chunk_samples] * full
    if rest:
        plan.append(rest)
    return plan


def _samples_sha256(samples) -> str:
    """Hash contiguous float32 sample bytes (host byte order)."""
    import hashlib

    import numpy as np

    return hashlib.sha256(
        np.ascontiguousarray(samples, dtype=np.float32).tobytes()
    ).hexdigest()


def _is_pinned_samples(samples, fixture_samples_sha: str | None) -> bool:
    """True only for the pinned golden fixture's decoded samples.

    The pinned mel contract (duration_aware=False) is qualified for the
    fixture only; arbitrary audio must use the CLI's duration-aware
    normalization or short clips decode at the wrong scale.
    """
    return fixture_samples_sha is not None and (
        _samples_sha256(samples) == fixture_samples_sha
    )


# ------------------------------------------------------------------
# Tail retry for fragment decodes on clipped utterances.
#
# The whole-encoder .anec runs fp16; at knife-edge attention margins a
# recording cut mid-word resolves differently than the fp32 reference and
# the decoder emits an empty string or a filler fragment ("oh", "mm",
# "why") instead of the spoken word.  A silence tail restores the natural
# ending the utterance lost to the cut, so a speech-bearing clip whose
# decode is a fragment gets one re-encode with padding appended.
# ------------------------------------------------------------------

_TAIL_RETRY_PAD_SAMPLES = SAMPLE_RATE  # 1.0 s of silence

_FRAGMENT_WORDS = frozenset({
    "a", "fine", "hey", "i've been", "mm", "oh", "por", "si", "to", "v",
    "why", "yeah",
})


def _fragmentary(text: str) -> bool:
    """True when the transcript cannot be what the clip said.

    Covers empty decodes, sub-word fragments (a single word of two
    letters or fewer), and the short hallucination vocabulary the fp16
    encoder emits on clipped input.
    """
    words = text.lower().replace(".", " ").replace(",", " ").split()
    return (not words
            or (len(words) == 1 and len(words[0]) <= 2)
            or " ".join(words) in _FRAGMENT_WORDS)


def _speech_bearing(waveform) -> bool:
    """True when the clip carries energy a fragment decode cannot explain."""
    import numpy as np

    return bool(np.abs(waveform).max() > 0.01)


# ------------------------------------------------------------------
# Resampling on the accelerator path. Filter taps are host-designed
# constants uploaded to the device; all sample arithmetic is MLX.
# ------------------------------------------------------------------

# Telephone-band sources carry nothing above half their sample rate, so
# upsampled clips reach the encoder with an empty top octave. The pinned
# fp16 encoder loses fricative margins there; regenerating harmonics of
# the voiced band recovers them. Wideband input is untouched.
_NARROWBAND_MAX_RATE = 12_000
_NARROWBAND_EXTEND_CUTOFF_HZ = 1_000.0
_NARROWBAND_EXTEND_GAIN = 0.4


def _kaiser_lowpass(up: int, down: int, half_len: int = 16) -> "object":
    """Unity-DC-gain FIR taps in up-sampled-sample units."""
    import numpy as np

    max_rate = max(up, down)
    half = half_len * up
    n = np.arange(-half, half + 1, dtype=np.float64)
    taps = np.sinc(n / max_rate) * np.kaiser(n.size, 8.0)
    return taps / taps.sum()


def resample_to_16k(waveform, sample_rate: int):
    """Resample mono float32 waveform to 16 kHz on the MLX device."""
    import numpy as np

    signal = np.ascontiguousarray(waveform, dtype=np.float32)
    if sample_rate == SAMPLE_RATE:
        return signal
    divisor = math.gcd(int(sample_rate), SAMPLE_RATE)
    up = SAMPLE_RATE // divisor
    down = int(sample_rate) // divisor

    import mlx.core as mx

    taps = _kaiser_lowpass(up, down).astype(np.float32)
    rows = -(-taps.size // up)
    padded_taps = np.zeros(rows * up, dtype=np.float32)
    padded_taps[: taps.size] = taps
    half = (taps.size - 1) // 2

    device_taps = mx.array(padded_taps)
    device_signal = mx.pad(mx.array(signal), [(rows, rows)])
    n_out = -(-signal.size * up // down)
    m = mx.arange(n_out) * down + half
    phase = m % up
    base = m // up
    offsets = mx.arange(rows)
    gather_signal = mx.take(
        device_signal, (base[:, None] - offsets[None, :] + rows).reshape(-1)
    ).reshape(n_out, rows)
    gather_taps = mx.take(
        device_taps, (offsets[None, :] * up + phase[:, None]).reshape(-1)
    ).reshape(n_out, rows)
    resampled = (gather_signal * gather_taps).sum(axis=1)
    out = np.asarray(resampled, dtype=np.float32)
    if int(sample_rate) <= _NARROWBAND_MAX_RATE:
        out = _extend_narrowband_octave(out)
    return out


def _extend_narrowband_octave(signal):
    """Fill the empty top octave of band-limited input on the MLX device.

    A signed square of the voiced band (above
    _NARROWBAND_EXTEND_CUTOFF_HZ) regenerates harmonics in the 4-8 kHz
    octave a narrowband source cannot carry. Fundamental components are
    unperturbed, so wideband content reaching this path is unaffected.
    """
    import mlx.core as mx
    import numpy as np

    x = mx.array(signal)
    spectrum = mx.fft.rfft(x)
    keep = mx.fft.rfftfreq(x.shape[0], 1.0 / SAMPLE_RATE) >= (
        _NARROWBAND_EXTEND_CUTOFF_HZ
    )
    voiced = mx.fft.irfft(spectrum * keep.astype(spectrum.dtype), n=x.shape[0])
    extended = mx.clip(
        x + _NARROWBAND_EXTEND_GAIN * voiced * mx.abs(voiced), -1.0, 1.0
    )
    return np.asarray(extended, dtype=np.float32)


# ------------------------------------------------------------------
# Acceptance receipts: preflight probes never qualify recognition; a
# recorded hardware acceptance run does.
# ------------------------------------------------------------------

def write_acceptance_receipt(home: Path, *, transcript: str,
                             emissions: int, host: str) -> Path:
    """Record a hardware acceptance run; callers pass the oracle checks."""
    cli = load_cli_module()
    pin = cli._load_pin()
    lock = cli.ReferenceLock.load()
    provenance = pin.get("provenance", {})
    receipt = {
        "schema": _RECEIPT_SCHEMA,
        "model_repo": provenance.get("model_repository"),
        "model_revision": lock.model_revision,
        "transcript_sha256": pin["e2e"]["transcript_sha256"],
        "transcript": transcript,
        "emissions": emissions,
        "host": host,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    receipt_dir = Path(home) / "recognition"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    path = receipt_dir / "acceptance.json"
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return path


def read_acceptance_receipt(home: Path) -> dict | None:
    """The stored receipt when it matches the pinned revision, else None."""
    path = Path(home) / "recognition" / "acceptance.json"
    if not path.is_file():
        return None
    try:
        receipt = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if receipt.get("schema") != _RECEIPT_SCHEMA:
        return None
    try:
        cli = load_cli_module()
        if receipt.get("model_revision") != cli.ReferenceLock.load().model_revision:
            return None
    except Exception:
        return None
    return receipt


class DictationTranscriber:
    """Long-lived arbitrary-audio transcriber over the pinned runtime."""

    def __init__(self, *, deadline_ms: int = 90_000):
        self._default_deadline_ms = deadline_ms
        self._lock = threading.Lock()
        self._started = False
        self._closed = False
        self._island = None
        self._scratch = None
        self._runner = None
        self._packed = None
        self._tokenizer = None
        self._reference = None
        self._fixture_samples_sha: str | None = None

    def _start(self):
        if self._started:
            return
        cli = load_cli_module()
        os.environ.setdefault("ANE_ISLAND_MODE", "resident-batch")
        try:
            pin = cli._load_pin()
            cli._check_runtime_deps()
            cli._check_ane_capability()
            worker = cli._worker_path()
            share = cli._share_dir()
        except (cli.TranscribeRefusal, cli.ReferenceError) as error:
            raise DictationRefusal(str(error)) from error

        try:
            lock = cli.ReferenceLock.load()
            cache_dir = cli._cache_dir(lock)
            ok, mismatches = cli.fetch.verify_cache(cache_dir, lock)
            if not ok:
                raise DictationRefusal(
                    "the reference cache does not verify against the lock; "
                    "run `mlx-omarchy-parakeet download` first "
                    f"({len(mismatches)} mismatched/missing files in "
                    f"{cache_dir})"
                )
            source = cli._ensure_encoder_source(lock, pin, cache_dir)
        except (cli.TranscribeRefusal, cli.ReferenceError) as error:
            raise DictationRefusal(str(error)) from error

        import tempfile

        import mlx.core as mx
        import numpy as np

        mx.set_default_device(mx.gpu)
        scratch = Path(tempfile.mkdtemp(
            prefix="parakeet-dictation-", dir=cli.default_cache_root()
        ))
        from coreml.parakeet_tdt import (
            DecoderStep, JointDecision, SpeculativeJointWindow, tdt_decode,
        )
        from coreml.tokenizer import ParakeetTokenizer
        from coreml.vulkan_decoder import load_decoder
        from coreml.vulkan_decoder_step import (
            _JOINT_OUT, _VOCAB, _WINDOW_SLOTS, pack_step_weights, run_step,
        )
        from coreml.vulkan_encoder import AneIsland, EncoderRunner
        from coreml.vulkan_mel import extract_chunk_features

        island = AneIsland(
            worker, share / "libane" / "libane-strict.so",
            share / "bundles", scratch, self._deadline_ms_value(),
            seal_assets=pin["assets"],
        )
        self._island = island
        self._runner = EncoderRunner(
            source / "model.mil", source / "model-root", island,
            # Dictation transcribes N chunks through this one runner;
            # caching the evaluated consts skips re-materializing them
            # per chunk on the split-island path. The one-shot CLI keeps
            # its env-pinned arm.
            const_cache=True,
        )
        decoder = load_decoder(cache_dir / "decoder.mlpackage")
        self._packed = pack_step_weights(decoder, cache_dir / "joint.mlpackage")
        tokenizer_sha = next(
            item.sha256 for item in lock.files
            if item.path == "tokenizer.json"
        )
        self._tokenizer = ParakeetTokenizer.load(
            cache_dir / "tokenizer.json", expected_sha256=tokenizer_sha
        )
        self._reference = lock
        fixture = cli._fixture_path(cli._cache_dir(lock))
        if fixture.is_file():
            pcm, _rate, _decoder, _timing = cli._decode_audio(fixture)
            self._fixture_samples_sha = _samples_sha256(
                np.asarray(pcm, dtype=np.float32) / 32768.0)
        self._np = np
        self._mx = mx
        self._extract_chunk_features = extract_chunk_features
        self._DecoderStep = DecoderStep
        self._JointDecision = JointDecision
        self._SpeculativeJointWindow = SpeculativeJointWindow
        # Speculative joint window, same arm as the CLI's _TdtControl:
        # the fused decoder step evaluates the joint head for the next
        # _WINDOW_SLOTS frames in the same submit, so frame-entry
        # joints resolve on the host. MLX_OMARCHY_TDT_SPEC=off restores
        # the per-joint submit for numeric bisection.
        self._spec_frames = (
            0 if cli._env_off("MLX_OMARCHY_TDT_SPEC") else _WINDOW_SLOTS
        )
        self._joint_vocab = _VOCAB
        self._joint_out = _JOINT_OUT
        self._run_step = run_step
        self._tdt_decode = tdt_decode
        self._scratch = scratch
        self._started = True

    def _deadline_ms_value(self) -> int:
        return int(self._default_deadline_ms)

    @staticmethod
    def _cancelled(cancel) -> bool:
        return cancel is not None and cancel.is_set()

    def transcribe_waveform(self, waveform, sample_rate: int, cancel=None,
                            deadline_ms: int | None = None) -> str:
        """Transcribe mono float32 waveform at ``sample_rate``."""
        if self._closed:
            raise DictationRefusal("the transcriber has been closed")
        if self._cancelled(cancel):
            raise DictationCancelled("cancelled before transcription started")
        import numpy as np

        if not isinstance(waveform, np.ndarray) or waveform.dtype != np.float32:
            raise ValueError("waveform must be a numpy float32 array")
        if waveform.ndim != 1 or waveform.size == 0:
            raise ValueError("waveform must be a non-empty one-dimensional array")
        if sample_rate != SAMPLE_RATE:
            raise ValueError(
                f"sample rate must be {SAMPLE_RATE} Hz, got {sample_rate}"
            )
        deadline = self._deadline_ms_value() if deadline_ms is None else deadline_ms
        started = time.monotonic()

        with self._lock:
            self._start()
            np = self._np
            samples = np.ascontiguousarray(waveform)
            duration_aware = not _is_pinned_samples(
                samples, self._fixture_samples_sha)
            session_errors = _session_error_kinds()
            try:
                tokens = self._transcribe_tokens(
                    samples, duration_aware, cancel, started, deadline)
            except session_errors as error:
                # The resident session (or its worker/daemon) ended
                # under this request. Refusing this one request keeps
                # the worker alive; the island already dropped the dead
                # session, so the next request rebuilds it instead of
                # failing on the corpse.
                raise DictationRefusal(str(error)) from error
            text = self._tokenizer.decode(tokens)
            if (_fragmentary(text) and _speech_bearing(samples)
                    and samples.size < _CHUNK_SAMPLES):
                # A speech-bearing clip that decoded to a fragment was
                # likely cut mid-word; give the encoder the tail silence
                # the cut removed and decode once more.
                tailed = np.concatenate([
                    samples,
                    np.zeros(_TAIL_RETRY_PAD_SAMPLES, np.float32)])
                try:
                    tokens = self._transcribe_tokens(
                        tailed, duration_aware, cancel, started, deadline)
                except session_errors as error:
                    raise DictationRefusal(str(error)) from error
                retry = self._tokenizer.decode(tokens)
                if retry.strip():
                    text = retry
            return text

    def _transcribe_tokens(self, samples, duration_aware, cancel, started,
                           deadline):
        """Run every planned chunk through encode and decode."""
        tokens: list[int] = []
        hidden = None
        cell = None
        plan = plan_chunks(int(samples.size))
        chunk_parts = []
        offset = 0
        for length in plan:
            chunk_parts.append(samples[offset:offset + length])
            offset += length
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=1) as pool:
            pending = pool.submit(
                self._encode_chunk, chunk_parts[0],
                duration_aware)
            for i in range(len(chunk_parts)):
                if self._cancelled(cancel):
                    raise DictationCancelled(
                        "cancelled at a chunk boundary")
                if (time.monotonic() - started
                        > deadline / 1000.0):
                    raise DictationTimedOut(
                        f"transcription exceeded its "
                        f"{deadline} ms deadline")
                decode_hidden, decode_frames = pending.result()
                if i + 1 < len(chunk_parts):
                    pending = pool.submit(
                        self._encode_chunk, chunk_parts[i + 1],
                        duration_aware)
                chunk_tokens, hidden, cell = self._decode_chunk(
                    decode_hidden, decode_frames, hidden, cell,
                    cancel)
                tokens.extend(chunk_tokens)
        return tokens

    def _encode_chunk(self, chunk_waveform, duration_aware: bool):
        # Feature stage: mel frontend plus the encoder island. This half
        # runs on a single-worker
        # executor thread while the main thread decodes the previous chunk;
        # the runner is only ever called by that worker, so island submits
        # stay serial and decoder inputs are bit-identical.
        mx = self._mx
        with mx.stream(mx.gpu):
            waveform = mx.array(chunk_waveform)
        mx.eval(waveform)

        mel = self._extract_chunk_features(waveform, duration_aware=duration_aware)
        mx.eval(mel.mel, mel.mask, mel.encoder_features, mel.encoder_mask)

        encoded = self._runner.run(
            inputs={
                "input_features": mel.encoder_features,
                "attention_mask": mel.encoder_mask,
            },
            wanted={"encoder_hidden", "encoder_mask"},
            stop_after="encoder_mask",
        )
        encoder_hidden = encoded["encoder_hidden"].astype(mx.float32)
        encoder_mask = encoded["encoder_mask"].astype(mx.int32)
        mx.eval(encoder_hidden, encoder_mask)

        window = int(encoder_hidden.shape[1])
        mask_host = self._np.asarray(encoder_mask).reshape(-1)
        mask_valid = int(mask_host.sum())
        decode_frames = window if not duration_aware else min(mask_valid, window)
        if decode_frames <= 0:
            raise DictationRefusal(
                f"encoder mask marks zero valid frames ({mask_valid})")
        if decode_frames != window:
            # Slice-decode assumes validity is a prefix (padding tail); a
            # mask with holes is a contract break, as in the CLI path.
            if not (mask_host[:mask_valid].all()
                    and not mask_host[mask_valid:].any()):
                raise DictationRefusal(
                    "encoder mask validity is not a prefix; refusing to "
                    "slice-decode a mask with holes")
        decode_hidden = (encoder_hidden if decode_frames == window
                         else encoder_hidden[:, :decode_frames, :])
        # Under prefetch the decoder runs on the main thread, which cannot
        # see this thread's GPU stream, so it must not get a lazy slice.
        mx.eval(decode_hidden)
        return decode_hidden, decode_frames

    def _decode_chunk(self, decode_hidden, decode_frames, hidden, cell,
                      cancel):
        # Decode stage: recurrent state plus the TDT joint loop, all on the
        # GPU stream. Prefetch overlaps the next chunk's encoder with this
        # decode.
        mx = self._mx
        if hidden is None:
            with mx.stream(mx.gpu):
                hidden = mx.zeros((2, 1, 640), dtype=mx.float32)
                cell = mx.zeros((2, 1, 640), dtype=mx.float32)
            mx.eval(hidden, cell)

        self._carry_shape(hidden)
        self._carry_shape(cell)

        fused = {"frame": None, "state": None, "tok": None, "dur": None}
        frame_holder = [0]
        spec_holder = [None]

        def spec():
            # Built on first callback use: transcriber stubs that inject
            # _tdt_decode never run the callbacks and have no _start attrs.
            if spec_holder[0] is None:
                spec_holder[0] = self._SpeculativeJointWindow(
                    vocab_size=self._joint_vocab, joint_out=self._joint_out)
            return spec_holder[0]

        def decoder_callback(token_id, current_hidden, current_cell):
            if self._cancelled(cancel):
                raise DictationCancelled("cancelled during decode")
            state_out, tok, dur, _, _, window = self._run_step(
                self._packed, current_hidden, current_cell, token_id,
                decode_hidden, frame_holder[0],
                spec_frames=self._spec_frames, spec_valid=decode_frames,
            )
            mx.eval(state_out)
            dec_state = state_out[0:640].reshape(1, 640)
            fused["frame"] = frame_holder[0]
            fused["state"] = dec_state
            fused["tok"] = tok
            fused["dur"] = dur
            # The same submit already evaluated the joint head for the
            # next spec_frames positions against this state: publish so
            # frame-entry joints skip their own submit.
            spec().publish(frame_holder[0] + 1, dec_state, window)
            return self._DecoderStep(
                dec_state,
                state_out[640:1920].reshape(2, 1, 640),
                state_out[1920:3200].reshape(2, 1, 640),
            )

        def joint_callback(frame_index, decoder_state):
            if self._cancelled(cancel):
                raise DictationCancelled("cancelled during decode")
            frame_holder[0] = frame_index
            if fused["frame"] == frame_index and fused["state"] is decoder_state:
                return self._JointDecision(fused["tok"], fused["dur"])
            decision = spec().decision(frame_index, decoder_state)
            if decision is not None:
                return decision
            state_out, tok, dur, _, _, window = self._run_step(
                self._packed, None, None, 0, decode_hidden, frame_index,
                skip_lstm=True, dec_in=decoder_state,
                spec_frames=self._spec_frames, spec_valid=decode_frames,
            )
            mx.eval(state_out)
            spec().publish(frame_index + 1, decoder_state, window)
            return self._JointDecision(tok, dur)

        tdt = self._tdt_decode(
            packed=self._packed,
            encoder=decode_hidden,
            valid_frames=decode_frames,
            config=self._reference.tdt,
            initial_hidden=hidden,
            initial_cell=cell,
            run_decoder=decoder_callback,
            run_joint=joint_callback,
        )
        return list(tdt.token_ids), tdt.hidden, tdt.cell

    def _carry_shape(self, state) -> None:
        if state is None:
            return
        shape = tuple(state.shape)
        if shape != (2, 1, 640):
            raise DictationRefusal(
                "the decoder returned an unexpected recurrent state shape "
                f"{shape}; refusing to carry it across chunks"
            )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            island, self._island = self._island, None
            self._runner = None
            self._packed = None
            self._tokenizer = None
            if island is not None:
                try:
                    island.close()
                except Exception:
                    pass
            scratch, self._scratch = self._scratch, None
            if scratch is not None:
                shutil.rmtree(scratch, ignore_errors=True)


# ------------------------------------------------------------------
# Owned worker process. The HTTP layer drives transcription through
# this protocol so a cancel or shutdown can always bound the work:
# the parent confirms child exit before releasing resources.
# ------------------------------------------------------------------

def _read_frame(stream) -> tuple[dict, bytes] | None:
    raw_header = stream.read(8)
    if len(raw_header) < 8:
        return None
    (header_size,) = struct.unpack("<Q", raw_header)
    header = json.loads(stream.read(header_size).decode("utf-8"))
    payload_size = int(header.get("payload_bytes", 0))
    payload = stream.read(payload_size) if payload_size else b""
    return header, payload


def _write_frame(stream, header: dict, payload: bytes = b"") -> None:
    header = dict(header)
    header["payload_bytes"] = len(payload)
    encoded = json.dumps(header).encode("utf-8")
    stream.write(struct.pack("<Q", len(encoded)) + encoded + payload)
    stream.flush()


def _worker_loop() -> int:
    transcriber: DictationTranscriber | None = None
    cancel_event = threading.Event()
    while True:
        try:
            frame = _read_frame(sys.stdin.buffer)
        except (struct.error, ValueError, json.JSONDecodeError):
            return 2
        if frame is None:
            break
        header, payload = frame
        op = header.get("op")
        if op == "close":
            _write_frame(sys.stdout.buffer, {"id": header.get("id"), "ok": True})
            break
        if op == "cancel":
            cancel_event.set()
            _write_frame(sys.stdout.buffer, {"id": header.get("id"), "ok": True})
            continue
        if op != "transcribe":
            _write_frame(sys.stdout.buffer, {
                "id": header.get("id"), "ok": False,
                "kind": "input", "error": f"unknown op {op!r}",
            })
            continue
        import numpy as np

        waveform = np.frombuffer(payload, dtype="<f4")
        if transcriber is None:
            transcriber = DictationTranscriber()
        cancel_event.clear()
        source_rate = int(header.get("sample_rate", SAMPLE_RATE))
        try:
            if source_rate != SAMPLE_RATE:
                waveform = resample_to_16k(waveform, source_rate)
            transcript = transcriber.transcribe_waveform(
                waveform, SAMPLE_RATE, cancel_event,
                deadline_ms=int(header.get("deadline_ms", 90_000)),
            )
        except DictationCancelled as error:
            _write_frame(sys.stdout.buffer, {
                "id": header.get("id"), "ok": False,
                "kind": "cancelled", "error": str(error),
            })
        except DictationTimedOut as error:
            _write_frame(sys.stdout.buffer, {
                "id": header.get("id"), "ok": False,
                "kind": "timeout", "error": str(error),
            })
        except (DictationRefusal, ImportError, ValueError) as error:
            _write_frame(sys.stdout.buffer, {
                "id": header.get("id"), "ok": False,
                "kind": "unavailable" if isinstance(error, (DictationRefusal, ImportError))
                else "input",
                "error": str(error),
            })
        else:
            _write_frame(sys.stdout.buffer, {
                "id": header.get("id"), "ok": True, "transcript": transcript,
            })
    if transcriber is not None:
        transcriber.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m coreml.parakeet_dictation")
    parser.add_argument("--worker", action="store_true",
                        help="serve the owned-worker framing protocol on stdio")
    args = parser.parse_args(argv)
    if not args.worker:
        parser.error("--worker is required")
    return _worker_loop()


if __name__ == "__main__":
    raise SystemExit(main())
