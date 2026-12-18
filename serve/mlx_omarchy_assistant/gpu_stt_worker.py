# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""GPU STT worker subprocess.

Owns one mlx-audio STT model resident on the live mlx backend. Framed
requests arrive on stdin (``<u64 header size><json header><payload>``)
and each gets exactly one framed response on stdout; ``close`` ends the
loop. The worker serves one request at a time. The parent cancels by
killing the process group, so there is no cancel frame. Resampling to
16 kHz runs on the mlx device inside the worker.

Empty-transcript retry: Parakeet-TDT returned no transcript for 3 of 96
browser recordings of clear speech, and NeMo's own implementation does the
same on them. When a decode comes back empty and the clip holds at least
0.5 s of voiced frames, it is decoded once more with 1 s of fixed low-level
noise on both ends, which recovers those recordings. Padding every request
instead was measured and rejected: it emptied tiled 20-30 s clips that
decode fully without it. Silence and stationary noise have no voiced frames,
so they never retry.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np


SAMPLE_RATE = 16_000
RETRY_PAD_SECONDS = 1.0
MIN_VOICED_SECONDS = 0.5
_FRAME = 320  # 20 ms
_VOICED_RMS_FLOOR = 0.005  # the browser recorder's no-speech level
_VOICED_OVER_BACKGROUND = 4.0  # 12 dB above the clip's 10th-percentile frame
_PAD_NOISE = (np.random.default_rng(0).standard_normal(int(RETRY_PAD_SECONDS * SAMPLE_RATE))
              .astype(np.float32) * 1e-4)  # about -80 dBFS


def _read_exact(stream, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return buf
        buf += chunk
    return buf


def _send(stream, header: dict) -> None:
    encoded = json.dumps(dict(header, payload_bytes=0)).encode("utf-8")
    stream.write(struct.pack("<Q", len(encoded)) + encoded)
    stream.flush()


def _register_bare_package(name: str) -> None:
    """Put package ``name`` in sys.modules without running its __init__.

    Its submodules still import normally. mlx_audio.stt.models/__init__
    imports every model family, and granite_speech5_ctc builds a float64 mel
    filterbank on the CPU stream at import: 152 CPU-stream dispatches in
    every worker, none of them for Parakeet.
    """
    if name in sys.modules:
        return
    spec = importlib.util.find_spec(name)
    if spec is None:
        raise ModuleNotFoundError(name)
    sys.modules[name] = importlib.util.module_from_spec(spec)


def voiced_seconds(xp, audio) -> float:
    """Seconds of 20 ms frames louder than both the recorder's no-speech
    level and 12 dB over the clip's own background (10th-percentile frame).
    ``xp`` is numpy or mlx.core; with mlx the work stays on the device."""
    count = audio.shape[0] // _FRAME
    if count == 0:
        return 0.0
    frames = audio[: count * _FRAME].reshape(count, _FRAME)
    rms = xp.sqrt((frames * frames).mean(axis=1))
    background = xp.sort(rms)[int(0.1 * (count - 1))]
    threshold = xp.maximum(background * _VOICED_OVER_BACKGROUND, _VOICED_RMS_FLOOR)
    return float((rms > threshold).sum()) * _FRAME / SAMPLE_RATE


def _fast_tdt_mode() -> str:
    """Opt-in alternate TDT decoder select (default off -> reference loop).

    ``on`` picks the batched walk: the matched 350-clip FLEURS ABBA on a
    14-inch M2 Max measured it at -17 percent decode across all five blocks
    versus the reference loop (window=32; -9 percent at window=8, same boot),
    with per-file transcript divergence at bf16 (52 of 350 files) and
    unchanged corpus WER — the tail recompute cost does not pay back at any
    tried window.

    ``sparse`` picks the cached-state walk: per-frame joint kept, embed+RNN
    skipped on non-emitting frames, pred/duration argmaxes stacked into one
    host read. Exact-equivalent to the reference loop by construction; the
    stage table names decoder at 38 percent of request_total, nearly all
    sync-bound. With ``MLX_OMARCHY_GPU_STT_SPARSE_WINDOW`` set to a frame
    count, the sparse walk additionally batches the joint itself over that
    many candidate frames per sync (see ``gpu_stt_tdt.sparse_tdt_decode``;
    default 0 keeps the exact per-frame walk).

    ``fused`` picks the single-call walk: embed+RNN+joint+argmaxes for the
    next ``MLX_OMARCHY_GPU_STT_FUSED_WINDOW`` (default 8) candidate frames
    in one compiled graph, so an emission costs one device round-trip
    instead of the two the sparse walk pays (see
    ``gpu_stt_tdt.fused_tdt_decode``).
    """
    mode = os.environ.get("MLX_OMARCHY_GPU_STT_FAST_TDT", "").strip().lower()
    return mode if mode in ("on", "sparse", "fused") else "off"


def _stages_enabled() -> bool:
    """Opt-in per-stage profiling for the V2 RTFx-gap analysis."""
    return os.environ.get("MLX_OMARCHY_GPU_STT_STAGES", "").strip().lower() in (
        "1", "on", "true", "yes")


def _fast_encoder_mode() -> str:
    """"off" | "auto" | "on" for the fewer-dispatch Conformer encoder.

    The R42 probe on jwm2 measured ~150us per eager dispatch on the
    Honeykrisp path; the reference encoder issues ~30-35 primitives per
    conformer block. ``gpu_stt_encoder.fast_conformer_encode`` produces the
    same output with fewer dispatches. The matched 350-clip FLEURS receipt
    on jwm2 pins corpus WER equality and measured the fast path faster for
    mel inputs up to ~1500 frames and slower on very long clips, so "auto"
    (the default) applies it only below that crossover. "on" forces it for
    every input; "off" disables it.
    """
    value = os.environ.get("MLX_OMARCHY_GPU_STT_FAST_ENCODER", "").strip().lower()
    if value == "" or value == "auto":
        return "auto"
    if value in ("1", "on", "true", "yes", "always"):
        return "on"
    return "off"


def _install_fast_encoder(model) -> None:
    """Swap ``model.encoder`` for the fewer-dispatch Conformer encoder.

    Every call tries the fast path first and falls back to the reference
    encoder on any unexpected failure — the same per-call contract
    ``generate_with_model`` keeps for the batched TDT decoder. In "auto"
    mode calls longer than ``AUTO_MAX_MEL_FRAMES`` mel frames go straight
    to the reference encoder, where the fast path measures slower.
    """
    mode = _fast_encoder_mode()
    if mode == "off":
        return
    from mlx_omarchy_assistant import gpu_stt_encoder
    if not gpu_stt_encoder.supports(model):
        return
    encoder = model.encoder

    # fp16 GEMM chains are token-equal on the production checkpoint and
    # ~8-10% faster on the encoder wall (R42 receipt, jwm2).
    import mlx.core as mx
    compute_dtype = mx.float16

    def _fast_encode(*a, **k):
        if (mode == "auto" and a and hasattr(a[0], "shape")
                and len(a[0].shape) >= 2
                and a[0].shape[-2] > gpu_stt_encoder.AUTO_MAX_MEL_FRAMES):
            return encoder(*a, **k)
        # popped so a caller's own value wins and the reference encoder
        # never sees it on the fallback path
        cdt = k.pop("compute_dtype", compute_dtype)
        try:
            return gpu_stt_encoder.fast_conformer_encode(
                encoder, *a, compute_dtype=cdt, **k
            )
        except Exception as exc:
            print(f"fast conformer encoder fell back: {exc}", file=sys.stderr, flush=True)
            return encoder(*a, **k)

    model.encoder = _fast_encode


class _StageTimers:
    """Per-request seam times in ms for the V2 stage profile.

    The model wraps report into this one accumulator (the worker serves one
    request at a time), and ``_transcribe`` resets it per request. ``load`` is
    measured once at startup; ``encoder`` is the Conformer; ``decoder`` is the
    rest of ``model.decode`` (the TDT loop and token assembly); ``post`` is
    everything ``generate`` does outside mel+decode, including our own result
    materialisation.
    """

    def __init__(self) -> None:
        self.load_ms = 0.0
        self.reset()

    def reset(self) -> None:
        self.resample_ms = 0.0
        self.mel_ms = 0.0
        self.encoder_ms = 0.0
        self.decode_ms = 0.0
        self.generate_ms = 0.0
        self.generate_calls = 0

    def as_dict(self) -> dict:
        decoder = max(self.decode_ms - self.encoder_ms, 0.0)
        post = max(self.generate_ms - self.mel_ms - self.decode_ms, 0.0)
        return {
            "load": round(self.load_ms, 2),
            "resample": round(self.resample_ms, 2),
            "mel": round(self.mel_ms, 2),
            "encoder": round(self.encoder_ms, 2),
            "decoder": round(decoder, 2),
            "post": round(post, 2),
            "request_total": round(
                self.resample_ms + self.mel_ms + self.encoder_ms + decoder + post, 2),
            "generate_calls": self.generate_calls,
        }

    def summary(self) -> str:
        s = self.as_dict()
        return " ".join(
            f"{k}={v}ms" for k, v in s.items() if k != "generate_calls") \
            + f" calls={self.generate_calls}"


_TIMERS = _StageTimers()


def _sync_eval(out) -> None:
    """Force lazy mlx work to complete inside the timed window."""
    try:
        import mlx.core as mx
        if isinstance(out, mx.array):
            mx.eval(out)
        elif isinstance(out, (tuple, list)):
            mx.eval(*[x for x in out if isinstance(x, mx.array)])
    except Exception:
        pass


def _instrument_model(model) -> None:
    """Wrap the model's stage seams so calls land in ``_TIMERS``."""

    def timed(name, fn):
        def wrapped(*args, **kwargs):
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            _sync_eval(out)
            setattr(_TIMERS, name, getattr(_TIMERS, name) + (time.perf_counter() - t0) * 1000)
            return out
        return wrapped

    mel_fn = getattr(model, "_log_mel_spectrogram", None)
    if callable(mel_fn):
        model._log_mel_spectrogram = timed("mel_ms", mel_fn)
    if callable(getattr(model, "encoder", None)):
        model.encoder = timed("encoder_ms", model.encoder)
    if callable(getattr(model, "decode", None)):
        model.decode = timed("decode_ms", model.decode)


def decode_with_retry(generate, xp, audio, noise) -> str:
    """``generate(audio) -> str``, retried once with padded edges when it is
    empty but voiced (see the module docstring)."""
    text = generate(audio)
    if text or voiced_seconds(xp, audio) < MIN_VOICED_SECONDS:
        return text
    n = int(RETRY_PAD_SECONDS * SAMPLE_RATE)
    return generate(xp.concatenate([noise[:n], audio, noise[-n:]]))


def generate_with_model(model, audio, stages: _StageTimers | None = None) -> str:
    """``model.generate`` through the batched TDT decoder when supported.

    The fast decoder must produce the same transcript as the reference loop;
    any unexpected failure falls back to the reference path and never blocks
    recognition.
    """
    from mlx_omarchy_assistant import gpu_stt_tdt

    t0 = time.perf_counter()
    try:
        if _fast_tdt_mode() != "off" and gpu_stt_tdt.supports(model):
            try:
                from mlx_audio.stt.models.parakeet.audio import log_mel_spectrogram

                t_mel = time.perf_counter()
                mel = log_mel_spectrogram(audio, model.preprocessor_config)
                _sync_eval(mel)
                if stages is not None:
                    stages.mel_ms += (time.perf_counter() - t_mel) * 1000
                t_dec = time.perf_counter()
                if _fast_tdt_mode() == "sparse":
                    sparse_window = int(os.environ.get(
                        "MLX_OMARCHY_GPU_STT_SPARSE_WINDOW", "0") or 0)
                    text = str(gpu_stt_tdt.sparse_tdt_decode(
                        model, mel, sparse_window).text or "")
                elif _fast_tdt_mode() == "fused":
                    fused_window = int(os.environ.get(
                        "MLX_OMARCHY_GPU_STT_FUSED_WINDOW", "8") or 8)
                    text = str(gpu_stt_tdt.fused_tdt_decode(
                        model, mel, fused_window).text or "")
                else:
                    window = int(os.environ.get(
                        "MLX_OMARCHY_GPU_STT_FAST_TDT_WINDOW", "32") or 32)
                    text = str(
                        gpu_stt_tdt.fast_tdt_decode(model, mel, window).text
                        or "")
                if stages is not None:
                    stages.decode_ms += (time.perf_counter() - t_dec) * 1000
                return text
            except Exception as exc:  # pragma: no cover - safety fallback
                print(f"fast tdt decode fell back: {exc}", file=sys.stderr, flush=True)
        if stages is not None and gpu_stt_tdt.supports(model):
            # Same calls model.generate makes — cast to bf16, then
            # decode_chunk's log_mel_spectrogram + decode — split at the mel
            # seam. 0.5.6 models have no _log_mel_spectrogram hook, so the
            # _instrument_model mel wrap never fires and mel time would
            # otherwise land inside encoder_ms.
            import mlx.core as mx
            from mlx_audio.stt.models.parakeet.audio import log_mel_spectrogram

            audio_data = audio if audio.dtype == mx.bfloat16 else audio.astype(mx.bfloat16)
            t_mel = time.perf_counter()
            mel = log_mel_spectrogram(audio_data, model.preprocessor_config)
            _sync_eval(mel)
            stages.mel_ms += (time.perf_counter() - t_mel) * 1000
            return str(getattr(model.decode(mel)[0], "text", "") or "")
        return str(getattr(model.generate(audio, verbose=False), "text", "") or "")
    finally:
        if stages is not None:
            stages.generate_ms += (time.perf_counter() - t0) * 1000
            stages.generate_calls += 1


def _transcribe(model, payload: bytes, rate: int, noise,
                stages: _StageTimers | None = None) -> dict:
    import mlx.core as mx

    from .gpu_stt import resample_to_16k

    try:
        samples = np.frombuffer(payload, dtype="<f4")
    except ValueError as exc:
        return {"ok": False, "kind": "input", "error": f"payload parse failed: {exc}"}

    if stages is not None:
        stages.reset()

    # 1-D only: a (1, N) input makes Parakeet-TDT on mlx-audio 0.5.6
    # silently return "".
    def generate(audio) -> str:
        return generate_with_model(model, audio, stages)

    try:
        t0 = time.perf_counter()
        audio = resample_to_16k(mx.array(samples), rate)
        if stages is not None:
            _sync_eval(audio)
            stages.resample_ms = (time.perf_counter() - t0) * 1000
        text = decode_with_retry(generate, mx, audio, noise)
    except Exception as exc:
        return {"ok": False, "kind": "unavailable", "error": f"gpu-stt generate failed: {exc}"}
    response = {"ok": True, "transcript": text, "peak_memory_bytes": int(mx.get_peak_memory())}
    if stages is not None:
        response["stage_ms"] = stages.as_dict()
        print(f"[gpu-stt-stages] {stages.summary()}", file=sys.stderr, flush=True)
    return response


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GPU STT worker")
    parser.add_argument("--model-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    try:
        import mlx.core as mx
        _register_bare_package("mlx_audio.stt.models")
        from mlx_audio.stt.utils import load_model

        # A Path (not str) skips mlx-audio's hub resolution: the snapshot
        # directory is loaded as-is, with no network lookup.
        t0 = time.perf_counter()
        model = load_model(args.model_dir)
        _install_fast_encoder(model)
        # The first generate() after load returns "" on this stack; spend
        # it on one second of silence before declaring readiness.
        model.generate(mx.zeros((16_000,), dtype=mx.float32), verbose=False)
        _TIMERS.load_ms = (time.perf_counter() - t0) * 1000
        noise = mx.array(_PAD_NOISE)
        if _stages_enabled():
            _instrument_model(model)
        else:
            _TIMERS.load_ms = 0.0
    except Exception as exc:
        _send(stdout, {"ok": False, "kind": "unavailable", "error": f"failed to load model: {exc}"})
        return 2
    _send(stdout, {"ok": True, "event": "ready", "model": type(model).__name__})

    while True:
        raw = _read_exact(stdin, 8)
        if len(raw) < 8:
            return 0
        (size,) = struct.unpack("<Q", raw)
        try:
            header = json.loads(_read_exact(stdin, size).decode("utf-8"))
        except ValueError as exc:
            _send(stdout, {"ok": False, "kind": "input", "error": f"invalid header JSON: {exc}"})
            continue
        payload_size = int(header.get("payload_bytes", 0))
        payload = _read_exact(stdin, payload_size) if payload_size else b""
        op, request_id = header.get("op"), header.get("id")
        if op == "close":
            _send(stdout, {"ok": True, "event": "closed", "id": request_id})
            return 0
        if op == "transcribe":
            response = _transcribe(model, payload, int(header.get("sample_rate", 16_000)),
                                   noise, _TIMERS if _stages_enabled() else None)
        else:
            response = {"ok": False, "kind": "input", "error": f"unknown op {op!r}"}
        _send(stdout, dict(response, id=request_id))


if __name__ == "__main__":
    sys.exit(main())
