"""A-weighted acoustic capture for hardware receipts (G29 thermal ceiling).

One recorder runs for the whole measurement window and reduces the wav to
per-window A-weighted equivalent levels plus a 1 Hz series and a 1/3-octave
band table. Levels are dB(A) FS: A-weighted, referenced to a digital
full-scale RMS of 1.0 (a full-scale 1 kHz sine reads -3.01 dB(A) FS). The
capture chain is not SPL-calibrated, so no absolute sound-pressure claim is
made; the defensible acoustic numbers are the idle-to-load delta and the
band shape, and the receipt says exactly that.

The analysis needs numpy (the jw16 runner has it); the receipt gate
recomputes every published level from the embedded series in pure stdlib,
so a receipt can be re-validated anywhere without numpy or the wav.

Per-window LAeq is the energy mean of the 1 Hz frames that lie entirely
inside the window: frame ``i`` covers ``[i, i+1)`` seconds from the wav
start. A window boundary that splits a frame drops that frame. The gate
recomputes each window from the same frames, so the two can never drift.
"""

from __future__ import annotations

import hashlib
import math
import shutil
import signal
import subprocess
import time
import wave
from pathlib import Path

FAILURES = (OSError, ValueError, RuntimeError, subprocess.SubprocessError)

# A third-octave reference centers (ANSI S1.11 base-10 series), 20 Hz - 20 kHz.
BAND_CENTERS_HZ = (
    20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0,
    250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0,
    2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0, 12500.0, 16000.0, 20000.0,
)

METHOD = (
    "LAeq,AF per window: energy mean of the 1 Hz A-weighted series frames that lie "
    "entirely inside the window (frame i covers [i, i+1) s from wav start); "
    "A-weighting IEC 61672 on FFT magnitudes, rectangular 1 s frames, mono S16 capture; "
    "levels are dB(A) FS (0 dB = digital full-scale RMS; a full-scale 1 kHz sine "
    "reads -3.01). The mic chain is not SPL-calibrated: read the idle-to-load delta "
    "and the band shape, not an absolute SPL."
)


def a_weight_db(freq_hz):
    """The IEC 61672 A-weighting in dB at one frequency (0 dB at 1 kHz by definition)."""
    f2 = float(freq_hz) * float(freq_hz)
    if f2 <= 0.0:
        return -120.0
    numerator = 12194.0 ** 2 * f2 * f2
    denominator = (f2 + 20.6 ** 2)
    denominator *= math.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
    denominator *= (f2 + 12194.0 ** 2)
    return 20.0 * math.log10(numerator / denominator) + 2.0


class Recorder:
    """One `arecord` process for the whole run; monotonic-ns bracketed."""

    def __init__(self, out_wav, *, device=None, rate=None):
        self.out_wav = Path(out_wav)
        self.device = device or "default"
        self.rate = int(rate or 48000)
        self.bits, self.channels = 16, 1
        if shutil.which("arecord") is None:
            raise RuntimeError("arecord is not installed; the acoustic leg cannot run")
        argv = [
            "arecord", "-D", self.device,
            "-f", "S16_LE", "-r", str(self.rate), "-c", str(self.channels),
            "-t", "wav", str(self.out_wav),
        ]
        self.start_ns = time.monotonic_ns()
        self.process = subprocess.Popen(
            argv, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
        )
        # A device that failed to open dies within the first seconds; catch it here
        # so the leg fails with arecord's own message instead of a decode error later.
        time.sleep(1.0)
        if self.process.poll() is not None:
            raise RuntimeError(
                f"arecord exited immediately on device {self.device!r}: "
                f"{(self.process.stderr.read() or '').strip()}"
            )

    def stop(self):
        if self.process.poll() is None:
            # SIGINT is arecord's graceful stop: it finalizes the wav header and
            # exits 0. SIGTERM also lands (header still written, exit 1), and
            # SIGKILL is the last resort before the wav is left headerless.
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=10)
        self.stop_ns = time.monotonic_ns()
        return self.process.returncode


def _frames(samples, rate):
    """Yield (index, mean-square power) per 1 s rectangular frame with A-weights applied."""
    import numpy as np

    frame = rate
    for index in range(len(samples) // frame):
        chunk = samples[index * frame:(index + 1) * frame].astype("float64") / 32768.0
        spectrum = np.fft.rfft(chunk)
        freqs = np.fft.rfftfreq(frame, 1.0 / rate)
        # One-sided power (Parseval): |X|^2 * 2/N^2, DC once.
        power = (spectrum.real ** 2 + spectrum.imag ** 2) * (2.0 / (frame * frame))
        power[0] *= 0.5
        weight = 10.0 ** (np.array([a_weight_db(f) for f in freqs]) / 10.0)
        yield index, float(power @ weight)


def analyze(wav_path, windows, *, wav_start_ns, device, band_window=None):
    """Reduce one wav to the acoustic block the receipt embeds.

    `windows` maps a name onto (start_ns, end_ns) in the same monotonic clock
    as `wav_start_ns`. `band_window` names the window the 1/3-octave table
    covers.
    """
    import numpy as np

    with wave.open(str(wav_path), "rb") as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        bits = handle.getsampwidth() * 8
        frames = handle.getnframes()
        raw = handle.readframes(frames)
    if channels != 1 or bits != 16 or rate not in (16000, 44100, 48000):
        raise ValueError(f"unsupported capture format: {rate} Hz, {channels} ch, {bits} bit")
    samples = np.frombuffer(raw, dtype="<i2")
    wav_seconds = frames / rate
    powers, series = [], []
    for index, power in _frames(samples, rate):
        powers.append((index, power))
        series.append({"t_s": index, "laeq_afs_db": round(10.0 * math.log10(max(power, 1e-20)), 2)})
    if not series:
        raise ValueError("the wav holds no complete 1 s frame")

    def window_laeq(name, start_ns, end_ns):
        inside = [
            power for index, power in powers
            if index * 1e9 + wav_start_ns >= start_ns and (index + 1) * 1e9 + wav_start_ns <= end_ns
        ]
        if not inside:
            raise ValueError(f"window {name!r} holds no complete 1 s frame")
        return round(10.0 * math.log10(sum(inside) / len(inside)), 2)

    windows_out = {}
    for name, (start_ns, end_ns) in windows.items():
        windows_out[name] = {
            "start_ns": int(start_ns), "end_ns": int(end_ns),
            "laeq_afs_db": window_laeq(name, start_ns, end_ns),
        }

    bands = None
    if band_window is not None and band_window in windows:
        start_ns, end_ns = windows[band_window]
        inside = [
            index for index, _ in powers
            if index * 1e9 + wav_start_ns >= start_ns and (index + 1) * 1e9 + wav_start_ns <= end_ns
        ]
        if not inside:
            raise ValueError(f"band window {band_window!r} holds no complete 1 s frame")
        chunk = np.concatenate([samples[i * rate:(i + 1) * rate] for i in inside]).astype("float64") / 32768.0
        spectrum = np.fft.rfft(chunk)
        freqs = np.fft.rfftfreq(len(chunk), 1.0 / rate)
        power = (spectrum.real ** 2 + spectrum.imag ** 2) * (2.0 / (len(chunk) * len(chunk)))
        power[0] *= 0.5
        weight = 10.0 ** (np.array([a_weight_db(f) for f in freqs]) / 10.0)
        weighted = power * weight
        levels = []
        for center in BAND_CENTERS_HZ:
            low = center * 10.0 ** (-0.05)
            high = center * 10.0 ** 0.05
            mask = (freqs >= low) & (freqs < high)
            levels.append(round(10.0 * math.log10(max(float(weighted[mask].sum()), 1e-20)), 2))
        bands = {
            "window": band_window,
            "center_hz": list(BAND_CENTERS_HZ),
            "laeq_afs_db": levels,
        }

    return {
        "wav": Path(wav_path).name,
        "wav_sha256": hashlib.sha256(Path(wav_path).read_bytes()).hexdigest(),
        "wav_start_ns": int(wav_start_ns),
        "wav_seconds": round(wav_seconds, 3),
        "device": str(device),
        "rate": rate, "channels": channels, "bits": bits,
        "method": METHOD,
        "series_1hz": series,
        "windows": windows_out,
        "bands": bands,
    }
