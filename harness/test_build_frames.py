import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
PICKS = {"test-clean": 4, "test-other": 3, "accented": 3, "short": 2,
         "final-chunk": 2, "silence": 2, "noise": 2, "mixed_0dB": 2}


def fixture(tmp):
    samples = []
    rng = np.random.default_rng(1)
    for subset, n in PICKS.items():
        for i in range(n):
            audio = rng.standard_normal(400).astype(np.float32)
            path = Path(tmp) / f"{subset}-{i}.wav"
            sf.write(str(path), audio, 16000)
            samples.append({"utt_id": f"{subset}-{i}", "subset": subset,
                            "audio_path": str(path), "reference": f"ref {subset} {i}",
                            "duration_s": 0.025, "sample_rate": 16000})
    manifest = Path(tmp) / "manifest.json"
    manifest.write_text(json.dumps({"samples": samples}))
    return manifest, samples


def parse_frames(blob):
    frames, pos = [], 0
    while pos < len(blob):
        (n,) = struct.unpack_from("<Q", blob, pos)
        pos += 8
        header = json.loads(blob[pos:pos + n])
        pos += n
        payload = blob[pos:pos + header["payload_bytes"]]
        pos += header["payload_bytes"]
        frames.append((header, payload))
    return frames, pos


class BuildFrames(unittest.TestCase):
    def test_pick_counts_index_and_the_resent_48k_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, samples = fixture(tmp)
            out = Path(tmp) / "frames.bin"
            r = subprocess.run([sys.executable, str(ROOT / "build_frames.py"), str(manifest), str(out)],
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            frames, consumed = parse_frames(out.read_bytes())
            self.assertEqual(consumed, out.stat().st_size)
            index = json.loads(Path(str(out) + ".index.json").read_text())

            self.assertEqual(len(frames), 22)          # 20 transcribe + 1 resend + close
            self.assertEqual(frames[-1][0]["op"], "close")
            self.assertEqual(len(index), 21)
            for i, (header, payload) in enumerate(frames[:20]):
                self.assertEqual((header["op"], header["id"]), ("transcribe", i))
                self.assertEqual(header["sample_rate"], 16000)
                self.assertEqual(len(payload), 400 * 4)  # float32 clip
                self.assertEqual(index[i]["subset"], samples[i]["subset"])
            resent_h, resent_p = frames[20]
            self.assertEqual((resent_h["sample_rate"], len(resent_p)), (48000, 400 * 3 * 4))
            self.assertEqual(index[20]["subset"], "resample-48k")
            self.assertEqual(index[20]["utt_id"], "test-clean-0@48k")

    def test_every_frame_header_carries_its_payload_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, _ = fixture(tmp)
            out = Path(tmp) / "frames.bin"
            subprocess.run([sys.executable, str(ROOT / "build_frames.py"), str(manifest), str(out)],
                           capture_output=True, text=True, timeout=60, check=True)
            blob = out.read_bytes()
            frames, consumed = parse_frames(blob)
            self.assertEqual(consumed, len(blob))
            self.assertTrue(all(h["payload_bytes"] == len(p) for h, p in frames))


if __name__ == "__main__":
    unittest.main()
