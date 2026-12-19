"""Load the soundtrack of a video or audio file as mono samples."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from mixmaker.media import MediaError

SAMPLE_RATE = 22050


def load_mono(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Return the file's audio as mono float samples in the range -1 to 1."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise MediaError("ffmpeg was not found.")

    with tempfile.TemporaryDirectory() as directory:
        wav_path = Path(directory) / "audio.wav"
        result = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                str(wav_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0 or not wav_path.is_file():
            raise MediaError(f"Could not read audio from: {path}")
        return _read_wav(wav_path, sample_rate)


def _read_wav(path: Path, sample_rate: int) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise MediaError(f"Could not read audio from: {path}")
        if handle.getframerate() != sample_rate:
            raise MediaError(f"Could not read audio from: {path}")
        frame_count = handle.getnframes()
        payload = handle.readframes(frame_count)
    samples = np.frombuffer(payload, dtype="<i2").astype(np.float32)
    if len(samples) != frame_count:
        raise MediaError(f"Could not read audio from: {path}")
    return samples / np.float32(32768.0)
