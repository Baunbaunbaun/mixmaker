"""Read a video or audio file with ffprobe."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class MediaError(Exception):
    """The input is missing or is not a supported video or audio file."""


AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".m4a"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv"})
SUPPORTED_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS


@dataclass(frozen=True)
class Media:
    path: Path
    duration_seconds: float | None
    audio_codec: str
    video_codec: str | None


def probe(path: Path) -> Media:
    if not path.exists():
        raise MediaError(f"Input file not found: {path}")
    if not path.is_file():
        raise MediaError(f"Input is not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise MediaError(
            f"Unsupported format: {path}. "
            "Use an mp3, wav, or m4a audio file, or an mp4, mov, or mkv video file."
        )

    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise MediaError("ffprobe was not found. Install ffmpeg.")

    try:
        result = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise MediaError(f"Timed out while reading media file: {path}") from error

    if result.returncode != 0 or not result.stdout.strip():
        raise MediaError(f"Could not read media file: {path}")

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise MediaError(f"Could not read media file: {path}") from error

    streams = payload.get("streams") or []
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    if audio is None:
        raise MediaError(f"Input has no audio stream: {path}")

    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    duration = _duration(payload.get("format") or {})
    return Media(
        path=path,
        duration_seconds=duration,
        audio_codec=str(audio.get("codec_name") or "unknown"),
        video_codec=str(video.get("codec_name")) if video and video.get("codec_name") else None,
    )


def _duration(fmt: dict) -> float | None:
    raw = fmt.get("duration")
    if raw in (None, "", "N/A"):
        return None
    try:
        duration = float(raw)
    except (TypeError, ValueError):
        return None
    if duration < 0:
        return None
    return duration
