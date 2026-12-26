"""YouTube chapter text, as used in a video description."""

from __future__ import annotations


def format_timestamp(seconds: float) -> str:
    if seconds < 0:
        raise ValueError("Timestamp cannot be negative.")
    whole = int(seconds)
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def render_tracklist(starts_seconds: list[float]) -> str:
    """One chapter per start time, with a blank line between chapters.

    The first chapter is always 00:00. Titles are placeholders until track
    recognition exists.
    """
    starts = list(starts_seconds)
    if not starts or starts[0] > 0:
        starts.insert(0, 0.0)
    lines = [
        f"{format_timestamp(start)} Track {index}"
        for index, start in enumerate(starts, start=1)
    ]
    return "\n\n".join(lines) + "\n"
