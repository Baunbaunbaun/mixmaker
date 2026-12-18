"""Find the times where one track takes over from the previous one."""

from mixmaker.media import Media


def detect_boundaries(media: Media) -> list[float]:
    """Return chapter starts in seconds.

    Boundary detection is the next step. Until then the mix is one chapter
    that starts with the file.
    """
    del media
    return [0.0]
