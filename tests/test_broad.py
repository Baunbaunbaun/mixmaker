"""Score the detector against the timed mixes in tests/mixes.json.

These files are long. The normal suite skips them.

    MIXMAKER_BROAD=1 uv run pytest tests/test_broad.py -s
"""

import os
from pathlib import Path

import pytest

from mixmaker.audio import SAMPLE_RATE, load_mono
from mixmaker.boundaries import boundaries_from_samples
from mixmaker.tracklist import format_timestamp
from catalog import expected_chapters, load_catalog, media_path

CATALOG = load_catalog(Path(__file__).parent / "mixes.json")
BROAD = os.environ.get("MIXMAKER_BROAD") == "1"


def _hits(found: list[float], expected: list[int], tolerance: float) -> tuple[int, list[str]]:
    unused = set(range(len(found)))
    notes = []
    hits = 0
    for stamp, title in expected:
        close = [index for index in unused if abs(found[index] - stamp) <= tolerance]
        if not close:
            notes.append(f"miss {format_timestamp(stamp)} {title}")
            continue
        index = min(close, key=lambda item: abs(found[item] - stamp))
        unused.remove(index)
        hits += 1
    for index in sorted(unused):
        notes.append(f"extra {format_timestamp(found[index])}")
    return hits, notes


@pytest.mark.skipif(not BROAD, reason="set MIXMAKER_BROAD=1 to score the mixtape catalog")
@pytest.mark.parametrize("mix", CATALOG["mixes"], ids=lambda mix: mix["id"])
def test_timed_mix(mix, capsys):
    path = media_path(CATALOG, mix)
    if not path.exists():
        pytest.skip(f"missing {path}")
    with capsys.disabled():
        print(f"\nscoring {mix['id']}", flush=True)
    samples = load_mono(path)
    found = boundaries_from_samples(samples, SAMPLE_RATE)
    expected = expected_chapters(CATALOG, mix)
    hits, notes = _hits(found, expected, CATALOG["tolerance_seconds"])
    with capsys.disabled():
        print(f"\n{mix['id']}: {hits}/{len(expected)} within {CATALOG['tolerance_seconds']}s")
        for note in notes:
            print(f"  {note}")
    assert hits >= 1
