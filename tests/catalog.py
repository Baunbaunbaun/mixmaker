"""Load the mixtape catalog and read a timed tracklist into chapter starts."""

import csv
import json
import re
from pathlib import Path

CHAPTER_LINE = re.compile(r"^(\d+):(\d{2})(?::(\d{2}))?\s+(.*)$")
DOTTED_LINE = re.compile(r"^(.*?)\s+(\d{1,2})\.(\d{2})\.(\d{2})\s*$")


def load_catalog(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def media_path(catalog: dict, entry: dict) -> Path:
    return Path(catalog["root"]) / entry["media"]


def expected_chapters(catalog: dict, entry: dict) -> list[tuple[int, str]]:
    if "chapters" in entry:
        chapters = [parse_chapter_line(line) for line in entry["chapters"]]
    else:
        text = (Path(catalog["root"]) / entry["tracklist"]).read_text(encoding="utf-8-sig")
        if entry["format"] == "dotted":
            chapters = parse_dotted(text)
        elif entry["format"] == "csv":
            chapters = parse_csv_times(text)
        else:
            raise ValueError(f"unknown tracklist format: {entry['format']}")
    chapters.sort(key=lambda chapter: chapter[0])
    return chapters


def parse_chapter_line(line: str) -> tuple[int, str]:
    match = CHAPTER_LINE.match(line.strip())
    if match is None:
        raise ValueError(f"not a chapter line: {line!r}")
    hours_or_minutes, minutes_or_seconds, seconds, title = match.groups()
    if seconds is None:
        stamp = int(hours_or_minutes) * 60 + int(minutes_or_seconds)
    else:
        stamp = int(hours_or_minutes) * 3600 + int(minutes_or_seconds) * 60 + int(seconds)
    return stamp, title


def parse_dotted(text: str) -> list[tuple[int, str]]:
    chapters = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.strip(",") == "":
            continue
        match = DOTTED_LINE.match(line)
        if match is None:
            raise ValueError(f"not a dotted tracklist line: {line!r}")
        title, hours, minutes, seconds = match.groups()
        stamp = int(hours) * 3600 + int(minutes) * 60 + int(seconds)
        chapters.append((stamp, title.strip().rstrip(",")))
    return chapters


def parse_csv_times(text: str) -> list[tuple[int, str]]:
    chapters = []
    for row in csv.reader(text.splitlines()):
        if not row or all(cell.strip() == "" for cell in row):
            continue
        stamp = _csv_stamp(row[-1])
        title = ",".join(cell.strip() for cell in row[:-1]).strip()
        chapters.append((stamp, title))
    return chapters


def _csv_stamp(field: str) -> int:
    parts = field.strip().split(":")
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + int(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + int(seconds)
    raise ValueError(f"not a timestamp: {field!r}")
