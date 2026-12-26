"""Command line entry for mixmaker."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mixmaker.boundaries import detect_boundaries
from mixmaker.media import MediaError, probe
from mixmaker.tracklist import render_tracklist


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mixmaker",
        description="Build a YouTube tracklist from a video or audio file.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Audio file (mp3, wav, m4a) or video file (mp4, mov, mkv)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Tracklist path. Defaults to the input name with a .txt suffix.",
    )
    args = parser.parse_args(argv)
    output_path = args.output if args.output is not None else args.input.with_suffix(".txt")

    try:
        written = write_tracklist(args.input, output_path)
    except MediaError as error:
        print(error, file=sys.stderr)
        return 1

    print(written)
    return 0


def write_tracklist(input_path: Path, output_path: Path) -> Path:
    media = probe(input_path)
    if output_path.resolve() == input_path.resolve():
        raise MediaError("Output path is the same as the input file.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_tracklist(detect_boundaries(media)), encoding="utf-8")
    return output_path


if __name__ == "__main__":
    raise SystemExit(main())
