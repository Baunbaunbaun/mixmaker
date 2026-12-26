# mixmaker

mixmaker builds a tracklist from a DJ mix so you can paste it into the description when you upload to YouTube or Mixcloud.

Give it the video or audio file of the mix. It listens for the moments where one track takes over from the last, and writes a timestamped list. The first line is always `00:00`, which is what YouTube needs in order to turn the list into chapters.

```text
00:00 Track 1

02:24 Track 2

07:26 Track 3
```

Titles are placeholders for now. The tool finds when the track changes. It does not yet name the records.

## Install

You need [ffmpeg](https://ffmpeg.org/) (the `ffmpeg` and `ffprobe` commands) and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Baunbaunbaun/mixmaker.git
cd mixmaker
uv sync
```

## Usage

```bash
uv run mixmaker path/to/mix.mp4
```

That writes `mix.txt` next to the video and prints the path. Choose another path with `-o`:

```bash
uv run mixmaker path/to/mix.wav -o tracklist.txt
```

Audio: `mp3`, `wav`, `m4a`. Video: `mp4`, `mov`, `mkv`. A video without an audio track is rejected. Nothing is kept from the file except the tracklist.

Paste the text into the video description. On YouTube, chapters appear when the list starts at `00:00`, has at least three timestamps, and each chapter is at least 10 seconds. The same list works as the tracklist in a Mixcloud description.

Cuts land close to the change, not always on the exact second the new record becomes the one you would name. The detector listens for a change in timbre and in harmony, on a short window and on a longer one, and it keeps the weaker shifts as well as the obvious ones. The search keeps candidate cuts that are at least 16 seconds apart. The finished chapters are then kept at least 60 seconds apart, and the stronger cut stays. Extra timestamps are expected: missing a change is worse than marking one too many.

## Checking against real mixes

`tests/mixes.json` lists mixes that already have a timed tracklist: where each record starts in the recording. Rekordbox and iTunes exports are listed under `not_timed`, because their time column is the length of the record, not its place in the mix.

The files are long, so the normal test run leaves them out. Score them with:

```bash
MIXMAKER_BROAD=1 uv run pytest tests/test_broad.py -s
```
