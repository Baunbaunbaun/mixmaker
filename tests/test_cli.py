import subprocess
from pathlib import Path

import pytest

from mixmaker.cli import main
from mixmaker.media import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS


def test_audio_file_writes_youtube_tracklist(tmp_path: Path) -> None:
    source = tmp_path / "mix.wav"
    output = tmp_path / "out" / "mix.txt"
    _wav(source)

    assert main([str(source), "-o", str(output)]) == 0
    assert output.read_text(encoding="utf-8") == "00:00 Track 1\n"


def test_video_file_writes_txt_next_to_the_input(tmp_path: Path) -> None:
    source = tmp_path / "Sixtus.mp4"
    _video_with_audio(source)

    assert main([str(source)]) == 0
    assert (tmp_path / "Sixtus.txt").read_text(encoding="utf-8") == "00:00 Track 1\n"


def test_rejects_a_missing_file(tmp_path: Path, capsys) -> None:
    missing = tmp_path / "missing.mp4"

    assert main([str(missing)]) == 1
    assert "not found" in capsys.readouterr().err


def test_rejects_a_directory(tmp_path: Path, capsys) -> None:
    assert main([str(tmp_path)]) == 1
    assert "not a file" in capsys.readouterr().err


def test_supported_formats_are_the_three_most_common() -> None:
    assert AUDIO_EXTENSIONS == {".mp3", ".wav", ".m4a"}
    assert VIDEO_EXTENSIONS == {".mp4", ".mov", ".mkv"}


@pytest.mark.parametrize("suffix", [".mp3", ".wav", ".m4a", ".mp4", ".mov", ".mkv", ".MP3", ".MOV"])
def test_accepts_common_audio_and_video_formats(tmp_path: Path, suffix: str) -> None:
    source = tmp_path / f"mix{suffix}"
    output = tmp_path / "tracklist.txt"
    _encode(source)

    assert main([str(source), "-o", str(output)]) == 0
    assert output.read_text(encoding="utf-8") == "00:00 Track 1\n"


@pytest.mark.parametrize("suffix", [".flac", ".aiff", ".ogg", ".avi", ".webm", ".txt"])
def test_rejects_formats_outside_the_common_set(tmp_path: Path, suffix: str, capsys) -> None:
    source = tmp_path / f"mix{suffix}"
    output = tmp_path / "tracklist.txt"
    source.write_text("not a supported mix", encoding="utf-8")

    assert main([str(source), "-o", str(output)]) == 1
    error = capsys.readouterr().err
    assert "Unsupported format" in error
    assert "mp3, wav, or m4a" in error
    assert "mp4, mov, or mkv" in error
    assert not output.exists()


def test_rejects_a_supported_extension_with_unreadable_contents(tmp_path: Path, capsys) -> None:
    source = tmp_path / "broken.mp3"
    output = tmp_path / "tracklist.txt"
    source.write_text("not audio", encoding="utf-8")

    assert main([str(source), "-o", str(output)]) == 1
    assert "Could not read media file" in capsys.readouterr().err
    assert not output.exists()


def test_rejects_video_without_audio(tmp_path: Path, capsys) -> None:
    source = tmp_path / "picture.mp4"
    _video_only(source)

    assert main([str(source)]) == 1
    assert "no audio stream" in capsys.readouterr().err
    assert not (tmp_path / "picture.txt").exists()


def test_refuses_to_overwrite_the_input_file(tmp_path: Path, capsys) -> None:
    source = tmp_path / "mix.wav"
    _wav(source)

    assert main([str(source), "-o", str(source)]) == 1
    assert "same as the input" in capsys.readouterr().err


def _wav(path: Path) -> None:
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=44100:cl=mono",
        "-t",
        "1",
        "-c:a",
        "pcm_s16le",
        path,
    )


def _video_with_audio(path: Path) -> None:
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=160x120:d=1",
        "-shortest",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        path,
    )


def _video_only(path: Path) -> None:
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=160x120:d=1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        path,
    )


def _encode(path: Path) -> None:
    kind = path.suffix.lower()
    if kind == ".wav":
        _wav(path)
    elif kind == ".mp3":
        _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "libmp3lame", path)
    elif kind == ".m4a":
        _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "aac", path)
    elif kind in {".mp4", ".mov", ".mkv"}:
        _video_with_audio(path)
    else:
        raise AssertionError(f"No encoder for {kind}")


def _ffmpeg(*args: str | Path) -> None:
    subprocess.run(["ffmpeg", "-y", *[str(arg) for arg in args]], check=True, capture_output=True)
