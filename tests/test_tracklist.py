from mixmaker.tracklist import format_timestamp, render_tracklist

SIXTUS_STARTS = [
    (0, "00:00"),
    (145, "02:25"),
    (428, "07:08"),
    (606, "10:06"),
    (780, "13:00"),
    (1025, "17:05"),
    (1291, "21:31"),
    (1476, "24:36"),
    (1680, "28:00"),
    (1851, "30:51"),
]


def test_formats_sixtus_chapter_times() -> None:
    text = render_tracklist([start for start, _stamp in SIXTUS_STARTS])
    chapters = [line for line in text.splitlines() if line]
    assert text.endswith("\n")
    assert "\n\n" in text
    for index, (_start, stamp) in enumerate(SIXTUS_STARTS, start=1):
        assert chapters[index - 1] == f"{stamp} Track {index}"


def test_formats_timestamps_past_one_hour() -> None:
    assert format_timestamp(3661) == "1:01:01"


def test_first_chapter_is_always_the_start_of_the_file() -> None:
    assert render_tracklist([12.8]) == "00:00 Track 1\n\n00:12 Track 2\n"
