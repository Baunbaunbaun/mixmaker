from pathlib import Path

import pytest

from catalog import expected_chapters, load_catalog, parse_chapter_line, parse_csv_times, parse_dotted

CATALOG_PATH = Path(__file__).parent / "mixes.json"
ROOT = Path("/Volumes/baunbaunHUB/dj/Mixtapes")


def test_chapter_line_reads_minutes_and_hours():
    assert parse_chapter_line("00:00 Birthe Kjær") == (0, "Birthe Kjær")
    assert parse_chapter_line("02:25 Boz Scaggs - Lowdown") == (145, "Boz Scaggs - Lowdown")
    assert parse_chapter_line("1:03:30 Patrice Rushen") == (3810, "Patrice Rushen")


def test_dotted_line_is_hours_minutes_seconds():
    chapters = parse_dotted(
        "Sugar Daddy,Sweet Soca Music 00.00.00\n"
        "Tank and the Bangas,No Id 0.48.50\n"
        "People Under The Stairs,At The Disco 01.01.40\n"
        ",,\n"
    )
    assert [stamp for stamp, _title in chapters] == [0, 48 * 60 + 50, 3600 + 60 + 40]


def test_csv_times_keep_quoted_commas_and_sort_later():
    chapters = parse_csv_times(
        'Don Blackman,Holding You, Loving You,00:00\n'
        'Mamaluke,"Duna (10"" version)",06:45\n'
        "Patrice Rushen,Forget Me Nots,1:03:30\n"
    )
    assert chapters[1] == (6 * 60 + 45, 'Mamaluke,Duna (10" version)')
    assert chapters[2][0] == 63 * 60 + 30


def test_catalog_lists_the_timed_mixes():
    catalog = load_catalog(CATALOG_PATH)
    assert [mix["id"] for mix in catalog["mixes"]] == [
        "sixtus",
        "housemix",
        "smugkro",
        "wedding-hygge",
        "robertas",
        "halloween",
        "vejle",
        "house-of-summer",
        "funky-thursday",
        "conman",
        "elbo-room",
        "junisex",
        "november-mess",
        "bagjul-2010",
        "palaego",
        "dakarma",
        "funky-thursday-oct",
        "drunk-after-midnight",
        "catwalk",
        "autumn-soul",
        "stil-studie",
    ]


def test_embedded_chapters_start_at_zero():
    catalog = load_catalog(CATALOG_PATH)
    for mix in catalog["mixes"]:
        if "chapters" not in mix:
            continue
        chapters = expected_chapters(catalog, mix)
        assert chapters[0][0] == 0
        assert len(chapters) >= 3


@pytest.mark.skipif(not ROOT.exists(), reason="mixtape drive is not mounted")
def test_tracklist_files_parse():
    catalog = load_catalog(CATALOG_PATH)
    for mix in catalog["mixes"]:
        if "tracklist" not in mix:
            continue
        chapters = expected_chapters(catalog, mix)
        assert chapters[0][0] == 0
        assert chapters == sorted(chapters, key=lambda chapter: chapter[0])
        assert len(chapters) >= 10
