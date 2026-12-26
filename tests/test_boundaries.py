import numpy as np

from mixmaker.boundaries import (
    _chapters_at_least,
    _insert_distant_peaks,
    _later_crest,
    _long_gap_interiors,
    _peaks_from_novelty,
    boundaries_from_samples,
)

SAMPLE_RATE = 22050


def test_a_change_in_signature_starts_a_new_track() -> None:
    samples = np.concatenate([_tone(40, (110, 220, 330)), _tone(40, (700, 1400, 2100))])

    starts = boundaries_from_samples(
        samples,
        SAMPLE_RATE,
        kernel_seconds=6,
        min_track_seconds=15,
        chapter_gap_seconds=15,
    )

    assert starts[0] == 0.0
    assert len(starts) == 2
    assert abs(starts[1] - 40) <= 6


def test_two_signature_changes_become_three_tracks() -> None:
    samples = np.concatenate(
        [
            _tone(30, (110, 220, 330)),
            _tone(30, (700, 1400, 2100)),
            _tone(30, (180, 360, 540)),
        ]
    )

    starts = boundaries_from_samples(
        samples,
        SAMPLE_RATE,
        kernel_seconds=5,
        min_track_seconds=15,
        chapter_gap_seconds=15,
    )

    assert len(starts) == 3
    assert abs(starts[1] - 30) <= 5
    assert abs(starts[2] - 60) <= 5


def test_one_signature_stays_one_track() -> None:
    starts = boundaries_from_samples(
        _tone(60, (110, 220, 330)),
        SAMPLE_RATE,
        kernel_seconds=6,
        min_track_seconds=15,
        chapter_gap_seconds=15,
    )

    assert starts == [0.0]


def test_a_blend_with_two_crests_ends_when_the_new_track_takes_over() -> None:
    novelty = np.zeros(90)
    novelty[28:33] = (0.4, 0.8, 1.0, 0.8, 0.4)
    novelty[40:46] = 0.05
    novelty[52:57] = (0.1, 0.2, 0.3, 0.2, 0.1)

    assert _later_crest(novelty, 30) == 54


def test_a_bass_change_between_two_tracks_is_added() -> None:
    starts = [0.0, 200.0, 500.0]
    curve = np.zeros(600)
    curve[348:353] = (0.004, 0.008, 0.012, 0.008, 0.004)
    curve[210:215] = (0.004, 0.01, 0.02, 0.01, 0.004)

    assert _insert_distant_peaks(starts, curve, min_track_seconds=100, minimum=0.009) == [
        0.0,
        200.0,
        350.0,
        500.0,
    ]


def test_a_ripple_after_the_blend_does_not_move_the_cut() -> None:
    novelty = np.zeros(80)
    novelty[28:33] = (0.4, 0.8, 1.0, 0.8, 0.4)
    novelty[36:42] = -0.2
    novelty[50:55] = (0.1, 0.25, 0.3, 0.25, 0.1)

    assert _later_crest(novelty, 30) == 30


def test_a_single_crest_stays_where_it_is() -> None:
    novelty = np.zeros(80)
    novelty[28:33] = (0.4, 0.8, 1.0, 0.8, 0.4)

    assert _later_crest(novelty, 30) == 30


def test_a_harmonic_peak_is_kept_only_inside_a_long_chapter() -> None:
    novelty = np.zeros(400)
    novelty[118:123] = (0.01, 0.02, 0.05, 0.02, 0.01)
    novelty[268:273] = (0.01, 0.02, 0.08, 0.02, 0.01)
    starts = [0.0, 250.0, 290.0]
    interiors = _long_gap_interiors(starts, 400, min_track_seconds=30)

    found = _peaks_from_novelty(novelty, kernel_seconds=16, min_track_seconds=30, starts=starts, interiors=interiors)

    assert 120 in [round(start) for start in found]
    assert 270 not in [round(start) for start in found]


def test_chapters_closer_than_a_minute_keep_the_stronger_cut() -> None:
    score = np.zeros(200)
    score[40] = 0.4
    score[80] = 1.0
    score[110] = 0.6

    assert _chapters_at_least([0.0, 40.0, 80.0, 110.0], score, 60) == [0.0, 80.0]


def test_a_cut_inside_the_first_minute_moves_to_one_minute() -> None:
    score = np.zeros(200)
    score[50] = 1.0
    score[140] = 0.8

    assert _chapters_at_least([0.0, 50.0, 140.0], score, 60) == [0.0, 60.0, 140.0]


def test_a_clip_shorter_than_two_windows_is_one_track() -> None:
    starts = boundaries_from_samples(_tone(3, (110, 220)), SAMPLE_RATE)

    assert starts == [0.0]


def _tone(seconds: float, frequencies: tuple[float, ...]) -> np.ndarray:
    time = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    wave = sum(np.sin(2 * np.pi * frequency * time) for frequency in frequencies)
    return (wave / len(frequencies)).astype(np.float32)
