"""Find the times where one track takes over from the previous one.

Each second of audio becomes a timbre signature and a harmony signature.
A change is a moment where the pattern behind it agrees with itself, the
pattern ahead of it agrees with itself, and the two patterns do not agree
with each other. The same check runs on a short window, a medium window,
and a long window, because a blend and a hard cut do not show up at the
same scale. A peak on any of those curves can start a new chapter. The
search keeps candidates at least 16 seconds apart, which is close enough
to keep a change that sits beside a stronger neighbor. The finished
chapters are then thinned to at least 60 seconds apart, and the stronger
cut is the one that stays.
"""

from __future__ import annotations

import numpy as np

from mixmaker.audio import SAMPLE_RATE, load_mono
from mixmaker.media import Media

# How much of the repeating pattern to compare on each side of a moment.
KERNEL_SECONDS = 16
# Short, medium, and long windows. A blend and a hard cut peak on different ones.
KERNELS = (8, 16, 32)
# Shortest time between two candidate cuts. A wider gap hid real changes beside a stronger peak.
MIN_TRACK_SECONDS = 16
# Shortest time between two finished chapters. Christian rarely starts a new track sooner.
MIN_CHAPTER_SECONDS = 60
# A chapter longer than this is long enough to hide another track. Verified mixes
# usually leave about three minutes between tracks, so four minutes gets a second look.
LONG_CHAPTER_SECONDS = 240
# Novelty below this is the same pattern continuing, not a new track.
MINIMUM_NOVELTY = 0.005
# Cosine distance between the bass notes of the half-minute before a moment
# and the half-minute after it. Above this, the bass line itself has changed.
MINIMUM_BASS_CHANGE = 0.009
BASS_BEFORE_SECONDS = 30
BASS_AFTER_SECONDS = 30
BASS_GAP_SECONDS = 8
N_BANDS = 24
N_FFT = 2048
HOP = 512


def detect_boundaries(media: Media) -> list[float]:
    """Return chapter starts in seconds. The first start is always 0."""
    samples = load_mono(media.path)
    return boundaries_from_samples(samples, SAMPLE_RATE)


def boundaries_from_samples(
    samples: np.ndarray,
    sample_rate: int,
    kernel_seconds: int = KERNEL_SECONDS,
    min_track_seconds: int = MIN_TRACK_SECONDS,
    chapter_gap_seconds: int = MIN_CHAPTER_SECONDS,
) -> list[float]:
    timbre = second_signatures(samples, sample_rate)
    if len(timbre) == 0:
        return [0.0]
    chroma = chroma_signatures(samples, sample_rate)
    curves = _novelty_curves(timbre) + _novelty_curves(chroma)
    score = _combined_score(curves)
    candidates = _peaks_from_score(score, curves, min_track_seconds)
    return _chapters_at_least(candidates, score, chapter_gap_seconds)


def second_signatures(samples: np.ndarray, sample_rate: int, n_bands: int = N_BANDS) -> np.ndarray:
    """One normalized timbre vector per complete second of audio."""
    n_seconds = len(samples) // sample_rate
    if n_seconds == 0 or len(samples) < N_FFT:
        return np.zeros((0, n_bands), dtype=np.float32)

    bank = _mel_filterbank(sample_rate, N_FFT, n_bands)
    window = np.hanning(N_FFT).astype(np.float32)
    sums = np.zeros((n_seconds, n_bands), dtype=np.float64)
    counts = np.zeros(n_seconds, dtype=np.float64)
    chunk_size = sample_rate * 60
    offset = 0
    while offset + N_FFT <= len(samples):
        chunk_end = min(len(samples), offset + chunk_size + N_FFT)
        chunk = samples[offset:chunk_end]
        frame_count = 1 + (len(chunk) - N_FFT) // HOP
        frames = np.lib.stride_tricks.as_strided(
            chunk,
            shape=(frame_count, N_FFT),
            strides=(chunk.strides[0] * HOP, chunk.strides[0]),
            writeable=False,
        )
        spectrum = np.abs(np.fft.rfft(frames * window, axis=1))
        mel = np.log1p(spectrum @ bank.T)
        frame_starts = offset + np.arange(frame_count) * HOP
        in_this_chunk = frame_starts < offset + chunk_size
        second_index = frame_starts[in_this_chunk] // sample_rate
        mel = mel[in_this_chunk]
        keep = second_index < n_seconds
        np.add.at(sums, second_index[keep], mel[keep])
        np.add.at(counts, second_index[keep], 1.0)
        offset += chunk_size

    counted = counts > 0
    sums[counted] /= counts[counted, None]
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    return (sums / np.maximum(norms, 1e-8)).astype(np.float32)


def chroma_signatures(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """One normalized harmony vector per complete second.

    Energy from 80 Hz to 5 kHz is folded into the twelve pitch classes, so a
    key change shows up when the timbre does not.
    """
    return _pitch_signatures(samples, sample_rate, low=80.0, high=5000.0)


def bass_signatures(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """One normalized bass-note vector per complete second.

    Only 40–200 Hz is kept, folded into the twelve pitch classes. That is the
    bass line, without the drums and vocals that make two funk tracks look alike.
    """
    return _pitch_signatures(samples, sample_rate, low=40.0, high=200.0)


def _pitch_signatures(samples: np.ndarray, sample_rate: int, low: float, high: float) -> np.ndarray:
    n_seconds = len(samples) // sample_rate
    if n_seconds == 0 or len(samples) < N_FFT:
        return np.zeros((0, 12), dtype=np.float32)

    pitches = _pitch_class_bins(sample_rate, N_FFT, low, high)
    window = np.hanning(N_FFT).astype(np.float32)
    sums = np.zeros((n_seconds, 12), dtype=np.float64)
    counts = np.zeros(n_seconds, dtype=np.float64)
    chunk_size = sample_rate * 60
    offset = 0
    while offset + N_FFT <= len(samples):
        chunk_end = min(len(samples), offset + chunk_size + N_FFT)
        chunk = samples[offset:chunk_end]
        frame_count = 1 + (len(chunk) - N_FFT) // HOP
        frames = np.lib.stride_tricks.as_strided(
            chunk,
            shape=(frame_count, N_FFT),
            strides=(chunk.strides[0] * HOP, chunk.strides[0]),
            writeable=False,
        )
        spectrum = np.abs(np.fft.rfft(frames * window, axis=1))
        energy = np.zeros((frame_count, 12), dtype=np.float64)
        for pitch, bins in enumerate(pitches):
            if len(bins):
                energy[:, pitch] = spectrum[:, bins].sum(axis=1)
        energy = np.log1p(energy)
        frame_starts = offset + np.arange(frame_count) * HOP
        in_this_chunk = frame_starts < offset + chunk_size
        second_index = frame_starts[in_this_chunk] // sample_rate
        energy = energy[in_this_chunk]
        keep = second_index < n_seconds
        np.add.at(sums, second_index[keep], energy[keep])
        np.add.at(counts, second_index[keep], 1.0)
        offset += chunk_size

    counted = counts > 0
    sums[counted] /= counts[counted, None]
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    return (sums / np.maximum(norms, 1e-8)).astype(np.float32)


def _pitch_class_bins(sample_rate: int, n_fft: int, low: float, high: float) -> list[np.ndarray]:
    frequencies = np.fft.rfftfreq(n_fft, d=1 / sample_rate)
    keep = (frequencies >= low) & (frequencies <= high)
    midi = np.zeros(frequencies.shape, dtype=np.int64)
    midi[keep] = np.round(69 + 12 * np.log2(frequencies[keep] / 440)).astype(np.int64)
    classes = midi % 12
    return [np.flatnonzero(keep & (classes == pitch)) for pitch in range(12)]


def _cuts_from_signatures(
    signatures: np.ndarray,
    starts: list[float],
    kernel_seconds: int,
    min_track_seconds: int,
    duration: int,
) -> list[float]:
    """Add cuts where this signature changes inside a chapter that can hide a track."""
    interiors = _long_gap_interiors(starts, duration, min_track_seconds)
    if not interiors or len(signatures) < kernel_seconds * 2 + 1:
        return starts
    novelty = _smooth(_pattern_novelty(signatures, kernel_seconds), width=5)
    return _peaks_from_novelty(novelty, kernel_seconds, min_track_seconds, starts, interiors)


def _long_gap_interiors(starts: list[float], duration: int, min_track_seconds: int) -> list[tuple[int, int]]:
    """Interiors of chapters longer than two minimum tracks.

    A new cut has to sit a full track away from both edges, so a shorter
    chapter has no room for one.
    """
    points = [0.0, *sorted(start for start in starts if start > 0), float(duration)]
    interiors = []
    for left, right in zip(points, points[1:]):
        if right - left <= max(2 * min_track_seconds, LONG_CHAPTER_SECONDS):
            continue
        inner_left = int(np.ceil(left + min_track_seconds))
        inner_right = int(np.floor(right - min_track_seconds))
        if inner_right > inner_left:
            interiors.append((inner_left, inner_right))
    return interiors


def _peaks_from_novelty(
    novelty: np.ndarray,
    kernel_seconds: int,
    min_track_seconds: int,
    starts: list[float],
    interiors: list[tuple[int, int]],
) -> list[float]:
    threshold = _threshold(novelty, kernel_seconds)
    horizon = min(35, min_track_seconds)
    found = list(starts)
    for index in _strongest_first(novelty):
        if novelty[index] < threshold:
            break
        if index < kernel_seconds or index > len(novelty) - kernel_seconds:
            continue
        if not any(left <= index <= right for left, right in interiors):
            continue
        if not _is_local_peak(novelty, index):
            continue
        moment = float(_later_crest(novelty, index, horizon=horizon))
        if any(abs(moment - earlier) < min_track_seconds for earlier in found):
            continue
        found.append(moment)
    return sorted(found)


def _bass_change(signatures: np.ndarray) -> np.ndarray:
    """How much the bass line after a moment disagrees with the bass line before it."""
    change = np.zeros(len(signatures), dtype=np.float64)
    before = BASS_BEFORE_SECONDS
    after = BASS_AFTER_SECONDS
    gap = BASS_GAP_SECONDS
    if len(signatures) <= before + after + 2 * gap:
        return change
    prefix = np.vstack([np.zeros((1, signatures.shape[1])), np.cumsum(signatures, axis=0)])
    for index in range(before + gap, len(signatures) - (after + gap)):
        left = (prefix[index - gap] - prefix[index - gap - before]) / before
        right = (prefix[index + gap + after] - prefix[index + gap]) / after
        scale = np.linalg.norm(left) * np.linalg.norm(right)
        if scale == 0:
            continue
        change[index] = 1.0 - float(np.dot(left, right) / scale)
    return _smooth(change, width=5)


def _insert_distant_peaks(
    starts: list[float],
    curve: np.ndarray,
    min_track_seconds: int,
    minimum: float,
) -> list[float]:
    """Add a cut where the curve peaks, when that peak is a full track away from the cuts already found."""
    found = list(starts)
    order = sorted(
        (index for index in range(1, len(curve) - 1) if curve[index] >= minimum),
        key=lambda index: curve[index],
        reverse=True,
    )
    for index in order:
        if not _is_local_peak(curve, index):
            continue
        if any(abs(index - earlier) < min_track_seconds for earlier in found):
            continue
        found.append(float(index))
    return sorted(found)


def boundaries_from_signatures(
    signatures: np.ndarray,
    kernel_seconds: int = KERNEL_SECONDS,
    min_track_seconds: int = MIN_TRACK_SECONDS,
) -> list[float]:
    if len(signatures) < kernel_seconds * 2 + 1:
        return [0.0]

    novelty = _smooth(_pattern_novelty(signatures, kernel_seconds), width=5)
    threshold = _threshold(novelty, kernel_seconds)
    earliest = max(kernel_seconds, min_track_seconds)
    starts = [0.0]
    for index in _strongest_first(novelty):
        if novelty[index] < threshold:
            break
        if index < earliest or index > len(novelty) - kernel_seconds:
            continue
        if not _is_local_peak(novelty, index):
            continue
        # Look far enough to catch the second crest of a blend, but not past
        # the shortest track, where the next record would already be starting.
        moment = float(_later_crest(novelty, index, horizon=min(35, min_track_seconds)))
        if any(abs(moment - earlier) < min_track_seconds for earlier in starts):
            continue
        starts.append(moment)
    return sorted(starts)


def _later_crest(novelty: np.ndarray, peak: int, horizon: int = 55) -> int:
    """Move a cut from the first impact of a blend to the crest where the new track takes over.

    The later crest has to be a real second peak: at least a quarter of the
    first one, with a clear dip between them. A single sharp cut stays put.
    """
    limit = min(len(novelty) - 2, peak + horizon)
    later: list[int] = []
    for index in range(peak + 8, limit):
        # Once the blend has fallen silent, a later wiggle is not the new track.
        if float(novelty[peak:index].min()) < 0:
            break
        if novelty[index] < 0.25 * novelty[peak]:
            continue
        if not _is_local_peak(novelty, index):
            continue
        if float(novelty[peak:index].min()) >= 0.25 * novelty[peak]:
            continue
        later.append(index)
    if not later:
        return peak
    return later[-1]


def _novelty_curves(signatures: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Novelty of one signature at each window length, sharing one similarity table."""
    integral = _similarity_integral(signatures)
    return [
        (kernel, _smooth(_novelty_from_integral(integral, kernel), width=5))
        for kernel in KERNELS
    ]


def _similarity_integral(signatures: np.ndarray) -> np.ndarray:
    similarity = signatures @ signatures.T
    return np.pad(similarity, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)


def _combined_score(curves: list[tuple[int, np.ndarray]]) -> np.ndarray:
    """Strongest standardized novelty at each second.

    Each curve is centered on its own middle, so a short window and a long
    window can be compared. The second keeps the highest of those scores.
    """
    length = len(curves[0][1])
    stacked = []
    for kernel, novelty in curves:
        scaled = np.zeros(length, dtype=np.float64)
        valid = novelty[kernel : length - kernel]
        if len(valid):
            spread = float(valid.std()) or 1.0
            scaled[kernel : length - kernel] = (valid - valid.mean()) / spread
        stacked.append(scaled)
    return np.max(stacked, axis=0)


def _chapters_at_least(candidates: list[float], score: np.ndarray, gap_seconds: int) -> list[float]:
    """Keep finished chapters at least gap_seconds apart, strongest cut first.

    A cut that sits inside the first gap is moved to the gap instead of being
    dropped, so a change just after the start can still be marked. 0:00 always stays.
    """
    if gap_seconds <= 0 or len(candidates) <= 1:
        return list(candidates)

    def strength(moment: float) -> float:
        if moment <= 0:
            return float("inf")
        index = min(len(score) - 1, max(0, int(round(moment))))
        return float(score[index])

    kept: list[float] = []
    for moment in sorted(candidates, key=strength, reverse=True):
        placed = float(gap_seconds) if 0 < moment < gap_seconds else moment
        if any(abs(placed - earlier) < gap_seconds for earlier in kept):
            continue
        kept.append(placed)
    return sorted(kept)


def _peaks_from_score(
    score: np.ndarray,
    curves: list[tuple[int, np.ndarray]],
    min_track_seconds: int,
) -> list[float]:
    """Keep a peak when any window says the pattern changed, strongest first."""
    starts = [0.0]
    edge = min(kernel for kernel, _novelty in curves)
    for index in _strongest_first(score):
        if score[index] <= 0:
            break
        if index < min_track_seconds or index > len(score) - edge:
            continue
        if not _peak_on_any_curve(curves, index):
            continue
        if any(abs(index - earlier) < min_track_seconds for earlier in starts):
            continue
        starts.append(float(index))
    return sorted(starts)


def _peak_on_any_curve(curves: list[tuple[int, np.ndarray]], index: int) -> bool:
    for kernel, novelty in curves:
        if index < kernel or index > len(novelty) - kernel:
            continue
        if _is_local_peak(novelty, index):
            return True
    return False


def _pattern_novelty(signatures: np.ndarray, kernel: int) -> np.ndarray:
    """How much the repeating pattern on the left differs from the one on the right."""
    return _novelty_from_integral(_similarity_integral(signatures), kernel)


def _novelty_from_integral(integral: np.ndarray, kernel: int) -> np.ndarray:
    length = integral.shape[0] - 1
    novelty = np.zeros(length, dtype=np.float64)
    area = float(kernel * kernel)
    for index in range(kernel, length - kernel):
        before_with_before = _window(integral, index - kernel, index, index - kernel, index)
        after_with_after = _window(integral, index, index + kernel, index, index + kernel)
        before_with_after = _window(integral, index - kernel, index, index, index + kernel)
        after_with_before = _window(integral, index, index + kernel, index - kernel, index)
        novelty[index] = (before_with_before + after_with_after - before_with_after - after_with_before) / area
    return novelty


def _window(integral: np.ndarray, row0: int, row1: int, col0: int, col1: int) -> float:
    return float(integral[row1, col1] - integral[row0, col1] - integral[row1, col0] + integral[row0, col0])


def _smooth(values: np.ndarray, width: int) -> np.ndarray:
    kernel = np.ones(width, dtype=np.float64) / width
    return np.convolve(values, kernel, mode="same")


def _threshold(novelty: np.ndarray, kernel: int) -> float:
    valid = novelty[kernel : len(novelty) - kernel]
    if len(valid) == 0:
        return 1.0
    median = float(np.median(valid))
    spread = float(np.median(np.abs(valid - median)))
    return max(MINIMUM_NOVELTY, median + 4 * spread)


def _strongest_first(distance: np.ndarray) -> list[int]:
    return [int(index) for index in np.argsort(distance)[::-1]]


def _is_local_peak(distance: np.ndarray, index: int) -> bool:
    neighborhood = distance[max(0, index - 2) : index + 3]
    return bool(distance[index] >= neighborhood.max() - 1e-12)


def _mel_filterbank(sample_rate: int, n_fft: int, n_bands: int) -> np.ndarray:
    def hz_to_mel(hz: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)

    low = hz_to_mel(np.array(60.0))
    high = hz_to_mel(np.array(sample_rate / 2))
    centers = mel_to_hz(np.linspace(low, high, n_bands + 2))
    bins = np.floor((n_fft + 1) * centers / sample_rate).astype(int)
    bank = np.zeros((n_bands, n_fft // 2 + 1), dtype=np.float32)
    for band in range(n_bands):
        left, center, right = int(bins[band]), int(bins[band + 1]), int(bins[band + 2])
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        rising = np.arange(left, center)
        falling = np.arange(center, right)
        rising = rising[(rising >= 0) & (rising < bank.shape[1])]
        falling = falling[(falling >= 0) & (falling < bank.shape[1])]
        if len(rising):
            bank[band, rising] = (rising - left) / (center - left)
        if len(falling):
            bank[band, falling] = (right - falling) / (right - center)
    return bank
