"""Find the times where one track takes over from the previous one.

Each second of audio becomes a short timbre signature. A track is a stretch
where that signature keeps repeating, like ``iiiii`` turning into ``jjjjj``.
A change is a moment where the pattern behind it agrees with itself, the
pattern ahead of it agrees with itself, and the two patterns do not agree
with each other. A blend often crests twice: once while both tracks still
sound, and again when the new track has taken over. The cut is placed on
that later crest. Two funk tracks can share that pattern and still have
different bass lines, so a bass-line change can mark a track on its own.
"""

from __future__ import annotations

import numpy as np

from mixmaker.audio import SAMPLE_RATE, load_mono
from mixmaker.media import Media

# How much of the repeating pattern to compare on each side of a moment.
KERNEL_SECONDS = 16
# Shortest gap between two tracks. A break inside one funk track is shorter.
MIN_TRACK_SECONDS = 100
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
) -> list[float]:
    signatures = second_signatures(samples, sample_rate)
    starts = boundaries_from_signatures(signatures, kernel_seconds, min_track_seconds)
    bass_changes = _bass_change(bass_signatures(samples, sample_rate))
    return _insert_distant_peaks(starts, bass_changes, min_track_seconds, MINIMUM_BASS_CHANGE)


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


def bass_signatures(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """One normalized bass-note vector per complete second.

    Only 40–200 Hz is kept, folded into the twelve pitch classes. That is the
    bass line, without the drums and vocals that make two funk tracks look alike.
    """
    n_seconds = len(samples) // sample_rate
    if n_seconds == 0 or len(samples) < N_FFT:
        return np.zeros((0, 12), dtype=np.float32)

    pitches = _bass_pitch_classes(sample_rate, N_FFT)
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


def _bass_pitch_classes(sample_rate: int, n_fft: int) -> list[np.ndarray]:
    frequencies = np.fft.rfftfreq(n_fft, d=1 / sample_rate)
    bass = (frequencies >= 40) & (frequencies <= 200)
    midi = np.zeros(frequencies.shape, dtype=np.int64)
    midi[bass] = np.round(69 + 12 * np.log2(frequencies[bass] / 440)).astype(np.int64)
    classes = midi % 12
    return [np.flatnonzero(bass & (classes == pitch)) for pitch in range(12)]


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
        moment = float(_later_crest(novelty, index, horizon=min(55, min_track_seconds // 2)))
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


def _pattern_novelty(signatures: np.ndarray, kernel: int) -> np.ndarray:
    """How much the repeating pattern on the left differs from the one on the right."""
    similarity = signatures @ signatures.T
    integral = np.pad(similarity, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    novelty = np.zeros(len(signatures), dtype=np.float64)
    area = float(kernel * kernel)
    for index in range(kernel, len(signatures) - kernel):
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
