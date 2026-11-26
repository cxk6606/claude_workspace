"""Signal preprocessing shared by all datasets.

All signals are converted to a single lead (lead II), resampled to FS = 100 Hz,
cropped / zero-padded to N_SAMPLES = 1000 (10 s) and band-pass filtered
(0.5-40 Hz). Filtering is applied to the CLEAN signal before noise injection,
so that baseline-wander noise injected later is not removed again
(see README, "噪声注入协议").
"""
from fractions import Fraction

import numpy as np
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

FS = 100
N_SAMPLES = 1000

# Candidate atrial-evidence interval relative to each R peak (research point 1):
# [R - 370 ms, R - 50 ms]
ATRIAL_START_MS = 370
ATRIAL_END_MS = 50


def resample(x, fs_in, fs_out=FS):
    """Polyphase resampling along the last axis."""
    if fs_in == fs_out:
        return np.asarray(x, dtype=np.float64)
    f = Fraction(int(round(fs_out)), int(round(fs_in))).limit_denominator(1000)
    return resample_poly(np.asarray(x, dtype=np.float64), f.numerator, f.denominator, axis=-1)


def fix_length(x, n=N_SAMPLES):
    x = np.asarray(x)
    if x.shape[-1] >= n:
        return x[..., :n]
    pad = [(0, 0)] * (x.ndim - 1) + [(0, n - x.shape[-1])]
    return np.pad(x, pad)


def bandpass(x, fs=FS, lo=0.5, hi=40.0, order=3):
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def clean_signal(x, fs_in):
    """Raw single-lead signal -> resampled, fixed-length, band-passed float32."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    x = resample(x, fs_in, FS)
    x = fix_length(x, N_SAMPLES)
    x = bandpass(x, FS)
    return x.astype(np.float32)


def detect_rpeaks(x, fs=FS):
    """Simplified Pan-Tompkins R-peak detector for 100 Hz signals.

    band-pass 5-15 Hz -> derivative -> square -> 150 ms moving integration ->
    peak picking (refractory 250 ms) -> refine to max |x| within +-80 ms.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.std() < 1e-8:
        return np.zeros(0, dtype=np.int64)
    sos = butter(2, [5, 15], btype="band", fs=fs, output="sos")
    f = sosfiltfilt(sos, x)
    e = np.diff(f, prepend=f[0]) ** 2
    w = max(1, int(0.15 * fs))
    m = np.convolve(e, np.ones(w) / w, mode="same")
    thr = 0.3 * np.percentile(m, 99)
    if thr <= 0:
        return np.zeros(0, dtype=np.int64)
    pk, _ = find_peaks(m, height=thr, distance=int(0.25 * fs))
    r = int(0.08 * fs)
    med = np.median(x)
    out = []
    for p in pk:
        lo, hi = max(0, p - r), min(len(x), p + r + 1)
        out.append(lo + int(np.argmax(np.abs(x[lo:hi] - med))))
    return np.unique(np.asarray(out, dtype=np.int64))


def atrial_mask(rpeaks, n=N_SAMPLES, fs=FS, start_ms=ATRIAL_START_MS, end_ms=ATRIAL_END_MS):
    """Binary mask of R-peak-anchored candidate atrial intervals."""
    m = np.zeros(n, dtype=np.uint8)
    a, b = int(round(start_ms * fs / 1000)), int(round(end_ms * fs / 1000))
    for rp in rpeaks:
        lo, hi = rp - a, rp - b
        if hi <= 0:
            continue
        m[max(lo, 0):min(hi, n)] = 1
    return m
