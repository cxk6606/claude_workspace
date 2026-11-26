"""NSTDB noise bank and noise injection.

Protocol (fixed for every method so comparisons are paired):
* NSTDB records bw / ma / em (360 Hz, 2 channels) are resampled to 100 Hz.
* Each channel is split in time into contiguous train / val / test parts
  (default 60 % / 20 % / 20 %), so noise used at test time is never seen in training.
* SNR is defined after resampling, on the 100 Hz signal:
      SNR = 10 log10( P_signal / P_noise )
  P_signal = mean power of the whole clean 10 s record,
  P_noise  = mean power of the injected noise segment (after mean removal).
* The injected segment is mean-removed and tapered with a 0.2 s raised-cosine
  ramp at both ends, which avoids artificial step discontinuities.
"""
import numpy as np

NOISE_TYPES = ("bw", "ma", "em")
SPLITS = ("train", "val", "test")


class NoiseBank:
    def __init__(self, path):
        d = np.load(path)
        self.data = {}
        for s in SPLITS:
            for t in NOISE_TYPES:
                self.data[(s, t)] = d[f"{s}_{t}"].astype(np.float32)  # (n_ch, L)

    def segment(self, split, ntype, length, rng):
        arr = self.data[(split, ntype)]
        ch = int(rng.integers(arr.shape[0]))
        if arr.shape[1] <= length:
            raise ValueError(f"noise split {split}/{ntype} shorter than {length} samples")
        off = int(rng.integers(arr.shape[1] - length))
        return arr[ch, off:off + length].copy()


def _taper(n, fs=100, ramp_s=0.2):
    w = np.ones(n, dtype=np.float32)
    r = min(int(ramp_s * fs), n // 2)
    if r > 0:
        ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, r, dtype=np.float32)))
        w[:r] = ramp
        w[-r:] = ramp[::-1]
    return w


def inject(clean, noise_seg, start, snr_db):
    """Add `noise_seg` to `clean` at `start` with the given SNR (dB)."""
    clean = np.asarray(clean, dtype=np.float32)
    seg = noise_seg - noise_seg.mean()
    seg = seg * _taper(len(seg))
    ps = float(np.mean(clean ** 2)) + 1e-12
    pn = float(np.mean(seg ** 2)) + 1e-12
    scale = np.sqrt(ps / (pn * 10 ** (snr_db / 10.0)))
    out = clean.copy()
    end = min(start + len(seg), len(clean))
    out[start:end] += scale * seg[: end - start]
    mask = np.zeros(len(clean), dtype=np.uint8)
    mask[start:end] = 1
    return out, mask


def random_local(clean, bank, rng, split="train", p_noise=0.8, dur_range=(1.0, 5.0),
                 snr_range=(-6.0, 12.0), fs=100):
    """Training-time corruption: random type, duration, position and SNR."""
    n = len(clean)
    if rng.random() >= p_noise:
        return clean.astype(np.float32).copy(), np.zeros(n, dtype=np.uint8)
    ntype = NOISE_TYPES[int(rng.integers(len(NOISE_TYPES)))]
    L = int(round(rng.uniform(*dur_range) * fs))
    start = int(rng.integers(0, n - L + 1))
    snr = rng.uniform(*snr_range)
    return inject(clean, bank.segment(split, ntype, L, rng), start, snr)


def fixed_condition(clean, bank, rng, ntype, snr_db, mode="local", split="test",
                    local_start_s=3.0, local_dur_s=3.0, fs=100):
    """Evaluation-time corruption. mode: 'local' (fixed 3 s window) or 'whole'."""
    n = len(clean)
    if mode == "local":
        start, L = int(local_start_s * fs), int(local_dur_s * fs)
    elif mode == "whole":
        start, L = 0, n
    else:
        raise ValueError(mode)
    return inject(clean, bank.segment(split, ntype, L, rng), start, snr_db)
