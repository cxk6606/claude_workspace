"""Datasets. Inputs are z-scored using statistics of the (possibly noisy) input itself,
because at inference time the clean signal is unknown. The reconstruction target is the
clean signal mapped with the SAME affine transform, so it lives in the input's scale."""
import numpy as np
import torch
from torch.utils.data import Dataset

from .noise import fixed_condition, random_local


def znorm_pair(noisy, clean):
    mu, sd = noisy.mean(), noisy.std() + 1e-6
    return (noisy - mu) / sd, (clean - mu) / sd


def znorm(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-6)


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


class TrainSet(Dataset):
    def __init__(self, X, y, amask, ref_ok, bank, p_noise=0.8, snr_range=(-6, 12), dur_range=(1, 5), seed=0):
        self.X, self.y, self.amask, self.ref_ok = X, y, amask, ref_ok
        self.bank, self.p_noise, self.snr_range, self.dur_range = bank, p_noise, snr_range, dur_range
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        clean = self.X[i].astype(np.float32)
        noisy, nmask = random_local(clean, self.bank, self.rng, "train", self.p_noise,
                                    self.dur_range, self.snr_range)
        xn, tgt = znorm_pair(noisy, clean)
        return {
            "x": torch.from_numpy(xn.astype(np.float32)),
            "target": torch.from_numpy(tgt.astype(np.float32)),
            "x_clean": torch.from_numpy(znorm(clean).astype(np.float32)),
            "amask": torch.from_numpy(self.amask[i].astype(np.float32)),
            "ref_ok": torch.tensor(bool(self.ref_ok[i])),
            "y": torch.tensor(float(self.y[i])),
        }


def worker_init(_):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))


def make_condition(X, bank, cond, seed, split="test"):
    """Deterministically corrupt a whole array X (N, L) for condition `cond`.

    cond: 'clean' | '<mode>_<type>_<snr>' with mode in {local, whole}, e.g. 'local_em_0'.
    The same (cond, seed) gives identical noise for every model -> paired comparison.
    Returns noisy (N, L) float32 and contamination masks (N, L) uint8.
    """
    if cond == "clean":
        return X.astype(np.float32).copy(), np.zeros(X.shape, dtype=np.uint8)
    mode, ntype, snr = cond.split("_")
    rng = np.random.default_rng(seed)
    out = np.empty(X.shape, dtype=np.float32)
    masks = np.empty(X.shape, dtype=np.uint8)
    for i in range(len(X)):
        out[i], masks[i] = fixed_condition(X[i], bank, rng, ntype, float(snr), mode=mode, split=split)
    return out, masks


def cond_seed(cond, realization, base=12345):
    h = sum((j + 1) * ord(c) for j, c in enumerate(cond))
    return base + 1000 * realization + h
