"""Prepare MIT-BIH NSTDB noise records (bw, ma, em) -> one .npz noise bank.

Usage:
    python scripts/prepare_nstdb.py --root /path/to/nstdb/1.0.0 --out data/nstdb.npz

Each record (2 channels, 360 Hz, ~30 min) is resampled to 100 Hz and every channel is
split in time into contiguous train / val / test parts (default 0.6 / 0.2 / 0.2).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from afnr.preprocess import FS, resample  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/nstdb.npz")
    ap.add_argument("--split", type=float, nargs=3, default=[0.6, 0.2, 0.2])
    args = ap.parse_args()
    import wfdb

    out = {}
    fr = np.cumsum([0] + list(args.split))
    fr = fr / fr[-1]
    for t in ("bw", "ma", "em"):
        rec = wfdb.rdrecord(os.path.join(args.root, t))
        sig = resample(rec.p_signal.T, rec.fs, FS).astype(np.float32)  # (n_ch, L)
        L = sig.shape[1]
        for s, a, b in zip(("train", "val", "test"), fr[:-1], fr[1:]):
            out[f"{s}_{t}"] = sig[:, int(a * L):int(b * L)]
        print(t, "channels", sig.shape[0], "| min per split:",
              {s: round(out[f'{s}_{t}'].shape[1] / FS / 60, 1) for s in ('train', 'val', 'test')})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
