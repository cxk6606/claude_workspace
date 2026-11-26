"""Prepare Chapman-Shaoxing (original 10,646-record release) -> one .npz file.

Usage:
    python scripts/prepare_chapman.py --diagnostics /path/Diagnostics.xlsx \
        --ecg_dir /path/ECGData --out data/chapman.npz

Expected layout (figshare release, Zheng et al. 2020):
    Diagnostics.xlsx  with columns FileName, Rhythm, ...
    ECGData/<FileName>.csv  5000 x 12, 500 Hz, header I, II, III, aVR, ...
Rhythm 'AFIB' -> AF = 1. Rhythm 'AF' (= atrial flutter in this database) is excluded.
Records whose lead II is flat / NaN are dropped (the release contains a few).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from afnr.preprocess import atrial_mask, clean_signal, detect_rpeaks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnostics", required=True, help="Diagnostics.xlsx (or .csv)")
    ap.add_argument("--ecg_dir", required=True, help="ECGData folder (raw, not denoised)")
    ap.add_argument("--fs", type=float, default=500)
    ap.add_argument("--out", default="data/chapman.npz")
    args = ap.parse_args()

    if args.diagnostics.endswith(".csv"):
        df = pd.read_csv(args.diagnostics)
    else:
        df = pd.read_excel(args.diagnostics)
    df["Rhythm"] = df["Rhythm"].astype(str).str.strip().str.upper()
    n_flutter = int((df.Rhythm == "AF").sum())
    df = df[df.Rhythm != "AF"].reset_index(drop=True)

    X, A, y, ids = [], [], [], []
    dropped = 0
    for k, row in df.iterrows():
        path = os.path.join(args.ecg_dir, f"{row.FileName}.csv")
        if not os.path.exists(path):
            dropped += 1
            continue
        sig = pd.read_csv(path)
        cols = {c.strip().upper(): c for c in sig.columns}
        x = sig[cols["II"]].values.astype(np.float64)
        if not np.isfinite(x).all() or np.std(x) < 1e-6:
            dropped += 1
            continue
        xc = clean_signal(x, args.fs)
        X.append(xc)
        A.append(atrial_mask(detect_rpeaks(xc)))
        y.append(int(row.Rhythm == "AFIB"))
        ids.append(str(row.FileName))
        if (k + 1) % 2000 == 0:
            print(f"{k + 1}/{len(df)}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, X=np.stack(X), amask=np.stack(A), y=np.array(y, dtype=np.uint8),
                        ids=np.array(ids), noisy=np.zeros(len(y), dtype=np.uint8))
    print(f"saved {len(y)} records ({sum(y)} AF) -> {args.out}; flutter excluded: {n_flutter}; dropped: {dropped}")


if __name__ == "__main__":
    main()
