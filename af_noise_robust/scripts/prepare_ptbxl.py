"""Prepare PTB-XL (lead II, 100 Hz, 10 s) -> one .npz file.

Usage:
    python scripts/prepare_ptbxl.py --root /path/to/ptb-xl/1.0.3 --out data/ptbxl.npz

`--root` is the folder that contains ptbxl_database.csv and records100/.
Label: AF = 1 if 'AFIB' in scp_codes. Records with 'AFLT' but no 'AFIB' are excluded by
default (to match Chapman, where flutter is excluded); use --aflt keep_nonaf to keep them
as non-AF.
noisy_lead2 = 1 if any of baseline_drift / static_noise / burst_noise /
electrodes_problems mentions lead II (or all leads). Such records are kept for
classification but are NOT used as clean reconstruction / consistency references, and the
test-fold ones form the "real noisy" evaluation subset.
"""
import argparse
import ast
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from afnr.preprocess import atrial_mask, clean_signal, detect_rpeaks  # noqa: E402

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
NOISE_COLS = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]


def involves_lead2(s):
    if not isinstance(s, str) or not s.strip():
        return False
    s = s.upper().replace(" ", "")
    if "ALLE" in s or "ALL" in s:
        return True
    parsed_any = False
    for tok in [t for t in s.split(",") if t]:
        if "-" in tok:
            a, b = tok.split("-", 1)
            if a in LEADS and b in LEADS:
                parsed_any = True
                if LEADS.index(a) <= 1 <= LEADS.index(b):
                    return True
                continue
        if tok in LEADS:
            parsed_any = True
            if tok == "II":
                return True
    return not parsed_any  # unparseable annotation -> be conservative


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/ptbxl.npz")
    ap.add_argument("--aflt", choices=["exclude", "keep_nonaf"], default="exclude")
    args = ap.parse_args()

    import wfdb

    df = pd.read_csv(os.path.join(args.root, "ptbxl_database.csv"), index_col="ecg_id")
    df["codes"] = df.scp_codes.apply(ast.literal_eval)
    df["af"] = df.codes.apply(lambda c: int("AFIB" in c))
    is_aflt_only = df.codes.apply(lambda c: "AFLT" in c and "AFIB" not in c)
    if args.aflt == "exclude":
        df = df[~is_aflt_only]
    noisy = np.zeros(len(df), dtype=np.uint8)
    for col in NOISE_COLS:
        if col in df.columns:
            noisy |= df[col].apply(involves_lead2).values.astype(np.uint8)

    X = np.zeros((len(df), 1000), dtype=np.float32)
    A = np.zeros((len(df), 1000), dtype=np.uint8)
    keep = np.ones(len(df), dtype=bool)
    for k, (eid, row) in enumerate(df.iterrows()):
        sig, meta = wfdb.rdsamp(os.path.join(args.root, row.filename_lr))
        names = [n.upper() for n in meta["sig_name"]]
        x = sig[:, names.index("II")]
        if not np.isfinite(x).all() or np.nanstd(x) < 1e-6:
            keep[k] = False
            continue
        X[k] = clean_signal(x, meta["fs"])
        A[k] = atrial_mask(detect_rpeaks(X[k]))
        if (k + 1) % 2000 == 0:
            print(f"{k + 1}/{len(df)}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(
        args.out, X=X[keep], y=df.af.values[keep].astype(np.uint8), fold=df.strat_fold.values[keep].astype(np.int16),
        noisy=noisy[keep], amask=A[keep], ids=df.index.values[keep], patient=df.patient_id.values[keep].astype(np.int64),
    )
    print(f"saved {keep.sum()} records ({df.af.values[keep].sum()} AF, {noisy[keep].sum()} noisy lead II) -> {args.out}")
    print("dropped (flat / NaN):", int((~keep).sum()), "| AFLT-only excluded:", int(is_aflt_only.sum()) if args.aflt == "exclude" else 0)


if __name__ == "__main__":
    main()
