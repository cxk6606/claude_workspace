"""Paired bootstrap comparison of two models evaluated on the same inputs.

Usage:
  python scripts/compare.py --a runs/full_s0/eval_ptbxl/preds.npz --b runs/baseline_s0/eval_ptbxl/preds.npz

Statistic: mean F1 over the selected conditions (default: local bw/ma/em at 0 and 6 dB,
averaged over noise realizations), each model at its own validation threshold.
Records are resampled with replacement (same indices for both models).
Also reports the mean false-positive rate difference.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import MAIN_CONDS  # noqa: E402


def stats(y, P, thr, idx):
    yy = y[idx]
    f1s, fprs = [], []
    for p in P:  # p: (R, N)
        pred = p[:, idx] >= thr
        tp = (pred & (yy == 1)).sum(1)
        fp = (pred & (yy == 0)).sum(1)
        fn = ((~pred) & (yy == 1)).sum(1)
        f1s.append(np.mean(2 * tp / np.maximum(2 * tp + fp + fn, 1)))
        fprs.append(np.mean(fp / max((yy == 0).sum(), 1)))
    return float(np.mean(f1s)), float(np.mean(fprs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--conds", nargs="+", default=MAIN_CONDS)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    A, Bm = np.load(a.a), np.load(a.b)
    y = A["y"]
    assert np.array_equal(y, Bm["y"]), "the two prediction files are not on the same records"
    PA = [A[f"p__{c}"] for c in a.conds]
    PB = [Bm[f"p__{c}"] for c in a.conds]
    ta, tb = float(A["threshold"]), float(Bm["threshold"])
    full = np.arange(len(y))
    fa, ra = stats(y, PA, ta, full)
    fb, rb = stats(y, PB, tb, full)
    rng = np.random.default_rng(a.seed)
    dF, dR = [], []
    for _ in range(a.B):
        idx = rng.integers(0, len(y), len(y))
        f1a, fpa = stats(y, PA, ta, idx)
        f1b, fpb = stats(y, PB, tb, idx)
        dF.append(f1a - f1b)
        dR.append(fpa - fpb)
    dF, dR = np.array(dF), np.array(dR)

    def p2(d):
        return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))

    res = {"conds": a.conds, "f1_a": fa, "f1_b": fb, "delta_f1": fa - fb,
           "delta_f1_ci95": [float(np.percentile(dF, 2.5)), float(np.percentile(dF, 97.5))], "p_f1": p2(dF),
           "fpr_a": ra, "fpr_b": rb, "delta_fpr": ra - rb,
           "delta_fpr_ci95": [float(np.percentile(dR, 2.5)), float(np.percentile(dR, 97.5))], "p_fpr": p2(dR)}
    print(json.dumps(res, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
