import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def binary_metrics(y, p, thr):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    se = tp / max(tp + fn, 1)
    sp = tn / max(tn + fp, 1)
    out = {"f1": f1, "se": se, "sp": sp, "fpr": 1 - sp, "ppv": tp / max(tp + fp, 1)}
    if 0 < y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
    else:
        out["auroc"] = out["auprc"] = float("nan")
    return out


def f1_at(y, p, thr):
    y = np.asarray(y).astype(int)
    pred = np.asarray(p) >= thr
    tp = (pred & (y == 1)).sum()
    return 2 * tp / max(2 * tp + (pred & (y == 0)).sum() + ((~pred) & (y == 1)).sum(), 1)


def best_threshold(y, p, grid=None):
    grid = np.linspace(0.05, 0.95, 91) if grid is None else grid
    scores = [f1_at(y, p, t) for t in grid]
    k = int(np.argmax(scores))
    return float(grid[k]), float(scores[k])


def flip_rate(p_clean, p_noisy, thr):
    return float(np.mean((np.asarray(p_clean) >= thr) != (np.asarray(p_noisy) >= thr)))
