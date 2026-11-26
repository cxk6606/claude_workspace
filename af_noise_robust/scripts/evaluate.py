"""Evaluate a trained classifier under clean / locally corrupted / wholly corrupted conditions.

Usage:
  python scripts/evaluate.py --ckpt runs/full_s0/best.pt --data data/ptbxl.npz --fold 10 \
      --nstdb data/nstdb.npz --out runs/full_s0/eval_ptbxl
  python scripts/evaluate.py --ckpt runs/full_s0/best.pt --data data/chapman.npz \
      --nstdb data/nstdb.npz --out runs/full_s0/eval_chapman

Noise for every (condition, realization) is generated from a fixed seed with the TEST split
of the noise bank, so all models see exactly the same corrupted inputs (paired comparison).
The decision threshold is the one chosen on the validation fold during training.
Outputs: preds.npz (probabilities per condition) and metrics.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from afnr.data import cond_seed, load_npz, make_condition, znorm, znorm_pair  # noqa: E402
from afnr.metrics import binary_metrics, flip_rate  # noqa: E402
from afnr.models import CRNN  # noqa: E402
from afnr.noise import NOISE_TYPES, NoiseBank  # noqa: E402

MAIN_CONDS = [f"local_{t}_{s}" for t in NOISE_TYPES for s in (0, 6)]


def default_conds(snrs, whole_snrs):
    c = ["clean"]
    c += [f"local_{t}_{s:g}" for t in NOISE_TYPES for s in snrs]
    c += [f"whole_{t}_{s:g}" for t in NOISE_TYPES for s in whole_snrs]
    return c


def load_model(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = CRNN(recon=ck.get("recon", False)).to(dev)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    den = None
    if ck.get("denoiser"):
        from train import load_denoiser  # noqa: E402
        den, _ = load_denoiser(ck["denoiser"], dev)
    return m, den, ck


def renorm(x):
    return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)


@torch.no_grad()
def run(model, den, Xn, dev, want_recon, bs=512):
    ps, recs = [], []
    for i in range(0, len(Xn), bs):
        x = torch.from_numpy(Xn[i:i + bs]).to(dev)
        if den is not None:
            r = den(x)
            out = model(renorm(r))
        else:
            out = model(x, want_recon=want_recon)
            r = out.get("recon")
        ps.append(torch.sigmoid(out["logit"]).cpu().numpy())
        if r is not None:
            recs.append(r.cpu().numpy())
    return np.concatenate(ps), (np.concatenate(recs) if recs else None)


def recon_metrics(rec, tgt, amask, cmask, fs=100, lo=4, hi=9):
    """Reconstruction quality inside the contaminated region (and its atrial part)."""
    err = (rec - tgt) ** 2
    cm = cmask.astype(bool)
    am = cm & amask.astype(bool)
    n = rec.shape[-1]
    f = np.fft.rfftfreq(n, 1 / fs)
    band = (f >= lo) & (f <= hi)
    E = np.abs(np.fft.rfft(rec - tgt, axis=-1)[:, band]) ** 2
    T = np.abs(np.fft.rfft(tgt, axis=-1)[:, band]) ** 2
    return {"rec_mse_contam": float(err[cm].mean()) if cm.any() else float("nan"),
            "rec_mse_contam_atrial": float(err[am].mean()) if am.any() else float("nan"),
            "rec_fband_rel_err": float(np.median(E.mean(1) / (T.mean(1) + 1e-8)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--nstdb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=None, help="evaluate only this fold (PTB-XL: 10)")
    ap.add_argument("--snrs", type=float, nargs="+", default=[-6, 0, 6, 12])
    ap.add_argument("--whole_snrs", type=float, nargs="+", default=[0, 6])
    ap.add_argument("--n_real", type=int, default=3, help="noise realizations per condition")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)

    d = load_npz(a.data)
    idx = np.arange(len(d["y"])) if a.fold is None else np.where(d["fold"] == a.fold)[0]
    X, y, amask = d["X"][idx], d["y"][idx], d["amask"][idx]
    noisy_flag = d["noisy"][idx] if "noisy" in d else np.zeros(len(idx), dtype=np.uint8)
    bank = NoiseBank(a.nstdb)
    model, den, ck = load_model(a.ckpt, dev)
    thr = ck["threshold"]
    want_recon = ck.get("recon", False) or den is not None

    conds = default_conds(a.snrs, a.whole_snrs)
    probs, metrics = {}, {}
    p_clean = None
    for cond in conds:
        R = 1 if cond == "clean" else a.n_real
        P, per, rm = [], [], []
        for r in range(R):
            raw, cmask = make_condition(X, bank, cond, cond_seed(cond, r))
            if want_recon:
                pairs = [znorm_pair(n_, c_) for n_, c_ in zip(raw, X)]
                Xn = np.stack([p[0] for p in pairs]).astype(np.float32)
                tgt = np.stack([p[1] for p in pairs]).astype(np.float32)
            else:
                Xn = znorm(raw).astype(np.float32)
            p, rec = run(model, den, Xn, dev, want_recon)
            P.append(p)
            m = binary_metrics(y, p, thr)
            if p_clean is not None:
                m["flip"] = flip_rate(p_clean, p, thr)
            if rec is not None and cond != "clean":
                rm.append(recon_metrics(rec, tgt, amask, cmask))
            per.append(m)
        if cond == "clean":
            p_clean = P[0]
            for name, sel in (("real_noisy", noisy_flag == 1), ("annot_clean", noisy_flag == 0)):
                if sel.sum() > 0 and 0 < y[sel].sum() < sel.sum():
                    metrics[f"clean[{name}]"] = {**binary_metrics(y[sel], P[0][sel], thr), "n": int(sel.sum()),
                                                 "n_af": int(y[sel].sum())}
        probs[cond] = np.stack(P)
        agg = {k: float(np.nanmean([m[k] for m in per])) for k in per[0]}
        if rm:
            agg.update({k: float(np.nanmean([m[k] for m in rm])) for k in rm[0]})
        metrics[cond] = agg
        print(cond, {k: round(v, 4) for k, v in agg.items()})

    main_c = [c for c in MAIN_CONDS if c in metrics]
    metrics["summary"] = {
        "main_f1_local_0_6dB": float(np.mean([metrics[c]["f1"] for c in main_c])),
        "main_fpr_local_0_6dB": float(np.mean([metrics[c]["fpr"] for c in main_c])),
        "main_flip_local_0_6dB": float(np.mean([metrics[c]["flip"] for c in main_c])),
        "clean_f1": metrics["clean"]["f1"], "threshold": thr, "n": int(len(y)), "n_af": int(y.sum()),
    }
    print("summary", metrics["summary"])
    np.savez_compressed(os.path.join(a.out, "preds.npz"), y=y, threshold=thr, conds=np.array(conds),
                        **{f"p__{c}": v for c, v in probs.items()})
    json.dump(metrics, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
