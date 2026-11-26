"""Train one model on PTB-XL (folds 1-8 train, 9 val; fold 10 is left for evaluate.py).

Methods (presets; individual weights can be overridden on the command line):
  baseline   CRNN + noise-augmented training
  mt_mse     + reconstruction auxiliary task, plain MSE                (literature-style multi-task)
  mt_af      + reconstruction with atrial-interval weighting + f-wave band loss (proposed part 1)
  cons       + clean-teacher / noisy-student consistency only
  full       mt_af + cons                                                (proposed)
  denoiser   UNet1D denoiser (stage 1 of the two-stage baseline)
  twostage   CRNN trained on outputs of a frozen denoiser (needs --denoiser)

Example:
  python scripts/train.py --method full --ptbxl data/ptbxl.npz --nstdb data/nstdb.npz --out runs/full_s0 --seed 0
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from afnr.data import TrainSet, load_npz, worker_init, znorm, znorm_pair  # noqa: E402
from afnr.losses import consistency_loss, fband_loss, masked_mean, weighted_mse  # noqa: E402
from afnr.metrics import best_threshold
from sklearn.metrics import average_precision_score  # noqa: E402
from afnr.models import CRNN, UNet1D  # noqa: E402
from afnr.noise import NOISE_TYPES, NoiseBank, fixed_condition  # noqa: E402

PRESETS = {
    "baseline": dict(w_rec=0.0, w_atrial=0.0, w_fband=0.0, w_cons=0.0),
    "mt_mse": dict(w_rec=1.0, w_atrial=0.0, w_fband=0.0, w_cons=0.0),
    "mt_af": dict(w_rec=1.0, w_atrial=4.0, w_fband=1.0, w_cons=0.0),
    "cons": dict(w_rec=0.0, w_atrial=0.0, w_fband=0.0, w_cons=1.0),
    "full": dict(w_rec=1.0, w_atrial=4.0, w_fband=1.0, w_cons=1.0),
    "denoiser": dict(w_rec=1.0, w_atrial=0.0, w_fband=0.0, w_cons=0.0),
    "twostage": dict(w_rec=0.0, w_atrial=0.0, w_fband=0.0, w_cons=0.0),
}


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(PRESETS), required=True)
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--nstdb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--denoiser", default=None, help="checkpoint of a trained denoiser (for twostage)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--p_noise", type=float, default=0.8)
    ap.add_argument("--snr_min", type=float, default=-6)
    ap.add_argument("--snr_max", type=float, default=12)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--cons_rampup", type=float, default=0.3,
                    help="fraction of training over which w_cons ramps up (sigmoid schedule, Mean Teacher)")
    ap.add_argument("--train_folds", type=int, nargs="+", default=list(range(1, 9)))
    ap.add_argument("--val_fold", type=int, default=9)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max_train", type=int, default=0, help="debug: subsample training set")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for k in ("w_rec", "w_atrial", "w_fband", "w_cons"):
        ap.add_argument(f"--{k}", type=float, default=None)
    a = ap.parse_args()
    for k, v in PRESETS[a.method].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    return a


def build_val(X, bank, seed=777):
    """Fixed validation sets: clean + one local corruption per record (random type, SNR 0 or 6 dB)."""
    rng = np.random.default_rng(seed)
    noisy = np.empty_like(X)
    for i in range(len(X)):
        t = NOISE_TYPES[int(rng.integers(3))]
        snr = float(rng.choice([0.0, 6.0]))
        noisy[i], _ = fixed_condition(X[i], bank, rng, t, snr, mode="local", split="val")
    return znorm(X).astype(np.float32), znorm(noisy).astype(np.float32), noisy


@torch.no_grad()
def predict(model, X, device, denoiser=None, bs=512):
    model.eval()
    ps = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).to(device)
        if denoiser is not None:
            x = renorm(denoiser(x))
        ps.append(torch.sigmoid(model(x)["logit"]).cpu().numpy())
    return np.concatenate(ps)


def rampup(step, length):
    if length <= 0:
        return 1.0
    t = min(step / length, 1.0)
    return float(np.exp(-5.0 * (1.0 - t) ** 2))


def renorm(x):
    return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)


@torch.no_grad()
def ema_update(teacher, student, decay):
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.mul_(decay).add_(ps.detach(), alpha=1 - decay)
    for bt, bs in zip(teacher.buffers(), student.buffers()):
        bt.copy_(bs)


def load_denoiser(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    den = UNet1D().to(device)
    den.load_state_dict(ck["state_dict"])
    den.eval()
    for p in den.parameters():
        p.requires_grad_(False)
    return den, ck


def main():
    a = parse()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)

    d = load_npz(a.ptbxl)
    bank = NoiseBank(a.nstdb)
    tr = np.where(np.isin(d["fold"], a.train_folds))[0]
    va = np.where(d["fold"] == a.val_fold)[0]
    if a.max_train:
        tr = np.random.default_rng(a.seed).permutation(tr)[: a.max_train]
    ref_ok = 1 - d["noisy"]
    ds = TrainSet(d["X"][tr], d["y"][tr], d["amask"][tr], ref_ok[tr], bank, a.p_noise,
                  (a.snr_min, a.snr_max), seed=a.seed)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                    worker_init_fn=worker_init if a.workers > 0 else None, persistent_workers=a.workers > 0)
    Xv_clean, Xv_noisy, Xv_noisy_raw = build_val(d["X"][va], bank)
    yv = d["y"][va]
    print(f"train {len(tr)} (AF {int(d['y'][tr].sum())}) | val {len(va)} (AF {int(yv.sum())}) | method {a.method}")

    if a.method == "denoiser":
        return train_denoiser(a, dl, d["X"][va], Xv_noisy_raw, dev)

    denoiser = None
    if a.method == "twostage":
        assert a.denoiser, "--denoiser is required for twostage"
        denoiser, _ = load_denoiser(a.denoiser, dev)

    model = CRNN(recon=a.w_rec > 0).to(dev)
    teacher = None
    if a.w_cons > 0:
        teacher = copy.deepcopy(model).to(dev)
        for p in teacher.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl), pct_start=0.1)
    pos = float(d["y"][tr].mean())
    pos_weight = torch.tensor((1 - pos) / max(pos, 1e-6), device=dev)

    best, best_key, hist = -1.0, (-1.0, -1.0), []
    step, total = 0, a.epochs * len(dl)
    for ep in range(a.epochs):
        model.train()
        t0, agg = time.time(), {"cls": 0.0, "rec": 0.0, "fb": 0.0, "cons": 0.0}
        for b in dl:
            x, y = b["x"].to(dev), b["y"].to(dev)
            ref = b["ref_ok"].to(dev)
            if denoiser is not None:
                with torch.no_grad():
                    x = renorm(denoiser(x))
            out = model(x, want_recon=a.w_rec > 0)
            loss = F.binary_cross_entropy_with_logits(out["logit"], y, pos_weight=pos_weight)
            agg["cls"] += loss.item()
            if a.w_rec > 0:
                tgt, am = b["target"].to(dev), b["amask"].to(dev)
                lr_ = weighted_mse(out["recon"], tgt, 1 + a.w_atrial * am, ref)
                lf = fband_loss(out["recon"], tgt, ref) if a.w_fband > 0 else torch.zeros((), device=dev)
                loss = loss + a.w_rec * (lr_ + a.w_fband * lf)
                agg["rec"] += lr_.item()
                agg["fb"] += lf.item()
            if teacher is not None:
                teacher.eval()
                with torch.no_grad():
                    t_out = teacher(b["x_clean"].to(dev))
                lc = consistency_loss(out, t_out, ref)
                loss = loss + a.w_cons * rampup(step, total * a.cons_rampup) * lc
                agg["cons"] += lc.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            if teacher is not None:
                ema_update(teacher, model, a.ema)
            step += 1
        pc = predict(model, Xv_clean, dev, denoiser)
        pn = predict(model, Xv_noisy, dev, denoiser)
        _, f1c = best_threshold(yv, pc)
        _, f1n = best_threshold(yv, pn)
        score = (f1c + f1n) / 2
        auprc = (average_precision_score(yv, pc) + average_precision_score(yv, pn)) / 2
        rec = {"epoch": ep + 1, "val_f1_clean": f1c, "val_f1_noisy": f1n, "val_score": score, "val_auprc": auprc,
               **{k: v / len(dl) for k, v in agg.items()}, "sec": time.time() - t0}
        hist.append(rec)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}))
        key = (round(score, 4), round(auprc, 5))  # ties -> AUPRC -> later epoch
        if key >= best_key:
            best, best_key = score, key
            thr, _ = best_threshold(np.concatenate([yv, yv]), np.concatenate([pc, pn]))
            torch.save({"state_dict": model.state_dict(), "args": vars(a), "threshold": thr, "kind": "crnn",
                        "recon": a.w_rec > 0, "denoiser": a.denoiser, "epoch": ep + 1}, os.path.join(a.out, "best.pt"))
    json.dump({"args": vars(a), "history": hist, "best_val_score": best}, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
    print("best val score", round(best, 4), "->", os.path.join(a.out, "best.pt"))


def train_denoiser(a, dl, Xv_clean_raw, Xv_noisy_raw, dev):
    model = UNet1D().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl), pct_start=0.1)
    pairs = [znorm_pair(n, c) for n, c in zip(Xv_noisy_raw, Xv_clean_raw)]
    xv = torch.from_numpy(np.stack([p[0] for p in pairs]).astype(np.float32))
    tv = torch.from_numpy(np.stack([p[1] for p in pairs]).astype(np.float32))
    best, hist = 1e9, []
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for b in dl:
            x, tgt, ref = b["x"].to(dev), b["target"].to(dev), b["ref_ok"].to(dev)
            loss = masked_mean(((model(x) - tgt) ** 2).mean(1), ref)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        model.eval()
        with torch.no_grad():
            vm = float(np.mean([((model(xv[i:i + 512].to(dev)) - tv[i:i + 512].to(dev)) ** 2).mean().item()
                                for i in range(0, len(xv), 512)]))
        hist.append({"epoch": ep + 1, "train_mse": tot / len(dl), "val_mse": vm})
        print(hist[-1])
        if vm < best:
            best = vm
            torch.save({"state_dict": model.state_dict(), "args": vars(a), "kind": "unet"}, os.path.join(a.out, "best.pt"))
    json.dump({"args": vars(a), "history": hist, "best_val_mse": best}, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
