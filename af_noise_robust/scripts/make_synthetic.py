"""Generate tiny SYNTHETIC datasets in the real on-disk formats (PTB-XL, NSTDB, Chapman),
only to smoke-test the pipeline without downloading anything. Results on these data are
meaningless.

Usage: python scripts/make_synthetic.py --out /tmp/afnr_synth
"""
import argparse
import os

import numpy as np
import pandas as pd


def synth_ecg(fs, dur, af, rng):
    t = np.arange(int(fs * dur)) / fs
    x = np.zeros_like(t)
    r = rng.uniform(0.1, 0.5)
    while r < dur:
        def g(c, a, w):
            return a * np.exp(-0.5 * ((t - c) / w) ** 2)
        if not af:
            x += g(r - 0.16, 0.12, 0.025)
        x += g(r - 0.03, -0.1, 0.01) + g(r, 1.0, 0.012) + g(r + 0.03, -0.2, 0.012) + g(r + 0.3, 0.3, 0.05)
        r += rng.uniform(0.4, 1.1) if af else max(0.5, rng.normal(0.85, 0.04))
    if af:
        x += 0.04 * np.sin(2 * np.pi * rng.uniform(5, 7) * t + np.cumsum(rng.normal(0, 0.05, len(t))))
    return x + rng.normal(0, 0.01, len(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_ptbxl", type=int, default=600)
    ap.add_argument("--n_chapman", type=int, default=150)
    a = ap.parse_args()
    import wfdb

    rng = np.random.default_rng(0)
    leads = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]

    # ---- PTB-XL
    root = os.path.join(a.out, "ptbxl")
    rows = []
    for i in range(1, a.n_ptbxl + 1):
        u = rng.random()
        af = u < 0.25
        codes = {"AFIB": 100.0} if af else ({"AFLT": 100.0} if u < 0.27 else {"NORM": 100.0, "SR": 0.0})
        x = synth_ecg(100, 10, af, rng)
        sig = np.stack([x * rng.uniform(0.5, 1.2) for _ in leads], 1)
        sub = f"records100/{(i // 1000) * 1000:05d}"
        os.makedirs(os.path.join(root, sub), exist_ok=True)
        wfdb.wrsamp(f"{i:05d}_lr", fs=100, units=["mV"] * 12, sig_name=leads, p_signal=sig, fmt=["16"] * 12,
                    write_dir=os.path.join(root, sub))
        rows.append({"ecg_id": i, "patient_id": float(i), "scp_codes": str(codes), "strat_fold": int(rng.integers(1, 11)),
                     "filename_lr": f"{sub}/{i:05d}_lr",
                     "baseline_drift": rng.choice([np.nan, ", II,III", ", I-AVF", ", V1,V2"], p=[0.85, 0.05, 0.05, 0.05]),
                     "static_noise": rng.choice([np.nan, "alles"], p=[0.95, 0.05]),
                     "burst_noise": np.nan, "electrodes_problems": np.nan})
    pd.DataFrame(rows).to_csv(os.path.join(root, "ptbxl_database.csv"), index=False)

    # ---- NSTDB (360 Hz, 2 channels, 6 min each)
    nroot = os.path.join(a.out, "nstdb")
    os.makedirs(nroot, exist_ok=True)
    n = 360 * 60 * 6
    t = np.arange(n) / 360
    bw = np.stack([np.sin(2 * np.pi * 0.2 * t + k) + 0.5 * np.sin(2 * np.pi * 0.05 * t) for k in range(2)], 1)
    ma = rng.normal(0, 0.3, (n, 2))
    em = np.cumsum(rng.normal(0, 0.02, (n, 2)), 0)
    em -= np.convolve(em[:, 0], np.ones(360) / 360, "same")[:, None]
    em[rng.random((n, 2)) < 0.002] += 2.0
    for name, s in (("bw", bw), ("ma", ma), ("em", em)):
        wfdb.wrsamp(name, fs=360, units=["mV", "mV"], sig_name=["noise1", "noise2"], p_signal=s, fmt=["16", "16"],
                    write_dir=nroot)

    # ---- Chapman (500 Hz, csv per record + Diagnostics.xlsx)
    croot = os.path.join(a.out, "chapman")
    os.makedirs(os.path.join(croot, "ECGData"), exist_ok=True)
    diag = []
    for i in range(a.n_chapman):
        rh = rng.choice(["SR", "AFIB", "AF", "SB"], p=[0.5, 0.3, 0.05, 0.15])
        x = synth_ecg(500, 10, rh == "AFIB", rng) * 1000
        name = f"MUSE_{i:05d}"
        pd.DataFrame(np.stack([x] * 12, 1), columns=["I", "II", "III", "aVR", "aVL", "aVF",
                                                     "V1", "V2", "V3", "V4", "V5", "V6"]).to_csv(
            os.path.join(croot, "ECGData", name + ".csv"), index=False)
        diag.append({"FileName": name, "Rhythm": rh})
    pd.DataFrame(diag).to_excel(os.path.join(croot, "Diagnostics.xlsx"), index=False)
    print("synthetic data written to", a.out)


if __name__ == "__main__":
    main()
