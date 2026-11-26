"""Collect runs/<method>_s<seed>/eval_<dataset>/metrics.json into one table (mean ± sd over seeds).

Usage: python scripts/summarize.py --runs runs --out runs/summary.md
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

COLS = [("clean", "f1"), ("local_bw_0", "f1"), ("local_ma_0", "f1"), ("local_em_0", "f1"),
        ("local_em_-6", "f1"), ("whole_em_0", "f1"), ("summary", "main_f1_local_0_6dB"),
        ("summary", "main_fpr_local_0_6dB"), ("summary", "main_flip_local_0_6dB"),
        ("clean[real_noisy]", "f1")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/summary.md")
    a = ap.parse_args()
    table = defaultdict(lambda: defaultdict(list))
    for f in sorted(glob.glob(os.path.join(a.runs, "*_s*", "eval_*", "metrics.json"))):
        run, ev = f.split(os.sep)[-3], f.split(os.sep)[-2]
        m = re.match(r"(.+)_s(\d+)$", run)
        if not m:
            continue
        M = json.load(open(f))
        for c, k in COLS:
            if c in M and k in M[c]:
                table[(ev, m.group(1))][f"{c}:{k}"].append(M[c][k])
    lines = []
    for ev in sorted({k[0] for k in table}):
        lines += [f"\n### {ev}\n", "| method | n_seeds | " + " | ".join(f"{c}:{k}" for c, k in COLS) + " |",
                  "|" + "---|" * (len(COLS) + 2)]
        for (e, meth), vals in sorted(table.items()):
            if e != ev:
                continue
            n = max(len(v) for v in vals.values())
            cells = []
            for c, k in COLS:
                v = vals.get(f"{c}:{k}", [])
                cells.append(f"{np.mean(v):.4f}±{np.std(v):.4f}" if v else "-")
            lines.append(f"| {meth} | {n} | " + " | ".join(cells) + " |")
    txt = "\n".join(lines)
    print(txt)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
