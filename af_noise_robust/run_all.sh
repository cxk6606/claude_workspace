#!/usr/bin/env bash
# Full experiment for research point 3. Edit the three dataset paths, then:  bash run_all.sh
set -euo pipefail

PTBXL_ROOT=/path/to/ptb-xl/1.0.3            # contains ptbxl_database.csv and records100/
CHAPMAN_DIAG=/path/to/chapman/Diagnostics.xlsx
CHAPMAN_ECG=/path/to/chapman/ECGData         # raw (NOT denoised) csv files
NSTDB_ROOT=/path/to/nstdb/1.0.0              # contains bw.dat/hea, ma.*, em.*

SEEDS="${SEEDS:-0 1 2 3 4}"
EPOCHS="${EPOCHS:-40}"
D=data
R=runs
mkdir -p $D $R

# ---------- 1. data (run once)
[ -f $D/ptbxl.npz ]   || python scripts/prepare_ptbxl.py --root $PTBXL_ROOT --out $D/ptbxl.npz
[ -f $D/chapman.npz ] || python scripts/prepare_chapman.py --diagnostics $CHAPMAN_DIAG --ecg_dir $CHAPMAN_ECG --out $D/chapman.npz
[ -f $D/nstdb.npz ]   || python scripts/prepare_nstdb.py --root $NSTDB_ROOT --out $D/nstdb.npz

COMMON="--ptbxl $D/ptbxl.npz --nstdb $D/nstdb.npz --epochs $EPOCHS"

evaluate () {   # $1 = run dir
  python scripts/evaluate.py --ckpt $1/best.pt --data $D/ptbxl.npz --fold 10 --nstdb $D/nstdb.npz --out $1/eval_ptbxl
  python scripts/evaluate.py --ckpt $1/best.pt --data $D/chapman.npz          --nstdb $D/nstdb.npz --out $1/eval_chapman
}

for s in $SEEDS; do
  # ---------- 2. main comparison
  for m in baseline mt_mse cons mt_af full; do
    [ -f $R/${m}_s$s/best.pt ] || python scripts/train.py --method $m $COMMON --seed $s --out $R/${m}_s$s
    evaluate $R/${m}_s$s
  done
  # two-stage baseline: denoiser, then classifier on denoised signals
  [ -f $R/denoiser_s$s/best.pt ] || python scripts/train.py --method denoiser $COMMON --seed $s --out $R/denoiser_s$s
  [ -f $R/twostage_s$s/best.pt ] || python scripts/train.py --method twostage --denoiser $R/denoiser_s$s/best.pt $COMMON --seed $s --out $R/twostage_s$s
  evaluate $R/twostage_s$s
  # ---------- 3. ablations of the proposed method
  [ -f $R/full-noatrial_s$s/best.pt ] || python scripts/train.py --method full --w_atrial 0 $COMMON --seed $s --out $R/full-noatrial_s$s
  [ -f $R/full-nofband_s$s/best.pt ]  || python scripts/train.py --method full --w_fband 0  $COMMON --seed $s --out $R/full-nofband_s$s
  evaluate $R/full-noatrial_s$s
  evaluate $R/full-nofband_s$s
  # ---------- 4. paired bootstrap: proposed vs each comparison method (same seed)
  for b in baseline mt_mse cons mt_af twostage full-noatrial full-nofband; do
    for ev in ptbxl chapman; do
      python scripts/compare.py --a $R/full_s$s/eval_$ev/preds.npz --b $R/${b}_s$s/eval_$ev/preds.npz \
        --out $R/compare/full_vs_${b}_s${s}_$ev.json > /dev/null
    done
  done
done

python scripts/summarize.py --runs $R --out $R/summary.md
echo "done -> $R/summary.md, $R/compare/"
