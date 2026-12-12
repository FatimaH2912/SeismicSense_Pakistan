"""Step 2 - main experiment (model x noise level, 5-fold group CV, clean vs noise-augmented training).
Usage:  python scripts/02_run_experiments.py --folds 0 1 2 3 4 --models stalta rf svm cnn
Each (fold, models) call writes results/raw/*.json; ~4.5 min per fold on one CPU core.
Member A runs: --models stalta rf svm      Member B runs: --models cnn"""
import sys, argparse, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "src")
from seismicsense.experiment import run_fold
ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--models", nargs="+", default=["stalta", "rf", "svm", "cnn"])
ap.add_argument("--modes", nargs="+", default=["clean", "aug"])
a = ap.parse_args()
for f in a.folds: run_fold(f, tuple(a.models), tuple(a.modes))
