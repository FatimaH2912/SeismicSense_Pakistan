"""Main experiment: model x noise-level, 5-fold group cross-validation, two training regimes.

  train_mode = 'clean' : detectors see only the original (clean) episodes
  train_mode = 'aug'   : detectors see Clean+Low+Medium+High noise-augmented copies (noise-robust training)
Test episodes are always evaluated at all four noise levels, using noise recorded ONLY in training folds.
"""
import json, time
import numpy as np
from .config import *
from .data import group_folds
from .preprocess import bandpass
from .noise import build_noise_pool, make_condition
from .windows import make_windows, window_labels, probs_to_trigger, END_T
from .detectors import stalta_trigger, FeatureModel, CNN1D
from .metrics import score

T_SAMPLES = np.arange(EP_LEN) / FS
THR_GRID = [1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 14, 20]


def load_all():
    d = np.load(PROC / "episodes.npz", allow_pickle=True)
    Xf = bandpass(d["X"])
    return Xf, d["y"], d["p_idx"], d["group"], d["source"], d["id"]


def levels_for(mode):
    return list(NOISE_LEVELS) if mode == "aug" else ["Clean"]


def train_set(Xf, y, p, tr, pool, mode, fold):
    Xs, ys, ps = [], [], []
    for li, lv in enumerate(levels_for(mode)):
        rng = np.random.RandomState(SEED + 100 * fold + li)
        Xs.append(make_condition(Xf, y, tr, pool, lv, rng)); ys.append(y[tr]); ps.append(p[tr])
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ps)


def tune_stalta(Xt, yt, pt):
    best = (-1, None)
    for thr in THR_GRID:
        f1 = score(stalta_trigger(Xt, thr), T_SAMPLES, yt, pt)["f1"]
        if f1 > best[0]: best = (f1, thr)
    return best[1]


def run_fold(fold, models=("stalta", "rf", "svm", "cnn"), modes=("clean", "aug"), outdir=RES / "raw", log=print):
    outdir.mkdir(parents=True, exist_ok=True)
    Xf, y, p, grp, src, ids = load_all()
    folds = group_folds(grp, y)
    te, tr = np.where(folds == fold)[0], np.where(folds != fold)[0]
    pool = build_noise_pool(Xf, y, grp, tr)                      # real noise from TRAIN folds only
    tests = {lv: make_condition(Xf, y, te, pool, lv, np.random.RandomState(SEED + 7 + 31 * fold + i)) for i, lv in enumerate(NOISE_LEVELS)}
    rows, preds = [], {}
    for mode in modes:
        Xt, yt, pt = train_set(Xf, y, p, tr, pool, mode, fold)
        for model in models:
            t0 = time.time()
            if model == "stalta":
                thr = tune_stalta(Xt, yt, pt)
                for lv, Xe in tests.items():
                    r = score(stalta_trigger(Xe, thr), T_SAMPLES, y[te], p[te]); r.update(model="STA/LTA", train_mode=mode, level=lv, fold=fold, thr=thr); rows.append(r)
                    preds[("STA/LTA", mode, lv)] = None
            else:
                W = make_windows(Xt); lab = window_labels(yt, pt)
                det = (CNN1D() if model == "cnn" else FeatureModel(model)).fit(W.reshape(-1, W.shape[-1]), lab.reshape(-1))
                name = {"rf": "Random Forest", "svm": "SVM", "cnn": "1D CNN"}[model]
                for lv, Xe in tests.items():
                    prob = det.predict_proba(make_windows(Xe))
                    r = score(probs_to_trigger(prob), END_T, y[te], p[te]); r.update(model=name, train_mode=mode, level=lv, fold=fold)
                    rows.append(r)
                    # keep episode-level max-prob for the dashboard predictions table
                    preds[(name, mode, lv)] = dict(ids=ids[te].tolist(), y=y[te].tolist(), maxprob=prob.max(1).round(4).tolist())
                if model == "cnn" and mode == "aug" and fold == 0:
                    import torch; torch.save(det.state_dict(), RES / "cnn_aug_fold0.pt")
            log(f"fold {fold} {mode:5s} {model:6s} done in {time.time()-t0:5.1f}s")
    json.dump(dict(rows=rows, preds={"|".join(k): v for k, v in preds.items() if v}), open(outdir / f"fold{fold}_{'-'.join(models)}_{'-'.join(modes)}.json", "w"))
    return rows
