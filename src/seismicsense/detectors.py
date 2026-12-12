"""The four detectors: classic STA/LTA baseline, Random Forest, SVM, 1D-CNN (PyTorch)."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from .config import *
from . import features


# ---------------------------------------------------------------- STA/LTA
STA_S, LTA_S = 0.3, 3.0


def sta_lta_ratio(Xf, sta=STA_S, lta=LTA_S):
    """Classic trailing-window STA/LTA of signal energy. (n,T) -> ratio (0 until the LTA window is full)."""
    ns, nl = int(sta * FS), int(lta * FS)
    c = np.cumsum(np.pad(Xf.astype(np.float64) ** 2, ((0, 0), (1, 0))), axis=1)[:, 1:]
    S = np.zeros_like(c); L = np.zeros_like(c)
    S[:, ns:] = (c[:, ns:] - c[:, :-ns]) / ns
    L[:, nl:] = (c[:, nl:] - c[:, :-nl]) / nl
    r = np.where(L > 0, S / np.maximum(L, 1e-30), 0.0)
    r[:, :nl] = 0
    return r


def stalta_trigger(Xf, thr):
    return sta_lta_ratio(Xf) >= thr


# ---------------------------------------------------------------- ML window classifiers
class FeatureModel:
    def __init__(self, kind, seed=SEED, svm_cap=6000):
        self.kind, self.seed, self.cap = kind, seed, svm_cap
        if kind == "rf":
            self.m = RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=3, class_weight="balanced", n_jobs=1, random_state=seed)
        else:
            self.m = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", probability=True, random_state=seed))

    def fit(self, W, lab):
        k = lab >= 0
        F, y = features.extract(W[k]), lab[k]
        if self.kind == "svm" and len(y) > self.cap:        # SVM is O(n^2): stratified cap
            rng = np.random.RandomState(self.seed); idx = np.concatenate([rng.choice(np.where(y == c)[0], min((y == c).sum(), self.cap // 2), replace=False) for c in (0, 1)])
            F, y = F[idx], y[idx]
        self.m.fit(F, y); return self

    def predict_proba(self, W):
        s = W.shape; p = self.m.predict_proba(features.extract(W.reshape(-1, s[-1])))[:, 1]
        return p.reshape(s[:-1])


def _torch():
    import torch, torch.nn as nn
    return torch, nn


class CNN1D:
    """Small 1-D CNN: 3 conv blocks -> global (avg+max) pooling -> linear. Input: arcsinh(window / background RMS)."""
    def __init__(self, epochs=6, lr=2e-3, bs=256, seed=SEED):
        self.epochs, self.lr, self.bs, self.seed = epochs, lr, bs, seed
        torch, nn = _torch(); torch.manual_seed(seed); torch.set_num_threads(1)
        def blk(i, o, k): return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))
        self.body = nn.Sequential(blk(1, 16, 7), blk(16, 32, 5), blk(32, 64, 3))
        self.head = nn.Linear(128, 1)
        self.net = nn.ModuleList([self.body, self.head])

    def _fwd(self, x):
        torch, _ = _torch(); h = self.body(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1)).squeeze(-1)

    def fit(self, W, lab):
        torch, nn = _torch()
        k = lab >= 0; X = torch.from_numpy(np.arcsinh(W[k])).unsqueeze(1); y = torch.from_numpy(lab[k].astype(np.float32))
        pw = (y == 0).sum() / (y == 1).sum().clamp(min=1)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr); lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.epochs * ((len(y) + self.bs - 1) // self.bs))
        g = torch.Generator().manual_seed(self.seed)
        self.net.train()
        for ep in range(self.epochs):
            perm = torch.randperm(len(y), generator=g)
            for i in range(0, len(y), self.bs):
                b = perm[i:i + self.bs]; opt.zero_grad(); loss = lossf(self._fwd(X[b]), y[b]); loss.backward(); opt.step(); sched.step()
        return self

    def predict_proba(self, W):
        torch, _ = _torch(); self.net.eval(); s = W.shape
        X = torch.from_numpy(np.arcsinh(W.reshape(-1, s[-1]))).unsqueeze(1); out = []
        with torch.no_grad():
            for i in range(0, len(X), 2048): out.append(torch.sigmoid(self._fwd(X[i:i + 2048])).numpy())
        return np.concatenate(out).reshape(s[:-1])

    def state_dict(self):
        return self.net.state_dict()
