"""Episode-level scoring: precision, recall, F1, false-alarm rate, missed-event rate, detection latency."""
import numpy as np
from .config import *


def rising_edges(state):
    prev = np.zeros_like(state); prev[:, 1:] = state[:, :-1]
    return state & ~prev


def score(state, t, y, p_idx):
    """state: bool (n,T) trigger state per time step; t: (T,) seconds at which each state is known (causal).
    Returns dict of counts + metrics. Rules: noise episode with any trigger = false alarm;
    event episode: trigger earlier than P-0.5 s = false alarm; first rising edge in [P-0.5 s, P+6 s] = detection else missed."""
    E = rising_edges(state)
    n_ev, n_no = int((y == 1).sum()), int((y == 0).sum())
    tp = fn = fp_noise = fp_pre = 0; lat = []
    for i in range(len(y)):
        te = t[E[i]]
        if y[i] == 0:
            fp_noise += int(len(te) > 0)
        else:
            P = p_idx[i] / FS
            if (te < P - EARLY_TOL).any(): fp_pre += 1
            ok = te[(te >= P - EARLY_TOL) & (te <= P + LATE_LIMIT)]
            if len(ok): tp += 1; lat.append(ok[0] - P)
            else: fn += 1
    fp = fp_noise + fp_pre
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / n_ev if n_ev else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return dict(TP=tp, FN=fn, FP=fp, FP_noise=fp_noise, FP_pre=fp_pre, n_events=n_ev, n_noise=n_no,
                precision=prec, recall=rec, f1=f1, false_alarm_rate=fp_noise / max(n_no, 1), missed_rate=fn / max(n_ev, 1),
                latency_s=float(np.median(lat)) if lat else float("nan"))
